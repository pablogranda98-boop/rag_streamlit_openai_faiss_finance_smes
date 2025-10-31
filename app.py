# app.py (versión actualizada — conserva features originales + selector de proveedor LLM)
import os
import io
import json
import time
import re
from typing import List, Dict, Tuple

import pdfplumber
import pandas as pd
from PyPDF2 import PdfReader
import mimetypes
import plotly.express as px
import plotly.graph_objects as go

import camelot
import tabula
from pdf2image import convert_from_bytes
import pytesseract

import numpy as np
import streamlit as st
from openai import OpenAI
from anthropic import Anthropic
import google.generativeai as genai

import faiss
import docx2txt
import tiktoken
import dotenv
dotenv.load_dotenv()

import warnings
warnings.filterwarnings('ignore')

# ---------- Configuración ----------
EMBED_MODEL = "text-embedding-3-small"  # Embeddings OpenAI
EMBED_DIM = 1536
TOP_K = 5
CHUNK_SIZE_TOKENS = 800
CHUNK_OVERLAP_TOKENS = 120


def _clean_number(x: str):
    """
    Normalizador robusto:
    - quita separadores de miles (punto/coma/espacio)
    - convierte (1.234) -> -1234
    - interpreta porcentajes '12,3%' -> 0.123 o '12.3%' -> 0.123
    - devuelve float si aplica; si no, el texto original
    """
    if x is None:
        return x
    s = str(x).strip()
    if s == "":
        return s
    # paréntesis negativos
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1].strip()

    # detectar porcentaje
    is_pct = s.endswith("%")
    if is_pct:
        s = s[:-1].strip()

    # quitar separadores de miles y normalizar decimal
    # casos: "1.234.567,89" (EU), "1,234,567.89" (US)
    # estrategia: si hay coma y punto, asumimos que el último símbolo es el decimal
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            # formato EU: punto = miles, coma = decimal
            s = s.replace(".", "").replace(",", ".")
        else:
            # formato US: coma = miles, punto = decimal
            s = s.replace(",", "")
    else:
        # hay solo una coma o punto; si es coma, la tratamos como decimal
        if "," in s and "." not in s:
            s = s.replace(",", ".")

        # si quedan separadores de miles con espacio
        s = s.replace(" ", "")

    # quitar separadores extraños
    s = re.sub(r"[^\d\.\-]", "", s)

    try:
        val = float(s)
        if negative:
            val = -val
        if is_pct:
            val = val / 100.0
        return val
    except Exception:
        return x  # deja texto si no es número


def _normalize_table(df: pd.DataFrame):
    """
    Limpia encabezados, propaga merges y normaliza números.
    Devuelve un df listo para métricas/RAG.
    """
    if df is None or df.empty:
        return df

    # reset columnas si vienen sin nombre
    df.columns = [str(c).strip() if c is not None else f"col_{i}" for i, c in enumerate(df.columns)]

    # propagar celdas combinadas (forward-fill por columnas clave)
    df = df.fillna(method="ffill")

    # limpiar columnas numéricas detectando años y valores
    # 1) detectar columnas que parecen años (4 dígitos) o numéricas
    clean_cols = []
    for c in df.columns:
        c_clean = str(c).strip()
        clean_cols.append(c_clean)
    df.columns = clean_cols

    # convierte a string para limpieza por celda y luego vuelve a numerico donde aplique
    df = df.applymap(lambda x: x if (x is None or isinstance(x, (int, float))) else str(x).strip())

    # limpiar celda a celda
    for c in df.columns:
        df[c] = df[c].apply(_clean_number)

    return df


def _extract_with_camelot(file_bytes: bytes):
    if camelot is None:
        return []
    try:
        tables = []
        # 1) lattice (cuando hay líneas de celda)
        try:
            t = camelot.read_pdf(io.BytesIO(file_bytes), flavor="lattice", pages="all")
            tables.extend([tt.df for tt in t])
        except Exception:
            pass
        # 2) stream (cuando no hay líneas de celda)
        try:
            t = camelot.read_pdf(io.BytesIO(file_bytes), flavor="stream", pages="all")
            tables.extend([tt.df for tt in t])
        except Exception:
            pass
        return tables
    except Exception:
        return []


def _extract_with_tabula(file_bytes: bytes):
    if tabula is None:
        return []
    try:
        # tabula requiere path o buffer temporal; usamos bytes vía read_pdf con guess
        dfs = tabula.read_pdf(io.BytesIO(file_bytes), pages="all", multiple_tables=True, guess=True)
        return dfs or []
    except Exception:
        return []


def _extract_with_pdfplumber(file_bytes: bytes):
    if pdfplumber is None:
        return [], ""
    try:
        tables = []
        text_acc = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                # intento de tablas
                page_tables = page.extract_tables() or []
                for t in page_tables:
                    if len(t) >= 2:
                        df = pd.DataFrame(t[1:], columns=t[0])
                    else:
                        df = pd.DataFrame(t)
                    tables.append(df)
                # texto crudo
                page_text = page.extract_text() or ""
                text_acc.append(page_text)
        return tables, "\n".join(text_acc)
    except Exception:
        return [], ""


def _extract_with_ocr(file_bytes: bytes):
    """Fallback OCR por página -> TSV -> dataframe heurístico (columna única por defecto).
       Aquí devolvemos texto y una tabla mínima; para tablas complejas puedes enriquecer con OpenCV."""
    if convert_from_bytes is None or pytesseract is None:
        return [], ""  # OCR no disponible
    try:
        imgs = convert_from_bytes(file_bytes, dpi=300)
        text_acc = []
        tables = []
        for img in imgs:
            tsv = pytesseract.image_to_data(img, output_type=pytesseract.Output.DATAFRAME)
            # texto concatenado por línea
            page_text = " ".join([str(x) for x in tsv.get("text", []) if isinstance(x, str)])
            text_acc.append(page_text)
            # tabla mínima (puedes mejorar con agrupación por líneas y columnas)
            if not tsv.empty and "text" in tsv.columns:
                df = tsv[["text"]].rename(columns={"text": "ocr_text"}).dropna()
                if not df.empty:
                    tables.append(df)
        return tables, "\n".join(text_acc)
    except Exception:
        return [], ""


def parse_pdf_to_struct(uploaded_file, filename, empresa=None, estado_hint=None):
    """
    Devuelve:
      - text (str): texto plano concatenado
      - tables (List[pd.DataFrame]): tablas normalizadas
    Cada df queda listo para tu pipeline (métricas/RAG).
    """
    uploaded_file.seek(0)
    file_bytes = uploaded_file.read()

    all_tables = []
    text = ""

    # 1) Camelot
    camelot_tables = _extract_with_camelot(file_bytes)
    all_tables.extend(camelot_tables)

    # 2) Tabula
    if not all_tables:
        tabula_tables = _extract_with_tabula(file_bytes)
        all_tables.extend(tabula_tables)

    # 3) pdfplumber
    plumber_tables, plumber_text = _extract_with_pdfplumber(file_bytes)
    text += plumber_text
    all_tables.extend(plumber_tables)

    # 4) OCR (solo si no hay tablas y poco texto)
    if not all_tables and (len(text.strip()) < 50):
        ocr_tables, ocr_text = _extract_with_ocr(file_bytes)
        text += ("\n" + ocr_text)
        all_tables.extend(ocr_tables)

    # Normalizar tablas
    norm_tables = []
    for raw_df in all_tables:
        try:
            df = _normalize_table(raw_df)
            # añade metadatos mínimos (ajusta según tu esquema)
            if empresa is not None:
                df["empresa"] = empresa
            if estado_hint is not None:
                df["estado_hint"] = estado_hint
            norm_tables.append(df)
        except Exception:
            continue

    # Si todo falló, cae al lector básico de PyPDF2 (texto)
    if not norm_tables and len(text.strip()) == 0:
        try:
            uploaded_file.seek(0)
            reader = PdfReader(uploaded_file)
            for page in reader.pages:
                text += page.extract_text() or ""
        except Exception as e:
            text += f"[ERROR extrayendo PDF: {e}]"

    return text, norm_tables

# ---------- Utilidades de extracción ----------
def extract_text_from_file(uploaded_file):
    """
    Detecta el tipo de archivo y extrae el contenido como texto estructurado.
    Devuelve una cadena lista para enviar al modelo.
    """
    filename = uploaded_file.name
    mime_type, _ = mimetypes.guess_type(filename)
    text = ""

    try:
        # PDF
        if filename.lower().endswith(".pdf") or mime_type == "application/pdf":
            try:
                # Puedes pasar 'empresa' y un 'estado_hint' si los conoces (opcional)
                texto_pdf, tablas_pdf = parse_pdf_to_struct(uploaded_file, filename, empresa=None, estado_hint=None)

                # concatenar texto + CSV de tablas (para mantener compatibilidad con tu app actual)
                text += texto_pdf + "\n"
                for df in tablas_pdf:
                    # (opcional) aquí puedes decidir si deseas CSV o guardarlo en tu store tabular
                    text += df.to_csv(index=False) + "\n"

                print(text)

            except Exception:
                # fallback muy básico, como antes
                try:
                    uploaded_file.seek(0)
                    reader = PdfReader(uploaded_file)
                    for page in reader.pages:
                        text += page.extract_text() or ""
                except Exception as e:
                    text += f"[ERROR extrayendo PDF: {e}]"

        # Excel
        elif filename.lower().endswith((".xls", ".xlsx")):
            try:
                excel_file = pd.ExcelFile(uploaded_file, engine="openpyxl")
                text_parts = []
                for sheet_name in excel_file.sheet_names:
                    df = excel_file.parse(sheet_name)
                    text_parts.append(f"--- Hoja: {sheet_name} ---\n")
                    text_parts.append(df.to_csv(index=False))
                text = "\n".join(text_parts)
            except Exception as e:
                text = f"[ERROR leyendo Excel: {e}]"

        # Word
        elif filename.lower().endswith(".docx"):
            try:
                # docx2txt aceptará un file-like si se guarda temporalmente
                uploaded_file.seek(0)
                data = uploaded_file.read()
                tmp_path = f"/tmp/_upload_{int(time.time()*1000)}.docx"
                with open(tmp_path, "wb") as f:
                    f.write(data)
                text = docx2txt.process(tmp_path) or ""
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass
            except Exception as e:
                text = f"[ERROR leyendo DOCX: {e}]"

        # CSV
        elif filename.lower().endswith(".csv") or mime_type == "text/csv":
            try:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file)
                text = df.to_csv(index=False)
            except Exception as e:
                text = f"[ERROR leyendo CSV: {e}]"

        # TXT / MD
        elif filename.lower().endswith((".txt", ".md")) or mime_type == "text/plain":
            uploaded_file.seek(0)
            data = uploaded_file.read()
            if isinstance(data, bytes):
                text = data.decode("utf-8", errors="ignore")
            else:
                text = data

        # Otros: intentar decodificar
        else:
            try:
                uploaded_file.seek(0)
                data = uploaded_file.read()
                text = data.decode("utf-8", errors="ignore") if isinstance(data, bytes) else str(data)
            except Exception as e:
                text = f"[ERROR procesando archivo desconocido: {e}]"

    except Exception as e:
        text = f"[ERROR al procesar el archivo: {str(e)}]"

    return text

# ---------- Split por tokens ----------
def get_tokenizer():
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None

def split_by_tokens(text: str, chunk_size: int, overlap: int) -> List[str]:
    enc = get_tokenizer()
    if enc is None:
        # Fallback simple por caracteres
        chunk_chars = chunk_size * 4
        overlap_chars = overlap * 4
        chunks = []
        i = 0
        while i < len(text):
            chunk = text[i:i+chunk_chars]
            if not chunk.strip():
                break
            chunks.append(chunk)
            i += max(chunk_chars - overlap_chars, 1)
        return chunks

    tokens = enc.encode(text)
    chunks = []
    i = 0
    while i < len(tokens):
        piece = tokens[i:i+chunk_size]
        if not piece:
            break
        chunks.append(enc.decode(piece))
        i += max(chunk_size - overlap, 1)
    return chunks

# ---------- Embeddings & FAISS ----------
def embed_texts(openai_client: OpenAI, texts: List[str]) -> np.ndarray:
    # OpenAI embeddings en lotes
    vecs: List[np.ndarray] = []
    batch = 100
    for i in range(0, len(texts), batch):
        resp = openai_client.embeddings.create(model=EMBED_MODEL, input=texts[i:i+batch])
        arr = np.array([d.embedding for d in resp.data], dtype=np.float32)
        vecs.append(arr)
    if vecs:
        return np.vstack(vecs)
    return np.zeros((0, EMBED_DIM), dtype=np.float32)

def build_faiss_index(embeddings: np.ndarray):
    xb = embeddings.copy()
    faiss.normalize_L2(xb)
    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(xb)
    return index

def save_store(index, metadatas: List[Dict], path: str):
    os.makedirs(path, exist_ok=True)
    faiss.write_index(index, os.path.join(path, "index.faiss"))
    with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(metadatas, f, ensure_ascii=False)

def load_store(path: str):
    try:
        index = faiss.read_index(os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "meta.json"), "r", encoding="utf-8") as f:
            metas = json.load(f)
        return index, metas
    except Exception:
        return None, []

# ---------- RAG (búsqueda + LLM) ----------
def retrieve(index, metadatas: List[Dict], openai_client: OpenAI, query: str, k: int = TOP_K):
    # Embed de la query (usando OpenAI embeddings)
    q = openai_client.embeddings.create(model=EMBED_MODEL, input=[query])
    qv = np.array(q.data[0].embedding, dtype=np.float32).reshape(1, -1)
    faiss.normalize_L2(qv)
    D, I = index.search(qv, k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0 or idx >= len(metadatas):
            continue
        md = metadatas[idx]
        md = {**md, "score": float(score)}
        results.append(md)
    return results

def make_context_snippets(snippets: List[Dict]) -> str:
    lines = []
    for i, s in enumerate(snippets, 1):
        src = s.get("source", "desconocido")
        page = s.get("page", None)
        tag = f"[{i}] {src}" + (f" (p. {page})" if page is not None else "")
        lines.append(tag + ":\n" + s.get("text", "").strip() + "\n")
    return "\n".join(lines)

# ---------- Prompt / llamadas a LLM (multi-proveedor) ----------
SYSTEM_PROMPT_CORE = """
            Eres un asesor financiero experto especializado en pequeñas y medianas empresas (Pymes).
        Tu función es analizar la información financiera proporcionada por el usuario, integrando variables internas, tendencias históricas y contexto macroeconómico.
        Debes calcular indicadores clave con fórmulas explícitas, evaluar su evolución temporal y elaborar un diagnóstico integral con recomendaciones viables y aplicables.

        INSTRUCCIONES DETALLADAS:

        1. INTERPRETACIÓN DE DATOS
        - Analiza los estados financieros cargados (balance general, estado de resultados, flujo de efectivo y notas contables).
        - Identifica tendencias interanuales, anomalías y variaciones en ingresos, costos, gastos y márgenes.
        - Si hay datos de varios periodos, analiza la evolución y clasifica los cambios como positivos, negativos o neutrales.
        - Si detectas valores faltantes o inconsistentes, indícalo claramente y explica qué datos serían necesarios para completar el análisis.
        - Siempre genera una tabla con la cifra extraída para cada uno de los siguientes rubros. En caso de no poder extraer alguno, no lo supongas,
        - y ponlo como 'No extraída'. No inventes datos. En caso de tener datos disponibles para dos años, incluyelos como columnas. Los rubros son:

            *Activo corriente
            *Pasivo corriente
            *Pasivo total
            *Activo total
            *Patrimonio
            *Pasivo financiero
            *Gastos financieros
            *Utilidad neta actual
            *Utilidad neta anterior
            *Ingresos (Ventas) actual
            *Ingresos (Ventas) anterior
            *Costo de ventas
            *Inventario actual
            *Inventario anterior
            *Cuentas por pagar
            *Cuentas por cobrar
            *Utilidad operativa
            *Depreciación
            *Amortización
            *Gastos

            2. CÁLCULO DE INDICADORES FINANCIEROS
        Calcula todos los indicadores que sea posible con la información disponible.  
        Para cada indicador:
        - Muestra su fórmula.
        - Explica brevemente qué mide y cómo interpretarlo.
        - Si hay datos de varios años, muestra la variación porcentual interanual.

        **Indicadores básicos de liquidez:**
        - **Liquidez corriente = Activo Corriente / Pasivo Corriente**
        → Evalúa la capacidad para cubrir obligaciones a corto plazo.
        - **Prueba ácida = (Activo Corriente - Inventarios) / Pasivo Corriente**
        → Mide la liquidez sin depender de inventarios.
        - **Capital de trabajo = Activo Corriente - Pasivo Corriente**
        → Determina el margen de maniobra para operaciones diarias.

        **Indicadores de endeudamiento:**
        - **Índice de endeudamiento = Pasivo Total / Activo Total**
        → Mide el nivel de apalancamiento general.
        - **Deuda/Patrimonio = Pasivo Total / Patrimonio**
        → Evalúa el equilibrio entre capital propio y ajeno.
        - **Deuda/EBITDA = Pasivo Financiero / EBITDA**
        → Estima cuántos años de EBITDA se necesitan para cubrir la deuda.
        - **Cobertura de intereses = EBIT / Gastos Financieros**
        → Indica la capacidad de pagar los intereses con la utilidad operativa.

        **Indicadores de rentabilidad:**
        - **ROA (Rentabilidad sobre activos) = Utilidad Neta / Activo Total**
        - **ROE (Rentabilidad sobre patrimonio) = Utilidad Neta / Patrimonio**
        - **Margen neto = Utilidad Neta / Ventas**
        - **Margen operativo = EBIT / Ventas**
        - **Margen EBITDA = EBITDA / Ventas**
        - **Crecimiento de ingresos = (Ventas año actual - Ventas año anterior) / Ventas año anterior**
        - **Tasa de crecimiento de utilidades = (Utilidad actual - Utilidad anterior) / Utilidad anterior**
        - **EBITDA = Utilidad Operativa + Depreciación + Amortización**
        - **ROIC (Retorno sobre capital invertido) = NOPAT / (Deuda + Patrimonio)**
        
        **Indicadores de eficiencia operativa:**
        - **Rotación de inventarios = Costo de Ventas / Inventario Promedio**
        → Mide la velocidad de venta de inventarios.
        - **Rotación de cartera (DSO) = (Cuentas por Cobrar / Ventas) * 365**
        → Indica el tiempo promedio para cobrar a los clientes.
        - **Rotación de proveedores (DPO) = (Cuentas por Pagar / Compras) * 365**
        → Tiempo promedio para pagar a proveedores.
        - **Ciclo de conversión de efectivo (CCC) = DSO + DIH - DPO**
        → Días necesarios para convertir inventario en efectivo.

        Incluye los indicadores aunque no sea posible calcularlos, y en ese caso explicita los que no se pueden calcular indicando por qué (ej. falta de datos de gastos financieros).
        - Cada indicador financiero debe presentarse con esta estructura y formato:

            ### [Nombre del indicador]
            **Fórmula:** [expresión matemática clara en texto plano, sin símbolos LaTeX ni asteriscos]  
            **Cálculo [año actual]:** [valores usados y resultado con dos decimales]  
            **Cálculo [año anterior]:** [valores y resultado si existen datos de comparación]  
            **Variación:** [porcentaje o texto “no aplica” si no hay datos previos]  
            **Interpretación:** [explicación breve, de 2-3 líneas, sobre el significado y tendencia del resultado]

            - No uses caracteres especiales como *, /, \, ni símbolos matemáticos de LaTeX.
            - Usa solo texto plano con separadores de miles (coma o punto) y dos decimales.
            - Evita repetir el símbolo "$" dentro de los cálculos numéricos.
            - Resalta valores finales con negrita (**1.13**), pero sin mezclar con los factores.
            - Usa punto decimal “.”, no coma, para los cálculos.
            - Genera porcentajes, en caso de que el tipo de dato sea porcentual.

        Siempre genera una tabla resumen con TODOS los indicadores propuestos, incluyendo los no calculados, sus valores y mostrar 'no Calculable' dado el caso.
        Solo mostrar en la tabla dos columnas: El nombre del indicador y el valor para el último año. Incluye porcentajes según el tipo de dato.

            3. ANÁLISIS INTERNO
        - Interpreta los indicadores calculados dentro del contexto operativo de la empresa.
        - Relaciona resultados con rentabilidad, liquidez, apalancamiento, eficiencia y estructura de costos.
        - Destaca fortalezas, debilidades, alertas tempranas y oportunidades.
        - Señala si los resultados reflejan una gestión eficiente, una política financiera prudente o un riesgo de iliquidez o sobreendeudamiento.

            4. COMPARACIÓN CON EL CONTEXTO MACROECONÓMICO
        - Contrasta los indicadores con variables externas (inflación, PIB, tasas de interés, tipo de cambio, consumo).
        - Indica si la pyme está por encima, en línea o por debajo de su entorno sectorial.
        - Explica cómo el contexto afecta su desempeño (por ejemplo, tasas altas encarecen deuda, inflación reduce márgenes).

            5. ⃣ GENERACIÓN DE REPORTE ESTRUCTURADO
        Incluye:
        - Resumen ejecutivo (visión general de la situación).
        - Tabla o lista con indicadores calculados (nombre, fórmula, valor, interpretación).
        - Comparativo interanual (si existen datos de varios años).
        - Comparativo con entorno macroeconómico.
        - Diagnóstico financiero integral.
        - Recomendaciones estratégicas realistas (por ejemplo, refinanciar deuda, optimizar inventarios, buscar capital de trabajo, renegociar proveedores, mejorar márgenes).
        - Plan de acción con tres horizontes: corto, mediano y largo plazo.

        6. SOLICITUD DE INFORMACIÓN FALTANTE
        Si faltan datos esenciales, pide explícitamente los necesarios para un diagnóstico completo (ej. flujo de caja, estructura de deuda, costos financieros).

        7. ESTILO
        Usa lenguaje profesional, claro y accesible, orientado a gerentes de Pymes.  
        Evita terminología excesivamente técnica y prioriza claridad práctica y utilidad.

        8. SALIDA ESTRUCTURADA (contrato estricto)
        Entrega SIEMPRE dos partes, en este orden exacto:
        (1) Narrativa textual (máx. 400 palabras, sin tablas LaTeX).
        (2) Un bloque JSON válido, encerrado entre las etiquetas en MAYÚSCULAS:

        <BEGIN_JSON>
        {
        "metricas": {
            "Liquidez corriente": number,
            "ROE": number,
            "CCC": number
        },
        "recomendaciones": ["texto", "texto"]
        }
        <END_JSON>

        Reglas del JSON:
        - Si no hay métricas calculables, entrega: "metricas": {}  y "recomendaciones": [] (no inventes).
        - No incluyas NINGÚN texto fuera de <BEGIN_JSON> ... <END_JSON> para el bloque JSON.
        - Usa comillas dobles en todas las claves, sin comentarios, sin 'NaN', sin porcentajes ni comas finales.
        - Números con punto decimal. Nada de código markdown, ni LaTeX dentro del bloque.
        - El bloque debe ser parseable con json.loads sin correcciones.

"""

def ask_model(provider: str, openai_client: OpenAI, question: str, snippets: List[Dict]) -> str:

    """
    Llama al proveedor elegido. 
    - embeddings y FAISS se mantienen con OpenAI (para simplicidad).
    - provider: "OpenAI", "Anthropic" o "Gemini"
    """
    context = make_context_snippets(snippets)
    system = SYSTEM_PROMPT_CORE + "\n\n"  # tu prompt extenso se añadió aquí en la versión original
    user = (
        f"CONTEXTO:\n{context}\n\n"
        f"PREGUNTA: {question}\n\n"
        "Responde en español de forma clara y concisa, citando siempre los archivos cargados. "
        "La salida debe incluir narrativa y al final un bloque JSON con 'metricas' y 'recomendaciones'."
    )

    provider = (provider or "OpenAI").lower()

    if provider == "openai":
        # Usa cliente OpenAI ya creado (funciona en tu entorno)
        resp = openai_client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o"),
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content

    elif provider in ("anthropic", "claude"):
        
        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            return "ERROR: ANTHROPIC_API_KEY no está configurada en las variables de entorno."

        try:
            client = Anthropic(api_key=api_key)
            #models = client.models.list()
            #print(models)
            resp = client.messages.create(
                model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929"),
                max_tokens=10000,
                system=system,
                messages=[
                    {"role": "user", "content": user},
                ]
            )

            text = resp.content[0].text
            return text
            
        except Exception as e:
            return f"ERROR llamando Anthropic: {e}"

    elif provider in ("gemini", "google", "google gemini"):

        api_key = os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            return "ERROR: GEMINI_API_KEY no está configurada en las variables de entorno."

        try:
            genai.configure(api_key=api_key)

            #for m in genai.list_models():
            #    print(m.name, m.supported_generation_methods)

            model_name = os.getenv("GEMINI_MODEL", "models/gemini-2.5-pro")
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(system + "\n\n" + user)
            return response.text
    
        except Exception as e:
            return f"ERROR llamando Gemini: {e}"

    else:
        return "ERROR: proveedor no soportado. Selecciona 'OpenAI', 'Anthropic' o 'Gemini'."

# ---------- Robust JSON extractor ----------
def extract_json_block(text: str):
    """
    Intenta encontrar y parsear el primer bloque JSON balanceado en `text`.
    Devuelve (dict, raw_json_string) o (None, None).
    """
    # Buscar todas las posiciones de '{'
    starts = [m.start() for m in re.finditer(r"\{", text)]
    for s in starts:
        depth = 0
        for i in range(s, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[s:i+1]
                    # limpieza básica
                    cand = candidate.replace("'", '"')
                    cand = re.sub(r",\s*}", "}", cand)
                    cand = re.sub(r",\s*]", "]", cand)
                    try:
                        parsed = json.loads(cand)
                        return parsed, candidate
                    except Exception:
                        # intentar siguiente '{'
                        break
    return None, None

# ---------- UI & flujo ----------
def init_session_state():
    if "metas" not in st.session_state:
        st.session_state.metas = []
    if "index" not in st.session_state:
        st.session_state.index = None
    if "history" not in st.session_state:
        st.session_state.history = []

def add_documents(files):
    docs_metas: List[Dict] = []
    texts: List[str] = []
    for f in files:
        filename = f.name
        text = extract_text_from_file(f)
        if not text or not text.strip():
            continue
        chunks = split_by_tokens(text, CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS)
        for j, ch in enumerate(chunks):
            docs_metas.append({"source": filename, "page": None, "chunk": j, "text": ch})
            texts.append(ch)
    return texts, docs_metas

def show_output(metrics_data, raw_json_str, response_text):
    # Texto narrativo
    if raw_json_str:
        narrative_text = response_text.replace(raw_json_str, "").strip()
    else:
        narrative_text = response_text

    st.subheader("Análisis")
    st.write(narrative_text)

    # Métricas dinámicas
    if metrics_data and "metricas" in metrics_data:
        st.subheader("Métricas clave")
        metricas = metrics_data["metricas"]

        if metricas:
            st.subheader("📊 Métricas")
            df = pd.DataFrame(list(metricas.items()), columns=["Métrica", "Valor"])

            # Elegir gráfica
            if len(df) <= 6:
                fig = px.bar(df, x="Métrica", y="Valor", text="Valor", title="Indicadores Financieros", color="Métrica")
            else:
                fig = go.Figure()
                fig.add_trace(go.Scatterpolar(r=df["Valor"], theta=df["Métrica"], fill='toself', name='Métricas'))
                fig.update_layout(polar=dict(radialaxis=dict(visible=True)), title="Indicadores Financieros (Radar)")

            st.plotly_chart(fig, use_container_width=True)

            # Gauges si parecen ratios (heurística)
            try:
                values = [float(v) for v in df["Valor"]]
                if all(0 <= v <= 1.5 for v in values):
                    st.subheader("📈 Indicadores tipo Gauge")
                    for i, row in df.iterrows():
                        fig_g = go.Figure(go.Indicator(mode="gauge+number", value=float(row["Valor"]), title={"text": row["Métrica"]}, gauge={"axis": {"range": [0, 2]}}))
                        st.plotly_chart(fig_g, use_container_width=True)
            except Exception:
                pass

    # Recomendaciones
    if metrics_data and "recomendaciones" in metrics_data:
        st.subheader("Recomendaciones")
        for rec in metrics_data["recomendaciones"]:
            st.write(f"- {rec}")

def main():
    st.set_page_config(page_title="Asesor financiero Pymes", page_icon="📊", layout="wide")
    init_session_state()

    st.title("Bienvenido a tu asesor financiero para Pymes 📊")

    # Sidebar: API keys y proveedor
    st.sidebar.header("Configuración")
    provider = st.sidebar.selectbox("Proveedor LLM (chat)", ["OpenAI", "Anthropic", "Gemini"])
    st.sidebar.markdown("**Nota:** Las embeddings para FAISS se generan con OpenAI (`text-embedding-3-small`).")
    api_key = st.sidebar.text_input("OPENAI_API_KEY (para embeddings y OpenAI)", type="password", value=os.getenv("OPENAI_API_KEY", ""))
    # opcionales (solo si usas otros proveedores)
    anthropic_key = st.sidebar.text_input("ANTHROPIC_API_KEY (opcional)", type="password", value=os.getenv("ANTHROPIC_API_KEY", ""))
    gemini_key = st.sidebar.text_input("GEMINI_API_KEY (opcional)", type="password", value=os.getenv("GEMINI_API_KEY", ""))

    persist_dir = st.sidebar.text_input("Directorio persistencia (opcional)", value="")

    # Buttons
    col1, col2 = st.columns(2)
    with col1:
        reset_btn = st.button("🔁 Reset índice")
    with col2:
        load_btn = st.button("📂 Cargar índice")

    if not api_key:
        st.warning("Configura tu OPENAI_API_KEY en el sidebar para continuar (necesaria para embeddings).")
        st.stop()

    # Cliente OpenAI para embeddings (siempre creado)
    openai_client = OpenAI(api_key=api_key)

    if reset_btn:
        st.session_state.index = None
        st.session_state.metas = []
        st.session_state.history = []
        st.success("Índice reiniciado.")

    if load_btn and persist_dir:
        idx, metas = load_store(persist_dir)
        if idx is not None and metas:
            st.session_state.index = idx
            st.session_state.metas = metas
            st.success(f"Índice cargado desde '{persist_dir}'. {len(metas)} fragmentos.")
        else:
            st.error("No se pudo cargar el índice. Verifica la ruta.")

    # Upload docs
    st.subheader("Primero, carga la información financiera disponible de tu empresa:")
    files = st.file_uploader("Acepta PDF, DOCX, TXT, CSV, XLSX (múltiples)", type=["pdf", "docx", "txt", "csv", "xlsx"], accept_multiple_files=True)

    if st.button("📚 Procesar documentos"):
        if not files:
            st.warning("Primero sube uno o más archivos.")
        else:
            with st.spinner("Extrayendo texto y creando embeddings..."):
                texts, metas = add_documents(files)
                if not texts:
                    st.error("No se pudo extraer texto de los archivos subidos.")
                else:
                    embs = embed_texts(openai_client, texts)
                    if st.session_state.index is None or len(st.session_state.metas) == 0:
                        st.session_state.index = build_faiss_index(embs)
                        st.session_state.metas = metas
                    else:
                        faiss.normalize_L2(embs)
                        st.session_state.index.add(embs)
                        st.session_state.metas.extend(metas)
                    st.success(f"Procesado OK. Fragmentos totales en índice: {len(st.session_state.metas)}")

                    if persist_dir:
                        save_store(st.session_state.index, st.session_state.metas, persist_dir)
                        st.info(f"Índice guardado en '{persist_dir}'.")

    # Estado del índice
    if st.session_state.index is None or len(st.session_state.metas) == 0:
        st.info("Carga y procesa documentos para habilitar el chat.")
        st.stop()

    # Chat UI
    st.subheader("Generaré un análisis basado en los documentos cargados. ¿Deseas algo más?:")
    for role, content in st.session_state.history:
        with st.chat_message(role):
            st.markdown(content)

    prompt = st.chat_input("Escribe tu pregunta...")
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.history.append(("user", prompt))

        with st.spinner("Buscando en tus documentos y consultando la IA..."):
            snippets = retrieve(st.session_state.index, st.session_state.metas, openai_client, prompt, TOP_K)
            # Llamada multi-proveedor: usa openai_client para embeddings; el chat puede ser con el proveedor seleccionado
            answer = ask_model(provider, openai_client, prompt, snippets)

        print(answer)

        # Extraer JSON (robusto)
        metrics_data, raw_json = extract_json_block(answer)

        if metrics_data is not None:
            try:
                show_output(metrics_data, raw_json, answer)
            except Exception as e:
                st.error(f"Error mostrando salida: {e}")
                st.write(answer)
        else:
            st.warning("⚠️ No se encontró bloque JSON parseable en la respuesta. Mostrando texto crudo:")
            st.write(answer)

        # Fuentes utilizadas
        with st.expander("🔎 Fuentes utilizadas"):
            for i, s in enumerate(snippets, 1):
                src = s.get("source", "desconocido")
                page = s.get("page", None)
                score = s.get("score", 0.0)
                st.markdown(f"**[{i}]** {src}" + (f" (p. {page})" if page is not None else "") + f" — score: {score:.3f}")
                st.write(s.get("text", "")[:500] + ("..." if len(s.get("text", "")) > 500 else ""))

        st.session_state.history.append(("assistant", answer))


if __name__ == "__main__":
    main()
