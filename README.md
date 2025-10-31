# RAG con Streamlit + OpenAI + FAISS

Pequeña app para chatear con tus documentos (PDF, DOCX, TXT, MD) usando:
- **Streamlit** (frontend rápido en Python)
- **OpenAI Embeddings** (`text-embedding-3-small`, 1536 dims)
- **FAISS** (búsqueda semántica local)
- **GPT** (modelo de chat configurable, por defecto `gpt-4o-mini`)

## Requisitos
- Python 3.9+
- Una clave de OpenAI (`OPENAI_API_KEY`)

## Instalación

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Crea tu archivo `.env` (opcional, también puedes poner la clave en el sidebar):
```bash
cp .env.example .env
# edita .env y añade tu OPENAI_API_KEY
```

## Ejecutar

```bash
streamlit run app.py
```

La app te pedirá la API key (o la toma de tu `.env` si la exportas al entorno).

## Uso
1. Sube uno o más archivos (PDF, DOCX, TXT, MD).
2. Pulsa **"Procesar documentos"** para crear el índice.
3. Escribe tu pregunta en el chat.
4. (Opcional) Define un **directorio de persistencia** en el sidebar para guardar/cargar el índice (`index.faiss` + `meta.json`).

## Notas
- Se usa **similitud coseno** (normalizando vectores y `IndexFlatIP`).
- El split se hace por **tokens** con `tiktoken` (fallback por caracteres si no está disponible).
- Puedes cambiar `CHUNK_SIZE_TOKENS`, `CHUNK_OVERLAP_TOKENS` y `TOP_K` en `app.py`.
- Para documentos muy grandes, considera subirlos por partes o aumentar recursos.

## Extensiones posibles
- Soporte para más tipos (XLSX, PPTX) con extractores adicionales.
- Autenticación de usuarios (ej. Streamlit secrets).
- Trazabilidad avanzada de fuentes y descarga de citas.
- Reemplazar OpenAI por otros proveedores (Anthropic, Cohere, Gemini, etc.) manteniendo FAISS.
