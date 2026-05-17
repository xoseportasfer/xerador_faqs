import streamlit as st
from langchain_ollama import ChatOllama
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.messages import HumanMessage
from io import StringIO
import json

# =========================================================
# PROMPTS
# =========================================================

PROMPT_STRUCTURE = """
Eres un experto en análisis documental y estructuración técnica.

Tu tarea es analizar el siguiente fragmento de un documento largo y detectar:

1. Posibles títulos
2. Subtítulos
3. Temas principales
4. Conceptos técnicos relevantes
5. Resumen breve del fragmento

INSTRUCCIÓN CRÍTICA:
Devuelve ÚNICAMENTE un JSON válido.

Formato exacto:

{{
  "titulos": [
    {{
      "titulo": "texto",
      "nivel": 1
    }}
  ],
  "conceptos": [
    {{
      "termino": "texto",
      "definicion": "definición breve"
    }}
  ],
  "resumen": "resumen breve del fragmento"
}}

FRAGMENTO:
{chunk}

JSON:
"""

PROMPT_FINAL_INDEX = """
Eres un experto en documentación técnica.

A partir de los siguientes títulos detectados, genera:

1. Un índice jerárquico coherente
2. Reorganiza títulos duplicados
3. Corrige inconsistencias
4. Mantén estructura técnica profesional

TÍTULOS:
{titles}

Devuelve SOLO Markdown.

Formato esperado:

# Índice

1. Introducción
   1.1 Contexto
   1.2 Objetivos

2. Arquitectura
   2.1 Backend
   2.2 Base de datos
"""

PROMPT_FINAL_GLOSSARY = """
Eres un experto en documentación técnica.

A partir de esta lista de términos técnicos:

{terms}

Genera un glosario técnico profesional en Markdown.

Formato:

# Glosario

## API Gateway
Definición...

## Kubernetes
Definición...
"""

PROMPT_SECTION_SUMMARY = """
Eres un experto en análisis documental.

Genera un resumen ejecutivo estructurado del siguiente contenido.

CONTENIDO:
{content}

Devuelve SOLO Markdown.

Formato:

# Resumen por secciones

## Sección 1
Resumen...

## Sección 2
Resumen...
"""

# =========================================================
# LLM
# =========================================================

def load_llm():
    return ChatOllama(
        model="mistral",
        temperature=0.1
    )

# =========================================================
# HELPERS
# =========================================================

def parse_json_response(raw):
    try:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start != -1 and end > 0:
            return json.loads(raw[start:end])
    except Exception:
        pass
    return {}

def read_uploaded_file(uploaded_file):
    stringio = StringIO(
        uploaded_file.getvalue().decode("utf-8")
    )
    return stringio.read()

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Generador de Índices y TOC",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Generador de Índices y Tablas de Contenido")

st.caption(
    "Analiza documentos largos y genera índice jerárquico, "
    "glosario técnico y resúmenes automáticamente"
)

# =========================================================
# CONFIG
# =========================================================

st.markdown("## ⚙️ Configuración")

col1, col2 = st.columns(2)

with col1:

    chunk_size = st.slider(
        "Tamaño fragmentos",
        1000,
        5000,
        2500,
        step=250
    )

with col2:

    chunk_overlap = st.slider(
        "Overlap fragmentos",
        0,
        500,
        150,
        step=25
    )

# =========================================================
# FILE UPLOAD
# =========================================================

st.markdown("## 📄 Documento")

uploaded_file = st.file_uploader(
    "Sube un fichero .txt",
    type=["txt"]
)

if uploaded_file:

    text = read_uploaded_file(uploaded_file)

    word_count = len(text.split())

    st.info(
        f"""
        📄 Documento: {uploaded_file.name}

        🔠 Palabras: {word_count}

        📏 Caracteres: {len(text)}
        """
    )

    if word_count > 30000:
        st.warning(
            "Documento demasiado largo (máx 30.000 palabras)"
        )
        st.stop()

# =========================================================
# PROCESS
# =========================================================

st.markdown("---")

if uploaded_file and st.button(
    "🚀 Generar índice y documentación",
    type="primary"
):

    llm = load_llm()

    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". "],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunks = splitter.split_text(text)

    st.info(f"Documento dividido en {len(chunks)} fragmentos")

    all_titles = []
    all_terms = []
    all_summaries = []

    progress = st.progress(0)

    # =====================================================
    # CHUNK ANALYSIS
    # =====================================================

    for i, chunk in enumerate(chunks):

        with st.spinner(
            f"Analizando fragmento {i+1}/{len(chunks)}..."
        ):

            prompt = PROMPT_STRUCTURE.format(
                chunk=chunk
            )

            response = llm.invoke([
                HumanMessage(content=prompt)
            ])

            data = parse_json_response(
                response.content.strip()
            )

            titles = data.get("titulos", [])
            concepts = data.get("conceptos", [])
            summary = data.get("resumen", "")

            all_titles.extend(titles)
            all_terms.extend(concepts)

            if summary:
                all_summaries.append(summary)

        progress.progress((i + 1) / len(chunks))

    progress.empty()

    # =====================================================
    # DEDUP TITLES
    # =====================================================

    unique_titles = []

    seen_titles = set()

    for t in all_titles:

        title = t.get("titulo", "").strip()

        if title.lower() not in seen_titles:

            seen_titles.add(title.lower())

            unique_titles.append(t)

    # =====================================================
    # DEDUP TERMS
    # =====================================================

    unique_terms = []

    seen_terms = set()

    for t in all_terms:

        term = t.get("termino", "").strip()

        if term.lower() not in seen_terms:

            seen_terms.add(term.lower())

            unique_terms.append(t)

    # =====================================================
    # GENERATE INDEX
    # =====================================================

    with st.spinner("Generando índice jerárquico..."):

        titles_text = "\n".join([
            f"- {t.get('titulo')} (nivel {t.get('nivel')})"
            for t in unique_titles
        ])

        prompt = PROMPT_FINAL_INDEX.format(
            titles=titles_text
        )

        response = llm.invoke([
            HumanMessage(content=prompt)
        ])

        final_index = response.content.strip()

    # =====================================================
    # GENERATE GLOSSARY
    # =====================================================

    with st.spinner("Generando glosario técnico..."):

        terms_text = "\n".join([
            f"- {t.get('termino')}: {t.get('definicion')}"
            for t in unique_terms
        ])

        prompt = PROMPT_FINAL_GLOSSARY.format(
            terms=terms_text
        )

        response = llm.invoke([
            HumanMessage(content=prompt)
        ])

        glossary = response.content.strip()

    # =====================================================
    # GENERATE SUMMARIES
    # =====================================================

    with st.spinner("Generando resumen por secciones..."):

        summaries_text = "\n\n".join(all_summaries)

        prompt = PROMPT_SECTION_SUMMARY.format(
            content=summaries_text
        )

        response = llm.invoke([
            HumanMessage(content=prompt)
        ])

        final_summary = response.content.strip()

    # =====================================================
    # RESULTS
    # =====================================================

    st.success("Documentación generada correctamente")

    # =====================================================
    # INDEX
    # =====================================================

    st.markdown("## 📑 Índice jerárquico")

    st.markdown(final_index)

    # =====================================================
    # GLOSSARY
    # =====================================================

    st.markdown("## 📘 Glosario técnico")

    st.markdown(glossary)

    # =====================================================
    # SUMMARY
    # =====================================================

    st.markdown("## 🧠 Resumen por secciones")

    st.markdown(final_summary)

    # =====================================================
    # EXPORTS
    # =====================================================

    st.markdown("## 📥 Descargas")

    final_markdown = f"""
# Documento generado automáticamente

---

{final_index}

---

{glossary}

---

{final_summary}
"""

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            label="📥 Descargar Markdown",
            data=final_markdown,
            file_name="documentacion_generada.md",
            mime="text/markdown"
        )

    with col2:

        st.download_button(
            label="📥 Descargar TXT",
            data=final_markdown,
            file_name="documentacion_generada.txt",
            mime="text/plain"
        )

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 📚 Funcionalidades")

    st.write("✔ Índice automático")
    st.write("✔ Tabla de contenidos")
    st.write("✔ Glosario técnico")
    st.write("✔ Resumen ejecutivo")
    st.write("✔ Detección jerárquica")
    st.write("✔ Export Markdown")
    st.write("✔ IA local")

    st.markdown("---")

    st.markdown("## ⚙️ Stack")

    st.write("- Python")
    st.write("- Streamlit")
    st.write("- LangChain")
    st.write("- Ollama")
    st.write("- Mistral")

    st.caption(
        "AI Document Structure Generator"
    )