import streamlit as st
from langchain_ollama import ChatOllama
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.messages import HumanMessage
from io import StringIO
import json
import re

# =========================================================
# CONFIG
# =========================================================

st.set_page_config(
    page_title="Generador de FAQs Técnicas",
    page_icon="❓",
    layout="wide"
)

# =========================================================
# LLM
# =========================================================

def load_llm():
    return ChatOllama(
        model="mistral",
        temperature=0.2
    )

# =========================================================
# PROMPT
# =========================================================

PROMPT_FAQ = """
Eres un Technical Documentation Specialist experto en:

- Technical Writing
- Knowledge Base Design
- FAQ Generation
- Product Documentation
- Enterprise Documentation
- IT Support Documentation
- AI-powered Knowledge Extraction

Tu tarea es analizar el fragmento de documentación y generar FAQs útiles.

====================================================
INSTRUCCIONES
====================================================

Genera preguntas frecuentes REALISTAS y ÚTILES basadas en el contenido.

Clasifica cada FAQ por:

- categoría
- nivel complejidad:
    - Básico
    - Intermedio
    - Avanzado

====================================================
FORMATO OBLIGATORIO
====================================================

Devuelve ÚNICAMENTE JSON válido.

[
  {{
    "categoria": "Instalación",
    "nivel": "Básico",
    "pregunta": "¿Cómo instalar el sistema?",
    "respuesta": "..."
  }}
]

====================================================
REGLAS
====================================================

- NO inventes información no presente.
- Genera FAQs útiles para usuarios reales.
- Las respuestas deben ser claras y concretas.
- Evita duplicados.
- Máximo 10 FAQs por fragmento.

====================================================
FRAGMENTO
====================================================

{chunk}

JSON:
"""

# =========================================================
# HELPERS
# =========================================================

def clean_json(text):
    """
    Extrae JSON aunque el modelo añada basura.
    """

    start = text.find("[")
    end = text.rfind("]") + 1

    if start != -1 and end > 0:
        return text[start:end]

    return "[]"


def generate_faqs(llm, chunk):

    prompt = PROMPT_FAQ.format(
        chunk=chunk
    )

    response = llm.invoke([
        HumanMessage(content=prompt)
    ])

    raw = response.content.strip()

    try:
        cleaned = clean_json(raw)
        data = json.loads(cleaned)

        if isinstance(data, list):
            return data

        return []

    except Exception:
        return []


def deduplicate_faqs(faqs):

    seen = set()
    unique = []

    for faq in faqs:

        key = faq.get("pregunta", "").strip().lower()

        if key and key not in seen:
            seen.add(key)
            unique.append(faq)

    return unique


def build_markdown(faqs):

    grouped = {}

    for faq in faqs:

        cat = faq.get("categoria", "General")

        if cat not in grouped:
            grouped[cat] = []

        grouped[cat].append(faq)

    md = []

    md.append("# ❓ Frequently Asked Questions")
    md.append("")

    for category, items in grouped.items():

        md.append(f"## {category}")
        md.append("")

        for faq in items:

            level = faq.get("nivel", "N/A")
            question = faq.get("pregunta", "")
            answer = faq.get("respuesta", "")

            md.append(f"### {question}")
            md.append(f"**Nivel:** {level}")
            md.append("")
            md.append(answer)
            md.append("")

    return "\n".join(md)


def read_uploaded_file(uploaded_file):

    stringio = StringIO(
        uploaded_file.getvalue().decode("utf-8")
    )

    return stringio.read()


# =========================================================
# UI
# =========================================================

st.title("❓ Generador de FAQs Técnicas")

st.caption(
    "Genera automáticamente preguntas frecuentes desde documentación técnica"
)

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## ⚙️ Características")

    st.write("✔ FAQs automáticas")
    st.write("✔ Clasificación por categoría")
    st.write("✔ Nivel de complejidad")
    st.write("✔ Export Markdown")
    st.write("✔ Knowledge Base Ready")
    st.write("✔ Compatible con documentación enterprise")

    st.markdown("---")

    st.markdown("## 🧠 Stack")

    st.write("- Python")
    st.write("- Streamlit")
    st.write("- LangChain")
    st.write("- Ollama")
    st.write("- Mistral")

# =========================================================
# INPUT
# =========================================================

st.markdown("## 📄 Subir documentación")

uploaded_file = st.file_uploader(
    "Sube un fichero .txt",
    type=["txt"]
)

if uploaded_file:

    text = read_uploaded_file(uploaded_file)

    word_count = len(text.split())

    st.info(
        f"""
Documento cargado:

- Nombre: {uploaded_file.name}
- Palabras: {word_count}
- Caracteres: {len(text)}
"""
    )

    if word_count > 20000:
        st.warning(
            "Documento demasiado grande. Máximo recomendado: 20.000 palabras."
        )
        st.stop()

# =========================================================
# GENERATE
# =========================================================

st.markdown("---")

if uploaded_file and st.button(
    "🚀 Generar FAQs",
    type="primary"
):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3500,
        chunk_overlap=300,
        separators=["\n\n", "\n", ". "]
    )

    chunks = splitter.split_text(text)

    st.info(
        f"Documento dividido en {len(chunks)} fragmentos"
    )

    llm = load_llm()

    all_faqs = []

    progress = st.progress(0)

    for idx, chunk in enumerate(chunks):

        with st.spinner(
            f"Analizando fragmento {idx + 1}/{len(chunks)}..."
        ):

            faqs = generate_faqs(
                llm,
                chunk
            )

            all_faqs.extend(faqs)

        progress.progress(
            (idx + 1) / len(chunks)
        )

    progress.empty()

    # =====================================================
    # CLEAN
    # =====================================================

    all_faqs = deduplicate_faqs(all_faqs)

    if not all_faqs:
        st.error(
            "No se pudieron generar FAQs."
        )
        st.stop()

    # =====================================================
    # METRICS
    # =====================================================

    st.success(
        f"✅ FAQs generadas: {len(all_faqs)}"
    )

    col1, col2, col3 = st.columns(3)

    basic = len([
        x for x in all_faqs
        if x.get("nivel") == "Básico"
    ])

    medium = len([
        x for x in all_faqs
        if x.get("nivel") == "Intermedio"
    ])

    advanced = len([
        x for x in all_faqs
        if x.get("nivel") == "Avanzado"
    ])

    col1.metric("Básico", basic)
    col2.metric("Intermedio", medium)
    col3.metric("Avanzado", advanced)

    # =====================================================
    # DISPLAY
    # =====================================================

    grouped = {}

    for faq in all_faqs:

        category = faq.get(
            "categoria",
            "General"
        )

        grouped.setdefault(
            category,
            []
        ).append(faq)

    st.markdown("## 📚 FAQs Generadas")

    for category, items in grouped.items():

        with st.expander(
            f"{category} ({len(items)})",
            expanded=True
        ):

            for faq in items:

                level = faq.get("nivel", "N/A")

                emoji = {
                    "Básico": "🟢",
                    "Intermedio": "🟡",
                    "Avanzado": "🔴"
                }.get(level, "⚪")

                st.markdown(
                    f"### {emoji} {faq.get('pregunta', '')}"
                )

                st.caption(
                    f"Nivel: {level}"
                )

                st.write(
                    faq.get("respuesta", "")
                )

                st.markdown("---")

    # =====================================================
    # EXPORT
    # =====================================================

    markdown_output = build_markdown(
        all_faqs
    )

    json_output = json.dumps(
        all_faqs,
        ensure_ascii=False,
        indent=2
    )

    st.markdown("## 📥 Descargas")

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            label="📄 Descargar Markdown",
            data=markdown_output,
            file_name="faqs.md",
            mime="text/markdown"
        )

    with col2:

        st.download_button(
            label="📦 Descargar JSON",
            data=json_output,
            file_name="faqs.json",
            mime="application/json"
        )