import streamlit as st
from langchain_ollama import ChatOllama
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.messages import HumanMessage
import json
import difflib


# =========================================================
# LLM
# =========================================================

def load_llm():
    return ChatOllama(
        model="mistral",
        temperature=0.1
    )


# =========================================================
# PROMPT COMPARACIÓN
# =========================================================

PROMPT_COMPARE = """
Eres un experto en análisis semántico y detección de similitud textual.

Compara estos dos fragmentos de texto y detecta:
- similitud semántica
- parafraseo
- coincidencias estructurales
- fragmentos potencialmente plagiados

Devuelve SOLO JSON válido:

{{
  "similitud": 0-100,
  "nivel": "Bajo | Medio | Alto | Muy alto",
  "fragmentos_similares": [
    {{
      "texto_doc1": "...",
      "texto_doc2": "...",
      "tipo": "literal | parafraseo | estructural",
      "explicacion": "..."
    }}
  ]
}}

DOCUMENTO 1:
{doc1}

DOCUMENTO 2:
{doc2}
"""


# =========================================================
# UTILIDADES
# =========================================================

def read_file(uploaded_file):
    return uploaded_file.getvalue().decode("utf-8")


def split_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=150
    )
    return splitter.split_text(text)


def compare_chunks(llm, chunk1, chunk2):
    prompt = PROMPT_COMPARE.format(doc1=chunk1, doc2=chunk2)
    response = llm.invoke([HumanMessage(content=prompt)])
    raw = response.content.strip()

    try:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        return json.loads(raw[start:end])
    except:
        return {
            "similitud": 0,
            "nivel": "Error",
            "fragmentos_similares": []
        }


# =========================================================
# STREAMLIT UI
# =========================================================

st.set_page_config(
    page_title="Detector de Plagio IA",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Comparador y Detector de Plagio IA")
st.caption("Analiza similitud semántica entre documentos usando LLM local (Ollama)")


# =========================================================
# INPUTS
# =========================================================

col1, col2 = st.columns(2)

with col1:
    file1 = st.file_uploader("📂 Documento 1", type=["txt"])

with col2:
    file2 = st.file_uploader("📂 Documento 2", type=["txt"])

threshold = st.slider(
    "🎯 Umbral de similitud (%)",
    min_value=0,
    max_value=100,
    value=70
)


# =========================================================
# PROCESO
# =========================================================

if file1 and file2 and st.button("🔍 Analizar similitud"):

    text1 = read_file(file1)
    text2 = read_file(file2)

    chunks1 = split_text(text1)
    chunks2 = split_text(text2)

    llm = load_llm()

    results = []
    progress = st.progress(0)

    total = len(chunks1)

    st.info(f"Comparando {len(chunks1)} x {len(chunks2)} fragmentos...")

    for i, c1 in enumerate(chunks1):

        best_match = None
        best_score = 0

        for c2 in chunks2:

            result = compare_chunks(llm, c1, c2)
            score = result.get("similitud", 0)

            if score > best_score:
                best_score = score
                best_match = result

        if best_match and best_score >= threshold:
            results.append(best_match)

        progress.progress((i + 1) / total)

    progress.empty()


    # =========================================================
    # RESULTADOS
    # =========================================================

    if not results:
        st.warning("No se encontraron similitudes por encima del umbral.")
        st.stop()


    avg_similarity = sum(r["similitud"] for r in results) / len(results)

    st.success("Análisis completado")

    st.metric("📊 Similitud media", f"{avg_similarity:.2f}%")


    # =========================================================
    # DETALLES
    # =========================================================

    st.markdown("## 🔎 Fragmentos similares detectados")

    for i, r in enumerate(results, 1):

        st.markdown(f"### 🔹 Caso {i}")
        st.write(f"**Similitud:** {r['similitud']}%")
        st.write(f"**Nivel:** {r['nivel']}")

        for f in r.get("fragmentos_similares", []):
            st.markdown("#### ⚠️ Coincidencia detectada")
            st.write("**Doc1:**", f["texto_doc1"])
            st.write("**Doc2:**", f["texto_doc2"])
            st.write("**Tipo:**", f["tipo"])
            st.write("**Explicación:**", f["explicacion"])


    # =========================================================
    # INFORME
    # =========================================================

    report = f"""
# 📄 Informe de similitud entre documentos

## 📊 Resumen
- Similitud media: {avg_similarity:.2f}%
- Casos detectados: {len(results)}
- Umbral usado: {threshold}%

---

## 🔎 Detalle

"""

    for i, r in enumerate(results, 1):
        report += f"""
### Caso {i}
- Similitud: {r['similitud']}%
- Nivel: {r['nivel']}

"""

        for f in r.get("fragmentos_similares", []):
            report += f"""
- Doc1: {f['texto_doc1']}
- Doc2: {f['texto_doc2']}
- Tipo: {f['tipo']}
- Explicación: {f['explicacion']}

"""

    st.download_button(
        "📥 Descargar informe",
        report,
        file_name="informe_plagio.md",
        mime="text/markdown"
    )