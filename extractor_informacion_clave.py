import streamlit as st
from langchain_ollama import ChatOllama
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.messages import HumanMessage
from io import StringIO
import json
import csv
import io


DOMAIN_INSTRUCTIONS = {
    "General": """
        Extrae todo tipo de entidades relevantes del texto sin restricción de dominio.
    """,
    "Jurídico / Legal": """
        Presta especial atención a:
        - Personas: partes del proceso, jueces, abogados, testigos, peritos
        - Organizaciones: tribunales, juzgados, fiscalías, bufetes, empresas implicadas
        - Fechas: fechas de hechos, sentencias, plazos, prescripciones
        - Lugares: jurisdicciones, domicilios, lugares de los hechos
        - Cantidades: indemnizaciones, multas, penas, plazos en días/meses/años
        - Conceptos jurídicos: delitos, artículos de ley, expedientes, autos, sentencias
    """,
    "Médico / Sanitario": """
        Presta especial atención a:
        - Personas: pacientes, médicos, especialistas, investigadores
        - Organizaciones: hospitales, clínicas, laboratorios, organismos sanitarios
        - Fechas: fechas de diagnóstico, tratamiento, publicación de estudios
        - Lugares: centros médicos, países de origen de estudios
        - Cantidades: dosis, porcentajes de eficacia, número de pacientes, estadísticas
        - Conceptos médicos: diagnósticos, fármacos, procedimientos, enfermedades
    """,
    "Financiero / Económico": """
        Presta especial atención a:
        - Personas: directivos, inversores, analistas, responsables financieros
        - Organizaciones: empresas, bancos, fondos, organismos reguladores, bolsas
        - Fechas: fechas de resultados, operaciones, vencimientos, ejercicios fiscales
        - Lugares: mercados, sedes, países de operación
        - Cantidades: cifras de negocio, beneficios, pérdidas, valoraciones, tipos de interés
        - Conceptos financieros: productos financieros, ratings, índices, operaciones
    """,
    "Periodístico": """
        Presta especial atención a:
        - Personas: protagonistas, fuentes, portavoces, periodistas citados
        - Organizaciones: instituciones, partidos, empresas, organismos internacionales
        - Fechas: fechas de los hechos, declaraciones, eventos
        - Lugares: escenarios de los hechos, países, ciudades relevantes
        - Cantidades: estadísticas, encuestas, cifras de víctimas, datos económicos
        - Declaraciones: citas textuales y sus autores
    """,
    "Científico / Académico": """
        Presta especial atención a:
        - Personas: investigadores, autores, colaboradores, instituciones citadas
        - Organizaciones: universidades, centros de investigación, revistas científicas
        - Fechas: fechas de publicación, experimentos, descubrimientos
        - Lugares: laboratorios, países de los estudios, localizaciones geográficas
        - Cantidades: resultados estadísticos, tamaños de muestra, p-valores, métricas
        - Conceptos científicos: hipótesis, metodologías, hallazgos, términos técnicos
    """,
}

ENTITY_TYPES = [
    "Persona",
    "Organización",
    "Fecha",
    "Lugar",
    "Cantidad",
    "Concepto clave",
    "Declaración / Cita",
    "Otro",
]

PROMPT_EXTRACT = """
    Eres un extractor de información experto especializado en análisis
    de documentos del dominio {domain}.

    Tu tarea es extraer TODAS las entidades relevantes del fragmento de
    texto proporcionado y clasificarlas por tipo.

    {domain_instructions}

    TIPOS DE ENTIDADES A EXTRAER:
    - Persona: nombres de personas físicas
    - Organización: empresas, instituciones, organismos, asociaciones
    - Fecha: fechas, períodos, plazos, años
    - Lugar: países, ciudades, direcciones, regiones, instalaciones
    - Cantidad: números, porcentajes, importes, estadísticas, métricas
    - Concepto clave: términos técnicos, ideas principales, temas relevantes
    - Declaración / Cita: frases textuales atribuidas a alguien
    - Otro: cualquier entidad relevante que no encaje en las anteriores

    INSTRUCCIÓN CRÍTICA:
    Responde ÚNICAMENTE con un array JSON válido. Sin texto antes ni después.
    Sin backticks ni markdown. Solo el JSON puro.

    Cada elemento del array debe tener exactamente esta estructura:
    {{
      "entidad": "texto exacto de la entidad tal como aparece en el documento",
      "tipo": "uno de los tipos listados arriba",
      "contexto": "frase breve del documento donde aparece la entidad (máx 15 palabras)",
      "relevancia": "Alta / Media / Baja"
    }}

    Si no encuentras entidades relevantes en el fragmento, devuelve: []

    DOMINIO: {domain}

    FRAGMENTO DE TEXTO:
    {chunk}

    JSON:
"""


def load_LLM():
    return ChatOllama(model="mistral", temperature=0.1)


def extract_entities_from_chunk(llm, chunk: str, domain: str) -> list:
    """Extrae entidades de un chunk y devuelve lista de dicts."""
    domain_instructions = DOMAIN_INSTRUCTIONS.get(domain, "")
    filled = PROMPT_EXTRACT.format(
        chunk=chunk,
        domain=domain,
        domain_instructions=domain_instructions,
    )
    response = llm.invoke([HumanMessage(content=filled)])
    raw = response.content.strip()

    try:
        start = raw.find("[")
        end = raw.rfind("]") + 1
        if start != -1 and end > 0:
            return json.loads(raw[start:end])
        return []
    except Exception:
        return []


def deduplicate_entities(entities: list) -> list:
    """Elimina duplicados por entidad+tipo."""
    seen = set()
    unique = []
    for e in entities:
        key = (
            e.get("entidad", "").strip().lower(),
            e.get("tipo", "").strip().lower()
        )
        if key not in seen and key[0]:
            seen.add(key)
            unique.append(e)
    return unique


def entities_to_csv(entities: list) -> str:
    """Convierte la lista de entidades a CSV."""
    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=["entidad", "tipo", "contexto", "relevancia"],
        extrasaction="ignore"
    )
    writer.writeheader()
    writer.writerows(entities)
    return output.getvalue()


def read_uploaded_file(uploaded_file) -> str:
    """Lee el contenido del fichero subido (.txt o .pdf)."""
    if uploaded_file.type == "application/pdf":
        try:
            import pypdf
            reader = pypdf.PdfReader(uploaded_file)
            text = "\n\n".join(
                page.extract_text() or "" for page in reader.pages
            )
            return text.strip()
        except ImportError:
            st.error(
                "Para leer PDFs instala pypdf: `pip install pypdf`"
            )
            st.stop()
    else:
        stringio = StringIO(uploaded_file.getvalue().decode("utf-8"))
        return stringio.read()


# ── UI ────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Extractor de Información Clave",
    page_icon="🔎"
)
st.header("🔎 Extractor de Información Clave de Documentos")
st.caption(
    "Extrae entidades clave (personas, organizaciones, fechas, lugares, "
    "cantidades) y descárgalas en CSV."
)

col1, col2 = st.columns(2)
with col1:
    st.markdown("Análisis automático de documentos con IA local — sin API key.")
with col2:
    st.write("Desarrollado con IA local mediante [Ollama](https://ollama.com)")


# Sección 1: Configuración
st.markdown("## 1. Configuración")

col1, col2 = st.columns(2)
with col1:
    domain = st.selectbox(
        "Dominio del documento",
        list(DOMAIN_INSTRUCTIONS.keys()),
        help="El dominio ajusta qué tipos de entidades se priorizan"
    )
with col2:
    relevance_filter = st.multiselect(
        "Filtrar por relevancia",
        ["Alta", "Media", "Baja"],
        default=["Alta", "Media"],
        help="Muestra solo entidades con la relevancia seleccionada"
    )

entity_filter = st.multiselect(
    "Filtrar por tipo de entidad (vacío = todos)",
    ENTITY_TYPES,
    default=[],
    help="Deja vacío para mostrar todos los tipos"
)

st.info(f"📌 Dominio seleccionado: **{domain}**. {DOMAIN_INSTRUCTIONS[domain].strip()[:120]}...")


# Sección 2: Fichero
st.markdown("## 2. Sube el documento")

uploaded_file = st.file_uploader(
    "Selecciona un fichero .txt o .pdf",
    type=["txt", "pdf"]
)

if uploaded_file:
    file_text = read_uploaded_file(uploaded_file)
    word_count = len(file_text.split())
    st.caption(
        f"Fichero: **{uploaded_file.name}** · "
        f"Palabras: **{word_count}** · "
        f"Caracteres: **{len(file_text)}**"
    )

    if word_count > 15000:
        st.warning("Documento demasiado largo. Máximo 15.000 palabras.")
        st.stop()

    if word_count < 10:
        st.warning("El documento parece vacío o demasiado corto.")
        st.stop()


# Sección 3: Extracción
st.markdown("---")
st.markdown("### 🔎 Entidades extraídas")

if not uploaded_file:
    st.info("Sube un documento para comenzar la extracción.")

if uploaded_file and st.button(
    "Extraer información clave",
    type="primary"
):
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". "],
        chunk_size=2500,
        chunk_overlap=150
    )
    chunks = text_splitter.split_text(file_text)

    st.info(f"Documento dividido en {len(chunks)} fragmentos. Analizando...")

    llm = load_LLM()
    all_entities = []
    progress = st.progress(0)

    for i, chunk in enumerate(chunks):
        with st.spinner(f"Analizando fragmento {i + 1} de {len(chunks)}..."):
            entities = extract_entities_from_chunk(llm, chunk, domain)
            all_entities.extend(entities)
        progress.progress((i + 1) / len(chunks))

    progress.empty()

    # Deduplicar
    all_entities = deduplicate_entities(all_entities)

    if not all_entities:
        st.warning(
            "No se encontraron entidades. Prueba con un documento "
            "más largo o con otro dominio."
        )
        st.stop()

    # Aplicar filtros
    filtered = all_entities

    if relevance_filter:
        filtered = [
            e for e in filtered
            if e.get("relevancia") in relevance_filter
        ]

    if entity_filter:
        filtered = [
            e for e in filtered
            if e.get("tipo") in entity_filter
        ]

    st.success(
        f"✅ Extracción completada — "
        f"**{len(all_entities)}** entidades encontradas · "
        f"**{len(filtered)}** tras aplicar filtros."
    )

    # Métricas por tipo
    st.markdown("#### 📊 Distribución por tipo")
    type_counts = {}
    for e in filtered:
        t = e.get("tipo", "Otro")
        type_counts[t] = type_counts.get(t, 0) + 1

    if type_counts:
        cols = st.columns(min(len(type_counts), 4))
        for i, (tipo, count) in enumerate(
            sorted(type_counts.items(), key=lambda x: -x[1])
        ):
            with cols[i % 4]:
                st.metric(tipo, count)

    # Tabla por tipo
    st.markdown("#### 📋 Entidades por tipo")
    types_present = sorted(set(e.get("tipo", "Otro") for e in filtered))

    for entity_type in types_present:
        group = [e for e in filtered if e.get("tipo") == entity_type]
        if group:
            with st.expander(f"**{entity_type}** ({len(group)})", expanded=True):
                for e in sorted(
                    group,
                    key=lambda x: {"Alta": 0, "Media": 1, "Baja": 2}.get(
                        x.get("relevancia", "Baja"), 2
                    )
                ):
                    relevance_emoji = {
                        "Alta": "🔴", "Media": "🟡", "Baja": "🟢"
                    }.get(e.get("relevancia", ""), "⚪")
                    st.markdown(
                        f"{relevance_emoji} **{e.get('entidad', '')}** — "
                        f"*{e.get('contexto', '')}*"
                    )

    # Descargas
    st.markdown("#### 📥 Descargas")
    csv_data = entities_to_csv(filtered)
    json_data = json.dumps(filtered, ensure_ascii=False, indent=2)

    safe_name = uploaded_file.name.replace(".", "_")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button(
            label="📥 Descargar CSV",
            data=csv_data,
            file_name=f"entidades_{safe_name}_{domain[:5].lower()}.csv",
            mime="text/csv"
        )
    with col2:
        st.download_button(
            label="📥 Descargar JSON",
            data=json_data,
            file_name=f"entidades_{safe_name}_{domain[:5].lower()}.json",
            mime="application/json"
        )
    with col3:
        # Markdown formateado para informe
        md_lines = [
            f"# Informe de extracción — {uploaded_file.name}",
            f"**Dominio:** {domain}  ",
            f"**Total entidades:** {len(filtered)}  \n",
        ]
        for entity_type in types_present:
            group = [e for e in filtered if e.get("tipo") == entity_type]
            md_lines.append(f"## {entity_type}")
            for e in group:
                md_lines.append(
                    f"- **{e.get('entidad','')}** ({e.get('relevancia','')}) "
                    f"— {e.get('contexto','')}"
                )
            md_lines.append("")
        md_report = "\n".join(md_lines)

        st.download_button(
            label="📥 Descargar informe (.md)",
            data=md_report,
            file_name=f"informe_{safe_name}_{domain[:5].lower()}.md",
            mime="text/markdown"
        )