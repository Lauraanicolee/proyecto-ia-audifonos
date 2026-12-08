# -*- coding: utf-8 -*-
"""
Interfaz gráfica del proyecto (Streamlit).
Proyecto N.º 20 - Análisis de opiniones sobre audífonos.
Técnicas: análisis de sentimientos + clustering de textos.

Esta interfaz NO entrena nada: carga el modelo ya guardado y lo usa.
Se ejecuta desde la raíz del proyecto con:
    streamlit run app/app.py

Pestañas:
  Analizar    -> escribir una opinión y ver su sentimiento (y su grupo, cuando esté integrado)
  Evaluación  -> métrica con los 30 reservados, límite definido y estado
  Grupos      -> clustering: grupos descubiertos, palabras, tamaños y calidad
  Datos       -> los dos conjuntos separados (90 y 30)

Criterios de diseño: una acción principal por pantalla, lo esencial a la vista y el
detalle técnico en secciones plegables, color solo con significado (sentimiento y estado)
y siempre acompañado de texto.
"""

import html
import sys
from pathlib import Path
import streamlit as st

# Para poder importar los módulos de la carpeta src/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocesamiento import cargar_particiones, limpiar_texto  # noqa: E402
from clustering import (  # noqa: E402
    cargar_modelo_clustering,
    cruzar_con_columna,
    etiquetar,
    figura_clusters,
    resumen_clusters,
)
from sentimientos import (  # noqa: E402
    UMBRAL_ERROR,
    caracteristicas_lexico,
    cargar_modelo,
    evaluar_sentimientos,
    predecir_sentimiento,
)

st.set_page_config(page_title="Opiniones sobre audífonos", layout="wide")

# ---------------------------------------------------------------------------
# Estilo: paleta sobria; el color solo se usa para sentimiento y estado
# ---------------------------------------------------------------------------
COLOR_SENTIMIENTO = {"Positivo": "#1F7A4D", "Neutral": "#5B6676", "Negativo": "#B3261E"}
COLOR_APAGADO = "#B8C2CF"

st.markdown(
    """
    <style>
    .block-container { max-width: 1040px; padding-top: 2.5rem; }
    .resultado { border-left: 4px solid var(--c); padding: 0.1rem 0 0.1rem 1rem; margin: 0.25rem 0 1.25rem 0; }
    .resultado .etiqueta { color: #5B6676; font-size: 0.9rem; }
    .resultado .valor { color: var(--c); font-size: 2rem; font-weight: 600; line-height: 1.2; }
    .resultado .detalle { color: #5B6676; font-size: 0.95rem; }
    .fila { display: flex; align-items: center; gap: 0.75rem; margin: 0.4rem 0; font-size: 0.92rem; }
    .fila .nombre { width: 5.5rem; color: #1A2433; }
    .fila .pista { flex: 1; height: 8px; background: #E8ECF1; border-radius: 4px; overflow: hidden; }
    .fila .relleno { height: 100%; background: var(--c); }
    .fila .cifra { width: 3.2rem; text-align: right; color: #5B6676; font-variant-numeric: tabular-nums; }
    .estado { display: inline-block; padding: 0.2rem 0.75rem; border-radius: 999px; font-size: 0.92rem; font-weight: 600; }
    .estado.ok { background: #E6F4EC; color: #1F7A4D; }
    .estado.revisar { background: #FDECEA; color: #B3261E; }
    .nota { color: #5B6676; font-size: 0.92rem; margin: 0.25rem 0; }
    .nota.aparte { margin-bottom: 1.25rem; }
    .seccion { font-size: 1.05rem; font-weight: 600; color: #1A2433; margin: 1.5rem 0 0.25rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

EJEMPLOS = {
    "Reseña positiva": "Los uso todos los días para estudiar y la cancelación de ruido es excelente, muy cómodos.",
    "Reseña neutral": "Cumplen para el uso diario, aunque el sonido es normal y nada especial para el precio.",
    "Reseña negativa": "A los dos meses se rompió la diadema y la conexión falla todo el tiempo. Muy decepcionante.",
}


# ---------------------------------------------------------------------------
# Carga de recursos (una sola vez; no se reentrena nada)
# ---------------------------------------------------------------------------
@st.cache_resource
def cargar_recursos():
    """Carga el modelo guardado y los dos conjuntos; calcula la evaluación con los 30."""
    modelo = cargar_modelo()
    preparacion, prueba = cargar_particiones()
    evaluacion = evaluar_sentimientos(
        modelo, prueba["texto_limpio"], prueba["sentimiento"],
        textos_originales=list(prueba["opinion"]),
    )
    return modelo, preparacion, prueba, evaluacion


@st.cache_resource
def cargar_recursos_clustering():
    """Carga el modelo de clustering guardado y asigna grupo a los 90 y a los 30 (sin reentrenar)."""
    modelo = cargar_modelo_clustering()
    _, preparacion, prueba, _ = cargar_recursos()
    return modelo, etiquetar(modelo, preparacion["texto_limpio"]), etiquetar(modelo, prueba["texto_limpio"])


def obtener_cluster(texto):
    """
    Pide el grupo (cluster) a la parte de clustering (Persona 2).
    Contrato acordado: clustering.asignar_cluster(texto) devuelve un diccionario
        {"cluster": int | None, "tema": str, "palabras": [str, ...], "similitud": float}
    "cluster" es None si el texto no tiene ninguna palabra que el clustering conozca.
    Mientras esa función no exista o no esté lista, devuelve None y la interfaz
    muestra "Pendiente de integración" en lugar de fallar.
    """
    try:
        from clustering import asignar_cluster
        return asignar_cluster(texto)
    except (ImportError, AttributeError, NotImplementedError, FileNotFoundError):
        return None


# ---------------------------------------------------------------------------
# Estado de la sesión: el texto escrito se conserva al repetir el análisis
# ---------------------------------------------------------------------------
if "texto" not in st.session_state:
    st.session_state["texto"] = ""


def cargar_ejemplo():
    elegido = st.session_state.get("ejemplo")
    if elegido:
        st.session_state["texto"] = EJEMPLOS[elegido]


def limpiar_campo():
    st.session_state["texto"] = ""
    st.session_state["ejemplo"] = None


# ---------------------------------------------------------------------------
# Piezas visuales
# ---------------------------------------------------------------------------
def mostrar_resultado(resultado):
    """Sentimiento y confianza en un bloque, y las tres probabilidades como barras."""
    sentimiento = resultado["sentimiento"]
    color = COLOR_SENTIMIENTO[sentimiento]
    st.markdown(
        f'<div class="resultado" style="--c:{color}">'
        f'<div class="etiqueta">Sentimiento</div>'
        f'<div class="valor">{sentimiento}</div>'
        f'<div class="detalle">Confianza {resultado["confianza"]} %</div>'
        f"</div>",
        unsafe_allow_html=True,
    )
    filas = ""
    for nombre in ("Positivo", "Neutral", "Negativo"):
        valor = resultado["probabilidades"][nombre]
        c = color if nombre == sentimiento else COLOR_APAGADO
        filas += (
            f'<div class="fila" style="--c:{c}"><span class="nombre">{nombre}</span>'
            f'<span class="pista"><span class="relleno" style="display:block;width:{valor}%"></span></span>'
            f'<span class="cifra">{valor} %</span></div>'
        )
    st.markdown(filas, unsafe_allow_html=True)
    if resultado["confianza"] < 50:
        st.markdown(
            '<p class="nota">La confianza es baja: el texto es ambiguo.</p>',
            unsafe_allow_html=True,
        )


def mostrar_grupo(texto):
    """Grupo de opiniones similares (lo aporta la parte de clustering)."""
    st.markdown('<p class="seccion">Grupo de opiniones</p>', unsafe_allow_html=True)
    grupo = obtener_cluster(texto)
    if grupo is None:
        st.markdown('<p class="nota">Pendiente de integración.</p>', unsafe_allow_html=True)
    elif grupo["cluster"] is None:
        st.markdown(
            '<p class="nota">No se pudo ubicar en un grupo: el texto no usa palabras que el '
            "agrupamiento conozca. Prueba describiendo qué tal suena, la batería, la comodidad…</p>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f"**Grupo {grupo['cluster']}**: {html.escape(str(grupo['tema']))}")
        st.markdown(
            f'<p class="nota">Parecido al centro del grupo: {grupo["similitud"]} %</p>',
            unsafe_allow_html=True,
        )
        palabras = ", ".join(html.escape(str(p)) for p in grupo["palabras"])
        st.markdown(f'<p class="nota">Palabras representativas: {palabras}</p>', unsafe_allow_html=True)


def mostrar_detalle(texto):
    """Detalle técnico, plegado por defecto (para explicar la técnica en la defensa)."""
    with st.expander("Detalle del análisis"):
        limpio = limpiar_texto(texto)
        positivas, negativas, neutras, balance = caracteristicas_lexico([limpio])[0]
        st.text(f"Texto procesado: {limpio}")
        st.markdown(
            f'<p class="nota">El léxico detectó {int(positivas)} palabras positivas, '
            f"{int(negativas)} negativas y {int(neutras)} neutras (balance {int(balance)}). "
            "Una negación como «no» o «sin» invierte la palabra que la sigue.</p>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Encabezado y carga
# ---------------------------------------------------------------------------
st.title("Análisis de opiniones sobre audífonos")
st.markdown(
    '<p class="nota">Clasifica el sentimiento de una reseña y la ubica en un grupo de '
    "opiniones similares. Proyecto final de Inteligencia Artificial, UTESA.</p>",
    unsafe_allow_html=True,
)

try:
    modelo, preparacion, prueba, evaluacion = cargar_recursos()
except FileNotFoundError:
    st.error("No se encontró el modelo entrenado. Ejecuta primero: python src/sentimientos.py")
    st.stop()
except Exception as error:  # cualquier otro problema de carga: avisar sin cerrar
    st.error(f"No se pudieron cargar los recursos: {error}")
    st.stop()

pestana_analisis, pestana_eval, pestana_grupos, pestana_datos, pestana_chat = st.tabs(
    ["Analizar", "Evaluación", "Grupos", "Datos", "Chatbot"]
)

# ---------------------------------------------------------------------------
# Pestaña 1: analizar una opinión
# ---------------------------------------------------------------------------
with pestana_analisis:
    izquierda, derecha = st.columns([5, 6], gap="large")

    with izquierda:
        st.text_area(
            "Escribe una opinión sobre unos audífonos",
            key="texto",
            height=150,
            placeholder="Por ejemplo: La batería dura mucho y son muy cómodos.",
        )
        st.selectbox(
            "O carga un ejemplo",
            list(EJEMPLOS),
            index=None,
            placeholder="Elegir un ejemplo",
            key="ejemplo",
            on_change=cargar_ejemplo,
        )
        b1, b2, _ = st.columns([1, 1, 2])
        analizar = b1.button("Analizar", type="primary")
        b2.button("Limpiar", on_click=limpiar_campo)

    with derecha:
        if not analizar:
            st.markdown(
                '<p class="nota">El resultado aparecerá aquí.</p>',
                unsafe_allow_html=True,
            )
        else:
            texto = st.session_state["texto"]
            try:
                resultado = predecir_sentimiento(modelo, texto)
            except ValueError as aviso:
                # Entrada inválida: se explica qué corregir y la aplicación sigue abierta
                st.warning(str(aviso))
            except Exception:
                st.error("Ocurrió un problema al analizar. Intenta con otra opinión.")
            else:
                mostrar_resultado(resultado)
                mostrar_grupo(texto)
                mostrar_detalle(texto)

# ---------------------------------------------------------------------------
# Pestaña 2: evaluación con los 30 reservados
# ---------------------------------------------------------------------------
with pestana_eval:
    st.subheader("Evaluación con los 30 casos reservados")
    st.markdown(
        '<p class="nota aparte">El modelo se entrenó solo con los 90 registros de preparación. '
        "Los 30 reservados no se usaron para ajustarlo.</p>",
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Mal clasificados", f"{evaluacion['errores']} de {evaluacion['total']}")
    m2.metric("Porcentaje de error", f"{evaluacion['porcentaje_error']} %")
    m3.metric("Límite definido antes de probar", f"{evaluacion['umbral']} %")

    clase = "ok" if evaluacion["estado"] == "Dentro del límite" else "revisar"
    st.markdown(
        f'<p>Estado: <span class="estado {clase}">{evaluacion["estado"]}</span></p>',
        unsafe_allow_html=True,
    )
    maximo = int(UMBRAL_ERROR * evaluacion["total"] / 100)
    st.markdown(
        f'<p class="nota">Con 90 ejemplos de entrenamiento y tres clases, se aceptan hasta '
        f"{maximo} errores en {evaluacion['total']} casos.</p>",
        unsafe_allow_html=True,
    )

    with st.expander("Matriz de confusión"):
        st.caption("Filas: sentimiento real. Columnas: sentimiento predicho.")
        st.dataframe(evaluacion["matriz_confusion"])
    with st.expander("Casos mal clasificados"):
        if evaluacion["casos_mal_clasificados"].empty:
            st.write("No hubo errores.")
        else:
            st.dataframe(evaluacion["casos_mal_clasificados"])

# ---------------------------------------------------------------------------
# Pestaña 3: clustering (grupos de opiniones parecidas)
# ---------------------------------------------------------------------------
with pestana_grupos:
    st.subheader("Grupos de opiniones parecidas")
    try:
        modelo_cl, grupos_90, grupos_30 = cargar_recursos_clustering()
    except FileNotFoundError:
        st.info("Aún no hay modelo de clustering. Ejecuta: python src/clustering.py")
    except Exception as error:
        st.error(f"No se pudo cargar el clustering: {error}")
    else:
        info = modelo_cl.info_clustering_
        st.markdown(
            f'<p class="nota aparte">K-Means descubrió {info["n_clusters"]} grupos usando solo el texto '
            "de los 90 registros de preparación (sin mirar el sentimiento ni el tema). Los 30 reservados "
            "solo se ubican en un grupo; no se usaron para ajustar nada.</p>",
            unsafe_allow_html=True,
        )
        tabla = resumen_clusters(modelo_cl)
        tabla["textos_reservados"] = [int((grupos_30 == g).sum()) for g in tabla["grupo"]]
        tabla = tabla.rename(columns={
            "grupo": "Grupo", "tema": "Tema", "textos": "Textos (90)",
            "textos_reservados": "Textos (30)", "palabras_representativas": "Palabras representativas",
        })
        st.dataframe(
            tabla[["Grupo", "Tema", "Textos (90)", "Textos (30)", "Palabras representativas"]],
            hide_index=True,
        )
        st.pyplot(figura_clusters(modelo_cl, preparacion["texto_limpio"], marcar=prueba["texto_limpio"]))

        with st.expander("Calidad del agrupamiento"):
            c1, c2 = st.columns(2)
            c1.metric("Estabilidad entre semillas", info["estabilidad_ari"])
            c2.metric("Silueta (TF-IDF, coseno)", info["silueta_tfidf_coseno"])
            st.markdown(
                '<p class="nota">No existe una "respuesta correcta" en clustering, por eso no hay precisión. '
                "La estabilidad (1 = siempre los mismos grupos al repetir con otra semilla) indica que los "
                "grupos no son azar. La silueta es baja (cerca de 0 = grupos que se tocan): con 90 reseñas "
                "cortas los temas se mezclan, y los grupos marcados «Mixto» lo reflejan.</p>",
                unsafe_allow_html=True,
            )
        with st.expander("Qué hay dentro de cada grupo (solo para interpretar)"):
            st.caption("Filas: grupo. Columnas: tema de referencia del dataset. No se usó para agrupar.")
            st.dataframe(cruzar_con_columna(grupos_90, preparacion["tema_referencia"]))
            elegido = st.selectbox("Ver opiniones de un grupo", sorted(modelo_cl.descripcion_))
            st.dataframe(
                preparacion.loc[grupos_90 == elegido, ["producto", "opinion"]], hide_index=True
            )

# ---------------------------------------------------------------------------
# Pestaña 4: los datos separados
# ---------------------------------------------------------------------------
with pestana_datos:
    st.subheader("Dataset de 120 opiniones simuladas")
    st.markdown(
        f'<p class="nota">Reseñas simuladas sobre audífonos de modelos reales: '
        f"{len(preparacion)} para preparación y {len(prueba)} reservadas para la prueba.</p>",
        unsafe_allow_html=True,
    )
    conjunto = st.radio(
        "Conjunto", ["Preparación (90)", "Prueba reservada (30)"],
        horizontal=True, label_visibility="collapsed",
    )
    tabla = preparacion if conjunto.startswith("Preparación") else prueba
    st.dataframe(tabla.drop(columns=["texto_limpio"]))

# ---------------------------------------------------------------------------
# Pestaña 5: Chatbot
# ---------------------------------------------------------------------------

from chatbot import ChatbotResenas

@st.cache_resource
def cargar_bot():
    return ChatbotResenas()

with pestana_chat:
    if pregunta := st.chat_input("Pregunta sobre las reseñas"):
        r = cargar_bot().responder(pregunta)
        st.write(r["respuesta"])
        for e in r["evidencia"]:
            st.caption(f'{e["producto"]} · {e["sentimiento"]} · {e["calificacion"]}/5')
            st.write(f'“{e["opinion"]}”')