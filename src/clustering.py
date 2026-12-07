# -*- coding: utf-8 -*-
"""
PERSONA 2 - Clustering de textos (agrupar opiniones parecidas, SIN etiquetas).

Técnica: TF-IDF (texto -> números) + LSA (TruncatedSVD, comprime el TF-IDF a pocas
dimensiones "de tema") + K-Means (agrupa).

Reglas del proyecto que cumple este módulo:
  - NO se usa 'sentimiento' ni 'tema_referencia' como variables de entrada.
    El modelo solo ve el texto vectorizado. 'tema_referencia' se usa DESPUÉS de
    entrenar, únicamente para ayudar a ponerle nombre a cada grupo (interpretación).
  - El modelo se ajusta SOLO con los 90 registros de preparación. Los 30 reservados
    solo se ASIGNAN a un grupo (para mostrar tamaños); ninguna decisión (k, parámetros)
    se tomó mirándolos.
  - En clustering no hay "accuracy": no existe una respuesta correcta. Se evalúa con
    silueta, estabilidad entre semillas, tamaños e interpretación de las palabras.

Decisiones de diseño (todas tomadas con los 90; estabilidad = ARI medio entre 10 semillas):
  - LSA antes de K-Means: es la decisión que más importa. Con TF-IDF crudo los grupos
    cambian de semilla en semilla (estabilidad 0.32-0.47); con LSA suben a ~0.90.
  - n_componentes = n_clusters (mínimo razonable: k-1 dimensiones para separar k grupos).
  - Se excluyen palabras funcionales ('no', 'pero', 'muy'...). El preprocesamiento las
    conserva a propósito para SENTIMIENTOS, pero para agrupar por TEMA son ruido. Efecto
    medido: la estabilidad queda igual (0.90 vs 0.89) y la silueta sube un poco
    (0.064 -> 0.076); la mejora real es que las palabras representativas de cada grupo
    dejan de ser 'no', 'pero', 'mas'.
  - min_df=2 / max_df=0.8: se ignoran palabras que aparecen en un solo texto (no pueden
    formar un grupo) y las que aparecen en casi todos (no distinguen nada).
  - k=5: valor por defecto del enunciado. Las métricas NO señalan un k único (entre k=4 y
    k=7 la estabilidad es similar, ver explorar_k); se mantiene 5 porque da grupos de
    tamaño razonable (>= 14 textos) y cada uno se puede interpretar como un tema distinto.

Uso desde la terminal:
    python src/clustering.py            -> entrena con los 90, guarda modelo y gráfico
    python src/clustering.py --explorar -> además compara varios valores de k (informe)
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

from preprocesamiento import PALABRAS_A_CONSERVAR, RAIZ, cargar_particiones, limpiar_texto

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
N_CLUSTERS = 5
SEMILLA = 42
RUTA_MODELO_CLUSTERING = RAIZ / "models" / "modelo_clustering.joblib"
RUTA_GRAFICO = RAIZ / "docs" / "clusters.png"

# Palabras que no ayudan a distinguir TEMAS (negaciones, intensidad, conectores).
STOPWORDS_CLUSTERING = sorted(PALABRAS_A_CONSERVAR | {"aunque", "casi"})

# Nombres legibles para 'tema_referencia' (solo para interpretar, nunca como entrada).
TEMAS_LEGIBLES = {
    "bateria": "Batería",
    "cancelacion_ruido": "Cancelación de ruido",
    "comodidad": "Comodidad",
    "conectividad": "Conectividad",
    "durabilidad": "Durabilidad",
    "microfono": "Micrófono",
    "precio": "Precio",
    "sonido": "Calidad de sonido",
}
PUREZA_MINIMA = 0.5  # un grupo solo recibe el nombre de un tema si >= 50 % coincide


# ---------------------------------------------------------------------------
# Construcción del flujo
# ---------------------------------------------------------------------------
def _construir_flujo(n_clusters, semilla=SEMILLA):
    """TF-IDF -> LSA -> normalizar -> K-Means, todo en un Pipeline (se ajusta junto)."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(min_df=2, max_df=0.8, stop_words=STOPWORDS_CLUSTERING)),
        ("svd", TruncatedSVD(n_components=n_clusters, random_state=semilla)),
        ("norm", Normalizer()),  # longitud 1: K-Means agrupa por "dirección" (similitud coseno)
        ("kmeans", KMeans(n_clusters=n_clusters, n_init=20, random_state=semilla)),
    ])


# ---------------------------------------------------------------------------
# Entrenamiento (solo con los 90)
# ---------------------------------------------------------------------------
def entrenar_clustering(X_train, n_clusters=N_CLUSTERS, temas_interpretacion=None):
    """
    Entrena TF-IDF + LSA + K-Means.

    X_train: textos ya limpios (columna 'texto_limpio' de los 90). Es lo ÚNICO que ve el modelo.
    temas_interpretacion: (opcional) 'tema_referencia' de los 90. NO entra al modelo: se usa
        después de ajustar, solo para nombrar los grupos y medir cuánto coinciden con los temas.
    """
    X_train = pd.Series(list(X_train))
    # Un texto cuyas palabras son todas raras (o excluidas) queda como vector de ceros y
    # K-Means lo metería en un grupo al azar: se deja fuera del ajuste y se informa.
    conocido = _tiene_palabras_conocidas(X_train)
    sin_palabras = int((~conocido).sum())
    if temas_interpretacion is not None:  # misma máscara para que sigan alineados fila a fila
        temas_interpretacion = pd.Series(list(temas_interpretacion))[conocido].reset_index(drop=True)
    X_train = X_train[conocido].reset_index(drop=True)
    flujo = _construir_flujo(n_clusters).fit(X_train)

    etiquetas = flujo.named_steps["kmeans"].labels_
    matriz = flujo.named_steps["tfidf"].transform(X_train)
    espacio = flujo[:-1].transform(X_train)  # espacio LSA normalizado

    # Palabras de cada grupo: peso TF-IDF promedio de sus textos
    flujo.centroides_tfidf_ = np.vstack([
        np.asarray(matriz[etiquetas == c].mean(axis=0)).ravel() for c in range(n_clusters)
    ])
    # Proyección a 2D para el gráfico (solo visualización, no afecta a los grupos)
    flujo.proyeccion_2d_ = PCA(n_components=2, random_state=SEMILLA).fit(espacio)

    # Calidad (calculada solo con los 90)
    flujo.info_clustering_ = {
        "n_clusters": n_clusters,
        "n_textos": len(X_train),
        "textos_sin_palabras_conocidas": sin_palabras,
        "tamanos": np.bincount(etiquetas, minlength=n_clusters).tolist(),
        "silueta_espacio_lsa": round(float(silhouette_score(espacio, etiquetas)), 3),
        "silueta_tfidf_coseno": round(float(silhouette_score(matriz, etiquetas, metric="cosine")), 3),
        "estabilidad_ari": estabilidad(X_train, n_clusters),
    }

    flujo.descripcion_ = _nombrar_clusters(describir_clusters(flujo), etiquetas, temas_interpretacion)
    return flujo


def _tiene_palabras_conocidas(X):
    """Máscara: True si el texto tiene al menos una palabra del vocabulario del clustering."""
    vocab = TfidfVectorizer(min_df=2, max_df=0.8, stop_words=STOPWORDS_CLUSTERING).fit(X)
    return vocab.transform(X).getnnz(axis=1) > 0


def estabilidad(X_train, n_clusters=N_CLUSTERS, repeticiones=10):
    """
    Estabilidad: se repite el entrenamiento con 10 semillas distintas y se compara cuánto
    coinciden los grupos entre sí (ARI: 1 = idénticos, ~0 = al azar). Un clustering que cambia
    con cada semilla no descubre nada: es ruido.
    """
    etiquetas = [
        _construir_flujo(n_clusters, semilla=s).fit(X_train).named_steps["kmeans"].labels_
        for s in range(repeticiones)
    ]
    pares = [adjusted_rand_score(etiquetas[i], etiquetas[j])
             for i in range(repeticiones) for j in range(i + 1, repeticiones)]
    return round(float(np.mean(pares)), 2)


def explorar_k(X_train, rango=range(2, 9)):
    """
    Tabla para el informe: cómo se comporta cada k (SOLO con los 90).
    Se usa la silueta en el espacio TF-IDF (igual para todos los k). La silueta del espacio LSA
    NO se compara entre k porque ahí el número de dimensiones cambia con k. La silueta tiende a
    subir al aumentar k, por eso se lee junto con la estabilidad y con el tamaño del grupo más
    pequeño (grupos de 3-4 textos no son un 'tema').
    """
    filas = []
    for k in rango:
        info = entrenar_clustering(X_train, n_clusters=k).info_clustering_
        filas.append({"k": k, "silueta_tfidf": info["silueta_tfidf_coseno"],
                      "estabilidad_ari": info["estabilidad_ari"],
                      "grupo_mas_chico": min(info["tamanos"])})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Descripción de los grupos
# ---------------------------------------------------------------------------
def describir_clusters(modelo, vectorizador=None, n_palabras=7):
    """
    Palabras más representativas de cada grupo: las de mayor peso TF-IDF promedio entre los
    textos del grupo. Devuelve {numero_de_grupo: [palabra, ...]}.
    'vectorizador' es opcional: por defecto se usa el TF-IDF del propio modelo.
    """
    tfidf = vectorizador if vectorizador is not None else modelo.named_steps["tfidf"]
    vocabulario = tfidf.get_feature_names_out()
    resultado = {}
    for c, pesos in enumerate(modelo.centroides_tfidf_):
        orden = pesos.argsort()[::-1][:n_palabras]
        resultado[c] = [str(vocabulario[j]) for j in orden if pesos[j] > 0]
    return resultado


def _nombrar_clusters(palabras_por_grupo, etiquetas, temas):
    """
    Pone nombre a cada grupo. Con 'temas' (tema_referencia, solo interpretación): si >= 50 %
    de los textos del grupo comparten tema, el grupo toma ese nombre; si no, es 'Mixto' (no se
    inventa un tema que los datos no respaldan). Sin 'temas': se nombra con sus 3 palabras top.
    """
    temas = None if temas is None else pd.Series(list(temas))
    descripcion = {}
    for c, palabras in palabras_por_grupo.items():
        miembros = np.where(etiquetas == c)[0]
        info = {"palabras": palabras, "tamano": int(len(miembros)),
                "tema_dominante": None, "pureza": None}
        nombre = ", ".join(palabras[:3])
        if temas is not None:
            del_grupo = temas.iloc[miembros]
            conteo = del_grupo[del_grupo != "sin_dato"].value_counts()
            if len(conteo):
                dominante, n = conteo.index[0], int(conteo.iloc[0])
                pureza = round(n / len(miembros), 2)
                info.update(tema_dominante=dominante, pureza=pureza)
                legible = TEMAS_LEGIBLES.get(dominante, dominante)
                nombre = legible if pureza >= PUREZA_MINIMA else f"Mixto, predomina {legible.lower()}"
        info["tema"] = nombre
        descripcion[c] = info
    # Dos grupos con el mismo nombre confunden: se distinguen con su palabra principal
    repetidos = pd.Series([d["tema"] for d in descripcion.values()]).duplicated(keep=False).tolist()
    for d, rep in zip(descripcion.values(), repetidos):
        if rep:
            d["tema"] = f"{d['tema']} ({d['palabras'][0]})"
    return descripcion


# ---------------------------------------------------------------------------
# Asignación (la usa la interfaz)
# ---------------------------------------------------------------------------
_MODELO_EN_MEMORIA = None


def cargar_modelo_clustering(ruta=RUTA_MODELO_CLUSTERING):
    return joblib.load(ruta)


def guardar_modelo_clustering(modelo, ruta=RUTA_MODELO_CLUSTERING):
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, ruta)


def asignar_cluster(texto, modelo=None):
    """
    Contrato con la interfaz (app/app.py):
        devuelve {"cluster": int, "tema": str, "palabras": [str, ...], "similitud": float}
    Si el texto no contiene NINGUNA palabra que el modelo conozca, no se inventa un grupo:
    devuelve "cluster": None y "tema": "Sin grupo claro".
    Si el modelo no está entrenado lanza FileNotFoundError (la interfaz lo captura).
    """
    global _MODELO_EN_MEMORIA
    if modelo is None:
        if _MODELO_EN_MEMORIA is None:
            _MODELO_EN_MEMORIA = cargar_modelo_clustering()
        modelo = _MODELO_EN_MEMORIA

    limpio = limpiar_texto(texto)
    if modelo.named_steps["tfidf"].transform([limpio]).nnz == 0:
        return {"cluster": None, "tema": "Sin grupo claro", "palabras": [], "similitud": 0.0}

    punto = modelo[:-1].transform([limpio])[0]
    grupo = int(modelo.named_steps["kmeans"].predict(punto.reshape(1, -1))[0])
    centro = modelo.named_steps["kmeans"].cluster_centers_[grupo]
    similitud = float(punto @ centro / (np.linalg.norm(punto) * np.linalg.norm(centro)))
    d = modelo.descripcion_[grupo]
    return {"cluster": grupo, "tema": d["tema"], "palabras": d["palabras"],
            "similitud": round(max(similitud, 0.0) * 100, 1)}


def etiquetar(modelo, textos):
    """Grupo de cada texto (para tablas y gráficos). Textos sin palabras conocidas -> -1."""
    textos = pd.Series(list(textos))
    conocido = (modelo.named_steps["tfidf"].transform(textos).getnnz(axis=1) > 0)
    etiquetas = np.full(len(textos), -1)
    if conocido.any():
        etiquetas[conocido] = modelo.predict(textos[conocido])
    return etiquetas


# ---------------------------------------------------------------------------
# Interpretación y visualización
# ---------------------------------------------------------------------------
def resumen_clusters(modelo, etiquetas=None):
    """Tabla de grupos: nombre, tamaño y palabras representativas (para informe e interfaz)."""
    filas = []
    for c, d in modelo.descripcion_.items():
        filas.append({"grupo": c, "tema": d["tema"],
                      "textos": d["tamano"] if etiquetas is None else int((etiquetas == c).sum()),
                      "palabras_representativas": ", ".join(d["palabras"]),
                      "tema_dominante": d["tema_dominante"], "pureza": d["pureza"]})
    return pd.DataFrame(filas)


def cruzar_con_columna(etiquetas, columna):
    """
    Tabla grupo x columna (p. ej. 'tema_referencia' o 'sentimiento'). SOLO para interpretar:
    ver qué hay dentro de cada grupo. Nunca se usa para ajustar nada.
    """
    return pd.crosstab(pd.Series(etiquetas, name="grupo"), pd.Series(list(columna), name=columna.name))


def graficar_clusters(modelo, X, ruta=RUTA_GRAFICO, marcar=None):
    """
    Guarda un PNG: a la izquierda los textos en 2D coloreados por grupo, a la derecha el tamaño
    de cada grupo. Los ejes son una proyección (PCA) del espacio LSA: sirven para ver, no para medir.
    'marcar': textos extra (p. ej. los 30 reservados) dibujados con otro símbolo.
    """
    fig = figura_clusters(modelo, X, marcar)
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    return ruta


def figura_clusters(modelo, X, marcar=None):
    """Devuelve la figura de matplotlib (la usa graficar_clusters y la interfaz)."""
    import matplotlib
    from matplotlib.figure import Figure

    X = pd.Series(list(X))
    etiquetas = modelo.predict(X)
    puntos = modelo.proyeccion_2d_.transform(modelo[:-1].transform(X))
    paleta = matplotlib.colormaps["tab10"]
    grupos = sorted(modelo.descripcion_)

    fig = Figure(figsize=(13, 6))
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1]})
    for c in grupos:
        m = etiquetas == c
        ax1.scatter(puntos[m, 0], puntos[m, 1], s=46, color=paleta(c),
                    label=f"G{c}: {modelo.descripcion_[c]['tema']}", edgecolor="white", linewidth=0.6)
    if marcar is not None:
        marcar = pd.Series(list(marcar))
        et_m = etiquetar(modelo, marcar)
        ok = et_m >= 0
        pm = modelo.proyeccion_2d_.transform(modelo[:-1].transform(marcar[ok]))
        ax1.scatter(pm[:, 0], pm[:, 1], s=70, marker="X", color=[paleta(c) for c in et_m[ok]],
                    edgecolor="black", linewidth=0.8, label="Reservados (solo asignados)")
    ax1.set_title("Opiniones agrupadas (proyección 2D del espacio LSA)")
    ax1.set_xlabel("componente 1")
    ax1.set_ylabel("componente 2")
    ax1.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)

    tamanos = [modelo.descripcion_[c]["tamano"] for c in grupos]
    ax2.barh([f"G{c}" for c in grupos], tamanos, color=[paleta(c) for c in grupos])
    for i, t in enumerate(tamanos):
        ax2.text(t + 0.3, i, str(t), va="center", fontsize=9)
    ax2.invert_yaxis()
    ax2.set_title("Textos por grupo (90 de preparación)")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Ejecución desde la terminal
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    preparacion, prueba = cargar_particiones()

    # 1) Entrenamiento: SOLO con el texto limpio de los 90 (tema_referencia solo para nombrar)
    modelo = entrenar_clustering(preparacion["texto_limpio"],
                                 temas_interpretacion=preparacion["tema_referencia"])
    guardar_modelo_clustering(modelo)
    info = modelo.info_clustering_
    print(f"Clustering entrenado con {info['n_textos']} registros ({info['n_clusters']} grupos) -> {RUTA_MODELO_CLUSTERING}")
    print(f"Silueta (espacio LSA): {info['silueta_espacio_lsa']} | silueta (TF-IDF, coseno): {info['silueta_tfidf_coseno']}")
    print(f"Estabilidad entre 10 semillas (ARI, 1 = idéntico): {info['estabilidad_ari']}")
    print("\n=== Grupos (90 de preparación) ===")
    print(resumen_clusters(modelo).to_string(index=False))

    et90 = etiquetar(modelo, preparacion["texto_limpio"])
    print("\n=== Grupo x tema_referencia (solo interpretación) ===")
    print(cruzar_con_columna(et90, preparacion["tema_referencia"]).to_string())
    print("\n=== Grupo x sentimiento (solo interpretación) ===")
    print(cruzar_con_columna(et90, preparacion["sentimiento"]).to_string())

    # 2) Los 30 reservados: SOLO se asignan a un grupo, no intervienen en ninguna decisión
    et30 = etiquetar(modelo, prueba["texto_limpio"])
    print("\n=== 30 reservados: textos asignados a cada grupo ===")
    print(pd.Series(et30).value_counts().sort_index().to_string())

    ruta = graficar_clusters(modelo, preparacion["texto_limpio"], marcar=prueba["texto_limpio"])
    print("\nGráfico guardado en", ruta)

    if "--explorar" in sys.argv:
        print("\n=== Comparación de k (solo con los 90) ===")
        print(explorar_k(preparacion["texto_limpio"]).to_string(index=False))
