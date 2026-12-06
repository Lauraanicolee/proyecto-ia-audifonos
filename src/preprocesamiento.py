# -*- coding: utf-8 -*-
"""
KDD - Etapa de PREPROCESAMIENTO (compartida por Persona 1 y Persona 2).

Qué hace este módulo:
  1. Carga los CSV (el original sucio y los dos ya separados 90 / 30).
  2. Inspecciona la calidad de los datos (nulos, duplicados, categorías raras).
  3. Limpia cada columna (producto, fecha, calificación, tema, texto).
  4. Prepara el texto de la opinión para vectorizarlo (TF-IDF) más adelante.
  5. Valida lo que el usuario escribe en la interfaz.

Regla de oro: aquí solo se aplican REGLAS FIJAS (minúsculas, quitar signos,
quitar stopwords...). No se calcula nada a partir de los datos (medias, vocabulario,
etc.), así que limpiar los 30 reservados con las mismas reglas NO los usa para
ajustar el sistema. El ajuste (TF-IDF, modelos) se hace después, solo con los 90.
"""

import re
import unicodedata
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Rutas (relativas a la raíz del proyecto, funcionan desde cualquier carpeta)
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parents[1]
RUTA_ORIGINAL = RAIZ / "data" / "opiniones_audifonos_sucio.csv"
RUTA_PREPARACION = RAIZ / "data" / "processed" / "preparacion_90.csv"
RUTA_PRUEBA = RAIZ / "data" / "processed" / "prueba_30_reservada.csv"

# ---------------------------------------------------------------------------
# Valores permitidos y catálogo de productos
# ---------------------------------------------------------------------------
SENTIMIENTOS_VALIDOS = {"Positivo", "Neutral", "Negativo"}

PRODUCTOS_CANONICOS = [
    "Sony WH-1000XM5",
    "Apple AirPods Pro 2",
    "JBL Tune 510BT",
    "Anker Soundcore Q30",
    "Razer BlackShark V2 X",
    "HyperX Cloud II",
    "Samsung Galaxy Buds2",
    "Bose QuietComfort 45",
    "Jabra Elite 4",
    "Xiaomi Redmi Buds 4 Pro",
]

# Palabras que NO se deben eliminar aunque estén en la lista de stopwords,
# porque cambian o refuerzan el sentimiento ("no funciona" vs "funciona").
PALABRAS_A_CONSERVAR = {
    "no", "ni", "nunca", "tampoco", "nada", "sin", "muy", "mas", "menos",
    "poco", "mucho", "pero", "sino", "bien", "mal", "demasiado",
}

# Lista de respaldo por si NLTK no tiene descargadas las stopwords
# (por ejemplo, en un computador sin internet).
_STOPWORDS_RESPALDO = {
    "a", "al", "algo", "ante", "con", "contra", "como", "cual", "cuando", "de",
    "del", "desde", "donde", "durante", "e", "el", "ella", "ellas", "ellos",
    "en", "entre", "era", "eran", "es", "esa", "esas", "ese", "eso", "esos",
    "esta", "estaba", "estan", "estar", "estas", "este", "esto", "estos", "fue",
    "ha", "han", "hasta", "hay", "la", "las", "le", "les", "lo", "los", "me",
    "mi", "mis", "o", "os", "otra", "otro", "para", "por", "porque", "que",
    "se", "ser", "si", "sobre", "son", "su", "sus", "te", "tu", "tus", "un",
    "una", "uno", "unos", "unas", "y", "ya", "yo", "he", "tengo", "tiene",
    "tienen", "mas", "pero", "muy", "sin", "no", "ni",
}


# ---------------------------------------------------------------------------
# Funciones auxiliares de texto
# ---------------------------------------------------------------------------
def _quitar_tildes(texto):
    """Quita tildes y diéresis ('batería' -> 'bateria') pero conserva la ñ."""
    texto = texto.replace("ñ", "\x00").replace("Ñ", "\x01")
    descompuesto = unicodedata.normalize("NFD", texto)
    sin_marcas = "".join(c for c in descompuesto if unicodedata.category(c) != "Mn")
    return sin_marcas.replace("\x00", "ñ").replace("\x01", "Ñ")


def _cargar_stopwords():
    """
    Devuelve el conjunto de stopwords en español, sin tildes y sin las palabras
    de negación/intensidad. Usa NLTK si está disponible; si no, la lista de respaldo.
    """
    palabras = None
    try:
        from nltk.corpus import stopwords
        try:
            palabras = set(stopwords.words("spanish"))
        except LookupError:
            import nltk
            nltk.download("stopwords", quiet=True)
            palabras = set(stopwords.words("spanish"))
    except Exception:
        palabras = None  # sin NLTK o sin internet: usamos la lista de respaldo

    if not palabras:
        palabras = set(_STOPWORDS_RESPALDO)

    palabras = {_quitar_tildes(p.lower()) for p in palabras}
    return palabras - PALABRAS_A_CONSERVAR


STOPWORDS = _cargar_stopwords()


def limpiar_texto(texto):
    """
    Convierte una opinión en texto normalizado para vectorizar.
    Pasos: minúsculas -> quitar tildes -> quitar signos y números ->
           separar palabras -> quitar stopwords y palabras de 1 letra.
    Ejemplo: '  LA BATERÍA DURA MUY BIEN!!!  ' -> 'bateria dura muy bien'
    """
    if not isinstance(texto, str):
        return ""
    texto = _quitar_tildes(texto.lower())
    # Nos quedamos solo con letras (incluida la ñ); números y signos se vuelven espacio
    palabras = re.findall(r"[a-zñ]+", texto)
    palabras = [p for p in palabras if len(p) > 1 and p not in STOPWORDS]
    return " ".join(palabras)


def _clave_producto(nombre):
    """Clave para comparar nombres de producto: 'sony wh-1000XM5 ' -> 'sonywh1000xm5'."""
    return re.sub(r"[^a-z0-9]", "", _quitar_tildes(str(nombre).lower()))


_MAPA_PRODUCTOS = {_clave_producto(p): p for p in PRODUCTOS_CANONICOS}


def normalizar_producto(nombre):
    """Devuelve el nombre canónico del producto; si no lo reconoce, lo deja limpio."""
    if not isinstance(nombre, str) or not nombre.strip():
        return None
    return _MAPA_PRODUCTOS.get(_clave_producto(nombre), " ".join(nombre.split()))


def _parsear_fecha(valor):
    """Convierte fechas en formatos mezclados (dd/mm/aaaa, aaaa-mm-dd, dd-mm-aaaa)."""
    if not isinstance(valor, str) or not valor.strip():
        return pd.NaT
    valor = valor.strip()
    for formato in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            return pd.to_datetime(valor, format=formato)
        except (ValueError, TypeError):
            continue
    return pd.NaT  # formato desconocido: se marca como faltante, no se inventa


# ---------------------------------------------------------------------------
# Carga e inspección
# ---------------------------------------------------------------------------
def cargar_datos(ruta=RUTA_ORIGINAL):
    """Carga un CSV tal cual, sin modificarlo (para inspeccionar el dato sucio)."""
    return pd.read_csv(ruta, encoding="utf-8")


def resumen_calidad(df):
    """
    Diagnóstico de calidad de los datos. Los duplicados se buscan sobre el texto
    normalizado (no sobre el id, que siempre es distinto).
    """
    texto_norm = df["opinion"].apply(limpiar_texto)
    productos = df["producto"].apply(normalizar_producto)
    return {
        "filas": len(df),
        "columnas": list(df.columns),
        "nulos": df.isna().sum().to_dict(),
        "duplicados_por_id": int(df["id"].duplicated().sum()),
        "duplicados_por_texto": int(texto_norm.duplicated().sum()),
        "variantes_de_nombre_de_producto": int(df["producto"].nunique()),
        "productos_distintos_reales": int(productos.nunique()),
        "productos_no_reconocidos": sorted(
            set(productos.dropna()) - set(PRODUCTOS_CANONICOS)
        ),
        "sentimientos": df["sentimiento"].value_counts(dropna=False).to_dict(),
    }


# ---------------------------------------------------------------------------
# Limpieza completa de un DataFrame
# ---------------------------------------------------------------------------
def limpiar_dataframe(df):
    """
    Aplica todas las reglas de limpieza y devuelve un DataFrame nuevo.
    No modifica el original. Se usa igual para los 90 y para los 30.

    Decisiones (deben ir en el informe):
      - producto: se unifica el nombre (mayúsculas, espacios, guiones).
      - fecha: se unifican los formatos; si falta queda vacía (NaT), no se inventa.
      - calificacion: se deja vacía si falta. NO se usa como variable del modelo,
        porque revela el sentimiento (5 = positivo, 2 = negativo...).
      - tema_referencia: si falta se marca 'sin_dato'. Solo sirve para interpretar.
      - opinion: se conserva el texto original y se crea 'texto_limpio' para el modelo.
    """
    limpio = df.copy()

    limpio["producto"] = limpio["producto"].apply(normalizar_producto)
    limpio["opinion"] = limpio["opinion"].astype(str).str.strip()
    limpio["texto_limpio"] = limpio["opinion"].apply(limpiar_texto)
    limpio["fecha"] = limpio["fecha"].apply(_parsear_fecha)
    limpio["calificacion"] = pd.to_numeric(limpio["calificacion"], errors="coerce").astype("Int64")
    limpio["sentimiento"] = limpio["sentimiento"].astype(str).str.strip().str.capitalize()
    limpio["tema_referencia"] = (
        limpio["tema_referencia"].fillna("sin_dato").astype(str).str.strip().str.lower()
    )
    limpio["uso_declarado"] = limpio["uso_declarado"].fillna("sin_dato").astype(str).str.strip().str.lower()

    # Verificaciones: si algo está mal, que falle aquí y no más adelante
    invalidos = set(limpio["sentimiento"]) - SENTIMIENTOS_VALIDOS
    if invalidos:
        raise ValueError(f"Sentimientos no válidos en los datos: {invalidos}")
    if (limpio["texto_limpio"] == "").any():
        raise ValueError("Hay opiniones que quedaron vacías después de limpiar.")

    columnas = ["id", "producto", "opinion", "texto_limpio", "calificacion",
                "fecha", "sentimiento", "tema_referencia", "uso_declarado"]
    return limpio[columnas]


def cargar_particiones():
    """
    Carga y limpia los dos conjuntos ya separados.
    Devuelve (preparacion_90, prueba_30). Comprueba que la separación sea correcta.
    """
    preparacion = limpiar_dataframe(cargar_datos(RUTA_PREPARACION))
    prueba = limpiar_dataframe(cargar_datos(RUTA_PRUEBA))

    if len(preparacion) != 90 or len(prueba) != 30:
        raise ValueError(f"Tamaños inesperados: {len(preparacion)} y {len(prueba)} (deben ser 90 y 30).")
    if set(preparacion["id"]) & set(prueba["id"]):
        raise ValueError("Hay registros repetidos entre preparación y prueba.")
    if set(prueba["sentimiento"]) != SENTIMIENTOS_VALIDOS:
        raise ValueError("La prueba no contiene las tres categorías de sentimiento.")
    return preparacion, prueba


# ---------------------------------------------------------------------------
# Validación de la entrada del usuario (la usa la interfaz)
# ---------------------------------------------------------------------------
MIN_CARACTERES = 10
MAX_CARACTERES = 500


def validar_entrada(texto):
    """
    Revisa lo que escribió el usuario en la interfaz.
    Devuelve (es_valida, mensaje). Nunca lanza errores: así la aplicación no se cierra.
    """
    if texto is None or not isinstance(texto, str) or not texto.strip():
        return False, "Escribe una opinión sobre los audífonos."
    t = texto.strip()
    if len(t) < MIN_CARACTERES:
        return False, f"La opinión es muy corta (mínimo {MIN_CARACTERES} caracteres)."
    if len(t) > MAX_CARACTERES:
        return False, f"La opinión es muy larga (máximo {MAX_CARACTERES} caracteres)."
    letras = sum(c.isalpha() for c in t)
    if letras / len(t) < 0.5:
        return False, "La opinión tiene demasiados números o símbolos. Escribe una frase normal."
    if len(limpiar_texto(t).split()) < 2:
        return False, "No se reconocen suficientes palabras. Describe tu experiencia con más detalle."
    return True, ""
