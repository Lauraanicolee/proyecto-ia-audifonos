# -*- coding: utf-8 -*-
"""
PERSONA 1 - Análisis de sentimientos (Positivo / Neutral / Negativo).

Técnica: TF-IDF (representa cada opinión como números) + 4 características de un
pequeño léxico de opinión con manejo de negación + Regresión Logística (aprende qué
palabras y señales empujan hacia cada sentimiento).

Reglas del proyecto que cumple este módulo:
  - El modelo se entrena y se ajusta SOLO con los 90 registros de preparación.
  - Los parámetros (C, n-gramas) se eligen con validación cruzada DENTRO de los 90.
  - Los 30 reservados solo se usan en la evaluación final (evaluar_sentimientos).
  - El umbral de error se define aquí, ANTES de evaluar, y queda en el historial de Git.

Uso desde la terminal:
    python src/sentimientos.py                    -> entrena con los 90 y guarda el modelo
    python src/sentimientos.py --evaluar-final    -> evalúa UNA vez con los 30 reservados
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from preprocesamiento import RAIZ, cargar_particiones, limpiar_texto, validar_entrada

# ---------------------------------------------------------------------------
# UMBRAL DE ERROR (definido ANTES de evaluar con los 30 reservados)
# ---------------------------------------------------------------------------
# Métrica: porcentaje de opiniones mal clasificadas en los 30 casos reservados.
# Límite: 20 % (máximo 6 errores de 30).
# Justificación: el modelo se entrena con solo 90 ejemplos y debe distinguir tres
# clases (incluida la "Neutral", la más ambigua); cada error en 30 casos pesa
# 3,3 puntos porcentuales. Un 20 % es exigente pero realista para este tamaño.
UMBRAL_ERROR = 20.0  # porcentaje

ETIQUETAS = ["Positivo", "Neutral", "Negativo"]
RUTA_MODELO = RAIZ / "models" / "modelo_sentimientos.joblib"


# ---------------------------------------------------------------------------
# Léxico de opinión (vocabulario GENERAL del español, sin tildes)
# ---------------------------------------------------------------------------
# Con solo 90 ejemplos, el modelo no alcanza a aprender palabras de opinión que
# aparecen pocas veces. Este léxico aporta conocimiento general del idioma. Es una
# lista escrita a mano con palabras comunes de opinión; NO se extrajo de los 30
# reservados. Debe poder explicarse en la defensa (criterio 7).
PALABRAS_POSITIVAS = set("""
bien buen buena buenas bueno buenos excelente excelentes perfecto perfectos perfecta
increible genial mejor mejores comodo comodos comoda claro clara claros estable rapido
rapida resistente resistentes robusto solido sorprendente impresionante encanta
encantado recomiendo vale valen util ideal fantastico gusta satisfecho agradable
agradables practico
""".split())

PALABRAS_NEGATIVAS = set("""
mal mala malas malo malos pesimo terrible decepcionante decepcion rompio rompe roto rota
fallo falla fallan defecto problema problemas molesto molesta molestan incomodo incomodos
incomoda duelen dolor aprietan lastiman desconecta desconectan pierde pierdo flojo floja
fragil caro caros demasiado devolver peor lento lenta deficiente limitado limitada
decepciono
""".split())

PALABRAS_NEUTRAS = set("""
pero aunque regular normal cumplen cumple basico basica correcto correcta aceptable
justo justa suficiente
""".split())

NEGADORES = {"no", "ni", "nunca", "jamas", "tampoco", "sin"}
NOMBRES_CARACTERISTICAS_LEXICO = ["lex_positivas", "lex_negativas", "lex_neutras", "lex_balance"]


def caracteristicas_lexico(textos):
    """
    Convierte cada texto limpio en 4 números:
      positivas, negativas, neutras y balance (positivas - negativas).
    Manejo de negación: si una palabra de opinión viene precedida (en las 2 palabras
    anteriores) por 'no', 'ni', 'nunca', 'sin'..., su polaridad se invierte.
    Ejemplo: 'no funciona bien' -> 'bien' es positiva pero está negada -> cuenta negativa.
    """
    filas = []
    for texto in textos:
        palabras = texto.split()
        positivas = negativas = neutras = 0
        for i, palabra in enumerate(palabras):
            negada = any(w in NEGADORES for w in palabras[max(0, i - 2):i])
            if palabra in PALABRAS_POSITIVAS:
                if negada:
                    negativas += 1
                else:
                    positivas += 1
            elif palabra in PALABRAS_NEGATIVAS:
                if negada:
                    positivas += 1
                else:
                    negativas += 1
            if palabra in PALABRAS_NEUTRAS:
                neutras += 1
        filas.append([positivas, negativas, neutras, positivas - negativas])
    return np.array(filas, dtype=float)


# ---------------------------------------------------------------------------
# Entrenamiento (solo con los 90)
# ---------------------------------------------------------------------------
def entrenar_sentimientos(X_train, y_train):
    """
    Entrena el clasificador de sentimientos.

    X_train: textos ya limpios (columna 'texto_limpio' de los 90).
    y_train: sentimiento real de cada texto.

    El TfidfVectorizer y la Regresión Logística van dentro de un Pipeline, de modo
    que el vocabulario y los pesos TF-IDF se calculan únicamente con los textos de
    entrenamiento. Para elegir los parámetros se usa validación cruzada de 5
    particiones sobre los 90; los 30 reservados no intervienen.
    """
    flujo = Pipeline([
        # Dos grupos de características que se unen en una sola tabla de números:
        ("caracteristicas", FeatureUnion([
            ("tfidf", TfidfVectorizer()),                          # palabras del texto
            ("lexico", FunctionTransformer(caracteristicas_lexico)),  # señales del léxico
        ])),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])
    rejilla = {
        "caracteristicas__tfidf__ngram_range": [(1, 1), (1, 2)],  # palabras sueltas o pares
        "clf__C": [0.1, 1, 10, 100],                               # fuerza de regularización
    }
    validacion = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    busqueda = GridSearchCV(flujo, rejilla, cv=validacion, scoring="accuracy")
    busqueda.fit(X_train, y_train)

    modelo = busqueda.best_estimator_
    # Guardamos info de la validación cruzada para el informe (calculada solo con los 90)
    modelo.info_validacion_ = {
        "mejores_parametros": busqueda.best_params_,
        "error_validacion_cruzada_pct": round((1 - busqueda.best_score_) * 100, 1),
    }
    return modelo


# ---------------------------------------------------------------------------
# Evaluación final (SOLO con los 30 reservados, una vez)
# ---------------------------------------------------------------------------
def evaluar_sentimientos(modelo, X_test, y_test, textos_originales=None):
    """
    Calcula el porcentaje de casos mal clasificados con los 30 reservados y
    lo compara con UMBRAL_ERROR.

    Devuelve un diccionario con: errores, total, porcentaje_error, umbral,
    estado ('Dentro del límite' o 'Revisar'), matriz de confusión y la lista de
    casos mal clasificados (para explicar los errores; no se ocultan).
    """
    predicho = modelo.predict(X_test)
    real = pd.Series(list(y_test))
    mal = [i for i, (r, p) in enumerate(zip(real, predicho)) if r != p]

    total = len(real)
    porcentaje = round(100 * len(mal) / total, 1)
    estado = "Dentro del límite" if porcentaje <= UMBRAL_ERROR else "Revisar"

    detalle = pd.DataFrame({
        "opinion": [(textos_originales[i] if textos_originales is not None else list(X_test)[i]) for i in mal],
        "real": [real[i] for i in mal],
        "predicho": [predicho[i] for i in mal],
    })
    matriz = pd.DataFrame(
        confusion_matrix(real, predicho, labels=ETIQUETAS),
        index=[f"real_{e}" for e in ETIQUETAS],
        columns=[f"pred_{e}" for e in ETIQUETAS],
    )
    return {
        "errores": len(mal),
        "total": total,
        "porcentaje_error": porcentaje,
        "umbral": UMBRAL_ERROR,
        "estado": estado,
        "matriz_confusion": matriz,
        "casos_mal_clasificados": detalle,
    }


# ---------------------------------------------------------------------------
# Predicción para la interfaz
# ---------------------------------------------------------------------------
def predecir_sentimiento(modelo, texto):
    """
    Recibe lo que escribió el usuario y devuelve el sentimiento con su confianza.
    Lanza ValueError con un mensaje amable si la entrada no es válida; la interfaz
    debe capturarlo y mostrarlo sin cerrar la aplicación.
    """
    es_valida, mensaje = validar_entrada(texto)
    if not es_valida:
        raise ValueError(mensaje)

    texto_limpio = limpiar_texto(texto)
    probabilidades = modelo.predict_proba([texto_limpio])[0]
    por_clase = dict(zip(modelo.classes_, probabilidades))
    sentimiento = max(por_clase, key=por_clase.get)
    return {
        "sentimiento": sentimiento,
        "confianza": round(float(por_clase[sentimiento]) * 100, 1),
        "probabilidades": {k: round(float(v) * 100, 1) for k, v in por_clase.items()},
    }


def palabras_influyentes(modelo, n=8):
    """Palabras que más empujan hacia cada sentimiento (para explicar el modelo)."""
    tfidf = dict(modelo.named_steps["caracteristicas"].transformer_list)["tfidf"]
    vocabulario = tfidf.get_feature_names_out()
    pesos = modelo.named_steps["clf"].coef_[:, :len(vocabulario)]  # solo las columnas TF-IDF
    resultado = {}
    for i, clase in enumerate(modelo.classes_):
        orden = pesos[i].argsort()[::-1][:n]
        resultado[clase] = [vocabulario[j] for j in orden]
    return resultado


def pesos_lexico(modelo):
    """Peso que el modelo da a cada señal del léxico, por sentimiento (para explicarlo)."""
    pesos = modelo.named_steps["clf"].coef_[:, -len(NOMBRES_CARACTERISTICAS_LEXICO):]
    return pd.DataFrame(pesos.round(2), index=modelo.classes_, columns=NOMBRES_CARACTERISTICAS_LEXICO)


# ---------------------------------------------------------------------------
# Guardar / cargar el modelo (la interfaz lo carga sin reentrenar)
# ---------------------------------------------------------------------------
def guardar_modelo(modelo, ruta=RUTA_MODELO):
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, ruta)


def cargar_modelo(ruta=RUTA_MODELO):
    return joblib.load(ruta)


# ---------------------------------------------------------------------------
# Ejecución desde la terminal
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    preparacion, prueba = cargar_particiones()

    # 1) Entrenamiento: SOLO con los 90
    modelo = entrenar_sentimientos(preparacion["texto_limpio"], preparacion["sentimiento"])
    guardar_modelo(modelo)
    print("Modelo entrenado con", len(preparacion), "registros y guardado en", RUTA_MODELO)
    print("Parámetros elegidos (validación cruzada en los 90):", modelo.info_validacion_["mejores_parametros"])
    print("Error en validación cruzada (solo 90):", modelo.info_validacion_["error_validacion_cruzada_pct"], "%")
    print("Palabras influyentes:", palabras_influyentes(modelo))

    # 2) Evaluación final: solo si se pide expresamente
    if "--evaluar-final" in sys.argv:
        print("\n=== EVALUACIÓN FINAL con los 30 reservados ===")
        r = evaluar_sentimientos(
            modelo, prueba["texto_limpio"], prueba["sentimiento"],
            textos_originales=list(prueba["opinion"]),
        )
        print(f"Mal clasificados: {r['errores']} de {r['total']} = {r['porcentaje_error']} %")
        print(f"Umbral: {r['umbral']} %  ->  Estado: {r['estado']}")
        print("\nMatriz de confusión:\n", r["matriz_confusion"])
        if r["errores"]:
            print("\nCasos mal clasificados:\n", r["casos_mal_clasificados"].to_string())
    else:
        print("\n(Los 30 reservados NO se han usado. Para la evaluación final: "
              "python src/sentimientos.py --evaluar-final)")
