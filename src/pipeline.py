# -*- coding: utf-8 -*-
"""
Pipeline principal del proyecto.
Integra KDD -> preprocesamiento -> (sentimientos + clustering) -> resultados.
La interfaz (app/app.py) llamará a este flujo cuando esté implementada.

Ejecuta preprocesamiento y clustering (la parte de sentimientos se entrena aparte con
python src/sentimientos.py):
    python src/pipeline.py
"""

from pprint import pprint

import pandas as pd

from clustering import (
    RUTA_MODELO_CLUSTERING,
    entrenar_clustering,
    etiquetar,
    guardar_modelo_clustering,
    resumen_clusters,
)
from preprocesamiento import (
    RAIZ,
    RUTA_ORIGINAL,
    cargar_datos,
    cargar_particiones,
    resumen_calidad,
)


def ejecutar():
    # 1) Inspección del dato ORIGINAL (sucio). No se modifica.
    print("=== 1. Calidad del dataset original (120 registros) ===")
    pprint(resumen_calidad(cargar_datos(RUTA_ORIGINAL)), sort_dicts=False)

    # 2) Limpieza de los dos conjuntos ya separados, con las mismas reglas
    preparacion, prueba = cargar_particiones()
    print("\n=== 2. Después de limpiar ===")
    print("Preparación:", preparacion.shape, "| Prueba:", prueba.shape)
    print("Sentimientos en preparación:", preparacion["sentimiento"].value_counts().to_dict())
    print("Sentimientos en prueba:     ", prueba["sentimiento"].value_counts().to_dict())

    # 3) Guardamos las versiones limpias (el original sucio NO se toca)
    salida = RAIZ / "data" / "processed"
    preparacion.to_csv(salida / "preparacion_90_limpio.csv", index=False, encoding="utf-8")
    prueba.to_csv(salida / "prueba_30_limpia.csv", index=False, encoding="utf-8")
    print("\nArchivos limpios guardados en", salida)

    # 4) Clustering: se ajusta SOLO con los 90 (sin sentimiento ni tema como entrada)
    print("\n=== 3. Clustering (TF-IDF + LSA + K-Means, solo con los 90) ===")
    modelo = entrenar_clustering(
        preparacion["texto_limpio"], temas_interpretacion=preparacion["tema_referencia"]
    )
    guardar_modelo_clustering(modelo)
    info = modelo.info_clustering_
    print(f"Estabilidad entre semillas: {info['estabilidad_ari']} | silueta (TF-IDF): {info['silueta_tfidf_coseno']}")
    print(resumen_clusters(modelo)[["grupo", "tema", "textos", "palabras_representativas"]].to_string(index=False))
    # Los 30 reservados solo se asignan a un grupo; no intervienen en ninguna decisión
    print("Reservados por grupo:", pd.Series(etiquetar(modelo, prueba["texto_limpio"])).value_counts().sort_index().to_dict())
    print("Modelo de clustering guardado en", RUTA_MODELO_CLUSTERING)

    return preparacion, prueba


if __name__ == "__main__":
    ejecutar()
