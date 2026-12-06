# -*- coding: utf-8 -*-
"""
Pipeline principal del proyecto.
Integra KDD -> preprocesamiento -> (sentimientos + clustering) -> resultados.
La interfaz (app/app.py) llamará a este flujo cuando esté implementada.

Por ahora ejecuta solo la etapa de preprocesamiento:
    python src/pipeline.py
"""

from pprint import pprint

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

    return preparacion, prueba


if __name__ == "__main__":
    ejecutar()
