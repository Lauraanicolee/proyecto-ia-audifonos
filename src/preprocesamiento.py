# KDD - Preprocesamiento
# TODO: cargar data/opiniones_audifonos_sucio.csv
# TODO: inspeccionar tipos, nulos, duplicados y valores inconsistentes
# TODO: limpiar texto y normalizar campos
# TODO: separar 90 registros de preparación y 30 de prueba
# IMPORTANTE: los 30 de prueba no deben usarse para ajustar parámetros.

import pandas as pd

def cargar_datos(ruta="data/opiniones_audifonos_sucio.csv"):
    return pd.read_csv(ruta)

def resumen_calidad(df):
    return {
        "filas": len(df),
        "columnas": list(df.columns),
        "nulos": df.isna().sum().to_dict(),
        "duplicados": int(df.duplicated().sum()),
    }
