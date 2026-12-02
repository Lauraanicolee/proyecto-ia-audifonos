# Pipeline principal del proyecto
# Integra KDD -> preprocesamiento -> sentimientos + clustering -> resultados.
# La interfaz llamará a este flujo cuando esté implementada.

from preprocesamiento import cargar_datos, resumen_calidad

def ejecutar():
    df = cargar_datos()
    print("Datos cargados:", df.shape)
    print("Resumen:", resumen_calidad(df))

if __name__ == "__main__":
    ejecutar()
