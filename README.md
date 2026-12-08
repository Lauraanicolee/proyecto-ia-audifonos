# Análisis de opiniones sobre audífonos

Proyecto final integrador de IA. UTESA, Laboratorio de Inteligencia Artificial.
Grupo 3, proyecto N.º 20: análisis de opiniones sobre productos o servicios.
Profesor: Elbin de Jesús Morán Bencosme.

## Integrantes

- Laura Vargas, matrícula 1-23-2290: análisis de sentimientos, preprocesamiento compartido e interfaz.
- [Nombre completo], matrícula [Completar]: clustering de textos.

## Qué hace

La aplicación recibe una opinión sobre unos audífonos y muestra:

1. El sentimiento (Positivo, Neutral o Negativo), con su confianza.
2. El grupo de opiniones similares al que pertenece el texto.

Técnicas obligatorias: análisis de sentimientos y clustering de textos.

- Sentimientos: TF-IDF, un pequeño léxico de opinión con manejo de negación y Regresión Logística.
- Clustering: TF-IDF y K-Means (pendiente de integrar).

## Requisitos

- Python 3.10 o superior (probado con Python 3.14).
- Conexión a internet solo para instalar las dependencias y descargar las stopwords de NLTK.

## Instalación

Desde la carpeta del proyecto, en PowerShell (Windows), ejecutar uno por uno:

```
python -m venv venv
```

Windows:

```bash
venv\\Scripts\\activate  

##Si falla, correr:
Set-ExecutionPolicy -Scope Process RemoteSigned
venv\\Scripts\\activate  

```
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
```

En macOS o Linux, el segundo comando es: source venv/bin/activate

Si PowerShell bloquea la activación del entorno, ejecutar una vez:

```
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

Si las stopwords de NLTK no están disponibles, el código usa una lista de respaldo y sigue funcionando. Para obtener los mismos resultados que en el informe, conviene descargarlas.

## Ejecución

Todos los comandos se ejecutan desde la raíz del proyecto, con el entorno virtual activado.

Paso 1. Inspeccionar los datos, aplicar la limpieza y guardar las versiones limpias en data/processed/:

```
python src/pipeline.py
```

Paso 2. Entrenar el modelo solo con los 90 registros de preparación y guardarlo en models/:

```
python src/sentimientos.py
```

Paso 3. Abrir la interfaz en http://localhost:8501:

```
streamlit run app/app.py
```

La evaluación final con los 30 reservados se ejecuta con: python src/sentimientos.py --evaluar-final
Sus resultados ya se muestran en la pestaña Evaluación de la interfaz, así que no hace falta repetirla.

## Estructura del proyecto

```
proyecto-ia-audifonos/
  app/                      Interfaz (Streamlit)
  data/
    opiniones_audifonos_sucio.csv    120 registros originales, sin limpiar
    processed/                       Los 90 y los 30, y sus versiones limpias
    antiguo/                         Primera versión del dataset (descartada)
  models/                   Modelo de sentimientos entrenado
  scripts/                  Generador del dataset simulado
  src/
    preprocesamiento.py     Carga, limpieza y validación de entradas
    sentimientos.py         Entrenamiento, evaluación y predicción
    clustering.py           K-Means (pendiente)
    pipeline.py             Flujo de preparación de datos
  docs/                     Plan del proyecto y checklist
  .streamlit/config.toml    Tema de la interfaz
  requirements.txt
  README.md
```

## Datos

El dataset tiene 120 reseñas simuladas sobre 10 audífonos de modelos reales: Sony WH-1000XM5, Apple AirPods Pro 2, JBL Tune 510BT, Anker Soundcore Q30, Razer BlackShark V2 X, HyperX Cloud II, Samsung Galaxy Buds2, Bose QuietComfort 45, Jabra Elite 4 y Xiaomi Redmi Buds 4 Pro. Las reseñas fueron redactadas por el grupo. No son copias de reseñas de tiendas en línea.

Archivos:

- data/opiniones_audifonos_sucio.csv: 120 registros, fuente original que no se modifica.
- data/processed/preparacion_90.csv: 90 registros para preparación y entrenamiento.
- data/processed/prueba_30_reservada.csv: 30 registros reservados para la prueba final.

Campos: id, producto, opinion, calificacion, fecha, sentimiento, tema_referencia y uso_declarado.

El archivo original está sucio a propósito para aplicar el proceso KDD: nombres de producto con 31 variantes de mayúsculas y espacios, tres formatos de fecha, texto en mayúsculas, signos repetidos y valores vacíos (6 en calificacion, 6 en fecha y 5 en tema_referencia).

División 90/30: estratificada por sentimiento, con semilla fija. La prueba contiene 14 positivos, 7 neutrales y 9 negativos. Los 30 reservados no se usaron para entrenar, elegir parámetros ni ajustar reglas.

Campos que no entran a los modelos: calificacion revela el sentimiento, y tema_referencia y uso_declarado solo sirven para interpretar los resultados.

El script scripts/generar_dataset.py documenta cómo se creó el dataset. No debe ejecutarse, porque sobrescribiría los tres archivos CSV.

## Método (KDD)

1. Selección: 120 reseñas simuladas.
2. Preprocesamiento: unificación de nombres de producto y fechas, tratamiento de valores vacíos, minúsculas, eliminación de tildes, signos y números, y stopwords de NLTK conservando las negaciones («no», «sin», «muy»).
3. Transformación: texto a números con TF-IDF, ajustado solo con los 90.
4. Minería: análisis de sentimientos y clustering.
5. Evaluación e interpretación: porcentaje de casos mal clasificados con los 30 reservados.

## Resultados del análisis de sentimientos

- Límite de error, definido antes de evaluar: 20 % (máximo 6 de 30).
- Casos mal clasificados con los 30 reservados: 3 de 30.
- Porcentaje de error: 10,0 %.
- Estado: Dentro del límite.
- Error en validación cruzada dentro de los 90: 13,3 %.

El límite quedó registrado en el historial de Git antes de la evaluación final. El detalle de los errores está en la pestaña Evaluación de la interfaz y en el informe técnico.

## Clustering

[Pendiente de completar por el integrante a cargo: técnica, elección de K con los 90, tamaño de los grupos, palabras representativas e interpretación. El clustering no usa sentimiento, tema_referencia ni uso_declarado como entrada, y no se reporta exactitud porque no hay etiquetas de grupos.]

## Limitaciones

- Los datos son simulados y la prueba tiene solo 30 casos, así que cada error pesa 3,3 puntos porcentuales.
- El modelo puede fallar con palabras que no vio en el entrenamiento ni están en el léxico. Con reseñas reales, el error probablemente sería mayor.
- El grupo de opiniones aparece como «Pendiente de integración» hasta que el clustering esté conectado a la interfaz.