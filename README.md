# Proyecto Final IA - Análisis de opiniones sobre audífonos inalámbricos

## Contexto
Proyecto final integrador del Laboratorio de Inteligencia Artificial (UTESA).

**Técnicas obligatorias:** análisis de sentimientos y clustering de textos.

## Objetivo
Construir una aplicación que reciba opiniones sobre audífonos inalámbricos y determine el sentimiento, agrupe textos similares y muestre los resultados en una interfaz gráfica.

## Proceso KDD
1. Selección: 120 opiniones simuladas.
2. Preprocesamiento: inspección, nulos, inconsistencias, espacios y normalización del texto.
3. Transformación: representación numérica mediante TF-IDF.
4. Minería: análisis de sentimientos y K-Means.
5. Evaluación e interpretación: porcentaje de errores de sentimientos con los 30 reservados; en clustering se muestran tamaños y palabras representativas, sin usar accuracy sin etiquetas de verdad-terreno.

## Dataset
- `data/opiniones_audifonos_sucio.csv`: 120 registros intencionalmente sucios.
- `data/processed/preparacion_90.csv`: 90 registros para preparación/entrenamiento.
- `data/processed/prueba_30_reservada.csv`: 30 registros reservados para evaluación final.

**Regla:** los 30 reservados no deben utilizarse para ajustar modelos, reglas, hiperparámetros ni decisiones antes de la evaluación final.

## División del trabajo

### Persona 1 - Análisis de sentimientos
- Preprocesamiento compartido.
- Limpieza y normalización.
- Vectorización y clasificación.
- Evaluación con los 30 reservados.
- Porcentaje de casos mal clasificados y umbral.
- Integración en la interfaz.

### Persona 2 - Clustering
- Preprocesamiento compartido.
- TF-IDF.
- K-Means.
- Palabras representativas.
- Interpretación y visualización de clusters.
- Integración en la interfaz.

### Ambos
- Dataset y KDD.
- Separación 90/30.
- Pruebas.
- README, informe PDF y presentación.

## Estructura

```text
proyecto-ia-audifonos/
├── data/
│   ├── opiniones_audifonos_sucio.csv
│   └── processed/
├── src/
├── app/
├── notebooks/
├── docs/
├── .vscode/
├── README.md
└── requirements.txt
```

## Instalación

```bash
python -m venv venv
```

Windows:

```bash
venv\\Scripts\\activate  

##Si falla, correr:
Set-ExecutionPolicy -Scope Process RemoteSigned
venv\\Scripts\\activate  

pip install -r requirements.txt
```

## Ejecución inicial

```bash
python src/pipeline.py
```

Interfaz, cuando esté integrada:

```bash
streamlit run app/app.py
```

## Rúbrica a demostrar
- 120 registros simulados.
- 90 para preparación + 30 reservados.
- Interfaz funcional.
- Cambiar entrada y obtener otro resultado.
- Manejar entradas inválidas sin cerrar.
- Métrica y umbral definido previamente.
- Evaluación final con los 30 reservados.
- Código comentado.
- Explicación del aporte de cada integrante.
- Informe técnico PDF y README.
