# Plan de proyecto

## 1. Problema
Analizar opiniones de usuarios sobre audífonos inalámbricos para conocer su sentimiento
y descubrir grupos de opiniones similares.

## 2. Aspectos de referencia
- batería
- sonido
- conectividad
- comodidad
- precio

tema_referencia sirve para análisis/interpretación y control del dataset; NO se debe
usar como entrada del clustering.

## 3. KDD
1. Selección: 120 opiniones.
2. Preprocesamiento: nulos, formatos, espacios, texto y valores inconsistentes.
3. Transformación: texto -> representación numérica (TF-IDF).
4. Minería:
   - análisis de sentimientos
   - clustering K-Means
5. Evaluación/interpretación:
   - sentimientos: porcentaje de casos mal clasificados sobre los 30 reservados.
   - clustering: tamaño de grupos y palabras representativas; no usar accuracy sin etiquetas.

## 4. División 90/30
Los 90 se utilizan para preparación/entrenamiento.
Los 30 se mantienen reservados hasta la evaluación final.

## 5. Demostración
La interfaz debe:
- recibir una opinión;
- mostrar sentimiento;
- mostrar cluster/tema interpretado;
- permitir cambiar la opinión y repetir;
- manejar una entrada inválida sin cerrarse.
