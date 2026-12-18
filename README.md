# Maestría en Ciencia de Datos, COHORTE 2026-2027 
## Trabajo final: Examen de Data Mining Avanzado 2026
Integrantes del grupo:
- Agustina Astolfo 
- Delfina Chavez Ortega
- Leonardo Perez 
- Carlos Pena 
- Diego Pokorski 


## Propósito
Implementar un flujo de trabajo modular, reproducible y libre de *data leakage* para resolver problemas de clasificación y regresión sobre datos tabulares heterogéneos (variables numéricas, categóricas y valores faltantes).

Conjunto de datos
- Clasificación – Adult Income (UCI): predecir si el ingreso anual de una persona supera los USD 50.000. 
- Regresión – Ames House Prices: predecir el precio de venta de viviendas. 

## Etapas que contiene este pipeline:

- **I. Análisis exploratorio de datos:** identifica tipos de variables, porcentaje de faltantes, distribución de la variable objetivo (incluido el desbalance de clases en clasificación) y relación de las variables con el objetivo (`auditar_variables`).
- **II. Preprocesamiento:** imputa, escala y codifica según el tipo de variable, dentro de un `Pipeline` para evitar fuga de información (`preprocesamiento_nulos`).
- **III. Comparación de modelos:** SVM, Random Forest, Gradient Boosting y MLP, cada uno con su espacio de búsqueda de hiperparámetros.
- **IV. Optimización de hiperparámetros:** búsqueda aleatoria con validación cruzada sobre el conjunto de entrenamiento (`RandomizedSearchCV`).
- **V. Validación:** k-fold cross-validation de los mejores modelos, con media y desvío estándar de cada métrica (`evaluate_model`).
- **VI. Interpretación:** curvas de aprendizaje e importancia de variables por permutación (`plot_learning_curves`, `explain_model`).
- **VII. Reporte final:** evaluación en test, tabla comparativa modelo × tarea y justificación del modelo elegido.

## Estructura del Proyecto
- `data`: Almacenamiento de los conjuntos de datos originales sin alterar.
- - `notebooks/`: Contiene los 10 ejercicios del trabajo final.
- - `src/toolkit.py`: funciones reutilizables de preprocesamiento y armado del pipeline (`preprocesamiento_nulos`, con `ColumnTransformer` y `Pipeline`), validación cruzada (`evaluate_model`) e interpretación de variables (`explain_model`).
- `reports`: Figuras y tablas exportadas automáticamente.
-  `requirements`: Librerías utilizadas y sus versiones

## Cómo ejecutar sobre un dataset nuevo

1. **Instalar las dependencias (Python 3.10+):**
   ```bash
   pip install -r requirements.txt
   ```

2.  **Importar las funciones desde `src/toolkit.py`:**
   Primero se le indica a Python en qué carpeta está el archivo `toolkit.py`, después se importan las funciones que usa el flujo y se fija la semilla inicial:

   ```python
   import sys
   from pathlib import Path

   # Si el notebook está abierto dentro de notebooks/, sube un nivel y entra a src/
   ruta_src = Path.cwd().parent / "src"

   # Si en cambio lo ejecutás desde la carpeta principal del proyecto
   # (donde están README.md, notebooks/ y src/), usá esta línea en lugar de la de arriba:
   # ruta_src = Path.cwd() / "src"

   sys.path.insert(0, str(ruta_src))

   from toolkit import (
       set_global_seed,
       auditar_variables,
       preprocesamiento_nulos,
       evaluate_model,
       explain_model,
   )

   set_global_seed(42)
   ```
`set_global_seed(42)` fija `random` y `numpy`, pero en `train_test_split` y en los modelos con componente aleatorio (como `RandomForestClassifier` o `MLPClassifier`) igual hay que pasar `random_state=42`. Modelos determinísticos como `LinearRegression` no llevan ese parámetro, y `plot_learning_curves` / `explain_model` ya usan `42` por defecto.

3. **Cargar el dataset y auditar las columnas:**
   Guardar el archivo (por ejemplo `mi_dataset.csv`) en `data/` sin modificar el original, cargarlo en un `DataFrame` llamado `df` y revisar tipos, nulos y valores únicos:
   ```python
   import pandas as pd

   df = pd.read_csv("../data/mi_dataset.csv")  # si corremos desde la raíz, usar "data/mi_dataset.csv" o adecuar ruta según donde estemos parados 
   resumen = auditar_variables(df)
   ```

4.**Separar la variable objetivo (`target`) y dividir antes de modelar:**
   - Separar `X` (predictoras) e `y` (objetivo) antes de ajustar cualquier transformación.
   - En **clasificación**, agregar `stratify=y` para mantener la proporción de clases (en **regresión** quitar `stratify=y`).
   ```python
   from sklearn.model_selection import train_test_split

   X = df.drop(columns=["nombre_target"])
   y = df["nombre_target"]

   X_train, X_test, y_train, y_test = train_test_split(
       X, y, test_size=0.2, random_state=42, stratify=y
   )
   ```

5. **Clasificar las columnas según el tratamiento que necesiten (a partir de la auditoría inicial):**
   - `num_median`: variables numéricas donde los faltantes se imputan con la mediana y luego se escalan.
   - `num_zero`: conteos o medidas donde el nulo significa ausencia (`0`) y no distorsiona la escala (evitar usarla para variables como años).
   - `cat_freq`: variables categóricas con faltantes esporádicos (se imputan con la categoría más frecuente).
   - `cat_constant`: variables categóricas donde la ausencia tiene significado propio (se imputan con una categoría fija, como `"Ninguno"` o `"Desconocido"`).
   - *Nota 1:* las columnas que no estén en ninguna lista (como identificadores tipo `Id`) se descartan automáticamente.
   - *Nota 2:* en clasificación, codificar la clase positiva como 1 antes de modelar (por ejemplo, `y = (y == ">50K").astype(int)` en Adult Income).

6. **Armar el pipeline con el modelo y evaluarlo con validación cruzada:**
   Con el dataset cargado en `df`, `X_train`/`X_test` separados (paso 3) y las listas de columnas definidas a partir de `auditar_variables(df)` (paso 5):
   ```python
   from sklearn.ensemble import RandomForestClassifier

   pipeline = preprocesamiento_nulos(
       estimador=RandomForestClassifier(random_state=42),
       num_median=cols_num_median,
       num_zero=cols_num_zero,
       cat_freq=cols_cat_freq,
       cat_constant=cols_cat_constant,
   )

   # Ejemplo para clasificación (en regresión usar métricas como ["neg_root_mean_squared_error"])
   resultados_cv = evaluate_model(
       model=pipeline,
       X=X_train,
       y=y_train,
       metrics=["accuracy", "roc_auc"],
       k=5,
   )
   ```

7. **Entrenar sobre todo `X_train` e interpretar variables sobre `X_test`:**
   `evaluate_model` solo evalúa copias internas en validación cruzada, así que antes de interpretar hay que ajustar el pipeline definitivo:
   ```python
   pipeline.fit(X_train, y_train)

   # En regresión se puede omitir scoring (usa neg_root_mean_squared_error por defecto)
   importancias = explain_model(

8. **Comparar modelos y optimizar hiperparámetros (etapas III y IV).** Armar un pipeline por cada modelo (SVM, Random Forest, Gradient Boosting y MLP) con `preprocesamiento_nulos`. Como el estimador es el paso `modelo` del pipeline, los hiperparámetros se nombran con el prefijo `modelo__` (por ejemplo, `modelo__C`). En clasificación, los modelos sin `class_weight` (Gradient Boosting y MLP) se pueden envolver con `ClasificadorPonderable(estimador, balancear=True)`. Buscar los mejores hiperparámetros con `RandomizedSearchCV` sobre el conjunto de entrenamiento (en el proyecto: 20 combinaciones y 3 folds) y volver a validarlos con `evaluate_model`. Métricas usadas:

- Clasificación: `balanced_accuracy` (principal), `accuracy`, `roc_auc`, `f1`, `precision`, `recall`.
- Regresión: `neg_root_mean_squared_error` (RMSE), `neg_mean_absolute_error` (MAE), `r2`.

9. **Interpretar y reportar (etapas VI y VII).** Graficar `plot_learning_curves(modelo, X_train, y_train, scoring=...)`, calcular la importancia con `explain_model` y evaluar en test. El modelo se elige con la validación cruzada; el test solo confirma que generaliza. Guardar las tablas en `reports/`:

```python
tabla_resultados.to_csv("reports/Tabla_Comparativa_Final.csv", index=False)
```

## Reproducibilidad

- Todos los procesos aleatorios usan semilla fija (`RANDOM_STATE = 42`) en particiones, modelos y búsqueda de hiperparámetros, y `set_global_seed` fija las semillas de Python y NumPy.
- Las versiones de las librerías están fijadas en `requirements.txt`.
- Los datos originales en `data/` no se modifican: todas las transformaciones ocurren dentro del `Pipeline`.
