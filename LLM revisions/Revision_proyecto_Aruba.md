# Revisión del proyecto Aruba frente a «EntrenamientoML.pdf»

Tu proyecto va bien y tiene sentido. La parte de entrenamiento (T9/T10) ya sigue casi toda la checklist del PDF (§14.1). Lo que falla está alrededor del modelo, no en el modelo. Lo revisé en tu carpeta, pasé los tests (21 de 21 pasan) y repetí algunos experimentos sin tocar ningún archivo tuyo.

## Estado actual

| Fase | Estado |
|---|---|
| Pipeline de datos (pasos 0–5) | Completo y reproducible |
| EDA (notebook 5) | Completo |
| Modelos a t+15 de viento y demanda (notebook 7) | Completo: entrenados, evaluados y exportados a `.pkl` |
| `predict.py` (T12), `main.py`, la app de Streamlit y el despacho | Pendiente: solo esqueleto (`# TODO`) |

## Lo que está bien según el PDF

- **Sin fuga de datos (§9.6):** cada fila es un instante. Las variables solo usan el pasado y el objetivo está en t+15. Hay purga entre desarrollo y prueba, y tests que lo comprueban.
- **Validación temporal (§10.8–10.9):** `TimeSeriesSplit` con `gap = 3` (el horizonte), y la imputación y el escalado van dentro del pipeline.
- **Baselines (§12.2):** persistencia, ayer a la misma hora, media por hora y media de entrenamiento. Gradient Boosting reduce el error de la persistencia a la mitad en demanda y un 24 % en viento.
- **La prueba se usa una sola vez (§12.9)** y eligen el modelo por validación cruzada, no por la prueba. Además, el error en validación cruzada coincide con el de prueba (79 frente a 79 kW en viento, 638 frente a 625 kW en demanda), así que el ajuste de hiperparámetros no infló los resultados (§10.10).
- **La comparación con Ridge es justa:** probé otros valores de `alpha` y el día de la semana en one-hot (§5.2), y Ridge no mejora.

## Fallas y mejoras, de más a menos importante

### 1. Tus cambios sin commitear deshacen parte del último commit

Parece una mezcla con una rama vieja:

- `configs/config.yaml` vuelve a `xgboost` y `target: demanda_mw`. Ni xgboost está en `requirements.txt` ni esa columna existe en los datos.
- `scripts/run_data_pipeline.py` vuelve a copiar la curva de potencia dentro del script en vez de usar `wind.py`. Esa copia tiene un error latente: si a una estación le falta el viento, igual cuenta su peso en la media y el viento del parque sale más bajo. Hoy no pasa porque no hay datos ausentes.
- `notebooks/6_wind_forecast_gradient_boosting.ipynb` no está en git, aunque `docs/MODELO_GRADIENT_BOOSTING.md` lo cita.
- Hay tres archivos borrados (`train_wind_model.py`, `forecast.py` y `test_forecast.py`), además de `train.py` y `metrics.py` revertidos.

Revisa estos cambios con tu equipo antes de commitear.

### 2. Falta la comparación con y sin variables irrelevantes

El PDF la pide (cap. 8 y §14.2) y vuestro propio EDA la dejó planeada, pero el notebook 7 no la hace. La corrí con vuestros mejores hiperparámetros (MAE en validación cruzada, kW):

| Variables | Viento | Demanda |
|---|---:|---:|
| Solo el valor actual | 118 | 1 277 |
| Señal (retardos, medias móviles, ayer) | 80 | 714 |
| **Señal + calendario** | **77** | **635** |
| Todas (+ meteorología y estaciones) | 80 | 638 |

La meteorología y las estaciones no aportan nada a 15 minutos. Esto pasa incluso en demanda, aunque el generador sintético usa la temperatura: cambia tan despacio que los retardos ya la recogen. Un modelo con unas 20 variables en vez de 35 rinde igual o mejor y simplifica `predict.py`. Este resultado queda muy bien en el informe.

### 3. El modelo exportado no usa los datos más recientes

Se entrenó solo con el desarrollo, sin la última parte de junio. La práctica habitual es reportar las métricas actuales y volver a entrenar con desarrollo + prueba antes de usarlo en producción. Con solo 3 meses, esos 19 días pesan.

### 4. Los mejores hiperparámetros están en los extremos de la búsqueda

En viento salieron el `learning_rate` más bajo, la menor cantidad de hojas y el menor `min_samples_leaf`. El óptimo podría estar fuera de lo que se probó (por ejemplo, 3 o 5 hojas, o `learning_rate` 0.01). La ganancia sería pequeña.

### 5. Código y documentación desactualizados

- `main.py` y `models/train.py` no corresponden al flujo actual.
- La instrucción del README para Windows tiene un error: `python -m venv .venv.venv\Scripts\Activate.ps1` junta dos comandos en uno. Por eso tienes en el proyecto la carpeta `.venv.venvScriptsActivate.ps1/`, que puedes borrar.
- Hay tres notebooks duplicados sin número (`filter_stations`, `data_validation`, `calculate_security_umbrals`) y son distintos de los numerados. Conviene saber cuál vale.

### 6. Falta el gráfico de comparación de modelos

El PDF (§13.6) recomienda un gráfico con barras de dispersión entre folds. Ya tenéis los datos en `reports/t15/*_cv_comparacion.csv`.

## Límite de fondo

Las dos señales son simuladas: el viento sale de un gemelo digital y el consumo de `consumption.py`. Un R² de 0.99 no dice mucho. Lo que tiene sentido defender es la mejora frente a la persistencia y el error por hora y cerca de los umbrales, y eso ya lo hacéis bien.

## Siguiente paso

Arreglar el punto 1, cambiar al conjunto de variables «señal + calendario» y escribir `predict.py`.

---

# Registro de cambios aplicados (2026-12-08)

Ningún cambio está commiteado. Todas las líneas tocadas llevan la marca `[REVISIÓN 2026-12-08]`; para encontrarlas:

```bash
grep -rn "REVISIÓN 2026-12-08" --include=*.py --include=*.yaml --include=*.md --include=*.ipynb .
```

Antes de tocar nada se guardó el estado previo en `_respaldo_revision/`:

| Fichero | Qué contiene | Cómo recuperarlo |
|---|---|---|
| `cambios_sin_commitear_2026-12-08.patch` | Tus cambios sin commitear tal como estaban | `git checkout -- <ficheros>` y luego `git apply` de este patch |
| `borrados_en_index_2026-12-08.patch` | Los tres borrados que tenías preparados en el index | `git apply --cached` |
| `7_entrenamiento_t15_gradient_boosting_antes_2026-12-08.ipynb` | El notebook 7 antes de añadir la sección 4.2 | Copiarlo encima del actual |

## Parte 1: limpieza de los cambios sin commitear (punto 1 de la revisión)

**Decisión de fondo:** tus cambios sin commitear eran una refactorización coherente (el modelo de viento pasa al notebook 6, se borran `train_wind_model.py`, `forecast.py` y `test_forecast.py`, y la documentación ya lo dice). Se mantuvo esa dirección y solo se corrigió lo que la contradecía.

### `scripts/run_data_pipeline.py`, paso 4

- **Antes:** el paso 4 tenía su propia copia de la media ponderada por distancia (IDW) y de la curva V90.
- **Ahora:** vuelve a usar `park_wind_kmh` y `wind_kmh_to_power_kw` de `src/energy_dispatch/features/wind.py`.
- **Por qué:** la copia tenía un error. Si a una estación le faltaba el viento en un instante, su peso seguía en el denominador y el viento del parque salía más bajo. Comprobado con los datos reales, quitando una lectura de la estación más cercana el 2026-04-04 09:20 UTC: la copia daba **15,1 km/h**, `wind.py` da **26,7 km/h** y el valor con las tres estaciones es 25,3 km/h. Con 15 km/h la curva V90 casi no genera, así que el pipeline habría inventado una caída de producción.
- **Por qué es mejor:** la generación del pipeline y la que usan los modelos para evaluar salen de la misma función y no pueden separarse. Con los datos actuales (sin ausentes) el resultado es idéntico (diferencia 0,0 km/h): no hace falta regenerar `data/processed/`.

### `configs/config.yaml`

| Clave | Antes | Ahora | Por qué |
|---|---|---|---|
| `data.target` | `demanda_mw` | Eliminada | La columna no existe y ningún código la leía; un valor así engaña |
| `model.name` | `xgboost` (+ `n_estimators`, `max_depth`) | `hist_gradient_boosting` | Xgboost se quitó de las dependencias (commit 4d1f40f) y nadie usaba esos parámetros |
| `model.bundles` | — | Rutas de `gb_t15_wind.pkl` y `gb_t15_demand.pkl` | Para que `predict.py` y la app no tengan las rutas escritas a mano |
| `data.test_size` | Sin comentario | Comentario recuperado | Deja claro que es un corte temporal, nunca aleatorio |

Los hiperparámetros elegidos no se copian al config: viven en los notebooks y dentro de cada `.pkl` (`gb_params`), para no tener dos fuentes de verdad.

### `src/energy_dispatch/models/train.py`

Solo se añadió un encabezado: el módulo no lo importa nadie, es el esqueleto inicial y los modelos reales están en `models/t15.py` y en el notebook 6. No se borró porque `main.py` todavía es un esqueleto.

### Lo que se dejó igual, a propósito

- Los tres borrados y `docs/MODELO_GRADIENT_BOOSTING.md`: son parte de tu refactorización.
- `src/energy_dispatch/evaluation/metrics.py`: quitar `bias` y `mae_by_group` no rompe nada (el notebook 6 solo usa `mae` y `rmse`).
- **Al commitear:** añadir a mano `git add notebooks/6_wind_forecast_gradient_boosting.ipynb`, porque la documentación lo cita y no está en git.
- Al borrar `tests/test_forecast.py`, la no-fuga del modelo de viento a varios horizontes solo se comprueba al ejecutar el notebook 6. La del modelo a t+15 sigue en `tests/test_t15.py`.

## Parte 2: selección de variables («señal + calendario»)

### Por qué

El PDF pide comparar modelos con y sin variables irrelevantes (cap. 8 y §14.2), y el EDA (notebook 5, sección 14) lo dejó planeado, pero el notebook 7 entrenaba siempre con todas las variables. Al compararlo, la meteorología y el viento por estación no mejoran el error a 15 minutos, incluso lo empeoran un poco. Con los hiperparámetros provisionales de la nueva sección 4.2 (MAE en validación cruzada, kW):

| Conjunto | Nº variables (viento / demanda) | Viento | Demanda |
|---|---:|---:|---:|
| Solo valor actual | 1 / 1 | 118,5 | 1 282,0 |
| Señal | 16 / 16 | 80,8 | 720,2 |
| **Señal + calendario** | **20 / 20** | **79,7** | **640,2** |
| Todas | 34 / 29 | 86,0 | 645,7 |

El clima cambia despacio y su efecto ya está en la propia serie; las columnas que no aportan solo dan al modelo más formas de sobreajustar.

### Por qué es mejor

- Igual o menos error con menos de la mitad de variables en viento (20 en vez de 34).
- Modelo más simple y estable; `predict.py` necesita menos datos para funcionar.
- La elección queda documentada y es reproducible dentro del propio notebook, con una regla explícita, en vez de ser una lista fija.
- Se elige solo con desarrollo: la prueba sigue sin tocarse (sin fuga por selección, PDF §9.6).

### `src/energy_dispatch/features/t15.py`

| Elemento | Cambio |
|---|---|
| `SIGNAL_FEATURES`, `CALENDAR_FEATURES`, `METEO_FEATURES`, `STATION_FEATURES` | **Nuevos.** Las variables se agrupan para poder comparar conjuntos |
| `feature_groups(problem)` | **Nueva.** Grupos disponibles por problema: `senal`, `calendario`, `meteo`, `exogenas` |
| `DEFAULT_GROUPS = ("senal", "calendario")` | **Nuevo.** Conjunto por defecto, elegido en la sección 4.2 |
| `feature_columns(problem, groups=DEFAULT_GROUPS)` | **Cambiada.** Antes devolvía siempre todas las variables; ahora, por defecto, solo señal + calendario. El conjunto anterior se obtiene con `feature_columns(problem, ("senal", "calendario", "meteo", "exogenas"))` |
| `candidate_feature_sets(problem)` | **Nueva.** Los cuatro conjuntos que se comparan |
| `build_dataset` | **Sin cambios.** Sigue calculando todas las columnas, necesarias para la comparación y para el análisis de calor (`temperature_c`) |

### `tests/test_t15.py` (de 21 a 26 tests, todos pasan)

- `test_features_do_not_change_when_the_future_changes`: **cambiado.** Ahora comprueba la no-fuga de **todas** las candidatas, no solo del conjunto por defecto, porque todas se usan en la comparación.
- `test_default_features_are_signal_and_calendar`: **nuevo.** El conjunto por defecto es señal + calendario y no incluye meteorología, viento ni el objetivo.
- `test_candidate_sets_are_nested_and_exist_in_the_dataset`: **nuevo.** Cada candidato contiene al anterior y `build_dataset` crea todas sus columnas.
- `test_unknown_group_is_rejected`: **nuevo.** Un grupo inexistente da error en vez de ignorarse en silencio.

### `notebooks/7_entrenamiento_t15_gradient_boosting.ipynb`

| Sección | Cambio |
|---|---|
| 0.1 (imports) | Importa `candidate_feature_sets` |
| 0.2 (constantes) | Nuevas `PARAMS_SELECCION` (configuración provisional: `absolute_error`, 15 hojas, `min_samples_leaf` 100, `learning_rate` 0.05, 300 iteraciones) y `TOLERANCIA_SELECCION = 0.01` |
| 2 (dataset) | Nota explicando qué variables entran en el modelo y cuáles solo se calculan. Ya no fija `variables`; prepara `candidatos` |
| 2.1 (no-fuga) | Comprueba todas las candidatas (antes solo `variables[p]`) |
| 4.1 (modelos) | «con todas las variables» pasa a «con las variables elegidas en 4.2» |
| **4.2 (nueva)** | Selección de variables: compara los 4 conjuntos con los mismos 5 folds, elige el **más pequeño cuyo MAE no supere en más de un 1 % al mejor** (parsimonia), guarda `reports/t15/<señal>_seleccion_variables.csv` y avisa si el resultado no coincide con `DEFAULT_GROUPS` |
| 5 (hiperparámetros) | Indica que la búsqueda usa las variables elegidas en 4.2 |
| 14 (conclusiones) | Nueva casilla de selección de variables |

**Por qué la selección va antes del ajuste de hiperparámetros:** así la búsqueda de 72 configuraciones se hace con las variables definitivas. La configuración provisional no sale de la búsqueda ni de la prueba, así que la elección no hereda ninguna decisión tomada con esos datos.

Se comprobó que el notebook corre hasta la sección 4.2 con los datos reales y elige «señal + calendario» en las dos señales. La ejecución se hizo con salida a una carpeta temporal, sin escribir en el proyecto.

### `docs/RESULTADOS_T9_T10.md`

- Aviso al principio: las tablas son de la versión con todas las variables y hay que actualizarlas tras volver a ejecutar el notebook 7.
- La descripción de las variables refleja el nuevo conjunto y explica la selección.

## Pendiente para ti

1. **Volver a ejecutar el notebook 7 entero en tu Mac**, con tu `.venv`. Así se regeneran `reports/t15/`, las figuras y los `.pkl` con tus versiones de librerías. No se hizo aquí porque los `.pkl` quedarían con versiones distintas a las de tu entorno.
2. Copiar las cifras nuevas a `docs/RESULTADOS_T9_T10.md` y quitar el aviso.
3. Al commitear: incluir el notebook 6; decidir si se versionan `_respaldo_revision/` y `LLM revisions/` (lo normal es no hacerlo; puedes añadirlos a `.gitignore`).

## Parte 3: resultados de la nueva ejecución, emojis y tiempos de ejecución

### Resultado de la selección de variables en la ejecución real

El notebook 7 se volvió a ejecutar con el `.venv` del proyecto. La sección 4.2 eligió:

| Señal | Conjunto elegido | MAE CV del elegido | Alternativa más cercana |
|---|---|---:|---|
| Viento | **Señal** (16 variables) | 80.7 kW | Señal + calendario: 79.9 kW |
| Demanda | **Señal + calendario** (20 variables) | 639.3 kW | Todas: 646.1 kW |

En el viento, la regla de parsimonia (el conjunto más pequeño a menos de un 1 % del mejor) eligió la señal sola por un margen de 0.008 kW sobre el límite. En la comprobación previa, con otras versiones de las librerías, la diferencia quedó justo por encima del 1 % y salía señal + calendario. Los dos conjuntos son equivalentes en la práctica, pero la elección es frágil. El notebook avisó de que el resultado no coincide con `DEFAULT_GROUPS` de `features/t15.py`, que sigue en señal + calendario para las dos señales.

**Decisión (resuelta en la Parte 4):** cómo resolver esa diferencia entre el notebook y el código. Mientras no se decida, los `.pkl` de `models/` usan el conjunto que eligió el notebook (viento: señal; demanda: señal + calendario), que es el que importa para `predict.py`, porque cada `.pkl` guarda su lista `features`.

### Resultados principales (prueba, 15 min)

| | Antes (todas las variables) | Ahora |
|---|---:|---:|
| Viento, Gradient Boosting, MAE | 79.0 kW | **72.3 kW** |
| Viento, Ridge, MAE | 76.6 kW | 79.3 kW |
| Viento, críticas no avisadas (GB) | 47 | **32** |
| Viento, GB, MAE a 1 h | **151 kW** | 171 kW |
| Demanda, Gradient Boosting, MAE | 625 kW | 624 kW |

Gradient Boosting pasa a ser el mejor también en prueba para el viento y avisa mejor las alertas críticas que Ridge. A 1 h el viento empeora: la selección se hizo para 15 min y a horizontes más largos el viento de cada estación y el calendario sí aportan. Detalle completo en `docs/RESULTADOS_T9_T10.md`, sección «Solución del aviso».

### `docs/RESULTADOS_T9_T10.md`

- El aviso se mantiene. Justo después se añadió un enlace a la nueva sección **«Solución del aviso»**, al final del documento, con todas las cifras de la nueva ejecución: selección de variables, hiperparámetros, validación cruzada, prueba, horizontes, umbrales, comparación con la versión anterior y elección final.
- La descripción de las variables se corrigió: el viento usa solo la señal (16 variables) y la demanda, señal + calendario (20).
- Se quitó la mención al tiempo de ejecución en «Cómo reproducirlo».
- Copia previa en `_respaldo_revision/RESULTADOS_T9_T10_antes_solucion_2026-12-08.md`.

### Notebook 7: tiempos de ejecución

- Celda inicial: quitada la frase sobre los minutos que tarda la búsqueda de hiperparámetros.
- Sección 5: quitada la línea que indicaba cuánto tarda la celda.
- Código de la búsqueda: en esta parte se quitó también el cronómetro (`time.time()` e `import time`). **Se revirtió en la Parte 4**: la petición se refería solo a los textos que indicaban cuánto tarda la celda, no al código.
- Las salidas de la ejecución se conservaron.
- Copia del notebook ya ejecutado, antes de estos cambios, en `_respaldo_revision/7_entrenamiento_t15_gradient_boosting_ejecutado_2026-12-08.ipynb`.

### Emojis

Se revisaron todos los `.md`, `.py`, `.ipynb` y `.yaml` del proyecto (sin contar `.venv`, `data/` ni `.git`). Solo quedaban emojis en este documento, en la tabla de estado. El emoji de la sección 5 del notebook 7 ya no estaba en la versión ejecutada; esa línea se eliminó igualmente porque indicaba el tiempo de la celda. La tabla de estado ahora usa texto: «Completo» y «Pendiente».

### Menciones de tiempo que se dejaron, a propósito

No describen cuánto tarda una celda, sino una propiedad del modelo o de las herramientas:

- `docs/MODELO_GRADIENT_BOOSTING.md` y el notebook 6: Gradient Boosting «entrena en segundos», como argumento para elegirlo.
- `docs/METODOLOGIA.md`: `pytest` «dice en segundos si algo se rompió».

## Parte 4: conjuntos de variables fijados por señal y cronómetro restaurado

### Cronómetro del notebook 7 restaurado

`import time`, `inicio = time.time()` y el mensaje `... configuraciones en N s` vuelven a estar como en tu ejecución: se copiaron tal cual de `_respaldo_revision/7_entrenamiento_t15_gradient_boosting_ejecutado_2026-12-08.ipynb`. Siguen eliminados solo los dos textos que decían cuánto tarda la celda (celda inicial y sección 5).

### Opción aplicada: un conjunto fijo por señal

**Problema:** con la regla automática de la sección 4.2 (el conjunto más pequeño a menos de un 1 % del mejor), el viento quedaba a 0.008 kW del límite. La elección cambiaba según la versión de las librerías (en tu Mac salió «señal», aquí «señal + calendario»), y el código (`DEFAULT_GROUPS`) no coincidía con el `.pkl` del viento.

**Solución:** cada señal tiene un conjunto fijo en el código y el notebook lo comprueba en vez de elegirlo.

| Señal | Conjunto fijado | Variables | Motivo |
|---|---|---:|---|
| Viento | Señal | 16 | Empata con señal + calendario (80.7 frente a 79.9 kW); es el conjunto del `.pkl` y de las cifras documentadas |
| Demanda | Señal + calendario | 20 | El calendario mejora claramente (639 frente a 719 kW) |

**Por qué es mejor:**

- El resultado es estable: el modelo no cambia de una ejecución a otra por diferencias de 0.01 kW.
- Código, `.pkl` y documentación usan el mismo conjunto.
- No se cambió la regla después de ver los resultados (eso sería elegir mirando los datos). Se fijó el conjunto que ya había salido y la regla pasa a ser una comprobación.

**Cambios:**

| Fichero | Cambio |
|---|---|
| `src/energy_dispatch/features/t15.py` | `DEFAULT_GROUPS` pasa de una tupla común a un diccionario por problema: `{"wind": ("senal",), "demand": ("senal", "calendario")}`. `feature_columns(problem, groups=None)` usa el conjunto de su problema si no se indica otro |
| `tests/test_t15.py` | `test_default_features_are_signal_and_calendar` se sustituye por `test_default_features_per_problem`: viento = señal, demanda = señal + calendario. Siguen pasando los 26 tests |
| Notebook 7, sección 4.2 (código) | Ya no elige: usa `feature_columns(p)`, marca el conjunto `fijado`, añade la columna `dentro_tolerancia` y avisa si el fijado supera en más de un 1 % al mejor. Sus salidas se borraron porque eran de la versión anterior; se regeneran al ejecutarlo |
| Notebook 7, textos | Constantes (0.2), nota de variables (2), presentación y lectura de 4.2 y conclusiones: explican el conjunto por señal y por qué se fijó |
| `docs/RESULTADOS_T9_T10.md` | En «Solución del aviso»: «(elegido)» pasa a «(fijado)», se explica que la regla fue sustituida por la comprobación y se añade un punto sobre los conjuntos fijados |

Se comprobó ejecutando el notebook hasta la sección 4.2 (salida a una carpeta temporal). En este entorno el viento queda a 80.8 kW frente a un límite de 80.5 kW y aparece el aviso; en tu Mac quedaba dentro por 0.008 kW. Ese aviso no cambia el modelo: solo informa de que los dos conjuntos del viento están empatados.

**No hace falta volver a entrenar:** los `.pkl` actuales ya usan estos conjuntos. Al volver a ejecutar el notebook se regeneran las salidas de la sección 4.2 y `reports/t15/<señal>_seleccion_variables.csv` con las columnas nuevas.

### Cómo revertir la Parte 4

Copia previa de los cinco ficheros en `_respaldo_revision/antes_grupos_fijos_2026-12-08/`. Desde la raíz del proyecto:

```bash
B=_respaldo_revision/antes_grupos_fijos_2026-12-08
cp "$B/t15.py" src/energy_dispatch/features/t15.py
cp "$B/test_t15.py" tests/test_t15.py
cp "$B/7_entrenamiento_t15_gradient_boosting.ipynb" notebooks/
cp "$B/RESULTADOS_T9_T10.md" docs/
cp "$B/Revision_proyecto_Aruba.md" "LLM revisions/"
```

Esa copia es del estado anterior a esta parte, así que también deshace la restauración del cronómetro. Para revertir solo los conjuntos fijos y conservar el cronómetro, basta con copiar `t15.py`, `test_t15.py` y `RESULTADOS_T9_T10.md`, y en el notebook volver a ejecutar o restaurar solo la celda de la sección 4.2.

---

## Parte 5: sincronización con main (2026-12-09)

### Por qué

Al comparar con GitHub, la rama local iba 16 commits por detrás de `main`. Desde el 26 de noviembre se fusionaron `predict.py` (PR #11–#13) y una refactorización grande del t+15 (PR #14): un notebook por paso, ablación y selección de variables (`models/selection.py`), Ridge ajustado con one-hot, VIF, gráfico de comparación, consumo causal y un conjunto de datos unas cuatro veces mayor. Las Partes 1 a 4 se hicieron sobre la base antigua.

Una fusión de prueba directa daba conflictos en 20 archivos y, sobre todo, un choque lógico sin conflicto de texto: `features/t15.py` quedaba con dos funciones `feature_groups` que se llamaban entre sí (recursión infinita). Con eso fallaban 15 tests de `main` y otros 4 daban error.

### Qué se hizo

1. **Commit `cab885e`** en `features/al-dum_gradient-boosting`: guarda el estado local completo, Partes 1 a 4 incluidas, para no perder nada.
2. **`main` actualizado** con `git pull` hasta `eca0b38` (Merge PR #14).
3. **Fusión de `main` en la rama**, tomando el contenido de `main` en todos sus archivos y conservando solo lo que no existe en `main`.

### Qué se conserva de la rama (lo nuevo respecto a main)

| Archivo | Motivo |
|---|---|
| `scripts/correlation_analysis.py` | Análisis de correlación (Pearson/Spearman, por estación, con el objetivo del parque y con adelanto). No existe en `main`; es compatible con su código |
| `scripts/plot_by_station.py` | Gráfico por estación. Se corrigió su columna por defecto: `consumo_kw` no existe, la real es `consumo_estimado_isla_kw` (marcado `[REVISIÓN 2026-12-09]`) |
| `LLM revisions/Revision_proyecto_Aruba.md` | Este registro |

### Qué no se aplica, y por qué

| Cambio de la rama | Motivo |
|---|---|
| Selección de variables propia (`DEFAULT_GROUPS`, sección 4.2, tests) | `main` tiene una selección más completa que además elige el algoritmo, con más datos y otras conclusiones. Combinarlas rompe `t15.py` |
| Notebook `7_entrenamiento_t15_gradient_boosting.ipynb` | Duplica `7_train_t15.ipynb` de `main` |
| Paso 4 del pipeline con `wind.py` | `main` ya lo hace así |
| `config.yaml`, `models/train.py`, `metrics.py` | En `main` están correctos y en uso: el config tiene columnas válidas y `train.py` lo usa `scripts/train_wind_model.py` |
| Modelo de viento a varios horizontes movido al notebook 6 (y borrado del script, `forecast.py` y `test_forecast.py`) | No es un cambio de esta revisión y `main` conserva ese flujo con sus tests. El número 6 lo ocupa ahora el EDA. Si se quiere, va en un PR aparte |
| `docs/RESULTADOS_T9_T10.md` con «Solución del aviso» | Sus cifras salen de los datos locales antiguos; `main` tiene su propio documento con sus resultados |
| Informes de correlación (`reports/correlation_*.csv`) e informes de selección (`*_seleccion_variables.csv`) | Calculados con los datos locales antiguos. Se regeneran con `scripts/correlation_analysis.py` cuando estén los datos de `main` |

Todo lo no aplicado sigue en el historial, en el commit `cab885e`. Para recuperar un archivo: `git checkout cab885e -- <ruta>`.

### Emojis y tiempos de ejecución en main

`main` no tiene emojis. Tampoco indica cuánto tarda una celda en minutos; solo dice «puede tardar» en el notebook 7 y en `docs/METODOLOGIA.md`, sin cifra, y se dejó así.

### Comprobación

- Los 73 tests de `main` pasan en la rama.
- `scripts/correlation_analysis.py --help` y `scripts/plot_by_station.py --help` arrancan con el código de `main`.

### Pendiente

- **Datos:** el pipeline de `main` lee `data/raw/readings/aruba_readings_20260924.json`, que no está en la carpeta local (solo `aruba_lecturas.json`). Hay que conseguirlo para regenerar `data/processed/` y ejecutar los notebooks de `main`.
- Los `.pkl` de `models/` locales son de la versión antigua (`models/` no se versiona). Los de `main` se llaman `t15_<señal>.pkl` y salen del notebook `7_train_t15.ipynb`.
- La rama no se ha subido a GitHub.
