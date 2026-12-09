# T9 y T10: modelos a t+15 min (Gradient Boosting)

Entrenamiento, comparación, evaluación y exportación de los modelos de pronóstico a
**15 minutos vista** para las dos señales del EDA (`notebooks/5_eda_notebook.ipynb`):

- **Viento → generación eólica** del parque Vader Piet (kW).
- **Consumo eléctrico de la isla** (kW).

Se siguen los capítulos 9–13 de `docs/EntrenamientoML.pdf` y `docs/METODOLOGIA.md` §7–9.

<!-- [REVISIÓN 2026-12-08] Aviso añadido -->
> **Revisión 2026-12-08: cifras pendientes de actualizar.** Se añadió la selección de variables
> (notebook 7, sección 4.2) y el modelo pasa a usar solo **señal + calendario** (20 variables en
> vez de 29–34). Las tablas de abajo son de la versión anterior, con todas las variables. Al volver
> a ejecutar el notebook 7 se regeneran `reports/t15/` y los `.pkl`; entonces hay que copiar aquí
> las cifras nuevas. En la validación cruzada de la selección, el conjunto reducido fue mejor:
> viento 80 frente a 86 kW, demanda 640 frente a 646 kW (con hiperparámetros provisionales).

<!-- [REVISIÓN 2026-12-08] Línea añadida: enlace a la solución del aviso -->
La solución del aviso, con las cifras de la nueva ejecución, está en la sección [Solución del aviso](#solución-del-aviso) al final de este documento.

## Cómo reproducirlo

1. `python scripts/run_data_pipeline.py` (el paso 5 necesita el Excel del CBS en `data/external/`).
<!-- [REVISIÓN 2026-12-08] Eliminada la mención al tiempo de ejecución del notebook -->
2. Ejecutar todas las celdas de `notebooks/7_entrenamiento_t15_gradient_boosting.ipynb`.
3. `pytest tests/test_t15.py` para las comprobaciones de no-fuga.

| Fichero | Qué hace |
|---|---|
| `notebooks/7_entrenamiento_t15_gradient_boosting.ipynb` | T9 + T10 paso a paso y explicados; escribe `reports/t15/`, `reports/figures/t15_*` y `models/gb_t15_*.pkl` |
| `src/energy_dispatch/features/t15.py` | Dataset sin fuga: una fila por instante, rejilla regular de 5 min, variables solo con pasado, objetivo en t+15, split temporal con purga |
| `src/energy_dispatch/models/t15.py` | Baselines, Ridge, Gradient Boosting, métricas, validación cruzada temporal, alertas |
| `tests/test_t15.py` | Si se cambian los datos posteriores a t, las variables de las filas ≤ t no cambian; el objetivo está exactamente a +15 min; no se cruzan huecos; la purga funciona |

## Planteamiento

<!-- [REVISIÓN 2026-12-08] Cambiado: antes la lista incluía meteorología y viento de cada estación como entradas del modelo. -->
<!-- [REVISIÓN 2026-12-08] Corregido tras la ejecución: el viento usa solo la señal (16 variables), la demanda señal + calendario (20). -->
- **Cada fila es un instante de emisión t.** Variables de la señal: valor actual, retardos
  (5 min–2 h), incrementos, medias y desviaciones móviles hacia atrás (30 min, 1 h, 3 h) y valor
  de ayer a la hora del objetivo. Variables de calendario del instante objetivo: hora en
  seno/coseno, día de la semana y festivos de Aruba. El modelo de **viento** usa solo la señal
  (16 variables); el de **demanda**, señal + calendario (20 variables).
- **Selección de variables** (notebook 7, sección 4.2): se comparan con validación cruzada
  cuatro conjuntos (solo el valor actual; señal; señal + calendario; todo). La meteorología
  actual y el viento de cada estación no mejoran a 15 min y se quedan fuera. `build_dataset`
  los sigue calculando para la comparación y para el análisis de calor.
- **Viento:** se predice el viento del parque (km/h) y la generación se obtiene con la curva
  V90 (`wind_kmh_to_power_kw`), como en `docs/MODELO_GRADIENT_BOOSTING.md`. Las métricas se
  dan en kW de generación, que es lo que se entrega al despacho.
- **Se predice el cambio, no el nivel** (`DeltaRegressor`): a 15 min el valor actual explica
  casi todo y lo que hay que aprender es la variación. Además, los árboles no extrapolan: un
  árbol que predice niveles se queda clavado en el máximo de entrenamiento.
- **Split temporal 80/20:** desarrollo del 31-mar al 12-jun de 2026 (20 957 instantes) y
  prueba del 12-jun al 30-jun (5 241). Se purgan de desarrollo las filas cuyo objetivo cae
  dentro de prueba.
- **Validación (T9):** `TimeSeriesSplit` de 5 folds con `gap = 3` filas (15 min, el
  horizonte) sobre desarrollo. Imputación y escalado van dentro del pipeline.
  `early_stopping` de Gradient Boosting desactivado: su validación interna es aleatoria.

## T9: entrenamiento y comparación

### Ajuste de hiperparámetros

72 configuraciones (`learning_rate`, `max_iter`, `max_leaf_nodes`, `min_samples_leaf`, `loss`)
× 5 folds por señal. Todas en `reports/t15/<señal>_gb_experimentos.csv`.

| | Viento | Demanda |
|---|---|---|
| `learning_rate` | 0.03 | 0.03 |
| `max_iter` | 500 | 200 |
| `max_leaf_nodes` | 7 | 15 |
| `min_samples_leaf` | 50 | 200 |
| `loss` | absolute_error | absolute_error |

En las dos señales gana `absolute_error` con árboles pequeños. Es lo mismo que se vio a 1 h:
a corto plazo el cambio de la señal es casi todo ruido y un modelo flexible con pérdida
cuadrática lo persigue (peor configuración: 96 kW en viento y 716 kW en demanda).

### Comparación en validación cruzada (MAE en kW, media ± desviación de 5 folds)

| Modelo | Viento → generación | Demanda |
|---|---:|---:|
| **Gradient Boosting** | **79 ± 5** | **638 ± 13** |
| Ridge | 92 ± 16 | 741 ± 28 |
| Persistencia | 118 ± 6 | 1 280 ± 49 |
| Media por hora | 502 ± 62 | 7 269 ± 2 211 |
| Naive estacional (ayer) | 684 ± 118 | 5 796 ± 991 |
| Media de entrenamiento | 1 347 ± 34 | 15 425 ± 1 399 |

Detalle por fold en `reports/t15/<señal>_cv_por_fold.csv`.

## T10: evaluación en prueba y modelo final

La prueba se usa **una sola vez**, con los modelos reentrenados en todo desarrollo.

### Métricas en prueba (12–30 de junio)

| Modelo | Viento: MAE kW | RMSE kW | R² | Demanda: MAE kW | RMSE kW | MAPE | R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting** | 79.0 | 129.8 | 0.992 | **625** | **788** | **0.52 %** | 0.998 |
| Ridge | **76.6** | **128.8** | 0.992 | 717 | 909 | 0.59 % | 0.997 |
| Persistencia | 104.3 | 157.2 | 0.988 | 1 299 | 1 622 | 1.08 % | 0.991 |

No se da MAPE para la generación: vale 0 a menudo y el MAPE no tiene sentido.

### Por horizonte (MAE en kW, prueba)

| Horizonte | Viento: GB | Ridge | Persistencia | Demanda: GB | Ridge | Persistencia |
|---|---:|---:|---:|---:|---:|---:|
| 5 min | 43 | 41 | 47 | 357 | 377 | 523 |
| **15 min** | **79** | 77 | 104 | **625** | 717 | 1 299 |
| 30 min | 124 | 122 | 190 | 902 | 1 142 | 2 441 |
| 1 h | 151 | 195 | 356 | 1 295 | 1 935 | 4 697 |

### Cerca de los umbrales de seguridad (T2)

**Viento** (alertas del paso 3 sobre el viento del parque a t+15: crítico < 22.2 km/h,
moderado < 31.4 km/h):

| Modelo | Acierto de alerta | Críticas detectadas | Falsas alarmas críticas | Críticas no avisadas | MAE kW a ±2 km/h de un umbral |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting | **98.0 %** | 96.8 % | **60** | 47 | **83** |
| Ridge | 97.7 % | **98.3 %** | 93 | **25** | 85 |
| Persistencia | 97.5 % | 95.7 % | 66 | 64 | 112 |

**Demanda** (horas punta = 10 % de mayor consumo; calor = temperatura ≥ 30.3 °C, umbral
moderado del documento de umbrales):

| Modelo | MAE kW en punta | MAE kW con calor |
|---|---:|---:|
| **Gradient Boosting** | **760** | **647** |
| Ridge | 982 | 771 |
| Persistencia | 1 611 | 1 684 |

Error por hora local en `reports/t15/<señal>_test_error_por_hora.csv` y
`reports/figures/t15_<señal>_error_por_hora.png`. En viento todos los modelos fallan más a
las 18 h (el cambio diario brusco ya visto a 1 h); Gradient Boosting es el que menos.

### Elección del modelo final

- **Demanda: Gradient Boosting**, sin discusión. Es el mejor en validación y en prueba, reduce
  el error de la persistencia a la mitad y es el mejor justo cuando más importa al despacho
  (puntas y calor).
- **Viento: Gradient Boosting**, con matices. Se elige por validación cruzada (79 frente a
  92 kW de Ridge y con la mitad de variabilidad entre folds). En prueba Ridge queda 2.4 kW por
  delante, una diferencia menor que la desviación entre folds: a 15 min están empatados y los
  dos mejoran la persistencia un 24–27 %. La balanza se inclina hacia Gradient Boosting porque
  es mucho mejor desde 1 h (151 frente a 195 kW), da menos falsas alarmas críticas y falla menos
  en la hora punta de error (18 h). A cambio, deja sin avisar más alertas críticas que Ridge
  (47 frente a 25): si en la interfaz se prefiere no perder ninguna, conviene un pronóstico
  conservador (`loss="quantile"`, cuantil 0.3) o un margen sobre el umbral.

### Exportación

`models/gb_t15_wind.pkl` y `models/gb_t15_demand.pkl` (joblib). Cada fichero es un
diccionario con el modelo y lo necesario para usarlo en `predict.py` (T12):

```python
import joblib
bundle = joblib.load("models/gb_t15_demand.pkl")
bundle["model"].predict(X)   # X = build_dataset(instant_table(lecturas, estaciones), "demand")
bundle["features"], bundle["horizon"], bundle["history_needed"], bundle["test_metrics"]
bundle["versions"]           # Python 3.14, scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.4
```

- Para el viento, `predict` devuelve km/h: la generación es
  `wind_kmh_to_power_kw(pred)` y la alerta `wind_alert(pred)`.
- Se necesitan **24 h de lecturas previas** cada 5 min (retardos, medias móviles y "ayer a la
  misma hora").
- Se entrenó con las mismas versiones que el `.venv` del proyecto y se comprobó que el
  modelo recargado reproduce las mismas predicciones (PDF §13.3). Cargarlo con otra versión de
  scikit-learn puede fallar o avisar.
- Para cargarlo hay que poder importar `energy_dispatch` (`pip install -e .`).

## Limitaciones

- **El consumo es sintético** (paso 5). El modelo aprende a reproducir el generador de
  `consumption.py`, no la demanda real de Aruba. Además, ese generador fija el nivel con la
  media de cada mes completo, así que la serie ya "conoce" su media mensual. Los números de
  demanda miden la calidad sobre esa estimación, no en producción.
- **Solo tres meses** (abril–junio): no hay estacionalidad anual. La prueba cubre 19 días de
  junio.
- **A 15 min el viento casi no cambia** (la persistencia falla 0.17 km/h de media). La ventaja
  de cualquier modelo es pequeña en términos absolutos; donde Gradient Boosting aporta de
  verdad es a partir de 30 min–1 h.

<!-- [REVISIÓN 2026-12-08] Sección nueva: cifras de la ejecución del notebook 7 tras la selección de variables -->
## Solución del aviso

Cifras de la ejecución del notebook 7 del 8 de diciembre de 2026, con la selección de variables
de la sección 4.2. Sustituyen a las tablas anteriores de este documento, que se conservan como
referencia de la versión con todas las variables. Mismo split, mismos folds y misma prueba.

### Selección de variables (validación cruzada, MAE en kW)

<!-- [REVISIÓN 2026-12-08] Cambiado: los conjuntos pasan de elegirse en cada ejecución a fijarse por señal -->
Configuración provisional de Gradient Boosting (`PARAMS_SELECCION`). En esta ejecución el
conjunto se eligió con una regla automática (el más pequeño a menos de un 1 % del mejor).
Después se fijó un conjunto por señal en `DEFAULT_GROUPS` (`features/t15.py`), el mismo que
salió aquí, y el notebook pasó a comprobarlo en vez de elegirlo (ver el último punto).

| Conjunto | Variables (viento / demanda) | Viento | Demanda |
|---|---:|---:|---:|
| Solo valor actual | 1 / 1 | 118.6 ± 5.6 | 1 282.0 ± 54.7 |
| Señal | 16 / 16 | **80.7 ± 5.7** (fijado) | 719.1 ± 31.1 |
| Señal + calendario | 20 / 20 | 79.9 ± 6.5 | **639.3 ± 14.9** (fijado) |
| Todas | 34 / 29 | 84.5 ± 4.9 | 646.1 ± 15.6 |

- **Viento:** señal y señal + calendario quedan prácticamente empatados (diferencia de 0.8 kW,
  menor que la desviación entre folds). La regla elige el conjunto más pequeño, la señal sola. El
  margen frente al límite del 1 % es de 0.008 kW: la elección es frágil y con otra versión de las
  librerías puede salir señal + calendario. En la práctica ambos son equivalentes.
- **Demanda:** el calendario sí aporta (719 frente a 639 kW). La meteorología y el viento del
  parque no (646 kW).
- En las dos señales, el conjunto con todas las variables es peor que el elegido.
<!-- [REVISIÓN 2026-12-08] Punto añadido -->
- **Conjuntos fijados.** Como la elección del viento dependía de 0.008 kW, los conjuntos se
  fijaron en el código: viento = señal y demanda = señal + calendario. Son los que usan los
  `.pkl` y las cifras de esta sección. La sección 4.2 del notebook ya no elige: muestra la
  comparación y avisa si el conjunto fijado supera en más de un 1 % al mejor. En el viento ese
  aviso puede aparecer en alguna ejecución sin indicar un problema real, porque los dos
  conjuntos empatan dentro de la variación entre folds.

### Hiperparámetros elegidos

| | Viento | Demanda |
|---|---|---|
| `learning_rate` | 0.03 | 0.03 |
| `max_iter` | 500 | 200 |
| `max_leaf_nodes` | 15 | 15 |
| `min_samples_leaf` | 50 | 200 |
| `loss` | absolute_error | absolute_error |

Peor configuración: 100.2 kW en viento y 702.1 kW en demanda. En demanda, `squared_error` queda
casi empatada con `absolute_error` (635.6 frente a 635.2 kW).

### Comparación en validación cruzada (MAE en kW, media ± desviación de 5 folds)

| Modelo | Viento → generación | Demanda |
|---|---:|---:|
| **Gradient Boosting** | **79.4 ± 5.4** | **635.2 ± 16.7** |
| Ridge | 89.0 ± 5.6 | 739.9 ± 29.3 |
| Persistencia | 118.0 ± 5.5 | 1 280.4 ± 48.7 |
| Media por hora | 502.3 ± 62.0 | 7 269.0 ± 2 211.4 |
| Naive estacional (ayer) | 684.0 ± 118.1 | 5 795.8 ± 990.7 |
| Media de entrenamiento | 1 347.1 ± 33.5 | 15 425.1 ± 1 399.3 |

### Métricas en prueba (12–30 de junio)

| Modelo | Viento: MAE kW | RMSE kW | R² | Demanda: MAE kW | RMSE kW | MAPE | R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting** | **72.3** | **125.0** | 0.993 | **624** | **787** | **0.52 %** | 0.998 |
| Ridge | 79.3 | 131.4 | 0.992 | 722 | 915 | 0.60 % | 0.997 |
| Persistencia | 104.3 | 157.2 | 0.988 | 1 299 | 1 622 | 1.08 % | 0.991 |

### Por horizonte (MAE en kW, prueba)

| Horizonte | Viento: GB | Ridge | Persistencia | Demanda: GB | Ridge | Persistencia |
|---|---:|---:|---:|---:|---:|---:|
| 5 min | 40 | 42 | 47 | 357 | 379 | 523 |
| **15 min** | **72** | 79 | 104 | **624** | 722 | 1 299 |
| 30 min | 111 | 130 | 190 | 900 | 1 152 | 2 441 |
| 1 h | 171 | 223 | 355 | 1 291 | 1 946 | 4 697 |

### Cerca de los umbrales de seguridad (T2)

**Viento:**

| Modelo | Acierto de alerta | Críticas detectadas | Falsas alarmas críticas | Críticas no avisadas | MAE kW a ±2 km/h de un umbral |
|---|---:|---:|---:|---:|---:|
| **Gradient Boosting** | **98.0 %** | **97.9 %** | 71 | **32** | **78** |
| Ridge | 97.5 % | 97.0 % | 87 | 44 | 89 |
| Persistencia | 97.5 % | 95.7 % | **66** | 64 | 112 |

**Demanda:**

| Modelo | MAE kW en punta (10 %) | MAE kW con calor |
|---|---:|---:|
| **Gradient Boosting** | **760** | **645** |
| Ridge | 978 | 773 |
| Persistencia | 1 611 | 1 684 |

En las dos señales la hora con más error sigue siendo las 18 h locales (Gradient Boosting: 246 kW
en viento y 839 kW en demanda), y Gradient Boosting sigue siendo el modelo que menos falla en
esa hora.

### Qué cambia respecto a la versión con todas las variables

| | Antes (todas las variables) | Ahora (variables seleccionadas) |
|---|---:|---:|
| Viento, GB, MAE prueba 15 min | 79.0 kW | **72.3 kW** (−8.5 %) |
| Viento, Ridge, MAE prueba 15 min | 76.6 kW | 79.3 kW |
| Viento, GB, críticas no avisadas | 47 | **32** |
| Viento, GB, MAE prueba a 1 h | **151 kW** | 171 kW |
| Demanda, GB, MAE prueba 15 min | 625 kW | 624 kW |
| Demanda, GB, MAE prueba a 1 h | 1 295 kW | 1 291 kW |
| Variables del modelo (viento / demanda) | 34 / 29 | 16 / 20 |

- **Viento a 15 min:** desaparece el empate con Ridge. Gradient Boosting pasa a ser el mejor
  también en prueba (72 frente a 79 kW) y además deja sin avisar menos alertas críticas que Ridge
  (32 frente a 44). Los dos matices de la elección anterior quedan resueltos.
- **Demanda:** mismo error con 20 variables en vez de 29. El modelo es más simple sin perder
  precisión.
- **Viento a 1 h:** empeora (151 → 171 kW). La selección se hizo para 15 min; a horizontes más
  largos, el viento de cada estación y el calendario sí aportan información. Si se usa un modelo
  a 1 h, hay que repetir la selección de variables para ese horizonte en vez de reutilizar la de
  15 min.

### Elección del modelo final

Se mantiene **Gradient Boosting para las dos señales**, ahora con más claridad en el viento: es
el mejor en validación cruzada y en prueba, y el que mejor avisa las alertas críticas. Los
`.pkl` de `models/` corresponden a esta ejecución.
