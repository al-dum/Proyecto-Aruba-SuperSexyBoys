# T9 y T10: modelos a t+15 min (Gradient Boosting)

Entrenamiento, comparación, evaluación y exportación de los modelos de pronóstico a
**15 minutos vista** para las dos señales del EDA (`notebooks/6_eda_notebook.ipynb`):

- **Viento → generación eólica** del parque Vader Piet (kW).
- **Consumo eléctrico de la isla** (kW). Es una serie modelada, no medida (ver Limitaciones).

Se siguen los capítulos 5–14 de `docs/EntrenamientoML.pdf` y `docs/METODOLOGIA.md` §7–9.

Todas las cifras de este documento salen de `reports/t15/` (última ejecución de
`notebooks/7_train_t15.ipynb`, con la curva V90 unificada en `features/wind.py`).

## Cómo reproducirlo

```bash
python scripts/run_data_pipeline.py   # pasos 0-5, EDA y entrenamiento
jupyter nbconvert --to notebook --execute --inplace notebooks/7_train_t15.ipynb   # solo el entrenamiento
pytest tests/test_t15.py tests/test_t15_seleccion.py   # no-fuga, ajuste de Ridge y ablación
```

| Fichero | Qué hace |
|---|---|
| `src/energy_dispatch/features/t15.py` | Dataset sin fuga: una fila por instante, rejilla regular de 5 min, variables solo con pasado, objetivo en t+15, split temporal con purga |
| `src/energy_dispatch/models/gradient_boosting.py` | El modelo principal: `DeltaRegressor` (aprende el cambio a 15 min) y `make_gradient_boosting` |
| `src/energy_dispatch/models/baselines.py` | Referencias: persistencia, naive estacional, media de entrenamiento y media por hora |
| `src/energy_dispatch/models/t15.py` | Catálogo `build_models` (qué se compara), métricas, validación cruzada temporal y alertas |
| `src/energy_dispatch/predict.py` | Predicción con el modelo exportado, desde Python o desde la terminal (ver README) |
| `notebooks/7_train_t15.ipynb` | T9 + T10 de principio a fin; escribe `reports/t15/`, `reports/figures/t15_*` y `models/gb_t15_*.pkl`. Con `PROBLEMS = ["wind"]` entrena solo viento |
| `src/energy_dispatch/evaluation/plots.py` | Gráficos: comparación de modelos con la dispersión entre folds, dispersión real frente a predicho y matriz de correlación (PDF §13.6) |
| `src/energy_dispatch/evaluation/redundancy.py` | Matriz de correlación, pares muy correlacionados y VIF de las variables del modelo (PDF §6–7) |
| `tests/test_t15.py` | El objetivo está exactamente a +15 min; no se cruzan huecos; la purga funciona; la media por hora solo aprende de train |
| `tests/test_t15_seleccion.py` | Ajuste de Ridge, one-hot del día, ablación, VIF y gráficos |

## Planteamiento

- **Cada fila es un instante de emisión t.** Variables: valor actual, retardos (5 min–2 h),
  incrementos, medias y desviaciones móviles hacia atrás (30 min, 1 h, 3 h), valor de ayer a
  la hora del objetivo, meteorología actual (media ponderada por distancia), viento de cada
  estación y calendario del instante objetivo (hora en seno/coseno, día de la semana,
  festivos de Aruba).
- **Viento:** se predice el viento del parque (km/h) y la generación se obtiene con la curva
  V90 (`wind_kmh_to_power_kw`), como en `docs/MODELO_GRADIENT_BOOSTING.md`. Las métricas se
  dan en kW de generación, que es lo que se entrega al despacho.
- **Se predice el cambio, no el nivel** (`DeltaRegressor`): a 15 min el valor actual explica
  casi todo y lo que hay que aprender es la variación. Además, los árboles no extrapolan: un
  árbol que predice niveles se queda clavado en el máximo de entrenamiento.
- **Split temporal 80/20** sobre 109 988 instantes:
  - Desarrollo: 1-sep-2025 a 6-jul-2026 (84 512 instantes).
  - Prueba: 6-jul-2026 a 17-sep-2026 (21 129 instantes).
  - Se purgan de desarrollo las filas cuyo objetivo cae dentro de prueba.
- **Validación (T9):** `TimeSeriesSplit` de 5 folds con `gap = 3` filas (15 min, el
  horizonte) sobre desarrollo. Imputación, escalado y one-hot van dentro del pipeline, así
  que se ajustan solo con el entrenamiento de cada fold (PDF §9.7 y §11.5).
- **Ridge recibe `day_of_week` en one-hot** (`ColumnTransformer`, PDF §5.2 y §11.3): como
  número del 0 al 6 supondría un orden y unas distancias entre días que no existen. Gradient
  Boosting la usa tal cual, porque los árboles solo cortan por umbrales (§5.5).
  `early_stopping` de Gradient Boosting desactivado: su validación interna es aleatoria.

## T9: entrenamiento y comparación

### Correlación y multicolinealidad de las variables del modelo (PDF §6–7)

Se calculan sobre **desarrollo** y sobre las variables numéricas que recibe el modelo (sin
`day_of_week`, que es categórica). Ficheros: `reports/t15/<señal>_correlacion_variables.csv`,
`<señal>_pares_correlados.csv`, `<señal>_vif.csv` y `reports/figures/t15_<señal>_matriz_correlacion.png`.

| | Viento (33 variables) | Demanda (28 variables) |
|---|---:|---:|
| Pares con \|r\| ≥ 0,95 | 32 | 34 |
| VIF ≤ 5 (aceptable) | 7 | 7 |
| VIF 5–10 (investigar) | 1 | 4 |
| VIF > 10 | 14 | 12 |
| VIF infinito (dependencia perfecta) | 11 | 5 |

Los VIF altos son **de esperar por construcción**: el valor actual, los retardos y las medias
móviles de una misma señal son casi la misma información desplazada en el tiempo (por
ejemplo, `mean_30min` tiene VIF ≈ 7 200 en viento). Las dependencias perfectas son
deliberadas:

- `diff_15min = now − lag_15min` y `diff_1h = now − lag_1h` son restas exactas.
- En viento, `now` (viento del parque) es la media ponderada por distancia de las tres
  estaciones, que también son variables.

Es el caso «Celsius y Fahrenheit» del PDF (§7.6). Para un modelo lineal sobran, y Ridge lo
tolera gracias a la penalización. Para Gradient Boosting **sí aportan**: un árbol solo compara
una variable con un umbral y no puede restar dos columnas. **No se elimina ninguna variable por
estos números** (§6.7): lo decide la ablación, que mide si el modelo empeora.

### Ajuste de hiperparámetros

72 configuraciones (`learning_rate`, `max_iter`, `max_leaf_nodes`, `min_samples_leaf`, `loss`)
× 5 folds por señal. Todas en `reports/t15/<señal>_gb_experimentos.csv`.

| | Viento | Demanda |
|---|---|---|
| `learning_rate` | 0.03 | 0.03 |
| `max_iter` | 200 | 200 |
| `max_leaf_nodes` | 31 | 31 |
| `min_samples_leaf` | 50 | 50 |
| `loss` | squared_error | absolute_error |

En viento, `squared_error` y `absolute_error` quedan prácticamente empatados (MAE de
validación 65.6 frente a 65.6 kW). En demanda gana `absolute_error`. Los dos casos usan la
configuración que da el informe (`reports/t15/<señal>_resumen.json`).

**Ridge también se ajusta** (PDF §12.7): compararlo con `alpha` fijo frente a 72
configuraciones de Gradient Boosting sería injusto. Se prueban 10 valores de `alpha`, de 10⁻⁴
a 10⁵, con las mismas particiones (`reports/t15/<señal>_ridge_experimentos.csv`):

| | Viento | Demanda |
|---|---|---|
| Mejor `alpha` | 10⁴ (MAE 74.3 kW) | 10⁻⁴ (MAE 613.5 kW) |
| Con `alpha = 1` | 74.8 kW | 613.7 kW |
| Peor | 10⁵ (78.1 kW) | 10⁵ (723.5 kW) |

En viento el óptimo queda dentro de la rejilla (10⁵ ya empeora). En demanda queda en el extremo
inferior, pero el MAE es el mismo de 10⁻⁴ a 10⁻² (diferencias de 0,02 kW): Ridge casi no
necesita regularización con 84 000 filas, y ampliar más la rejilla no cambiaría nada. En los
dos casos el efecto de `alpha` es pequeño: el ajuste no cambia la conclusión.

### Comparación en validación cruzada (MAE en kW, media ± desviación de 5 folds)

| Modelo | Viento → generación | Demanda |
|---|---:|---:|
| **Gradient Boosting** | **65.6 ± 3.6** | **514 ± 30** |
| Ridge (ajustado) | 74.3 ± 2.9 | 614 ± 31 |
| Persistencia | 102.1 ± 4.1 | 1 051 ± 62 |
| Media por hora | 416.6 ± 39.4 | 8 598 ± 2 696 |
| Naive estacional (ayer) | 575.8 ± 48.8 | 4 349 ± 206 |
| Media de entrenamiento | 1 187.5 ± 33.1 | 13 503 ± 1 289 |

Detalle por fold en `reports/t15/<señal>_cv_por_fold.csv`. Gráfico con las barras de error
entre folds en `reports/figures/t15_<señal>_comparacion_cv.png` (PDF §13.6, gráfico 3).

> **Advertencia (PDF §10.10):** el MAE de validación de Gradient Boosting es algo optimista,
> porque sus hiperparámetros se eligieron con estas mismas particiones. La estimación
> imparcial es la de la prueba (T10), que no ha intervenido en ninguna decisión.

### Ablación de variables (PDF §8 y §14.2)

Gradient Boosting, con los hiperparámetros elegidos y las mismas particiones, **quitando cada
vez un grupo entero de variables**. Se añaden dos variantes: solo la historia de la señal, y
todas más una columna de ruido aleatorio (la variable irrelevante del PDF). Se hace por grupos
y no variable a variable porque, con tanta redundancia, quitar una sola apenas cambiaría nada.
Solo usa desarrollo (`reports/t15/<señal>_ablacion_variables.csv`).

Cambio del MAE de validación respecto al modelo con todas las variables (kW; positivo = empeora):

| Variante | Viento (todas: 65.6 ± 3.6) | Demanda (todas: 514 ± 30) |
|---|---:|---:|
| Sin calendario | **+6.0** | **+54.4** |
| Solo historia de la señal | +5.1 | +69.6 |
| Sin historia de la señal | +2.1 | −0.9 |
| Sin viento del parque | — | +0.9 |
| Todas + ruido | −0.0 | +0.4 |
| Sin meteorología | −0.2 | −2.1 |
| Sin estaciones | −0.2 | — |

Lectura (una diferencia solo es clara si supera la desviación entre folds):

- **El calendario es el grupo que más aporta** en las dos señales. En demanda es lo único
  claramente necesario: el perfil diario del consumo depende de la hora y del tipo de día.
- **La historia de la señal aporta en viento** (+2.1 kW), aunque menos que el calendario. En
  demanda quitarla no empeora: el `DeltaRegressor` ya parte del valor actual y el calendario
  explica el cambio a 15 min.
- **Meteorología, estaciones y viento del parque no aportan de forma clara**: sus cambios
  (±2 kW) están muy por debajo de la desviación entre folds. En demanda encaja con que el
  consumo es sintético y su efecto del clima es suave y lento.
- **La columna de ruido no cambia nada**: Gradient Boosting no sobreajusta a variables
  irrelevantes.

Se mantienen todas las variables: quitar las que no aportan no mejora el MAE de forma
significativa, y la meteorología puede ser útil con datos reales o a horizontes más largos.
Simplificar el modelo es una opción razonable que se puede plantear en una iteración posterior.

## T10: evaluación en prueba y modelo final

La prueba se usa **una sola vez**, con los modelos reentrenados en todo desarrollo.

### Métricas en prueba (6-jul a 17-sep de 2026)

| Modelo | Viento: MAE kW | RMSE kW | R² | Demanda: MAE kW | RMSE kW | MAPE | R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting** | **64.8** | **101.7** | **0.996** | **575.7** | **730.1** | **0.46 %** | **0.998** |
| Ridge (ajustado) | 75.2 | 146.1 | 0.991 | 666.1 | 847.2 | 0.54 % | 0.997 |
| Persistencia | 106.4 | 181.6 | 0.986 | 1 182.6 | 1 461.3 | 0.96 % | 0.991 |
| Media por hora | 424.0 | 792.8 | 0.735 | 11 720.1 | 12 915.5 | 9.27 % | 0.313 |
| Naive estacional | 600.0 | 1 095.7 | 0.494 | 4 372.7 | 5 646.9 | 3.53 % | 0.869 |
| Media de entrenamiento | 1 244.1 | 1 543.5 | −0.004 | 16 310.3 | 19 495.6 | 12.50 % | −0.565 |

No se da MAPE para la generación: vale 0 a menudo y el MAPE no tiene sentido.

Gráficos en `reports/figures/`: serie real frente a predicha de los dos primeros días
(`t15_<señal>_real_vs_predicho.png`), **dispersión real frente a predicho con la diagonal
y = ŷ** (`t15_<señal>_dispersion_real_predicho.png`, PDF §13.6, gráfico 1) y residuos
(`t15_<señal>_residuos.png`).

### Por horizonte (MAE en kW, prueba)

| Horizonte | Viento: GB | Ridge | Persistencia | Demanda: GB | Ridge | Persistencia |
|---|---:|---:|---:|---:|---:|---:|
| 5 min | **38** | 40 | 47 | **329** | 349 | 477 |
| **15 min** | **65** | 75 | 106 | **576** | 666 | 1 183 |
| 30 min | **93** | 117 | 194 | **819** | 1 064 | 2 213 |
| 1 h | **136** | 186 | 365 | **1 188** | 1 794 | 4 223 |

Gradient Boosting gana en todos los horizontes y en las dos señales.

### Cerca de los umbrales de seguridad (T2)

**Viento** (alertas del paso 3 sobre el viento del parque a t+15: crítico < 22.2 km/h,
moderado < 31.4 km/h). Hay 6 152 instantes con alerta crítica real en la prueba:

| Modelo | Acierto de alerta | Críticas detectadas | Falsas alarmas críticas | Críticas no avisadas | MAE kW a ±2 km/h de un umbral |
|---|---:|---:|---:|---:|---:|
| **Gradient Boosting** | **98.8 %** | **98.1 %** | **136** | **114** | **56.6** |
| Ridge | 98.2 % | 97.9 % | 243 | 131 | 73.3 |
| Persistencia | 97.6 % | 96.0 % | 245 | 248 | 104.5 |

**Demanda** (horas punta = 10 % de mayor consumo, 2 113 instantes; calor = temperatura ≥ 30.3 °C,
umbral moderado del documento de umbrales, 8 014 instantes):

| Modelo | MAE kW en punta | MAE kW con calor |
|---|---:|---:|
| **Gradient Boosting** | **682** | **590** |
| Ridge | 857 | 698 |
| Persistencia | 1 377 | 1 576 |

Error por hora local en `reports/t15/<señal>_test_error_por_hora.csv` y
`reports/figures/t15_<señal>_error_por_hora.png`:

- **Viento:** Ridge y persistencia fallan más a las 18 h (212 y 226 kW). Gradient Boosting
  tiene su peor hora a las 3 h (92 kW) y su mejor a las 12 h (47 kW).
- **Demanda:** Gradient Boosting falla más a las 20 h (691 kW) y menos a las 2 h (463 kW).
  Su error es mayor de 9 h a 22 h, cuando el consumo es alto.

### Elección del modelo final

La elección se hace con la **validación cruzada** sobre desarrollo. La prueba solo
**confirma** que la elección se sostiene con datos que no intervinieron en ninguna decisión
(PDF §12.9).

- **Viento: Gradient Boosting.** En validación cruzada, 65.6 ± 3.6 kW frente a 74.3 ± 2.9 kW de
  Ridge ajustado. La diferencia (8.7 kW) es más del doble de la desviación entre folds de
  cualquiera de los dos.
  - La prueba lo confirma: 64.8 frente a 75.2 kW.
  - Cerca de los umbrales de seguridad es mejor en todo: menos falsas alarmas críticas (136
    frente a 243), menos críticas sin avisar (114 frente a 131, el 1.9 % de las reales) y
    menor error a ±2 km/h de un umbral (57 frente a 73 kW).
  - Si en la interfaz no se quiere perder ninguna crítica, conviene un pronóstico
    conservador (`loss="quantile"`, cuantil 0.3) o un margen sobre el umbral.
- **Demanda: Gradient Boosting.** En validación cruzada, 514 ± 30 kW frente a 614 ± 31 kW de
  Ridge: unas tres desviaciones entre folds. La prueba lo confirma (576 frente a 666 kW), y
  también es mejor en todos los horizontes y en las horas punta y de calor.

### Exportación

`models/gb_t15_wind.pkl` y `models/gb_t15_demand.pkl` (joblib). Cada fichero es un
diccionario con el modelo y lo necesario para usarlo en `predict.py`:

```python
import joblib
bundle = joblib.load("models/gb_t15_demand.pkl")
bundle["model"].predict(X)   # X = build_dataset(instant_table(lecturas, estaciones), "demand")
bundle["features"], bundle["horizon"], bundle["history_needed"], bundle["test_metrics"]
bundle["versions"]           # Python 3.14.8, scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.4
```

- Para el viento, `predict` devuelve km/h: la generación es
  `wind_kmh_to_power_kw(pred)` y la alerta `wind_alert(pred)`.
- Se necesitan **24 h de lecturas previas** cada 5 min (retardos, medias móviles y "ayer a la
  misma hora").
- Se entrenó con las mismas versiones que el `.venv` del proyecto y se comprobó que el
  modelo recargado reproduce las mismas predicciones (PDF §13.3). Cargarlo con otra versión de
  scikit-learn puede fallar o avisar.
- Para cargarlo hay que poder importar `energy_dispatch` (`pip install -e .` o
  `PYTHONPATH=src`).

## Limitaciones

- **El MAE de validación de Gradient Boosting es algo optimista** (PDF §10.10): se eligió entre
  72 configuraciones con las mismas particiones con las que se mide. No se ha hecho validación
  cruzada anidada, que el propio PDF considera prescindible si hay una prueba final reservada,
  como aquí.
- **El consumo es sintético** (paso 5). El modelo aprende a reproducir el generador de
  `consumption.py`, no la demanda real de Aruba. El generador usa la hora, el tipo de día y
  la temperatura suavizada con vida media de 2 h, que coincide con la variable
  `temperature_ewm_2h` del modelo. Además, fija el nivel con la media de cada mes completo y
  calibra el pico con la serie entera, incluido el periodo de prueba (fuga por
  preprocesamiento, PDF §9.6). El R² ≈ 0,998 refleja en buena parte que el modelo recupera
  la fórmula del generador. Los números de demanda miden la calidad sobre esa estimación, no
  en producción.
- **Un año de datos, pero una sola prueba corta.** Las lecturas cubren del 1-sep-2025 al
  17-sep-2026 y tienen 36 huecos de red. La prueba cubre 10 semanas (julio a septiembre), así
  que no valida el comportamiento en otras estaciones del año.
- **A 15 min el viento casi no cambia** (la persistencia falla 0.18 km/h de media). La ventaja
  de cualquier modelo es pequeña en términos absolutos; la mejora de Gradient Boosting sobre la
  persistencia es del 39 % en kW a 15 min y crece hasta el 63 % a 1 h.
- **Sin pronóstico meteorológico numérico (NWP).** Todas las variables salen de las estaciones
  y del pasado, así que a horizontes más largos el modelo no puede anticipar cambios de tiempo
  que no se ven en las estaciones.
