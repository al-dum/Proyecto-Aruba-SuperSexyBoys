# T9 y T10: modelos a t+15 min (Gradient Boosting)

> **Resultados históricos, anteriores al protocolo causal corregido.** No se han
> regenerado métricas ni modelos. El código actual usa consumo `causal_v2`, limpieza
> sin vecino futuro y selección conjunta de algoritmo/entradas en desarrollo.
> Las cifras de este documento no validan ese código nuevo. Una repetición sobre
> estas mismas fechas será una reevaluación, no una prueba independiente.
> El modelo seleccionado se guardará en `models/t15_<problema>.pkl`; los
> `gb_t15_*` quedan como benchmarks. Consulta [METODOLOGIA.md](METODOLOGIA.md).

Revisión documental: **2 de diciembre de 2026**, sin reentrenar ni modificar los
artefactos. Los paquetes consultados se crearon el **30 de noviembre de 2026**
(`wind`: 13:59:59 UTC; `demand`: 14:05:27 UTC). El diagnóstico de las 18:00 es
posterior a esa evaluación y no supone una nueva selección de modelos.

Entrenamiento, comparación, evaluación y exportación de los modelos de pronóstico a
**15 minutos vista** para las dos señales del EDA (`notebooks/6_eda_notebook.ipynb`):

- **Viento → generación eólica** del parque Vader Piet (kW).
- **Consumo eléctrico de la isla** (kW). Es una serie modelada, no medida (ver Limitaciones).

Se siguen los capítulos 5–14 de `docs/EntrenamientoML.pdf` y `docs/METODOLOGIA.md` §4–7.

Las métricas salen de los CSV/JSON disponibles en `reports/t15/`; periodos y
versiones se contrastan con los paquetes de `models/`. Las salidas incrustadas en
los notebooks pueden pertenecer a ejecuciones anteriores. La curva V90 está
unificada en `features/wind.py`.

## Cómo reproducirlo

```bash
python scripts/run_data_pipeline.py   # pasos 0-5, EDA y entrenamiento
jupyter nbconvert --to notebook --execute --inplace notebooks/7_train_t15.ipynb   # solo el entrenamiento
python -m pytest tests/test_t15.py tests/test_t15_seleccion.py
python -m energy_dispatch.evaluation.wind_diagnostics   # solo auditoría, sin fit
```

Las dos primeras alternativas **sobrescriben salidas** y ejecutan también el
diagnóstico 4.2.1 solo si se activa `RUN_WIND_AUDIT`; no deben lanzarse seguidas salvo que se
pretenda repetir el experimento. El script no guarda las salidas de celdas dentro
del `.ipynb`; `nbconvert --inplace` sí lo reescribe. Requieren los datos externos y
el entorno descritos en el README.

| Fichero | Qué hace |
|---|---|
| `src/energy_dispatch/features/t15.py` | Controles temporales: una fila por instante, rejilla regular de 5 min, entradas de t/pasado y calendario conocido, objetivo t+15 y purga; no corrige dependencias previas del consumo simulado |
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
  dan en kW de generación, la magnitud prevista para el futuro despacho. La curva
  modela un máximo de 27 MW tras pérdidas del 10 %, frente a 30 MW nominales.
- **Se predice el cambio, no el nivel** (`DeltaRegressor`): a 15 min el valor actual explica
  casi todo y lo que hay que aprender es la variación. Además, los árboles no extrapolan: un
  árbol que predice niveles se queda clavado en el máximo de entrenamiento.
- **Split temporal 80/20:** la rejilla tiene 109 988 posiciones, incluidos huecos,
  pero el reparto se hace sobre **105 644 ejemplos elegibles** con señal actual y
  respuesta futura. El CSV del paso 5 tiene 105 656 instantes observados.
  - Desarrollo: 1-sep-2025 00:20 a 6-jul-2026 12:40 UTC (84 512 ejemplos).
  - Prueba: 6-jul-2026 13:00 a 17-sep-2026 21:40 UTC (21 129 ejemplos).
  - Se purgan tres ejemplos de desarrollo cuya respuesta alcanza prueba. Las
    fechas anteriores son de emisión; las respuestas son quince minutos posteriores.
- **Validación (T9):** `TimeSeriesSplit` de 5 folds con `gap = 3` filas sobre desarrollo.
  El gap no mide minutos: excluye al menos 15 min de la rejilla original y puede
  cubrir más tiempo si faltan ejemplos. Imputación, escalado y one-hot van dentro del pipeline, así
  que se ajustan solo con el entrenamiento de cada fold (PDF §9.7 y §11.5).
- **Ridge recibe `day_of_week` en one-hot** (`ColumnTransformer`, PDF §5.2 y §11.3): como
  número del 0 al 6 impondría un efecto lineal del código del día. Gradient Boosting
  recibe esos códigos y corta por umbrales: no impone distancias lineales, aunque
  la codificación sí condiciona las agrupaciones posibles.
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

Es el caso «Celsius y Fahrenheit» del PDF (§7.6). Son redundantes para un modelo
lineal y Ridge tolera esa dependencia mediante la penalización. Una diferencia
explícita puede facilitar los cortes de los árboles, pero su utilidad se mide:
no se deduce del VIF. **No se elimina ninguna variable** por estos informes ni
automáticamente por la ablación. El paquete conserva 34 entradas eólicas y 29 de
demanda; la tabla anterior excluye una categórica en cada caso.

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
inferior, pero los MAE de 10⁻⁴ a 10⁻² difieren menos de 0,01 kW.
La parte baja de esta rejilla muestra poca sensibilidad; no permite asegurar
qué ocurriría fuera de ella ni declarar innecesaria la regularización.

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

> **Advertencia:** los errores CV de Ridge y Gradient Boosting pueden ser optimistas
> porque sus parámetros se eligieron con estas mismas ventanas. Las desviaciones
> entre folds no son intervalos de confianza ni contrastes de significación.
> La prueba aporta la comparación final del experimento fijado, no elimina las
> limitaciones de las señales simuladas o de su fuente.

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

Lectura descriptiva, sin interpretar una desviación entre folds como significación:

- **Retirar el calendario produce el mayor aumento de MAE entre las retiradas de
  un único grupo** en ambos problemas. En demanda es coherente con la fórmula
  simulada; en viento debe leerse junto al artefacto horario de las 18:00.
- Retirar las entradas de historia aumenta el MAE eólico en 2,1 kW; en demanda
  lo reduce en 0,9 kW. Incluso `sin_historia_senal` mantiene `now` como ancla de
  `DeltaRegressor`: no es un modelo que ignore completamente la señal actual.
- Retirar meteorología, estaciones o viento del parque produce cambios pequeños
  en estas configuraciones. No demuestra inutilidad general de esos grupos.
- Añadir ruido cambia el MAE en −0,02 kW y +0,40 kW. Este ensayo no evidencia un
  deterioro importante; no demuestra inmunidad general al sobreajuste.

Se mantienen todas las variables por diseño del flujo. La ablación conserva los
hiperparámetros del modelo completo y no vuelve a optimizar cada variante;
simplificar y comprobar estabilidad queda como posible experimento posterior.

## T10: evaluación en prueba y modelo final

Cada modelo se ajusta con todo desarrollo y se evalúa en la prueba para la
configuración fijada. Los análisis por segmentos, horizontes y el diagnóstico
posterior consultan pruebas ya vistas; no autorizan a volver a seleccionar con
ellas y llamarlas evaluaciones independientes.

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

En estos informes, Gradient Boosting tiene menor MAE que Ridge y persistencia en
todos los horizontes. Se reutilizan los parámetros de t+15; los objetivos y
ejemplos/cortes se reconstruyen para cada horizonte. No se hace selección
independiente por horizonte ni se exportan cuatro modelos operativos.

### Cerca de los umbrales de seguridad (T2)

**Viento:** se aplica la misma convención de alertas al viento del parque a t+15,
no a cada estación: crítico <22,2 km/h o ≥90 km/h por *cut-out*; moderado desde
el límite crítico inferior hasta <31,4 km/h. Los umbrales de velocidad se
invierten antes de pérdidas sobre el 15/40 % nominales; no equivalen a esos
porcentajes de potencia neta. Hay **6 152 etiquetas críticas observadas**
en la serie estimada de prueba, no alertas verificadas en operación real.

| Modelo | Acierto de alerta | Críticas detectadas | Falsas alarmas críticas | Críticas no avisadas | MAE kW a ±2 km/h de un umbral |
|---|---:|---:|---:|---:|---:|
| **Gradient Boosting** | **98.8 %** | **98.1 %** | **136** | **114** | **56.6** |
| Ridge | 98.2 % | 97.9 % | 243 | 131 | 73.3 |
| Persistencia | 97.6 % | 96.0 % | 245 | 248 | 104.5 |

**Demanda** (horas punta = 10 % de mayor consumo, 2 113 instantes; calor = temperatura ≥ 30.3 °C,
umbral moderado del documento de umbrales, 8 014 instantes):

La temperatura es la entrada disponible en t, no un pronóstico observado en
t+15. El percentil se calcula para describir la prueba, no como predictor.
El umbral contextual de temperatura no constituye una alerta de demanda validada.

| Modelo | MAE kW en punta | MAE kW con calor |
|---|---:|---:|
| **Gradient Boosting** | **682** | **590** |
| Ridge | 857 | 698 |
| Persistencia | 1 377 | 1 576 |

Error por hora local en `reports/t15/<señal>_test_error_por_hora.csv` y
`reports/figures/t15_<señal>_error_por_hora.png`:

- **Viento:** Ridge y persistencia fallan más a las 18 h (212 y 226 kW). Gradient Boosting
  tiene su peor hora a las 3 h (92 kW) y su mejor a las 12 h (47 kW).
  **Auditoría posterior:** el pico se concentra en los objetivos de las 18:00, 18:05 y
  18:10 y coincide con una discontinuidad ya presente en el JSON original a las
  22:00 UTC. No debe atribuirse sin más a meteorología real; véase el
  [diagnóstico reproducible del pico eólico](DIAGNOSTICO_PICO_EOLICO_18H.md).
- **Demanda:** Gradient Boosting falla más a las 20 h (691 kW) y menos a las 2 h (463 kW).
  Su error es mayor de 9 h a 22 h, cuando el consumo es alto.

### Elección del modelo final

La evidencia a favor del modelo principal procede de la **validación temporal** y
la comparación final de prueba. `run()` exporta Gradient Boosting por diseño:
no cambia automáticamente de algoritmo según el ganador de la tabla.

- **Viento: Gradient Boosting.** En validación cruzada, 65.6 ± 3.6 kW frente a 74.3 ± 2.9 kW de
  Ridge ajustado. La diferencia media es 8,8 kW; las desviaciones describen
  variación entre ventanas, no prueban significación estadística.
  - La prueba lo confirma: 64.8 frente a 75.2 kW.
  - Cerca de los umbrales de seguridad es mejor en todo: menos falsas alarmas críticas (136
    frente a 243), menos críticas sin avisar (114 frente a 131, el 1.9 % de las reales) y
    menor error a ±2 km/h de un umbral (57 frente a 73 kW).
  - Pérdidas cuantílicas o márgenes son propuestas que necesitan nueva validación:
    no garantizan detectar todas las críticas, y el *cut-out* requiere considerar
    también viento extremo alto.
- **Demanda: Gradient Boosting.** En validación cruzada, 514 ± 30 kW frente a 614 ± 31 kW de
  Ridge. La prueba mantiene ese orden (576 frente a 666 kW), y
  también es mejor en todos los horizontes y en las horas punta y de calor.

### Exportación

`models/gb_t15_wind.pkl` y `models/gb_t15_demand.pkl` (joblib). Cada fichero es un
diccionario con el modelo y lo necesario para usarlo en `predict.py`:

```python
import joblib
from energy_dispatch.features.t15 import build_dataset, instant_table

# lecturas y estaciones son las tablas de entrada ya cargadas.
bundle = joblib.load("models/gb_t15_demand.pkl")
# Exigir target eliminaría el último instante, que todavía no tiene respuesta.
X = build_dataset(instant_table(lecturas, estaciones), "demand", require_target=False)
bundle["model"].predict(X.iloc[[-1]])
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

- **Discontinuidad horaria del viento en la fuente.** A las 18:00 locales las estaciones
  convergen a velocidades casi idénticas entre días. El 67,75 % del error de persistencia
  de esa hora se concentra en sus primeros quince minutos. Gradient Boosting parece
  anticipar parte del patrón, pero su ventaja en esa franja no acredita generalización
  meteorológica. El origen exacto anterior al pipeline sigue pendiente; no se han
  eliminado observaciones ni reajustado modelos. Véase
  [la auditoría del pico](DIAGNOSTICO_PICO_EOLICO_18H.md).
- **El MAE de validación de Gradient Boosting es algo optimista** (PDF §10.10): se eligió entre
  72 configuraciones con las mismas particiones con las que se mide. Ridge también
  se seleccionó sobre esas ventanas. No se ha hecho validación cruzada anidada.
- **El consumo es sintético** (paso 5). El modelo aprende a reproducir el generador de
  `consumption.py`, no la demanda real de Aruba. El generador usa la hora, el tipo de día y
  la temperatura suavizada con vida media de 2 h. El modelo recibe una variable
  parecida, `temperature_ewm_2h`, pero no idéntica: parte de tres estaciones
  ponderadas y usa pasos de rejilla, mientras el generador parte de todas las
  estaciones y tiempo transcurrido. Además, fija el nivel con la media de cada mes completo y
  calibra el pico con la serie entera, incluido el periodo de prueba (fuga por
  preprocesamiento, PDF §9.6). El R² ≈ 0,998 refleja en buena parte que el modelo recupera
  la fórmula del generador. Los números de demanda miden la calidad sobre esa estimación, no
  en producción.
- **Un año de datos, pero una sola prueba corta.** Las lecturas cubren del 1-sep-2025 al
  17-sep-2026. El informe de limpieza cuenta 36 transiciones con hueco **por estación**,
  no 36 interrupciones independientes. La prueba cubre unas 10 semanas (julio a septiembre), así
  que no valida el comportamiento en otras estaciones del año.
- **A 15 min el viento casi no cambia** (la persistencia falla 0.18 km/h de media). La ventaja
  de cualquier modelo es pequeña en términos absolutos; la mejora de Gradient Boosting sobre la
  persistencia es del 39 % en kW a 15 min y crece hasta el 63 % a 1 h.
- **Sin pronóstico meteorológico numérico (NWP).** Todas las variables salen de las estaciones
  y del pasado, así que a horizontes más largos el modelo no puede anticipar cambios de tiempo
  que no se ven en las estaciones.
- **Sin validación operativa del despacho.** La inferencia Python/CLI está implementada;
  interfaz y despacho no forman todavía un flujo integrado ni se han medido costes,
  reservas, estabilidad de frecuencia o seguridad de la red.
