# Metodología del proyecto

Documento técnico del prototipo de pronóstico a **t+15 minutos** de la generación eólica
estimada y del consumo eléctrico de Aruba. Describe qué hace cada etapa, por qué se ha
decidido así y con qué límites. Las cifras de evaluación están en
[RESULTADOS_T9_T10.md](RESULTADOS_T9_T10.md); la memoria del proyecto está en
`.project_documentation/Aruba Memoria - Sprint 2.docx`. Estado a 10 de diciembre de 2026
(fin del Sprint 2).

## 1. Alcance y estado

Se pronostican dos señales con lecturas cada cinco minutos y un modelo por problema:

| Problema | Respuesta que aprende el modelo | Magnitud entregada |
|---|---|---|
| `wind` | Viento estimado en el parque Vader Piet a t+15 (km/h) | Generación estimada con la curva V90 (kW) |
| `demand` | Consumo simulado de la isla a t+15 (kW) | Ese mismo consumo (kW) |

No se dispone de producción medida del parque ni de demanda medida cada cinco minutos:
la generación se estima a partir del viento y el consumo se simula (apartado 3.4).

| Componente | Estado |
|---|---|
| Preparación de datos (pasos 0–5) | Implementada en los notebooks 0–5 y en `scripts/run_data_pipeline.py` |
| Análisis exploratorio (EDA) | `notebooks/6_eda_notebook.ipynb`; no exporta datos ni modelos |
| Entrenamiento, evaluación y exportación | `notebooks/7_train_t15.ipynb` |
| Umbrales de seguridad | `src/energy_dispatch/models/thresholds.py` |
| Inferencia por consola y API | `src/energy_dispatch/predict.py` |
| Interfaz web (Streamlit) | Esqueleto en `app/`; se desarrolla en el Sprint 3 |
| Despacho | Función básica por orden de mérito (`dispatch/optimizer.py`), sin conectar al pronóstico |
| `main.py` | Solo carga la configuración |

## 2. Notebooks

Los notebooks 0–5 usan rutas relativas a `notebooks/`; el script `run_data_pipeline.py`
ejecuta los mismos pasos desde la raíz y crea las carpetas de salida.

| Notebook | Entrada | Trabajo | Salida (`data/processed/`) |
|---|---|---|---|
| `0_data_cleaning` | JSON de lecturas | Tipos, duplicados, rangos físicos, imputación aislada y banderas | `0_cleaning/` e informe de calidad |
| `1_filter_stations` | `data/raw/aruba_stations.json` | Distancia Haversine al parque; tres estaciones más cercanas | `1_station_filtering/` |
| `2_data_validation` | Lecturas limpias y estaciones | Filtrado por estación y orden temporal | `2_data_validation/` |
| `3_calculate_security_umbrals` | Paso 2 | Etiqueta de alerta eólica por lectura (`wind_alert`) | `3_security_thresholds/` |
| `4_eolic_generation_lag_features` | Paso 3 | Viento del parque, curva V90 y retardos de 5, 10, 15 y 20 min | `4_eolic_lag_features/` |
| `5_island_consumption` | Paso 4, estaciones limpias y Excel del CBS | Simulación causal del consumo | `5_island_consumption/` |
| `6_eda_notebook` | CSV del paso 5 | Calidad, distribuciones, perfiles y autocorrelación | Tablas y figuras del notebook |
| `7_train_t15` | CSV del paso 5 | Validación temporal, selección, prueba, umbrales y exportación | `reports/t15/`, `models/` y `modelo_aruba_energia.pkl` |

El notebook 2 se llama «validation» por su origen, pero **filtra y ordena**; los controles
de calidad están en el paso 0, en la construcción del dataset y en los tests.

## 3. Datos y preparación

### 3.1 Entradas

- Lecturas: `data/raw/readings/aruba_readings_20260924.json`.
- Estaciones: `data/raw/aruba_stations.json`.
- Consumo mensual: `data/external/aruba_energy_consumption_2015_2024.xlsx` (tabla 3.8 del CBS).
- Marcas temporales en UTC; calendario y perfiles horarios en `America/Aruba` (UTC−4).
- La clave de una lectura es estación + timestamp. Los ficheros de `data/raw/` nunca se
  modifican; los derivados se sobrescriben al repetir los pasos.

### 3.2 Limpieza (paso 0)

La lógica está en `src/energy_dispatch/data/cleaning.py`, compartida por notebook y script:

- Se eliminan filas sin clave válida y duplicados exactos (todos los campos salvo `id`).
- Las medidas fuera de rango físico se invalidan (temperatura 10–45 °C, humedad 0–100 %,
  viento 0–180 km/h, dirección 0–360°, presión 850–1100 hPa, precipitación 0–150 mm,
  visibilidad 0–100 km, UV 0–15).
- Una ausencia aislada solo se imputa con la medida **original válida** de la misma estación
  cinco minutos antes: no se encadenan imputaciones, no se consulta el futuro y no se crean
  filas en los huecos.
- Saltos bruscos, ceros sospechosos y huecos se **marcan, no se borran** (`has_anomaly_flag`,
  `gap_after_previous`, `irregular_interval`…). Los saltos de dirección usan el arco mínimo.

Resultado: 1 351 008 lecturas originales, 82 944 duplicados eliminados, 1 268 064 filas
finales, ninguna imputación, 69 filas con anomalía y 36 transiciones con hueco de red.

### 3.3 Estaciones y curva eólica (pasos 1–4)

Se seleccionan San Nicolaas (4 588 m), Savaneta (6 747 m) y Arikok National Park (7 393 m)
por distancia Haversine al parque. `src/energy_dispatch/features/wind.py` centraliza:

- viento del parque como media ponderada por el inverso de la distancia;
- curva V90-3.0 MW digitalizada de 23 puntos (folleto de Vestas, `docs/ProductbrochureV90_3_0_UK.pdf`)
  con interpolación lineal; arranque a 4 m/s y parada desde 25 m/s (90 km/h);
- diez turbinas de 3 MW (30 MW nominales) y pérdidas fijas del 10 % (27 MW de máximo modelado).

El viento de estación se usa como viento a la altura del buje, **sin extrapolación vertical**.
Esta hipótesis subestima el recurso: en el tramo de desarrollo la generación media estimada es
de unos 5 095 kW (factor de capacidad del 17 %). Los retardos del paso 4 se invalidan si el
intervalo entre lecturas no es exactamente el esperado.

### 3.4 Consumo simulado (paso 5)

`src/energy_dispatch/data/consumption.py` genera `consumo_estimado_isla_kw` con el método
`causal_v2`: energía mensual del CBS (bloques 2021–2024, proyectando cada mes solo con años
anteriores), perfil diario en hora local con laborables y festivos, temperatura suavizada,
humedad, viento y ruido AR(1) con semilla fija 42. No normaliza con medias ni máximos
realizados, de modo que añadir datos futuros no altera el pasado. Un manifiesto
(`aruba_readings_with_consumption.metadata.json`) registra el método y el SHA-256 del CSV; el EDA
y el entrenamiento lo verifican. Es una simulación, no demanda medida.

## 4. Umbrales de seguridad

`src/energy_dispatch/models/thresholds.py` reúne tres familias de criterios. Los estadísticos se
calculan **solo con el tramo de desarrollo** y viajan dentro del modelo exportado.

| Criterio | Definición | Uso |
|---|---|---|
| Eólico crítico | Generación < 15 % de 30 MW (4 500 kW); viento previsto < 22,24 km/h o ≥ 90 km/h | Alerta `CRITICAL` |
| Eólico moderado | Generación < 40 % de 30 MW (12 000 kW); viento previsto < 31,45 km/h | Alerta `MODERATE` |
| Percentil 15 eólico | 3 549 kW: potencia que el parque supera el 85 % del tiempo | Capacidad renovable garantizada |
| Pico de demanda | Consumo previsto > percentil 85 (126 750 kW) | Alerta `ALTA_DEMANDA` y mensaje de despacho |
| Demanda mínima | Consumo previsto < percentil 15 (92 736 kW) | Alerta `BAJA_DEMANDA` (posible exceso renovable) |
| Déficit | Consumo previsto − capacidad renovable garantizada | Se informa en cada predicción de demanda |
| Mensaje de consola | Potencia eólica prevista < 500 kW (configurable) o `ALTA_DEMANDA` | `[ALERTA] Despacho Térmico/Solar requerido en 15m`; si no, `[OK] Operación Estable` |

Las velocidades de alerta se obtienen invirtiendo la curva nominal antes de pérdidas; tras las
pérdidas equivalen a unos 4 050 y 10 800 kW netos. Los ejemplos del enunciado (35 000 kW para la
demanda y 500 kW para la potencia) no discriminan con estas series: el primero se superaría siempre
y el segundo no se alcanza nunca. Por eso se añaden los percentiles; el de 500 kW se conserva por
fidelidad al enunciado y es configurable con `--min-power-kw`. El análisis de frecuencias de
activación está en `reports/t15/umbrales_rf03.csv`. La evaluación de demanda usa además un segmento
descriptivo de calor (temperatura ≥ 30,3 °C); no es un umbral de control.

## 5. Del EDA al conjunto de entrenamiento

El EDA y el entrenamiento reconstruyen sus tablas desde el CSV del paso 5 con fines distintos:

| Decisión | Notebook 6 (exploración) | Notebook 7 (entrenamiento) |
|---|---|---|
| Señal eólica | Generación estimada (kW) | Viento del parque (km/h), convertido después a kW |
| Meteorología | Media simple de las tres estaciones | Media ponderada por distancia; viento de cada estación por separado |
| Retardos | Cuatro por señal (5, 10, 15 y 20 min) | 5, 10, 15, 20, 30, 60 y 120 min, diferencias, medias móviles y valor de ayer |
| Calendario | Instante actual | Instante objetivo (conocido de antemano) |
| Cortes | 60/20/20 por fechas; solo se explora el 60 % inicial | 80/20 desarrollo/prueba y validación temporal dentro del desarrollo |

`features/t15.py` construye una rejilla regular de cinco minutos, una fila por instante y el
objetivo exactamente en t + h (h = 5, 10, 15 o 20 min; el principal, 15). Las etiquetas nunca son
entradas, los huecos no se comprimen y `temporal_split()` purga del desarrollo las filas cuyo
objetivo cae en la prueba.

| Recuento | Valor |
|---|---:|
| Instantes observados (pasos 4 y 5) | 105 656 |
| Posiciones de la rejilla, incluidos huecos | 109 988 |
| Ejemplos con valor actual y objetivo t+15 | 105 644 |
| Desarrollo / prueba (por problema) | 84 512 / 21 129 |

La prueba va del 6 de julio de 2026, 13:00 UTC, al 17 de septiembre de 2026, 21:40 UTC.

## 6. Modelos, selección e inferencia

**Respuesta del modelo eólico.** Se predice el viento y la potencia se obtiene con la curva
(`wind_kmh_to_power_kw()`), de modo que la conversión física vive en una sola función. Es una
decisión de diseño, no un resultado experimental.

**Modelos comparados.** Persistencia, valor de ayer a la hora del objetivo, media de
entrenamiento, media por hora, Ridge y `HistGradientBoostingRegressor`. Ridge y Gradient
Boosting aprenden el **incremento sobre el valor actual** (`DeltaRegressor`): ajustan
`señal(t+15) − señal(t)` y suman después `señal(t)`; la persistencia equivale a incremento cero.
No se han probado Random Forest, ARIMA, redes neuronales, XGBoost ni LightGBM.

**Validación.** `TimeSeriesSplit(n_splits=5, gap=3)` sobre el desarrollo, con ventana creciente
y sin barajar: una validación cruzada aleatoria mezclaría información del futuro. Ridge imputa,
estandariza y codifica el día de la semana dentro de cada partición; Gradient Boosting admite
ausencias y se usa con `early_stopping=False` para no crear una validación aleatoria interna.
Se prueban diez valores de `alpha` y 72 configuraciones de Gradient Boosting. La validación
cruzada reutiliza las ventanas de ajuste y puede ser optimista (no hay validación anidada).

**Selección** (`models/selection.py`, fijada antes de mirar la prueba). Se comparan los modelos
completos y las variantes de ablación por grupos de variables. Entre los candidatos a ≤ 1 % del
mejor MAE de validación se prefiere el algoritmo más sencillo, después menos entradas, menor MAE
y menor dispersión. Resultado: Gradient Boosting sin meteorología (27 entradas) para el viento y
Gradient Boosting sin historia de la señal (14 entradas, incluido el valor actual) para la demanda.
El consumo simulado depende sobre todo de calendario y meteorología, por eso los retardos del
consumo no mejoran la validación; con consumo medido habría que revisarlo.

**Exportación.** El notebook 7 guarda con `joblib` un paquete por problema
(`models/t15_<problema>.pkl`; el Gradient Boosting completo queda como referencia en
`models/gb_t15_<problema>.pkl`) y reúne los dos paquetes seleccionados y los umbrales en
`modelo_aruba_energia.pkl`, en la raíz. Cada paquete incluye modelo, entradas, estaciones,
periodos, hiperparámetros, métricas y versiones; tras exportar se comprueba que el modelo
recargado reproduce las predicciones en toda la prueba.

**Inferencia.** `python -m energy_dispatch.predict --readings lecturas.csv --problem wind`
(o `demand`) carga `modelo_aruba_energia.pkl`, exige al menos 24 h de lecturas, reconstruye las
variables con las mismas funciones del entrenamiento y devuelve en JSON el instante objetivo, la
predicción en kW, la alerta y, en demanda, el déficit. La última línea es el mensaje de consola
del apartado 4. La misma lógica está disponible como `predict(readings, problem)`.

## 7. Limitaciones

- Las variables objetivo son estimaciones (viento sin altura de buje, pérdidas constantes) y
  simulaciones (consumo), no mediciones eléctricas.
- Las fechas de prueba ya se habían consultado al corregir el protocolo: los resultados son una
  **reevaluación histórica**, no una prueba independiente. Los paquetes lo registran como
  `historical_reassessment_not_independent`.
- La fuente meteorológica contiene una discontinuidad a las **18:00 de Aruba (22:00 UTC)**: los
  quince primeros minutos de esa hora concentran el 67,75 % del error de la persistencia en ella.
  El modelo puede aprender ese patrón horario sin que eso indique capacidad meteorológica. El
  diagnóstico (`evaluation/wind_diagnostics.py`, informes `reports/t15/wind_spike_*`) no elimina
  episodios ni reajusta modelos.
- Hay un único ciclo anual y unas diez semanas de prueba, sin predicciones meteorológicas (NWP).
- Los percentiles se calculan sobre un año de desarrollo; en la prueba (verano) el umbral de pico
  se activa en el 43,7 % de los instantes, por lo que un uso operativo pediría umbrales mensuales.

## 8. Reproducción

```bash
python scripts/run_data_pipeline.py              # pasos 0–5 y notebooks 6–7 (sobrescribe derivados)
python scripts/run_data_pipeline.py --data-only  # solo los pasos 0–5
jupyter nbconvert --to notebook --execute --inplace notebooks/7_train_t15.ipynb  # reentrena
python -m energy_dispatch.evaluation.wind_diagnostics                          # diagnóstico de las 18:00
python -m pytest                                                               # 78 tests
```

El script ejecuta los notebooks 6–7 en memoria y no reescribe sus salidas; `nbconvert --inplace`
sí lo hace. El entrenamiento es determinista: dos ejecuciones consecutivas producen métricas
idénticas.

## 9. Trabajo pendiente

- Sprint 3: interfaz Streamlit con carga del modelo y alerta visual, conexión con el despacho y
  pruebas de extremo a extremo.
- Investigación: mediciones reales, procedencia de la meteorología, viento a altura de buje,
  umbrales mensuales, un periodo de prueba nuevo y estudio de incertidumbre y latencias.
