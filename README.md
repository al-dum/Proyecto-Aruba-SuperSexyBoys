# Sistema de Predicción y Despacho Energético mediante Machine Learning

Prototipo de pronóstico a **t+15 minutos** de generación eólica estimada y consumo
modelado de Aruba, con lecturas cada cinco minutos.

**Estado a 2 de diciembre de 2026:** preparación de datos, EDA, entrenamiento,
evaluación e inferencia Python/CLI implementados. La integración con el despacho
y la interfaz sigue pendiente: `main.py` solo carga configuración, Streamlit
contiene una pantalla inicial y páginas con TODO, y el despachador es una función básica por orden
de mérito. No es un sistema operativo de control de red.

La generación no es producción medida y el consumo no es demanda medida.
Además, se ha identificado una discontinuidad horaria en la fuente meteorológica.
Las métricas disponibles deben leerse con estas limitaciones.

**Cierre experimental (2-dic-2026):** datos `causal_v2` regenerados, ocho notebooks
ejecutados, selección cerrada en desarrollo, modelos recargados e inferencia
API/CLI comprobada. **73 tests pasan.** Los pasos 0–5 exportan los mismos CSV que
el pipeline; el EDA conserva 12 figuras. La demanda exige manifiesto y SHA-256.

| Seleccionado en desarrollo | Entradas | MAE del tramo histórico de prueba |
|---|---:|---:|
| Viento: GB sin el grupo meteorología | 26 | 63,78 kW de generación |
| Demanda: GB sin historia del estimador, conservando `now` como ancla | 14 | 524,07 kW de consumo simulado |

Es una **reevaluación histórica**, no una prueba independiente ni validación con
mediciones eléctricas. El benchmark del 30-nov se conservó antes de sobrescribir
derivados. Evidencias y límites: [resultados del cierre](docs/RESULTADOS_T9_T10.md).

## Estructura

```
configs/                 Parámetros (YAML)
data/{raw,interim,processed,external}
notebooks/               Pasos 0–5, EDA (6) y entrenamiento/evaluación (7)
models/                  t15_*.pkl seleccionados; gb_t15_*.pkl benchmarks (joblib)
reports/t15/             Métricas, selección y diagnósticos
reports/figures/         Gráficas
docs/                    Metodología, resultados, límites y auditoría
scripts/                 Utilidades de línea de comandos
src/energy_dispatch/
  data/                  Carga y limpieza
  features/              Ingeniería de variables
  models/                Entrenamiento y predicción
  dispatch/              Despacho básico por orden de mérito (placeholder)
  evaluation/            Métricas (MAE, RMSE, MAPE, coste)
  utils/                 Config, logging
tests/
main.py                  Carga de configuración; integración pendiente
app/                     Streamlit inicial y páginas con integración pendiente
```

## Uso (*LINUX*/*MAC*)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m pytest
```
## Uso (*WINDOWS*)

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python -m pytest
```

## Predicción a t+15 min

Requiere el modelo local/de confianza seleccionado por `notebooks/7_train_t15.ipynb`, que crea
`models/t15_wind.pkl` y `models/t15_demand.pkl` (desde la terminal:
`jupyter nbconvert --to notebook --execute --inplace notebooks/7_train_t15.ipynb`). La entrada son lecturas en formato largo: una fila por estación e
instante de 5 min, con `station_id, timestamp, wind_speed_kmh, wind_direction_deg,
temperature_c, humidity_pct, pressure_hpa, precipitation_mm`. Hacen falta al menos 24 h de
historia hasta el último instante. Las estaciones deben corresponder al JSON
seleccionado en el paso 1. La comprobación de 24 h es de extensión temporal:
no certifica por sí sola que todas las lecturas intermedias estén disponibles.

Desde la terminal:

```bash
python -m energy_dispatch.predict --readings lecturas.csv --problem wind
```

Desde Python (por ejemplo, desde el frontend):

```python
import pandas as pd
from energy_dispatch.predict import PredictionInputError, predict

readings = pd.read_csv("lecturas.csv")
try:
    result = predict(readings, problem="wind")
    print(result)  # dict con timestamp, target_time, prediction_kw, wind_kmh y alert
except PredictionInputError as error:
    print(f"Entrada no válida: {error}")
```

La salida incluye `timestamp`, `target_time` (t + 15 min) y `prediction_kw`. Para el viento
añade `wind_kmh` y `alert` (NORMAL / MODERATE / CRITICAL, umbrales de T2). La demanda
(`--problem demand`) exige además `consumo_estimado_isla_kw`.
Los CSV antiguos contienen una entrada retrospectiva. El método nuevo es causal,
pero sigue siendo simulado: requiere conservar el estado/historia del generador,
no reiniciarlo en cada ventana. `predict()` no valida disponibilidad ni latencia.
Los benchmarks antiguos solo se cargan si se pasa su ruta explícita con `--model`.

## Pipeline de datos

`scripts/run_data_pipeline.py` ejecuta en orden los pasos 0 a 5, que también se pueden
ejecutar uno a uno con los notebooks `0` a `5` (aplican las mismas reglas), y
después ejecuta los notebooks de EDA (`6`) y de entrenamiento (`7`):

| Paso | Notebook | Salida en `data/processed/` |
|---|---|---|
| 0. Limpieza y auditoría de lecturas | `0_data_cleaning.ipynb` | `0_cleaning/` |
| 1. Selección de las 3 estaciones más cercanas | `1_filter_stations.ipynb` | `1_station_filtering/` |
| 2. Filtrado de lecturas por estación | `2_data_validation.ipynb` | `2_data_validation/` |
| 3. Umbrales de seguridad eólica (`wind_alert`) | `3_calculate_security_umbrals.ipynb` | `3_security_thresholds/` |
| 4. Generación eólica y variables lag | `4_eolic_generation_lag_features.ipynb` | `4_eolic_lag_features/` |
| 5. Consumo eléctrico estimado de la isla (`consumo_estimado_isla_kw`) | `5_island_consumption.ipynb` | `5_island_consumption/` |
| EDA de las dos señales a t+15 | `6_eda_notebook.ipynb` | — |
| Entrenamiento, evaluación y exportación (T9/T10) | `7_train_t15.ipynb` | `reports/t15/`, `reports/figures/`, `models/` (fuera de `data/processed/`) |

Requiere `data/raw/aruba_stations.json`,
`data/raw/readings/aruba_readings_20260924.json` y, para el paso 5, el Excel del
CBS `data/external/aruba_energy_consumption_2015_2024.xlsx` (tabla original del CBS:
`Table-3.8-Energy-consumption-per-month-in-KwH-by-tariff-group-2015-2024rev.xlsx`). Con el entorno activado, se
lanza desde la raíz del proyecto:

```bash
python scripts/run_data_pipeline.py
```

Para regenerar únicamente los datos con el protocolo corregido, **sin entrenar**:

```bash
python scripts/run_data_pipeline.py --data-only
```

Esto sí sobrescribe los derivados de datos; conserva una copia si necesitas comparar
experimentos. Entrena después el notebook 7 por separado cuando decidas reevaluar.

Las carpetas de salida se crean si no existen y los ficheros previos se
sobrescriben. La tabla final para el modelo queda en
`data/processed/5_island_consumption/aruba_readings_with_consumption.csv`.
El script no reescribe los notebooks con sus nuevas salidas; ejecuta 6 y 7 en
memoria. La auditoría histórica de las 18:00 del notebook 7 es opcional:
`RUN_WIND_AUDIT=False` por defecto.

Para recorrer manualmente 0–5, utiliza `notebooks/` como directorio de ejecución
y crea previamente las carpetas de salida indicadas en sus rutas. El script
completo sí las crea. EDA y entrenamiento también funcionan desde la raíz.
No hace falta volver a ejecutar el pipeline para leer documentación o informes.

`consumo_estimado_isla_kw` es el consumo total de Aruba **modelado, no medido**: un valor
por timestamp (igual en las filas de las tres estaciones). Parte de los totales
mensuales del CBS proyectados al año de la lectura, y les aplica un perfil diario
en hora local (laborables y festivos), el clima medio de las 12 estaciones y
ruido AR(1). Perfil y coeficientes son fijos; no se fuerza la media mensual realizada
ni el cociente pico/media con observaciones posteriores.
El lector actual usa los bloques **2021–2024** del Excel, aunque su nombre abarque
2015–2024 y cada proyección excluye años iguales/posteriores al simulado.
CBS fija un nivel de referencia, no garantiza la integral de la simulación.
El manifiesto `aruba_readings_with_consumption.metadata.json` identifica método y CSV.
Las métricas de demanda no demuestran precisión frente a demanda real.

## Documentación del estado actual

- [Metodología y recorrido de notebooks](docs/METODOLOGIA.md): entradas, salidas,
  unidades, cortes, recuentos, estado implementado y trabajo pendiente.
- [Resultados T9/T10](docs/RESULTADOS_T9_T10.md): cifras de los informes disponibles.
- [Modelo Gradient Boosting](docs/MODELO_GRADIENT_BOOSTING.md): decisiones del modelo,
  alternativas realmente comparadas y límites.
- [Código del diagnóstico del pico eólico de las 18:00](src/energy_dispatch/evaluation/wind_diagnostics.py):
  evidencia histórica en la fuente y reproducción sin `fit`, con artefactos compatibles.
- [Umbrales](docs/umbrales-seguridad-aruba.md): convención implementada y contexto
  técnico; las referencias heredadas sin bibliografía no se consideran verificadas.

Los paquetes seleccionados se crearon el **2 de diciembre de 2026**. Los notebooks
0–7 conservan las salidas de esta ejecución; el EDA se repitió con captura inline
para incrustar las figuras. Registro:
`reports/closure/causal_v2_20261202T142549Z/manifest.json`.

La copia anterior está en
`data/interim/experiment_closure/causal_v2_20261202T142549Z/baseline/`.
La entrega local es `models/delivery/causal_v2_20261202T142549Z.tar.gz`, con
modelos, inferencia, dependencias fijadas, informes y un ejemplo. Se verifica tras
extraerla; su SHA-256 y prueba CLI quedan en `delivery_validation.json` del registro.
Datos, binarios y entrega no se versionan: hay que conservarlos o entregarlos aparte.

El notebook 7 registra candidatos y tiempos CV en `<problema>_seleccion.csv`.
Entre candidatos a un 1 % del mejor MAE de desarrollo prefiere sencillez
(baseline, Ridge, GB), después menos entradas, menor MAE y menor dispersión.
El modelo final se decide antes de prueba. Repetir el periodo histórico ya
consultado es una reevaluación; se necesitan datos nuevos para una prueba independiente.
