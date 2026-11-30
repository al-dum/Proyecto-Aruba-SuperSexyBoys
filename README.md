# Sistema de Predicción y Despacho Energético mediante Machine Learning

Predice demanda y generación (p. ej. renovable) con modelos de ML y usa las
predicciones para optimizar el despacho de energía.

## Estructura

```
configs/                 Parámetros (YAML)
data/{raw,interim,processed,external}
notebooks/               Exploración y prototipos
models/                  Modelos entrenados (.joblib)
reports/figures/         Gráficas y resultados
scripts/                 Utilidades de línea de comandos
src/energy_dispatch/
  data/                  Carga y limpieza
  features/              Ingeniería de variables
  models/                Entrenamiento y predicción
  dispatch/              Optimización del despacho
  evaluation/            Métricas (MAE, RMSE, MAPE, coste)
  utils/                 Config, logging
tests/
main.py                  Punto de entrada (pipeline)
app/                     Interfaz Streamlit (streamlit run app/streamlit_app.py)
```

## Uso (*LINUX*/*MAC*)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python main.py --config configs/config.yaml
pytest
```
## Uso (*WINDOWS*)

```bash
python -m venv .venv.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python main.py --config configs/config.yaml
pytest
```

## Predicción a t+15 min

Requiere el modelo entrenado por `notebooks/7_train_t15.ipynb`, que crea
`models/gb_t15_wind.pkl` y `models/gb_t15_demand.pkl` (desde la terminal:
`jupyter nbconvert --to notebook --execute --inplace notebooks/7_train_t15.ipynb`). La entrada son lecturas en formato largo: una fila por estación e
instante de 5 min, con `station_id, timestamp, wind_speed_kmh, wind_direction_deg,
temperature_c, humidity_pct, pressure_hpa, precipitation_mm`. Hacen falta al menos 24 h de
historia hasta el último instante.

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

## Pipeline de datos

`scripts/run_data_pipeline.py` ejecuta en orden los pasos 0 a 5, que también se pueden
ejecutar uno a uno con los notebooks `0` a `5` (dan exactamente el mismo resultado), y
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
| Entrenamiento, evaluación y exportación (T9/T10) | `7_train_t15.ipynb` | `reports/t15/`, `reports/figures/`, `models/` |

Requiere `data/raw/aruba_stations.json`,
`data/raw/readings/aruba_readings_20260924.json` y, para el paso 5, el Excel del
CBS `data/external/aruba_energy_consumption_2015_2024.xlsx` (tabla original del CBS:
`Table-3.8-Energy-consumption-per-month-in-KwH-by-tariff-group-2015-2024rev.xlsx`). Con el entorno activado, se
puede lanzar desde cualquier directorio:

```bash
python scripts/run_data_pipeline.py
```

Las carpetas de salida se crean si no existen y los ficheros previos se
sobrescriben. La tabla final para el modelo queda en
`data/processed/5_island_consumption/aruba_readings_with_consumption.csv`.

`consumo_estimado_isla_kw` es el consumo total de Aruba **modelado, no medido**: un valor
por timestamp (igual en las filas de las tres estaciones). Parte de los totales
mensuales del CBS proyectados al año de la lectura, y les aplica un perfil diario
en hora local (laborables y festivos), el clima medio de las 12 estaciones y
ruido AR(1). Después se calibra a la relación pico/media de WEB Aruba
(172/121 MW).

## Metodología

Ver [`docs/METODOLOGIA.md`](docs/METODOLOGIA.md): flujo de trabajo desde datos
crudos (auditoría, limpieza, validación) hasta modelo en producción conectado al
despacho.
