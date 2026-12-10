# Sistema de Predicción y Despacho Energético mediante Machine Learning

Prototipo para el Gemelo Digital de Aruba que pronostica a **t+15 minutos** la generación
eólica estimada del parque Vader Piet y el consumo eléctrico de la isla, a partir de lecturas
meteorológicas cada cinco minutos, y emite alertas de seguridad.

**Estado (10 de diciembre de 2026, fin del Sprint 2):** preparación de datos, análisis
exploratorio, entrenamiento, evaluación, umbrales de seguridad e inferencia por consola
implementados. La interfaz web en Streamlit y su conexión con el despacho se desarrollan en el
Sprint 3.

| Problema | Modelo seleccionado | MAE en prueba | Mejora frente a persistencia |
|---|---|---:|---:|
| Generación eólica | Gradient Boosting sin meteorología (27 entradas) | 63,8 kW | 40,1 % |
| Consumo de la isla | Gradient Boosting sin historia de la señal (14 entradas) | 524,1 kW | 51,6 % |

La generación se estima con la curva de potencia del aerogenerador y el consumo se simula a partir
de estadísticas del CBS: no son mediciones eléctricas, y la prueba reutiliza fechas ya consultadas.

## Documentación

- Memoria del proyecto: `.project_documentation/Aruba Memoria - Sprint 2.docx`.
- [Metodología](docs/METODOLOGIA.md): datos, preparación, umbrales, modelos, inferencia y límites.
- [Resultados](docs/RESULTADOS_T9_T10.md): métricas, selección, alertas y horizontes.
- Fuentes: enunciado (`docs/Proyecto_Aruba.pdf`), guía de la asignatura (`docs/EntrenamientoML.pdf`)
  y folleto del aerogenerador V90 (`docs/ProductbrochureV90_3_0_UK.pdf`).
- Planificación: Gantt editable en `.project_documentation/planificacion_gantt.xlsx`.

## Estructura

```
app/                     Interfaz Streamlit (esqueleto; Sprint 3)
configs/                 Parámetros (YAML)
data/{raw,interim,processed,external}   Datos (no versionados)
docs/                    Metodología, resultados y fuentes
notebooks/               Pasos 0–5 de preparación, EDA (6) y entrenamiento (7)
models/                  Paquetes por problema: t15_*.pkl (seleccionados) y gb_t15_*.pkl (referencia)
modelo_aruba_energia.pkl Modelo exportado: ambos problemas y umbrales de seguridad
reports/t15/             Métricas, selección, umbrales y diagnósticos
scripts/                 Pipeline de datos y generación del Gantt
src/energy_dispatch/
  data/                  Carga, limpieza y simulación del consumo
  features/              Curva eólica y variables temporales
  models/                Referencias, Gradient Boosting, selección y umbrales
  evaluation/            Métricas, gráficas y diagnósticos
  dispatch/              Despacho básico por orden de mérito
  predict.py             Inferencia por consola y API
tests/
```

## Instalación

Linux / Mac:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m pytest
```

Windows:

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python -m pytest
```

## Uso

Preparación de datos y entrenamiento. Requiere `data/raw/aruba_stations.json`,
`data/raw/readings/aruba_readings_20260924.json` y el Excel del CBS en
`data/external/aruba_energy_consumption_2015_2024.xlsx`:

```bash
python scripts/run_data_pipeline.py              # pasos 0–5, EDA y entrenamiento
python scripts/run_data_pipeline.py --data-only  # solo los pasos 0–5
jupyter nbconvert --to notebook --execute --inplace notebooks/7_train_t15.ipynb  # solo entrenamiento
```

Predicción a t+15 desde un CSV o JSON con al menos 24 h de lecturas (una fila por estación e
instante, con `station_id, timestamp, wind_speed_kmh, wind_direction_deg, temperature_c,
humidity_pct, pressure_hpa, precipitation_mm` y, para la demanda, `consumo_estimado_isla_kw`):

```bash
python -m energy_dispatch.predict --readings lecturas.csv --problem wind
python -m energy_dispatch.predict --readings lecturas.csv --problem demand
```

La salida JSON incluye el instante objetivo, la predicción en kW y la alerta (`NORMAL`,
`MODERATE`, `CRITICAL` en viento; `NORMAL`, `ALTA_DEMANDA`, `BAJA_DEMANDA` y el déficit en
demanda). La última línea es el mensaje de consola: `[ALERTA] Despacho Térmico/Solar requerido en
15m` u `[OK] Operación Estable`. Opciones: `--model` (otro `.pkl`), `--stations` y
`--min-power-kw` (umbral de potencia del mensaje, 500 kW por defecto). Desde Python:

```python
from energy_dispatch.predict import predict
resultado = predict(lecturas_df, problem="wind")
```

Planificación: tras editar el Excel del Gantt, `python scripts/plot_gantt_plantilla.py C` regenera
la figura de la memoria (`python scripts/build_gantt_xlsx.py` recrea el Excel desde el CSV).
