"""Predicción a t+15 min con el modelo exportado por `notebooks/7_train_t15.ipynb` (T11/T12).

Uso desde código (p. ej. el frontend, T13):

    from energy_dispatch.predict import predict
    result = predict(readings_df, problem="wind")   # dict con prediction_kw y alert

Uso desde la línea de comandos:

    python -m energy_dispatch.predict --readings lecturas.csv --problem wind

Modelo: por defecto `modelo_aruba_energia.pkl` en la raíz del proyecto (RF-05), que reúne
los dos paquetes seleccionados y los umbrales de RF-03; si no existe, `models/t15_<problema>.pkl`.

Entrada: lecturas en formato largo, una fila por estación e instante (5 min), con columnas
    station_id, timestamp, wind_speed_kmh, wind_direction_deg, temperature_c, humidity_pct,
    pressure_hpa, precipitation_mm
y, solo para `demand`, además `consumo_estimado_isla_kw` (serie modelada, no medida).
Hace falta al menos 24 h de historia hasta el instante t (la última lectura).

Salida: dict con `timestamp` (t), `target_time` (t + 15 min), `problem`, `prediction_kw` y
`console_message` (RF-06); para `wind`, además `wind_kmh` (viento previsto) y `alert`
(NORMAL / MODERATE / CRITICAL); para `demand`, `alert` (NORMAL / ALTA_DEMANDA / BAJA_DEMANDA)
y `deficit_kw` (consumo previsto − capacidad renovable garantizada, RF-03).
La CLI imprime el JSON y, en la última línea, el mensaje literal de RF-06:
"[ALERTA] Despacho Térmico/Solar requerido en 15m" o "[OK] Operación Estable".
"""
import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from energy_dispatch.features.t15 import (
    ANCHOR,
    FREQ,
    HORIZON,
    METEO,
    SIGNALS,
    STEPS_PER_DAY,
    build_dataset,
    instant_table,
)
from energy_dispatch.models.t15 import to_output, wind_alert
from energy_dispatch.models.thresholds import (
    RF06_MIN_POWER_KW,
    console_message,
    deficit_kw,
    demand_alert,
)

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
ROOT_MODEL_PATH = ROOT / "modelo_aruba_energia.pkl"  # nombre estricto de RF-05
STATIONS_PATH = ROOT / "data/processed/1_station_filtering/aruba_stations_ordered_by_distance_m.json"

READING_COLUMNS = ["station_id", "timestamp", "wind_speed_kmh", "wind_direction_deg",
                   "temperature_c", "humidity_pct", "pressure_hpa", "precipitation_mm"]
MIN_HISTORY = pd.Timedelta("24h")


class PredictionInputError(ValueError):
    """Entrada no válida o insuficiente para predecir."""


def load_model(problem: str, path: str | os.PathLike | None = None) -> dict:
    """Carga el paquete de `problem`.

    Sin ruta: `modelo_aruba_energia.pkl` de la raíz (RF-05) o, si no existe,
    `models/t15_<problema>.pkl`. Un benchmark solo se carga por ruta explícita. Si el
    archivo reúne varios problemas (clave `models`), devuelve el de `problem` con los
    umbrales comunes.
    """
    if problem not in SIGNALS:
        raise PredictionInputError(f"Problema desconocido: {problem!r}. Usa {list(SIGNALS)}.")
    if path:
        path = Path(path)
    else:
        path = ROOT_MODEL_PATH if ROOT_MODEL_PATH.exists() else MODELS_DIR / f"t15_{problem}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}. Entrena el modelo de {problem!r} con "
                                "notebooks/7_train_t15.ipynb (o python scripts/run_data_pipeline.py).")
    bundle = joblib.load(path)
    if "models" in bundle:
        if problem not in bundle["models"]:
            raise ValueError(f"{path} no contiene un modelo de {problem!r}.")
        bundle = {"thresholds": bundle.get("thresholds"), **bundle["models"][problem]}
    missing = {"model", "features", "problem"} - set(bundle)
    if missing or bundle["problem"] != problem:
        raise ValueError(f"{path} no es un modelo de {problem!r} válido (faltan {missing}).")
    return bundle


def _check_readings(readings: pd.DataFrame, problem: str, stations: pd.DataFrame) -> pd.DataFrame:
    """Valida columnas, fechas y estaciones. Devuelve una copia con `timestamp` en UTC."""
    required = set(READING_COLUMNS) | ({SIGNALS[problem]} if problem == "demand" else set())
    missing = sorted(required.difference(readings.columns))
    if missing:
        raise PredictionInputError(f"Faltan columnas en las lecturas: {missing}")

    df = readings.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    if df["timestamp"].isna().any():
        raise PredictionInputError("Hay valores de `timestamp` que no son fechas válidas.")

    unknown = set(df["station_id"]).difference(stations["id"])
    if unknown:
        raise PredictionInputError(f"Estaciones no incluidas en la tabla de estaciones: "
                                   f"{sorted(unknown)}")
    return df


def predict(readings: pd.DataFrame, problem: str = "wind", stations: pd.DataFrame | None = None,
            bundle: dict | None = None, min_power_kw: float = RF06_MIN_POWER_KW) -> dict:
    """Predice el valor a t+15 min a partir de las lecturas hasta t (la última fecha).

    `min_power_kw` es el criterio de consola de RF-06 para la generación (500 kW).
    """
    bundle = bundle or load_model(problem)
    if stations is None:
        stations = (pd.DataFrame(bundle["stations"]) if "stations" in bundle
                    else pd.read_json(STATIONS_PATH))
    df = _check_readings(readings, problem, stations)

    instants = instant_table(df, stations)
    if instants.index[-1] - instants.index[0] < MIN_HISTORY:
        raise PredictionInputError(
            f"Historia insuficiente: {instants.index[-1] - instants.index[0]} de datos y "
            f"hacen falta al menos {MIN_HISTORY} (≥ {STEPS_PER_DAY} instantes de {FREQ}).")

    # Igual que en el entrenamiento, pero sin exigir objetivo: la última fila no tiene futuro.
    rows = build_dataset(instants, problem, require_target=False)
    last = rows.iloc[[-1]]
    if last.index[0] != instants.index[-1] or last[ANCHOR].isna().any():
        raise PredictionInputError(f"Falta el valor de {SIGNALS[problem]} en el último instante.")
    missing_meteo = [c for c in METEO if pd.isna(last[c].iloc[0])]
    if missing_meteo:
        raise PredictionInputError(f"Falta meteorología en el último instante: {missing_meteo}")

    raw = np.asarray(bundle["model"].predict(last[bundle["features"]]), dtype=float)  # shape (1,)
    t = last.index[0]
    result = {
        "timestamp": t.isoformat(),
        "target_time": (t + HORIZON).isoformat(),
        "problem": problem,
        "prediction_kw": float(to_output(raw, problem)[0]),
    }
    level = None
    if problem == "wind":
        wind_kmh = max(float(raw[0]), 0.0)
        result["wind_kmh"] = wind_kmh
        result["alert"] = str(wind_alert(np.array([wind_kmh]))[0])
    elif bundle.get("thresholds") and bundle["thresholds"].get("demand_p85_kw") is not None:
        level = str(demand_alert([result["prediction_kw"]], bundle["thresholds"])[0])
        result["alert"] = level
        result["deficit_kw"] = float(deficit_kw(result["prediction_kw"], bundle["thresholds"]))
    elif problem == "demand":
        raise PredictionInputError("El paquete de demanda no contiene los umbrales de RF-03; "
                                   "usa modelo_aruba_energia.pkl o reexporta el notebook 7.")
    result["console_message"] = console_message(problem, result["prediction_kw"],
                                                demand_level=level, min_power_kw=min_power_kw)
    return result


def read_readings(path: str) -> pd.DataFrame:
    """Lee lecturas desde CSV o JSON según la extensión del archivo."""
    if path.endswith(".json"):
        return pd.read_json(path)
    if path.endswith(".csv"):
        return pd.read_csv(path)
    raise PredictionInputError("El archivo de lecturas debe ser .csv o .json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Predice la generación o el consumo a t+15 min.")
    parser.add_argument("--readings", required=True, help="Lecturas (.csv o .json)")
    parser.add_argument("--problem", choices=list(SIGNALS), default="wind")
    parser.add_argument("--model", help="Ruta del .pkl (por defecto modelo_aruba_energia.pkl)")
    parser.add_argument("--stations", help="Tabla de estaciones (.json)")
    parser.add_argument("--min-power-kw", type=float, default=RF06_MIN_POWER_KW,
                        help="Potencia mínima para el mensaje de RF-06 (por defecto 500 kW)")
    args = parser.parse_args(argv)
    try:
        bundle = load_model(args.problem, args.model)
        stations = pd.read_json(args.stations) if args.stations else None
        result = predict(read_readings(args.readings), args.problem, stations, bundle,
                         min_power_kw=args.min_power_kw)
    except (PredictionInputError, FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(result["console_message"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
