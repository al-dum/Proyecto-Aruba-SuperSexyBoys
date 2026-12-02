"""Auditoría descriptiva del pico de las 18 h, sin ajustar ni modificar modelos.

Desde la raíz: python -m energy_dispatch.evaluation.wind_diagnostics
Solo escribe informes con prefijo wind_spike_ en reports/t15/.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from energy_dispatch.features.t15 import (
    FREQ,
    TARGET,
    TARGET_TIME,
    TIMEZONE,
    build_dataset,
    instant_table,
    temporal_split,
)
from energy_dispatch.models.t15 import error_by_hour, to_output


def json_records(path: Path, chunk_size: int = 65536):
    """Recorre un array JSON sin cargar las lecturas originales completas en memoria."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as source:
        buffer = ""
        started = False
        separator = False
        while True:
            buffer = buffer.lstrip()
            if not buffer:
                buffer = source.read(chunk_size)
                if not buffer:
                    raise ValueError("Array JSON incompleto.")
                continue
            if not started:
                if not buffer.startswith("["):
                    raise ValueError("Se esperaba un array JSON de lecturas.")
                buffer = buffer[1:]
                started = True
                continue
            if buffer.startswith("]"):
                return
            if separator:
                if not buffer.startswith(","):
                    raise ValueError("Falta una coma entre lecturas.")
                buffer = buffer[1:]
                separator = False
                continue
            try:
                record, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                more = source.read(chunk_size)
                if not more:
                    raise
                buffer += more
                continue
            if not isinstance(record, dict):
                raise TypeError("Cada lectura debe ser un objeto JSON.")
            yield record
            buffer = buffer[end:]
            separator = True


def minute_errors(test: pd.DataFrame, predictions: dict) -> pd.DataFrame:
    """MAE en kW por reloj local del objetivo, con soporte y error de viento."""
    local = test[TARGET_TIME].dt.tz_convert(TIMEZONE)
    rows = pd.DataFrame({
        "hora": local.dt.hour,
        "minuto": local.dt.minute,
        "n": 1,
        "mae_viento_persistencia_kmh": np.abs(test["now"] - test[TARGET]),
    }, index=test.index)
    actual = to_output(test[TARGET], "wind")
    for name, predicted in predictions.items():
        rows[f"mae_{name}_kw"] = np.abs(to_output(predicted, "wind") - actual)
    aggregation = {column: ("sum" if column == "n" else "mean")
                   for column in rows if column not in ("hora", "minuto")}
    return rows.groupby(["hora", "minuto"]).agg(aggregation)


def clock_summary(instants: pd.DataFrame) -> pd.DataFrame:
    """Variación entre días y salto a cinco minutos; nunca une dos lados de un hueco."""
    wind = instants["park_wind_kmh"].sort_index()
    delta = wind.diff().where(wind.index.to_series().diff().eq(FREQ))
    local = wind.index.tz_convert(TIMEZONE)
    rows = pd.DataFrame({
        "hora": local.hour, "minuto": local.minute,
        "viento": wind, "salto_5min": delta.abs(),
    }, index=wind.index)
    return rows.groupby(["hora", "minuto"]).agg(
        n=("viento", "count"), media_kmh=("viento", "mean"),
        std_entre_dias_kmh=("viento", "std"),
        n_pares_5min=("salto_5min", "count"), salto_abs_5min_kmh=("salto_5min", "mean"),
    )


def run_diagnostics(root: Path) -> dict:
    """Reproduce la auditoría con el split y los artefactos existentes, sin fit."""
    root = Path(root)
    reports = root / "reports/t15"
    summary = json.loads((reports / "wind_resumen.json").read_text(encoding="utf-8"))
    stations = pd.read_json(
        root / "data/processed/1_station_filtering/aruba_stations_ordered_by_distance_m.json"
    )
    readings = pd.read_csv(
        root / "data/processed/4_eolic_lag_features/aruba_readings_with_eolic_lags.csv"
    )
    instants = instant_table(readings, stations)
    # Leer la decisión ya fijada, nunca buscar otro corte a partir de sus errores.
    test_fraction = summary.get("test_fraction", 0.2)  # compatibilidad con informe histórico
    dev, test = temporal_split(build_dataset(instants, "wind"), test_fraction=test_fraction)
    if (len(dev), len(test)) != (summary["n_dev"], summary["n_test"]):
        raise ValueError("El split actual no coincide con wind_resumen.json.")
    # Artefacto local generado por el proyecto; no cargar pickle de fuentes desconocidas.
    bundle = joblib.load(root / summary.get("benchmark_model_path", summary["model_path"]))
    if bundle["problem"] != "wind":
        raise ValueError("El paquete no corresponde al problema de viento.")
    for key, frame in (("train_period", dev), ("test_period", test)):
        if bundle[key] != [str(frame.index.min()), str(frame.index.max())]:
            raise ValueError(f"El periodo {key} no coincide con el modelo guardado.")
    predictions = {
        "persistencia": test["now"].to_numpy(),
        "gradient_boosting": bundle["model"].predict(test),
    }
    hourly = pd.read_csv(reports / "wind_test_error_por_hora.csv", index_col=0)
    reproduced = error_by_hour(test, predictions, "wind")
    if not np.allclose(hourly.loc[reproduced.index, reproduced.columns], reproduced,
                       rtol=1e-8, atol=1e-8):
        raise ValueError("Los errores no reproducen el informe horario: revisar artefactos.")
    minutes = minute_errors(test, predictions)
    clock = clock_summary(instants)
    hour = minutes.xs(18, level="hora") if 18 in minutes.index.get_level_values("hora") else (
        minutes.iloc[:0].droplevel("hora")
    )
    segments = {}
    for name, mask in (
        ("18:00-18:10", hour.index < 15),
        ("18:15-18:55", hour.index >= 15),
        ("18:00-18:55", np.ones(len(hour), dtype=bool)),
    ):
        part = hour.loc[mask]
        n = int(part["n"].sum())
        segments[name] = {
            "n": n,
            **{column: (float(np.average(part[column], weights=part["n"])) if n else np.nan)
               for column in part if column != "n"},
        }
    segment_table = pd.DataFrame.from_dict(segments, orient="index").rename_axis("franja")

    # Caso de referencia: los valores crudos se contrastan con el CSV de limpieza.
    times = {"2026-07-12T21:55:00Z", "2026-07-12T22:00:00Z"}
    station_ids = set(stations["id"])
    event = [
        row for row in json_records(root / "data/raw/readings/aruba_readings_20260924.json")
        if row.get("timestamp") in times and row.get("station_id") in station_ids
    ]
    raw_event = pd.DataFrame(event)
    if raw_event.empty:
        raise ValueError("No se encontró el episodio de referencia en los datos originales.")
    raw_event["timestamp"] = pd.to_datetime(raw_event["timestamp"], utc=True)
    raw_event = raw_event.drop_duplicates(["station_id", "timestamp", "wind_speed_kmh"])
    if raw_event.duplicated(["station_id", "timestamp"]).any():
        raise ValueError("Hay valores de viento crudos contradictorios para el episodio.")
    expected = pd.MultiIndex.from_product(
        [stations["id"], pd.to_datetime(sorted(times), utc=True)],
        names=["station_id", "timestamp"],
    )
    raw_event = raw_event.set_index(["station_id", "timestamp"]).reindex(expected)
    clean = pd.read_csv(
        root / "data/processed/0_cleaning/aruba_readings_cleaned.csv",
        usecols=["station_id", "timestamp", "wind_speed_kmh"],
    )
    clean["timestamp"] = pd.to_datetime(clean["timestamp"], utc=True)
    raw_event["viento_limpio_kmh"] = clean.set_index(
        ["station_id", "timestamp"]
    )["wind_speed_kmh"].reindex(expected)
    if not np.allclose(raw_event["wind_speed_kmh"], raw_event["viento_limpio_kmh"]):
        raise ValueError("El episodio no coincide entre los datos crudos y los limpios.")
    raw_event = raw_event.reset_index()
    raw_event["estacion"] = raw_event["station_id"].map(stations.set_index("id")["name"])
    raw_event["hora_local"] = raw_event["timestamp"].dt.tz_convert(TIMEZONE)
    raw_event = raw_event[[
        "hora_local", "estacion", "wind_speed_kmh", "viento_limpio_kmh",
        "humidity_pct", "pressure_hpa",
    ]]

    outputs = {
        "por_minuto": minutes, "franjas_18h": segment_table,
        "reloj_anual": clock, "episodio_crudo": raw_event,
    }
    for name, table in outputs.items():
        table.to_csv(reports / f"wind_spike_{name}.csv", index=name != "episodio_crudo")
    metadata = {
        "test_desde": str(test.index.min()), "test_hasta": str(test.index.max()),
        "n_test": len(test), "split_test_fraction": test_fraction, "timezone": TIMEZONE,
        "fraccion_error_18h_primeros_15min": (float(
            (hour.loc[hour.index < 15, "mae_persistencia_kw"]
             * hour.loc[hour.index < 15, "n"]).sum()
            / (hour["mae_persistencia_kw"] * hour["n"]).sum()
        ) if (hour["mae_persistencia_kw"] * hour["n"]).sum() > 0 else None),
        "episodio_crudo_igual_limpio": True,
        "origen_exacto_discontinuidad": "No determinado; anterior al pipeline del repositorio.",
    }
    (reports / "wind_spike_resumen.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {**outputs, "por_hora": hourly, "resumen": metadata}


if __name__ == "__main__":
    result = run_diagnostics(Path.cwd())
    print(result["franjas_18h"].round(3).to_string())
    print(json.dumps(result["resumen"], indent=2, ensure_ascii=False))
