"""Umbrales de RF-03, mensaje de RF-06 y binario único de RF-05 (Proyecto_Aruba.pdf §4.2)."""
import joblib
import numpy as np
import pandas as pd
import pytest

from energy_dispatch.models.thresholds import (
    DEMAND_HIGH,
    DEMAND_LOW,
    DEMAND_NORMAL,
    RF06_ALERT,
    RF06_OK,
    compute_thresholds,
    console_message,
    deficit_kw,
    demand_alert,
    threshold_report,
)
from energy_dispatch.predict import load_model


def _instants(n=1000):
    grid = pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC", name="timestamp")
    return pd.DataFrame({"park_wind_kmh": np.linspace(10, 60, n),
                         "consumo_estimado_isla_kw": np.linspace(90_000, 130_000, n)}, index=grid)


def test_thresholds_use_only_development():
    instants = _instants()
    cutoff = instants.index[800]
    base = compute_thresholds(instants, cutoff)
    altered = instants.copy()
    altered.loc[altered.index >= cutoff] *= 10  # cambiar la prueba no cambia los umbrales
    assert compute_thresholds(altered, cutoff) == base
    assert base["wind_critical_kw"] == pytest.approx(4_500)
    assert base["wind_moderate_kw"] == pytest.approx(12_000)
    dev = instants.loc[instants.index < cutoff, "consumo_estimado_isla_kw"]
    assert base["demand_p15_kw"] == pytest.approx(dev.quantile(0.15))
    assert base["demand_p85_kw"] == pytest.approx(dev.quantile(0.85))


def test_demand_alert_levels_and_deficit():
    thresholds = {"demand_p15_kw": 95_000.0, "demand_p85_kw": 120_000.0, "wind_p15_kw": 3_000.0}
    levels = demand_alert([90_000, 100_000, 125_000], thresholds)
    assert list(levels) == [DEMAND_LOW, DEMAND_NORMAL, DEMAND_HIGH]
    assert deficit_kw(100_000, thresholds) == pytest.approx(97_000)


def test_console_messages_are_literal_rf06():
    assert RF06_ALERT == "[ALERTA] Despacho Térmico/Solar requerido en 15m"
    assert RF06_OK == "[OK] Operación Estable"
    assert console_message("wind", 499.9) == RF06_ALERT
    assert console_message("wind", 500.0) == RF06_OK
    assert console_message("wind", 3_000.0, min_power_kw=4_500.0) == RF06_ALERT
    assert console_message("demand", 1e6, demand_level=DEMAND_HIGH) == RF06_ALERT
    assert console_message("demand", 1e6, demand_level=DEMAND_NORMAL) == RF06_OK


def test_threshold_report_has_both_periods():
    instants = _instants()
    cutoff = instants.index[800]
    report = threshold_report(instants, cutoff, compute_thresholds(instants, cutoff))
    assert {"pct_activo_desarrollo", "pct_activo_prueba"} <= set(report.columns)
    p15 = report.set_index("criterio").loc["demanda_p15", "pct_activo_desarrollo"]
    assert p15 == pytest.approx(15, abs=0.5)


def test_root_bundle_returns_problem_package_with_thresholds(tmp_path):
    thresholds = {"wind_p15_kw": 1.0}
    bundle = {"models": {p: {"model": object(), "features": ["now"], "problem": p}
                         for p in ("wind", "demand")},
              "thresholds": thresholds}
    path = tmp_path / "modelo_aruba_energia.pkl"
    joblib.dump(bundle, path)
    loaded = load_model("demand", path)
    assert loaded["problem"] == "demand" and loaded["thresholds"] == thresholds
