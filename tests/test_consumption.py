import numpy as np
import pandas as pd
import pytest

from energy_dispatch.data.consumption import (
    ZONA_HORARIA_ARUBA,
    estimate_island_consumption,
    project_monthly_consumption,
    validate_consumption_metadata,
    write_consumption_metadata,
)


def _weather(start="2026-01-01 04:00", end="2026-03-01 04:00"):  # meses completos en hora local
    timestamps = pd.date_range(start, end, freq="5min", tz="UTC", inclusive="left")
    hour = timestamps.hour.to_numpy()
    return pd.DataFrame({
        "timestamp": timestamps,
        "temperature_c": 28.0 + 2.0 * np.sin((hour - 9) / 24 * 2 * np.pi),
        "humidity_pct": 74.0,
        "wind_speed_kmh": 22.0,
    })


MONTHLY_MWH = {(2026, 1): 74_400.0, (2026, 2): 67_200.0}  # 100 MW medios en ambos meses


def test_monthly_reference_scales_without_realized_normalization():
    a = estimate_island_consumption(_weather(), MONTHLY_MWH)
    b = estimate_island_consumption(_weather(), {k: v * 2 for k, v in MONTHLY_MWH.items()})
    np.testing.assert_allclose(b, a * 2, atol=0.02)


def test_consumption_does_not_change_when_future_weather_changes():
    weather = _weather()
    altered = weather.copy()
    cut = weather.timestamp.iloc[288 * 10]
    altered.loc[altered.timestamp > cut, "temperature_c"] += 8
    a = estimate_island_consumption(weather, MONTHLY_MWH)
    b = estimate_island_consumption(altered, MONTHLY_MWH)
    pd.testing.assert_series_equal(a.loc[:cut], b.loc[:cut])


def test_appending_future_does_not_change_prefix():
    weather = _weather()
    prefix = weather.iloc[:288 * 10]
    a = estimate_island_consumption(prefix, MONTHLY_MWH)
    b = estimate_island_consumption(weather, MONTHLY_MWH)
    pd.testing.assert_series_equal(a, b.loc[a.index])


def test_evening_peak_and_night_valley():
    consumption = estimate_island_consumption(_weather(), MONTHLY_MWH)
    hourly = consumption.groupby(consumption.index.tz_convert(ZONA_HORARIA_ARUBA).hour).mean()
    assert hourly.idxmax() in (19, 20)
    assert hourly.idxmin() in (3, 4, 5)


def test_missing_month_raises():
    with pytest.raises(KeyError):
        estimate_island_consumption(_weather(), {(2026, 1): 74_400.0})


def test_projection_excludes_future_cbs_years(monkeypatch):
    sheet = pd.DataFrame(np.nan, index=range(80), columns=range(9), dtype=object)
    for row, year in zip((0, 20, 40, 60), (2024, 2023, 2022, 2021)):
        sheet.iloc[row, 0] = f"Energy,{year}"
        sheet.iloc[row + 3:row + 15, 8] = 100 + (year - 2021) * 10
    monkeypatch.setattr(pd, "read_excel", lambda *args, **kwargs: sheet)
    a = project_monthly_consumption("unused", [2023])
    sheet.iloc[3:15, 8] = 99999
    sheet.iloc[23:35, 8] = 99999
    assert project_monthly_consumption("unused", [2023]) == a
    with pytest.raises(ValueError, match="dos años"):
        project_monthly_consumption("unused", [2022])


def test_consumption_manifest_checks_method_and_file(tmp_path):
    path = tmp_path / "consumption.csv"
    path.write_text("timestamp,value\n", encoding="utf-8")
    with pytest.raises(ValueError, match="trazabilidad"):
        validate_consumption_metadata(path)
    write_consumption_metadata(path)
    assert validate_consumption_metadata(path)["method"] == "causal_v2"
    path.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="registrados"):
        validate_consumption_metadata(path)
