import numpy as np
import pandas as pd

from energy_dispatch.data.cleaning import clean_measurements

COLUMNS = ["temperature_c", "humidity_pct", "pressure_hpa", "visibility_km",
           "wind_direction_deg"]
RANGES = {c: (0, 2000) for c in COLUMNS}
RANGES["wind_direction_deg"] = (0, 360)


def readings():
    return pd.DataFrame({
        "station_id": ["a"] * 6,
        "timestamp": pd.date_range("2026-01-01", periods=6, freq="5min", tz="UTC"),
        "temperature_c": [28., np.nan, 30., np.nan, np.nan, 31.],
        "humidity_pct": 70., "pressure_hpa": 1013., "visibility_km": 12.,
        "wind_direction_deg": [359., np.nan, 1., 2., 3., 4.],
    })


def clean(df):
    return clean_measurements(df, COLUMNS, RANGES, {"wind_direction_deg": 60})[0]


def test_cleaning_is_causal_and_does_not_chain_imputations():
    raw = readings()
    a = clean(raw)
    assert a.iloc[1].temperature_c == 28
    assert raw.timestamp.iloc[4] not in a.timestamp.to_list()
    altered = raw.copy()
    altered.loc[2:, "temperature_c"] = 40.
    b = clean(altered)
    pd.testing.assert_frame_equal(a.loc[a.timestamp <= raw.timestamp.iloc[1]],
                                  b.loc[b.timestamp <= raw.timestamp.iloc[1]])
    pd.testing.assert_frame_equal(clean(raw.iloc[:2]), a.iloc[:2])


def test_direction_uses_short_arc_and_past_angle():
    df = clean(readings())
    assert df.iloc[1].wind_direction_deg == 359
    assert not df.anomalous_jump_wind_direction_deg.any()


def test_imputation_never_crosses_station_or_gap():
    raw = readings().iloc[:2].copy()
    raw.loc[1, "station_id"] = "b"
    assert len(clean(raw)) == 1
    raw.loc[1, "station_id"] = "a"
    raw.loc[1, "timestamp"] += pd.Timedelta("5min")
    assert len(clean(raw)) == 1


def test_exported_gaps_include_removed_rows():
    df = clean(readings())
    assert df.iloc[-1].gap_after_previous
    assert df.iloc[-1].interval_since_previous == pd.Timedelta("10min")
