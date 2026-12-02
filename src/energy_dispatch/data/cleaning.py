"""Reglas de mediciones compartidas por notebook 0 y pipeline; sin vecino futuro."""
import numpy as np
import pandas as pd

EXPECTED_INTERVAL = pd.Timedelta("5min")


def clean_measurements(df, numeric_columns, valid_ranges, max_changes,
                       freq=EXPECTED_INTERVAL):
    """Imputa solo un paso desde una medida original válida anterior de la misma estación.

    No encadena imputaciones ni cruza huecos. La dirección se arrastra como ángulo y
    los saltos se comparan por el arco mínimo. Devuelve tabla y recuentos de auditoría.
    """
    df = df.sort_values(["station_id", "timestamp"]).reset_index(drop=True).copy()
    invalid_count = 0
    for column, (lower, upper) in valid_ranges.items():
        invalid = ~df[column].between(lower, upper) & df[column].notna()
        invalid_count += int(invalid.sum())
        df.loc[invalid, column] = np.nan

    delta = df.groupby("station_id")["timestamp"].diff()
    original = df[numeric_columns].copy()
    imputed = pd.DataFrame(False, index=df.index, columns=numeric_columns)
    for column in numeric_columns:
        previous = original[column].groupby(df["station_id"]).shift()
        missing = original[column].isna() & previous.notna() & delta.eq(freq)
        df.loc[missing, column] = previous.loc[missing]
        imputed.loc[missing, column] = True

    for column, maximum in max_changes.items():
        change = df.groupby("station_id")[column].diff()
        if column == "wind_direction_deg":
            change = (change + 180) % 360 - 180
        df[f"anomalous_jump_{column}"] = delta.eq(freq) & change.abs().gt(maximum)
    for column in ["temperature_c", "humidity_pct", "pressure_hpa", "visibility_km"]:
        df[f"suspicious_zero_{column}"] = df[column].eq(0)
    flags = [c for c in df if c.startswith(("anomalous_jump_", "suspicious_zero_"))]
    df["has_anomaly_flag"] = df[flags].any(axis=1)
    df["was_imputed"] = imputed.any(axis=1)
    incomplete = df[numeric_columns].isna().any(axis=1)
    clean = df.loc[~incomplete].copy()
    # Las eliminaciones también pueden abrir huecos en la tabla realmente exportada.
    clean["interval_since_previous"] = clean.groupby("station_id")["timestamp"].diff()
    clean["gap_after_previous"] = clean["interval_since_previous"].gt(freq)
    clean["irregular_interval"] = (clean["interval_since_previous"].notna()
                                   & clean["interval_since_previous"].ne(freq))
    return clean, {
        "invalid_measurements": invalid_count,
        "isolated_values_imputed": int(imputed.to_numpy().sum()),
        "imputation_policy": "previous_original_value_one_step",
        "rows_removed_with_unresolved_missing_values": int(incomplete.sum()),
        "network_gaps_detected": int(clean["gap_after_previous"].sum()),
        "rows_with_anomaly_flag": int(clean["has_anomaly_flag"].sum()),
    }
