"""Plot energy consumption separately for each weather station."""

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# [REVISIÓN 2026-12-09] Corregida la columna por defecto: `consumo_kw` no existe en ningún paso
# del pipeline; la columna de consumo es `consumo_estimado_isla_kw` (paso 5).
def plot_consumption_by_station(
    data_path: str | Path,
    value_column: str = "consumo_estimado_isla_kw",
    aggregation: str = "1h",
) -> None:
    """Create one subplot per station using the average value per time interval."""
    path = Path(data_path)
    if path.suffix.lower() == ".json":
        data = pd.read_json(path)
    else:
        data = pd.read_csv(path)

    required_columns = {"station_id", "timestamp", value_column}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required column(s): {missing}")

    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data[value_column] = pd.to_numeric(data[value_column], errors="coerce")
    data = data.dropna(subset=["station_id", "timestamp", value_column])

    stations = np.sort(data["station_id"].unique())
    if len(stations) == 0:
        raise ValueError("The dataset contains no valid station readings.")

    columns = 2
    rows = int(np.ceil(len(stations) / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, 4 * rows),
        sharex=False,
        squeeze=False,
    )

    for axis, station_id in zip(axes.flat, stations):
        station_data = data[data["station_id"] == station_id].set_index("timestamp")
        aggregated = station_data[value_column].resample(aggregation).mean()

        x = aggregated.index.to_numpy()
        y = aggregated.to_numpy(dtype=float)
        axis.plot(x, y, linewidth=0.8)
        axis.set_title(f"Station {station_id}")
        axis.set_xlabel("Timestamp")
        axis.set_ylabel(value_column)
        axis.grid(True, alpha=0.3)

    for axis in axes.flat[len(stations) :]:
        axis.set_visible(False)

    figure.suptitle(f"{value_column} by station", fontsize=16)
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_path", help="Path to the JSON or CSV dataset")
    parser.add_argument(
        "--column",
        default="consumo_estimado_isla_kw",  # [REVISIÓN 2026-12-09] antes "consumo_kw"
        help="Numeric column to plot (default: consumo_estimado_isla_kw)",
    )
    parser.add_argument(
        "--aggregation",
        default="1h",
        help="Pandas time interval used for averaging (default: 1h)",
    )
    args = parser.parse_args()
    plot_consumption_by_station(args.data_path, args.column, args.aggregation)
