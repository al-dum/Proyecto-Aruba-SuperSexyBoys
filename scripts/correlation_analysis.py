"""Análisis de correlación del dataset de lecturas meteorológicas (salida del paso 2).

Genera en reports/ (CSV) y reports/figures/ (PNG):

1. Matrices Pearson y Spearman entre variables meteorológicas, con todas las lecturas
   y por estación. La dirección del viento se usa en grados: en este dataset va de ~16° a
   ~67° (alisios del NE) y nunca cruza 0°/360°, así que no hace falta seno/coseno.
2. Correlación de cada variable con el viento y la generación estimada en el parque
   Vader Piet (media IDW de las estaciones, misma fórmula que el modelo).
3. Correlación entre estaciones de cada variable (¿miden lo mismo?).
4. Correlación de cada variable en t con el viento del parque en t + h (poder predictivo),
   para varios horizontes.

Las columnas de flags del paso 2 se descartan: en este dataset son constantes.

Uso:
    python scripts/correlation_analysis.py
    python scripts/correlation_analysis.py --horizons 1 12 72 288
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

# pylint: disable=wrong-import-position
from energy_dispatch.features.wind import idw_average, wind_kmh_to_power_kw  # noqa: E402
from energy_dispatch.utils.config import load_config  # noqa: E402
# pylint: enable=wrong-import-position

WEATHER_COLS = [
    "temperature_c", "humidity_pct", "wind_speed_kmh", "wind_direction_deg",
    "pressure_hpa", "precipitation_mm", "visibility_km", "uv_index",
]


def numeric_vars(df: pd.DataFrame) -> list[str]:
    """Columnas numéricas no constantes (una constante no tiene correlación definida)."""
    cols = df.select_dtypes("number").columns
    return [c for c in cols if df[c].nunique(dropna=True) > 1]


def plot_heatmap(corr: pd.DataFrame, title: str, path: str) -> None:
    """Heatmap divergente centrado en 0 con el valor anotado en cada celda."""
    n_rows, n_cols = corr.shape
    fig, ax = plt.subplots(figsize=(max(5.0, 1.0 + 0.8 * n_cols), 1.0 + 0.6 * n_rows))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n_cols), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(n_rows), corr.index)
    for i in range(n_rows):
        for j in range(n_cols):
            value = corr.iat[i, j]
            if pd.notna(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(value) > 0.6 else "black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def park_series(readings: pd.DataFrame, stations: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Serie por timestamp con cada variable promediada (IDW) en el parque + generación."""
    park = pd.DataFrame({c: idw_average(readings, stations, c) for c in cols}).sort_index()
    park["generacion_eolica_kw"] = wind_kmh_to_power_kw(park["wind_speed_kmh"])
    return park


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=os.path.join(ROOT, "configs", "config.yaml"))
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 12, 72, 288],
                        help="Horizontes en pasos de 5 min para la correlación adelantada.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    reports = os.path.join(ROOT, cfg["paths"]["reports"])
    figures = os.path.join(ROOT, cfg["paths"]["figures"])
    os.makedirs(figures, exist_ok=True)

    readings = pd.read_csv(os.path.join(ROOT, cfg["data"]["readings"]),
                           usecols=["station_id", "timestamp", *WEATHER_COLS])
    readings["timestamp"] = pd.to_datetime(readings["timestamp"])
    stations = pd.read_json(os.path.join(ROOT, cfg["data"]["stations"]))
    names = stations.set_index("id")["name"]

    # 1. Matrices entre variables (todas las lecturas y por estación).
    data = readings
    span = data["wind_direction_deg"].max() - data["wind_direction_deg"].min()
    if span > 180:
        print("AVISO: la dirección del viento abarca >180°; la correlación en grados "
              "deja de ser fiable (usar componentes seno/coseno).")
    cols = numeric_vars(data)
    for method in ("pearson", "spearman"):
        corr = data[cols].corr(method=method)
        corr.to_csv(os.path.join(reports, f"correlation_{method}.csv"))
        plot_heatmap(corr, f"Correlación {method.capitalize()} (todas las estaciones)",
                     os.path.join(figures, f"correlation_{method}.png"))

    per_station = []
    for station_id, group in data.groupby("station_id"):
        corr = group[cols].corr(method="spearman")
        name = names.get(station_id, station_id)
        slug = name.lower().replace(" ", "_")
        plot_heatmap(corr, f"Correlación Spearman — {name}",
                     os.path.join(figures, f"correlation_spearman_{slug}.png"))
        per_station.append(corr.stack().rename(name))
    pd.concat(per_station, axis=1).to_csv(
        os.path.join(reports, "correlation_spearman_by_station.csv"),
        index_label=["var_1", "var_2"],
    )

    # 2. Variables vs. viento y generación en el parque.
    park = park_series(readings, stations, WEATHER_COLS)
    park_vars = numeric_vars(park)
    targets = ["wind_speed_kmh", "generacion_eolica_kw"]
    vs_target = pd.concat(
        {m: park[park_vars].corr(method=m)[targets] for m in ("pearson", "spearman")},
        axis=1,
    )
    vs_target.columns = [f"{t}_{m}" for m, t in vs_target.columns]
    vs_target.to_csv(os.path.join(reports, "correlation_vs_park_target.csv"))

    # 3. Entre estaciones: correlación de la misma variable medida en cada estación.
    wide = data.pivot_table(index="timestamp", columns="station_id", values=cols)
    between = {}
    for col in cols:
        block = wide[col].rename(columns=names).corr(method="pearson")
        pairs = block.where(np.triu(np.ones(block.shape, dtype=bool), k=1)).stack().dropna()
        between[col] = pairs
    between_df = pd.DataFrame(between).T
    between_df.columns = [f"{a} vs {b}" for a, b in between_df.columns]
    between_df.to_csv(os.path.join(reports, "correlation_between_stations.csv"),
                      index_label="variable")

    # 4. Correlación adelantada: variable en t vs. viento del parque en t + h.
    #    Usa desplazamiento por tiempo (no por fila) para respetar huecos en la serie.
    freq = pd.Timedelta(cfg["data"]["freq"])
    lead = {}
    for h in args.horizons:
        future = park["wind_speed_kmh"].copy()
        future.index = future.index - h * freq
        # Spearman de la generación = el del viento (transformación monótona): se omite.
        lead_vars = [c for c in park_vars if c != "generacion_eolica_kw"]
        aligned = park[lead_vars].join(future.rename("future_wind"), how="inner")
        lead[f"t+{h * freq // pd.Timedelta('1min')} min"] = aligned.corr(method="spearman")["future_wind"].drop(
            "future_wind")
    lead_df = pd.DataFrame(lead)
    lead_df.to_csv(os.path.join(reports, "correlation_lead_park_wind.csv"),
                   index_label="variable_en_t")
    plot_heatmap(lead_df, "Spearman: variable en t\nvs. viento del parque en t+h",
                 os.path.join(figures, "correlation_lead_park_wind.png"))

    pd.set_option("display.width", 200, "display.max_columns", 20,
                  "display.float_format", "{:.2f}".format)
    print("== Spearman (todas las lecturas) ==")
    print(data[cols].corr(method="spearman"))
    print("\n== Variables vs. viento / generación del parque ==")
    print(vs_target.sort_values("wind_speed_kmh_spearman", key=abs, ascending=False))
    print("\n== Correlación entre estaciones (Pearson) ==")
    print(between_df)
    print("\n== Spearman con el viento futuro del parque ==")
    print(lead_df)
    print(f"\nCSV en {reports}/correlation_*.csv · figuras en {figures}/correlation_*.png")


if __name__ == "__main__":
    main()
