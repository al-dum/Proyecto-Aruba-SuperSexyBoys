"""Simulación causal de demanda, no medición ni validación de demanda real.

Perfil y coeficientes fijos a priori, proyección CBS anterior al año simulado,
meteorología presente/pasada y ruido con semilla fija. No normaliza meses observados
ni calibra máximos sobre la serie: añadir futuro no modifica el pasado.
"""
import hashlib
import json
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import lfilter

# Referencias de WEB Aruba (Power Production Figures, 2026): carga media 121 MW, pico 172 MW.
RATIO_PICO_MEDIA = 172.0 / 121.0
CONSUMPTION_METHOD = "causal_v2"
ZONA_HORARIA_ARUBA = "America/Aruba"  # UTC-4, sin horario de verano

# Perfil horario típico de isla caribeña dominada por aire acondicionado (hora LOCAL 0-23):
# valle de madrugada (4-5 h), meseta de tarde por el calor y pico nocturno (19-20 h).
PERFIL_LABORABLE = np.array([
    0.86, 0.82, 0.79, 0.77, 0.76, 0.77, 0.80, 0.86, 0.93, 0.99, 1.03, 1.06,
    1.08, 1.09, 1.10, 1.10, 1.09, 1.08, 1.10, 1.14, 1.13, 1.08, 1.01, 0.93,
])
# Fines de semana y festivos: arranque matinal más tardío y menos actividad comercial de día.
AJUSTE_FIN_SEMANA = np.array([
    1.00, 1.00, 1.00, 1.00, 1.00, 0.99, 0.95, 0.92, 0.92, 0.93, 0.94, 0.94,
    0.94, 0.94, 0.94, 0.94, 0.95, 0.96, 0.98, 0.99, 1.00, 1.00, 1.00, 1.00,
])
ENERGIA_DIA_LIBRE = 0.97  # un día libre consume ~3 % menos que uno laborable

# Sensibilidad al clima respecto a valores típicos de Aruba.
TEMP_REF_C, HUM_REF_PCT, WIND_REF_KMH = 28.5, 74.0, 22.0
COEF_TEMP, COEF_HUM, COEF_WIND = 0.030, 0.002, -0.003

# Bloques anuales de la hoja 3.8 (2024, 2023, 2022, 2021): tendencia post-pandemia.
EXCEL_BLOCK_ROWS = (0, 20, 40, 60)
EXCEL_TOTAL_COL = 8

WEATHER_COLUMNS = ["temperature_c", "humidity_pct", "wind_speed_kmh"]


def project_monthly_consumption(excel_path, years) -> dict:
    """Lee la hoja 3.8 del Excel del CBS y proyecta los MWh de cada mes de `years`."""
    sheet = pd.read_excel(excel_path, sheet_name=0, header=None)
    records = []
    for row in EXCEL_BLOCK_ROWS:
        year = int(str(sheet.iloc[row, 0]).rsplit(",", maxsplit=1)[-1].strip())
        for month in range(1, 13):
            value = pd.to_numeric(sheet.iloc[row + 2 + month, EXCEL_TOTAL_COL], errors="coerce")
            if pd.notna(value):
                records.append({"year": year, "month": month, "mwh": float(value)})
    history = pd.DataFrame(records)

    projection = {}
    for month, group in history.groupby("month"):
        for year in years:
            past = group.loc[group["year"] < year]
            if past["year"].nunique() < 2:
                raise ValueError(f"No hay dos años históricos anteriores a {year}, mes {month}.")
            fit = stats.linregress(past["year"], past["mwh"])
            projection[(int(year), int(month))] = fit.slope * year + fit.intercept
    return projection


def _daily_curve(local_hour: np.ndarray, day_off: np.ndarray) -> np.ndarray:
    """Interpola el perfil horario y lo normaliza a media diaria 1.0 (conserva la energía)."""
    hours = np.arange(25)  # se cierra el ciclo (24 h == 0 h) para interpolar sin saltos
    workday = np.append(PERFIL_LABORABLE, PERFIL_LABORABLE[0])
    weekend_profile = PERFIL_LABORABLE * AJUSTE_FIN_SEMANA
    weekend = np.append(weekend_profile, weekend_profile[0])

    grid = np.linspace(0, 24, 288, endpoint=False)
    workday_curve = np.interp(local_hour, hours, workday) / np.interp(grid, hours, workday).mean()
    weekend_curve = (np.interp(local_hour, hours, weekend)
                     / np.interp(grid, hours, weekend).mean() * ENERGIA_DIA_LIBRE)
    return np.where(day_off, weekend_curve, workday_curve)


def _ar1_noise(n: int, phi: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Serie AR(1) estacionaria e_t = phi * e_{t-1} + eps_t con desviación marginal `sigma`."""
    eps = rng.normal(0.0, sigma * np.sqrt(1.0 - phi**2), n)
    return lfilter([1.0], [1.0, -phi], eps)


def estimate_island_consumption(weather: pd.DataFrame, monthly_mwh: dict,
                                seed: int = 42) -> pd.Series:
    """Devuelve `consumo_estimado_isla_kw` indexado por timestamp (UTC).

    `weather` debe tener una fila por timestamp con `timestamp` (tz-aware) y las
    columnas de `WEATHER_COLUMNS`, típicamente la media de todas las estaciones.
    """
    weather = weather.sort_values("timestamp").reset_index(drop=True)
    if weather.empty or weather["timestamp"].isna().any():
        raise ValueError("Se necesita meteorología con timestamps válidos.")
    if weather["timestamp"].duplicated().any():
        raise ValueError("Se requiere una sola fila meteorológica por timestamp.")
    if not np.isfinite(weather[WEATHER_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("La meteorología debe ser finita y completa.")
    local = weather["timestamp"].dt.tz_convert(ZONA_HORARIA_ARUBA)
    year, month = local.dt.year.to_numpy(), local.dt.month.to_numpy()

    missing = sorted({(y, m) for y, m in zip(year, month)} - set(monthly_mwh))
    if missing:
        raise KeyError(f"No hay proyección mensual para: {missing}")

    # 1. Potencia media de la isla en ese mes (MWh -> kW medios), en calendario local.
    mwh = np.array([monthly_mwh[(y, m)] for y, m in zip(year, month)])
    base_kw = mwh * 1000.0 / (local.dt.days_in_month.to_numpy() * 24.0)
    if not np.isfinite(base_kw).all() or (base_kw <= 0).any():
        raise ValueError("Las proyecciones mensuales deben ser finitas y positivas.")

    # 2. Perfil diario; los festivos de Aruba se tratan como domingo.
    festivos = holidays.country_holidays("AW", years=sorted(set(year.tolist())))
    day_off = (local.dt.day_of_week >= 5).to_numpy() | local.dt.date.isin(festivos).to_numpy()
    local_hour = (local.dt.hour + local.dt.minute / 60.0).to_numpy()
    curve = _daily_curve(local_hour, day_off)

    # 3. Clima: la temperatura se suaviza (vida media 2 h) porque los edificios tardan en
    #    calentarse y el aire acondicionado responde con retraso.
    smooth_temp = weather["temperature_c"].ewm(halflife="2h", times=weather["timestamp"]).mean()
    climate = np.clip(
        1.0
        + COEF_TEMP * (smooth_temp.to_numpy() - TEMP_REF_C)
        + COEF_HUM * (weather["humidity_pct"].to_numpy() - HUM_REF_PCT)
        + COEF_WIND * (weather["wind_speed_kmh"].to_numpy() - WIND_REF_KMH),
        0.75, 1.35,
    )

    # 4. Ruido AR(1) multiplicativo (phi=0.995 a 5 min: la correlación cae a la mitad en
    #    ~11.5 h) con desviación típica marginal del 3 %.
    noise = 1.0 + _ar1_noise(len(weather), 0.995, 0.03, np.random.default_rng(seed))
    consumption = pd.Series(base_kw * curve * climate * noise, index=weather["timestamp"])

    # No ajustar a la media ni al máximo realizados: ambas operaciones consultarían futuro.
    # CBS fija un nivel de referencia, no garantiza la integral de esta simulación.
    return consumption.clip(lower=0).round(2).rename("consumo_estimado_isla_kw")


def write_consumption_metadata(csv_path) -> None:
    """Identifica el método y el CSV exacto; impide confundir derivados retrospectivos."""
    path = Path(csv_path)
    metadata = {
        "method": CONSUMPTION_METHOD,
        "csv_sha256": _sha256(path),
        "seed": 42,
        "measured": False,
        "monthly_normalization": False,
        "whole_series_peak_calibration": False,
        "evaluation": "simulación; requiere nueva evaluación independiente",
    }
    path.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def validate_consumption_metadata(csv_path) -> dict:
    """No entrenar/evaluar inadvertidamente con el CSV de la metodología anterior."""
    path = Path(csv_path)
    manifest = path.with_suffix(".metadata.json")
    if not manifest.exists():
        raise ValueError("Falta trazabilidad causal del consumo. Regenera los pasos 0–5 "
                         "con python scripts/run_data_pipeline.py --data-only.")
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if metadata.get("method") != CONSUMPTION_METHOD or metadata.get("csv_sha256") != _sha256(path):
        raise ValueError("El consumo no corresponde al método causal y CSV registrados; "
                         "regenera los pasos 0–5 con --data-only.")
    return metadata


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
