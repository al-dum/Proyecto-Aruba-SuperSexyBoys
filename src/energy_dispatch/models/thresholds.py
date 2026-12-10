"""Umbrales de seguridad (RF-03) y mensaje de consola (RF-06) de Proyecto_Aruba.pdf, §4.2.

Tres familias de criterios, todas expresadas en kW sobre la magnitud que se entrega:

1. Nominales eólicos (RF-03, apartado 1): 15 % y 40 % de la capacidad instalada de
   Vader Piet (30 MW), es decir, 4 500 y 12 000 kW. Las alertas NORMAL/MODERATE/CRITICAL
   de `models.t15.wind_alert` aplican esos límites al viento previsto.
2. Estadísticos (RF-03, "cálculo estadístico exacto"): percentil 15 de la generación y del
   consumo, y percentil 85 del consumo (el 15 % superior, para la alerta por pico de
   demanda). Se calculan SOLO con el tramo de desarrollo: usar la prueba sería una fuga.
3. Déficit (RF-03, apartado 2): déficit = consumo previsto − capacidad renovable
   disponible. Como capacidad renovable garantizada se toma el P15 de la generación
   eólica estimada, la potencia que el parque supera el 85 % del tiempo.

RF-06 fija además un criterio literal de consola: potencia prevista < 500 kW -> mensaje de
alerta. Se conserva tal cual para la generación eólica; para la demanda, el mensaje de
alerta se emite cuando se supera el umbral de pico (P85).
"""
import numpy as np
import pandas as pd

from energy_dispatch.features.wind import (
    N_TURBINES,
    TURBINE_RATED_POWER_KW,
    WIND_CRITICAL_KMH,
    WIND_MODERATE_KMH,
    wind_kmh_to_power_kw,
)

NOMINAL_CAPACITY_KW = N_TURBINES * TURBINE_RATED_POWER_KW  # 30 000 kW
WIND_CRITICAL_SHARE = 0.15
WIND_MODERATE_SHARE = 0.40
LOW_PERCENTILE = 0.15
HIGH_PERCENTILE = 0.85
STATEMENT_DEMAND_EXAMPLE_KW = 35_000.0  # ejemplo del enunciado, no aplicable a ~110 MW
RF06_MIN_POWER_KW = 500.0
RF06_ALERT = "[ALERTA] Despacho Térmico/Solar requerido en 15m"
RF06_OK = "[OK] Operación Estable"

DEMAND_HIGH = "ALTA_DEMANDA"
DEMAND_LOW = "BAJA_DEMANDA"
DEMAND_NORMAL = "NORMAL"


def compute_thresholds(instants: pd.DataFrame, cutoff: pd.Timestamp) -> dict:
    """Umbrales de RF-03 con los instantes anteriores a `cutoff` (inicio de la prueba).

    `instants` es la tabla de `features.t15.instant_table`. Si no contiene el consumo
    (entrenamiento solo de viento), los umbrales de demanda quedan en None.
    """
    dev = instants[instants.index < cutoff]
    if dev.empty:
        raise ValueError("No hay instantes de desarrollo anteriores al corte.")
    wind_kw = pd.Series(wind_kmh_to_power_kw(dev["park_wind_kmh"].clip(lower=0)),
                        index=dev.index).where(dev["park_wind_kmh"].notna()).dropna()
    out = {
        "computed_on": "development_only",
        "period": [str(dev.index.min()), str(dev.index.max())],
        "nominal_capacity_kw": NOMINAL_CAPACITY_KW,
        "wind_critical_kw": WIND_CRITICAL_SHARE * NOMINAL_CAPACITY_KW,
        "wind_moderate_kw": WIND_MODERATE_SHARE * NOMINAL_CAPACITY_KW,
        "wind_critical_kmh": WIND_CRITICAL_KMH,
        "wind_moderate_kmh": WIND_MODERATE_KMH,
        "wind_p15_kw": float(wind_kw.quantile(LOW_PERCENTILE)),
        "n_wind": int(len(wind_kw)),
        "rf06_min_power_kw": RF06_MIN_POWER_KW,
        "demand_p15_kw": None,
        "demand_p85_kw": None,
        "deficit_p85_kw": None,
        "n_demand": 0,
    }
    if "consumo_estimado_isla_kw" in dev.columns:
        demand = dev["consumo_estimado_isla_kw"].dropna()
        deficit = demand - out["wind_p15_kw"]
        out.update({
            "demand_p15_kw": float(demand.quantile(LOW_PERCENTILE)),
            "demand_p85_kw": float(demand.quantile(HIGH_PERCENTILE)),
            "deficit_p85_kw": float(deficit.quantile(HIGH_PERCENTILE)),
            "n_demand": int(len(demand)),
        })
    return out


def demand_alert(consumption_kw, thresholds: dict) -> np.ndarray:
    """ALTA_DEMANDA (> P85), BAJA_DEMANDA (< P15) o NORMAL para el consumo previsto."""
    values = np.asarray(consumption_kw, dtype=float)
    alert = np.full(values.shape, DEMAND_NORMAL, dtype=object)
    alert[values < thresholds["demand_p15_kw"]] = DEMAND_LOW
    alert[values > thresholds["demand_p85_kw"]] = DEMAND_HIGH
    return alert


def deficit_kw(consumption_kw, thresholds: dict):
    """Déficit = consumo previsto − capacidad renovable garantizada (P15 eólico)."""
    return np.asarray(consumption_kw, dtype=float) - thresholds["wind_p15_kw"]


def console_message(problem: str, prediction_kw: float, *, demand_level: str | None = None,
                    min_power_kw: float = RF06_MIN_POWER_KW) -> str:
    """Mensaje literal de RF-06.

    - wind: alerta si la potencia prevista es menor que `min_power_kw` (500 kW por defecto).
    - demand: alerta si el consumo previsto supera el umbral de pico (ALTA_DEMANDA).
    """
    if problem == "wind":
        return RF06_ALERT if prediction_kw < min_power_kw else RF06_OK
    if problem == "demand":
        return RF06_ALERT if demand_level == DEMAND_HIGH else RF06_OK
    raise ValueError(f"Problema desconocido: {problem}")


def threshold_report(instants: pd.DataFrame, cutoff: pd.Timestamp, thresholds: dict) -> pd.DataFrame:
    """Frecuencia con la que cada criterio se activaría en desarrollo y en prueba.

    Sirve para justificar los umbrales: un criterio que se activa siempre o nunca no
    aporta información al operador.
    """
    wind_kw = pd.Series(wind_kmh_to_power_kw(instants["park_wind_kmh"].clip(lower=0)),
                        index=instants.index).where(instants["park_wind_kmh"].notna())
    periods = {"desarrollo": instants.index < cutoff, "prueba": instants.index >= cutoff}
    rows = []

    def add(criterion, origin, value, series, below):
        row = {"criterio": criterion, "origen": origin, "umbral_kw": value,
               "condicion": "<" if below else ">"}
        for name, mask in periods.items():
            s = series[mask].dropna()
            row[f"pct_activo_{name}"] = float(100 * ((s < value) if below else (s > value)).mean())
        rows.append(row)

    add("eolico_critico_nominal", "RF-03: 15 % de 30 MW", thresholds["wind_critical_kw"],
        wind_kw, True)
    add("eolico_moderado_nominal", "RF-03: 40 % de 30 MW", thresholds["wind_moderate_kw"],
        wind_kw, True)
    add("eolico_p15", "RF-03: percentil 15 (desarrollo)", thresholds["wind_p15_kw"], wind_kw, True)
    add("rf06_potencia_minima", "RF-06: 500 kW", thresholds["rf06_min_power_kw"], wind_kw, True)
    if thresholds.get("demand_p85_kw") is not None:
        demand = instants["consumo_estimado_isla_kw"]
        add("demanda_ejemplo_enunciado", "RF-03: ejemplo 35 000 kW", STATEMENT_DEMAND_EXAMPLE_KW,
            demand, False)
        add("demanda_p85", "Pico: percentil 85 (desarrollo)", thresholds["demand_p85_kw"],
            demand, False)
        add("demanda_p15", "RF-03: percentil 15 (desarrollo)", thresholds["demand_p15_kw"],
            demand, True)
    return pd.DataFrame(rows)
