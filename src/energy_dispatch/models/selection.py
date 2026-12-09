"""Elección conjunta de algoritmo y entradas, exclusivamente en desarrollo.

Regla fijada antes de prueba: entre candidatos a <=1 % del menor MAE CV, preferir
algoritmo más sencillo, menos entradas, menor MAE y menor dispersión (en ese orden).
La tolerancia es práctica, no un contraste de significación. CV de selección es
optimista; una prueba nueva e independiente evalúa el procedimiento definitivo.
"""
import numpy as np
import pandas as pd

from energy_dispatch.features.t15 import ANCHOR, TARGET_HOUR
from energy_dispatch.models.t15 import build_models

SELECTION_TOLERANCE = 0.01
BASELINE_INPUTS = {
    "persistencia": [ANCHOR],
    "naive_estacional": [ANCHOR, "same_time_yesterday"],
    "media_train": [ANCHOR],
    "media_por_hora": [TARGET_HOUR],
}


def variant_features(groups: dict, variant: str) -> list[str]:
    if variant == "todas":
        return [c for cols in groups.values() for c in cols]
    if variant == "solo_historia_senal":
        return list(groups["historia_senal"])
    if variant.startswith("sin_") and variant[4:] in groups:
        return [c for name, cols in groups.items() if name != variant[4:] for c in cols]
    raise ValueError(f"Variante no seleccionable: {variant}")


def select_configuration(comparison, ablation, groups, tolerance=SELECTION_TOLERANCE):
    """Devuelve decisión y tabla de candidatos; nunca recibe ni consulta prueba."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("La tolerancia debe ser finita y no negativa.")
    all_features = variant_features(groups, "todas")
    rows = []
    for name, row in comparison.iterrows():
        features = BASELINE_INPUTS.get(name, all_features)
        rows.append({"candidate": name, "algorithm": name, "variant": "todas",
                     "features": features, **row.to_dict()})
    for variant, row in ablation.iterrows():
        if variant in ("todas", "todas_mas_ruido"):
            continue
        rows.append({"candidate": f"gradient_boosting__{variant}",
                     "algorithm": "gradient_boosting", "variant": variant,
                     "features": variant_features(groups, variant), **row.to_dict()})
    table = pd.DataFrame(rows).set_index("candidate")
    table["complexity"] = table["algorithm"].map(
        {**dict.fromkeys(BASELINE_INPUTS, 0), "ridge": 1, "gradient_boosting": 2})
    if table["complexity"].isna().any():
        raise ValueError("Algoritmo sin regla de complejidad.")
    # DeltaRegressor necesita el ancla incluso al retirar historia del estimador.
    table["n_inputs"] = [
        len(set(cols) | ({ANCHOR} if algo in ("ridge", "gradient_boosting") else set()))
        for cols, algo in zip(table["features"], table["algorithm"])
    ]
    valid = table["mae_kw_mean"].notna() & np.isfinite(table["mae_kw_mean"])
    if not valid.any():
        raise ValueError("No hay candidatos con MAE válido.")
    best = table.loc[valid, "mae_kw_mean"].min()
    table["eligible"] = valid & table["mae_kw_mean"].le(best * (1 + tolerance))
    eligible = table.loc[table["eligible"]].sort_values(
        ["complexity", "n_inputs", "mae_kw_mean", "mae_kw_std"], kind="stable")
    candidate = eligible.index[0]
    selected = eligible.iloc[0]
    table["selected"] = table.index == candidate
    features = list(selected["features"])
    inputs = list(features)
    if selected["algorithm"] in ("ridge", "gradient_boosting") and ANCHOR not in inputs:
        inputs.append(ANCHOR)
    decision = {
        "candidate": candidate, "algorithm": selected["algorithm"],
        "variant": selected["variant"], "features": features, "inputs": inputs,
        "mae_kw_mean": float(selected["mae_kw_mean"]), "tolerance": tolerance,
        "rule": "MAE <= mejor*(1+tolerancia); complejidad, entradas, MAE, dispersión",
        "selection_data": "development_only",
    }
    return decision, table.drop(columns="features")


def selected_model(decision, gb_params, ridge_alpha):
    return build_models(decision["features"], gb_params, ridge_alpha)[decision["algorithm"]]
