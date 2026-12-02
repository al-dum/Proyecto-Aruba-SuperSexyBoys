"""Correlación y multicolinealidad de las variables del modelo (EntrenamientoML.pdf, §6-7).

Se calcula SOLO con los datos de desarrollo: hacerlo con todo el dataset y usarlo para
decidir variables sería una fuga por selección (§9.6 y §7.5). Son señales a investigar,
no reglas de borrado: la decisión de quitar variables se toma con la ablación (§7.6, §8).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# Umbrales orientativos del PDF (§7.5): no se aplican de forma mecánica.
VIF_LEVELS = [(1.0, "sin inflación"), (5.0, "aceptable"), (10.0, "conviene investigar"),
              (np.inf, "potencialmente problemática")]


def correlation_matrix(data: pd.DataFrame, features: list[str],
                       method: str = "pearson") -> pd.DataFrame:
    """Matriz de correlación entre variables (Pearson o Spearman), con filas completas."""
    return data[features].dropna().corr(method=method)


def high_correlation_pairs(corr: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """Pares de variables con |r| >= `threshold`, de mayor a menor."""
    rows = [{"variable_1": a, "variable_2": b, "r": corr.loc[a, b]}
            for i, a in enumerate(corr.columns) for b in corr.columns[i + 1:]
            if abs(corr.loc[a, b]) >= threshold]
    out = pd.DataFrame(rows, columns=["variable_1", "variable_2", "r"])
    return out.reindex(out["r"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def vif_table(data: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """VIF_j = 1 / (1 - R²_j), con R²_j de una regresión lineal CON intercepto de la variable
    j sobre todas las demás (§7.5). Solo para variables numéricas: las categóricas en one-hot
    con constante darían dependencia perfecta. Una variable constante no tiene VIF (NaN).
    """
    X = data[features].dropna()
    rows = []
    for col in features:
        others = [c for c in features if c != col]
        y = X[col].to_numpy(dtype=float)
        if np.std(y) == 0:
            rows.append({"variable": col, "r2_auxiliar": np.nan, "vif": np.nan})
            continue
        r2 = LinearRegression().fit(X[others], y).score(X[others], y)
        vif = np.inf if r2 >= 1 - 1e-12 else 1.0 / (1.0 - r2)
        rows.append({"variable": col, "r2_auxiliar": r2, "vif": vif})
    out = pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)
    out["lectura"] = out["vif"].map(_vif_label)
    return out


def _vif_label(vif: float) -> str:
    if pd.isna(vif):
        return "constante"
    if np.isinf(vif):
        return "dependencia lineal perfecta"
    for limit, label in VIF_LEVELS:
        if vif <= limit:
            return label
    return VIF_LEVELS[-1][1]
