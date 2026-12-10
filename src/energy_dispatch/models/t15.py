"""Catálogo de modelos a t+15 min (T9) y su evaluación (T10).

Dónde está cada modelo:
- `baselines.py`: persistencia, naive estacional, media de train y media por hora.
- `gradient_boosting.py`: candidato Gradient Boosting, con `DeltaRegressor`.
- este archivo: `build_models` (qué modelos se comparan), métricas, validación temporal y
  alertas.

Todos siguen la interfaz de scikit-learn y reciben la tabla completa de
`energy_dispatch.features.t15.build_dataset`; cada modelo elige sus columnas. Así se
comparan con las mismas particiones y las mismas métricas (EntrenamientoML.pdf, §12.5).

Orden (docs/METODOLOGIA.md §6): baselines -> Ridge -> Gradient Boosting. Si un modelo
complejo no mejora la referencia, no se presupone que deba ser el elegido.
"""
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from energy_dispatch.evaluation.metrics import bias, mae, mape, rmse
from energy_dispatch.features.t15 import ANCHOR, TARGET, TARGET_HOUR
from energy_dispatch.features.wind import (
    WIND_CRITICAL_KMH,
    WIND_CUT_OUT_KMH,
    WIND_MODERATE_KMH,
    wind_kmh_to_power_kw,
)
from energy_dispatch.models.baselines import HourlyMeanBaseline, SignalBaseline, TrainMeanBaseline
from energy_dispatch.models.gradient_boosting import DeltaRegressor, make_gradient_boosting

# Segmento descriptivo de calor para evaluar la demanda (docs/METODOLOGIA.md §4); no es un
# umbral de control.
HOT_TEMPERATURE_C = 30.3


# Rejilla de `alpha` para Ridge (PDF §12.7-12.8): Gradient Boosting se ajusta con 72
# configuraciones, así que Ridge también se ajusta para que la comparación sea justa.
# El rango es amplio a propósito: con 6 valores (0.01-1000) el óptimo cayó en un extremo
# (1000 en viento, 0.01 en demanda), señal de que el mejor valor podía estar fuera.
# En demanda el MAE es prácticamente igual de 1e-4 a 1e-2: casi no necesita regularización.
RIDGE_ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5]
NOISE_COLUMN = "ruido_irrelevante"
# Variables categóricas sin orden numérico (PDF §5.1-5.2): el lunes no es "menor" que el
# domingo. Ridge las recibe en one-hot; Gradient Boosting las usa tal cual (los árboles
# solo cortan por umbrales y no suponen distancias, PDF §5.5).
CATEGORICAL_FEATURES = ["day_of_week"]


def make_ridge(features: list[str], alpha: float = 1.0) -> DeltaRegressor:
    """Ridge sobre incrementos con preprocesado por tipo de columna (PDF §11.3).

    - Numéricas: imputación por mediana y estandarización.
    - Categóricas (`CATEGORICAL_FEATURES`): imputación por la más frecuente y one-hot.
      `handle_unknown="ignore"`: una categoría no vista en entrenamiento queda a ceros.

    Todo va DENTRO del pipeline, así se ajusta solo con los datos de cada `fit`
    (PDF §9.7 y §11.5).
    """
    categorical = [c for c in features if c in CATEGORICAL_FEATURES]
    numeric = [c for c in features if c not in CATEGORICAL_FEATURES]
    transformers = [("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                     numeric)]
    if categorical:
        transformers.append(("cat", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical))
    ridge = make_pipeline(ColumnTransformer(transformers), Ridge(alpha=alpha))
    return DeltaRegressor(ridge, features)


def build_models(features: list[str], gb_params: dict | None = None,
                 ridge_alpha: float = 1.0) -> dict:
    """Modelos a comparar, todos con la misma interfaz y las mismas columnas de entrada."""
    return {
        "persistencia": SignalBaseline(ANCHOR),
        "naive_estacional": SignalBaseline("same_time_yesterday"),
        "media_train": TrainMeanBaseline(),
        "media_por_hora": HourlyMeanBaseline(),
        "ridge": make_ridge(features, ridge_alpha),
        "gradient_boosting": make_gradient_boosting(features, **(gb_params or {})),
    }


def to_output(values, problem: str) -> np.ndarray:
    """Magnitud que se entrega: generación (kW) para el viento, consumo (kW) para la demanda."""
    values = np.asarray(values, dtype=float)
    return wind_kmh_to_power_kw(np.clip(values, 0, None)) if problem == "wind" else values


def regression_metrics(y_true, y_pred, problem: str) -> dict:
    """MAE, RMSE, R², sesgo y MAPE (PDF §12.6) sobre la magnitud que se entrega (kW).

    MAPE solo para la demanda: la generación eólica vale 0 a menudo y el MAPE explota.
    Para el viento se añade además el MAE en km/h (lo que predice el modelo).
    """
    yt, yp = to_output(y_true, problem), to_output(y_pred, problem)
    if len(yt) == 0:
        names = ["mae_kw", "rmse_kw", "r2", "sesgo_kw",
                 "mae_kmh" if problem == "wind" else "mape_pct"]
        return dict.fromkeys(names, np.nan)
    out = {
        "mae_kw": mae(yt, yp),
        "rmse_kw": rmse(yt, yp),
        "r2": r2_score(yt, yp) if len(yt) >= 2 else np.nan,
        "sesgo_kw": bias(yt, yp),
    }
    if problem == "wind":
        out["mae_kmh"] = mae(np.asarray(y_true), np.asarray(y_pred))
    else:
        out["mape_pct"] = mape(yt, yp)
    return out


def temporal_cv(models: dict, dev: pd.DataFrame, problem: str, n_splits: int = 5,
                gap: int = 3) -> pd.DataFrame:
    """Validación cruzada temporal (TimeSeriesSplit, ventana expansiva, PDF §10.8-10.9).

    `gap` cuenta FILAS: con gap = 3 se descartan al menos 15 min entre train y validación,
    así ninguna fila de train tiene un objetivo dentro del bloque de validación (si faltan
    filas por huecos, la separación real solo puede ser mayor).
    """
    dev = dev.sort_index()
    rows = []
    splitter = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    for fold, (tr, va) in enumerate(splitter.split(dev)):
        train, valid = dev.iloc[tr], dev.iloc[va]
        for name, model in models.items():
            start = perf_counter()
            fitted = clone(model).fit(train, train[TARGET])
            fit_seconds = perf_counter() - start
            start = perf_counter()
            prediction = fitted.predict(valid)
            predict_seconds = perf_counter() - start
            metrics = regression_metrics(valid[TARGET], prediction, problem)
            rows.append({"modelo": name, "fold": fold, "n_train": len(train),
                          "n_valid": len(valid), "valid_desde": valid.index[0],
                          "valid_hasta": valid.index[-1], "fit_seconds": fit_seconds,
                          "predict_seconds": predict_seconds, **metrics})
    return pd.DataFrame(rows)


def tune_ridge(dev: pd.DataFrame, problem: str, features: list[str], n_splits: int = 5,
               gap: int = 3, alphas=RIDGE_ALPHAS) -> pd.DataFrame:
    """Prueba cada `alpha` con la misma validación temporal que Gradient Boosting (solo
    desarrollo). Devuelve una fila por `alpha`, ordenada de mejor a peor MAE."""
    rows = []
    for alpha in alphas:
        cv = temporal_cv({"ridge": make_ridge(features, alpha)}, dev, problem,
                         n_splits=n_splits, gap=gap)
        rows.append({"alpha": alpha, **summarize_cv(cv).iloc[0].to_dict()})
    return pd.DataFrame(rows).sort_values("mae_kw_mean").reset_index(drop=True)


def feature_ablation(dev: pd.DataFrame, problem: str, groups: dict[str, list[str]],
                     gb_params: dict | None = None, n_splits: int = 5, gap: int = 3,
                     seed: int = 0) -> pd.DataFrame:
    """Gradient Boosting con y sin cada grupo de variables (PDF §8 y §14.2).

    Variantes, todas con los hiperparámetros elegidos y las mismas particiones:
    - `todas`: el modelo de referencia.
    - `sin_<grupo>`: quitando un grupo entero.
    - `solo_historia_senal`: solo el pasado de la propia señal.
    - `todas_mas_ruido`: añade una columna de ruido aleatorio, el equivalente a la variable
      irrelevante del PDF (`tipo_pelicula_cine`). Si empeora, el modelo sobreajusta ruido.

    Solo usa desarrollo: elegir variables con la prueba sería una fuga por selección (§9.6).
    """
    all_features = [c for cols in groups.values() for c in cols]
    rng = np.random.default_rng(seed)
    dev = dev.assign(**{NOISE_COLUMN: rng.normal(size=len(dev))})
    variants = {"todas": all_features}
    for name, cols in groups.items():
        variants[f"sin_{name}"] = [c for c in all_features if c not in cols]
    variants["solo_historia_senal"] = list(groups["historia_senal"])
    variants["todas_mas_ruido"] = [*all_features, NOISE_COLUMN]

    models = {name: make_gradient_boosting(cols, **(gb_params or {}))
              for name, cols in variants.items()}
    cv = temporal_cv(models, dev, problem, n_splits=n_splits, gap=gap)
    summary = summarize_cv(cv).rename_axis("variante")
    summary.insert(0, "n_variables", pd.Series({k: len(v) for k, v in variants.items()}))
    reference = summary.loc["todas", "mae_kw_mean"]
    summary.insert(1, "delta_mae_kw", summary["mae_kw_mean"] - reference)
    return summary


def summarize_cv(cv: pd.DataFrame, primary: str = "mae_kw") -> pd.DataFrame:
    """Media ± desviación de cada métrica por modelo, ordenado por la métrica principal."""
    metrics = [c for c in cv.columns if c.endswith(("_kw", "_kmh", "_pct", "_seconds")) or c == "r2"]
    summary = cv.groupby("modelo")[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    return summary.sort_values(f"{primary}_mean")


def wind_alert(wind_kmh) -> np.ndarray:
    """NORMAL / MODERATE / CRITICAL con los umbrales del paso 3 aplicados al viento del parque."""
    wind = np.asarray(wind_kmh, dtype=float)
    alert = np.where(wind < WIND_MODERATE_KMH, "MODERATE", "NORMAL").astype(object)
    alert[wind < WIND_CRITICAL_KMH] = "CRITICAL"
    alert[wind >= WIND_CUT_OUT_KMH] = "CRITICAL"
    return alert


def error_by_hour(test: pd.DataFrame, predictions: dict, problem: str) -> pd.DataFrame:
    """MAE (kW) por hora local del objetivo: las horas punta importan más al despacho."""
    yt = to_output(test[TARGET], problem)
    table = {name: pd.Series(np.abs(to_output(p, problem) - yt), index=test.index)
             .groupby(test[TARGET_HOUR].to_numpy()).mean()
             for name, p in predictions.items()}
    return pd.DataFrame(table).rename_axis("hora_local")
