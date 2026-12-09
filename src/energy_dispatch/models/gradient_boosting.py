"""Gradient Boosting a t+15 min: candidato y benchmark (T9/T10).

Es `HistGradientBoostingRegressor` de scikit-learn (el algoritmo), envuelto en
`DeltaRegressor`, que aprende el CAMBIO a 15 min y no el nivel absoluto.
"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor

from energy_dispatch.features.t15 import ANCHOR


class DeltaRegressor(RegressorMixin, BaseEstimator):
    """Aprende el CAMBIO en 15 min (objetivo - valor actual) y lo suma al valor actual.

    A 15 min vista el valor actual explica casi todo; lo que hay que aprender es la
    variación. Además los árboles no extrapolan: si el consumo de test supera el máximo de
    train, un árbol que predice niveles se queda clavado en ese máximo, mientras que uno
    que predice incrementos no.
    """

    def __init__(self, estimator=None, features=None, anchor: str = ANCHOR):
        self.estimator = estimator
        self.features = features
        self.anchor = anchor

    def fit(self, X, y):
        delta = np.asarray(y, dtype=float) - X[self.anchor].to_numpy(dtype=float)
        self.estimator_ = clone(self.estimator).fit(X[list(self.features)], delta)
        return self

    def predict(self, X):
        delta = self.estimator_.predict(X[list(self.features)])
        return X[self.anchor].to_numpy(dtype=float) + delta


def make_gradient_boosting(features: list[str], **params) -> DeltaRegressor:
    """HistGradientBoostingRegressor (PDF §12.5): rápido y acepta NaN sin imputar.

    `early_stopping=False`: su parada temprana separa una validación ALEATORIA dentro de
    train, que en una serie temporal mezcla pasado y futuro.
    """
    defaults = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31,
                "min_samples_leaf": 100, "loss": "squared_error"}
    gb = HistGradientBoostingRegressor(**{**defaults, **params}, early_stopping=False,
                                       random_state=42)
    return DeltaRegressor(gb, features)
