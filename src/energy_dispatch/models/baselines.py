"""Baselines a t+15 min: no entrenan un modelo, solo miran el pasado o una media.

Son candidatos válidos: no se impone ML si su complejidad no mejora la referencia
(docs/METODOLOGIA.md §6).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from energy_dispatch.features.t15 import ANCHOR, TARGET_HOUR


class SignalBaseline(RegressorMixin, BaseEstimator):
    """Copia una columna ya conocida en t. No aprende nada.

    - Persistencia (`now`): "dentro de 15 min, lo mismo que ahora".
    - Naive estacional (`same_time_yesterday`): "lo mismo que ayer a esa hora". Si ayer no
      hay dato (primer día, huecos) cae a la persistencia.
    """

    def __init__(self, column: str = ANCHOR):
        self.column = column

    def fit(self, X, y=None):  # pylint: disable=unused-argument
        self.is_fitted_ = True
        return self

    def predict(self, X):
        return X[self.column].fillna(X[ANCHOR]).to_numpy(dtype=float)


class TrainMeanBaseline(RegressorMixin, BaseEstimator):
    """Media del objetivo en entrenamiento (DummyRegressor del PDF, §12.2)."""

    def fit(self, X, y):  # pylint: disable=unused-argument
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


class HourlyMeanBaseline(RegressorMixin, BaseEstimator):
    """Media del objetivo en entrenamiento para cada hora local del instante objetivo.

    Las medias salen SOLO de `fit`: calcularlas con toda la serie sería una fuga.
    """

    def __init__(self, hour_column: str = TARGET_HOUR):
        self.hour_column = hour_column

    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.hourly_mean_ = y.groupby(X[self.hour_column]).mean()
        self.global_mean_ = float(y.mean())
        return self

    def predict(self, X):
        return X[self.hour_column].map(self.hourly_mean_).fillna(self.global_mean_).to_numpy()
