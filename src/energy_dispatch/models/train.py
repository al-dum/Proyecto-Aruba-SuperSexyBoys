"""[REVISIÓN 2026-12-08] Módulo SIN USO: nada en el proyecto lo importa.

Es el esqueleto inicial (GradientBoostingRegressor clásico, sin baselines ni split temporal).
Los modelos reales están en:
- `energy_dispatch.models.t15`: modelos a t+15 de viento y consumo (notebook 7, .pkl exportados).
- `notebooks/6_wind_forecast_gradient_boosting.ipynb`: viento a varios horizontes.
No se borra porque `main.py` todavía es un esqueleto; cuando se conecte el pipeline, este
fichero debería eliminarse o pasar a envolver `energy_dispatch.models.t15`.
"""
import joblib
from sklearn.ensemble import GradientBoostingRegressor


def train(X, y, params: dict | None = None):
    model = GradientBoostingRegressor(**(params or {}))
    return model.fit(X, y)


def save(model, path: str) -> None:
    joblib.dump(model, path)
