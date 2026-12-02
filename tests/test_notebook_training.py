"""Ejecuta el flujo real del notebook con datos/modelos pequeños en un directorio temporal."""
import ast
import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

from energy_dispatch.data.consumption import write_consumption_metadata
from tests.test_t15 import make_instants

ROOT = Path(__file__).resolve().parents[1]


def definitions():
    notebook = json.loads((ROOT / "notebooks/7_train_t15.ipynb").read_text())
    namespace = {"__name__": "__test__"}
    # Importaciones/configuración y todas las definiciones; nunca la llamada costosa real.
    for cell in notebook["cells"]:
        if cell.get("id") == "4e133604d21640c3":
            break
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            ast.parse(source)
            exec(compile(source, "7_train_t15.ipynb", "exec"), namespace)  # noqa: S102
    return namespace


@pytest.mark.parametrize("problem", ["wind", "demand"])
def test_training_selects_before_test_and_exports_reloadable_final(tmp_path, problem):
    ns = definitions()
    for key in ("REPORTS", "FIGURES", "MODELS"):
        ns[key] = str(tmp_path / key.lower())
    stations = tmp_path / "stations.json"
    pd.DataFrame({"id": ["a", "b", "c"], "distance_m": [1., 2., 3.]}).to_json(stations)
    ns["STATIONS"] = str(stations)
    if problem == "demand":
        consumption = tmp_path / "consumption.csv"
        make_instants(n=1800).to_csv(consumption)
        write_consumption_metadata(consumption)
        ns["STEP5"] = str(consumption)
    ns["GB_GRID"] = {"max_iter": [2], "max_leaf_nodes": [7], "min_samples_leaf": [10]}
    ns["EXTRA_HORIZONS"] = ["15min"]
    # Evitar 10 ajustes Ridge adicionales; conserva búsqueda y particiones del flujo.
    original = ns["tune_ridge"]
    ns["tune_ridge"] = lambda *a, **kw: original(*a, **kw, alphas=[1.])
    summary = ns["run"](problem, make_instants(n=1800), n_splits=2, test_fraction=0.25)
    assert summary["test_fraction"] == 0.25
    assert summary["selection"]["selection_data"] == "development_only"
    assert "seleccionado" in summary["test"]
    # ROOT del notebook sigue siendo el repo; model_path es relativo a él.
    bundle = joblib.load(ROOT / summary["model_path"])
    assert bundle["role"] == "selected"
    assert bundle["features"] == summary["selection"]["inputs"]
    assert bundle["stations"][0]["id"] == "a"
    assert bundle["evaluation_status"] == "historical_reassessment_not_independent"
    if problem == "demand":
        assert bundle["consumption_provenance"]["method"] == "causal_v2"
    assert (tmp_path / f"reports/{problem}_seleccion.csv").exists()
