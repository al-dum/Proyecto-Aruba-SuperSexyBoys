import numpy as np
import pandas as pd
import pytest

from energy_dispatch.features.t15 import ANCHOR
from energy_dispatch.models.selection import select_configuration, selected_model
from energy_dispatch.models.t15 import regression_metrics

GROUPS = {"historia_senal": [ANCHOR, "lag_5min"], "calendario": ["day_of_week"]}


def tables():
    comparison = pd.DataFrame(
        {"mae_kw_mean": [110., 102., 100.], "mae_kw_std": [3., 2., 2.]},
        index=["persistencia", "ridge", "gradient_boosting"])
    ablation = pd.DataFrame(
        {"mae_kw_mean": [100., 100.5, 120., 1.], "mae_kw_std": [2., 2., 2., 0.]},
        index=["todas", "sin_calendario", "sin_historia_senal", "todas_mas_ruido"])
    return comparison, ablation


def test_selection_prefers_fewer_inputs_within_predeclared_tolerance():
    decision, candidates = select_configuration(*tables(), GROUPS)
    assert decision["variant"] == "sin_calendario"
    assert decision["features"] == [ANCHOR, "lag_5min"]
    assert "todas_mas_ruido" not in candidates.index
    assert candidates.loc[candidates["selected"]].index.to_list() == [decision["candidate"]]
    assert decision["selection_data"] == "development_only"


def test_selection_can_choose_ridge_or_baseline_not_only_boosting():
    comparison, ablation = tables()
    comparison.loc["ridge", "mae_kw_mean"] = 100.5
    decision, _ = select_configuration(comparison, ablation, GROUPS)
    assert decision["algorithm"] == "ridge"
    comparison.loc["persistencia", "mae_kw_mean"] = 100.9
    decision, _ = select_configuration(comparison, ablation, GROUPS)
    assert decision["algorithm"] == "persistencia"
    assert selected_model(decision, {}, 1).column == ANCHOR


def test_without_history_still_exports_anchor_required_by_delta_regressor():
    comparison, ablation = tables()
    ablation.loc["sin_historia_senal", "mae_kw_mean"] = 80.
    decision, _ = select_configuration(comparison, ablation, GROUPS)
    assert ANCHOR not in decision["features"] and ANCHOR in decision["inputs"]


@pytest.mark.parametrize("problem", ["wind", "demand"])
def test_empty_threshold_segments_return_missing_metrics(problem):
    result = regression_metrics([], [], problem)
    assert all(np.isnan(v) for v in result.values())
