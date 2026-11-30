"""Ajuste de Ridge, ablación de variables y gráfico de comparación (PDF §12.7, §13.6, §14.2)."""
import pandas as pd
import pytest

from energy_dispatch.evaluation.plots import plot_cv_comparison
from energy_dispatch.features.t15 import build_dataset, feature_columns, feature_groups
from energy_dispatch.models.t15 import NOISE_COLUMN, feature_ablation, tune_ridge
from tests.test_t15 import make_instants

GB_FAST = {"max_iter": 20, "max_leaf_nodes": 7, "min_samples_leaf": 20}


@pytest.mark.parametrize("problem", ["wind", "demand"])
def test_feature_groups_cover_every_feature_once(problem):
    cols = sum(feature_groups(problem).values(), [])
    assert sorted(cols) == sorted(feature_columns(problem))
    assert len(cols) == len(set(cols))


def test_tune_ridge_returns_one_row_per_alpha_sorted_by_mae():
    dev = build_dataset(make_instants(n=1500), "wind")
    result = tune_ridge(dev, "wind", feature_columns("wind"), n_splits=3, alphas=[0.1, 10.0])
    assert sorted(result["alpha"]) == [0.1, 10.0]
    assert result["mae_kw_mean"].is_monotonic_increasing


def test_ablation_has_all_variants_and_relative_delta():
    dev = build_dataset(make_instants(n=1500), "demand")
    groups = feature_groups("demand")
    result = feature_ablation(dev, "demand", groups, GB_FAST, n_splits=3)
    expected = {"todas", "solo_historia_senal", "todas_mas_ruido",
                *(f"sin_{g}" for g in groups)}
    assert set(result.index) == expected
    assert result.loc["todas", "delta_mae_kw"] == 0
    assert result.loc["todas_mas_ruido", "n_variables"] == len(feature_columns("demand")) + 1
    assert NOISE_COLUMN not in dev.columns  # la columna de ruido no se cuela en los datos


def test_plot_cv_comparison_writes_png(tmp_path):
    summary = pd.DataFrame({"mae_kw_mean": [1.0, 3.0], "mae_kw_std": [0.1, 0.2]},
                           index=["a", "b"])
    path = plot_cv_comparison(summary, "prueba", str(tmp_path / "c.png"), highlight="a")
    assert (tmp_path / "c.png").stat().st_size > 0 and path.endswith("c.png")
