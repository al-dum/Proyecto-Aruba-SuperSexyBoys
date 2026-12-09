"""Ajuste de Ridge, ablación de variables y gráfico de comparación (PDF §12.7, §13.6, §14.2)."""
import itertools

import numpy as np
import pandas as pd
import pytest

from energy_dispatch.evaluation.plots import (
    plot_correlation_heatmap,
    plot_cv_comparison,
    plot_real_vs_predicted,
)
from energy_dispatch.evaluation.redundancy import high_correlation_pairs, vif_table
from energy_dispatch.features.t15 import build_dataset, feature_columns, feature_groups
from energy_dispatch.models.t15 import NOISE_COLUMN, feature_ablation, make_ridge, tune_ridge
from tests.test_t15 import make_instants

GB_FAST = {"max_iter": 20, "max_leaf_nodes": 7, "min_samples_leaf": 20}


@pytest.mark.parametrize("problem", ["wind", "demand"])
def test_feature_groups_cover_every_feature_once(problem):
    cols = list(itertools.chain.from_iterable(feature_groups(problem).values()))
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


def test_ridge_one_hot_encodes_day_of_week():
    dev = build_dataset(make_instants(n=1500), "demand")
    model = make_ridge(feature_columns("demand")).fit(dev, dev["target"])
    columns = {name: cols for name, _, cols in model.estimator_[0].transformers_}
    assert columns["cat"] == ["day_of_week"] and "day_of_week" not in columns["num"]
    encoder = model.estimator_[0].named_transformers_["cat"][-1]
    # one-hot: una columna por día visto en entrenamiento, no un número 0-6
    assert len(encoder.categories_[0]) == dev["day_of_week"].nunique()
    assert model.predict(dev).shape == (len(dev),)


def test_vif_detects_perfect_and_no_collinearity():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500)})
    df["a_por_2"] = 2 * df["a"]          # dependencia lineal perfecta con "a"
    vif = vif_table(df, ["a", "b", "a_por_2"]).set_index("variable")
    assert np.isinf(vif.loc["a", "vif"]) and np.isinf(vif.loc["a_por_2", "vif"])
    assert vif.loc["b", "vif"] < 1.1 and vif.loc["b", "lectura"] == "aceptable"
    pairs = high_correlation_pairs(df.corr())
    assert pairs[["variable_1", "variable_2"]].values.tolist() == [["a", "a_por_2"]]


def test_new_plots_write_png(tmp_path):
    y = np.linspace(0, 10, 200)
    plot_real_vs_predicted(y, y + 0.1, "t", str(tmp_path / "d.png"))
    plot_correlation_heatmap(pd.DataFrame(np.eye(3), columns=list("abc"), index=list("abc")),
                             "t", str(tmp_path / "h.png"))
    assert (tmp_path / "d.png").stat().st_size > 0 and (tmp_path / "h.png").stat().st_size > 0
