"""Gráficos de evaluación (EntrenamientoML.pdf, §13.6)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position
import numpy as np  # pylint: disable=wrong-import-position
import pandas as pd  # pylint: disable=wrong-import-position


def plot_cv_comparison(summary: pd.DataFrame, title: str, path: str,
                       metric: str = "mae_kw", highlight: str | None = None,
                       log_scale: bool = False) -> str:
    """Gráfico 3 del PDF: media de validación cruzada por modelo con su desviación entre folds.

    `summary` es la salida de `summarize_cv` (o de `feature_ablation`): una fila por modelo
    con las columnas `<metric>_mean` y `<metric>_std`. Las barras van de mejor (arriba) a peor.
    `log_scale` ayuda cuando los baselines triviales tienen errores mucho mayores.
    """
    data = summary.sort_values(f"{metric}_mean", ascending=False)
    colors = ["tab:orange" if name == highlight else "tab:blue" for name in data.index]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(data) + 1.5))
    ax.barh(data.index, data[f"{metric}_mean"], xerr=data[f"{metric}_std"],
            color=colors, alpha=0.85, capsize=4)
    for y, (mean, std) in enumerate(zip(data[f"{metric}_mean"], data[f"{metric}_std"])):
        ax.text(mean + std, y, f"  {mean:,.1f}", va="center", fontsize=8)
    if log_scale:
        ax.set_xscale("log")
    ax.set(title=title, xlabel=f"{metric} (media ± desviación entre folds)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_real_vs_predicted(y_true, y_pred, title: str, path: str, unit: str = "kW",
                           reference_label: str = "real") -> str:
    """Gráfico 1 del PDF: valores reales frente a predichos, con la diagonal y = ŷ.

    Con decenas de miles de puntos un scatter normal se satura, así que se usa `hexbin`
    (cada hexágono cuenta observaciones, en escala logarítmica).
    """
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    lo, hi = float(min(y_true.min(), y_pred.min())), float(max(y_true.max(), y_pred.max()))
    fig, ax = plt.subplots(figsize=(6, 6))
    hb = ax.hexbin(y_true, y_pred, gridsize=60, bins="log", mincnt=1, cmap="viridis")
    ax.plot([lo, hi], [lo, hi], color="black", lw=1, ls="--", label="y = ŷ")
    fig.colorbar(hb, ax=ax, label="observaciones (log)")
    ax.set(title=title, xlabel=f"{reference_label} ({unit})", ylabel=f"predicho ({unit})",
           xlim=(lo, hi), ylim=(lo, hi))
    ax.set_aspect("equal")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_correlation_heatmap(corr: pd.DataFrame, title: str, path: str) -> str:
    """Matriz de correlación entre variables (PDF §6.4 y §7.4), de -1 (azul) a 1 (rojo)."""
    n = len(corr)
    fig, ax = plt.subplots(figsize=(0.32 * n + 3, 0.32 * n + 2))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(n), corr.index, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8, label="r")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
