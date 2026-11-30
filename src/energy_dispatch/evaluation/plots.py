"""Gráficos de evaluación (EntrenamientoML.pdf, §13.6)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  pylint: disable=wrong-import-position
import pandas as pd  # noqa: E402  pylint: disable=wrong-import-position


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
