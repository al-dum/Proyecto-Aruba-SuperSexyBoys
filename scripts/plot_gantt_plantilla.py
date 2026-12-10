"""Gantt con el estilo de la plantilla «Planificador de proyectos de Gantt» (opciones A, B y C).

Lee .project_documentation/planificacion_gantt.xlsx (o, si no existe, el CSV equivalente)
y reproduce la lógica de la plantilla:
- Duración del plan: trama clara.
- Real dentro del plan: morado (relleno = parte completada; trama = parte pendiente).
- Real fuera del plan: naranja (mismo criterio de relleno y trama).
- Periodo resaltado: el día de la última actualización.

Uso: python scripts/plot_gantt_plantilla.py {A|B|C} [salida.png]
  A  réplica fiel: columnas numéricas y cabecera de periodos (días)
  B  estilo plantilla con fechas, entregas del campus y columna de % completado
  C  estilo plantilla por semanas (S1–S18) con bandas de sprint
"""
import sys
from datetime import date, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_gantt import MILESTONES, SPRINTS, START, TODAY, XLSX, read_tasks, read_xlsx  # noqa: E402

if XLSX.exists():  # el Excel editable manda también en las entregas
    MILESTONES = read_xlsx()[1]

# Colores de la plantilla original
TITLE = "#7b5a83"
REAL = "#73577a"
REAL_LIGHT = "#b9a6bf"
OUT_PLAN = "#e39b3a"
OUT_LIGHT = "#f3cf98"
PLAN_EDGE = "#a593ad"
HIGHLIGHT = "#f8d7a3"
GRID_A, GRID_B = "#efefef", "#f9f9f9"
TEXT, MUTED = "#3d3d3d", "#7a7a7a"

N_DAYS = (date(2027, 1, 19) - START).days + 1  # 121
TODAY_P = (TODAY - START).days + 1  # 81


def period(d: date) -> int:
    return (d - START).days + 1


def segments(start, dur, plan):
    """Divide el tramo real en partes dentro y fuera del plan: [(ini, fin, dentro)]."""
    a, b = start, start + dur  # [a, b)
    if plan is None or plan[1] == 0:
        return [(a, b, False)]
    pa, pb = plan[0], plan[0] + plan[1]
    cuts = sorted({a, b, min(max(pa, a), b), min(max(pb, a), b)})
    return [(x, y, pa <= x and y <= pb) for x, y in zip(cuts, cuts[1:]) if y > x]


def draw_bars(ax, tasks, x_of, row_h=0.62):
    for i, t in enumerate(tasks):
        y = i
        plan = None if t["unplanned"] else t["plan"]
        if plan and plan[1] > 0:
            ax.add_patch(Rectangle((x_of(plan[0]), y - row_h / 2), x_of(plan[0] + plan[1]) - x_of(plan[0]),
                                   row_h, facecolor="white", edgecolor=PLAN_EDGE, hatch="//////",
                                   linewidth=0.5, zorder=2))
        rs, rd = t["real"]
        if t["pct"] == 0:
            continue
        done_end = rs + rd if t["pct"] == 100 else min(rs + round(rd * t["pct"] / 100), TODAY_P + 1)
        h = row_h * 0.62
        for a, b, inside in segments(rs, rd, plan):
            solid, light = (REAL, REAL_LIGHT) if inside else (OUT_PLAN, OUT_LIGHT)
            if a < done_end:  # parte completada
                e = min(b, done_end)
                ax.add_patch(Rectangle((x_of(a), y - h / 2), x_of(e) - x_of(a), h, facecolor=solid,
                                       linewidth=0, zorder=3))
            if b > done_end:  # parte real aún pendiente
                s = max(a, done_end)
                ax.add_patch(Rectangle((x_of(s), y - h / 2), x_of(b) - x_of(s), h, facecolor="white",
                                       edgecolor=solid, hatch="/////", linewidth=0.5, zorder=3))
        if t["name"].startswith("T12"):
            ax.text(x_of(rs + rd) + 0.8 * (x_of(2) - x_of(1)), y, "adelantada", va="center",
                    fontsize=5.6, color=MUTED, zorder=4)


def legend(fig, y, highlight="Periodo resaltado (10/12)"):
    items = [Patch(facecolor="white", edgecolor=PLAN_EDGE, hatch="//////", label="Duración del plan"),
             Patch(facecolor="white", edgecolor=REAL, hatch="/////", label="Real pendiente"),
             Patch(facecolor=REAL, label="% Completado"),
             Patch(facecolor="white", edgecolor=OUT_PLAN, hatch="/////", label="Real fuera del plan"),
             Patch(facecolor=OUT_PLAN, label="% Completado (fuera del plan)"),
             Patch(facecolor=HIGHLIGHT, label=highlight)]
    fig.legend(handles=items, ncol=6, loc="upper right", bbox_to_anchor=(0.995, y), frameon=False,
               fontsize=5.8, handlelength=1.4, columnspacing=1.0, handletextpad=0.4)


def header(fig, subtitle):
    fig.text(0.012, 0.975, "PLANIFICACIÓN DEL PROYECTO ARUBA", fontsize=13, color=TITLE,
             va="top", fontweight="light")
    fig.text(0.012, 0.925, subtitle, fontsize=6.2, color=TITLE, style="italic", va="top")


def table(ax, tasks, cols, widths, header_size=5.4):
    """Columnas de texto a la izquierda, alineadas con las filas del Gantt."""
    ax.set_xlim(0, sum(widths))
    ax.set_ylim(len(tasks) - 0.5, -1.6)
    ax.axis("off")
    x = 0
    for (title, getter, align), w in zip(cols, widths):
        tx = x + (0.02 if align == "left" else w / 2)
        ax.text(tx, -1.05, title, fontsize=header_size, color=TEXT, ha=align if align == "left" else "center",
                va="center", fontweight="bold" if title == "ACTIVIDAD" else "normal")
        for i, t in enumerate(tasks):
            ax.text(tx, i, getter(t), fontsize=6.0 if align == "left" else 5.8, color=TEXT,
                    ha=align if align == "left" else "center", va="center")
        x += w
    ax.plot([0, sum(widths)], [-0.62, -0.62], color=REAL, lw=0.8)


def option_a(tasks, out):
    fig = plt.figure(figsize=(12.0, 4.9), dpi=200)
    header(fig, "Este gráfico describe el plan de trabajo del Gemelo Digital de Aruba "
                "(un periodo = un día; periodo 1 = 21/09/2026)")
    legend(fig, 0.975)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 2.6], left=0.01, right=0.995, top=0.86,
                          bottom=0.04, wspace=0.0)
    tab, ax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    cols = [("ACTIVIDAD", lambda t: t["name"], "left"),
            ("INICIO\nDEL PLAN", lambda t: "" if t["unplanned"] else str(t["plan"][0]), "center"),
            ("DURACIÓN\nDEL PLAN", lambda t: "" if t["unplanned"] else str(t["plan"][1]), "center"),
            ("INICIO\nREAL", lambda t: str(t["real"][0]), "center"),
            ("DURACIÓN\nREAL", lambda t: str(t["real"][1]), "center"),
            ("PORCENTAJE\nCOMPLETADO", lambda t: f"{t['pct']}%", "center")]
    table(tab, tasks, cols, [4.6, 0.78, 0.84, 0.7, 0.8, 1.05], header_size=4.9)
    x_of = float
    for p in range(1, N_DAYS + 1):
        ax.add_patch(Rectangle((p, -0.5), 1, len(tasks), color=GRID_A if p % 2 else GRID_B, lw=0, zorder=0))
        if p % 5 == 0 or p == 1:
            ax.text(p + 0.5, -1.05, str(p), fontsize=4.3, ha="center", va="center", color=TEXT)
    ax.add_patch(Rectangle((TODAY_P, -1.45), 1, len(tasks) + 0.95, color=HIGHLIGHT, lw=0, zorder=1))
    ax.text(1, -1.5, "PERIODOS", fontsize=5.0, color=TEXT, va="bottom")
    draw_bars(ax, tasks, x_of)
    ax.set_xlim(1, N_DAYS + 1)
    ax.set_ylim(len(tasks) - 0.5, -1.6)
    ax.axis("off")
    fig.savefig(out)


def option_b(tasks, out, weekly=False):
    fig = plt.figure(figsize=(7.4, 5.3), dpi=220)
    header(fig, "Plan de trabajo del Gemelo Digital de Aruba: plan, ejecución real y entregas del "
                "campus" + (" (semanas del curso)" if weekly else ""))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 2.6], left=0.01, right=0.99, top=0.865,
                          bottom=0.13, wspace=0.0)
    tab, ax = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    cols = [("ACTIVIDAD", lambda t: t["name"], "left"),
            ("% COMPL.", lambda t: f"{t['pct']}%", "center")]
    table(tab, tasks, cols, [3.55, 0.62])
    x_of = float
    n = len(tasks)
    if weekly:
        for k in range(18):
            a = 1 + 7 * k
            ax.add_patch(Rectangle((a, -0.5), 7, n, color=GRID_A if k % 2 else GRID_B, lw=0, zorder=0))
            ax.text(a + 3.5, -1.05, f"S{k + 1}", fontsize=5.4, ha="center", va="center", color=TEXT)
        for label, s, e in SPRINTS:
            ps, pe = period(s), period(e) + 1
            ax.plot([ps + 0.3, pe - 0.3], [-1.45, -1.45], color=TITLE, lw=1.2)
            ax.text((ps + pe) / 2, -1.62, label, fontsize=5.8, color=TITLE, ha="center", va="bottom")
        week = (TODAY_P - 1) // 7
        ax.add_patch(Rectangle((1 + 7 * week, -1.3), 7, n + 0.8, color=HIGHLIGHT, alpha=0.55, lw=0, zorder=1))
    else:
        for k in range(N_DAYS):
            p = k + 1
            d = START + timedelta(days=k)
            ax.add_patch(Rectangle((p, -0.5), 1, n, color=GRID_A if (k // 7) % 2 else GRID_B, lw=0, zorder=0))
            if d.weekday() == 0 and k % 14 == 0:
                ax.text(p, -1.05, d.strftime("%d/%m"), fontsize=5.2, ha="left", va="center", color=TEXT)
        ax.add_patch(Rectangle((TODAY_P, -1.3), 1, n + 0.8, color=HIGHLIGHT, lw=0, zorder=1))
    for d, label in MILESTONES:
        p = period(d) + 1
        ax.plot([p, p], [-0.5, n - 0.5], color="#9a9a9a", lw=0.5, ls=(0, (2, 2)), zorder=1)
        ax.text(p, n - 0.35, label, fontsize=5.2, rotation=90, ha="center", va="top", color=TEXT)
    draw_bars(ax, tasks, x_of)
    ax.set_xlim(1, 7 * 18 + 1 if weekly else N_DAYS + 1)
    ax.set_ylim(n + 1.4, -1.9)
    ax.axis("off")
    tab.set_ylim(n + 1.4, -1.9)
    legend(fig, 0.085, "Semana actual (S12)" if weekly else "Periodo resaltado (10/12)")
    fig.text(0.012, 0.012, "Entregas: A1 repositorio (21/09) · A2 anteproyecto (27/09) · A3 lag features "
             "(15/10) · A4·A5 ETL y entrega parcial, 40 % (08/11) · CP checkpoint (16/11)\nA6 modelado "
             "y segunda entrega, 80 % (13/12) · CP checkpoint del modelo (16/12) · A7 entrega final "
             "(12/01) · Demo presentación (19/01)", fontsize=5.0, color=MUTED, linespacing=1.4)
    fig.savefig(out)


if __name__ == "__main__":
    opt = sys.argv[1].upper()
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(f"reports/figures/gantt_opcion_{opt}.png")
    tasks = read_tasks()
    {"A": lambda: option_a(tasks, out), "B": lambda: option_b(tasks, out),
     "C": lambda: option_b(tasks, out, weekly=True)}[opt]()
    print(out)
