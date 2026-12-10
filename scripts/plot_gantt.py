"""Diagrama de Gantt de la memoria (Figura 1) a partir de .project_documentation/planificacion_gantt.csv.

El CSV sigue la plantilla «Planificador de proyectos de Gantt»: un periodo por día, con el
periodo 1 = 21/09/2026. Para cada tarea se dibuja la duración planificada (trama) y la real
(relleno); las actividades no planificadas solo tienen duración real. Las líneas verticales
marcan las entregas del campus virtual y el día de la última actualización.

Uso: python scripts/plot_gantt.py [salida.png]
"""
import csv
import sys
from datetime import date, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / ".project_documentation/planificacion_gantt.csv"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports/figures/gantt_planificacion.png"
START = date(2026, 9, 21)  # periodo 1
TODAY = date(2026, 12, 10)

REAL, OFF_PLAN, PLAN = "#7a49b8", "#c46200", "#9d7fd8"  # validados (dataviz, modo claro)
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

# Entregas del campus virtual (fecha de entrega a las 23:59).
MILESTONES = [
    (date(2026, 9, 21), "A1"), (date(2026, 9, 27), "A2"), (date(2026, 10, 15), "A3"),
    (date(2026, 11, 8), "A4·A5"), (date(2026, 11, 16), "CP"), (date(2026, 12, 13), "A6"),
    (date(2026, 12, 16), "CP"), (date(2027, 1, 12), "A7"), (date(2027, 1, 19), "Demo"),
]
SPRINTS = [("Sprint 1", date(2026, 9, 21), date(2026, 11, 8)),
           ("Sprint 2", date(2026, 11, 9), date(2026, 12, 13)),
           ("Sprint 3", date(2026, 12, 14), date(2027, 1, 19))]


def to_date(period: int) -> date:
    return START + timedelta(days=period - 1)


XLSX = ROOT / ".project_documentation/planificacion_gantt.xlsx"


def read_xlsx():
    """Tareas y entregas del Excel editable (fuente principal si existe)."""
    from openpyxl import load_workbook
    wb = load_workbook(XLSX, data_only=False)
    ws = wb["Planificador"]
    start = ws["B3"].value.date()
    period = lambda v: (v.date() - start).days + 1  # noqa: E731
    tasks = []
    for r in range(10, ws.max_row + 1):
        name, ps, pd_, rs, rd, pct = (ws.cell(r, c).value for c in range(1, 7))
        if not name or rs is None:
            continue
        unplanned = ps is None or not pd_
        tasks.append({"name": str(name), "unplanned": unplanned,
                      "plan": (0, 0) if unplanned else (period(ps), int(pd_)),
                      "real": (period(rs), int(rd)), "pct": round(100 * float(pct or 0))})
    milestones = [(row[2].value.date(), str(row[0].value))
                  for row in wb["Entregas"].iter_rows(min_row=2) if row[0].value and row[2].value]
    return tasks, milestones


def read_tasks():
    if XLSX.exists():
        return read_xlsx()[0]
    with open(CSV, encoding="latin-1", newline="") as f:
        rows = list(csv.reader(f))
    tasks = []
    for r in rows[4:]:
        if not r or not r[0].strip():
            continue
        tasks.append({"name": r[0].replace(" - ", " ").replace(" (no planificada)", ""),
                      "unplanned": "(no planificada)" in r[0],
                      "plan": (int(r[1]), int(r[2])), "real": (int(r[3]), int(r[4])),
                      "pct": int(r[5].rstrip("%"))})
    return tasks


def main():
    tasks = read_tasks()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.2})
    fig, ax = plt.subplots(figsize=(6.6, 5.2), dpi=220)
    end = date(2027, 1, 22)
    for label, a, b in SPRINTS:
        k = SPRINTS.index((label, a, b))
        ax.axvspan(a, b + timedelta(days=1), color="#f4f1f8" if k % 2 == 0 else "#ffffff", zorder=0)
        ax.text(a + (b - a) / 2, -1.55, label, ha="center", va="center", color=MUTED, fontsize=7)

    h = 0.36
    for i, t in enumerate(tasks):
        y = i
        if not t["unplanned"] and t["plan"][1] > 0:
            ps, pdur = t["plan"]
            ax.barh(y - h / 2 - 0.02, timedelta(days=pdur), left=to_date(ps), height=h,
                    color=PLAN, alpha=0.22, edgecolor=PLAN, hatch="////", linewidth=0.6, zorder=2)
        rs, rdur = t["real"]
        color = OFF_PLAN if t["unplanned"] else REAL
        if t["pct"] > 0:
            # En curso: lo completado llega hasta la fecha del estado, no más allá.
            done = rdur if t["pct"] == 100 else (TODAY - to_date(rs)).days + 1
            ax.barh(y + h / 2 + 0.02, timedelta(days=done), left=to_date(rs), height=h,
                    color=color, linewidth=0, zorder=3)
            if t["pct"] < 100:  # parte real aún pendiente
                ax.barh(y + h / 2 + 0.02, timedelta(days=rdur - done),
                        left=to_date(rs) + timedelta(days=done), height=h, color="white",
                        edgecolor=color, linewidth=0.7, zorder=3)
        if t["name"].startswith("T12"):
            ax.annotate("adelantada", (to_date(rs) + timedelta(days=1), y + h / 2 + 0.02),
                        xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=6.3, color=MUTED)

    for d, label in MILESTONES:
        ax.axvline(d + timedelta(days=1), color="#8a8a8a", lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.text(d + timedelta(days=1), len(tasks) - 0.2, label, rotation=90, ha="center",
                va="top", fontsize=6.2, color=TEXT)
    ax.axvline(TODAY + timedelta(days=1), color="#c0392b", lw=1.0, zorder=4)
    ax.text(TODAY + timedelta(days=1), -0.95, "10/12", color="#c0392b", fontsize=6.3,
            ha="center", va="center")

    ax.set_yticks(range(len(tasks)), [t["name"] for t in tasks], fontsize=6.6, color=TEXT)
    ax.set_ylim(len(tasks) + 1.45, -2.0)
    ax.set_xlim(START, end)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.tick_params(axis="x", labelsize=6.6, colors=MUTED, length=2)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.set_title("Planificación del proyecto Aruba: plan, ejecución real y entregas",
                 fontsize=8.5, color=TEXT, loc="left", pad=4)

    handles = [Patch(facecolor=PLAN, alpha=0.35, edgecolor=PLAN, hatch="////", label="Plan"),
               Patch(facecolor=REAL, label="Real (completado)"),
               Patch(facecolor="white", edgecolor=REAL, label="Real (pendiente)"),
               Patch(facecolor=OFF_PLAN, label="No planificada"),
               Line2D([0], [0], color="#8a8a8a", lw=0.8, ls=(0, (2, 2)), label="Entrega del campus"),
               Line2D([0], [0], color="#c0392b", lw=1.0, label="Estado a 10/12")]
    ax.legend(handles=handles, ncol=3, fontsize=6.4, frameon=False, loc="upper center",
              bbox_to_anchor=(0.42, -0.045), handlelength=1.6, columnspacing=1.2)
    fig.text(0.01, 0.006, "A1 repositorio (21/09) · A2 anteproyecto (27/09) · A3 lag features (15/10) · "
             "A4·A5 ETL y entrega parcial, 40 % (08/11) · CP checkpoint (16/11)\nA6 modelado y segunda "
             "entrega, 80 % (13/12) · CP checkpoint del modelo (16/12) · A7 entrega final (12/01) · "
             "Demo presentación (19/01)", fontsize=5.8, color=MUTED, linespacing=1.4)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220)
    print(OUT)


if __name__ == "__main__":
    main()
