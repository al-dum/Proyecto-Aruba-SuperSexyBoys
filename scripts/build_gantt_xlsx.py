"""Crea .project_documentation/planificacion_gantt.xlsx: el Gantt editable con el estilo C.

Datos iniciales: .project_documentation/planificacion_gantt.csv (un periodo por día, periodo 1 =
21/09/2026). El libro resultante NO depende del CSV: se edita directamente en Excel/LibreOffice y
las barras se recalculan con formato condicional.

- Hoja «Planificador»: columnas A–F editables (texto azul); G–H calculadas; I auxiliar (oculta);
  cuadrícula diaria desde la columna J, agrupada en semanas (S1–S18) y sprints.
- Hoja «Entregas»: código, entrega y fecha; se marcan en la cuadrícula.

Uso: python scripts/build_gantt_xlsx.py
"""
import csv
from datetime import date, timedelta
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.styles.differential import DifferentialStyle
from openpyxl.formatting.rule import Rule
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / ".project_documentation/planificacion_gantt.csv"
OUT = ROOT / ".project_documentation/planificacion_gantt.xlsx"

START = date(2026, 9, 21)
STATUS = date(2026, 12, 10)
N_WEEKS = 18
N_DAYS = 7 * N_WEEKS  # 126: semanas completas hasta el 24/01/2027
SPRINTS = [("Sprint 1", date(2026, 9, 21), date(2026, 11, 8)),
           ("Sprint 2", date(2026, 11, 9), date(2026, 12, 13)),
           ("Sprint 3", date(2026, 12, 14), date(2027, 1, 24))]
ENTREGAS = [("A1", "Repositorio del grupo", date(2026, 9, 21)),
            ("A2", "Anteproyecto y plan de trabajo", date(2026, 9, 27)),
            ("A3", "Ejercicio de lag features", date(2026, 10, 15)),
            ("A4·A5", "ETL y dataset; entrega parcial (memoria al 40 %)", date(2026, 11, 8)),
            ("CP", "Checkpoint", date(2026, 11, 16)),
            ("A6", "Modelado y segunda entrega (memoria al 80 %)", date(2026, 12, 13)),
            ("CP", "Checkpoint del modelo", date(2026, 12, 16)),
            ("A7", "Entrega final (documento + aplicación)", date(2027, 1, 12)),
            ("Demo", "Presentación y demostración", date(2027, 1, 19))]

# Estilo C (colores de la plantilla original)
TITLE, REAL, REAL_LIGHT = "7B5A83", "73577A", "B9A6BF"
OUT_PLAN, PLAN_EDGE, HIGHLIGHT = "E39B3A", "A593AD", "F8D7A3"
WEEK_ALT, TEXT, MUTED, INPUT = "F0F0F0", "3D3D3D", "7A7A7A", "0000FF"
FONT = "Arial"

FIRST_ROW, DAY_COL = 10, 10  # primera tarea en la fila 10; primer día en la columna J


def f(size=9, bold=False, color=TEXT, italic=False):
    return Font(name=FONT, size=size, bold=bold, color=color, italic=italic)


def solid(color):
    return PatternFill("solid", start_color=color, end_color=color)


def hatch(color):
    return PatternFill("lightUp", fgColor=color, bgColor="FFFFFF")


def read_csv_tasks():
    with open(CSV, encoding="latin-1", newline="") as fh:
        rows = list(csv.reader(fh))
    out = []
    for r in rows[4:]:
        if not r or not r[0].strip():
            continue
        unplanned = "(no planificada)" in r[0]
        name = r[0].replace(" (no planificada)", "").replace(" - ", " ", 1)
        to_d = lambda p: START + timedelta(days=int(p) - 1)  # noqa: E731
        out.append({"name": name, "plan_start": None if unplanned else to_d(r[1]),
                    "plan_dur": None if unplanned else int(r[2]),
                    "real_start": to_d(r[3]), "real_dur": int(r[4]),
                    "pct": int(r[5].rstrip("%")) / 100, "unplanned": unplanned})
    return out


def main():
    tasks = read_csv_tasks()
    wb = Workbook()
    ws = wb.active
    ws.title = "Planificador"
    ent = wb.create_sheet("Entregas")
    last_row = FIRST_ROW + len(tasks) - 1
    last_col = DAY_COL + N_DAYS - 1
    L = get_column_letter

    # ---------------------------------------------------------------- Entregas
    ent.append(["Código", "Entrega", "Fecha"])
    for c in ent[1]:
        c.font = f(9, bold=True)
        c.border = Border(bottom=Side("thin", color=REAL))
    for code, name, d in ENTREGAS:
        ent.append([code, name, d])
    for row in ent.iter_rows(min_row=2, max_row=ent.max_row):
        for c in row:
            c.font = f(9, color=INPUT)
        row[2].number_format = "dd/mm/yyyy"
    ent.column_dimensions["A"].width = 9
    ent.column_dimensions["B"].width = 48
    ent.column_dimensions["C"].width = 12
    ent["E1"] = "Edita o añade entregas en las filas 2–20: se marcan en el Planificador " \
                "(código en la fila 9 y línea discontinua en su día)."
    ent["E1"].font = f(8, italic=True, color=MUTED)
    ent_codes, ent_dates = "Entregas!$A$2:$A$20", "Entregas!$C$2:$C$20"

    # ---------------------------------------------------------------- Cabecera
    ws["A1"] = "PLANIFICACIÓN DEL PROYECTO ARUBA"
    ws["A1"].font = Font(name=FONT, size=20, color=TITLE)
    ws["A2"] = ("Plan de trabajo del Gemelo Digital de Aruba: plan, ejecución real y entregas "
                "del campus (semanas del curso)")
    ws["A2"].font = f(9, italic=True, color=TITLE)
    ws["A3"] = "Inicio del proyecto:"
    ws["B3"] = START
    ws["C3"] = "Fecha de estado:"
    ws["D3"] = STATUS
    for c in ("A3", "C3"):
        ws[c].font = f(9, bold=True)
        ws[c].alignment = Alignment(horizontal="right")
    for c in ("B3", "D3"):
        ws[c].font = f(9, color=INPUT)
        ws[c].number_format = "dd/mm/yyyy"
    ws["A5"] = ("Cómo editar: cambia solo el texto azul (columnas A–F, B3, D3 y la hoja Entregas). "
                "Fechas en dd/mm/aaaa, duraciones en días naturales y % entre 0 y 100. Una actividad "
                "no planificada deja vacíos inicio y duración del plan. Las barras se recalculan solas.")
    ws["A5"].font = f(8, italic=True, color=MUTED)

    # Leyenda (fila 4, sobre la cuadrícula)
    legend = [(hatch(PLAN_EDGE), "Duración del plan"), (hatch(REAL), "Real pendiente"),
              (solid(REAL), "% Completado"), (hatch(OUT_PLAN), "Real fuera del plan"),
              (solid(OUT_PLAN), "% Completado (fuera del plan)"), (solid(HIGHLIGHT), "Fecha de estado")]
    col = DAY_COL
    for fill, label in legend:
        for k in range(2):
            ws.cell(4, col + k).fill = fill
        ws.cell(4, col + 3, label).font = f(8)
        col += 3 + max(10, len(label) // 2 + 4)

    # ---------------------------------------------------------------- Tabla
    headers = ["ACTIVIDAD", "INICIO\nDEL PLAN", "DURACIÓN\nDEL PLAN (días)", "INICIO\nREAL",
               "DURACIÓN\nREAL (días)", "%\nCOMPLETADO", "FIN\nDEL PLAN", "FIN\nREAL",
               "fin completado (aux.)"]
    for k, h in enumerate(headers, start=1):
        c = ws.cell(8, k, h)
        c.font = f(8, bold=(k == 1))
        c.alignment = Alignment(horizontal="left" if k == 1 else "center", vertical="bottom",
                                wrap_text=True)
        c.border = Border(bottom=Side("medium", color=REAL))
    ws.cell(9, 1, "Entregas").font = f(8, italic=True, color=MUTED)

    for i, t in enumerate(tasks):
        r = FIRST_ROW + i
        vals = [t["name"], t["plan_start"], t["plan_dur"], t["real_start"], t["real_dur"], t["pct"]]
        for k, v in enumerate(vals, start=1):
            c = ws.cell(r, k, v)
            c.font = f(9, color=INPUT)
            c.alignment = Alignment(horizontal="left" if k == 1 else "center", vertical="center")
        ws.cell(r, 2).number_format = ws.cell(r, 4).number_format = "dd/mm/yy"
        ws.cell(r, 6).number_format = "0%"
        ws.cell(r, 7, f'=IF(OR($B{r}="",$C{r}=""),"",$B{r}+$C{r}-1)')
        ws.cell(r, 8, f'=IF(OR($D{r}="",$E{r}=""),"",$D{r}+$E{r}-1)')
        # Fin (exclusivo) de la parte completada: hasta el final si 100 %; si no, sin pasar
        # de la fecha de estado.
        ws.cell(r, 9, f'=IF(OR($D{r}="",$E{r}="",$F{r}=""),"",IF($F{r}>=1,$D{r}+$E{r},'
                      f'MIN($D{r}+ROUND($E{r}*$F{r},0),$D$3+1)))')
        for k in (7, 8, 9):
            ws.cell(r, k).number_format = "dd/mm/yy"
            ws.cell(r, k).font = f(9)
            ws.cell(r, k).alignment = Alignment(horizontal="center", vertical="center")
        ws.row_dimensions[r].height = 15

    # ---------------------------------------------------------------- Cuadrícula de días
    thin = Side("thin", color="D9D9D9")
    for d in range(N_DAYS):
        c = DAY_COL + d
        cl = L(c)
        ws.column_dimensions[cl].width = 1.9
        day = ws.cell(8, c, "=$B$3" if d == 0 else f"={L(c - 1)}8+1")
        day.number_format = "d"
        day.font = f(6, color=MUTED)
        day.alignment = Alignment(horizontal="center", vertical="bottom")
        day.border = Border(bottom=Side("medium", color=REAL))
        code = ws.cell(9, c, f'=IFERROR(INDEX({ent_codes},MATCH({cl}$8,{ent_dates},0)),"")')
        code.font = f(7, color=TEXT)
        code.alignment = Alignment(text_rotation=90, horizontal="center", vertical="bottom")
    ws.row_dimensions[9].height = 34
    ws.row_dimensions[8].height = 30
    # Semanas (fila 7): S1–S18, una celda combinada por semana
    for w in range(N_WEEKS):
        a, b = DAY_COL + 7 * w, DAY_COL + 7 * w + 6
        ws.merge_cells(start_row=7, start_column=a, end_row=7, end_column=b)
        c = ws.cell(7, a, f'="S"&(INT(({L(a)}8-$B$3)/7)+1)')
        c.font = f(8)
        c.alignment = Alignment(horizontal="center")
    # Sprints (fila 6)
    for label, s, e in SPRINTS:
        a = DAY_COL + (s - START).days
        b = min(DAY_COL + (e - START).days, last_col)
        ws.merge_cells(start_row=6, start_column=a, end_row=6, end_column=b)
        c = ws.cell(6, a, label)
        c.font = f(9, bold=True, color=TITLE)
        c.alignment = Alignment(horizontal="center")
        for k in range(a, b + 1):
            ws.cell(6, k).border = Border(bottom=Side("medium", color=TITLE),
                                          left=Side("thin", color="FFFFFF") if k == a else None)

    # ---------------------------------------------------------------- Formato condicional
    grid = f"{L(DAY_COL)}{FIRST_ROW}:{L(last_col)}{last_row}"
    X, r0 = f"{L(DAY_COL)}$8", FIRST_ROW
    in_plan = f"$C{r0}<>\"\",$C{r0}>0,{X}>=$B{r0},{X}<$B{r0}+$C{r0}"
    in_real = f"$F{r0}>0,$E{r0}<>\"\",{X}>=$D{r0},{X}<$D{r0}+$E{r0}"
    done = f"{X}<$I{r0}"

    def add(rng, formula, fill=None, border=None, stop=True):
        dxf = DifferentialStyle(fill=fill, border=border)
        rule = Rule(type="expression", dxf=dxf, formula=[formula], stopIfTrue=stop)
        ws.conditional_formatting.add(rng, rule)

    dashed = Border(right=Side("dashed", color="8A8A8A"))
    milestone = f"COUNTIF({ent_dates},{X})>0"
    # Reglas de la cuadrícula, en orden de prioridad. LibreOffice no combina formatos de rangos
    # solapados, así que cada regla lleva su variante «con línea de entrega» en el mismo rango.
    rules = [(f"AND({in_real},{done},{in_plan})", solid(REAL)),
             (f"AND({in_real},{done})", solid(OUT_PLAN)),
             (f"AND({in_real},{in_plan})", hatch(REAL)),
             (f"AND({in_real})", hatch(OUT_PLAN)),
             (f"AND({in_plan})", hatch(PLAN_EDGE)),
             (f"{X}=$D$3", solid(HIGHLIGHT)),
             (f"MOD(INT(({X}-$B$3)/7),2)=1", solid(WEEK_ALT))]
    for cond, fill in rules:
        add(grid, f"AND({milestone},{cond})", fill, dashed)
        add(grid, cond, fill)
    add(grid, milestone, border=dashed)
    # Cabecera: fecha de estado (fila 7) y líneas de entrega (filas 8–9).
    add(f"{L(DAY_COL)}7:{L(last_col)}7", f"{L(DAY_COL)}$8=$D$3", solid(HIGHLIGHT))
    add(f"{L(DAY_COL)}8:{L(last_col)}9", f"COUNTIF({ent_dates},{L(DAY_COL)}$8)>0", border=dashed)

    # ---------------------------------------------------------------- Validación y formato
    dv_pct = DataValidation(type="decimal", operator="between", formula1="0", formula2="1",
                            showErrorMessage=True, error="Introduce un porcentaje entre 0 % y 100 %.")
    dv_dur = DataValidation(type="whole", operator="greaterThanOrEqual", formula1="0",
                            allow_blank=True, showErrorMessage=True,
                            error="La duración son días naturales (0 o más).")
    ws.add_data_validation(dv_pct)
    ws.add_data_validation(dv_dur)
    dv_pct.add(f"F{FIRST_ROW}:F{last_row + 30}")
    dv_dur.add(f"C{FIRST_ROW}:C{last_row + 30}")
    dv_dur.add(f"E{FIRST_ROW}:E{last_row + 30}")

    ws.column_dimensions["A"].width = 46
    for cl, wd in zip("BCDEFGH", (10, 16, 10, 11, 11, 10, 10)):
        ws.column_dimensions[cl].width = wd
    ws.column_dimensions["I"].hidden = True
    for r in range(FIRST_ROW, last_row + 1):
        for c in range(1, 9):
            ws.cell(r, c).border = Border(bottom=thin)
    ws.freeze_panes = ws.cell(FIRST_ROW, DAY_COL)
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 90
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 1
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.print_area = f"A1:{L(last_col)}{last_row}"
    wb.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
