"""Build a Calc workbook with live formulas and a native chart, reopen it and compare every result with the numbers it was given.

Runs in a Python that has LibreOffice's UNO bindings; on Windows that is LibreOffice's own python.exe. Needs only the standard library.
The order comes as a JSON file, so nothing in it is ever part of a command.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

try:
    from modules.tethys.office import calc_job
except ImportError:                                       # started as a file by LibreOffice's Python
    import calc_job

_COLOURS = (0x257DE0, 0xF47230, 0x00B894, 0xF2A600, 0xEE7FAC, 0x008A17, 0x6A4CE2, 0xEC4647)
_NAMES = ("Summary", "Data", "Exclusions", "Provenance")


def _letter(n: int) -> str:
    """A column's letters.

    Args:
        n (int): The column, counted from 0.

    Returns:
        str: Such as ``AB``.
    """
    out = ""
    n += 1
    while n:
        n, r = divmod(n - 1, 26)
        out = chr(65 + r) + out
    return out


def _fill(sheet, top: int, rows: list) -> None:
    """Write a block of text and numbers at once. Text stays text, also when it looks like a formula.

    Args:
        sheet (Any): The sheet.
        top (int): The first row, counted from 0.
        rows (list): Equally long rows.
    """
    if rows:
        sheet.getCellRangeByPosition(0, top, len(rows[0]) - 1, top + len(rows) - 1).setDataArray(tuple(tuple(r) for r in rows))


def _head(sheet, columns: int, row: int = 0) -> None:
    """Make a row look like a header.

    Args:
        sheet (Any): The sheet.
        columns (int): How many cells.
        row (int): Which row, counted from 0. Defaults to ``0``.
    """
    cells = sheet.getCellRangeByPosition(0, row, columns - 1, row)
    cells.CharWeight = 150.0
    cells.CellBackColor = 0xE3EAF0
    cells.IsTextWrapped = True


def fill(doc, order: dict) -> None:
    """Write the sheets, the formulas and the chart.

    Args:
        doc (Any): A new workbook.
        order (dict): ``records``, ``setups``, ``tilts``, ``groups`` and ``provenance``.
    """
    import uno  # pyright: ignore[reportMissingImports]
    from com.sun.star.awt import Rectangle  # pyright: ignore[reportMissingImports]
    from com.sun.star.lang import Locale  # pyright: ignore[reportMissingImports]
    from com.sun.star.table import CellRangeAddress  # pyright: ignore[reportMissingImports]
    sheets = doc.Sheets
    for n, name in enumerate(_NAMES):
        sheets.insertNewByName(name, n)
    while sheets.Count > len(_NAMES):
        sheets.removeByName(sheets.getByIndex(sheets.Count - 1).Name)
    summary, data, out, source = (sheets.getByName(n) for n in _NAMES)

    last = len(order["records"]) + 1                                          # in Calc's own count; row 1 is the header
    _fill(data, 0, [["Record", "Session", "Setup", "Tilt (deg)", "Pm (W)", "G (W/m²)", "Use (1 or 0)", "Pm/G (m²)"]])
    _head(data, 8)
    _fill(data, 1, [[r["record"], r["session"], r["setup"], r["tilt"], r["power"], r["irradiance"], r["use"]] for r in order["records"]])
    data.getCellRangeByPosition(7, 1, 7, last - 1).setFormulaArray(tuple((f'=IF(G{n}=1;E{n}/F{n};"")',) for n in range(2, last + 1)))

    where = {k: f"$Data.${c}$2:${c}${last}" for k, c in (("setup", "C"), ("tilt", "D"), ("use", "G"), ("ratio", "H"))}
    _fill(summary, 0, [["Setup", "Tilt (deg)", "n", "Mean Pm/G (m²)", "Sample SD (m²)"]])
    _head(summary, 5)
    _fill(summary, 1, [[g["setup"], g["tilt"]] for g in order["groups"]])
    for n in range(2, len(order["groups"]) + 2):
        pick = f"{where['setup']};$A{n};{where['tilt']};$B{n};{where['use']};1"
        summary.getCellRangeByName(f"C{n}").setFormula(f"=COUNTIFS({pick})")
        summary.getCellRangeByName(f"D{n}").setFormula(f'=IF(C{n}>0;AVERAGEIFS({where["ratio"]};{pick});"")')
        summary.getCellRangeByName(f"E{n}").setArrayFormula(
            f'=IF(C{n}>1;STDEV(IF(({where["setup"]}=$A{n})*({where["tilt"]}=$B{n})*({where["use"]}=1);{where["ratio"]};""));"")')
    top = len(order["groups"]) + 3                                            # the table the chart is drawn from
    _fill(summary, top - 1, [["Mean by tilt", *order["setups"]]])
    _head(summary, len(order["setups"]) + 1, top - 1)
    _fill(summary, top, [[t] for t in order["tilts"]])
    have = {(g["setup"], g["tilt"]) for g in order["groups"]}
    for c, name in enumerate(order["setups"], 1):
        for k, tilt in enumerate(order["tilts"]):
            if (name, tilt) in have:                                          # an empty cell is a gap in the chart, a zero would be a claim
                row = next(i for i, g in enumerate(order["groups"], 2) if (g["setup"], g["tilt"]) == (name, tilt))
                summary.getCellRangeByName(f"{_letter(c)}{top + 1 + k}").setFormula(f"=D{row}")

    summary.Charts.addNewByName("PmG", Rectangle(17200, 500, 16000, 9500),
                                (CellRangeAddress(0, 0, top - 1, len(order["setups"]), top - 1 + len(order["tilts"])),), True, True)
    chart = summary.Charts.getByName("PmG").EmbeddedObject
    chart.Diagram = chart.createInstance("com.sun.star.chart.XYDiagram")      # true distances between tilts, unlike a category axis
    chart.HasMainTitle, chart.Title.String = True, "Mean Pm/G by tilt"
    chart.HasLegend = True                                                    # says which line is which setup
    d = chart.Diagram
    d.HasXAxisTitle, d.XAxisTitle.String = True, "Tilt (degrees)"
    d.HasYAxisTitle, d.YAxisTitle.String = True, "Mean Pm/G (m²)"
    d.Wall.FillStyle = uno.Enum("com.sun.star.drawing.FillStyle", "NONE")
    d.YMainGrid.LineColor = 0xE0E0E0
    for n in range(len(order["setups"])):
        series = d.getDataRowProperties(n)
        series.LineColor = series.FillColor = _COLOURS[n % len(_COLOURS)]
    formats, here = doc.NumberFormats, Locale()
    code = formats.queryKey("0.00000", here, False)
    code = formats.addNew("0.00000", here) if code == -1 else code
    for sheet, box in ((summary, (3, 1, 4, len(order["groups"]))), (summary, (1, top, len(order["setups"]), top + len(order["tilts"]) - 1)), (data, (7, 1, 7, last - 1))):
        sheet.getCellRangeByPosition(*box).NumberFormat = code
    for name in doc.StyleFamilies.getByName("PageStyles").ElementNames:
        page = doc.StyleFamilies.getByName("PageStyles").getByName(name)
        if not page.IsLandscape:
            page.IsLandscape, page.Width, page.Height = True, page.Height, page.Width
        page.ScaleToPagesX, page.ScaleToPagesY = 1, 0

    _fill(out, 0, [["Record", "State", "Reason"], *order["exclusions"]])
    _head(out, 3)
    _fill(source, 0, [["Item", "Value"], *order["provenance"]])
    _head(source, 2)
    for sheet, widths in ((summary, (4200, 2600, 2600, 3600, 3600)), (data, (2000, 3000, 4200, 2600, 2600, 2600, 2600, 3200)), (out, (2000, 2600, 13000)), (source, (5000, 16000))):
        for n, width in enumerate(widths):
            sheet.Columns.getByIndex(n).Width = width
    for sheet in (summary, data):
        ruled = doc.CurrentController
        ruled.setActiveSheet(sheet)
        ruled.freezeAtPosition(0, 1)
    doc.CurrentController.setActiveSheet(summary)


def compare(doc, order: dict) -> dict:
    """Recalculate a reopened workbook and hold its results against the expected ones.

    Args:
        doc (Any): The workbook.
        order (dict): As for ``fill``, with ``mean``, ``sd`` and ``n`` in each group.

    Returns:
        dict: ``cells`` compared, the largest relative ``difference`` and the number of ``formulas``.

    Raises:
        JobError: When something differs, is missing or shows an error.
    """
    doc.calculateAll()
    summary, data, count = doc.Sheets.getByName("Summary"), doc.Sheets.getByName("Data"), 0
    worst = 0.0

    def same(cell, want, what: str) -> None:
        """Compare one cell.

        Args:
            cell (Any): The cell.
            want (Optional[float]): The number, or None for an empty one.
            what (str): What it is, for the message.
        """
        nonlocal worst, count
        if cell.getError():
            raise calc_job.JobError(f"{what} shows an error in Calc")
        if want is None:
            if cell.getString():
                raise calc_job.JobError(f"{what} should be empty")
        else:
            gap = abs(cell.getValue() - want) / max(abs(want), 1e-12)
            if not cell.getString() or not math.isfinite(gap) or gap > 1e-6 and abs(cell.getValue() - want) > 1e-12:
                raise calc_job.JobError(f"{what} is {cell.getString()} in Calc and {want:.9g} in Python")
            worst = max(worst, gap)
        count += 1
    for n, g in enumerate(order["groups"], 1):
        for column, key in ((2, "n"), (3, "mean"), (4, "sd")):
            same(summary.getCellByPosition(column, n), g[key], f"{key} of {g['setup']} at {g['tilt']}")
    for n, r in enumerate(order["records"], 1):
        same(data.getCellByPosition(7, n), r["ratio"] if r["use"] else None, f"Pm/G of record {r['record']}")
    if summary.Charts.Count != 1:
        raise calc_job.JobError("The chart is missing")
    if not summary.Charts.getByIndex(0).EmbeddedObject.HasLegend:
        raise calc_job.JobError("The chart has no legend")
    return {"cells": count, "difference": worst, "formulas": 3 * len(order["groups"]) + len(order["records"])}


def build(order: dict, target: Path) -> dict:
    """Make the workbook, open it again and check it.

    Args:
        order (dict): What goes in.
        target (Path): Where to save it; must not exist.

    Returns:
        dict: What was compared.

    Raises:
        JobError: When the target exists or a check fails.
    """
    if target.exists():
        raise calc_job.JobError(f"{target.name} already exists")
    with calc_job.office() as desktop:
        doc = desktop.loadComponentFromURL("private:factory/scalc", "_blank", 0, calc_job._props(Hidden=True))
        try:
            fill(doc, order)
            doc.calculateAll()
            doc.storeToURL(target.resolve().as_uri(), calc_job._props(FilterName="calc8"))
        finally:
            doc.close(True)
        with calc_job.opened(desktop, target) as doc:
            return compare(doc, order)


if __name__ == "__main__":
    try:
        print(json.dumps(build(json.loads(Path(sys.argv[1]).read_text("utf-8")), Path(sys.argv[2]))))
    except (calc_job.JobError, OSError, ValueError, KeyError) as exc:
        print(f"Not done: {exc}", file=sys.stderr)
        raise SystemExit(1)
