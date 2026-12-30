"""
modules/metis/office_skills.py

Spreadsheets and documents: checks a workbook for wrong formulas, answers questions about a table, makes workbooks with live
formulas, and writes Word documents, slides and invoices.
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from core.book import book
from core.documents import parse, slides, word
from core.local_files import need, new
from core.skills import Skills, listed, plural

SKILLS = Skills("metis")
_REF = re.compile(r"(?:'[^']+'!|\w+!)?\$?[A-Z]{1,3}\$?\d+")


def _shape(formula: str, row: int, col: int) -> str:
    """A formula with its references written as offsets, so that a copied formula looks the same in each row.

    Args:
        formula (str): The formula as you said it.
        row (int): Its row.
        col (int): Its column.

    Returns:
        str: A formula with its references written as offsets, so that a copied formula looks the
            same in each row.
    """
    from openpyxl.utils import column_index_from_string

    def off(m: re.Match) -> str:
        """One reference.

        Args:
            m (re.Match): The match.

        Returns:
            str: Its offset, or the fixed address.
        """
        s, c, r = re.fullmatch(r"(.*!)?(\$?[A-Z]{1,3})(\$?\d+)", m[0]).groups()          # type: ignore[union-attr]
        return f"{s or ''}{c if c[0] == '$' else f'C[{column_index_from_string(c) - col}]'}{r if r[0] == '$' else f'R[{int(r) - row}]'}"
    return _REF.sub(off, formula)


def check_book(path: Path) -> list[tuple[str, str]]:
    """Likely mistakes in a workbook.

    Args:
        path (Path): An .xlsx file.

    Returns:
        list[tuple[str, str]]: Where and what.
    """
    import openpyxl
    wb, vals = openpyxl.load_workbook(path), openpyxl.load_workbook(path, data_only=True)
    out: list[tuple[str, str]] = []
    for ws in wb.worksheets:
        shown = vals[ws.title]
        for col in ws.iter_cols():
            cells = [c for c in col if c.value is not None]
            forms = [c for c in cells if isinstance(c.value, str) and c.value.startswith("=")]
            shapes = Counter(_shape(c.value, c.row, c.column) for c in forms)
            usual, often = shapes.most_common(1)[0] if shapes else ("", 0)
            for c in cells:
                at, v = f"{ws.title}!{c.coordinate}", c.value
                got = shown[c.coordinate].value
                if isinstance(got, str) and re.match(r"#(?:REF|DIV/0|NAME|VALUE|N/A|NUM|NULL)", got):
                    out.append((at, f"shows {got}"))
                if isinstance(v, str) and v.startswith("="):
                    if "#REF!" in v:
                        out.append((at, "refers to a cell that was deleted"))
                    if re.search(r"(?<![\w$.\"])\d+\.\d{2,}(?![\w\"])", re.sub(r"\"[^\"]*\"", "", v)):
                        out.append((at, f"has a number typed into the formula ({v[:50]}); it belongs in a cell of its own"))
                    inside = [r for r in forms if r is not c]
                    if m := re.fullmatch(r"=SUM\(([A-Z]+)(\d+):([A-Z]+)(\d+)\)", v.replace("$", "")):
                        if m[1] == m[3] == c.column_letter and int(m[4]) < c.row - 1 and all(isinstance(ws.cell(r, c.column).value, (int, float)) or r in {f.row for f in inside} for r in range(int(m[4]) + 1, c.row)):
                            out.append((at, f"the sum stops at row {m[4]} but there are values down to row {c.row - 1}"))
                        if m[1] == m[3] == c.column_letter and int(m[2]) <= c.row <= int(m[4]):
                            out.append((at, "adds itself (circular)"))
                    if often >= 4 and shapes[_shape(v, c.row, c.column)] == 1 and forms[0].row < c.row < forms[-1].row:
                        out.append((at, f"differs from the other formulas in its column ({v[:50]})"))
                elif often >= 4 and isinstance(v, (int, float)) and forms[0].row < c.row < forms[-1].row:
                    out.append((at, f"is a typed number ({v}) where the column has formulas"))
                elif isinstance(v, str) and re.fullmatch(r"\s*-?[\d,]+(?:\.\d+)?\s*", v) and sum(isinstance(x.value, (int, float)) for x in cells) >= 3:
                    out.append((at, f"is a number stored as text ({v.strip()}), so sums skip it"))
    return out


@SKILLS.add("metis_check_spreadsheet", r"(?:check|audit|find (?:the )?(?:mistakes|errors) in|debug) (?:the |my )?(?:spreadsheet|workbook|excel(?: file| sheet)?|formulas in)?\s*.*\.xls[xm]\b.*")
def check_spreadsheet(me: Any, text: str, m: dict) -> tuple[str, dict]:
    """Look for wrong formulas in a workbook.

    Say, for example: "check the spreadsheet budget.xlsx".

    Args:
        me (Any): Metis.
        text (str): The request with the file's name.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The findings.
    """
    p = need(text, (".xlsx", ".xlsm"), "workbook")
    rows = check_book(p)
    if not rows:
        return f"I found nothing wrong in {p.name}. I look for broken references, odd ones out in a column, sums that stop too early and numbers stored as text; whether the formulas are the right ones is yours to judge.", {"findings": []}
    return f"{plural(len(rows), 'thing')} to look at in {p.name}:\n" + "\n".join(f"- {a} {w}" for a, w in rows[:25]) + (f"\n... and {len(rows) - 25} more" if len(rows) > 25 else ""), {"findings": rows}


@SKILLS.add("metis_make_spreadsheet", r"(?:make|create|build)(?: me)? (?:a |an )?(?:excel |new )?(?:spreadsheet|workbook|excel file|sheet) (?:called (?P<name>.+?) )?with (?:the )?columns? (?P<cols>.+)", r"(?:make|create|build)(?: me)? (?:a |an )?(?P<kind>budget|bom|bill of materials|project|gantt|marks|loan) (?:spreadsheet|workbook|excel(?: file| sheet)?|tracker sheet)(?P<rest>.*)")
def make_spreadsheet(me: Any, text: str, m: dict) -> tuple[str, dict]:
    """Make a workbook with headings, live formulas and a total row.

    Say, for example: "make a spreadsheet with columns part, quantity, price, total = quantity *
    price".

    Args:
        me (Any): Metis.
        text (str): The request.
        m (dict): ``cols``, such as "item, quantity, price, total = quantity * price"; or ``kind``.

    Returns:
        tuple[str, dict]: The file.

    Raises:
        ValueError: When a formula names an unknown column.
    """
    import openpyxl
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter
    ready = {"budget": "category, planned, spent, left = planned - spent", "bom": "part number, description, material, quantity, unit cost, total cost = quantity * unit cost", "project": "task, owner, start, days, finish = start + days, done %", "marks": "subject, internal, external, total = internal + external", "loan": "month, opening balance, interest, payment, closing balance = opening balance + interest - payment"}
    kind = {"bill of materials": "bom", "gantt": "project"}.get((m.get("kind") or "").lower(), (m.get("kind") or "").lower())
    cols = [c.strip(" .") for c in re.split(r",|;|\band\b(?!\s*=)", ready.get(kind) or m.get("cols") or "") if c.strip(" .")]
    if not cols:
        raise ValueError("Which columns should it have?")
    names = [c.split("=")[0].strip() for c in cols]
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = (m.get("name") or kind or "Sheet")[:30].replace("/", "-")
    n = 30
    for i, c in enumerate(cols, 1):
        head = ws.cell(1, i, names[i - 1][:1].upper() + names[i - 1][1:])
        head.font, head.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="2F5F66")
        ws.column_dimensions[get_column_letter(i)].width = max(12, len(names[i - 1]) + 4)
        if "=" in c:
            f = c.split("=", 1)[1].strip()
            left = f
            for k, nm in sorted(enumerate(names, 1), key=lambda x: -len(x[1])):
                f = re.sub(rf"(?<![\w{{]){re.escape(nm)}(?![\w}}])", f"{{{k}}}", f, flags=re.I)
                left = re.sub(rf"(?<!\w){re.escape(nm)}(?!\w)", "", left, flags=re.I)
            if re.search(r"[a-z]", left, re.I) or not re.fullmatch(r"[\d\s{}+\-*/().%]*", f):
                raise ValueError(f"The formula for {names[i - 1]} may only use the other columns, numbers and + - * /")
            used = sorted({int(x) for x in re.findall(r"\{(\d+)\}", f)})
            for r in range(2, n + 2):
                body = re.sub(r"\{(\d+)\}", lambda q: f"{get_column_letter(int(q[1]))}{r}", f)
                ws.cell(r, i, f'=IF(COUNT({",".join(f"{get_column_letter(u)}{r}" for u in used)})=0,"",{body})' if used else f"={body}")
        if "%" in names[i - 1]:
            for r in range(2, n + 2):
                ws.cell(r, i).number_format = "0%"
        elif re.search(r"start|finish|date|due", names[i - 1], re.I):
            for r in range(2, n + 2):
                ws.cell(r, i).number_format = "dd mmm yyyy"
        elif re.search(r"cost|price|total|amount|planned|spent|left|balance|interest|payment", names[i - 1], re.I):
            for r in range(2, n + 3):
                ws.cell(r, i).number_format = "#,##0.00"
            if not re.search(r"unit|price|balance", names[i - 1], re.I):
                ws.cell(n + 2, i, f"=SUM({get_column_letter(i)}2:{get_column_letter(i)}{n + 1})").font = Font(bold=True)
    if not ws.cell(n + 2, 1).value:
        ws.cell(n + 2, 1, "Total").font = Font(bold=True)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{n + 1}"
    p = new("metis", f"{m.get('name') or kind or 'sheet'}.xlsx")
    wb.save(p)
    return f"{p} has {listed(names)} with room for {n} rows; the formulas and the total row work as you type.", {"file": str(p)}


@SKILLS.add("metis_ask_table", r"(?:what(?:'s| is|are)?|how much|how many|show|give me) (?:the )?(?P<f>total|sum|average|mean|maximum|max|highest|minimum|min|lowest|count|number)(?: of)? (?P<c>.+?) (?:by|per|for each) (?P<g>.+?) (?:in|from|of) (?P<file>.*\.(?:xlsx|csv|tsv))\b.*", r"(?:what(?:'s| is)?|show|give me) (?:the )?(?P<f2>total|sum|average|mean|maximum|max|highest|minimum|min|lowest)(?: of)? (?P<c2>.+?)(?: where (?P<k>.+?) (?:is|=) (?P<v>.+?))? (?:in|from|of) (?P<file2>.*\.(?:xlsx|csv|tsv))\b.*")
def ask_table(me: Any, text: str, m: dict) -> tuple[str, dict]:
    """Totals and averages from a table, also per group.

    Say, for example: "what is the total sales by region in sales.csv".

    Args:
        me (Any): Metis.
        text (str): The request.
        m (dict): The calculation, column, group or condition.

    Returns:
        tuple[str, dict]: The figures.

    Raises:
        ValueError: When a column isn't there.
    """
    import pandas as pd
    p = need(m.get("file") or m.get("file2") or text, (".xlsx", ".csv", ".tsv"), "table")
    df = pd.read_excel(p) if p.suffix.lower() == ".xlsx" else pd.read_csv(p, sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]

    def col(name: str) -> str:
        """The column meant.

        Args:
            name (str): What you called it.

        Returns:
            str: Its name.

        Raises:
            ValueError: When there is none.
        """
        w = re.sub(r"\W", "", name.lower()).rstrip("s")
        hit = [c for c in df.columns if re.sub(r"\W", "", c.lower()).rstrip("s") == w] or [c for c in df.columns if w and w in re.sub(r"\W", "", c.lower())]
        if not hit:
            raise ValueError(f"There is no column {name} in {p.name}. It has {listed(list(df.columns)[:15])}")
        return hit[0]
    fn = {"total": "sum", "sum": "sum", "average": "mean", "mean": "mean", "maximum": "max", "max": "max", "highest": "max", "minimum": "min", "min": "min", "lowest": "min"}.get((m.get("f") or m.get("f2") or "").lower(), "count")
    c = col(m.get("c") or m.get("c2") or "")
    v = df[c] if fn == "count" else pd.to_numeric(df[c].astype(str).str.replace(r"[,₹$€£\s]", "", regex=True), errors="coerce")
    lost = int(v.isna().sum() - df[c].isna().sum()) if fn != "count" else 0
    note = f" ({plural(lost, 'entry', 'entries')} {'is' if lost == 1 else 'are'} not a number and left out)" if lost else ""
    if m.get("g"):
        g = v.groupby(df[col(m["g"])]).agg(fn).sort_values(ascending=False)
        return f"{fn.capitalize()} of {c} by {m['g']}{note}:\n" + "\n".join(f"- {k}: {x:,.2f}".removesuffix(".00") for k, x in g.head(20).items()), {str(k): float(x) for k, x in g.items()}
    if m.get("k"):
        hit = df[col(m["k"])].astype(str).str.strip().str.lower() == m["v"].strip(" \"'").lower()
        if not hit.any():
            raise ValueError(f"No row has {m['k']} = {m['v']}")
        v = v[hit]
    x = float(getattr(v, fn)())
    return f"The {m.get('f') or m.get('f2')} of {c} is {x:,.2f}{note}, from {plural(int(v.notna().sum()), 'row')}.", {"value": x}


# -- documents -----------------------------------------------------------------------------------------------------------------
@SKILLS.add("metis_make_file",
            r"(?:make|create|write|prepare)(?: me)? (?:an? |the )?(?P<native>(?:libreoffice )?(?:writer|calc|impress|draw|odt|ods|odp|odg)(?: document| spreadsheet| presentation| drawing| file)?|libreoffice (?:report|document|spreadsheet|presentation)) (?:about|called|on|for) (?P<subject>[^:\n]+?)(?:\s*:\s*(?P<source>.+))?",
            r"(?:make|create|write)(?: me)? (?:a |an |some )?(?P<k>word (?:document|file)|docx|presentation|power ?point|slides|slide deck|pptx) (?:about|on|for) (?P<t>[^\n:]+?)(?:\s*:\s*(?P<body>.+))?", r"(?:turn|convert) (?:this|the following) into (?:a |an )?(?P<k2>word (?:document|file)|docx|presentation|power ?point|slides|slide deck|pptx)\s*:\s*(?P<body2>.+)",
            check=lambda m: not re.search(r"\b(?:as|in) (?:an? )?(?:pdf|docx?|word|pptx?|html|markdown|latex|epub)\b|\bpages?\b", m.get("t") or "", re.I))
def make_document(me: Any, text: str, m: dict) -> tuple[str, dict]:
    """Write a Word document or slides, from your text or about a topic.

    Say, for example: "make a presentation about fuel cells".

    Args:
        me (Any): Metis.
        text (str): The request; line breaks are kept.
        m (dict): ``k``, ``t`` and ``body``.

    Returns:
        tuple[str, dict]: The file.

    Raises:
        ValueError: Without a text and without a language model.
    """
    if m.get("native") or m.get("office_format"):
        from core.odf_tools import make, office_format
        kind = m.get("office_format") or office_format(m["native"])
        title = (m.get("office_title") or m.get("subject") or "Report").strip()
        if m.get("office_format"):
            body = m.get("office_body", "")
            if not body:
                raise ValueError("No successful findings to export")
            if kind == "ods":
                return _findings_sheet(title, body)
        else:
            body = text.partition(":")[2].strip()
        generated = not body
        if generated:
            if kind == "ods":
                raise ValueError("Include headers and CSV rows after the title")
            body = me._llm_text("Write a short draft with ## section headings. Mark uncertain statements [verify]. Topic " + title)
            if not body:
                raise ValueError("Provide text after the title or enable a writing model")
        receipt = make(kind, title, body)
        note = " Check generated claims." if generated else ""
        return f"Created and reopened {receipt['file']}." + note, receipt
    show = not re.match(r"word|docx", m.get("k") or m.get("k2") or "", re.I)
    title = (m.get("t") or "").strip(" .\"'")
    body = text.split(":", 1)[1].strip() if (m.get("body") or m.get("body2")) and ":" in text else ""
    mine = bool(body)
    if not body:
        body = me._llm_text(f"Write {'the text for about eight slides: a line starting with ## for each slide title, then three to five short bullet lines starting with -' if show else 'a structured document in Markdown with ## headings, short paragraphs, and a table where it helps'} about: {title}.\n"
                            "Use only facts you are sure of. Where a figure or source is needed that you don't know, write [to fill in]. No introduction about yourself.")
        if len(body or "") < 80:
            raise ValueError("I need the language model to write that myself. Or give me the text after a colon and I'll make the file from it")
    blocks = parse(body)
    title = title or next((v for k, v in blocks if k.startswith("h")), "Document")
    title = title[:1].upper() + title[1:]
    p = new("metis", f"{title[:60]}.{'pptx' if show else 'docx'}")
    if show:
        n = slides(blocks, title, p)
        said = f"{plural(n, 'slide')} in {p}."
    else:
        word(blocks, title, p)
        said = f"The document is {p}."
    gaps = body.count("[to fill in]")
    return said + ("" if mine else " I wrote the text myself, so check the facts before you use it.") + (f" {plural(gaps, 'place')} {'is' if gaps == 1 else 'are'} marked [to fill in]." if gaps else ""), {"file": str(p)}


@SKILLS.add("metis_invoice", r"(?:make|create|write|prepare)(?: me)? (?:an? |the )?(?P<k>invoice|quotation|quote) (?:for|to) (?P<who>.+?)\s*(?::|with|for)\s*(?P<items>.*\d.*)")
def invoice(me: Any, text: str, m: dict) -> tuple[str, dict]:
    """An invoice or quotation as PDF, with your details from the first one onwards.

    Say, for example: "make an invoice for Asha Engineering: 3 x design review at 2000, GST 18%".

    Args:
        me (Any): Metis.
        text (str): The request.
        m (dict): ``who`` and ``items``, such as "3 x design review at 2000, 1 x drawing at 500, GST 18%".

    Returns:
        tuple[str, dict]: The file and the total.

    Raises:
        ValueError: When no item has a price.
    """
    import html
    from decimal import Decimal, ROUND_HALF_UP

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    body = m["items"]
    tax = re.search(r"(?:gst|tax|vat)(?: (?:of|at))?\s*(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s*%\s*(?:gst|tax|vat)", body, re.I)
    rate, items = Decimal(tax[1] or tax[2]) if tax else Decimal(0), []
    for part in re.split(r"\s*[;,]\s*(?!\d{2,3}\b)|\band\b", re.sub(tax[0], "", body) if tax else body):
        q = re.fullmatch(r"\s*(?:(\d+(?:\.\d+)?)\s*(?:x|×|\*|hours? of|pcs?(?: of)?)?\s+)?(.+?)\s+(?:at|@|for|=)\s*(?:rs\.?|₹|inr)?\s*([\d,]+(?:\.\d+)?)(?:\s*(?:each|per \w+|/-))?\s*", part, re.I)
        if q:
            items.append((Decimal(q[1] or 1), q[2].strip(), Decimal(q[3].replace(",", ""))))
    if not items:
        raise ValueError("Tell me the items with prices, like \"invoice for Asha Engineering: 3 x design review at 2000, GST 18%\"")
    cent = Decimal("0.01")
    net = sum((q * p for q, _, p in items), Decimal(0)).quantize(cent, ROUND_HALF_UP)
    tax_sum = (net * rate / 100).quantize(cent, ROUND_HALF_UP)
    b, quote = book("metis"), m["k"].lower() != "invoice"
    kind = "quotation" if quote else "invoice"
    today = date.today()
    fy = today.year if today.month >= 4 else today.year - 1
    no = f"{'Q' if quote else 'INV'}-{fy % 100:02d}{(fy + 1) % 100:02d}-{1 + sum(r.get('fy') == fy for r in b.all(kind)):03d}"
    mine = b.one("letterhead", "me") or {}
    p, st = new("metis", f"{no}.pdf"), getSampleStyleSheet()

    def money(x: Decimal) -> str:
        """An amount in Indian grouping.

        Args:
            x (Decimal): The amount.

        Returns:
            str: Such as "Rs 1,23,456.00".
        """
        whole, frac = f"{x:.2f}".split(".")
        head, tail = whole[:-3], whole[-3:]
        return "Rs " + (re.sub(r"(?<=\d)(?=(?:\d\d)+$)", ",", head) + "," if head else "") + tail + "." + frac
    rows = [["", "Description", "Quantity", "Rate", "Amount"]] + [[str(i), Paragraph(html.escape(n), st["Normal"]), f"{q.normalize():f}", money(r), money(q * r)] for i, (q, n, r) in enumerate(items, 1)]
    rows += [["", "", "", "Subtotal", money(net)]] + ([["", "", "", f"GST {rate.normalize():f}%", money(tax_sum)]] if rate else []) + [["", "", "", "Total", money(net + tax_sum)]]
    t = Table(rows, colWidths=[8 * mm, 80 * mm, 20 * mm, 32 * mm, 34 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f5f66")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("ALIGN", (2, 0), (-1, -1), "RIGHT"), ("LINEBELOW", (0, 1), (-1, len(items)), 0.3, colors.lightgrey), ("FONTNAME", (3, -1), (-1, -1), "Helvetica-Bold"), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    who = html.escape(m["who"].strip())
    SimpleDocTemplate(str(p), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, title=no).build([
        Paragraph(html.escape(str(mine.get("lines") or "[Your name, address and GSTIN]")).replace("\n", "<br/>"), st["Normal"]), Spacer(1, 10 * mm), Paragraph(kind.capitalize() if quote or not rate else "Tax invoice", st["Title"]),
        Paragraph(f"<b>No.</b> {no}<br/><b>Date</b> {today:%d %B %Y}<br/><b>{'Valid until' if quote else 'Due'}</b> {today + timedelta(days=30):%d %B %Y}<br/><b>To</b> {who}", st["Normal"]), Spacer(1, 6 * mm), t])
    b.add(kind, no, fy=fy, to=m["who"].strip(), total=str(net + tax_sum), file=str(p))
    return f"{kind.capitalize()} {no} to {m['who'].strip()} for {money(net + tax_sum)}{f', of which GST {money(tax_sum)}' if rate else ''}: {p}." + ("" if mine else " It has a placeholder for your own details; say \"my invoice details are ...\" once and I'll make it again.") + (" For GST, add both GSTINs, the HSN or SAC code, and the split into CGST and SGST or IGST." if rate else ""), {"file": str(p), "number": no, "total": float(net + tax_sum)}


@SKILLS.add("metis_invoice_details", r"my invoice (?:details|address|letterhead) (?:are|is)\s*:?\s*(?P<d>.+)")
def invoice_details(me: Any, text: str, m: dict) -> tuple[str, dict]:
    """Keep the name and address that go on your invoices.

    Say, for example: "my invoice details are Omkar Rao, Pune".

    Args:
        me (Any): Metis.
        text (str): The request.
        m (dict): ``d``.

    Returns:
        tuple[str, dict]: A confirmation.
    """
    lines = re.sub(r"\s*[;\n]\s*", "\n", m["d"].strip())
    book("metis").put("letterhead", "me", lines=lines)
    return "I'll put that on your invoices and quotations.", {}


def _findings_sheet(title, body):
    """Make a two-column workbook from findings.

    Args:
        title (str): The workbook's title.
        body (str): Findings as "Source: text", with an empty line between them.

    Returns:
        dict: The receipt.
    """
    from core.odf_tools import make
    rows = [["Source", "Finding"]]
    for section in body.split("\n\n"):
        if section.strip():
            label, _, detail = section.partition(": ")
            rows.append([label, detail.strip()])
    receipt = make("ods", title, "", sheets={"Findings": rows})
    return f"Created and reopened {receipt['file']}.", receipt
