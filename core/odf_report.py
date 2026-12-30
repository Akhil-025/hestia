"""Writer reports and Impress slides with headings, real tables and pictures, made with odfpy. Everything in them is data, never a macro or formula."""
from __future__ import annotations

from pathlib import Path
from typing import Any

INK, SOFT, HEAD = "#191919", "#555555", "#154968"


def _size(picture: Path, width: float, height: float) -> tuple[str, str]:
    """The size of a picture that fits a space and keeps its shape.

    Args:
        picture (Path): The picture.
        width (float): The space in cm.
        height (float): The space in cm.

    Returns:
        tuple[str, str]: Width and height for the document.
    """
    from PIL import Image
    with Image.open(picture) as im:
        w, h = im.size
    k = min(width / w, height / h)
    return f"{w * k:.2f}cm", f"{h * k:.2f}cm"


def _style(doc: Any, name: str, family: str, text: dict | None = None, para: dict | None = None, own: bool = False, **kw: Any) -> Any:
    """Add a named style.

    Args:
        doc (Any): The document.
        name (str): Its name.
        family (str): Such as ``paragraph``.
        text (Optional[dict]): Text properties. Optional.
        para (Optional[dict]): Paragraph properties. Optional.
        own (bool): Keep it out of the list of styles; Impress uses only such ones. Defaults to ``False``.
        **kw (Any): Other attributes of the style.

    Returns:
        Any: The style.
    """
    from odf import style
    s = style.Style(name=name, family=family, **kw)
    if para:
        s.addElement(style.ParagraphProperties(**para))
    if text:
        s.addElement(style.TextProperties(**text))
    (doc.automaticstyles if own else doc.styles).addElement(s)
    return s


def _table(doc: Any, name: str, rows: list, widths: list, plain: Any, bold: Any, again: bool = True) -> Any:
    """A table whose first row is repeated on every page.

    Args:
        doc (Any): The document.
        name (str): The table's name.
        rows (list): The cells, with the header first.
        widths (list): Column widths in cm.
        plain (Any): Paragraph style of the cells.
        bold (Any): Paragraph style of the header.
        again (bool): Repeat the header on every page; Impress doesn't know that and would leave it out. Defaults to ``True``.

    Returns:
        Any: The table.
    """
    from odf import style, table, text
    whole = style.Style(name=name, family="table")
    whole.addElement(style.TableProperties(width=f"{sum(widths)}cm", align="left"))
    doc.automaticstyles.addElement(whole)
    t = table.Table(name=name, stylename=whole)
    for n, w in enumerate(widths):
        c = style.Style(name=f"{name}.{n}", family="table-column")
        c.addElement(style.TableColumnProperties(columnwidth=f"{w}cm"))
        doc.automaticstyles.addElement(c)
        t.addElement(table.TableColumn(stylename=c))
    looks = []
    for n, back in enumerate(("#e3eaf0", "#ffffff")):
        c = style.Style(name=f"{name}.cell{n}", family="table-cell")
        c.addElement(style.TableCellProperties(backgroundcolor=back, padding="0.12cm", borderbottom="0.5pt solid #c8d0d8"))
        doc.automaticstyles.addElement(c)
        looks.append(c)
    head = table.TableHeaderRows()
    for i, row in enumerate(rows):
        line = table.TableRow()
        for value in row:
            cell = table.TableCell(stylename=looks[min(i, 1)], valuetype="string")
            cell.addElement(text.P(stylename=plain if i else bold, text=str(value)))
            line.addElement(cell)
        (t if i or not again else head).addElement(line)
        if not i and again:
            t.addElement(head)
    return t


def document(title: str, blocks: list, path: Path) -> None:
    """Write a Writer document.

    Args:
        title (str): The title.
        blocks (list): In order: ``("h", text)``, ``("p", text)``, ``("list", [texts])``, ``("table", rows, widths, caption)`` and
            ``("figure", picture, caption)``.
        path (Path): Where to save it.
    """
    from odf import draw, style, text
    from odf.opendocument import OpenDocumentText
    doc = OpenDocumentText()
    doc.meta.addElement(__import__("odf.dc", fromlist=["Title"]).Title(text=title))
    page = style.PageLayout(name="A4")
    page.addElement(style.PageLayoutProperties(pagewidth="21cm", pageheight="29.7cm", margin="2.2cm"))
    doc.automaticstyles.addElement(page)
    doc.masterstyles.addElement(style.MasterPage(name="Standard", pagelayoutname=page))
    font = {"fontfamily": "Liberation Sans"}
    body = _style(doc, "Body", "paragraph", {"fontsize": "11pt", "color": INK, **font}, {"marginbottom": "0.25cm", "lineheight": "130%"})
    big = _style(doc, "Name", "paragraph", {"fontsize": "20pt", "fontweight": "bold", "color": HEAD, **font}, {"marginbottom": "0.5cm"})
    head = _style(doc, "Section", "paragraph", {"fontsize": "14pt", "fontweight": "bold", "color": HEAD, **font}, {"margintop": "0.5cm", "marginbottom": "0.2cm", "keepwithnext": "always"})
    small = _style(doc, "Note", "paragraph", {"fontsize": "9.5pt", "color": SOFT, **font}, {"marginbottom": "0.4cm"})
    cell = _style(doc, "Cell", "paragraph", {"fontsize": "10pt", "color": INK, **font})
    bold = _style(doc, "CellHead", "paragraph", {"fontsize": "10pt", "fontweight": "bold", "color": INK, **font})
    keep = _style(doc, "Picture", "paragraph", None, {"keepwithnext": "always"})
    put, count = doc.text.addElement, {"table": 0, "figure": 0}
    put(text.H(outlinelevel=1, stylename=big, text=title))
    for kind, *what in blocks:
        if kind == "h":
            put(text.H(outlinelevel=2, stylename=head, text=what[0]))
        elif kind == "p":
            put(text.P(stylename=body, text=what[0]))
        elif kind == "list":
            box = text.List()
            for x in what[0]:
                item = text.ListItem()
                item.addElement(text.P(stylename=body, text=x))
                box.addElement(item)
            put(box)
        elif kind == "table":
            count["table"] += 1
            put(text.P(stylename=small, text=f"Table {count['table']}. {what[2]}"))
            put(_table(doc, f"Table{count['table']}", what[0], what[1], cell, bold))
            put(text.P(stylename=body, text=""))
        elif kind == "figure":
            count["figure"] += 1
            w, h = _size(Path(what[0]), 16.5, 11)
            frame = draw.Frame(name=f"Figure {count['figure']}", width=w, height=h, anchortype="as-char")
            frame.addElement(draw.Image(href=doc.addPicture(str(what[0])), type="simple", show="embed", actuate="onLoad"))
            p = text.P(stylename=keep)
            p.addElement(frame)
            put(p)
            put(text.P(stylename=small, text=f"Figure {count['figure']}. {what[1]}"))
    doc.save(str(path))


def deck(slides: list, path: Path) -> None:
    """Write Impress slides, 16:9.

    Args:
        slides (list): Each a dict with ``title`` and any of ``lines`` (texts), ``figure`` (a picture) and ``table`` (rows, widths).
        path (Path): Where to save it.
    """
    from odf import draw, style, text
    from odf.opendocument import OpenDocumentPresentation
    doc = OpenDocumentPresentation()
    page = style.PageLayout(name="Wide")
    page.addElement(style.PageLayoutProperties(pagewidth="33.87cm", pageheight="19.05cm", printorientation="landscape", margin="0cm"))
    doc.automaticstyles.addElement(page)
    doc.masterstyles.addElement(style.MasterPage(name="Default", pagelayoutname=page))
    font = {"fontfamily": "Liberation Sans"}
    head = _style(doc, "SlideTitle", "paragraph", {"fontsize": "28pt", "fontweight": "bold", "color": HEAD, **font}, own=True)
    body = _style(doc, "SlideText", "paragraph", {"fontsize": "18pt", "color": INK, **font}, {"marginbottom": "0.35cm"}, own=True)
    cell = _style(doc, "SlideCell", "paragraph", {"fontsize": "13pt", "color": INK, **font}, own=True)
    bold = _style(doc, "SlideCellHead", "paragraph", {"fontsize": "13pt", "fontweight": "bold", "color": INK, **font}, own=True)
    foot = _style(doc, "SlideFoot", "paragraph", {"fontsize": "10pt", "color": SOFT, **font}, own=True)
    clear = style.Style(name="Clear", family="graphic")
    clear.addElement(style.GraphicProperties(stroke="none", fill="none"))
    doc.automaticstyles.addElement(clear)

    def box(on: Any, x: float, y: float, w: float, h: float, lines: list, look: Any, name: str) -> None:
        """Put text on a slide.

        Args:
            on (Any): The slide.
            x (float): Left edge in cm.
            y (float): Top edge in cm.
            w (float): Width in cm.
            h (float): Height in cm.
            lines (list): The paragraphs.
            look (Any): Their style.
            name (str): The object's name.
        """
        frame = draw.Frame(name=name, stylename=clear, x=f"{x}cm", y=f"{y}cm", width=f"{w}cm", height=f"{h}cm")
        inside = draw.TextBox()
        for line in lines:
            inside.addElement(text.P(stylename=look, text=str(line)))
        frame.addElement(inside)
        on.addElement(frame)

    for n, s in enumerate(slides, 1):
        on = draw.Page(name=f"Slide {n}", masterpagename="Default")
        doc.presentation.addElement(on)
        box(on, 1.6, 1.0, 30.6, 2.2, [s["title"]], head, "Title")
        beside = bool(s.get("figure") or s.get("table")) and bool(s.get("lines"))
        if s.get("lines"):
            box(on, 22.6 if beside else 1.6, 4.0, 9.8 if beside else 30.6, 13, s["lines"], body, "Text")
        if s.get("figure"):
            w, h = _size(Path(s["figure"]), 20.5 if beside else 30.6, 13.2)
            frame = draw.Frame(name="Figure", x="1.6cm", y="4.0cm", width=w, height=h)
            frame.addElement(draw.Image(href=doc.addPicture(str(s["figure"])), type="simple", show="embed", actuate="onLoad"))
            on.addElement(frame)
        elif s.get("table"):
            rows, widths = s["table"]
            frame = draw.Frame(name="Table", x="1.6cm", y="4.0cm", width=f"{sum(widths)}cm", height=f"{0.95 * len(rows):.2f}cm")
            frame.addElement(_table(doc, f"SlideTable{n}", rows, widths, cell, bold, again=False))
            on.addElement(frame)
        box(on, 30.4, 17.8, 2.2, 0.9, [n], foot, "Number")
    doc.save(str(path))


def pages(pdf: Path) -> dict:
    """Look at a finished PDF for empty pages and text that runs off a page.

    Args:
        pdf (Path): The file.

    Returns:
        dict: ``pages`` and ``issues`` (sentences with the page number).
    """
    import fitz
    issues = []
    with fitz.open(str(pdf)) as doc:
        for n, page in enumerate(doc, 1):
            blocks = page.get_text("dict", clip=fitz.INFINITE_RECT())["blocks"]
            if not blocks:
                issues.append(f"page {n} is empty")
            for b in blocks:
                if b.get("lines") and not (page.rect + (-1, -1, 1, 1)).contains(fitz.Rect(b["bbox"])):
                    words = " ".join(sp["text"] for ln in b["lines"] for sp in ln["spans"])
                    issues.append(f"page {n}: \"{words[:50]}\" runs off the page")
        return {"pages": len(doc), "issues": issues}
