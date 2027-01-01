"""
core/documents.py

Text documents in every usual form: a text in simple Markdown becomes Word, PDF, slides, a web page, an e-book, LaTeX, RTF or
OpenDocument, and those can be read back into Markdown. Everything is done on this computer.
"""
from __future__ import annotations

import html
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Optional

#: What ``write`` can make.
KINDS = ("pdf", "docx", "pptx", "html", "md", "txt", "epub", "tex", "rtf", "odt")
#: What ``read`` can open.
READS = ("md", "txt", "html", "htm", "docx", "pdf", "pptx", "epub", "odt", "rtf", "tex", "ipynb", "srt", "vtt", "log")
_CSS = """body{font-family:sans-serif;font-size:11pt;line-height:1.45;color:#1d2228}h1{font-size:22pt;line-height:1.15;margin:0 0 12pt}h2{font-size:15pt;margin:16pt 0 5pt}h3{font-size:12pt;margin:12pt 0 3pt}
p{margin:0 0 7pt}li{margin:0 0 3pt}table{border-collapse:collapse;margin:6pt 0 10pt}td,th{border:1px solid #9aa4ad;padding:4pt 6pt;text-align:left}th{background-color:#e6ecef}pre{font-family:monospace;font-size:9pt;background-color:#f2f4f5;padding:6pt}blockquote{margin:6pt 0 6pt 14pt;color:#4a545e}"""


def parse(text: str) -> list[tuple[str, Any]]:
    """Simple markdown as blocks.

    Args:
        text (str): The text.

    Returns:
        list[tuple[str, Any]]: ``h1``/``h2``/``h3``, ``p``, ``li``, ``num``, ``q``, ``code`` and ``table`` with their content.
    """
    out: list[tuple[str, Any]] = []
    code: Optional[list[str]] = None
    for line in re.sub(r"[\x00-\x08\x0b-\x1f]", " ", text.replace("\r", "")).split("\n"):
        s = line.strip()
        if s.startswith("```"):
            if code is not None:
                out.append(("code", "\n".join(code)))
            code = [] if code is None else None
            continue
        if code is not None:
            code.append(line)
            continue
        if not s:
            continue
        if m := re.match(r"(#{1,3})\s+(.+)", s):
            out.append((f"h{len(m[1])}", m[2]))
        elif re.fullmatch(r"\|?[\s:|-]+\|[\s:|-]*|[-*_]{3,}", s):
            continue
        elif s.startswith(">"):
            out.append(("q", s.lstrip("> ")))
        elif s.startswith("|"):
            row = [c.strip() for c in s.strip("|").split("|")]
            if out and out[-1][0] == "table":
                out[-1][1].append(row)
            else:
                out.append(("table", [row]))
        elif m := re.match(r"[-*•]\s+(.+)", s):
            out.append(("li", m[1]))
        elif m := re.match(r"\d+[.)]\s+(.+)", s):
            out.append(("num", m[1]))
        else:
            out.append(("p", s))
    if code:
        out.append(("code", "\n".join(code)))
    return out


def word(blocks: list[tuple[str, Any]], title: str, path: Path) -> None:
    """Write a Word document with real headings, lists and tables.

    Args:
        blocks (list[tuple[str, Any]]): From ``parse``.
        title (str): The title.
        path (Path): Where to.
    """
    import docx
    from docx.shared import Pt
    d = docx.Document()
    d.styles["Normal"].font.name, d.styles["Normal"].font.size = "Calibri", Pt(11)
    d.core_properties.title = title
    if title and not (blocks and blocks[0][0] == "h1"):
        d.add_heading(title, 0)

    def runs(par: Any, s: str) -> None:
        """Add text with **bold** and *italic*.

        Args:
            par (Any): The paragraph.
            s (str): The text.
        """
        for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", s):
            r = par.add_run(part.strip("*") if part.startswith("*") and len(part) > 2 else part)
            r.bold, r.italic = part.startswith("**") or None, (part.startswith("*") and not part.startswith("**") and len(part) > 2) or None
    for k, v in blocks:
        if k[0] == "h" and k != "h":
            d.add_heading(v, int(k[1]))
        elif k == "table":
            w = max(map(len, v))
            t = d.add_table(rows=0, cols=w, style="Light Grid Accent 1")
            for row in v:
                for c, x in zip(t.add_row().cells, row + [""] * w):
                    runs(c.paragraphs[0], x)
            d.add_paragraph()
        elif k == "code":
            r = d.add_paragraph().add_run(v)
            r.font.name, r.font.size = "Consolas", Pt(9.5)
        else:
            runs(d.add_paragraph(style={"li": "List Bullet", "num": "List Number", "q": "Intense Quote"}.get(k)), v)
    d.save(str(path))


def slides(blocks: list[tuple[str, Any]], title: str, path: Path) -> int:
    """Write slides: a title slide, then one for each heading, split when it would be too full.

    Args:
        blocks (list[tuple[str, Any]]): From ``parse``.
        title (str): The title.
        path (Path): Where to.

    Returns:
        int: How many slides.
    """
    from pptx import Presentation
    from pptx.util import Inches, Pt
    pr = Presentation()
    pr.slide_width, pr.slide_height = Inches(13.333), Inches(7.5)
    s = pr.slides.add_slide(pr.slide_layouts[0])
    s.shapes.title.text = title
    s.placeholders[1].text = ""
    parts: list[tuple[str, list[str]]] = []
    for k, v in blocks:
        if k in ("h1", "h2", "h3"):
            if v != title:
                parts.append((v, []))
        elif k == "table":
            parts.append((parts[-1][0] if parts else title, v))
        else:
            if not parts or parts[-1][1] and isinstance(parts[-1][1][0], list):
                parts.append((parts[-1][0] if parts else title, []))
            parts[-1][1].append(re.sub(r"\*+", "", v))
    for head, body in parts:
        if body and isinstance(body[0], list):
            s = pr.slides.add_slide(pr.slide_layouts[5])
            s.shapes.title.text = head
            w = max(map(len, body))
            t = s.shapes.add_table(min(len(body), 12), w, Inches(0.7), Inches(1.7), Inches(11.9), Inches(0.42 * min(len(body), 12))).table
            for i, row in enumerate(body[:12]):
                for j in range(w):
                    t.cell(i, j).text = str(row[j]) if j < len(row) else ""
                    t.cell(i, j).text_frame.paragraphs[0].font.size = Pt(16)
            continue
        for i in range(0, max(1, len(body)), 6):
            s = pr.slides.add_slide(pr.slide_layouts[1])
            s.shapes.title.text = head + (" (continued)" if i else "")
            for q in (s.shapes.title, s.placeholders[1]):
                q.left, q.width = Inches(0.7), Inches(11.9)
            tf = s.placeholders[1].text_frame
            for j, line in enumerate(body[i:i + 6]):
                par = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
                par.text, par.font.size, par.space_after = line, Pt(22 if len(line) < 110 else 18), Pt(8)
    pr.save(str(path))
    return len(pr.slides)


def inline(s: str) -> str:
    """Bold, italic, code and links of a line as HTML.

    Args:
        s (str): Markdown.

    Returns:
        str: HTML; everything else is escaped.
    """
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*([^*\s][^*]*)\*(?!\w)", r"<i>\1</i>", s)
    return re.sub(r"\[([^\]]+)\]\((https?://[^)\s\"]+)\)", r'<a href="\2">\1</a>', s)


def as_html(blocks: list[tuple[str, Any]]) -> str:
    """The blocks as the inside of a web page.

    Args:
        blocks (list[tuple[str, Any]]): From ``parse``.

    Returns:
        str: The blocks as the inside of a web page.
    """
    out, open_ = [], ""
    for k, v in blocks:
        want = {"li": "ul", "num": "ol"}.get(k, "")
        if want != open_:
            out.append((f"</{open_}>" if open_ else "") + (f"<{want}>" if want else ""))
            open_ = want
        if want:
            out.append(f"<li>{inline(v)}</li>")
        elif k == "table":
            w = max(map(len, v))
            rows = ["".join(f"<{t}>{inline(str(c))}</{t}>" for c in [*row, *[""] * (w - len(row))]) for i, row in enumerate(v) for t in ("td" if i else "th",)]
            out.append("<table>" + "".join(f"<tr>{r}</tr>" for r in rows) + "</table>")
        elif k == "code":
            out.append(f"<pre>{html.escape(v)}</pre>")
        elif k == "q":
            out.append(f"<blockquote>{inline(v)}</blockquote>")
        else:
            out.append(f"<{k}>{inline(v)}</{k}>")
    return "\n".join([*out, f"</{open_}>" if open_ else ""])


def _headed(blocks: list[tuple[str, Any]], title: str) -> list[tuple[str, Any]]:
    """The blocks with the title on top, once.

    Args:
        blocks (list[tuple[str, Any]]): From ``parse``.
        title (str): The title.

    Returns:
        list[tuple[str, Any]]: Them.
    """
    return blocks if not title or blocks and blocks[0][0] == "h1" else [("h1", title), *blocks]


def page(blocks: list[tuple[str, Any]], title: str) -> str:
    """A whole web page that also prints well and follows the dark mode.

    Args:
        blocks (list[tuple[str, Any]]): From ``parse``.
        title (str): The title.

    Returns:
        str: HTML.
    """
    css = _CSS.replace("11pt;line-height:1.45", "17px;line-height:1.6;max-width:46rem;margin:0 auto;padding:clamp(20px,5vw,56px)") + "table{display:block;overflow-x:auto}pre{overflow-x:auto}@media (prefers-color-scheme:dark){body{background:#14181c;color:#e4e8eb}th,pre{background-color:#242b31}a{color:#8ec5ff}blockquote{color:#a9b4bd}}"
    return f'<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n<title>{html.escape(title)}</title>\n<style>{css}</style>\n</head>\n<body>\n{as_html(_headed(blocks, title))}\n</body>\n</html>\n'


def pdf(blocks: list[tuple[str, Any]], title: str, path: Path, wide: bool = False) -> int:
    """A PDF on A4 with page numbers. Letters of all the usual scripts are there.

    Args:
        blocks (list[tuple[str, Any]]): From ``parse``.
        title (str): The title.
        path (Path): Where to.
        wide (bool): Whether the pages lie on their side. Defaults to ``False``.

    Returns:
        int: How many pages.
    """
    import fitz
    paper = fitz.paper_rect("a4-l" if wide else "a4")
    story, raw = fitz.Story(as_html(_headed(blocks, title)), user_css=_CSS), path.with_suffix(".part.pdf")
    w, more, n = fitz.DocumentWriter(str(raw)), 1, 0
    while more and n < 400:
        dev = w.begin_page(paper)
        more, _ = story.place(paper + (56, 56, -56, -60))
        story.draw(dev)
        w.end_page()
        n += 1
    w.close()
    del story, dev, w                   # on Windows the scratch file stays locked while any of these lives
    with fitz.open(raw) as d:
        if n > 1:
            for i, p in enumerate(d, 1):
                p.insert_text((paper.width / 2 - 12, paper.height - 32), f"{i} / {n}", fontsize=8.5, color=(0.4, 0.44, 0.48))
        d.set_metadata({"title": title, "producer": "Hestia"})
        d.save(path, garbage=4, deflate=True)
    raw.unlink(missing_ok=True)
    return n


_TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def _tex(s: str) -> str:
    """A line for LaTeX; formulas between dollar signs stay as they are.

    Args:
        s (str): Markdown.

    Returns:
        str: LaTeX.
    """
    out = []
    for i, part in enumerate(re.split(r"(\$[^$\n]+\$)", s)):
        if i % 2 and not re.fullmatch(r"\$\s?[\d.,]+.*", part):
            out.append(part)
            continue
        t = re.sub(r"[\\&%$#_{}~^]", lambda m: _TEX[m[0]], part)
        out.append(re.sub(r"(?<![\w*])\*([^*\s][^*]*)\*(?!\w)", r"\\emph{\1}", re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", re.sub(r"`([^`]+)`", r"\\texttt{\1}", t))))
    return "".join(out)


def latex(blocks: list[tuple[str, Any]], title: str) -> str:
    """An article for LaTeX.

    Args:
        blocks (list[tuple[str, Any]]): From ``parse``.
        title (str): The title.

    Returns:
        str: The source.
    """
    out, open_ = [r"\documentclass[11pt,a4paper]{article}", r"\usepackage{iftex}", r"\ifPDFTeX\usepackage[utf8]{inputenc}\usepackage[T1]{fontenc}\else\usepackage{fontspec}\fi", r"\usepackage{amsmath,booktabs,tabularx,geometry,hyperref}", r"\geometry{margin=25mm}", rf"\title{{{_tex(title)}}}", r"\author{}", r"\date{\today}", r"\begin{document}", r"\maketitle", ""], ""
    for k, v in blocks:
        want = {"li": "itemize", "num": "enumerate"}.get(k, "")
        if want != open_:
            out += [rf"\end{{{open_}}}"] * bool(open_) + [rf"\begin{{{want}}}"] * bool(want)
            open_ = want
        if want:
            out.append(rf"  \item {_tex(v)}")
        elif k == "h1":
            if v != title:
                out.append(rf"\section{{{_tex(v)}}}")
        elif k in ("h2", "h3"):
            out.append(rf"\{'section' if k == 'h2' else 'subsection'}{{{_tex(v)}}}")
        elif k == "table":
            w = max(map(len, v))
            rows = [" & ".join(_tex(str(c)) for c in [*r, *[""] * (w - len(r))]) + r" \\" for r in v]
            out += [r"\begin{center}", rf"\begin{{tabularx}}{{\linewidth}}{{{'X' * w}}}", r"\toprule", rows[0], r"\midrule", *rows[1:], r"\bottomrule", r"\end{tabularx}", r"\end{center}"]
        elif k == "code":
            out += [r"\begin{verbatim}", v, r"\end{verbatim}"]
        elif k == "q":
            out += [r"\begin{quote}", _tex(v), r"\end{quote}"]
        else:
            out += [_tex(v), ""]
    return "\n".join([*out, *([rf"\end{{{open_}}}"] if open_ else []), r"\end{document}", ""])


def _plain(s: str) -> str:
    """A line without Markdown's signs.

    Args:
        s (str): Markdown.

    Returns:
        str: The words.
    """
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r"\1 (\2)", s)
    return re.sub(r"\*\*(.+?)\*\*|`([^`]+)`|(?<![\w*])\*([^*\s][^*]*)\*(?!\w)", lambda m: m[1] or m[2] or m[3], s)


def plain(blocks: list[tuple[str, Any]], title: str = "") -> str:
    """The text without any form.

    Args:
        blocks (list[tuple[str, Any]]): From ``parse``.
        title (str): The title. Defaults to ``''``.

    Returns:
        str: Text.
    """
    out, n = [], 0
    for k, v in _headed(blocks, title):
        n = n + 1 if k == "num" else 0
        if k[0] == "h":
            t = _plain(v)
            out.append(f"\n{t}\n{('=' if k == 'h1' else '-') * min(70, len(t))}")
        elif k == "table":
            rows = [[_plain(str(c)) for c in r] for r in v]
            wide = [max((len(r[i]) for r in rows if i < len(r)), default=0) for i in range(max(map(len, rows)))]
            out.append("\n".join("  ".join(c.ljust(w) for c, w in zip(r, wide)).rstrip() for r in rows))
        else:
            out.append({"li": "- ", "num": f"{n}. "}.get(k, "") + (v if k == "code" else _plain(v)))
    text = ""
    for i, x in enumerate(out):
        both = i and re.match(r"- |\d+\. ", x) and re.match(r"- |\d+\. ", out[i - 1])
        text += ("\n" if both else "\n\n" if i else "") + x
    return text.strip() + "\n"


def markdown(blocks: list[tuple[str, Any]], title: str = "") -> str:
    """The blocks as Markdown again.

    Args:
        blocks (list[tuple[str, Any]]): From ``parse``.
        title (str): The title. Defaults to ``''``.

    Returns:
        str: The blocks as Markdown again.
    """
    out, last, n = "", "", 0
    for k, v in _headed(blocks, title):
        n = n + 1 if k == "num" else 0
        if k == "table":
            w = max(map(len, v))
            rows = ["| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in [*r, *[""] * (w - len(r))]) + " |" for r in v]
            t = "\n".join([rows[0], "|" + " --- |" * w, *rows[1:]])
        else:
            t = {"h1": "# ", "h2": "## ", "h3": "### ", "li": "- ", "num": f"{n}. ", "q": "> "}.get(k, "") + v if k != "code" else f"```\n{v}\n```"
        out += ("\n" if last == k in ("li", "num") else "\n\n" if out else "") + t
        last = k
    return out + "\n"


def _rtf(blocks: list[tuple[str, Any]], title: str) -> str:
    """Rich text.

    Args:
        blocks (list[tuple[str, Any]]): From ``parse``.
        title (str): The title.

    Returns:
        str: The text.
    """
    def t(s: str) -> str:
        """Escape a line.

        Args:
            s (str): Markdown.

        Returns:
            str: RTF.
        """
        s = re.sub(r"([\\{}])", r"\\\1", s)
        s = re.sub(r"(?<![\w*])\*([^*\s][^*]*)\*(?![\w*])", r"{\\i \1}", re.sub(r"\*\*(.+?)\*\*", r"{\\b \1}", s))
        units = s.encode("utf-16-le")
        return "".join(chr(c) if c < 128 else f"\\u{c - 65536 if c > 32767 else c}?" for c in (int.from_bytes(units[i:i + 2], "little") for i in range(0, len(units), 2)))
    out, n = [r"{\rtf1\ansi\deff0{\fonttbl{\f0 Calibri;}{\f1 Consolas;}}\fs22"], 0
    for k, v in _headed(blocks, title):
        n = n + 1 if k == "num" else 0
        if k[0] == "h":
            out.append(rf"{{\pard\sb200\sa100\b\fs{ {'h1': 40, 'h2': 30, 'h3': 25}[k]} {t(v)}\par}}")
        elif k == "table":
            w = max(map(len, v))
            for r in v:
                out.append(r"\trowd" + "".join(rf"\cellx{9000 // w * (i + 1)}" for i in range(w)) + "".join(rf"\pard\intbl {t(str(c))}\cell" for c in [*r, *[""] * (w - len(r))]) + r"\row")
        else:
            out.append(rf"{{\pard\sa100{' ' + chr(92) + 'f1' if k == 'code' else ''} {'- ' if k == 'li' else f'{n}. ' if k == 'num' else ''}{t(v).replace(chr(10), chr(92) + 'line ')}\par}}")
    return "\n".join(out) + "}"


def _odt(blocks: list[tuple[str, Any]], title: str, path: Path) -> None:
    """An OpenDocument text.

    Args:
        blocks (list[tuple[str, Any]]): From ``parse``.
        title (str): The title.
        path (Path): Where to.
    """
    e = lambda s: re.sub(r"\*\*(.+?)\*\*", r'<text:span text:style-name="B">\1</text:span>', html.escape(re.sub(r"(?<![\w*])\*([^*\s][^*]*)\*(?![\w*])", r"\1", str(s)))).replace("\n", "<text:line-break/>")     # noqa: E731
    out = []
    for k, v in _headed(blocks, title):
        if k[0] == "h":
            out.append(f'<text:h text:outline-level="{k[1]}" text:style-name="H{k[1]}">{e(v)}</text:h>')
        elif k == "table":
            w = max(map(len, v))
            out.append(f'<table:table><table:table-column table:number-columns-repeated="{w}"/>' + "".join("<table:table-row>" + "".join(f'<table:table-cell table:style-name="C"><text:p>{e(c)}</text:p></table:table-cell>' for c in [*r, *[""] * (w - len(r))]) + "</table:table-row>" for r in v) + "</table:table>")
        elif k in ("li", "num"):
            out.append(f"<text:list><text:list-item><text:p>{e(v)}</text:p></text:list-item></text:list>")
        else:
            out.append(f"<text:p>{e(v)}</text:p>")
    ns = " ".join(f'xmlns:{a}="urn:oasis:names:tc:opendocument:xmlns:{b}:1.0"' for a, b in (("office", "office"), ("text", "text"), ("table", "table"), ("style", "style"), ("fo", "xsl-fo-compatible")))
    heads = "".join(f'<style:style style:name="H{i}" style:family="paragraph"><style:text-properties fo:font-size="{s}pt" fo:font-weight="bold"/></style:style>' for i, s in ((1, 22), (2, 16), (3, 13)))
    body = f'<?xml version="1.0" encoding="UTF-8"?><office:document-content {ns} office:version="1.2"><office:automatic-styles>{heads}<style:style style:name="B" style:family="text"><style:text-properties fo:font-weight="bold"/></style:style><style:style style:name="C" style:family="table-cell"><style:table-cell-properties fo:border="0.5pt solid #999999" fo:padding="1.5mm"/></style:style></office:automatic-styles><office:body><office:text>{"".join(out)}</office:text></office:body></office:document-content>'
    kind = "application/vnd.oasis.opendocument.text"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("mimetype", kind, zipfile.ZIP_STORED)
        z.writestr("content.xml", body)
        z.writestr("META-INF/manifest.xml", f'<?xml version="1.0" encoding="UTF-8"?><manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" manifest:version="1.2"><manifest:file-entry manifest:full-path="/" manifest:media-type="{kind}"/><manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/></manifest:manifest>')


def _epub(blocks: list[tuple[str, Any]], title: str, path: Path) -> None:
    """An e-book with a chapter for each main heading.

    Args:
        blocks (list[tuple[str, Any]]): From ``parse``.
        title (str): The title.
        path (Path): Where to.
    """
    import uuid

    from ebooklib import epub
    b = epub.EpubBook()
    b.set_identifier(uuid.uuid4().hex)
    b.set_title(title)
    b.set_language("en")
    parts: list[tuple[str, list]] = []
    for k, v in blocks:
        if k in ("h1", "h2"):
            if k == "h1" and v == title and not parts:
                continue
            parts.append((v, []))
        if not parts:
            parts.append((title, []))
        parts[-1][1].append((k, v))
    made = []
    for i, (name, rows) in enumerate(parts, 1):
        c = epub.EpubHtml(title=name, file_name=f"part{i}.xhtml", lang="en")
        c.content = f"<html><body>{as_html(rows)}</body></html>"
        b.add_item(c)
        made.append(c)
    b.toc, b.spine = made, ["nav", *made]
    b.add_item(epub.EpubNcx())
    b.add_item(epub.EpubNav())
    epub.write_epub(str(path), b)


def write(text: str, title: str, path: Path) -> str:
    """Write a text in the form that the ending of the file asks for.

    Args:
        text (str): Simple Markdown.
        title (str): The title.
        path (Path): Where to; its ending is one of ``KINDS``.

    Returns:
        str: Its extent, such as "4 pages"; "" when that says nothing.

    Raises:
        ValueError: For another ending, and without any text.
    """
    blocks, kind = parse(text), path.suffix[1:].lower()
    if not blocks:
        raise ValueError("There is no text to put in")
    if kind == "pdf":
        n = pdf(blocks, title, path)
        return f"{n} page{'s' * (n != 1)}"
    if kind == "pptx":
        return f"{slides(blocks, title, path)} slides"
    if kind == "docx":
        word(blocks, title, path)
    elif kind == "odt":
        _odt(blocks, title, path)
    elif kind == "epub":
        _epub(blocks, title, path)
    elif kind in KINDS:
        path.write_text({"html": page, "md": markdown, "txt": plain, "tex": latex, "rtf": _rtf}[kind](blocks, title), encoding="utf-8")
    else:
        raise ValueError(f"I can't write a text as .{kind}. I can make {', '.join(KINDS)}")
    return ""


class _Reader(HTMLParser):
    """Turns HTML into Markdown."""

    def __init__(self) -> None:
        """Begin with nothing."""
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._now, self._mark, self._off, self._row, self._cell, self._pre = "", "", 0, None, False, False
        self._lists: list[str] = []

    def _end(self) -> None:
        """Finish a line."""
        t = self._now.strip("\n") if self._pre else " ".join(self._now.split())
        if self._cell:
            return
        if t and t not in ("**", "****"):
            self.out.append(self._mark + t)
        self._now, self._mark = "", ""

    def handle_starttag(self, tag: str, attrs: list) -> None:
        """A tag opens.

        Args:
            tag (str): Its name.
            attrs (list): Unused.
        """
        if tag in ("script", "style", "nav", "head", "template"):
            self._off += 1
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self._end()
            self._mark = "#" * min(3, int(tag[1])) + " "
        elif tag in ("ul", "ol"):
            self._end()
            self._lists.append(tag)
        elif tag == "li":
            self._end()
            self._mark = "1. " if self._lists and self._lists[-1] == "ol" else "- "
        elif tag == "tr":
            self._end()
            self._row = []
        elif tag in ("td", "th"):
            self._now, self._cell = "", True
        elif tag == "pre":
            self._end()
            self._pre = True
            self.out.append("```")
        elif tag == "blockquote":
            self._end()
            self._mark = "> "
        elif tag in ("p", "div", "section", "article", "br", "table") and not (tag == "p" and self._mark):
            self._now += " " if self._cell else ""
            self._end()
        elif tag in ("b", "strong") and not self._mark.startswith("#") and not self._pre:
            self._now += "**"

    def handle_endtag(self, tag: str) -> None:
        """A tag closes.

        Args:
            tag (str): Its name.
        """
        if tag in ("script", "style", "nav", "head", "template"):
            self._off = max(0, self._off - 1)
        elif tag in ("td", "th"):
            if self._row is not None:
                self._row.append(" ".join(self._now.split()).replace("|", "/"))
            self._now, self._cell = "", False
        elif tag == "tr" and self._row is not None:
            if any(self._row):
                self.out.append("| " + " | ".join(self._row) + " |")
            self._row = None
        elif tag == "pre":
            self._end()
            self._pre = False
            self.out.append("```")
        elif tag in ("ul", "ol"):
            self._end()
            self._lists = self._lists[:-1]
        elif tag in ("p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "section", "article"):
            self._end()
        elif tag in ("b", "strong") and not self._mark.startswith("#") and not self._pre:
            self._now += "**"

    def handle_data(self, data: str) -> None:
        """Words.

        Args:
            data (str): Them.
        """
        if not self._off:
            self._now += data


def from_html(source: str) -> str:
    """The text of a web page as Markdown.

    Args:
        source (str): HTML.

    Returns:
        str: Markdown.
    """
    r = _Reader()
    r.feed(source)
    r.close()
    r._end()
    lines, out = r.out, ""
    for i, x in enumerate(lines):
        tight = i and x[:2] == lines[i - 1][:2] and x[:2] in ("- ", "1.", "| ")
        out += ("\n" if tight or not i else "\n\n") + x
    return out.strip() + "\n"


def _read_docx(p: Path) -> str:
    """A Word document as Markdown.

    Args:
        p (Path): The file.

    Returns:
        str: Markdown.
    """
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    d, out = docx.Document(str(p)), []
    for el in d.element.body.iterchildren():
        if el.tag.endswith("}p"):
            q = Paragraph(el, d)
            name, t = (q.style.name if q.style is not None else ""), "".join(f"**{r.text}**" if r.bold and r.text.strip() else r.text for r in q.runs) or q.text
            if t.strip():
                h = re.fullmatch(r"Heading (\d)", name)
                out.append((f"{'#' * min(3, int(h[1]))} {q.text}" if h else f"# {q.text}" if name == "Title" else f"- {t}" if "Bullet" in name else f"1. {t}" if "Number" in name else t).strip())
        elif el.tag.endswith("}tbl"):
            out.append("\n".join("| " + " | ".join(" ".join(c.text.split()).replace("|", "/") for c in r.cells) + " |" for r in Table(el, d).rows))
    return "\n\n".join(out)


def _read_pdf(p: Path) -> str:
    """The words of a PDF; larger lines become headings.

    Args:
        p (Path): The file.

    Returns:
        str: Markdown.

    Raises:
        ValueError: When it is locked, or only pictures.
    """
    from collections import Counter

    import fitz
    with fitz.open(p) as d:
        if d.needs_pass:
            raise ValueError(f"{p.name} has a password")
        rows, sizes = [], Counter()
        for pg in d:
            for b in pg.get_text("dict")["blocks"]:
                spans = [s for ln in b.get("lines", []) for s in ln["spans"]]
                t = " ".join("".join(s["text"] for s in ln["spans"]).strip() for ln in b.get("lines", []))
                if t.strip():
                    big = round(max(s["size"] for s in spans))
                    sizes[big] += len(t)
                    t = " ".join(t.split()).translate({0xFB00: "ff", 0xFB01: "fi", 0xFB02: "fl", 0xFB03: "ffi", 0xFB04: "ffl"})
                    rows.append((big, re.sub(r"(\w)- (?=[a-z])", r"\1", t)))
    if not rows:
        raise ValueError(f"{p.name} holds only pictures of text. Say \"read the text in {p.name}\" for that")
    usual = sizes.most_common(1)[0][0]
    return "\n\n".join((f"{'#' if s >= usual * 1.6 else '##'} {t}" if s >= usual * 1.2 and len(t) < 120 else re.sub(r"^[•●▪]\s*", "- ", t)) for s, t in rows if not re.fullmatch(r"\d+(?: / \d+)?", t))


def read(p: Path) -> str:
    """The text of a document as Markdown.

    Args:
        p (Path): The file; its ending is one of ``READS``.

    Returns:
        str: Markdown.

    Raises:
        ValueError: When it can't be read or holds no text.
    """
    kind = p.suffix[1:].lower()
    if kind == "docx":
        t = _read_docx(p)
    elif kind == "pdf":
        t = _read_pdf(p)
    elif kind == "pptx":
        from pptx import Presentation
        out = []
        for i, s in enumerate(Presentation(str(p)).slides, 1):
            head = s.shapes.title.text.strip() if s.shapes.title is not None else ""
            out.append(f"## {head or f'Slide {i}'}")
            for sh in s.shapes:
                if sh.has_text_frame and sh.shape_id != (s.shapes.title.shape_id if s.shapes.title is not None else -1):
                    out += [f"- {q.text.strip()}" for q in sh.text_frame.paragraphs if q.text.strip()]
                elif getattr(sh, "has_table", False) and sh.has_table:
                    out.append("\n".join("| " + " | ".join(c.text for c in r.cells) + " |" for r in sh.table.rows))
        t = "\n\n".join(out)
    elif kind == "epub":
        with zipfile.ZipFile(p) as z:
            order = [n for n in z.namelist() if re.search(r"\.x?html?$", n, re.I) and not re.search(r"nav\.|toc", n, re.I)]
            opf = next((n for n in z.namelist() if n.endswith(".opf")), "")
            if opf:
                src = z.read(opf).decode("utf-8", "replace")
                at = {m[1]: re.search(r'href="([^"]+)"', m[0])[1] for m in re.finditer(r'<item\b[^>]*?\bid="([^"]+)"[^>]*>', src) if 'href="' in m[0]}          # type: ignore[index]
                names = [f"{opf.rpartition('/')[0]}/{at[i]}".lstrip("/") for i in re.findall(r'idref="([^"]+)"', src) if i in at]
                order = [n for n in names if n in z.namelist() and not re.search(r"nav\.|toc", n, re.I)] or order
            t = "\n\n".join(from_html(z.read(n).decode("utf-8", "replace")) for n in order)
    elif kind == "odt":
        with zipfile.ZipFile(p) as z:
            x = z.read("content.xml").decode("utf-8", "replace")
        x = re.sub(r'<text:h [^>]*outline-level="(\d)"[^>]*>(.*?)</text:h>', lambda m: f"<h{min(3, int(m[1]))}>{m[2]}</h{min(3, int(m[1]))}>", x, flags=re.S)
        for a, b in (("text:p", "p"), ("text:list-item", "li"), ("table:table-row", "tr"), ("table:table-cell", "td")):
            x = re.sub(rf"<{a}\b[^>]*?(/?)>", rf"<{b}>", x).replace(f"</{a}>", f"</{b}>")
        t = from_html(re.sub(r"</?(?:text|table|office|style|draw|fo)[^>]*>", "", x[x.find("<office:body"):]))
    else:
        raw = p.read_text(encoding="utf-8-sig", errors="replace")
        if kind in ("html", "htm"):
            t = from_html(raw)
        elif kind == "rtf":
            raw = re.sub(r"\{\\(?:fonttbl|colortbl|stylesheet|info|\*)(?:[^{}]|\{[^{}]*\})*\}", "", raw)
            raw = re.sub(r"\\u(-?\d+)\??", lambda m: chr(int(m[1]) % 65536), re.sub(r"\\'([0-9a-f]{2})", lambda m: bytes.fromhex(m[1]).decode("cp1252", "replace"), raw))
            raw = raw.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
            raw = re.sub(r"\\([{}\\])", lambda m: chr(0xE000 + ord(m[1])), raw)
            raw = re.sub(r"\\[a-z]+-?\d* ?|[{}]", "", re.sub(r"\\(?:par|row)\b ?", "\n\n", re.sub(r"\\line ?", "\n", re.sub(r"\\cell\b ?", "  ", raw))))
            t = re.sub(r"\n{3,}", "\n\n", re.sub("[\ue000-\ue0ff]", lambda m: chr(ord(m[0]) - 0xE000), raw)).strip()
        elif kind == "ipynb":
            import json
            t = "\n\n".join(s if c["cell_type"] == "markdown" else f"```\n{s}\n```" for c in json.loads(raw).get("cells", []) for s in ("".join(c["source"]),))
        elif kind in ("srt", "vtt"):
            t = "\n".join(x for x in raw.splitlines() if x.strip() and not re.fullmatch(r"\d+|WEBVTT.*|[\d:.,]+ --> .*", x.strip()))
        elif kind in ("txt", "log"):
            t = re.sub(r"(?m)^([#>])", r"\\\1", raw) if kind == "log" else raw
        elif kind in ("md", "tex"):
            t = raw
        else:
            raise ValueError(f"I can't read the text of a .{kind} file")
    if not t.strip():
        raise ValueError(f"{p.name} has no text in it")
    return t
