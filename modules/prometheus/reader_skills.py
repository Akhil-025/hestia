"""
modules/prometheus/reader_skills.py

Taking things out of the web and keeping them: articles to read later (also as an e-book), tables and lists as spreadsheets,
the files a page offers, and the right minute of a video.
"""
from __future__ import annotations

import html
import re
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote, urlsplit

from core import api_hub as hub
from core.book import book
from core.local_files import new
from core.skills import Skills, confirm, listed, plural
from modules.prometheus import web
from modules.prometheus.nav.extract import Page, parse_html, parse_pdf

SKILLS = Skills("prometheus")
_PACE = 230                                                    # words a minute
_FILES = {"pdf": ("pdf",), "picture": ("jpg", "jpeg", "png", "webp", "gif", "svg"), "image": ("jpg", "jpeg", "png", "webp", "gif", "svg"), "document": ("pdf", "docx", "doc", "odt", "rtf", "epub"), "spreadsheet": ("xlsx", "xls", "csv", "ods"), "slide": ("pptx", "ppt", "odp"), "presentation": ("pptx", "ppt", "odp"),
          "cad file": ("step", "stp", "stl", "iges", "igs", "dxf", "dwg", "3mf", "sldprt"), "model": ("step", "stp", "stl", "3mf", "obj"), "audio file": ("mp3", "ogg", "wav", "m4a", "flac"), "zip": ("zip", "7z", "tar", "gz", "rar"), "file": ("pdf", "docx", "xlsx", "csv", "pptx", "zip", "step", "stl", "dxf", "txt", "epub")}


def article(url: str) -> Page:
    """The readable part of an address.

    Args:
        url (str): The address.

    Returns:
        Page: Title and text.

    Raises:
        ValueError: When there is nothing to read.
    """
    got = web.load(url, largest=20_000_000 if url.lower().split("?")[0].endswith(".pdf") else web.LARGEST)
    p = parse_pdf(got.body, got.url) if got.body[:5] == b"%PDF-" else parse_html(got.text, got.url)
    if len(p.text) < 200:
        raise ValueError(f"I find hardly any text at {web.host(url)}. It may need a sign-in or build its text with scripts")
    p.title = p.title or web.host(url)
    return p


def _minutes(text: str) -> int:
    """How long it takes to read.

    Args:
        text (str): The text.

    Returns:
        int: Minutes, at least 1.
    """
    return max(1, round(len(text.split()) / _PACE))


@SKILLS.add("prometheus_read_later", r"(?:save|keep|store|bookmark) (?:this |the )?(?:page |article |link )?(?P<u>\S+\.\S+?)(?: (?:for later|to read(?: later)?|to my reading list|offline))", r"read (?P<u2>\S+\.\S+) later", r"add (?P<u3>\S+\.\S+) to my (?:saved pages|articles)")
def read_later(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Keep an article with its text, so that it can be read without the internet and after the page is gone.

    Say, for example: "save https://example.com/article for later".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``u`` is the address.

    Returns:
        tuple[str, dict]: What was kept.
    """
    p = article(web.address(m.get("u") or m.get("u2") or m.get("u3") or text))
    b = book("prometheus")
    old = next((r for r in b.all("saved") if r["url"] == p.url), None)
    n = old["id"] if old else 0
    if old:
        b.change(n, name=p.title[:200], text=p.text[:400_000], read=False)
    else:
        n = b.add("saved", p.title[:200], url=p.url, text=p.text[:400_000], by=p.author, read=False)
    return f"Saved as {n}: {p.title} ({plural(_minutes(p.text), 'minute')}). It stays readable without the internet.", {"id": n, "title": p.title, "minutes": _minutes(p.text)}


@SKILLS.add("prometheus_saved_pages", r"(?:show|list|what are|which are)(?: me)? (?:my |the )?(?:saved|kept) (?:pages|articles)(?: about (?P<q>.+))?", r"what (?:can|could|should) i read in (?P<n>\d+) minutes?")
def saved_pages(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """What waits to be read, or what fits into some minutes.

    Say, for example: "show my saved pages".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``q`` is a word, ``n`` the minutes.

    Returns:
        tuple[str, dict]: The list.
    """
    rows = [r for r in book("prometheus").all("saved") if not r.get("read")]
    if m.get("q"):
        rows = [r for r in rows if m["q"].lower() in (r["name"] + " " + r["text"]).lower()]
    if m.get("n"):
        rows = sorted((r for r in rows if _minutes(r["text"]) <= int(m["n"])), key=lambda r: -_minutes(r["text"]))
    if not rows:
        return "Nothing" + (f" about {m['q']}" if m.get("q") else f" that fits into {m['n']} minutes" if m.get("n") else "") + " is waiting to be read. Say \"save\", an address and \"for later\".", {"pages": []}
    return "\n".join(f"- {r['id']}: {r['name']} ({web.host(r['url'])}, {plural(_minutes(r['text']), 'minute')})" for r in rows[:25]) + "\nSay \"read saved page\" and the number, or \"make an e-book of my saved pages\".", {"pages": [{"id": r["id"], "title": r["name"], "url": r["url"], "minutes": _minutes(r["text"])} for r in rows]}


@SKILLS.add("prometheus_saved_read", r"(?:read|open)(?: me)? (?:the )?saved (?:page|article) (?P<n>\d+)", r"(?P<done>(?:i(?:'ve| have) read|mark|delete|remove)) (?:the )?saved (?:page|article) (?P<n2>\d+)(?: as read)?")
def saved_read(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Read a kept article, or tick it off.

    Say, for example: "read saved page 3".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``n`` is its number.

    Returns:
        tuple[str, dict]: Its text.

    Raises:
        ValueError: When there is none with that number.
    """
    n = int(m.get("n") or m.get("n2") or 0)
    b = book("prometheus")
    r = next((x for x in b.all("saved") if x["id"] == n), None)
    if not r:
        raise ValueError("There is no saved page with that number. Say \"show my saved pages\"")
    if m.get("done"):
        if re.match(r"delete|remove", m["done"], re.I):
            b.drop(n)
            return f"Deleted {r['name']}.", {"id": n}
        b.change(n, read=True)
        return f"Ticked off {r['name']}.", {"id": n}
    b.change(n, read=True)
    return f"{r['name']}\n{r['url']}\n\n{r['text'][:12_000]}" + ("\n…" if len(r["text"]) > 12_000 else ""), {"id": n, "title": r["name"]}


def epub(title: str, chapters: list[dict]) -> Path:
    """Write an e-book that phones, tablets and readers open.

    Args:
        title (str): Its title.
        chapters (list[dict]): ``name``, ``text`` and ``url`` each.

    Returns:
        Path: The file.
    """
    esc = lambda t: html.escape(re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", t))
    path, uid = new("prometheus", f"{title}.epub"), str(uuid.uuid4())
    page = lambda head, body: f'<?xml version="1.0" encoding="utf-8"?><!DOCTYPE html><html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><head><title>{esc(head)}</title><style>body{{line-height:1.5}}h1{{font-size:1.4em}}.from{{color:#666;font-size:.85em}}</style></head><body>{body}</body></html>'
    n = range(1, len(chapters) + 1)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(zipfile.ZipInfo("mimetype"), "application/epub+zip")                 # first and not packed, as the format asks
        z.writestr("META-INF/container.xml", '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="book.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("nav.xhtml", page("Contents", '<nav epub:type="toc"><h1>Contents</h1><ol>' + "".join(f'<li><a href="c{i}.xhtml">{esc(c["name"])}</a></li>' for i, c in zip(n, chapters)) + "</ol></nav>"))
        for i, c in zip(n, chapters):
            z.writestr(f"c{i}.xhtml", page(c["name"], f"<h1>{esc(c['name'])}</h1><p class=\"from\">{esc(c['url'])}</p>" + "".join(f"<p>{esc(p.strip())}</p>" for p in c["text"].split("\n") if p.strip())))
        z.writestr("book.opf", f'<?xml version="1.0" encoding="utf-8"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:identifier id="id">urn:uuid:{uid}</dc:identifier><dc:title>{esc(title)}</dc:title><dc:language>en</dc:language><meta property="dcterms:modified">{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}</meta></metadata><manifest><item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
                   + "".join(f'<item id="c{i}" href="c{i}.xhtml" media-type="application/xhtml+xml"/>' for i in n) + "</manifest><spine>" + "".join(f'<itemref idref="c{i}"/>' for i in n) + "</spine></package>")
    return path


@SKILLS.add("prometheus_make_ebook", r"(?:make|create|build) (?:me )?an? (?:e-?book|epub) (?:of|from|with) (?P<w>.+)", r"turn (?P<w2>.+) into an? (?:e-?book|epub)")
def make_ebook(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """An e-book from saved pages or from addresses.

    Say, for example: "make an e-book of my saved pages".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``w`` says from what.

    Returns:
        tuple[str, dict]: The file.

    Raises:
        ValueError: When there is nothing to put in.
    """
    what = m.get("w") or m.get("w2") or text
    urls = [web.public(u[0].rstrip(".,;")) for u in web.URL.finditer(what)][:30]
    if urls:
        rows = [{"name": p.title, "text": p.text, "url": p.url} for p in map(article, urls)]
    else:
        q = re.search(r"about (.+)", what, re.I)
        rows = [r for r in book("prometheus").all("saved") if not q or q[1].lower() in (r["name"] + r["text"]).lower()]
    if not rows:
        raise ValueError("There are no saved pages for that. Save some first, or give me the addresses")
    p = epub(rows[0]["name"][:60] if len(rows) == 1 else f"Saved pages {time.strftime('%d %B %Y')}", rows)
    return f"Here is your e-book with {plural(len(rows), 'chapter')}, about {plural(sum(_minutes(r['text']) for r in rows), 'minute')} of reading: {p}", {"file": str(p), "chapters": [r["name"] for r in rows]}


def grid(table: Any) -> list[list[str]]:
    """An HTML table as rows, with joined cells filled in.

    Args:
        table (Any): The element.

    Returns:
        list[list[str]]: The cells.
    """
    out: list[list[str]] = []
    held: dict[tuple[int, int], str] = {}
    trs = [r for r in table.iter("tr") if next(r.iterancestors("table"), None) is table]
    for y, tr in enumerate(trs[:5000]):
        row, x = [], 0
        for cell in [c for c in tr if c.tag in ("td", "th")]:
            while (y, x) in held:
                row.append(held.pop((y, x)))
                x += 1
            t = re.sub(r"\s*\[(?:\d+|[a-z]|edit)\]", "", web.words(cell))
            num = lambda k: min(60, max(1, int(cell.get(k)))) if str(cell.get(k) or "").isdigit() else 1
            for _ in range(num("colspan")):
                row.append(t)
                for d in range(1, num("rowspan")):
                    held[(y + d, x)] = t
                x += 1
        while (y, x) in held:
            row.append(held.pop((y, x)))
            x += 1
        if any(row):
            out.append(row)
    wide = max((len(r) for r in out), default=0)
    return [r + [""] * (wide - len(r)) for r in out]


def value(t: str) -> Any:
    """A cell as a number when it is one.

    Args:
        t (str): Its text.

    Returns:
        Any: A number or the text.
    """
    s = t.replace("\u2212", "-").replace("\xa0", " ").strip()
    if re.fullmatch(r"-?\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|-?\d+(?:\.\d+)?", s) and not re.fullmatch(r"0\d+", s):
        return float(s.replace(",", "")) if "." in s else int(s.replace(",", ""))
    return "'" + t if t[:1] in "=@" else t                                # a cell from the web must never become a formula


def workbook(name: str, sheets: list[tuple[str, list[list[Any]]]]) -> Path:
    """Write tables to a spreadsheet.

    Args:
        name (str): The file's name without its ending.
        sheets (list[tuple[str, list[list[Any]]]]): Names and rows; the first row holds the headings.

    Returns:
        Path: The file.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter
    wb = Workbook()
    wb.remove(wb.active)
    for i, (title, rows) in enumerate(sheets, 1):
        ws = wb.create_sheet(re.sub(r"[\[\]:*?/\\]", " ", title)[:28].strip() or f"Table {i}")
        for r in rows:
            ws.append([value(c) if isinstance(c, str) else c for c in r])
        for c in ws[1]:
            c.font = Font(bold=True)
        ws.freeze_panes = "A2"
        for x in range(1, ws.max_column + 1):
            ws.column_dimensions[get_column_letter(x)].width = min(60, max(9, 2 + max((len(str(r[x - 1])) for r in rows[:200] if len(r) >= x), default=8)))
    p = new("prometheus", f"{name}.xlsx")
    wb.save(p)
    return p


@SKILLS.add("prometheus_table_grab", r"(?:get|take|grab|extract|save|pull|copy|download)(?: me)? (?:the |all |all the )?tables?(?: \d+)? (?:from|on|in|of|at) (?P<u>\S+\.\S+)(?: (?:as|to|into) .+)?")
def table_grab(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """The tables of a page as a spreadsheet, numbers as numbers.

    Say, for example: "get the tables from https://en.wikipedia.org/wiki/List_of_bridges".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``u`` is the address.

    Returns:
        tuple[str, dict]: The file and what is in it.

    Raises:
        ValueError: When the page has none.
    """
    got = web.load(web.address(m.get("u") or text))
    sheets = []
    for t in web.tree(got).iter("table"):
        rows = grid(t)
        if len(rows) >= 2 and len(rows[0]) >= 2:
            cap = t.find("caption")
            before = [h for h in t.xpath("preceding::*[self::h2 or self::h3][1]")]
            sheets.append((f"{len(sheets) + 1} " + (web.words(cap) if cap is not None else web.words(before[0]) if before else "Table"), rows))
    if not sheets:
        raise ValueError("That page has no tables I can read. If it shows a list of things instead, say \"collect the list from\" and the address")
    pick = re.search(r"\btable (\d+)\b", text)
    if pick:
        if not 0 < int(pick[1]) <= len(sheets):
            raise ValueError(f"That page has {plural(len(sheets), 'table')}")
        sheets = [sheets[int(pick[1]) - 1]]
    p = workbook(web.host(got.url), sheets[:30])
    return f"{plural(len(sheets), 'table')} from {web.host(got.url)}: {p}\n" + "\n".join(f"- {n}: {len(r) - 1} rows, {listed([str(c)[:25] for c in r[0][:5] if c])}" for n, r in sheets[:8]), {"file": str(p), "tables": [{"name": n, "rows": len(r) - 1} for n, r in sheets]}


_PRICE = re.compile(r"(?:₹|Rs\.?|INR|\$|€|£)\s?\d[\d,]*(?:\.\d{1,2})?", re.I)


def repeated(doc: Any) -> list[dict]:
    """The things a page lists: the group of look-alike blocks that says the most.

    Args:
        doc (Any): The page.

    Returns:
        list[dict]: ``title``, ``link``, ``price`` and ``about`` of each, as far as they are there.
    """
    best: list[Any] = []
    weight = 0.0
    for parent in doc.iter("ul", "ol", "div", "section", "tbody", "main", "article"):
        kin: dict[tuple, list] = {}
        for c in parent:
            if isinstance(c.tag, str) and c.tag not in ("script", "style", "option"):
                kin.setdefault((c.tag, " ".join(sorted((c.get("class") or "").split())[:2])), []).append(c)
        for group in kin.values():
            if len(group) < 4:
                continue
            full = [g for g in group if g.xpath("self::a[@href] | .//a[@href]") and len(web.words(g)) >= 15]
            if len(full) < 4 or next(iter(parent.iterancestors("nav", "footer", "header")), None) is not None:
                continue
            sizes = [min(400, len(web.words(g))) for g in full[:60]]
            w = sum(sizes) * (1.5 if sum(bool(_PRICE.search(web.words(g))) for g in full) > len(full) / 2 else 1)
            if w > weight:
                best, weight = full, w
    rows = []
    for g in best[:300]:
        links = g.xpath("self::a[@href] | .//a[@href]")
        heads = g.xpath(".//h1 | .//h2 | .//h3 | .//h4")
        a = max(links, key=lambda x: (len(web.words(x)) if len(web.words(x)) < 200 else 0))
        title = web.words(heads[0]) if heads and web.words(heads[0]) else web.words(a) or a.get("title") or ""
        whole = web.words(g)
        price = _PRICE.search(whole)
        if title:
            rows.append({"title": title[:200], "link": a.get("href"), "price": price[0] if price else "", "about": whole.replace(title, "", 1).strip()[:300]})
    return rows


@SKILLS.add("prometheus_collect", r"(?:collect|gather|extract|scrape) (?:the |all |all the )?(?:list|items|things|products|entries|results|articles|listings)(?: (?:and|with) .+?)? (?:from|on|at|of) (?P<u>\S+\.\S+)(?: (?:as|to|into) .+)?")
def collect(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Any page that lists things, as a spreadsheet; follows "next" up to five pages.

    Say, for example: "collect the products from https://shop.example.com/drills".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``u`` is the address.

    Returns:
        tuple[str, dict]: The file and the first rows.

    Raises:
        ValueError: When the page lists nothing.
    """
    url: Optional[str] = web.address(m.get("u") or text)
    first, rows, seen = web.host(url or ""), [], set()
    pages = 0
    while url and pages < 5 and url not in seen:
        seen.add(url)
        try:
            doc = web.tree(web.load(url))
        except ValueError:
            if not rows:
                raise
            break
        pages += 1
        fresh = [r for r in repeated(doc) if r["link"] not in {x["link"] for x in rows}]
        rows += fresh
        nexts = doc.xpath("//link[@rel='next']/@href | //a[@rel='next']/@href") or [a.get("href") for a in doc.xpath("//a[@href]") if re.fullmatch(r"(?:next(?: page)?|older(?: posts)?)\s*[›»→>]*|[›»→]", web.words(a), re.I)]
        url = next((n for n in nexts if n.startswith("http") and web.host(n) == first), None) if fresh else None
        time.sleep(0.6 if url else 0)
    if len(rows) < 3:
        raise ValueError("I can't make out a list on that page. It may be built by scripts; opening it in the browser and asking about it may work")
    keep = [k for k in ("title", "price", "link", "about") if any(r[k] for r in rows)]
    p = workbook(f"{first} list", [(first, [[k.capitalize() for k in keep]] + [[r[k] for k in keep] for r in rows])])
    return f"{len(rows)} things from {plural(pages, 'page')} of {first}: {p}\n" + "\n".join(f"- {r['title'][:90]}" + (f", {r['price']}" if r["price"] else "") for r in rows[:6]), {"file": str(p), "rows": rows[:100]}


@SKILLS.add("prometheus_page_files", r"(?:download|get|fetch|save|list|find) (?:all |the |all the |every )?(?P<k>pdfs?|pictures?|images?|documents?|spreadsheets?|slides?|presentations?|cad files?|models?|audio files?|zips?|files?) (?:from|on|at|of|in) (?P<u>\S+\.\S+)")
def page_files(engine: Any, text: str, m: dict) -> Any:
    """List the files a page offers and, after a yes, fetch them.

    Say, for example: "download all pdfs from https://example.com/papers".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``k`` is the kind, ``u`` the address.

    Returns:
        Any: The list with a question, or where the files are.

    Raises:
        ValueError: When there are none.
    """
    got = web.load(web.address(m.get("u") or text))
    kind = re.sub(r"s$", "", (m.get("k") or "file").lower())
    ends = _FILES.get(kind, _FILES["file"])
    doc = web.tree(got)
    found = doc.xpath("//a/@href") + (doc.xpath("//img/@src") if kind in ("picture", "image") else [])
    urls = list(dict.fromkeys(u.split("#")[0] for u in found if u.startswith("http") and urlsplit(u).path.lower().rsplit(".", 1)[-1] in ends))[:60]
    if not urls:
        raise ValueError(f"I see no {kind}s linked on that page")
    names = [unquote(urlsplit(u).path.rsplit("/", 1)[-1]) for u in urls]
    if re.match(r"\s*(?:list|find)\b", text, re.I):
        return f"{plural(len(urls), kind)} on that page:\n" + "\n".join(f"- {n}: {u}" for n, u in list(zip(names, urls))[:30]), {"files": urls}
    if not m.get("sure"):
        return confirm("prometheus_page_files", {"k": m.get("k", "file"), "u": got.url}, f"There {'is' if len(urls) == 1 else 'are'} {plural(len(urls), kind)} on that page: {listed(names[:5])}{' and more' if len(names) > 5 else ''}. I'll download {'it' if len(urls) == 1 else 'them'} from {listed(sorted({web.host(u) for u in urls})[:4])}.", f"download {plural(len(urls), kind)}")
    home = new("prometheus", f"{web.host(got.url)} files.d")
    home.mkdir(parents=True, exist_ok=True)
    done, bad, size = [], [], 0
    for n, u in zip(names, urls):
        try:
            r = web.load(u, largest=100_000_000, timeout=30)
        except ValueError:
            bad.append(n)
            continue
        size += len(r.body)
        clean = re.sub(r"[^\w .()-]+", "_", n).strip(" .")[:100] or "file"
        p, i = home / clean, 2
        while p.exists():
            p, i = home / f"{Path(clean).stem} {i}{Path(clean).suffix}", i + 1
        p.write_bytes(r.body)
        done.append(p.name)
        if size > 1_000_000_000:
            break
    return f"{plural(len(done), 'file')} ({size / 1e6:.1f} MB) in {home}." + (f" {listed(bad[:5])} didn't come." if bad else "") + " Files from the web can carry anything; ask \"is ... safe\" before you open a program or a macro document.", {"folder": str(home), "files": done, "missing": bad}


def _video(text: str) -> str:
    """The video that is meant.

    Args:
        text (str): The request.

    Returns:
        str: Its YouTube id.

    Raises:
        ValueError: When there is none.
    """
    from modules.prometheus.nav.media import video_id
    v = video_id(text)
    if not v:
        raise ValueError("Which video? Give me its YouTube address")
    return v


@SKILLS.add("prometheus_video_moment", r"(?:when|where) (?:do(?:es)?|did) (?:they|he|she|it|this video|the video) (?:talk about|mention|explain|show|say(?: something about)?) (?P<q>.+?) in (?:the video )?(?P<u>\S*youtu\S+)", r"find (?P<q2>.+?) in (?:the |this )?(?:video )?(?P<u2>\S*youtu\S+)", r"(?:when|where) does (?P<u3>\S*youtu\S+) (?:talk about|mention|explain|show) (?P<q3>.+)")
def video_moment(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """The minute in a video where something is said.

    Say, for example: "when does https://youtu.be/dQw4w9WgXcQ talk about bearings".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``q`` is what, ``u`` the video.

    Returns:
        tuple[str, dict]: The moments with links that start there.

    Raises:
        ValueError: When it isn't said, or the video has no captions.
    """
    import requests
    from core.text_rank import BM25
    from modules.prometheus.nav.media import fmt_ts, transcript
    v, q = _video(text), m.get("q") or m.get("q2") or m.get("q3") or ""
    if not q:
        raise ValueError("What should I look for in the video?")
    segs, title = transcript(v, requests.get)
    if not segs:
        raise ValueError("That video has no captions I can read")
    parts, at = [], []
    for i in range(0, len(segs), 6):                             # about half a minute each, overlapping by half
        parts.append(" ".join(t for _, t in segs[i:i + 12]))
        at.append(segs[i][0])
    score = BM25(parts).score(q)
    order = [i for i in sorted(range(len(parts)), key=lambda i: -score[i]) if score[i] > 0]
    top: list[int] = []
    for i in order:
        if all(abs(at[i] - at[j]) > 40 for j in top):
            top.append(i)
        if len(top) == 4:
            break
    if not top:
        raise ValueError(f"Nobody says anything about {q} in that video, going by its captions")
    top.sort(key=lambda i: at[i])
    return (f"{title}: " if title else "") + f"{q} comes up here:\n" + "\n".join(f"- {fmt_ts(at[i])} https://youtu.be/{v}?t={int(at[i])}: \"{' '.join(parts[i].split()[:28])} …\"" for i in top), {"video": v, "moments": [at[i] for i in top]}


@SKILLS.add("prometheus_video_worth", r"(?:is|should i watch) (?:this video |the video )?(?P<u>\S*youtu\S+)(?: worth (?:it|watching|my time))?", r"(?:likes and dislikes|dislikes|ratio) (?:of|on|for) (?P<u2>\S*youtu\S+)")
def video_worth(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """What others thought of a video, and how much of it is advertising.

    Say, for example: "is https://youtu.be/dQw4w9WgXcQ worth watching".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``u`` is the video.

    Returns:
        tuple[str, dict]: Likes, estimated dislikes, and paid parts.

    Raises:
        ValueError: When nothing is known about it.
    """
    from modules.prometheus.nav.media import fmt_ts
    v = _video(text)
    d = hub.get("dislikes", "https://returnyoutubedislikeapi.com/votes", {"videoId": v}, ttl=3600)
    if not d or not d.get("likes"):
        raise ValueError("Nobody has counted the votes on that video")
    share = d["likes"] / max(1, d["likes"] + d["dislikes"])
    try:
        ads = hub.get("sponsorblock", "https://sponsor.ajay.app/api/skipSegments", {"videoID": v, "categories": '["sponsor","selfpromo","interaction"]'}, ttl=3600) or []
    except ValueError:
        ads = []
    paid = sum(s["segment"][1] - s["segment"][0] for s in ads)
    whole = max([s.get("videoDuration") or 0 for s in ads] + [0])
    word = "very well liked" if share > 0.97 else "well liked" if share > 0.92 else "disputed" if share > 0.75 else "disliked by many"
    return f"{d['viewCount']:,} views, {d['likes']:,} likes and about {d['dislikes']:,} dislikes ({share:.0%} positive): {word}." + (f" {plural(round(paid), 'second')} of it {'is' if round(paid) == 1 else 'are'} advertising or \"please subscribe\"" + (f", {paid / whole:.0%} of the video" if whole else "") + f"; skip {listed([fmt_ts(s['segment'][0]) + ' to ' + fmt_ts(s['segment'][1]) for s in ads[:4]])}." if ads else "") + " Dislikes are an estimate from people with an add-on.", {"video": v, "positive": share, "skip": [s["segment"] for s in ads]}
