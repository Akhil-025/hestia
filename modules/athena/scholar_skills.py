"""
modules/athena/scholar_skills.py

For research: finds papers in open catalogues, checks that references are real and say what they should, tabulates what
several papers did, writes equations in LaTeX, and keeps a record of experiments that can be repeated.
"""
from __future__ import annotations

import difflib
import hashlib
import html
import json
import platform
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from typing import Any, Callable, Optional

from core import api_hub
from core.book import book
from core.local_files import need, new
from core.skills import Skills, listed, plural

SKILLS = Skills("athena")
_DOI = re.compile(r"\b10\.\d{4,9}/[^\s\"<>{}|\\^`]+", re.I)
#: Opens an address; replaced in tests.
opener: Callable[..., Any] = urllib.request.urlopen


def fetch(url: str, kind: str = "json") -> Any:
    """Read from an open catalogue.

    Args:
        url (str): The address.
        kind (str): ``json`` or ``text``. Defaults to ``'json'``.

    Returns:
        Any: The document; None when it doesn't exist.

    Raises:
        ValueError: When the catalogue can't be reached.
    """
    head = {"User-Agent": "Hestia/1 (personal assistant)", "Accept": "application/json" if kind == "json" else "*/*"}
    # With a free key both let you ask more often; without one the same address works.
    if url.startswith("https://api.openalex.org/") and api_hub.key("OPENALEX_API_KEY"):
        url += ("&" if "?" in url else "?") + "api_key=" + urllib.parse.quote(api_hub.key("OPENALEX_API_KEY"))
    elif url.startswith("https://api.semanticscholar.org/") and api_hub.key("SEMANTIC_SCHOLAR_API_KEY"):
        head["x-api-key"] = api_hub.key("SEMANTIC_SCHOLAR_API_KEY")
    try:
        with opener(urllib.request.Request(url, headers=head), timeout=20) as r:
            raw = r.read(8_000_000).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise ValueError(f"{urllib.parse.urlparse(url).hostname} answered with error {exc.code}" + (": too many requests, try again in a minute" if exc.code == 429 else "")) from exc
    except OSError as exc:
        raise ValueError(f"I can't reach {urllib.parse.urlparse(url).hostname}") from exc
    return json.loads(raw) if kind == "json" else raw


def _crossref(w: dict) -> dict:
    """A Crossref record in common form.

    Args:
        w (dict): The record.

    Returns:
        dict: ``title``, ``authors``, ``year``, ``venue``, ``doi``, ``cited``, ``abstract``, ``retracted``.
    """
    y = ((w.get("issued") or w.get("published") or {}).get("date-parts") or [[None]])[0][0]
    marks = [u.get("type", "") for u in w.get("update-to") or []] + [u.get("type", "") for u in w.get("updated-by") or []]
    title = html.unescape(re.sub(r"<[^>]+>", "", (w.get("title") or [""])[0]))
    return {"title": " ".join(title.split()), "authors": [" ".join(filter(None, (a.get("given"), a.get("family")))) for a in w.get("author") or []], "year": y, "venue": (w.get("container-title") or [""])[0], "doi": (w.get("DOI") or "").lower(),
            "cited": w.get("is-referenced-by-count"), "abstract": re.sub(r"<[^>]+>", " ", w.get("abstract") or "").strip(), "retracted": any("retract" in x for x in marks) or title.lower().startswith("retracted"), "from": "Crossref"}


def _openalex(w: dict) -> dict:
    """An OpenAlex record in common form.

    Args:
        w (dict): The record.

    Returns:
        dict: As ``_crossref``.
    """
    words: list[tuple[int, str]] = [(i, k) for k, at in (w.get("abstract_inverted_index") or {}).items() for i in at]
    return {"title": w.get("title") or "", "authors": [a["author"].get("display_name") or "" for a in w.get("authorships") or [] if a.get("author")], "year": w.get("publication_year"), "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or "",
            "doi": (w.get("doi") or "").lower().removeprefix("https://doi.org/"), "cited": w.get("cited_by_count"), "abstract": " ".join(k for _, k in sorted(words)), "retracted": bool(w.get("is_retracted")), "free": (w.get("open_access") or {}).get("oa_url"), "from": "OpenAlex"}


def _semantic(w: dict) -> dict:
    """A Semantic Scholar record in common form.

    Args:
        w (dict): The record.

    Returns:
        dict: As ``_crossref``.
    """
    return {"title": w.get("title") or "", "authors": [a.get("name", "") for a in w.get("authors") or []], "year": w.get("year"), "venue": w.get("venue") or "", "doi": ((w.get("externalIds") or {}).get("DOI") or "").lower(), "cited": w.get("citationCount"), "abstract": w.get("abstract") or "", "retracted": False, "free": (w.get("openAccessPdf") or {}).get("url"), "from": "Semantic Scholar"}


def _arxiv(raw: str) -> list[dict]:
    """arXiv's answer in common form.

    Args:
        raw (str): The Atom feed.

    Returns:
        list[dict]: As ``_crossref``.
    """
    if "<!DOCTYPE" in raw or "<!ENTITY" in raw:
        return []
    ns, out = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}, []
    for e in ET.fromstring(raw).findall("a:entry", ns):
        def of(tag: str, e: Any = e) -> str:
            """The text of a part.

            Args:
                tag (str): The part.
                e (Any): The entry.

            Returns:
                str: Its text.
            """
            return " ".join((e.findtext(tag, "", ns) or "").split())
        link = of("a:id")
        out.append({"title": of("a:title"), "authors": [" ".join((a.findtext("a:name", "", ns) or "").split()) for a in e.findall("a:author", ns)], "year": int(of("a:published")[:4] or 0) or None, "venue": of("x:journal_ref") or "arXiv (not peer reviewed)", "doi": of("x:doi").lower(), "cited": None, "abstract": of("a:summary"), "retracted": "withdrawn" in of("x:comment").lower(), "free": link, "arxiv": link.rsplit("/", 1)[-1], "from": "arXiv"})
    return out


def _alike(a: str, b: str) -> float:
    """How alike two titles are.

    Args:
        a (str): One.
        b (str): The other.

    Returns:
        float: 0 to 1.
    """
    x, y = (re.sub(r"[^a-z0-9 ]", "", t.lower()) for t in (a, b))
    return difflib.SequenceMatcher(None, x, y).ratio()


def find(q: str, n: int = 10, since: int = 0) -> tuple[list[dict], list[str]]:
    """Search four open catalogues at once and join their answers.

    Args:
        q (str): What for.
        n (int): How many papers. Defaults to ``10``.
        since (int): The earliest year. Defaults to ``0``.

    Returns:
        tuple[list[dict], list[str]]: The papers, most relevant first, and the catalogues that didn't answer.
    """
    e = urllib.parse.quote_plus(q)
    asks: dict[str, Callable[[], list[dict]]] = {
        "OpenAlex": lambda: [_openalex(w) for w in fetch(f"https://api.openalex.org/works?search={e}&per-page=20" + (f"&filter=from_publication_date:{since}-01-01" if since else ""))["results"]],
        "Crossref": lambda: [_crossref(w) for w in fetch(f"https://api.crossref.org/works?query.bibliographic={e}&rows=20" + (f"&filter=from-pub-date:{since}" if since else ""))["message"]["items"]],
        "Semantic Scholar": lambda: [_semantic(w) for w in fetch(f"https://api.semanticscholar.org/graph/v1/paper/search?query={e}&limit=20&fields=title,authors,year,venue,externalIds,citationCount,abstract,openAccessPdf" + (f"&year={since}-" if since else "")).get("data") or []],
        "arXiv": lambda: _arxiv(fetch(f"https://export.arxiv.org/api/query?search_query=all:{e}&max_results=15&sortBy=relevance", "text"))}
    got: dict[str, list[dict]] = {}

    def go(k: str) -> None:
        """Ask one catalogue.

        Args:
            k (str): Its name.
        """
        try:
            got[k] = asks[k]()
        except (ValueError, KeyError, TypeError, ET.ParseError):
            pass
    ts = [threading.Thread(target=go, args=(k,), daemon=True) for k in asks]
    for t in ts:
        t.start()
    for t in ts:
        t.join(25)
    out: list[dict] = []
    for k in asks:
        for i, r in enumerate(got.get(k, [])):
            if not r["title"] or since and (r["year"] or 0) < since:
                continue
            same = next((o for o in out if r["doi"] and r["doi"] == o["doi"] or (_alike(r["title"], o["title"]) > 0.93 and abs((r["year"] or 0) - (o["year"] or 0)) <= 2)), None)
            if same is None:
                out.append({**r, "score": 1 / (20 + i), "found": [k]})
                continue
            if k not in same["found"]:
                same["score"] += 1 / (20 + i)
                same["found"].append(k)
            for f in ("doi", "abstract", "free", "venue", "authors", "year"):
                if r.get(f) and (not same.get(f) or f == "venue" and "arXiv" in same[f]):
                    same[f] = r[f]
            same["cited"] = max(same["cited"] or 0, r["cited"] or 0) or None
            same["retracted"] = same["retracted"] or r["retracted"]
    out.sort(key=lambda r: -r["score"])
    return out[:n], [k for k in asks if k not in got]


def cite(r: dict) -> str:
    """A paper on one line.

    Args:
        r (dict): From ``find``.

    Returns:
        str: The line.
    """
    who = r["authors"]
    return f"{who[0].split()[-1] + (' et al.' if len(who) > 2 else ' and ' + who[1].split()[-1] if len(who) == 2 else '') if who else 'Unknown'} ({r['year'] or 'no year'}). {r['title'].rstrip('.')}. {r['venue'] + '.' if r['venue'] else ''}" + (f" doi:{r['doi']}" if r["doi"] else f" {r['free']}" if r.get("free") else "") + (" RETRACTED." if r["retracted"] else "")


@SKILLS.add("athena_find_papers", r"(?:find|search(?: for)?|look for|get)(?: me)? (?:recent |new |research )*(?:academic|scientific|scholarly|published|journal|peer[- ]reviewed) (?:papers|articles|literature|publications) (?:on|about|for) (?P<q>.+?)(?: (?:since|after|from) (?P<y>(?:19|20)\d\d))?", r"search (?:crossref|openalex|semantic scholar|google scholar|scholar|arxiv) for (?P<q2>.+)")
def find_papers(at: Any, text: str, m: dict) -> tuple[str, dict]:
    """Papers from OpenAlex, Crossref, Semantic Scholar and arXiv.

    Say, for example: "find scientific papers on membrane degradation since 2022".

    Args:
        at (Any): Athena.
        text (str): The request.
        m (dict): ``q`` and ``y``.

    Returns:
        tuple[str, dict]: Papers from OpenAlex, Crossref, Semantic Scholar and arXiv.

    Raises:
        ValueError: When no catalogue answers.
    """
    q = m.get("q") or m.get("q2") or text
    since = int(m.get("y") or 0) or (date.today().year - 3 if re.search(r"\b(?:recent|new)\b", text, re.I) else 0)
    rows, silent = find(q, 10, since)
    if not rows:
        raise ValueError("None of the catalogues can be reached right now" if len(silent) == 4 else f"I found no papers about {q}")
    book("athena").put("search", q, papers=rows)
    return f"Papers about {q}{f' since {since}' if since else ''}:\n" + "\n".join(f"{i}. {cite(r)}" + (f" Cited {r['cited']} times." if r["cited"] else "") + (" Free copy." if r.get("free") else "") for i, r in enumerate(rows, 1)) + (f"\n{listed(silent)} didn't answer." if silent else "") + "\nThe order is by relevance in the catalogues, not by quality.", {"papers": rows}


def references(text: str) -> list[dict]:
    """The references in a text or .bib file.

    Args:
        text (str): The text.

    Returns:
        list[dict]: ``raw``, ``doi``, ``title``, ``year``, ``author``.
    """
    out = []
    if re.search(r"@\w+\s*\{", text):
        for e in re.split(r"(?=@\w+\s*\{)", text):
            f = {k.lower(): re.sub(r"[{}]", "", v).strip() for k, v in re.findall(r"(\w+)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\"[^\"]*\"|\d+)", e)}
            if f.get("title"):
                out.append({"raw": f["title"], "doi": f.get("doi", "").lower().removeprefix("https://doi.org/"), "title": f["title"].strip('"'), "year": (re.findall(r"\d{4}", f.get("year", "")) or [""])[0], "author": re.split(r"\band\b", f.get("author", "").strip('"'))[0]})
        return out
    tail = re.split(r"\n\s*(?:references|bibliography|works cited)\s*\n", text, flags=re.I)[-1]
    for part in re.split(r"\n\s*(?=\[\d+\]|\d+\.\s)|\n\s*\n", tail):
        s = " ".join(part.split())
        if len(s) < 25 or not re.search(r"\b(?:19|20)\d\d\b", s) and not _DOI.search(s):
            continue
        d = _DOI.search(s)
        body = re.sub(r"^\[?\d+\]?\.?\s*", "", s)
        quoted = re.search(r"[\"“](.+?)[,.]?[\"”]", body)
        dated = re.search(r"\((?:19|20)\d\d[a-z]?\)\.?\s*(.+?)[.?!]\s", body)
        out.append({"raw": s, "doi": d[0].rstrip(".,;)").lower() if d else "", "title": quoted[1] if quoted else dated[1] if dated else "", "year": (re.findall(r"\b(?:19|20)\d\d\b", _DOI.sub("", body)) or [""])[0], "author": re.split(r",|\band\b", body)[0]})
    return out


def verify(ref: dict) -> dict:
    """Whether a reference exists and is written down right.

    Args:
        ref (dict): From ``references``.

    Returns:
        dict: ``state`` (``ok``, ``differs``, ``missing``, ``retracted``, ``unsure``), ``why`` and ``record``.
    """
    rec = None
    if ref["doi"]:
        got = fetch(f"https://api.crossref.org/works/{urllib.parse.quote(ref['doi'])}")
        rec = _crossref(got["message"]) if got else None
        if rec is None:
            known = fetch(f"https://doi.org/api/handles/{urllib.parse.quote(ref['doi'])}")
            if known is None:
                return {"state": "missing", "why": f"the DOI {ref['doi']} doesn't exist", "record": None}
            return {"state": "unsure", "why": "the DOI exists, but not in Crossref, so I can't compare the details", "record": None}
    else:
        q = urllib.parse.quote_plus(ref["title"] or ref["raw"][:250])
        rows = [_crossref(w) for w in fetch(f"https://api.crossref.org/works?query.bibliographic={q}&rows=4")["message"]["items"]]
        want = ref["title"]
        best = max(rows, key=lambda r: _alike(r["title"], want) if want else float(bool(r["title"]) and re.sub(r"\W", "", r["title"].lower()) in re.sub(r"\W", "", ref["raw"].lower())), default=None)
        if best and (want and _alike(best["title"], want) > 0.85 or not want and len(best["title"]) > 20 and re.sub(r"\W", "", best["title"].lower()) in re.sub(r"\W", "", ref["raw"].lower())):
            rec = best
        else:
            return {"state": "missing", "why": "I found no paper with this title. It may be invented, or a book, thesis or report that Crossref doesn't list", "record": None}
    if rec["retracted"]:
        return {"state": "retracted", "why": "this paper was retracted", "record": rec}
    wrong = []
    if ref["title"] and _alike(ref["title"], rec["title"]) < 0.8:
        wrong.append(f"the title is \"{rec['title'][:110]}\"")
    if ref["year"] and rec["year"] and abs(int(ref["year"]) - rec["year"]) > 1:
        wrong.append(f"the year is {rec['year']}")
    first = rec["authors"][0].split()[-1].lower() if rec["authors"] else ""
    if first and ref["author"] and not re.search(re.escape(first), ref["raw"] + ref["author"], re.I):
        wrong.append(f"the first author is {rec['authors'][0]}")
    return {"state": "differs" if wrong else "ok", "why": "; ".join(wrong), "record": rec}


@SKILLS.add("athena_check_references", r"(?:check|verify|validate) (?:the |my |these |this )?(?:references?|citations?|bibliography|dois?)\b(?P<rest>.*)", r"is (?:the doi )?(?P<doi>10\.\d{4,9}/\S+) (?:real|valid|correct)")
def check_references(at: Any, text: str, m: dict) -> tuple[str, dict]:
    """Check that references exist and are written down right.

    Say, for example: "check the references in thesis.docx".

    Args:
        at (Any): Athena.
        text (str): The request with a file (.bib, .txt, .docx, .pdf, .tex) or the references themselves.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: What is wrong.

    Raises:
        ValueError: When there are none.
    """
    if _DOI.search(text) or re.search(r"\n|\[\d+\]|\((?:19|20)\d\d\)", text):
        body = text.split(":", 1)[1] if ":" in text.split("10.")[0] else text
        refs = references(body) or [{"raw": d, "doi": d.rstrip(".,;)?").lower(), "title": "", "year": "", "author": ""} for d in _DOI.findall(text)]
        if len(refs) == 1 and re.match(r"\s*(?:check|verify|validate|is)\b", refs[0]["raw"], re.I):
            refs = [{**refs[0], "raw": "", "title": "", "year": "", "author": ""}]
    else:
        p = need(text, (".bib", ".txt", ".docx", ".pdf", ".tex", ".md"), "file with references")
        from modules.athena.scout import ScoutConfig, extract_text
        refs = references(p.read_text(encoding="utf-8", errors="replace") if p.suffix in (".bib", ".txt", ".tex", ".md") else extract_text(str(p), p.suffix.lower(), ScoutConfig())[0])
    if not refs:
        raise ValueError("I found no references there. Put them one per line, or give me the .bib file")
    rows = [{**r, **verify(r)} for r in refs[:80]]
    bad = [r for r in rows if r["state"] != "ok"]
    word = {"missing": "not found", "differs": "written down wrong", "retracted": "RETRACTED", "unsure": "not certain"}
    lines = [f"- {word[r['state']]}: {r['raw'][:90] or r['doi']} - {r['why']}" for r in bad]
    good = [r["record"] for r in rows if r["state"] == "ok"]
    return (f"{len(good)} of {len(rows)} references {'is' if len(good) == 1 else 'are'} right." if len(rows) > 1 else "The reference is right." if good else "Something is wrong with it.") + ("\n" + "\n".join(lines) if lines else "") + (f"\nIt is: {cite(good[0])}" if len(rows) == 1 and good else "") + ("\nThis checks that they exist, not that they support your sentences; \"check this claim against my papers\" does that." if len(rows) > 1 else ""), {"references": [{k: r[k] for k in ("raw", "doi", "state", "why")} for r in rows]}


_ROWS = {"method": r"\b(?:we (?:use|used|propose|present|develop|employ|simulate|measure)\w*|using (?:a|an|the)|by means of|model(?:led|ed) with|method|approach|algorithm|finite element|computational fluid|experiment(?:al|s)?)\b",
         "conditions": r"\b(?:at (?:a )?(?:temperature|pressure|current)|\d+\s*(?:°C|K|bar|kPa|MPa|rpm|A/cm|mA|kW|W|m/s)|operating|boundary conditions?|sample|dataset|participants?)\b",
         "result": r"\b(?:result(?:s|ed)?|show(?:s|ed)?|found|achiev\w+|improv\w+|increas\w+|reduc\w+|decreas\w+|outperform\w*|maximum|higher|lower)\b.*\d",
         "limits": r"\b(?:limitation|however|future work|not (?:considered|included|account)|neglect\w*|assum\w+|only (?:for|valid)|further (?:work|research|study))\b"}


@SKILLS.add("athena_literature_matrix", r"(?:make|create|build|show)(?: me)? (?:a |the )?(?:literature|comparison|review|paper) (?:matrix|table)(?: (?:of|from|for) my (?:papers|library|documents))?(?: (?:on|about|for) (?P<q>.+))?")
def literature_matrix(at: Any, text: str, m: dict) -> tuple[str, dict]:
    """What each paper of your library did, under which conditions, what came out and what it left out, as a spreadsheet.

    Say, for example: "make a literature matrix on humidification".

    Args:
        at (Any): Athena.
        text (str): The request.
        m (dict): ``q``, a topic.

    Returns:
        tuple[str, dict]: The file. Every cell is a sentence from the paper with its page.

    Raises:
        ValueError: With an empty library.
    """
    import openpyxl
    from openpyxl.styles import Alignment, Font

    from modules.athena import library
    from modules.athena.skills import _sentences, _terms
    docs = library.documents(at.rag)
    if m.get("q"):
        want = set(_terms(m["q"]))
        scored = []
        for d in docs:
            body = " ".join(s.text for s in library.chunks_of(at.rag, d, 60))
            scored.append((sum(t in set(_terms(body)) for t in want), d))
        docs = [d for n, d in scored if n >= max(1, len(want) // 2)]
    if not docs:
        raise ValueError("I have no papers about that in your library. Add them with \"add this paper to my library\"")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Literature"
    ws.append(["Paper", *(k.capitalize() for k in _ROWS), "Your notes"])
    out = []
    for d in docs[:60]:
        best: dict[str, tuple[int, str]] = {}
        for c in library.chunks_of(at.rag, d, 400):
            for s in _sentences(c.text):
                for k, rx in _ROWS.items():
                    n = len(re.findall(rx, s, re.I)) + (2 if re.search(r"\b(?:we|this (?:study|paper|work)|proposed)\b", s, re.I) else 0) - (3 if re.search(r"\[\d+\]|et al", s) else 0)
                    if re.search(rx, s, re.I) and n > best.get(k, (0, ""))[0]:
                        best[k] = (n, f"{s}{f' (p. {c.page_number})' if c.page_number else ''}")
        name = str(d["file_name"])
        ws.append([name, *(best.get(k, (0, "not found"))[1] for k in _ROWS), ""])
        out.append({"paper": name, **{k: v[1] for k, v in best.items()}})
    for row in ws.iter_rows():
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.font = Font(bold=c.row == 1)
    for col, w in zip("ABCDEF", (32, 45, 45, 45, 45, 30)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "B2"
    p = new("athena", "literature matrix.xlsx")
    wb.save(p)
    return f"{plural(len(out), 'paper')} in {p}. Each cell is a sentence from the paper itself, chosen by its wording, so read it before you rely on it.", {"file": str(p), "rows": out}


@SKILLS.add("athena_equation", r"(?:write|convert|turn|put|typeset) (?:the |this )?(?:equation|formula|expression)?\s*:?\s*(?P<e>.*[=+\-*/^(].*?) (?:in|into|to|as) (?P<k>latex|mathml|word)", r"(?:latex|mathml) (?:for|of) (?:the )?(?:equation |formula )?(?P<e2>.*[=+\-*/^(].*)")
def equation(at: Any, text: str, m: dict) -> tuple[str, dict]:
    """An equation in LaTeX or MathML; Word takes both when pasted into an equation field.

    Say, for example: "write the equation E = m*c^2 in latex".

    Args:
        at (Any): Athena.
        text (str): The request.
        m (dict): ``e`` and ``k``.

    Returns:
        tuple[str, dict]: The code.
    """
    import sympy as sp
    from sympy.parsing.sympy_parser import implicit_multiplication, parse_expr, standard_transformations
    src = (m.get("e") or m.get("e2") or "").strip()
    if re.search(r"__|\blambda\b|\bimport\b|[\[\]{};:'\"\\]", src) or len(src) > 400:
        raise ValueError("I can only read ordinary formulas, like \"E = m*c^2\"")
    names = set(re.findall(r"[A-Za-z_]\w*", src))
    known = {"sqrt": sp.sqrt, "exp": sp.exp, "ln": sp.log, "log": sp.log, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "pi": sp.pi, "abs": sp.Abs, "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh}
    where = {n: known.get(n) or sp.Symbol(n) for n in names}
    base = {"Integer": sp.Integer, "Float": sp.Float, "Rational": sp.Rational, "Symbol": sp.Symbol, "__builtins__": {}}
    try:
        with sp.evaluate(False):
            sides = [parse_expr(s.replace("^", "**").replace("·", "*").replace("×", "*"), where, (*standard_transformations, implicit_multiplication), base) for s in src.split("=")]
    except Exception:
        raise ValueError("I can't read that formula. Write it with *, / and ^") from None
    if (m.get("k") or text.split()[0]).lower() == "mathml":
        s = "<math xmlns=\"http://www.w3.org/1998/Math/MathML\">" + "<mo>=</mo>".join(sp.mathml(x, printer="presentation") for x in sides) + "</math>"
    else:
        s = " = ".join(sp.latex(x, ln_notation=True, order="none") for x in sides)
    return s, {"code": s}


# -- experiments --------------------------------------------------------------------------------------------------------------
@SKILLS.add("athena_log_experiment", r"(?:log|record|write down) (?:an? |the |this )?(?:lab )?experiment\s*:?\s*(?P<what>.+)")
def log_experiment(at: Any, text: str, m: dict) -> tuple[str, dict]:
    """Write down an experiment so that it can be repeated: settings, files with fingerprints, and the software used.

    Say, for example: "log experiment: polarization test with temperature=70, data in run3.csv".

    Args:
        at (Any): Athena.
        text (str): The request with a name, settings such as "current=0.6" and files.
        m (dict): ``what``.

    Returns:
        tuple[str, dict]: Its number.
    """
    from importlib import metadata

    from core.local_files import pick
    what = m["what"]
    files, rest = [], what
    for w in re.findall(r"[^\s,;\"']+\.\w{1,6}\b", what):
        p = pick(w, (Path(w).suffix,))
        if p:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while part := f.read(1 << 20):
                    h.update(part)
            files.append({"path": str(p), "sha256": h.hexdigest(), "size": p.stat().st_size})
    sets = {k: v for k, v in re.findall(r"\b([A-Za-z]\w*)\s*=\s*([^\s,;]+)", rest)}
    name = re.split(r"\s+(?:with|using)\s+|[,;]", what)[0].strip()[:80]
    soft = {}
    for n in ("numpy", "scipy", "pandas", "matplotlib", "scikit-learn", "torch"):
        try:
            soft[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            continue
    code = ""
    if files:
        try:
            r = subprocess.run(["git", "-C", str(Path(files[0]["path"]).parent), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, encoding="utf-8", errors="replace")
            code = r.stdout.strip() if r.returncode == 0 else ""
        except (OSError, subprocess.TimeoutExpired):
            pass
    n = book("athena").add("experiment", name, said=what, settings=sets, files=files, software={"python": sys.version.split()[0], "system": platform.platform(), **soft}, commit=code, results=[])
    return f"Experiment {n} is written down: {name}" + (f", with {listed([f'{k} = {v}' for k, v in sets.items()])}" if sets else "") + (f"; {plural(len(files), 'file')} fingerprinted" if files else "") + f". Add the outcome with \"result of experiment {n}: ...\".", {"number": n}


@SKILLS.add("athena_experiment_result", r"(?:the )?results? (?:of|for) experiment (?P<n>\d+)\s*:?\s*(?P<r>.+)")
def experiment_result(at: Any, text: str, m: dict) -> tuple[str, dict]:
    """Add an outcome to an experiment.

    Say, for example: "result of experiment 4: 0.62 V at 0.6 A/cm2".

    Args:
        at (Any): Athena.
        text (str): The request.
        m (dict): ``n`` and ``r``.

    Returns:
        tuple[str, dict]: A confirmation.

    Raises:
        ValueError: When there is no such experiment.
    """
    n = int(m["n"])
    e = next((x for x in book("athena").all("experiment") if x["id"] == n), None)
    if e is None:
        raise ValueError(f"There is no experiment {n}")
    book("athena").change(n, results=[*e["results"], {"at": date.today().isoformat(), "what": m["r"]}])
    return f"Added to experiment {n}, {e['name']}.", {"number": n}


@SKILLS.add("athena_experiments", r"(?:list|show|what are) (?:me )?(?:my |the )?(?:logged )?(?:lab )?experiments(?: log)?", r"(?:show|check|can i repeat) (?:me )?experiment (?P<n>\d+)")
def experiments(at: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your experiments, or one of them with a check that its files are unchanged.

    Say, for example: "list my experiments".

    Args:
        at (Any): Athena.
        text (str): The request.
        m (dict): ``n``.

    Returns:
        tuple[str, dict]: The list or the record.

    Raises:
        ValueError: When there is none.
    """
    rows = book("athena").all("experiment")
    if not m.get("n"):
        return "\n".join(f"{r['id']}. {r['name']} ({date.fromtimestamp(r['made']):%d %b %Y}): {r['results'][-1]['what'][:100] if r['results'] else 'no result yet'}" for r in rows[-25:]) or "No experiments are written down yet. Say \"log experiment: polarization test, temperature=70, data in run3.csv\".", {"experiments": rows[-25:]}
    e = next((x for x in rows if x["id"] == int(m["n"])), None)
    if e is None:
        raise ValueError(f"There is no experiment {m['n']}")
    lines = [f"Experiment {e['id']}, {date.fromtimestamp(e['made']):%d %B %Y}: {e['said']}"]
    for f in e["files"]:
        p = Path(f["path"])
        same = p.exists() and p.stat().st_size == f["size"] and hashlib.sha256(p.read_bytes()).hexdigest() == f["sha256"]
        lines.append(f"- {p.name}: {'unchanged' if same else 'CHANGED since then' if p.exists() else 'no longer there'}")
    lines.append(f"- Software: {', '.join(f'{k} {v}' for k, v in e['software'].items())}" + (f"; code version {e['commit'][:10]}" if e["commit"] else ""))
    lines += [f"- {r['at']}: {r['what']}" for r in e["results"]]
    return "\n".join(lines), e


@SKILLS.add("athena_venues", r"(?:where (?:can|should|could) i (?:publish|submit)|(?:find|suggest) (?:a |some )?(?:journals?|conferences?|venues?)) (?:a paper |my paper |papers |work )?(?:on|about|for) (?P<q>.+)")
def venues(at: Any, text: str, m: dict) -> tuple[str, dict]:
    """Journals and conferences that publish most on a topic.

    Say, for example: "where can i publish a paper on fuel cell cooling".

    Args:
        at (Any): Athena.
        text (str): The request.
        m (dict): ``q``.

    Returns:
        tuple[str, dict]: Journals and conferences that publish most on a topic.

    Raises:
        ValueError: When the catalogue finds none.
    """
    y = date.today().year - 5
    got = fetch(f"https://api.openalex.org/works?search={urllib.parse.quote_plus(m['q'])}&filter=from_publication_date:{y}-01-01&group_by=primary_location.source.id")
    rows = [(g["key"].rsplit("/", 1)[-1], g["key_display_name"], g["count"]) for g in (got or {}).get("group_by") or [] if g.get("key") and "unknown" not in str(g["key"]).lower()][:12]
    if not rows:
        raise ValueError("I found no journals about that")
    more = {s["id"].rsplit("/", 1)[-1]: s for s in (fetch("https://api.openalex.org/sources?filter=openalex:" + "|".join(r[0] for r in rows) + "&per-page=20") or {}).get("results") or []}
    out = []
    for k, name, n in rows:
        s = more.get(k, {})
        if s.get("type") == "repository":
            continue
        st = s.get("summary_stats") or {}
        out.append({"name": name, "papers": n, "cites": st.get("2yr_mean_citedness"), "open": s.get("is_oa"), "doaj": s.get("is_in_doaj"), "fee": s.get("apc_usd"), "kind": s.get("type") or "", "url": s.get("homepage_url") or ""})
    return f"Where most papers about {m['q']} appeared since {y}:\n" + "\n".join(f"- {v['name']}{' (conference)' if v['kind'] == 'conference' else ''}: {v['papers']} papers" + (f", about {v['cites']:.1f} citations per recent paper" if v["cites"] else "") + (", open access" if v["open"] else "") + (f", fee about ${v['fee']:,}" if v["fee"] else "") for v in out[:10]) + "\nCheck the scope, fee and deadline on the journal's own page, and be careful with a journal that promises acceptance within days.", {"venues": out}


# -- knowledge base --------------------------------------------------------------------------------------------------------------
@SKILLS.add("athena_finding_add", r"(?:add|save|note) (?:a |this )?(?:research )?finding\s*:?\s*(?P<f>.+?)(?:\s+(?:from|source|according to)\s*:?\s*(?P<s>.+))?")
def finding_add(at: Any, text: str, m: dict) -> tuple[str, dict]:
    """Keep a finding with its source, and say which ones it agrees or clashes with.

    Say, for example: "add finding: humidity raises power density from Rao 2019".

    Args:
        at (Any): Athena.
        text (str): The request.
        m (dict): ``f`` and ``s``.

    Returns:
        tuple[str, dict]: A confirmation.
    """
    from modules.athena.skills import _terms, _values
    b, f = book("athena"), m["f"].strip(" .")
    mine, vals = set(_terms(f)), _values(f)
    near = []
    for r in b.all("finding"):
        t = set(_terms(r["name"]))
        like = len(mine & t) / max(1, len(mine | t))
        if like > 0.4:
            other = [(a, c) for a, u in vals for c, w in _values(r["name"]) if u == w and u and max(a, c) > 1.2 * min(a, c) > 0]
            near.append(f"{'It differs in the figures from' if other else 'It is close to'} number {r['id']}: \"{r['name'][:110]}\"" + (f" ({r['source']})" if r.get("source") else ""))
    n = b.add("finding", f, source=(m.get("s") or "").strip(" ."))
    return f"Finding {n} is saved{' with its source' if m.get('s') else '. It has no source yet, so say where it is from if you will cite it'}." + ("\n" + "\n".join(near[:4]) if near else ""), {"number": n}


@SKILLS.add("athena_findings", r"(?:what are|show|list)(?: me)? (?:my |the )?(?:research )?findings(?: (?:on|about) (?P<q>.+))?", r"what have i found (?:out )?(?:on|about) (?P<q2>.+)")
def findings(at: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your saved findings.

    Say, for example: "show my findings on humidity".

    Args:
        at (Any): Athena.
        text (str): The request.
        m (dict): ``q``.

    Returns:
        tuple[str, dict]: The findings with sources.
    """
    from modules.athena.skills import _terms
    q = m.get("q") or m.get("q2") or ""
    rows, want = book("athena").all("finding"), set(_terms(q))
    if want:
        rows = sorted((r for r in rows if want & set(_terms(r["name"]))), key=lambda r: -len(want & set(_terms(r["name"]))))
    return "\n".join(f"{r['id']}. {r['name']} [{r.get('source') or 'no source'}]" for r in rows[:30]) or f"No findings{f' about {q}' if q else ''} are saved.", {"findings": rows[:30]}
