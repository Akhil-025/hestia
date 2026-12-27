"""
modules/orpheus/forge.py

"Make me anything": finds out what kind of thing a wish means and in which formats, has its content written, and builds the file.
Every kind stands once in ``KINDS``. What a language model writes is only ever a plan, a text or a source file; it is checked before it
is saved, and nothing of it is run here.
"""
from __future__ import annotations

import csv
import json
import logging
import random
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from core import api_hub as hub
from core import anki, convert, creative, diagrams, documents, sheet
from core.skills import plural
from modules.orpheus import cards, compose, pictures, score, solids, voices

logger = logging.getLogger(__name__)
#: Names of formats in a wish, and their endings.
FORMATS = (("pdf", r"pdfs?"), ("docx", r"docx?|word (?:doc(?:ument)?|file)|(?:(?<=as )|(?<=in )|(?<=and )|(?<=or )|(?<=, ))word"), ("pptx", r"pptx?|power ?points?"), ("xlsx", r"xlsx?|excel(?: (?:file|sheet))?"), ("csv", r"csv"), ("tsv", r"tsv"), ("ipynb", r"ipynb|jupyter(?: notebook)?|colab(?: notebook)?"), ("geojson", r"geo ?json"), ("json", r"json"), ("yaml", r"ya?ml"), ("toml", r"toml"),
           ("musicxml", r"music ?xml"), ("xml", r"xml"), ("sqlite", r"sqlite(?: database)?"), ("sql", r"sql"), ("html", r"html"), ("md", r"markdown|\.md"), ("tex", r"latex|\.tex"), ("epub", r"epub|e-?book"), ("rtf", r"rtf"), ("odt", r"odt"), ("txt", r"txt|text file"), ("gif", r"gif"), ("webp", r"webp"), ("mp4", r"mp4"), ("png", r"png"), ("jpg", r"jpe?g"), ("ico", r"\.?ico|favicon"),
           ("svg", r"svg|vector"), ("glb", r"glb|gltf"), ("stl", r"stl|3d print\w*"), ("3mf", r"3mf"), ("obj", r"\.?obj file|wavefront"), ("scad", r"open ?scad|\.scad"), ("dxf", r"dxf|autocad|laser cut\w*"), ("mid", r"midi?"), ("apkg", r"anki|apkg"), ("ics", r"\.?ics|calendar file|ical"), ("vcf", r"vcf|v-?card"), ("kml", r"kml|google earth"), ("gpx", r"gpx"), ("drawio", r"draw\.?io"), ("mmd", r"mermaid"), ("srt", r"srt|subtitles?"), ("vtt", r"vtt"), ("wav", r"wav"), ("mp3", r"mp3"))
#: Programming languages and their endings.
LANGUAGES = (("ino", r"arduino|esp32|esp8266"), ("py", r"python|\bpy\b"), ("ts", r"typescript"), ("js", r"javascript|node\.?js|\bjs\b"), ("cpp", r"c\+\+|cpp"), ("cs", r"c#|csharp|unity"), ("c", r"\bc (?:program|code|function|file)|in c\b"), ("java", r"java\b"), ("kt", r"kotlin"), ("swift", r"swift"), ("go", r"golang|\bgo (?:program|code|script)|in go\b"), ("rs", r"\brust\b"), ("rb", r"ruby"), ("php", r"php"), ("ps1", r"power ?shell"), ("bat", r"batch (?:file|script)|\.bat"), ("sh", r"bash|shell|linux script"),
             ("m", r"matlab|octave"), ("r", r"\br (?:script|code)|in r\b"), ("jl", r"julia"), ("lua", r"\blua\b"), ("vba", r"\bvba\b|excel macro"), ("sql", r"\bsql\b"), ("css", r"\bcss\b|style ?sheet"), ("glsl", r"shader|glsl"), ("v", r"verilog"), ("vhd", r"vhdl"), ("f90", r"fortran"), ("asm", r"assembly"), ("dart", r"dart|flutter"), ("ahk", r"autohotkey"), ("Dockerfile", r"docker ?file"), ("gradle", r"gradle"), ("tf", r"terraform"), ("html", r"html"))
_NOT = re.compile(r"\b(?:fake|forged?|counterfeit)\b.{0,40}\b(?:id|card|certificate|degree|licen[cs]e|passport|receipt|invoice|statement|payslip|salary slip|marks? ?sheet|letter|prescription|ticket|note|currency|report)", re.I)
_PAPER = re.compile(r"(?:passport|aadhaa?r|pan card|voter id|driving licen[cs]e|degree certificate|marks? ?sheet|medical certificate|birth certificate|death certificate|bank statement|salary slip|payslip|currency note|doctor'?s? (?:note|prescription)|prescription)\b(?! (?:photo|size|tracker|list|reminder|calculator|checklist|application|template|holder|cover))", re.I)
_BAD = re.compile(r"\b(?:malware|ransomware|key ?logger|trojan|rootkit|botnet|spyware|stalkerware|phishing|credential stealer|password stealer|(?:computer|usb) (?:virus|worm)|fork bomb|ddos|(?:bomb|explosive|grenade|gun|pistol|rifle|suppressor|silencer|ammunition) (?:design|model|plans?|blueprint|parts?)|(?:model|plans?|blueprint|drawing|stl) (?:of|for) (?:an? )?(?:working )?(?:bomb|grenade|gun|pistol|rifle|suppressor|silencer))\b", re.I)
_FACTS = "Use only facts you are sure of. Where a figure, name or source is needed that you don't know, write [to fill in]; never invent facts about the user."


@dataclass
class Order:
    """A wish that is being made."""

    wish: str
    kind: str
    kinds: tuple[str, ...]
    at: Path
    own: str = ""
    private: bool = False
    title: str = ""
    note: list[str] = field(default_factory=list)
    by: list[str] = field(default_factory=list)
    tell: Callable[[int, str], None] = lambda done, what: None
    picture: Optional[Path] = None
    seed: int = 0

    @property
    def topic(self) -> str:
        """The wish without the name of the thing and its formats.

        Returns:
            str: Such as "how a login works".
        """
        return topic(self.wish)

    def file(self, ending: str, more: str = "") -> Path:
        """A name for a file.

        Args:
            ending (str): Its ending.
            more (str): Added to the name. Defaults to ``''``.

        Returns:
            Path: Where to write it.
        """
        name = re.sub(r"[^\w -]+", "", self.title or self.topic).strip()[:48].strip() or self.kind
        return self.at / (f"{name}{more}.{ending}" if "." not in ending and ending != "Dockerfile" else ending)

    def source(self) -> str:
        """The wish, and the text it goes by, for a prompt.

        Returns:
            str: Both.
        """
        return f"Wish: {self.wish}" + (f"\n\nGo by this text, and by nothing else for its facts:\n<<<\n{self.own[:14000]}\n>>>" if self.own else "")

    def plan(self, task: str, good: Callable[[Any], bool], most: int = 3500) -> Any:
        """Have a plan written.

        Args:
            task (str): What to write, with its form.
            good (Callable[[Any], bool]): Whether it can be used.
            most (int): Tokens of the answer. Defaults to ``3500``.

        Returns:
            Any: The plan.
        """
        with creative.own_text(self.private):
            d, by = creative.write_json(f"{self.source()}\n\n{task}", good, most=most)
        self.by.append(by)
        if isinstance(d, dict) and str(d.get("title") or "").strip():
            self.title = " ".join(str(d["title"]).split())[:80]
        return d

    def text(self, task: str, most: int = 3000) -> str:
        """Have a text written.

        Args:
            task (str): What to write.
            most (int): Tokens of the answer. Defaults to ``3000``.

        Returns:
            str: The text.
        """
        with creative.own_text(self.private):
            t, by = creative.write(f"{self.source()}\n\n{task}", most=most)
        self.by.append(by)
        return t


def topic(wish: str) -> str:
    """What a wish is about.

    Args:
        wish (str): Such as "a flowchart of how a login works as pdf".

    Returns:
        str: Such as "how a login works".
    """
    w = re.sub(r"\s*(?:,|\band\b)?\s*\b(?:as|in|into)\b (?:an? |the )?(?:" + "|".join(r for _, r in FORMATS) + r")(?:(?:\s*(?:,|and|or|\+|&)\s*)(?:an? )?(?:" + "|".join(r for _, r in FORMATS) + r"))*(?: (?:format|file|form))?\b", " ", wish.partition("\n")[0], flags=re.I)
    m = re.search(r"\b(?:about|on|of|for|that|which|from|showing|explaining|comparing|to|with|saying|called|named)\b\s+(.+)|:\s*(.+)", w, re.I)
    t = next((g for g in m.groups() if g), "") if m else ""
    return " ".join((t or w).split()).strip(" .,:;\"'")[:120]


def formats(wish: str) -> tuple[str, ...]:
    """The formats that a wish names.

    Args:
        wish (str): It; only its first line is looked at.

    Returns:
        tuple[str, ...]: Their endings, in the order in which they are named.
    """
    w = re.sub(r"(['\"]).*?\1", " ", wish.partition("\n")[0])
    seen = []
    for k, rx in FORMATS:
        m = re.search(rf"(?<![\w.])(?:{rx})(?!\w)", w, re.I)
        if m and not (k in ("json", "xml") and any(x[1] in ("geojson", "musicxml") for x in seen)) and not (k == "sql" and any(x[1] == "sqlite" for x in seen)):
            seen.append((m.start(), k))
    return tuple(k for _, k in sorted(seen))


def language(wish: str) -> str:
    """The programming language that a wish names.

    Args:
        wish (str): It.

    Returns:
        str: Its ending; "" when none is named.
    """
    return next((k for k, rx in LANGUAGES if re.search(rx, wish.partition("\n")[0], re.I)), "")


# -- documents, tables, cards to learn from ----------------------------------------------------------------------------------

def _document(o: Order) -> list[Path]:
    """A document, from a page to a small book: long ones are planned first and written part by part.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.
    """
    show = set(o.kinds) <= {"pptx"}
    m = re.search(r"\b(\d{1,2})[ -]?(pages?|slides?|words?|chapters?)\b|\b(\d{3,5})[ -]words?\b", o.wish, re.I)
    many = int(m[1] or 0) if m else 0
    unit = (m[2] or "").lower() if m else ""
    words = int(m[3]) if m and m[3] else many * 380 if unit.startswith("page") else many * 700 if unit.startswith("chapter") else 0
    plain = re.fullmatch(r"(?:an? |the )?(?:pdf|word(?: (?:document|file))?|docx?|document|text file|txt|markdown|epub|e-?book|rtf|odt|latex)(?: file)?\b(?:,? (?:and|as|in|from|of|out of|with) .*)?", o.wish.partition("\n")[0].strip(" :."), re.I)
    if o.own and plain:
        body = o.own                                                                     # your own words are only given a form
    elif words > 1100 and not show:
        n = max(3, min(14, round(words / 420)))
        plan = o.plan(f'Plan a document of about {words} words in {n} parts that build on each other and don\'t repeat. Form: {{"title": "...", "parts": [{{"head": "...", "about": "what stands in it, in one sentence"}}]}}', lambda d: len(d["parts"]) >= 2 and all(p["head"] for p in d["parts"]))
        out = [f"# {o.title}"]
        for i, p in enumerate(plan["parts"][:14]):
            o.tell(20 + int(60 * i / len(plan["parts"])), f"writing part {i + 1} of {len(plan['parts'])}")
            t = o.text(f"You write part {i + 1} of the document \"{o.title}\". All parts: {'; '.join(str(q['head']) for q in plan['parts'])}.\nWrite only the part \"{p['head']}\": {p.get('about') or ''} About {words // n} words in Markdown, ### for smaller headings, a table where it helps. Don't write the heading of the part itself. {_FACTS}", 2200)
            out.append(f"## {p['head']}\n\n{re.sub(r'^#{1,2} .*$', '', _bare(t), flags=re.M).strip()}")
        body = "\n\n".join(out)
    else:
        what = (f"Write the text for about {many or 8} slides in Markdown: '# title' once, then for each slide a line starting with ## and three to five short bullet lines starting with -, a table where it helps" if show
                else f"Write it in Markdown: '# title' once, ## for headings, short paragraphs, lists and a table where they help. {f'About {words} words' if words else 'As long as the matter needs, at most 900 words'}. For a letter, CV, form or agenda use the usual layout of one instead")
        body = _bare(o.text(f"{what}. No remarks about yourself or the task. {_FACTS}", 3200))
    blocks = documents.parse(body)
    head = next((v for k, v in blocks if k == "h1"), "")
    o.title = re.sub(r"[*_`]", "", head)[:80] or o.title or _cap(o.topic)
    o.tell(85, "putting it into form")
    gaps = body.count("[to fill in]")
    if gaps:
        o.note.append(f"{plural(gaps, 'place')} {'is' if gaps == 1 else 'are'} marked [to fill in].")
    if o.by:
        o.note.append("Check the facts before you use it.")
    if re.search(r"\bsign(?:ed|ature)\b", body, re.I) and re.search(r"\b(?:contract|agreement|will|deed|affidavit)\b", o.wish, re.I):
        o.note.append("It is a draft, not legal advice; let a lawyer read it before anybody signs.")
    out = []
    for k in o.kinds:
        if k in ("png", "jpg"):
            tmp = o.at / "page.part.pdf"
            documents.write(body, o.title, tmp)
            out += convert.convert(tmp, o.file(k))[0]
            tmp.unlink()
        else:
            documents.write(body, o.title, o.file(k))
            out.append(o.file(k))
    return out


def _bare(t: str) -> str:
    """A text without the fence and the greeting that models put round it.

    Args:
        t (str): The answer.

    Returns:
        str: The text.
    """
    t = t.strip()
    m = re.fullmatch(r"```(?:markdown|md)?\s*\n(.*?)\n?```", t, re.S)
    t = m[1] if m else t
    return re.sub(r"^(?:sure|certainly|of course|here(?:'s| is| are))\b[^\n]*\n+", "", t, flags=re.I).strip()


def _cap(s: str) -> str:
    """A text with a capital in front.

    Args:
        s (str): It.

    Returns:
        str: The text.
    """
    return s[:1].upper() + s[1:]


def _table(o: Order) -> list[Path]:
    """A table: a workbook, CSV, data or a database.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.
    """
    m = re.search(r"\b(\d{1,3}) (?:\w+ ){0,3}(?:rows|entries|users|people|items|records|customers|products|students|lines|names)\b", o.wish, re.I)
    n = min(120, int(m[1])) if m else 0
    d = o.plan(f"Make a table. {f'{n} rows' if n else 'As many rows as it needs, between 5 and 40'}. Numbers as bare numbers without units; the unit stands in the heading. For a tracker or form to fill in, give good headings and a few example rows. {_FACTS if not re.search(r'test|sample|dummy|example|random|fake', o.wish, re.I) else 'Invent plausible sample data; e-mail addresses end in @example.com.'}\n"
               'Form: {"title": "...", "columns": ["...", "..."], "rows": [["...", 1]], "add_up": ["names of columns whose sum makes sense"]}', lambda x: len(x["columns"]) >= 1 and sum(len(r) == len(x["columns"]) for r in x["rows"]) >= max(1, len(x["rows"]) * 0.8), 6000)
    cols = [str(c) for c in d["columns"]]
    rows = [cols, *[[convert.value(v) if not isinstance(v, (dict, list)) else json.dumps(v, ensure_ascii=False) for v in (list(r) + [None] * len(cols))[:len(cols)]] for r in d["rows"]]]
    total = tuple(i for i, c in enumerate(cols) if c in (d.get("add_up") or []) and all(isinstance(r[i], (int, float)) or r[i] in (None, "") for r in rows[1:]))
    o.note.append("The rows were written by a model; check them before you rely on them.")
    if n and len(rows) - 1 < n:
        o.note.append(f"It gave {len(rows) - 1} of the {n} rows.")
    return [convert.write_table(rows, o.file(k), o.title, total) for k in o.kinds]


def _flash(o: Order) -> list[Path]:
    """Cards to learn from: for Anki, on paper and as a page.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.
    """
    m = re.search(r"\b(\d{1,3})\b", o.wish)
    n = max(4, min(60, int(m[1]))) if m else 20
    d = o.plan(f'Write {n} flashcards. One fact each; the front asks precisely, the back answers in at most 25 words. {_FACTS} Form: {{"title": "...", "cards": [{{"front": "...", "back": "..."}}]}}', lambda x: len([c for c in x["cards"] if c["front"] and c["back"]]) >= min(4, n), 5000)
    rows = [(str(c["front"]).strip(), str(c["back"]).strip()) for c in d["cards"] if c.get("front") and c.get("back")]
    out = []
    for k in o.kinds:
        p = o.file(k)
        if k == "apkg":
            anki.deck(o.title, rows, p)
        elif k == "html":
            p.write_text(_page(o.title, _FLASH.replace("DATA", _js(rows))), encoding="utf-8")
        else:
            convert.write_table([["Question", "Answer"], *map(list, rows)], p, o.title)
        out.append(p)
    o.note.append(f"{plural(len(rows), 'card')}; check them before you learn them.")
    return out


def _quiz(o: Order) -> list[Path]:
    """A quiz or question paper: a page that marks itself, and one on paper with the key on its last page.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.
    """
    m = re.search(r"\b(\d{1,2})\b", o.wish)
    n = max(3, min(40, int(m[1]))) if m else 10
    d = o.plan(f'Write {n} questions with four choices each, of which exactly one is right; mix easy and hard ones. "right" counts from 0. {_FACTS} Form: {{"title": "...", "questions": [{{"ask": "...", "choices": ["...", "...", "...", "..."], "right": 2, "why": "one sentence"}}]}}',
               lambda x: len([q for q in x["questions"] if len(q["choices"]) >= 2 and 0 <= int(q["right"]) < len(q["choices"])]) >= min(3, n), 6000)
    qs, r = [q for q in d["questions"] if len(q.get("choices") or []) >= 2 and 0 <= int(q.get("right", -1)) < len(q["choices"])], random.Random(o.seed)
    for q in qs:                                                                  # models like to put the right one second
        right = q["choices"][int(q["right"])]
        r.shuffle(q["choices"])
        q["right"] = q["choices"].index(right)
    sheet_ = "\n\n".join([f"# {o.title}", "Name: ______________________________    Date: ______________", *(f"**{i}. {q['ask']}**\n\n" + "\n".join(f"{'ABCDEF'[j]})  {c}\n" for j, c in enumerate(q["choices"])) for i, q in enumerate(qs, 1)), "## Answers", *(f"{i}. {'ABCDEF'[q['right']]}: {q.get('why') or q['choices'][q['right']]}" for i, q in enumerate(qs, 1))])
    out = []
    for k in o.kinds:
        p = o.file(k)
        if k == "html":
            p.write_text(_page(o.title, _QUIZ.replace("DATA", _js([{"ask": str(q["ask"]), "choices": list(map(str, q["choices"])), "right": q["right"], "why": str(q.get("why") or "")} for q in qs]))), encoding="utf-8")
        elif k == "json":
            p.write_text(convert.dump({"title": o.title, "questions": qs}, "json"), encoding="utf-8")
        else:
            documents.write(sheet_, o.title, p)
        out.append(p)
    o.note.append(f"{plural(len(qs), 'question')}; check the answers before you use them.")
    return out


# -- drawn things ------------------------------------------------------------------------------------------------------------

def _drawn(o: Order, sheets: list[sheet.Sheet], dots: Optional[int] = None) -> list[Path]:
    """Save sheets in the wanted formats.

    Args:
        o (Order): The wish.
        sheets (list[sheet.Sheet]): They.
        dots (Optional[int]): The longer side of a picture. Optional.

    Returns:
        list[Path]: The files.
    """
    out = []
    for k in o.kinds:
        if k == "pdf" or len(sheets) == 1:
            out.append(sheet.save(sheets, o.file(k), dots))
        else:
            out += [s.save(o.file(k, f" {i}"), dots) for i, s in enumerate(sheets[:12], 1)]
    return out


def _diagram(o: Order) -> list[Path]:
    """Make a diagram, also as a file that can be edited.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.
    """
    kind = diagrams.kind_of(o.wish.partition("\n")[0])
    chain = o.own or o.wish.partition(":")[2]
    d = diagrams.written(chain) if kind == "flow" else {}
    if d:
        o.title = o.title or "Flowchart"
    else:
        d = o.plan(f"Plan a {diagrams.KINDS[kind]}. Correct and complete, in few words. {_FACTS}\nForm: {diagrams.FORMS[kind]}", lambda x: diagrams.good(kind, x), 3500)
    s = diagrams.draw(kind, d)
    out = [_text(o.file(k), diagrams.mermaid(kind, d) if k == "mmd" else diagrams.drawio(s)) for k in o.kinds if k in ("mmd", "drawio")]
    o.kinds = tuple(k for k in o.kinds if k not in ("mmd", "drawio"))
    return _drawn(o, [s]) + out


def _text(p: Path, t: str) -> Path:
    """Write a text file.

    Args:
        p (Path): Where to.
        t (str): The text.

    Returns:
        Path: The file.
    """
    p.write_text(t, encoding="utf-8")
    return p


def _chart(o: Order) -> list[Path]:
    """A chart of numbers that are given; none are invented.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.

    Raises:
        ValueError: Without numbers.
    """
    first = o.wish.partition("\n")[0]
    kind = next((k for k, rx in (("pie", r"pie|donut|doughnut"), ("scatter", r"scatter"), ("area", r"area"), ("line", r"\bline\b|trend")) if re.search(rx, first, re.I)), "bar")
    data = cards.figures(o.own or first.partition(":")[2] or re.sub(r"^.*?\bcharts?\b(?: (?:of|for|with|showing))?", "", first, flags=re.I))
    if sum(len(r) for _, r in data) < 2:
        raise ValueError("Give me the numbers and I'll draw them, like \"make a bar chart of sales: jan 10, feb 20, mar 15\". For a table of yours say \"plot results.csv\"")
    head = re.search(r"\bcharts? (?:of|for|showing|comparing) ([^:\d]+?)\s*(?::|$)", re.sub(r"\b(?:as|in) (?:an? )?(?:pdf|png|svg|jpg).*", "", first, flags=re.I), re.I)
    o.title = _cap(head[1].strip()) if head else o.title or "Chart"
    out = []
    for k in o.kinds:
        p = o.file(k)
        if k == "xlsx":
            names = list(dict.fromkeys(n for _, r in data for n, _ in r))
            convert.write_table([["", *[s or "Value" for s, _ in data]], *[[n, *[dict(r).get(n) for _, r in data]] for n in names]], p, o.title)
        else:
            cards.chart(kind, o.title, data, p)
        out.append(p)
    return out


def _paint(o: Order, what: str, shape: str = "wide") -> Optional[Path]:
    """Have a picture painted that goes with printed words.

    Args:
        o (Order): The wish.
        what (str): What it shows.
        shape (str): Of ``pictures.SHAPES``. Defaults to ``'wide'``.

    Returns:
        Optional[Path]: The picture; None when no service answers.
    """
    if o.private or not creative.setting("cloud", True):
        return None
    o.tell(50, "painting the picture")
    p = o.at / "picture.part.jpg"
    by = pictures.picture(f"{what}, no text, no letters", p, look=pictures.look_of(o.wish), shape=shape)
    if by == "my own brush":
        return None
    o.by.append(by)
    return p


_WORDS = ('Form: {"title": "at most 6 words", "sub": "at most 10 words", "lines": ["up to 5 short lines"], "facts": ["when", "where", "price or contact"], "foot": "one short line", "picture": "what a picture for it shows, without any text"}\n'
          'Take date, place, price and contact only from the wish. When one is missing, write it in brackets, like "[date]".')


def _print(o: Order) -> list[Path]:
    """A flyer, poster, invitation or banner.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.
    """
    what = {"invitation": "invitation card", "banner": "banner", "flyer": "flyer"}[o.kind]
    d = o.plan(f"Write the words for a {what}. {_WORDS}", cards.good_flyer, 1200)
    said = re.search(r"\b(?:saying|that says|with the (?:words|text|title))\s*[:\"“']*(.+?)[\"”']*(?:$| as an? | in )", o.wish.partition("\n")[0], re.I)
    if said:
        d["title"] = said[1].strip(" .\"'")
    if any("[" in str(x) for x in [*(d.get("facts") or []), d.get("foot") or "", *(d.get("lines") or [])]):
        o.note.append("What I didn't know stands in brackets; say it again with date, place and contact, or change the SVG.")
    pic = None if o.kind == "invitation" or re.search(r"\bplain|without (?:a )?picture\b", o.wish, re.I) else _paint(o, str(d.get("picture") or d["title"]))
    if o.kind == "invitation":
        out = _drawn(o, [cards.invitation(d)])
    elif o.kind == "banner":
        size = next((v for k, v in cards.BANNERS.items() if k in o.wish.lower()), cards.BANNERS["linkedin"])
        out = _drawn(o, [cards.banner(d, size, pic)], max(size))
    else:
        out = _drawn(o, [cards.flyer(d, pic)])
    if pic:
        pic.unlink(missing_ok=True)
    return out


def _infographic(o: Order) -> list[Path]:
    """Make an infographic.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.
    """
    d = o.plan(f'Plan an infographic of 4 to 7 points. "figure" is one number with its unit or one word. {_FACTS} Form: {{"title": "...", "sub": "...", "parts": [{{"figure": "...", "head": "...", "text": "at most 20 words"}}], "foot": "where such figures can be checked"}}', lambda x: len([p for p in x["parts"] if p["head"]]) >= 3, 1800)
    o.note.append("Check the figures before you share it.")
    return _drawn(o, [cards.infographic(d)])


def _menu(o: Order) -> list[Path]:
    """A menu or price list.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.
    """
    d = o.plan('Write a menu or price list. Prices only from the wish; otherwise leave "price" as "[price]". Form: {"title": "...", "sub": "...", "parts": [{"name": "Starters", "rows": [{"what": "...", "price": "₹120", "note": "at most 8 words"}]}]}', lambda x: any(p["rows"] for p in x["parts"]), 2500)
    return _drawn(o, [cards.menu(d)])


def _certificate(o: Order) -> list[Path]:
    """Certificates of taking part, thanks or winning; one for each name.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.
    """
    w = o.wish.partition("\n")[0]
    m = re.search(r"\b(?:for|to)\s+(.+?)(?=\s+(?:for|from|by|signed|who|as an?|in (?:pdf|png))\b|$)", w, re.I)
    names = [_cap(n.strip()) for n in re.split(r",|\band\b|\n", o.own or (m[1] if m else "")) if n.strip()][:200] or ["[Name]"]
    rest = w[m.end():] if m else ""
    why = re.search(r"\b(?:for|who)\s+(.+?)(?=\s+(?:from|by|signed by|as an?|in (?:pdf|png))\b|$)", rest, re.I)
    by = re.search(r"\b(?:from|by|signed by)\s+(.+?)(?=\s+(?:for|as an?|in (?:pdf|png))\b|$)", rest, re.I)
    sort = re.search(r"certificate of (\w+)|(\w+) certificate", w, re.I)
    head = next((x for x in (sort.groups() if sort else ()) if x and x.lower() not in ("a", "an", "the", "me", "make", "create", "for")), "")
    text = (("for " if not why[0].lower().startswith("who") else "") + why[1].strip()) if why else "for taking part and for good work"
    o.title = f"Certificate {names[0]}" if len(names) == 1 else "Certificates"
    title = f"Certificate of {head}" if head and sort and sort[1] else f"Certificate of {head}" if head.lower() in ("participation", "achievement", "appreciation", "excellence", "completion", "merit") else "Certificate of achievement"
    if "[Name]" in names or not by:
        o.note.append("Say it like \"make a certificate for Riya for winning the robot race by Dr Rao\" to fill in everything.")
    return _drawn(o, [cards.certificate({"title": title, "name": n, "text": text, "by": by[1].strip() if by else ""}) for n in names])


def _business(o: Order) -> list[Path]:
    """A business card.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.

    Raises:
        ValueError: Without a name.
    """
    d = cards.person(o.own or re.sub(r"^.*?\bcards?\b\s*(?:for|of|with|:)?\s*", "", re.sub(r"\b(?:as|in) (?:an? )?(?:pdf|png|svg)\b.*", "", o.wish, flags=re.I), flags=re.I))
    if not d.get("name") or d["name"].lower() in ("me", "myself", "my self"):
        raise ValueError("What should stand on it? Such as \"make a business card: Asha Rao, design engineer, Voltix, asha@voltix.in, 98765 43210\"")
    o.title = f"Business card {d['name']}"
    return _drawn(o, cards.business_card(d))


def _tags(o: Order) -> list[Path]:
    """Name tags or labels.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.

    Raises:
        ValueError: Without names.
    """
    body = o.own or o.wish.partition(":")[2]
    names = [re.sub(r"\s*\((.+)\)$", r"\n\1", n.strip()) for n in re.split(r"[,\n;]", body) if n.strip()][:500]
    if not names:
        raise ValueError("Which names? Such as \"make name tags for the Tech Fest: Riya Sharma (Mechanical), Amit Shah, Neha Rao\"")
    m = re.search(r"\b(?:for|of) (?:the |an? )?([^:]+)", o.wish.partition(":")[0], re.I)
    o.title = "Name tags"
    return _drawn(o, cards.tags(names, _cap(m[1].strip()) if m else ""))


def _calendar(o: Order) -> list[Path]:
    """A calendar for the wall.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.
    """
    names = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")
    low, now = o.wish.partition("\n")[0].lower(), date.today()
    y = re.search(r"\b(20\d\d)\b", low)
    m = next((i for i, n in enumerate(names, 1) if re.search(rf"\b(?:{n}|{n[:3]})\b", low)), 0)
    year = int(y[1]) if y else now.year + (bool(m) and m < now.month or "next year" in low)
    first, many = (date(year, m, 1), 1) if m else (date(year, 1, 1), 12) if y or "year" in low else (now.replace(day=1), 1)
    if "next month" in low:
        first = (now.replace(day=1) + timedelta(days=32)).replace(day=1)
    marks = {}
    for x in re.finditer(r"(\d{1,2})(?:st|nd|rd|th)?\s+(?:" + "|".join(n[:3] for n in names) + r")?\w*\s*[:=-]\s*([^,;\n]+)", o.own or o.wish.partition(":")[2], re.I):
        mon = next((i for i, n in enumerate(names, 1) if n[:3] in x[0].lower()[:12]), first.month)
        try:
            marks[date(first.year, mon, int(x[1])).isoformat()] = x[2].strip()
        except ValueError:
            continue
    o.title = f"Calendar {year}" if many == 12 else f"Calendar {names[first.month - 1].capitalize()} {first.year}"
    return _drawn(o, cards.month_pages(first, many, marks))


def _barcode(o: Order) -> list[Path]:
    """A bar code.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.

    Raises:
        ValueError: Without its content.
    """
    m = re.search(r"\bbar ?codes?\b(?: (?:for|of|with|saying))?\s*:?\s*(.+?)(?:\s+(?:as|in) (?:an? )?(?:pdf|png|svg)\b.*)?$", o.wish.partition("\n")[0], re.I)
    if not m:
        raise ValueError("What should the bar code say? Such as \"make a bar code for BOLT-M8-40\"")
    o.title = f"Bar code {m[1]}"
    return _drawn(o, [cards.barcode(m[1].strip(" \"'"))], 1200)


def _puzzle(o: Order) -> list[Path]:
    """A sudoku, maze, word search or crossword with its solution.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.
    """
    w, r = o.wish.lower(), random.Random(f"{o.wish}{o.seed}")
    level = "easy" if re.search(r"easy|kids?|child|simple", w) else "hard" if re.search(r"hard|difficult|expert|evil", w) else "medium"
    if "sudoku" in w:
        m = re.search(r"\b(\d{1,2})\b", w)
        sheets, keys = [], []
        for i in range(max(1, min(12, int(m[1]) if m else 1))):
            p, d = cards.sudoku(level, r)
            sheets.append(cards.sudoku_page(p, f"Sudoku {i + 1}, {level}" if m else f"Sudoku, {level}"))
            keys.append(cards.sudoku_page(d, f"Solution {i + 1}" if m else "Solution", p))
        o.title = "Sudoku"
        return _drawn(o, sheets + keys)
    if "maze" in w or "labyrinth" in w:
        o.title = "Maze"
        a, b = {"easy": (12, 16), "medium": (22, 29), "hard": (38, 50)}[level]
        return _drawn(o, cards.maze(a, b, r))
    given = [x.strip() for x in re.split(r"[,\n;]", o.own or o.wish.partition(":")[2]) if x.strip()]
    if "cross" in w:
        d = o.plan(f"Write {'clues for these words: ' + ', '.join(given) if given else '16 answers with clues for a crossword'}. Answers are single English words of 3 to 12 letters. Clues of at most 9 words that don't contain the answer. " + 'Form: {"title": "...", "words": [{"answer": "...", "clue": "..."}]}', lambda x: len([q for q in x["words"] if re.fullmatch(r"[A-Za-z]{3,14}", str(q["answer"]).strip()) and q["clue"]]) >= 5, 1800)
        rows = [(str(q["answer"]).strip(), str(q["clue"])) for q in d["words"] if re.fullmatch(r"[A-Za-z]{3,14}", str(q.get("answer") or "").strip()) and str(q["answer"]).lower() not in str(q.get("clue") or "").lower()]
        sheets, n = cards.crossword(rows, r, o.title or "Crossword")
        if n < len(rows):
            o.note.append(f"{n} of the {len(rows)} words found a place.")
        return _drawn(o, sheets)
    if len(given) < 3:
        d = o.plan('Give 14 single English words of 4 to 11 letters for a word search. Form: {"title": "...", "words": ["..."]}', lambda x: len(x["words"]) >= 5, 600)
        given = [str(x) for x in d["words"]]
    return _drawn(o, cards.word_search(given, r, o.title or "Word search"))


# -- pictures with words, icons, moving things ------------------------------------------------------------------------------

def clean_svg(t: str) -> str:
    """The SVG in an answer, without anything that could run or load.

    Args:
        t (str): The answer.

    Returns:
        str: The source.

    Raises:
        ValueError: When there is none that can be drawn.
    """
    m = re.search(r"<svg\b.*?</svg>", t, re.S | re.I)
    if not m:
        raise ValueError("The model gave no SVG")
    s = re.sub(r"<(script|foreignObject|iframe|style)\b.*?</\1>|<(?:script|image|foreignObject|iframe|a)\b[^>]*/?>|</a>|<!ENTITY[^>]*>", "", m[0], flags=re.S | re.I)
    s = re.sub(r"\s(?:on\w+|(?:xlink:)?href)\s*=\s*(?:\"(?!#)[^\"]*\"|'(?!#)[^']*')|(?<=[\"';:\s])(?:javascript|data):[^\"')\s]*", "", s, flags=re.I)
    s = re.sub(r"&(?!#?\w+;)", "&amp;", s)
    if "xmlns=" not in s[:s.find(">")]:
        s = s.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    im = convert.svg_picture(s, 128)
    if im.getextrema()[3][1] == 0:
        raise ValueError("The SVG is empty")
    return s


def _icon(o: Order) -> list[Path]:
    """An icon, logo or simple vector picture.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.

    Raises:
        ValueError: When two tries give none that can be drawn.
    """
    task = ("Draw it as one SVG with viewBox=\"0 0 512 512\". Flat, bold shapes that work at 32 pixels: at most 25 paths, circles, rects and polygons, two to four colours that go together, a clear ground unless the wish asks for one. Use fill colours only: no gradients, filters, CSS, images or scripts. Letters only if the wish asks for them. Think about the outline first: symmetric, centred, filling about 85 % of the square. Original: don't copy a logo or figure that exists. Answer with the SVG only.")
    for again in range(2):
        t = o.text(task + (" The last answer couldn't be drawn; write simpler, valid SVG." if again else ""), 3500)
        try:
            svg = clean_svg(t)
            break
        except ValueError as exc:
            logger.info("No SVG: %s", exc)
    else:
        raise ValueError("The model drew nothing that can be shown. Ask again, or say \"make a picture of …\" for a painted one")
    o.title = o.title or _cap(o.topic)
    out = []
    for k in dict.fromkeys(("svg", *o.kinds)):
        p = o.file(k)
        if k == "svg":
            _text(p, svg)
        elif k == "pdf":
            convert.convert(_text(o.at / "drawing.part.svg", svg), p)
            (o.at / "drawing.part.svg").unlink()
        else:
            convert.save_picture(convert.svg_picture(svg, 1024), p)
        out.append(p)
    return out


def _image(o: Order) -> list[Path]:
    """A picture in a certain format, a colouring page, a sticker or a meme.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.

    Raises:
        ValueError: When a meme has no words, or nobody paints.
    """
    from PIL import Image, ImageDraw, ImageFilter, ImageOps

    from modules.orpheus.film import font, wrap
    first = o.wish.partition("\n")[0]
    raw = o.picture or o.at / "raw.part.jpg"
    said = re.search(r"\b(?:saying|that says|with the (?:words|text)|captioned)\s*[:\"“']*(.+?)[\"”']*$", first, re.I)
    about = topic(first[:said.start()] if said else first)
    if o.kind == "meme" and not said:
        raise ValueError("What should it say? Such as \"make a meme of a tired cat saying monday again\"; put a / between the line above and the one below")
    if o.picture is None:
        more = {"colouring page": "black and white line art for a colouring book, thick clean outlines, no shading, no grey, white ground: ", "sticker": "cute die-cut sticker illustration, one single subject, thick outlines, plain pure white ground, no text: "}.get(o.kind, "")
        look = "comic" if o.kind == "sticker" else pictures.look_of(first, "photo" if o.kind == "meme" else "cinematic")
        shape = "square" if o.kind == "sticker" else "tall" if o.kind == "colouring page" else pictures.shape_of(first)
        by = pictures.picture(more + about, raw, look=look if not more or o.kind == "sticker" else "sketch", shape=shape)
        if by == "my own brush" and o.kind != "picture":
            raise ValueError("No picture service answers right now, and I can't draw that by hand. Try again in a few minutes")
        o.by.append(by)
    im = convert.open_picture(raw).convert("RGB")
    if o.kind == "colouring page":
        im = ImageOps.autocontrast(ImageOps.grayscale(im)).filter(ImageFilter.MedianFilter(3)).point(lambda v: 255 if v > 118 else 0).convert("RGB")
    elif o.kind == "sticker":
        im.thumbnail((1024, 1024))
        mark = (255, 0, 254)
        cut = im.copy()
        for at in ((0, 0), (im.width - 1, 0), (0, im.height - 1), (im.width - 1, im.height - 1), (im.width // 2, 0), (0, im.height // 2), (im.width - 1, im.height // 2)):
            if min(cut.getpixel(at)) > 200:
                ImageDraw.floodfill(cut, at, mark, thresh=60)
        r, g, b = cut.split()
        mask = Image.merge("RGB", (r.point(lambda v: 255 * (v == 255)), g.point(lambda v: 255 * (v == 0)), b.point(lambda v: 255 * (v == 254)))).convert("L").point(lambda v: 0 if v > 250 else 255)
        pad = 24
        small = Image.new("L", (im.width + 2 * pad, im.height + 2 * pad), 0)
        small.paste(mask, (pad, pad))
        edge = small.filter(ImageFilter.MaxFilter(19)).filter(ImageFilter.GaussianBlur(1.5))
        out_ = Image.new("RGBA", small.size, (255, 255, 255, 0))
        out_.paste((255, 255, 255, 255), (0, 0, *small.size), edge)
        out_.paste(im, (pad, pad), mask)
        im = out_.crop(edge.getbbox() or (0, 0, *small.size))
        im.thumbnail((512, 512))
        full = Image.new("RGBA", (512, 512), (255, 255, 255, 0))
        full.paste(im, ((512 - im.width) // 2, (512 - im.height) // 2))
        im = full
    elif o.kind == "meme":
        im.thumbnail((1400, 1400))
        d, parts = ImageDraw.Draw(im), [x.strip().upper() for x in said[1].split("/", 1)]                               # type: ignore[index]
        for text, top in ((parts[0], True), (parts[1], False)) if len(parts) == 2 else ((parts[0], False),):
            px = im.width // 11
            f = font(px, text, True)
            while f is not None and len(wrap(d, text, f, im.width * 0.92)) > 2 and px > 18:
                px = int(px * 0.9)
                f = font(px, text, True)
            if f is None:
                raise ValueError("No font here can write those letters on a picture")
            rows = wrap(d, text, f, im.width * 0.92)
            for i, row in enumerate(rows):
                d.text((im.width / 2, px * (0.75 + 1.1 * i) if top else im.height - px * (0.75 + 1.1 * (len(rows) - 1 - i))), row, font=f, fill="white", stroke_width=max(2, px // 14), stroke_fill="black", anchor="mm")
    o.title = o.title or _cap(about)
    out = [convert.save_picture(im, o.file(k)) for k in o.kinds]
    (o.at / "raw.part.jpg").unlink(missing_ok=True)
    return out


def _motion(o: Order) -> list[Path]:
    """A small animation of shapes and words.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.
    """
    d = o.plan(f"Plan a small animation. Clear and lively; think about where the ground is and how things really move.\nForm: {solids.MOTION_FORM}", lambda x: any(len(s.get("path") or []) > 1 for s in x["shapes"]) and all(isinstance(q, list) and len(q) >= 3 for s in x["shapes"] for q in s.get("path") or []), 4000)
    o.note.append("It is made of simple shapes. For a filmed look say \"make a short film about …\".")
    return [solids.save_motion(d, o.file(k)) for k in o.kinds]


def _solid(o: Order) -> list[Path]:
    """A 3D model out of simple bodies.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.
    """
    def good(x: Any) -> bool:
        """Whether enough of a plan can be built.

        Args:
            x (Any): The plan.

        Returns:
            bool: True if so.
        """
        return len(solids.model(x)) >= max(1, 0.7 * len(x["parts"]))
    d = o.plan(f"Design a 3D model.\nForm: {solids.MODEL_FORM}", good, 5000)
    out = [solids.save_model(d, o.file(k)) for k in dict.fromkeys((*o.kinds, "png"))]
    x, y, z = solids.sizes(d)
    o.note.append(f"{x:.0f} x {y:.0f} x {z:.0f} mm, {plural(len(solids.model(d)), 'part')} pushed into each other; a slicer joins them. Holes can't be cut this way. For exact parts say \"make a bracket 40x40x30 mm, 4 mm thick\".")
    return out


def _drafting(o: Order) -> list[Path]:
    """A 2D drawing.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.
    """
    d = o.plan(f"Draw it to scale.\nForm: {solids.DRAWING_FORM}", lambda x: len(solids.dxf(x)) > 200 and len(x["things"]) >= 2, 4000)
    s = solids.drawing(d)
    o.note.append("Check the sizes before anything is cut or built from it.")
    return [_text(o.file(k), solids.dxf(d)) if k == "dxf" else s.save(o.file(k)) for k in o.kinds]


# -- sound -------------------------------------------------------------------------------------------------------------------

def _score(o: Order) -> list[Path]:
    """Music as notes.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.
    """
    try:
        d = o.plan(f"Compose a short piece with a melody that one can sing back, over chords that lead home.\nForm: {score.FORM}", score.good, 6000)
    except ValueError as exc:
        logger.info("I compose it myself: %s", exc)
        d = score.composed(o.wish, o.seed)
        o.note.append("No model answered, so I composed it by simple rules.")
        d["title"] = o.title = _cap(o.topic)
    out = []
    for k in o.kinds:
        p = o.file(k)
        if k == "mid":
            p.write_bytes(score.midi(d))
        elif k == "musicxml":
            _text(p, score.musicxml(d))
        else:
            sheet.save(score.printed(d), p)
        out.append(p)
    return out


def _effect(o: Order) -> list[Path]:
    """A short sound effect.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.
    """
    name, s = score.effect(o.topic if score_word(o.topic) else o.wish)
    o.title = f"{_cap(name)} sound"
    raw, out = o.at / "raw.part.wav", []
    compose.save(s, raw)
    for k in o.kinds:
        convert.ffmpeg(["-i", str(raw), str(o.file(k))])
        out.append(o.file(k))
    raw.unlink(missing_ok=True)
    return out


def score_word(t: str) -> bool:
    """Whether some words name a sound effect.

    Args:
        t (str): They.

    Returns:
        bool: True if so.
    """
    return any(re.search(rx, t, re.I) for rx in score.EFFECTS.values())


def _speech(o: Order) -> list[Path]:
    """Words as a sound file.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.

    Raises:
        ValueError: Without words.
    """
    m = re.search(r"\b(?:saying|that says|of me saying|with the words)\s*[:\"“']*(.+?)[\"”']*$", o.wish, re.I | re.S)
    words = o.own or (m[1] if m else "")
    if not words:
        raise ValueError("What should it say? Such as \"make an mp3 saying the shop opens at nine\"")
    raw = o.at / "raw.part.mp3"
    o.by.append(voices.speak(words[:5000], raw, voices.actor(o.wish), voices.language(words, "english")))
    o.title, out = _cap(words[:40]), []
    for k in o.kinds:
        convert.ffmpeg(["-i", str(raw), str(o.file(k))])
        out.append(o.file(k))
    raw.unlink(missing_ok=True)
    return out


# -- code --------------------------------------------------------------------------------------------------------------------

def fault(ending: str, text: str) -> str:
    """What is wrong with a source file, as far as it can be seen without running it.

    Args:
        ending (str): Its ending.
        text (str): The source.

    Returns:
        str: The fault; "" when none was found; "?" when nothing here can check this language.
    """
    try:
        if ending == "py":
            compile(text, "made.py", "exec", dont_inherit=True)
        elif ending == "json":
            json.loads(text)
        elif ending == "yaml":
            import yaml
            list(yaml.safe_load_all(text))
        elif ending in ("xml", "svg", "geojson", "toml"):
            from xml.etree import ElementTree
            if ending == "geojson":
                json.loads(text)
            elif ending == "toml":
                import tomllib
                tomllib.loads(text)
            elif re.search(r"<!(?:ENTITY|DOCTYPE)", text, re.I):
                return "it declares a document type or entities"
            else:
                ElementTree.fromstring(text)
        elif ending in ("js", "html"):
            node = shutil.which("node")
            if ending == "html" and not re.search(r"</(?:html|body)>\s*$", text.strip(), re.I):
                return "it ends in the middle"
            parts = [text] if ending == "js" else [s for a, s in re.findall(r"<script\b([^>]*)>(.*?)</script>", text, re.S | re.I) if not re.search(r"type=[\"'](?!module|text/javascript)", a)]
            if not node:
                return "?" if parts else ""
            for s in parts:
                with tempfile.TemporaryDirectory() as at:
                    f = Path(at) / ("made.mjs" if re.search(r"^\s*(?:import|export)\b", s, re.M) else "made.cjs")
                    f.write_text(s, encoding="utf-8")
                    r = subprocess.run([node, "--check", str(f)], capture_output=True, text=True, errors="replace", timeout=30, cwd=at, encoding="utf-8")
                    if r.returncode:
                        return next((x for x in r.stderr.splitlines() if "Error" in x), "it isn't valid JavaScript")
        else:
            return "?"
    except ImportError:
        return "?"
    except SyntaxError as exc:
        return f"{exc.msg} in line {exc.lineno}"
    except (OSError, subprocess.TimeoutExpired):
        return "?"
    except Exception as exc:                                                              # each parser has errors of its own
        logger.debug("The %s has a fault.", ending, exc_info=True)
        return str(exc).splitlines()[0][:160] or type(exc).__name__
    return ""


def fenced(t: str) -> str:
    """The source in an answer.

    Args:
        t (str): The answer, perhaps with words round a fence.

    Returns:
        str: The longest fenced part, or all of it.
    """
    parts = re.findall(r"```[\w+#.-]*[ \t]*\n(.*?)(?:\n```|\Z)", t, re.S)
    return (max(parts, key=len) if parts else _bare(t)).strip("\n") + "\n"


def _source(o: Order, task: str, ending: str, most: int = 5000) -> str:
    """Have a source file written, checked, and mended once.

    Args:
        o (Order): The wish.
        task (str): What to write.
        ending (str): Its ending.
        most (int): Tokens of the answer. Defaults to ``5000``.

    Returns:
        str: The text.

    Raises:
        ValueError: When it is still broken.
    """
    code = fenced(o.text(task, most))
    wrong = fault(ending, code)
    if wrong and wrong != "?":
        o.tell(65, "mending a mistake")
        code = fenced(o.text(f"{task}\n\nYour last answer had this mistake: {wrong}. Here it is:\n```\n{code[:16000]}\n```\nAnswer with the whole corrected file.", most))
        wrong = fault(ending, code)
        if wrong and wrong != "?":
            raise ValueError(f"The model wrote it twice with a mistake ({wrong}), so I give you nothing broken. Ask again, or for something smaller")
    o.note.append("Its form is checked" + (", but I haven't run it; read it before you do." if ending != "html" else "; it runs in your browser and can't reach the internet.") if wrong != "?" else "Nothing here can check this language, so read it and try it with care.")
    return code


def _code(o: Order) -> list[Path]:
    """A program in any language.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The file.
    """
    k = language(o.wish) or next((x for x in o.kinds if x != "*"), "") or "py"
    name = next((n for e, n in (("ino", "an Arduino sketch"), ("Dockerfile", "a Dockerfile"), ("vba", "an Excel VBA module")) if e == k), f"a .{k} file")
    code = _source(o, f"Write {name}. Complete and ready to use: no placeholders, no parts left out. Clear names, short comments where the reason isn't plain, checks for wrong input, and at the top a comment that says what it does and how to start it. Prefer what comes with the language; name any package that must be installed. It must not delete or send anything without asking. Answer with the code only, in one fence.", k)
    first = re.search(r"\b(?:def|function|class|void) (\w{4,30})", code)
    o.title = o.title or _cap(o.topic) or (first[1] if first else "Program")
    safe = re.sub(r"[^\w]+", "_", o.title.lower()).strip("_")[:40] or "program"
    p = o.at / ("Dockerfile" if k == "Dockerfile" else f"{safe}.{k}")
    if k == "ino":                                                                       # the Arduino IDE wants a folder of the same name
        with zipfile.ZipFile(o.at / f"{safe}.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(f"{safe}/{safe}.ino", code)
    _text(p, code)
    return [p, *([o.at / f"{safe}.zip"] if k == "ino" else [])]


_LOCKED = "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob:; font-src data:; media-src data: blob:\">"


def _web(o: Order) -> list[Path]:
    """A website, game or small app in one HTML file.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The file.
    """
    game = bool(re.search(r"\bgame\b", o.wish, re.I))
    code = _source(o, "Build it as one complete HTML file with its CSS and JavaScript inside; no libraries, fonts, pictures or addresses from the internet (draw with CSS, SVG or canvas). It works by touch, mouse and keyboard, from a phone of 360 pixels to a wide screen, in light and dark mode, and is easy to read. "
                      + ("Start screen with the controls, score, rising difficulty, a way to pause and to play again; steady speed by requestAnimationFrame and elapsed time. " if game else "Every button and field really works; wrong input gets a helpful message. Content that belongs to the user and isn't in the wish stands in [brackets]. ")
                      + "Wrap localStorage in try/catch. A calm, distinct look: two colours and good spacing, no emoji as icons. Finish the file completely, up to </html>. Answer with the HTML only, in one fence.", "html", 9000)
    t = re.search(r"<title>(.*?)</title>", code, re.S | re.I)
    o.title = " ".join(t[1].split())[:60] if t and t[1].strip() else _cap(o.topic)
    code = re.sub(r"<script\b[^>]*\bsrc=[^>]*>\s*</script>|<link\b[^>]*\bhref=[\"']https?:[^>]*>", "", code, flags=re.I)
    code = re.sub(r"<head\b[^>]*>", lambda m: m[0] + "\n" + _LOCKED, code, count=1, flags=re.I) if re.search(r"<head\b", code, re.I) else _LOCKED + code
    return [_text(o.file("html"), code)]


def _project(o: Order) -> list[Path]:
    """A project of several files, as a zip file.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The zip file.
    """
    d = o.plan('Plan a small working project with 3 to 10 text files, a README.md with the steps to start it among them. Form: {"title": "...", "name": "folder-name", "files": [{"path": "src/main.py", "job": "what stands in it, and which names other files use from it"}]}', lambda x: 2 <= len(x["files"]) <= 16 and all(f["path"] for f in x["files"]), 1800)
    root = re.sub(r"[^\w-]+", "-", str(d.get("name") or o.title).lower()).strip("-")[:40] or "project"
    files, tree = {}, "\n".join(f"- {f['path']}: {f.get('job') or ''}" for f in d["files"])
    for i, f in enumerate(d["files"]):
        p = re.sub(r"^(?:\./)+|^/+", "", str(f["path"]).replace("\\", "/"))
        if ".." in p.split("/") or not re.fullmatch(r"[\w ./@+-]{1,120}", p) or re.match(r"[A-Za-z]:", p):
            continue
        o.tell(20 + int(65 * i / len(d["files"])), f"writing {p}")
        code = fenced(o.text(f"The project \"{o.title}\" has these files:\n{tree}\n\nWrite the whole file {p}, so that it fits the others exactly. No placeholders; no real keys or passwords. Answer with its content only, in one fence.", 3500))
        wrong = fault(p.rpartition(".")[2], code)
        if wrong and wrong != "?":
            code = fenced(o.text(f"This file {p} has a mistake: {wrong}.\n```\n{code[:14000]}\n```\nAnswer with the whole corrected file only, in one fence.", 3500))
            wrong = fault(p.rpartition(".")[2], code)
            if wrong and wrong != "?":
                o.note.append(f"{p} still has a mistake: {wrong}.")
        files[p] = code
    with zipfile.ZipFile(o.at / f"{root}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p, t in files.items():
            z.writestr(f"{root}/{p}", t)
    o.note.append(f"{plural(len(files), 'file')}. I haven't run them; read them and start with README.md.")
    return [o.at / f"{root}.zip"]


def _notebook(o: Order) -> list[Path]:
    """A Jupyter notebook.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The file.

    Raises:
        ValueError: When its code is broken.
    """
    t = o.text("Write a notebook as Markdown: '# title', short explanations, and Python code in ```python fences. Each fence is one cell; they build on each other, run from top to bottom, and use only numpy, pandas, matplotlib, scipy and scikit-learn. Make example data in the notebook instead of loading files. No remarks outside the notebook.", 6000)
    t = _bare(t)
    cells = [("code", c.strip("\n")) if i % 2 else ("markdown", c.strip()) for i, c in enumerate(re.split(r"```(?:python|py)?[ \t]*\n(.*?)\n?```", t, flags=re.S)) if c.strip()]
    bad = [fault("py", re.sub(r"^\s*[%!].*$", "pass", c, flags=re.M)) for k, c in cells if k == "code"]
    if not bad or any(bad):
        raise ValueError(f"The code in the notebook had a mistake ({next((b for b in bad if b), 'there was none')}). Ask again")
    h = re.search(r"^# (.+)$", t, re.M)
    o.title = h[1].strip()[:60] if h else _cap(o.topic)
    lines = lambda s: s.splitlines(keepends=True)                                              # noqa: E731
    nb = {"cells": [{"cell_type": k, "id": f"c{i}", "metadata": {}, "source": lines(c), **({"execution_count": None, "outputs": []} if k == "code" else {})} for i, (k, c) in enumerate(cells)], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    o.note.append("Its form is checked, but I haven't run the cells.")
    return [_text(o.file("ipynb"), json.dumps(nb, ensure_ascii=False, indent=1))]


def _plain(o: Order) -> list[Path]:
    """Any other file that is text: settings, data, markup.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.
    """
    out = []
    for k in o.kinds:
        t = _source(o, f"Write the content of a .{k} file for this. Complete and valid. No real keys or passwords: put EXAMPLE there. Answer with the content only, in one fence.", k)
        o.title = o.title or _cap(o.topic)
        out.append(_text(o.file(k), t))
    return out


# -- people, days, places, subtitles -----------------------------------------------------------------------------------------

def _contact(o: Order) -> list[Path]:
    """Contacts for a phone.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The file.

    Raises:
        ValueError: Without a name and a way to reach somebody.
    """
    body = o.own or re.sub(r"^.*?\b(?:v-?cards?|vcf(?: file)?|contacts?(?: file| card)?)\b\s*(?:for|of|with|:)?\s*", "", o.wish, flags=re.I)
    people = [p for p in map(cards.person, re.split(r"[;\n]", body)) if p.get("name") and (p.get("phone") or p.get("mail"))]
    if not people:
        raise ValueError("Give me a name with a number or address, like \"make a vcard: Asha Rao, design engineer, asha@voltix.in, 98765 43210\"")
    e = lambda s: re.sub(r"([\\,;])", r"\\\1", str(s)).replace("\n", "\\n")                          # noqa: E731
    out = []
    for p in people:
        a, _, b = p["name"].rpartition(" ")
        rows = ["BEGIN:VCARD", "VERSION:3.0", f"N:{e(b)};{e(a)};;;", f"FN:{e(p['name'])}"]
        rows += [f"{k}:{e(p[f])}" for k, f in (("ORG", "firm"), ("TITLE", "role"), ("TEL;TYPE=CELL", "phone"), ("EMAIL", "mail"), ("URL", "web")) if p.get(f)] + ([f"ADR:;;{e(p['place'])};;;;"] if p.get("place") else [])
        out += [*rows, "END:VCARD"]
    o.title = people[0]["name"] if len(people) == 1 else "Contacts"
    p = o.file("vcf")
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write("\r\n".join([*out, ""]))
    return [p]


def _events(o: Order) -> list[Path]:
    """A calendar file that any calendar app can import.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The file.
    """
    ok = lambda s: datetime.strptime(str(s), "%Y-%m-%d %H:%M" if " " in str(s) else "%Y-%m-%d")        # noqa: E731
    now = datetime.now()
    with creative.own_text():                                                                        # your appointments stay here
        d = o.plan(f'Today is {now:%A, %Y-%m-%d}. List the appointments of the wish; don\'t add any. Form: {{"title": "...", "events": [{{"what": "...", "start": "2027-01-14 18:30", "end": "2027-01-14 19:30", "where": "", "every": "day|week|month|year or empty"}}]}}. For a whole day leave the time out.', lambda x: len(x["events"]) >= 1 and all(ok(e["start"]) and e["what"] for e in x["events"]), 2500)
    e_ = lambda s: re.sub(r"([\\,;])", r"\\\1", str(s)).replace("\n", "\\n")                          # noqa: E731
    rows, said = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Hestia//Orpheus//EN"], []
    for i, e in enumerate(d["events"][:200]):
        a, whole = ok(e["start"]), " " not in str(e["start"])
        try:
            b = ok(e.get("end"))
        except ValueError:
            b = a
        b = max(b, a + (timedelta(days=1) if whole else timedelta(minutes=30)))
        form = "%Y%m%d" if whole else "%Y%m%dT%H%M%S"
        kind = ";VALUE=DATE" if whole else ""
        every = {"day": "DAILY", "week": "WEEKLY", "month": "MONTHLY", "year": "YEARLY"}.get(str(e.get("every") or "").lower())
        rows += ["BEGIN:VEVENT", f"UID:{int(now.timestamp())}-{i}@hestia", f"DTSTAMP:{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}", f"DTSTART{kind}:{a.strftime(form)}", f"DTEND{kind}:{b.strftime(form)}", f"SUMMARY:{e_(e['what'])}", *([f"LOCATION:{e_(e['where'])}"] if e.get("where") else []), *([f"RRULE:FREQ={every}"] if every else []), "END:VEVENT"]
        said.append(f"{e['what']}: {a:%a %d %b %Y}{'' if whole else f' {a:%H:%M}'}")
    p = o.file("ics")
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write("\r\n".join([*rows, "END:VCALENDAR", ""]))
    o.note.append("In it: " + "; ".join(said[:6]) + ("; and more" if len(said) > 6 else "") + ". Your own calendar isn't touched; open the file to add them.")
    return [p]


def _map(o: Order) -> list[Path]:
    """Places on a map: for Google Earth and Maps, GPS devices, and as a page.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.

    Raises:
        ValueError: When no place was found.
    """
    import html
    given = [x.strip() for x in re.split(r"[,;\n]", o.own or o.wish.partition(":")[2]) if x.strip()]
    if not given:
        d = o.plan('Name the real places that belong on this map, in the order of a journey when it is one, at most 20, each so that OpenStreetMap finds it. Form: {"title": "...", "places": ["Shaniwar Wada, Pune", "..."]}', lambda x: len(x["places"]) >= 1, 900)
        given = [str(p) for p in d["places"]]
    found, lost = [], []
    for i, name in enumerate(given[:25]):
        o.tell(30 + int(50 * i / len(given)), f"finding {name[:30]}")
        try:
            got = hub.get("nominatim", "https://nominatim.openstreetmap.org/search", params={"q": name, "format": "jsonv2", "limit": 1}, ttl=30 * 86400)
            found.append((name.split(",")[0], float(got[0]["lat"]), float(got[0]["lon"])))
        except (ValueError, LookupError, TypeError) as exc:
            logger.info("%s wasn't found: %s", name, exc)
            lost.append(name)
        time.sleep(1.1)                                                                              # OpenStreetMap asks for one question a second
    if not found:
        raise ValueError("OpenStreetMap found none of those places, or doesn't answer right now")
    o.title, way, out = o.title or _cap(o.topic), bool(re.search(r"trip|route|journey|tour|ride|drive|track", o.wish, re.I)), []
    for k in o.kinds:
        p, e = o.file(k), html.escape
        if k == "kml":
            line = f"<Placemark><name>Way</name><LineString><tessellate>1</tessellate><coordinates>{' '.join(f'{b},{a}' for _, a, b in found)}</coordinates></LineString></Placemark>" if way else ""
            _text(p, f'<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>{e(o.title)}</name>' + "".join(f"<Placemark><name>{e(n)}</name><Point><coordinates>{b},{a}</coordinates></Point></Placemark>" for n, a, b in found) + line + "</Document></kml>\n")
        elif k == "gpx":
            _text(p, '<?xml version="1.0" encoding="UTF-8"?>\n<gpx version="1.1" creator="Hestia" xmlns="http://www.topografix.com/GPX/1/1">' + "".join(f'<wpt lat="{a}" lon="{b}"><name>{e(n)}</name></wpt>' for n, a, b in found) + (f"<rte><name>{e(o.title)}</name>" + "".join(f'<rtept lat="{a}" lon="{b}"><name>{e(n)}</name></rtept>' for n, a, b in found) + "</rte>" if way else "") + "</gpx>\n")
        elif k == "geojson":
            _text(p, json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"name": n}, "geometry": {"type": "Point", "coordinates": [b, a]}} for n, a, b in found] + ([{"type": "Feature", "properties": {"name": "Way"}, "geometry": {"type": "LineString", "coordinates": [[b, a] for _, a, b in found]}}] if way else [])}, ensure_ascii=False, indent=1))
        else:
            with open(p, "w", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerows([("name", "latitude", "longitude"), *found])
        out.append(p)
    o.by.append("OpenStreetMap")
    o.note.append(f"{plural(len(found), 'place')}" + (f"; not found: {', '.join(lost[:5])}" if lost else "") + ("; the line goes straight from place to place, not along roads" if way else "") + ".")
    return out


def _subtitles(o: Order) -> list[Path]:
    """Subtitles for a text, timed by how long one reads.

    Args:
        o (Order): The wish.

    Returns:
        list[Path]: The files.

    Raises:
        ValueError: Without a text.
    """
    body = o.own or o.wish.partition(":")[2]
    if len(body.split()) < 2:
        raise ValueError("Give me the words after a colon, or name a text file. For the speech in a film say \"transcribe\" and its name")
    rows, t = [], 0.0
    for s in re.split(r"(?<=[.!?।])\s+|\n+", body.strip()):
        words = s.split()
        for i in range(0, len(words), 12):
            part = " ".join(words[i:i + 12])
            d = max(1.4, len(part) / 15)
            rows.append((t, t + d, part))
            t += d + 0.12
    stamp = lambda x, dot: f"{int(x // 3600):02d}:{int(x // 60 % 60):02d}:{int(x % 60):02d}{dot}{int(x % 1 * 1000):03d}"       # noqa: E731
    o.title, out = "Subtitles", []
    for k in o.kinds:
        dot = "," if k == "srt" else "."
        out.append(_text(o.file(k), ("" if k == "srt" else "WEBVTT\n\n") + "\n".join(f"{i}\n{stamp(a, dot)} --> {stamp(b, dot)}\n{w}\n" for i, (a, b, w) in enumerate(rows, 1))))
    o.note.append("The times are guessed from the length of the words.")
    return out


# -- pages of my own ---------------------------------------------------------------------------------------------------------

def _js(d: Any) -> str:
    """Data for a script in a page.

    Args:
        d (Any): It.

    Returns:
        str: JSON that can't end the script.
    """
    return json.dumps(d, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", " ").replace("\u2029", " ")


def _page(title: str, body: str) -> str:
    """A page round a small program.

    Args:
        title (str): Its title.
        body (str): What stands in it.

    Returns:
        str: HTML.
    """
    import html
    t = html.escape(title)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">{_LOCKED}<meta name="viewport" content="width=device-width, initial-scale=1"><title>{t}</title>
<style>:root{{color-scheme:light dark;--a:#2f5f66;--b:light-dark(#fff,#20272d)}}body{{font:18px/1.5 system-ui,sans-serif;max-width:720px;margin:0 auto;padding:24px;background:light-dark(#f3f5f6,#14181c);color:light-dark(#1d2228,#e8ecef)}}h1{{font-size:28px;line-height:1.2}}button{{font:inherit;min-height:48px;padding:10px 18px;border-radius:10px;border:1.5px solid light-dark(#8b98a2,#66737d);background:var(--b);color:inherit;cursor:pointer}}button:focus-visible{{outline:3px solid #f2a600;outline-offset:2px}}.main{{background:var(--a);color:#fff;border-color:var(--a)}}.row{{display:flex;flex-wrap:wrap;gap:10px;margin-top:18px}}</style>
</head><body><h1>{t}</h1>{body}</body></html>
"""


_FLASH = """<style>#c{width:100%;min-height:280px;font-size:24px;border-radius:16px;padding:28px;white-space:pre-line}#c.back{border-color:var(--a);border-width:3px}</style>
<p id="n" aria-live="polite"></p><button id="c"></button>
<div class="row"><button id="p">Before</button><button id="k">I knew it</button><button id="x" class="main">Again later</button></div><p>Space turns the card, the arrow keys change it.</p>
<script>const D=DATA;let q=D.map((_,i)=>i),i=0,b=false;const $=s=>document.getElementById(s);
function s(){if(!q.length){$('n').textContent='All '+D.length+' cards known.';$('c').textContent='Start again';return}i=(i+q.length)%q.length;$('n').textContent=q.length+' of '+D.length+' cards left';$('c').textContent=D[q[i]][b?1:0];$('c').className=b?'back':''}
$('c').onclick=()=>{if(!q.length){q=D.map((_,i)=>i);i=0;b=false}else b=!b;s()};$('x').onclick=()=>{i++;b=false;s()};$('p').onclick=()=>{i--;b=false;s()};$('k').onclick=()=>{q.splice(i,1);b=false;s()};
addEventListener('keydown',e=>{if(e.key==='ArrowRight')$('x').click();if(e.key==='ArrowLeft')$('p').click();if(e.key===' '&&e.target===document.body){e.preventDefault();$('c').click()}});s()</script>"""

_QUIZ = """<style>.q{margin:28px 0}.q b{display:block;margin-bottom:10px}.q button{display:block;width:100%;text-align:left;margin:8px 0}.ok{border-color:#008a17!important;border-width:3px!important}.no{border-color:#d03334!important;border-width:3px!important}#e{font-size:22px;font-weight:700}</style>
<div id="l"></div><p id="e" role="status"></p><div class="row"><button class="main" id="r">Start again</button></div>
<script>const D=DATA;let ok=0,n=0;const L=document.getElementById('l'),E=document.getElementById('e');
D.forEach((q,i)=>{const d=document.createElement('div'),h=document.createElement('b'),w=document.createElement('p');d.className='q';h.textContent=(i+1)+'. '+q.ask;d.append(h);const bs=q.choices.map((c,j)=>{const b=document.createElement('button');b.textContent=c;b.onclick=()=>{bs.forEach(x=>x.disabled=true);bs[q.right].classList.add('ok');bs[q.right].append(' (right)');if(j!==q.right){b.classList.add('no');b.append(' (your answer)')}else ok++;n++;w.textContent=q.why;E.textContent=n===D.length?'You got '+ok+' of '+D.length+' right.':ok+' of '+n+' right so far'};d.append(b);return b});d.append(w);L.append(d)});
document.getElementById('r').onclick=()=>location.reload()</script>"""

# -- what there is -----------------------------------------------------------------------------------------------------------

_PRINT = ("pdf", "png", "svg", "jpg")
_DOC = documents.KINDS
#: Name, how a wish names it, the usual formats, the possible formats, the maker, an example. The first that fits is taken.
KINDS: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...], Callable[[Order], list[Path]], str], ...] = (
    ("notebook", r"(?:jupyter|colab|ipynb)(?: notebook)?", ("ipynb",), ("ipynb",), _notebook, "a jupyter notebook about linear regression"),
    ("project", r"(?:(?:python|flask|django|fastapi|react|vue|node|express|arduino|java|c\+\+|rust|go|android|flutter|coding|code|software) (?:[\w-]+ )?project|project (?:skeleton|scaffold|template)|boilerplate|(?:code ?base|repo(?:sitory)?))", ("zip",), ("zip",), _project, "a flask project for a book club"),
    ("flashcards", r"(?:flash ?cards?|anki(?: (?:deck|cards?))?|revision cards?)", ("apkg", "html", "pdf"), ("apkg", "html", "pdf", "csv", "xlsx", "docx", "json"), _flash, "20 flashcards about entropy"),
    ("quiz", r"(?:quiz|question papers?|test paper|exam paper|mock (?:test|exam)|mcqs?|worksheet|question bank)", ("html", "pdf"), ("html", "pdf", "docx", "json", "md", "txt", "odt"), _quiz, "a question paper on fluid mechanics"),
    ("puzzle", r"(?:cross ?word|word ?search|sudokus?|maze|labyrinth)(?: puzzles?)?", ("pdf",), _PRINT, _puzzle, "a crossword about machines"),
    ("certificate", r"certificates?", ("pdf",), _PRINT, _certificate, "a certificate for Riya for winning the robot race"),
    ("business card", r"(?:business|visiting) cards?", ("pdf", "png"), _PRINT, _business, "a business card: Asha Rao, design engineer, Voltix"),
    ("invitation", r"invit(?:ation|e)(?: cards?)?|greeting card|birthday card", ("pdf", "png"), _PRINT, _print, "an invitation for a house warming on 9 January"),
    ("name tags", r"(?:name ?tags?|name badges?|badges|place cards|labels|address labels)", ("pdf",), _PRINT, _tags, "name tags for the Tech Fest: Riya, Amit, Neha"),
    ("menu", r"(?:(?:restaurant |cafe |food |dinner |party )?menu(?: card)?|price list|rate card)", ("pdf",), _PRINT, _menu, "a menu card for a chai stall"),
    ("infographic", r"info ?graphics?", ("png", "pdf"), _PRINT, _infographic, "an infographic about saving water"),
    ("flyer", r"(?:flyers?|flier|leaflet|pamphlet|brochure|hand ?bill|poster)", ("pdf", "png"), _PRINT, _print, "a flyer for a tech fest on 12 March in Pune"),
    ("banner", r"(?:(?:linkedin|twitter|youtube|facebook|instagram|web|profile) )?(?:banner|cover (?:photo|image)|channel art|thumbnail|instagram post|social media post)", ("png",), _PRINT, _print, "a linkedin banner for a mechanical engineer"),
    ("bar code", r"bar ?codes?", ("png", "svg"), _PRINT, _barcode, "a bar code for BOLT-M8-40"),
    ("calendar file", r"(?:\.?ics(?: file)?|calendar file|ical(?:endar)? file)", ("ics",), ("ics",), _events, "an ics file for guitar class every Monday at 6 pm"),
    ("contact", r"(?:v-?cards?|vcf(?: file)?|contact (?:card|file))", ("vcf",), ("vcf",), _contact, "a vcard: Asha Rao, asha@voltix.in"),
    ("calendar", r"(?:(?:wall|printable|monthly|yearly|year|month) )*calendar(?: page| poster)?", ("pdf",), _PRINT, _calendar, "a printable calendar for 2027"),
    ("subtitles", r"(?:subtitles?|captions? file|srt(?: file)?|vtt(?: file)?)", ("srt",), ("srt", "vtt"), _subtitles, "subtitles: Welcome to the lab. Today we test a fuel cell."),
    ("diagram", r"(?:flow ?-?charts?|mind ?-?maps?|concept map|(?:sequence|block|process|tree|architecture|system|uml|class|state|er|entity relationship|cycle|network|data ?flow|fishbone|life ?cycle) diagrams?|diagrams?|org(?:ani[sz]ation(?:al)?)? ?charts?|family tree|decision tree|time ?-?lines?|gantt(?: chart)?|hierarchy chart)", ("svg", "png", "pdf"), (*_PRINT, "drawio", "mmd"), _diagram, "a flowchart of how a login works"),
    ("map", r"(?:(?:trip |route |travel |place )?map(?: file)?|(?:kml|gpx|geo ?json)(?: file| track| route)?)", ("kml", "gpx", "geojson"), ("kml", "gpx", "geojson", "csv"), _map, "a map of the forts near Pune"),
    ("chart", r"(?:(?:bar|pie|line|donut|doughnut|scatter|area|column) (?:chart|graph|plot)s?|charts?)", ("png", "svg"), ("png", "svg", "pdf", "xlsx"), _chart, "a bar chart of sales: jan 10, feb 20, mar 15"),
    ("notes", r"(?:midi?(?: file)?|sheet music|music ?xml|musical score|music notation|notes for (?:piano|violin|flute|guitar))", ("mid", "musicxml", "pdf"), ("mid", "musicxml", "pdf"), _score, "a midi of a calm piano piece"),
    ("sound effect", r"(?:(?:[\w-]+ )?sound effects?|sfx|ring ?tone|notification sound)", ("mp3", "wav"), ("mp3", "wav"), _effect, "a coin sound effect"),
    ("speech", r"(?:mp3|wav|audio(?: file)?|voice (?:note|over|recording))", ("mp3",), ("mp3", "wav"), _speech, "an mp3 saying the shop opens at nine"),
    ("meme", r"memes?", ("jpg",), ("jpg", "png", "webp"), _image, "a meme of a tired cat saying monday again"),
    ("sticker", r"(?:whats ?app |telegram )?stickers?", ("webp", "png"), ("webp", "png"), _image, "a sticker of a happy samosa"),
    ("colouring page", r"colou?ring (?:page|sheet|picture|book page)s?|line art", ("pdf", "png"), ("pdf", "png", "jpg"), _image, "a colouring page of a dragon"),
    ("animation", r"(?:animated |looping )*(?:gifs?|animations?)", ("gif", "mp4"), ("gif", "mp4", "webp"), _motion, "a gif of a bouncing ball"),
    ("icon", r"(?:(?:app|web|vector|svg|flat|simple) )*(?:icons?|favicon|svgs?|vector (?:logo|image|drawing|graphic)|ico(?: file)?|svg logo)", ("svg", "png"), ("svg", "png", "ico", "pdf", "webp", "jpg"), _icon, "an app icon of a flame in a house"),
    ("3D model", r"(?:(?:3d|glb|stl|obj|3mf|open ?scad)(?: print(?:able|ed)?)?(?: (?:model|object|figure|file|design|shape))?|cad model|3d print)", ("glb", "stl"), ("glb", "stl", "obj", "3mf", "scad", "png"), _solid, "a 3d model of a chess pawn"),
    ("drawing", r"(?:dxf(?: file| drawing)?|2d (?:cad )?drawing|floor ?plan|laser ?-?cut(?:ting)?(?: file| template)?|autocad drawing|cutting template)", ("dxf", "pdf", "svg"), ("dxf", "pdf", "svg", "png"), _drafting, "a dxf of a 100 by 60 mm plate with four 6 mm holes"),
    ("presentation", r"(?:presentations?|power ?points?|slides|slide ?deck|pitch deck|pptx?)", ("pptx",), _DOC, _document, "a presentation about hydrogen storage as pdf and pptx"),
    ("app", r"(?:(?:web|mobile|browser|mini|small|simple|little|tiny|html|single page) )*(?:web ?sites?|web ?pages?|landing page|web ?apps?|apps?|games?|calculator|dashboard|simulator|portfolio(?: site| page)?|html(?: page| file)?|stop ?watch app|to-?do app)", ("html",), ("html",), _web, "a snake game"),
    ("table", r"(?:spread ?sheets?|excel(?: (?:sheet|file))?|xlsx?|work ?book|tables?|csv(?: file)?|tsv(?: file)?|data ?sets?|sample data|test data|dummy data|sqlite(?: database| file)?|database|tracker(?: sheet)?)", ("xlsx",), ("xlsx", "csv", "tsv", "json", "yaml", "xml", "sqlite", "sql", "html", "md", "pdf", "docx"), _table, "a csv of ten test users"),
    ("program", r"(?:(?:[\w+#.-]+ ){0,3}(?:script|program|code|sketch|macro|snippet|function|class|stylesheet|shader)|docker ?file|batch file|sql query|regex)", ("*",), ("*",), _code, "a python script that renames photos by date"),
    ("picture", r"(?:png|jpe?g|webp)(?: (?:image|picture|file))?", ("png",), ("png", "jpg", "webp", "pdf", "bmp"), _image, "a png of a red bicycle"),
    ("data file", r"(?:json|ya?ml|xml|toml|ini|config(?:uration)?)(?: (?:file|config(?:uration)?))?", ("json",), ("json", "yaml", "xml", "toml", "ini"), _plain, "a yaml config for a docker compose web server"),
    ("document", r"(?:pdfs?|word(?: (?:doc(?:ument)?|file))|docx?|documents?|e-?books?|epubs?|latex(?: (?:document|file|report|article))?|markdown(?: file)?|rtf|odt|text file|txt(?: file)?|(?:\w+ )?reports?|(?:\w+ )?cover letter|resume|cv|curriculum vitae|(?:\w+ )?proposal|white ?paper|(?:\w+ )?manual|(?:\w+ )?handbook|user guide|study guide|cheat ?sheet|hand ?out|news ?letter|press release|agenda|(?:\w+ )?contract|(?:\w+ )?agreement|sop|standard operating procedure|case study|lab report|syllabus|(?:study|lesson|business|project|marketing|training|test|revision) plan|one-?pager|fact ?sheet|application form|form|questionnaire|survey|checklist|time ?table|itinerary|letter ?head)", ("pdf",), (*_DOC, "png", "jpg"), _document, "a 6 page report about fuel cells as word and pdf"),
)
_NAMES = {k[0]: k for k in KINDS}
#: Things that can't be a file from me, and what can be done instead.
_CANNOT = (
    (r"\bexe\b|\bmsi\b|installer|windows (?:app|program)|desktop app", "I can't build a finished .exe. I can write the program (\"make a python script that …\"); \"pip install pyinstaller\" and \"pyinstaller --onefile\" on this laptop turn it into one"),
    (r"\bapk\b|\bipa\b|android app|iphone app|ios app|play store app", "I can't build a signed phone app. I can make a web app in one file (\"make an app that …\"), which you can open on the phone and add to its home screen"),
    (r"\bfont\b|typeface|\bttf\b|\botf\b", "I can't draw a whole font. fontstruct.com and calligraphr.com do that for free; I can make single letters as SVG"),
    (r"\bpsd\b|photoshop file|figma file|\.ai file|illustrator file|premiere project|after effects|blender file|\bdwg\b|solidworks|fusion 360 file|\bstep file|\bsldprt", "That is the private format of one program, and only that program writes it properly. I can give you what it opens: SVG, PNG, PDF or DXF for drawings, GLB, STL or OBJ for models, MP4 for film"),
)


def kind_of(wish: str) -> Optional[str]:
    """What a wish asks for.

    Args:
        wish (str): Without "make me a".

    Returns:
        Optional[str]: Of ``KINDS``; None when it isn't something I know.
    """
    first = " ".join(wish.partition("\n")[0].split())
    head = re.split(r"\s+(?:about|on|of|for|that|which|with|from|showing|explaining|comparing|to|where|who|called|named|saying|in|as|by)\b|:|,", first, maxsplit=1, flags=re.I)[0]
    head = re.sub(r"^(?:an?|the|some|my|our|\d{1,3}(?:[ -](?:page|slide|word|chapter|question|card|minute|second|month|day|week)s?)?|one|two|three|four|five|six|ten|new|quick|short|long|small|big|simple|nice|cool|beautiful|professional|modern|printable|interactive|animated|detailed|complete|full|good|free|basic|easy|medium|hard|blank)\s+", "", head, flags=re.I) if head else first
    for _ in range(4):
        head = re.sub(r"^(?:an?|new|quick|short|long|small|big|simple|nice|cool|beautiful|professional|modern|printable|interactive|detailed|complete|full|good|basic|easy|medium|hard|blank|colou?rful|\d{1,3}(?:[ -](?:page|slide|word|chapter|question|card|minute|second|month|day|week)s?)?)\s+", "", head, flags=re.I)
    for name, rx, *_ in KINDS:
        if re.fullmatch(rf"(?:[\w'+#.-]+ ){{0,3}}?(?:{rx})(?: (?:file|page|design|template|sheet|format))?", head, re.I):
            return name
    return None


def cannot(wish: str) -> str:
    """Why a wish can't be a file from me.

    Args:
        wish (str): It.

    Returns:
        str: The reason and another way; "" when it can.
    """
    first = wish.partition("\n")[0]
    head = re.split(r"\s+(?:about|on|of|for|that|which|with|to)\b|:", first, maxsplit=1, flags=re.I)[0]
    if _NOT.search(first) or _PAPER.search(head):
        return "I don't make papers that pass for an official or somebody else's document. A sample with \"SAMPLE\" on it, or a letter that asks the office for a new one, I can write"
    if _BAD.search(first):
        return "I don't make programs or parts that are meant to do harm"
    return next((why for rx, why in _CANNOT if re.search(rx, first, re.I)), "")


def order(wish: str, at: Path, own: str = "", kind: str = "", picture: Optional[Path] = None, seed: int = 0, private: bool = False) -> Order:
    """Read a wish.

    Args:
        wish (str): What to make, without "make me a".
        at (Path): Where its files go.
        own (str): A text of yours that it goes by. Defaults to ``''``.
        kind (str): Of ``KINDS``. Defaults to what the wish says.
        picture (Optional[Path]): A picture of yours that it uses. Optional.
        seed (int): Chance. Defaults to ``0``.
        private (bool): Whether the text stays on this computer. Defaults to ``False``.

    Returns:
        Order: What will be made.

    Raises:
        ValueError: When it can't be made, or it isn't clear what it is.
    """
    creative.decent(f"{wish} {own[:4000]}")
    if why := cannot(wish):
        raise ValueError(why)
    kind = kind or kind_of(wish) or ""
    if not kind:
        raise ValueError("I'm not sure what that should be. Name the thing or the format, like \"make a flowchart of …\", \"make a pdf about …\". \"What can you make\" lists everything")
    _, _, usual, may, _, _ = _NAMES[kind]
    named = formats(wish)
    want = tuple(k for k in named if k in may)
    if kind == "table" and "json" in named and not want:
        want = ("json",)
    if named and not want and may != ("*",) and not set(named) & {"html", "svg"}:
        raise ValueError(f"I can't make a {kind} as .{named[0]}. I can make it as {', '.join(may)}")
    if kind == "document" and not want and re.search(r"\be-?book\b", wish, re.I):
        want = ("epub", "pdf")
    if kind == "data file" and not want and re.search(r"\bini\b", wish, re.I):
        want = ("ini",)
    return Order(wish, kind, want or usual, at, own, private, picture=picture, seed=seed)


def make(o: Order) -> list[Path]:
    """Make it, and see that every file is there.

    Args:
        o (Order): What to make.

    Returns:
        list[Path]: The files.

    Raises:
        ValueError: When nothing came of it.
    """
    o.at.mkdir(parents=True, exist_ok=True)
    o.tell(10, "thinking it through")
    files = [p for p in dict.fromkeys(_NAMES[o.kind][4](o)) if p.is_file() and p.stat().st_size]
    if not files:
        raise ValueError("Nothing came of it. Ask again, or say it in other words")
    return files


def listing() -> str:
    """Everything that can be made, in words.

    Returns:
        str: A line for each kind.
    """
    return "\n".join(f"- {_cap(name)} ({', '.join(may) if may != ('*',) else 'over thirty languages'}): \"make {example}\"" for name, _, _, may, _, example in KINDS)
