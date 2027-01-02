"""
modules/orpheus/forge_skills.py

What you say to have any kind of file made ("make a flowchart of ... as pdf"), or turned into another kind ("convert a.docx to pdf").
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from core import convert, creative, documents
from core.local_files import homes, new, pick
from core.skills import Skills, listed, plural
from modules.orpheus import forge

SKILLS = Skills("orpheus")
_EXT = "|".join(sorted(convert.ALL, key=len, reverse=True))
#: Things of yours that other modules know about.
_MINE = re.compile(r"\bmy (?:own )?(?:spending|expenses|sleep|steps|health|weight|heart|week|day|month|meetings|appointments|reminders|emails?|inbox|portfolio (?:value|report)|investments|stocks|pantry|kitchen|workouts?|devices|network|laptop|computer|phone|bank)\b|\b(?:backup|incident|security|status|daily|weekly|monthly|health|spending|expense|morning|evening) report\b", re.I)
#: Kinds for which words after a colon are what the file holds; for all others they say more about the wish.
_HOLDS = {"document", "presentation", "table", "flashcards", "quiz", "diagram", "chart", "puzzle", "name tags", "business card", "contact", "calendar", "calendar file", "map", "subtitles", "speech", "menu", "certificate"}
_PRIVATE = {"document", "contact", "business card", "calendar file"}


def _wanted(m: dict) -> bool:
    """Whether a request is for a file that I make.

    Args:
        m (dict): ``v`` the verb and ``w`` the wish.

    Returns:
        bool: True if so.
    """
    if re.fullmatch(r"(?:a |an )?(?:new |blank |empty )*(?:word|excel|powerpoint|text|notepad) (?:file|document|doc|sheet|workbook|spreadsheet|presentation) (?:called|named|titled) [^,:]{1,60}", (m.get("w") or "").strip(), re.I) and not re.search(r"\b(?:about|with|that|containing|explaining|for)\b", m["w"], re.I):
        return False                                        # an empty file with a name: Tethys makes it
    v, w = (m.get("v") or "make").lower(), m.get("w") or ""
    first = w.partition("\n")[0]
    if re.search(r"\b(?:about|on|of|for|from|with|that)$", first.strip(), re.I) or _MINE.search(first) or re.search(r"\bitinerary\b|\blaptop report\b|\bpdf report\b", first, re.I) and not re.search(r"\bas (?:an? )?\w+", first):
        return False
    kind = forge.kind_of(w)
    if v in ("give me", "i need", "i want") and len(w.split()) < 5:                       # "give me an ics" means something that is there already
        return False
    if kind == "document" and re.search(r"\breports?\b", first, re.I) and not forge.formats(first) and not re.search(r"\d+ ?-?(?:page|word)", first):
        return False                                                                     # a report with sources is Athena's
    if kind == "document" and re.fullmatch(r"(?:an? |the )?(?:pdf|word|docx?|latex|document|markdown|epub|txt|rtf|odt)(?: (?:file|document|report))?", w.strip(), re.I):
        return False                                                                     # about what?
    if kind is None:
        return bool(forge.cannot(w)) and v not in ("write", "draw", "i want", "i need", "give me") and len(w.split()) < 14
    if v in ("write", "i need", "i want", "give me", "draft"):
        return kind in ("program", "notebook", "project", "data file") or bool(forge.formats(first)) and kind != "speech"
    return v != "draw" or kind in ("diagram", "chart", "drawing", "map", "colouring page", "icon")


def _source(words: str) -> tuple[Path, str]:
    """The file that a wish names, and the wish without it.

    Args:
        words (str): Such as "flashcards from chapter3.pdf".

    Returns:
        tuple[Path, str]: Both.

    Raises:
        ValueError: When the file can't be found.
    """
    m = re.search(rf"\s*\b(?:from|out of|of|with|using|based on)\s+(?:the file |my file |the |my )?(?P<f>[\"“']?[^\"”'\n]*?\.(?:{_EXT})[\"”']?)(?=\s|$|,)", words, re.I)
    if m is None:
        return Path(), words
    p = pick(m["f"], tuple(f".{e}" for e in convert.ALL))
    if p is None:
        raise ValueError(f"I can't find {m['f']}. Give its full path in quotes, or put it on the desktop or in Documents or Downloads")
    return p, (words[:m.start()] + words[m.end():]).strip()


@SKILLS.add("orpheus_make_any", r"(?P<v>make|create|generate|build|design|produce|prepare|write|code|program|draw|draft|give me|i need|i want)(?: me| us)? (?P<w>.+)", check=_wanted)
def make_any(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """Any kind of file: documents, tables, slides, diagrams, charts, cards, quizzes, puzzles, icons, 3D models, notes, apps, code.

    Say, for example: "make a flowchart of how a login works as pdf".

    Args:
        orp (Any): Orpheus.
        text (str): The request; line breaks are kept.
        m (dict): ``w`` what it should be; ``shared`` when the text that comes with it holds nothing of yours.

    Returns:
        tuple[str, dict]: The files, or that they are on their way.

    Raises:
        ValueError: When it can't be made.
    """
    w = (m.get("w") or re.sub(r"^\W*(?:please )?(?:make|create|generate|build|design|produce|prepare|write|code|draw)(?: me| us)? ", "", text, flags=re.I)).strip()
    if why := forge.cannot(w):
        raise ValueError(why)
    first, line, rest = w.partition("\n")                                 # a file is named in the wish itself, not in the text that comes with it
    file, first = _source(first)
    w = first + line + rest
    kind, more = forge.kind_of(w) or "", {}
    own, private = "", False
    cut = re.search(r":\s+|\n", w)
    if cut and kind in _HOLDS:
        own, w = w[cut.end():].strip(), w[:cut.start()].strip()
        private = kind in _PRIVATE or len(own.split()) > 40
        if m.get("shared"):                                                         # Hecate says that nothing in it is about you
            private = False
    if file.name:
        if file.suffix[1:].lower() in convert.PICTURES:
            if kind not in ("meme", "sticker", "colouring page", "picture"):
                raise ValueError(f"I can turn {file.name} into a sticker, a meme, a colouring page or another format. For its text say \"read the text in {file.name}\"")
            more["picture"] = str(file)
        elif file.suffix[1:].lower() in convert.TABLES + convert.DATA:
            rows = convert.table(file)
            own, private = "\n".join("| " + " | ".join("" if c is None else str(c) for c in r) + " |" for r in rows[:400]), True
        else:
            own, private = documents.read(file), True
    s = orp.studio
    got = s.begin("file", w or text, sort=kind, own=private, title=forge.topic(w or text), **({"text": own} if own else {}), **more)
    got = s.wait(got["id"], float(creative.setting("wait", 40)))
    if got["state"] == "failed":
        raise ValueError(got["note"] or "That didn't work; the log has the details")
    if got["state"] != "ready":
        return f"I'm making it now ({got['step']}). I'll tell you when it is ready; /studio shows how far it is.", {"work": got["id"], "status": "making"}
    files = [str((s.folder(got["id"]) / f).resolve()) for f in got["files"]]
    by = [b for b in got["by"] if b]
    return (f"\"{got['name']}\" is ready ({kind or 'file'}):\n" + "\n".join(f"- {f}" for f in files) + (f"\n{got['note']}" if got["note"] else "") + (f"\nWritten by {listed(by)}." if by else "") + "\nOn your phone it is on /studio."), {"work": got["id"], "files": files, "file": files[0], "kind": kind}


@SKILLS.add("orpheus_convert", rf"(?:convert|turn|change|export|save|transform) (?P<f>.+?\.(?:{_EXT})[\"”']?) (?:in)?to (?:an? )?(?P<t>[\w .-]{{2,24}})", rf"(?:convert|export|save) (?P<f2>.+?\.(?:{_EXT})[\"”']?) as (?:an? )?(?P<t2>[\w .-]{{2,24}})",
            rf"(?:merge|join|combine) (?P<j>.+?\.(?:pdf|png|jpe?g|webp|heic).*)", r"(?:extract|take|get|keep|cut out) (?:the )?(?P<pg>(?:last )?pages? ?[\d ,to–&and-]*) (?:from|of|out of) (?P<pf>.+?\.pdf[\"”']?)", r"split (?P<sp>.+?\.pdf[\"”']?)(?: into (?:single )?pages)?",
            rf"(?:compress|shrink|reduce the size of) (?P<c>.+?\.(?:{_EXT})[\"”']?)", rf"make (?P<c2>.+?\.(?:{_EXT})[\"”']?) smaller", r"(?:zip|pack)(?: up)? (?:the |my )?(?P<z>.+)", r"(?:unzip|unpack|extract) (?P<u>.+?\.zip[\"”']?)",
            check=lambda m: not (m.get("t") or m.get("t2")) or convert.kind_there(m.get("t") or m.get("t2") or "") is not None)
def convert_file(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """Turn a file into another kind, join or split PDFs, make a file smaller, pack and unpack. The original stays.

    Say, for example: "convert report.docx to pdf".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): Which of these, and the files.

    Returns:
        tuple[str, dict]: The new files.

    Raises:
        ValueError: When a file can't be found or there is no way.
    """
    every = tuple(f".{e}" for e in convert.ALL)

    def find(words: str, ends: tuple[str, ...] = every) -> Path:
        """The file that is meant.

        Args:
            words (str): Its name.
            ends (tuple[str, ...]): Endings that fit. Optional.

        Returns:
            Path: It.

        Raises:
            ValueError: When it isn't there.
        """
        p = pick(words, ends)
        if p is None:
            raise ValueError(f"I can't find {words.strip()}. Give its full path in quotes, or put it on the desktop or in Documents, Downloads or Pictures")
        return p
    note = ""
    if m.get("j"):
        names = re.findall(r"[\"“'][^\"”']+[\"”']|[^,;\"“”']+?\.(?:pdf|png|jpe?g|webp|heic)\b", m["j"], re.I)
        files = [find(re.sub(r"^\s*(?:and|with|,)\s+", "", n), (".pdf", ".png", ".jpg", ".jpeg", ".webp", ".heic")) for n in names]
        if len(files) < 2:
            raise ValueError("Name at least two files, like \"merge part1.pdf and part2.pdf\"")
        out = [new("orpheus", f"{files[0].stem} joined.pdf")]
        note = f"{plural(convert.join_pdfs(files, out[0]), 'page')}, in the order {listed([f.name for f in files])}."
    elif m.get("pf"):
        import fitz
        p = find(m["pf"], (".pdf",))
        with fitz.open(p) as d:
            some = convert.pages_of(m["pg"], len(d))
        out = [new("orpheus", f"{p.stem} pages.pdf")]
        convert.cut_pdf(p, some, out[0])
        note = f"Page{'s' * (len(some) > 1)} {listed([str(n) for n in some[:20]])} of {p.name}."
    elif m.get("sp"):
        import fitz
        p = find(m["sp"], (".pdf",))
        with fitz.open(p) as d:
            n = len(d)
        if n > 200:
            raise ValueError(f"{p.name} has {n} pages; say which you need, like \"extract pages 3 to 8 from {p.name}\"")
        out = [new("orpheus", f"{p.stem} page {i:03d}.pdf") for i in range(1, n + 1)]
        for i, q in enumerate(out, 1):
            convert.cut_pdf(p, [i], q)
    elif c := m.get("c") or m.get("c2"):
        p = find(c)
        out = [convert.smaller(p, new("orpheus", f"{p.stem} small{p.suffix}"))]
        note = f"{p.stat().st_size / 1e6:.2f} MB became {out[0].stat().st_size / 1e6:.2f} MB."
    elif m.get("z"):
        name = re.sub(r"^(?:folder|file) |[\"“”']| folder$", "", m["z"].strip(), flags=re.I).strip()
        p = next((q for q in (Path(name).expanduser(), *(h / name for h in homes()), *(h for h in homes() if h.name.lower() == name.lower())) if q.exists()), None) or pick(f'"{name}"', every, folders=True) or pick(name, every)
        if p is None:
            raise ValueError(f"I can't find {name}. Give its full path in quotes")
        out = [new("orpheus", f"{p.stem}.zip")]
        n, left = convert.pack(p, out[0])
        note = f"{plural(n, 'file')}, {out[0].stat().st_size / 1e6:.1f} MB." + (f" I left out {plural(left, 'file')} with keys or passwords." if left else "")
    elif m.get("u"):
        p = find(m["u"], (".zip",))
        out = [new("orpheus", p.stem)]
        note = f"{plural(convert.unpack(p, out[0]), 'file')} in that folder. I opened none of them."
    else:
        p, kind = find(m.get("f") or m.get("f2") or ""), convert.kind_there(m.get("t") or m.get("t2") or "") or ""
        if p.suffix[1:].lower() == kind:
            raise ValueError(f"{p.name} is a .{kind} already")
        out, note = convert.convert(p, new("orpheus", f"{p.stem}.{kind}"))
    say = "\n".join(f"- {q}" for q in out[:8]) + (f"\n- and {len(out) - 8} more beside it" if len(out) > 8 else "")
    return f"Done:\n{say}" + (f"\n{note}" if note else ""), {"file": str(out[0]), "files": [str(q) for q in out]}


@SKILLS.add("orpheus_can_make", r"what (?:all |else )?(?:kinds? of (?:files?|things?|outputs?) |files? |formats? |outputs? |things )?(?:can|could) (?:you|hestia|orpheus) (?:all )?(?:make|create|generate|produce|output)(?: for me)?", r"(?:make|create|generate|produce|output) (?:any|every|all) (?:kinds? |forms? |types? |sorts? )?(?:of )?(?:files?|outputs?|formats?)")
def can_make(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """Everything that can be made, and what can't.

    Say, for example: "what kinds of files can you make".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The list.
    """
    return (f"Songs, music videos, films, audiobooks, comics and pictures (\"what can the studio do\"), exact parts and engineering (Hephaestus), and these files:\n{forge.listing()}\n"
            "Add \"as pdf\" or \"as word and pdf\" for the format, a colon and your own text, or \"from notes.docx\" to go by a file of yours. \"Convert a.docx to pdf\" turns one kind into another.\n"
            "I can't make finished .exe or phone apps, whole fonts, private formats such as PSD or DWG, or papers that pass for official ones."), {"kinds": [k[0] for k in forge.KINDS]}
