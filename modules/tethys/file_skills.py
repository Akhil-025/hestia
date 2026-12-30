"""
modules/tethys/file_skills.py

Looks after your files and desktop: tidies a folder and can put everything back, finds copies and near-copies, remembers what you had open for a piece of work, and presses named buttons in Windows programs.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

from core.book import book
from core.local_files import pick
from core.skills import Skills, confirm, listed, plural

SKILLS = Skills("tethys")
KINDS = {"Pictures": "jpg jpeg png gif webp bmp heic tif tiff svg", "Videos": "mp4 mkv mov avi webm wmv", "Music": "mp3 wav flac m4a ogg opus", "PDFs": "pdf", "Documents": "doc docx odt rtf txt md tex epub", "Spreadsheets": "xls xlsx csv ods tsv", "Presentations": "ppt pptx odp",
         "Programs": "exe msi apk dmg deb appimage", "Archives": "zip rar 7z tar gz iso", "Code": "py js ts c cpp h java html css json yaml yml ipynb m", "CAD": "step stp stl igs iges sldprt sldasm slddrw dwg dxf ipt iam f3d obj 3mf inp frd"}
_OF = {e: k for k, v in KINDS.items() for e in v.split()}
_NEVER = {"windows", "program files", "program files (x86)", "programdata", "appdata", "system32", "$recycle.bin", ".git", "node_modules", "venv", ".venv", "__pycache__", "site-packages"}
_BUSY = (".crdownload", ".part", ".tmp", ".partial", ".download")


def folder(text: str) -> Path:
    """The folder a sentence means, if it may be changed.

    Args:
        text (str): The sentence.

    Returns:
        Path: The folder a sentence means, if it may be changed.

    Raises:
        ValueError: When none fits, or it belongs to the system or a program.
    """
    p = pick(text, (), folders=True)
    if p is None:
        raise ValueError("Which folder? Say \"Downloads\", \"Desktop\" or give its path")
    parts = {x.lower() for x in p.parts}
    if parts & _NEVER or p == Path.home().resolve() or len(p.parts) < 3 or (p / ".git").exists() or p == Path.cwd() or p in Path.cwd().parents:
        raise ValueError(f"I won't move files in {p}, because programs or projects depend on them being where they are")
    return p


def here(te: Any) -> None:
    """Refuse a change that was asked for from another device, unless you allowed that.

    Args:
        te (Any): Tethys.

    Raises:
        ValueError: When it isn't allowed.
    """
    from core.request_origin import remote_origin
    if remote_origin() and not (getattr(te, "config", None) or {}).get("allow_remote_changes"):
        raise ValueError("I only change files and programs when you ask at the computer itself. Setting tethys.allow_remote_changes in the configuration allows it from your other devices")


_PLACES = {"desktop": ("Desktop", "Desktop"), "documents": ("Personal", "Documents"), "downloads": ("{374DE290-123F-4565-9164-39C4925E467B}", "Downloads"), "pictures": ("My Pictures", "Pictures"), "videos": ("My Video", "Videos"), "music": ("My Music", "Music")}


def usual(word: str) -> Path:
    """Where Windows really keeps the desktop, the documents and so on; with OneDrive that is another folder than one would think.

    Args:
        word (str): Such as ``desktop``.

    Returns:
        Path: The folder.
    """
    key, plain = _PLACES[word]
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as k:      # type: ignore[attr-defined]
            p = Path(os.path.expandvars(str(winreg.QueryValueEx(k, key)[0])))                                                               # type: ignore[attr-defined]
        if p.is_dir():
            return p
    except (ImportError, OSError):
        pass
    return Path.home() / plain


@SKILLS.add("tethys_make_folder", r"(?:create|make|add)(?: me)? (?:a |an |the )?(?:new )?(?:folder|directory)(?: (?:called|named|with (?:the )?name))? [\"“']?(?P<n>[^\"”'/\\:]{1,80}?)[\"”']? (?:on|in|inside|under|to) (?:my |the )?(?P<p>desktop|documents|downloads|pictures|videos|music)(?: folder)?",
            r"(?:create|make|add)(?: me)? (?:a |an |the )?(?:new )?(?:folder|directory) (?:on|in|inside) (?:my |the )?(?P<p2>desktop|documents|downloads|pictures|videos|music)(?: folder)? (?:called|named|with (?:the )?name) [\"“']?(?P<n2>[^\"”'/\\:]{1,80}?)[\"”']?",
            r"(?:create|make|add)(?: me)? (?:a |an |the )?(?:new )?(?:folder|directory) (?:called|named) [\"“']?(?P<n3>[^\"”'/\\:]{1,80}?)[\"”']?")
def make_folder(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """Make a folder on the desktop or in another of your usual places.

    Say, for example: "create folder called Fluids on desktop".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``n``, the name, and ``p``, the place; the desktop when you name none.

    Returns:
        tuple[str, dict]: Where it is.

    Raises:
        ValueError: When the name can't be used.
    """
    here(te)
    name = re.sub(r"[<>:\"/\\|?*\x00-\x1f]", "", m.get("n") or m.get("n2") or m.get("n3") or "").strip(" .")
    where = (m.get("p") or m.get("p2") or "desktop").lower()
    if not name or re.fullmatch(r"(?:con|prn|aux|nul|com\d|lpt\d)", name, re.I):
        raise ValueError("What should the folder be called? For example: create a folder called Fluids on the desktop")
    to = usual(where) / name
    if to.exists():
        return f"\"{name}\" is already in {where.title()}.", {"path": str(to), "made": False}
    try:
        to.mkdir(parents=True)
    except OSError as exc:
        raise ValueError(f"Windows doesn't let me make that folder ({exc.strerror or exc})") from exc
    return f"I made the folder \"{name}\" {'on the desktop' if where == 'desktop' else 'in ' + where.title()}.", {"path": str(to), "made": True}


def plan(top: Path, how: str = "kind") -> list[tuple[Path, Path]]:
    """Where each loose file of a folder would go.

    Args:
        top (Path): The folder. Only files directly in it move; its folders stay as they are.
        how (str): ``kind`` or ``month``. Defaults to ``'kind'``.

    Returns:
        list[tuple[Path, Path]]: From and to, never onto an existing file.
    """
    out: list[tuple[Path, Path]] = []
    taken: set[Path] = set()
    for p in sorted(top.iterdir()):
        if not p.is_file() or p.name.startswith((".", "~$")) or p.suffix.lower() in (*_BUSY, ".lnk", ".url", ".ini") or p.is_symlink():
            continue
        st = p.stat()
        if time.time() - st.st_mtime < 300:                       # may still be being written
            continue
        box = time.strftime("%Y-%m", time.localtime(st.st_mtime)) if how == "month" else _OF.get(p.suffix.lower()[1:], "Other")
        to, n = top / box / p.name, 2
        while to.exists() or to in taken:
            to, n = top / box / f"{p.stem} ({n}){p.suffix}", n + 1
        taken.add(to)
        out.append((p, to))
    return out


@SKILLS.add("tethys_organise", r"(?:organi[sz]e|sort|tidy(?: up)?|clean up) (?:the files in )?(?:my |the )?(?P<f>.+?(?:folder|downloads|desktop|documents|pictures|[\\/].+)) ?(?:folder)?(?: by (?P<how>type|kind|month|date))?")
def organise(te: Any, text: str, m: dict) -> Any:
    """Sort the loose files of a folder into folders by kind or month. Shows the plan first; can be undone.

    Say, for example: "sort my downloads by type".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``f`` and ``how``.

    Returns:
        Any: The plan with a question, or what was moved.
    """
    here(te)
    how = "month" if (m.get("how") or "").lower() in ("month", "date") else "kind"
    top = folder(m.get("f") or text)
    rows = plan(top, how)
    if not rows:
        return f"There is nothing to sort in {top}.", {}
    boxes = Counter(b.parent.name for _, b in rows)
    if not m.get("sure"):
        return confirm("tethys_organise", {"f": str(top), "how": how}, f"I'd move {plural(len(rows), 'file')} in {top}: {listed([f'{n} to {k}' for k, n in boxes.most_common(8)])}. Folders in it stay as they are, nothing is deleted, and \"put the files back\" undoes it.", f"sort {plural(len(rows), 'file')} in {top.name}")
    done, failed = [], []
    number = book("tethys").add("moved", str(top), moves=[])
    for a, b in rows:
        try:
            b.parent.mkdir(exist_ok=True)
            os.rename(a, b)
            done.append([str(a), str(b)])
        except OSError:
            failed.append(a.name)
        if len(done) % 50 == 0:
            book("tethys").change(number, moves=done)
    book("tethys").change(number, moves=done)
    return f"I moved {plural(len(done), 'file')} in {top.name}." + (f" {listed(failed[:5])} {'is' if len(failed) == 1 else 'are'} open in another program and stayed." if failed else "") + " Say \"put the files back\" to undo it.", {"moved": len(done), "failed": failed}


@SKILLS.add("tethys_organise_undo", r"put (?:the|my|those) files back(?: where they were)?", r"undo (?:the )?(?:tidying|sorting|organi[sz]ing)(?: of .+)?")
def organise_undo(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """Move sorted files back to where they were.

    Say, for example: "put the files back".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: What came back.

    Raises:
        ValueError: When nothing was sorted.
    """
    here(te)
    rows = [r for r in book("tethys").all("moved") if r.get("moves") and not r.get("undone")]
    if not rows:
        raise ValueError("I haven't sorted any files that could go back")
    back, stay = 0, []
    for a, b in rows[-1]["moves"]:
        if Path(b).is_file() and not Path(a).exists():
            os.rename(b, a)
            back += 1
        else:
            stay.append(Path(b).name)
    for d in {Path(b).parent for _, b in rows[-1]["moves"]}:
        try:
            d.rmdir()                                             # only succeeds when empty
        except OSError:
            pass
    book("tethys").change(rows[-1]["id"], undone=True)
    return f"{plural(back, 'file')} {'is' if back == 1 else 'are'} back in {rows[-1]['name']}." + (f" {listed(stay[:5])} stayed, because {'it was' if len(stay) == 1 else 'they were'} moved or replaced since." if stay else ""), {"back": back, "stayed": stay}


def walk(top: Path, most: int = 200_000) -> Iterator[Path]:
    """The files below a folder, without system and program folders.

    Args:
        top (Path): Where to start.
        most (int): The most files. Defaults to ``200000``.

    Yields:
        Path: Each file.
    """
    n = 0
    for at, dirs, files in os.walk(top):
        dirs[:] = [d for d in dirs if d.lower() not in _NEVER and not d.startswith(".")]
        for f in files:
            n += 1
            if n > most:
                return
            yield Path(at) / f


def same_files(top: Path) -> list[list[Path]]:
    """Groups of files with identical content.

    Args:
        top (Path): The folder.

    Returns:
        list[list[Path]]: Groups, the largest waste first; within a group the oldest first.
    """
    size: dict[int, list[Path]] = defaultdict(list)
    seen: set[tuple[int, int]] = set()
    for p in walk(top):
        try:
            st = p.stat()
        except OSError:
            continue
        if p.is_symlink() or st.st_size < 1024 or (st.st_ino and (st.st_dev, st.st_ino) in seen):       # a hard link takes no extra room
            continue
        seen.add((st.st_dev, st.st_ino))
        size[st.st_size].append(p)

    def mark(p: Path, most: int | None) -> str:
        """A fingerprint of the content.

        Args:
            p (Path): The file.
            most (int | None): Only this many bytes.

        Returns:
            str: The fingerprint; the path itself when it can't be read.
        """
        h = hashlib.sha256()
        try:
            with open(p, "rb") as f:
                if most:
                    h.update(f.read(most))
                else:
                    while part := f.read(1 << 20):
                        h.update(part)
        except OSError:
            return str(p)
        return h.hexdigest()
    out = []
    for n, ps in size.items():
        if len(ps) < 2:
            continue
        first: dict[str, list[Path]] = defaultdict(list)
        for p in ps:
            first[mark(p, 65536)].append(p)
        for g in first.values():
            if len(g) > 1:
                full: dict[str, list[Path]] = defaultdict(list)
                for p in g:
                    full[mark(p, None) if n > 65536 else "x"].append(p)
                out += [(n, sorted(x, key=lambda q: (q.stat().st_mtime, len(str(q))))) for x in full.values() if len(x) > 1]
    return [g for _, g in sorted(out, key=lambda x: -x[0] * (len(x[1]) - 1))]


_WORDS = (".txt", ".md", ".docx", ".pdf", ".pptx", ".tex", ".rtf", ".html", ".csv", ".xlsx", ".py")


def words_in(p: Path, most: int = 200_000) -> str:
    """The text of a document.

    Args:
        p (Path): The file.
        most (int): The most characters. Defaults to ``200000``.

    Returns:
        str: Its text, or nothing when it can't be read.
    """
    end = p.suffix.lower()
    try:
        if end in (".docx", ".pptx", ".xlsx"):
            with zipfile.ZipFile(p) as z:
                names = [n for n in z.namelist() if re.search(r"word/document\.xml|ppt/slides/slide\d+\.xml|xl/sharedStrings\.xml", n)]
                raw = b" ".join(z.open(n).read(5_000_000) for n in names[:80]).decode("utf-8", "replace")
            return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", re.sub(r"</w:p>|</a:p>|</si>", "\n", raw)))[:most]
        if end == ".pdf":
            import fitz
            with fitz.open(p) as d:
                out = ""
                for pg in d:
                    out += pg.get_text()
                    if len(out) > most:
                        break
            return out[:most]
        return p.read_text(encoding="utf-8", errors="replace")[:most]
    except Exception:
        return ""


def sketch(text: str, n: int = 64) -> tuple[int, ...]:
    """A short fingerprint that is alike for alike texts (MinHash over runs of five words).

    Args:
        text (str): The text.
        n (int): Its length. Defaults to ``64``.

    Returns:
        tuple[int, ...]: The fingerprint; empty for a very short text.
    """
    import numpy as np
    w = re.findall(r"\w+", text.lower())[:40_000]
    if len(w) < 30:
        return ()
    import zlib
    h = np.array(sorted({zlib.crc32(" ".join(w[i:i + 5]).encode()) for i in range(len(w) - 4)}), dtype=np.uint64)
    rng = np.random.default_rng(11)
    a, b = rng.integers(1, 2**31 - 1, n, dtype=np.uint64), rng.integers(0, 2**31 - 1, n, dtype=np.uint64)
    return tuple(int(((h * x + y) % np.uint64(4294967311)).min()) for x, y in zip(a, b))


@SKILLS.add("tethys_copies", r"(?:find|show|look for|are there(?: any)?) (?:the )?(?:(?P<near>near[- ]duplicate|similar|almost identical|nearly the same) (?:files|documents)|(?:duplicate|identical|double)s?(?: files| documents| copies)?|copies of files)(?: (?:in|on|of|inside)) (?:my |the )?(?P<f>.+)")
def copies(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """Files with the same content, or documents that are nearly the same.

    Say, for example: "find duplicate files in my downloads".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``near`` and ``f``.

    Returns:
        tuple[str, dict]: The groups. Nothing is deleted.

    Raises:
        ValueError: Without a folder.
    """
    top = pick(m.get("f") or text, (), folders=True)
    if top is None:
        raise ValueError("In which folder should I look?")
    if m.get("near"):
        docs = [(p, sketch(words_in(p))) for p in [q for q in walk(top) if q.suffix.lower() in _WORDS[:7] and q.stat().st_size < 60_000_000][:1500]]
        docs = [d for d in docs if d[1]]
        pairs = []
        for i, (p, a) in enumerate(docs):
            for q, b in docs[i + 1:]:
                like = sum(x == y for x, y in zip(a, b)) / len(a)
                if like >= 0.5:
                    pairs.append((like, p, q))
        pairs.sort(key=lambda x: -x[0])
        if not pairs:
            return f"No two of the {len(docs)} documents in {top.name} are nearly the same.", {"pairs": []}
        new = [f"- {p.relative_to(top)} and {q.relative_to(top)}: about {like:.0%} the same; {(p if p.stat().st_mtime > q.stat().st_mtime else q).name} is newer" for like, p, q in pairs[:12]]
        return f"{plural(len(pairs), 'pair')} of nearly the same documents in {top.name}:\n" + "\n".join(new) + "\n\"Compare the drafts\" shows what changed between two.", {"pairs": [[str(p), str(q), like] for like, p, q in pairs]}
    groups = same_files(top)
    if not groups:
        return f"There are no identical files in {top.name}.", {"groups": []}
    waste = sum(g[0].stat().st_size * (len(g) - 1) for g in groups)
    lines = [f"- {plural(len(g), 'copy', 'copies')} of {g[0].name} ({g[0].stat().st_size / 1e6:.1f} MB): {listed([str(p.relative_to(top)) for p in g[:4]])}" for g in groups[:12]]
    return f"{plural(len(groups), 'file')} in {top.name} {'exists' if len(groups) == 1 else 'exist'} more than once and {'takes' if len(groups) == 1 else 'take'} up {waste / 1e6:,.0f} MB too much:\n" + "\n".join(lines) + "\nI haven't deleted anything. \"Move the extra copies in <folder> aside\" puts all but the oldest into one folder.", {"groups": [[str(p) for p in g] for g in groups], "waste": waste}


@SKILLS.add("tethys_copies_aside", r"(?:move|put) (?:the )?(?:extra |duplicate )(?:copies|files) (?:in|of|from) (?:my |the )?(?P<f>.+?) (?:aside|away)")
def copies_aside(te: Any, text: str, m: dict) -> Any:
    """Move all but the oldest of identical files into one folder, after a yes.

    Say, for example: "move the extra copies in my downloads aside".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``f``.

    Returns:
        Any: A question, or what was moved.
    """
    here(te)
    top = folder(m.get("f") or text)
    aside = top / "Extra copies"
    groups = [[p for p in g if aside not in p.parents] for g in same_files(top)]
    extra = [p for g in groups for p in g[1:]]
    if not extra:
        return f"There are no extra copies in {top.name}.", {}
    if not m.get("sure"):
        return confirm("tethys_copies_aside", {"f": str(top)}, f"I'd move {plural(len(extra), 'extra copy', 'extra copies')} to {aside}, keeping the oldest of each where it is, such as {listed([p.name for p in extra[:3]])}. A program that opens one of them by its path won't find it. \"Put the files back\" undoes it.", f"move {len(extra)} extra copies aside")
    done = []
    aside.mkdir(exist_ok=True)
    for p in extra:
        to, n = aside / p.name, 2
        while to.exists():
            to, n = aside / f"{p.stem} ({n}){p.suffix}", n + 1
        try:
            os.rename(p, to)
            done.append([str(p), str(to)])
        except OSError:
            continue
    book("tethys").add("moved", str(top), moves=done)
    return f"{plural(len(done), 'extra copy is', 'extra copies are')} in {aside}. Look through them, then delete that folder yourself.", {"moved": len(done)}


# -- workspaces -------------------------------------------------------------------------------------------------------------
_WINDOWS_LIST = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-CimInstance Win32_Process | ForEach-Object { $p=Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue; if($p.MainWindowTitle){ [pscustomobject]@{name=$_.Name;path=$_.ExecutablePath;line=$_.CommandLine;title=$p.MainWindowTitle} } } | ConvertTo-Json -Compress")


def open_programs() -> list[dict]:
    """Programs with a window.

    Returns:
        list[dict]: ``name``, ``path``, ``file`` (what it was opened with, if known) and ``title``.

    Raises:
        ValueError: Outside Windows.
    """
    if platform.system() != "Windows":
        raise ValueError("I can only read and open windows on Windows")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", _WINDOWS_LIST], capture_output=True, text=True, timeout=40, creationflags=0x08000000, encoding="utf-8", errors="replace")
    rows = json.loads(r.stdout or "[]")
    out = []
    for w in rows if isinstance(rows, list) else [rows]:
        if (w.get("name") or "").lower() in ("explorer.exe", "textinputhost.exe", "applicationframehost.exe", "systemsettings.exe", "powershell.exe") or not w.get("path"):
            continue
        rest = re.sub(r'^\s*(?:"[^"]*"|\S+)\s*', "", w.get("line") or "")
        file = next((f for f in re.findall(r'"([^"]+)"', rest) + [rest.strip()] if re.match(r"[A-Za-z]:\\", f) and Path(f).exists()), "")
        out.append({"name": w["name"], "path": w["path"], "file": file, "title": w["title"]})
    return out


@SKILLS.add("tethys_workspace_save", r"save (?:this|my|the)(?: current)? (?:workspace|desktop|windows|setup)(?: as)? (?:the )?(?P<name>.+)", r"remember what(?: i)?(?:'s| have| is)? open as (?P<name2>.+)")
def workspace_save(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """Remember the programs and files that are open.

    Say, for example: "save this workspace as thesis".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``name``.

    Returns:
        tuple[str, dict]: What was kept.
    """
    name, rows = m.get("name") or m.get("name2") or "", open_programs()
    book("tethys").put("workspace", name, programs=rows)
    blind = sorted({r["name"].removesuffix(".exe") for r in rows if not r["file"]})
    return f"Workspace {name} has {plural(len(rows), 'program')}: {listed([r['title'][:50] for r in rows[:8]])}." + (f" For {listed(blind[:5])} Windows doesn't say which file is open, so I'll start the program without it." if blind else ""), {"programs": rows}


@SKILLS.add("tethys_workspace_open", r"(?:open|restore|bring back|load) (?:my |the )?(?:workspace (?P<name>.+)|(?P<name2>.+?) workspace)")
def workspace_open(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """Open the programs and files of a workspace that aren't open yet.

    Say, for example: "open my thesis workspace".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``name``.

    Returns:
        tuple[str, dict]: What was opened.

    Raises:
        ValueError: When there is none by that name.
    """
    here(te)
    w = book("tethys").one("workspace", m.get("name") or m.get("name2") or "")
    if w is None:
        have = [r["name"] for r in book("tethys").all("workspace")]
        raise ValueError(f"I have no such workspace; I know {listed(have)}" if have else "No workspace is saved yet. Open what you need and say \"save this workspace as thesis\"")
    now = {(r["path"].lower(), r["file"].lower()) for r in open_programs()}
    opened, gone = [], []
    for r in w["programs"]:
        if (r["path"].lower(), r["file"].lower()) in now:
            continue
        if not Path(r["path"]).exists() or r["file"] and not Path(r["file"]).exists():
            gone.append(r["title"][:40])
            continue
        subprocess.Popen([r["path"], *([r["file"]] if r["file"] else [])], creationflags=0x00000008, close_fds=True)
        opened.append(Path(r["file"]).name if r["file"] else r["name"].removesuffix(".exe"))
    return (f"I opened {listed(opened)}." if opened else f"Everything of {w['name']} is already open.") + (f" No longer there: {listed(gone)}." if gone else ""), {"opened": opened, "gone": gone}


@SKILLS.add("tethys_workspace_list", r"(?:list|show|what are) (?:me )?(?:my |the )?(?:saved )?workspaces")
def workspace_list(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """The saved workspaces.

    Say, for example: "list my workspaces".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: Their names and size.
    """
    rows = book("tethys").all("workspace")
    return ("\n".join(f"- {r['name']}: {plural(len(r['programs']), 'program')}, saved {time.strftime('%d %b', time.localtime(r['changed']))}" for r in rows) if rows else "No workspace is saved yet."), {"workspaces": [r["name"] for r in rows]}


# -- named controls ---------------------------------------------------------------------------------------------------------
_NOT_THERE = re.compile(r"password|passcode|\bpin\b|cvv|card number|otp|bank|payment|wallet|user account control|windows security|credential|keepass|bitwarden|1password", re.I)


def window(name: str) -> Any:
    """A program's window, by its title.

    Args:
        name (str): Part of the title.

    Returns:
        Any: The window, from pywinauto.

    Raises:
        ValueError: When it can't be found, or it belongs to passwords or money.
    """
    if platform.system() != "Windows":
        raise ValueError("I can only use buttons in programs on Windows")
    try:
        from pywinauto import Desktop
    except ImportError:
        raise ValueError("That needs the package pywinauto: pip install pywinauto") from None
    hit = [w for w in Desktop(backend="uia").windows() if name.lower() in (w.window_text() or "").lower()]
    if not hit:
        raise ValueError(f"I see no window called {name}")
    if _NOT_THERE.search(hit[0].window_text()):
        raise ValueError("I don't operate windows for passwords, payments or security questions")
    return hit[0]


@SKILLS.add("tethys_controls", r"(?:what|which) (?:buttons|controls|fields) (?:are|can you see) in (?:the )?(?P<w>.+?)(?: window)?", r"show (?:me )?the (?:buttons|controls) (?:of|in) (?:the )?(?P<w2>.+?)(?: window)?")
def controls(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """The named buttons, menus and fields in a program's window.

    Say, for example: "what buttons are in the calculator window".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``w``.

    Returns:
        tuple[str, dict]: Their names by kind.
    """
    w = window(m.get("w") or m.get("w2") or "")
    out: dict[str, list[str]] = defaultdict(list)
    for c in w.descendants()[:1500]:
        kind, name = c.element_info.control_type, (c.window_text() or "").strip()
        if name and kind in ("Button", "MenuItem", "Edit", "CheckBox", "TabItem", "ComboBox", "Hyperlink", "ListItem") and name not in out[kind]:
            out[kind].append(name[:50])
    if not out:
        raise ValueError("That program doesn't name its controls, so I can't use it reliably")
    return f"In {w.window_text()}:\n" + "\n".join(f"- {k}: {listed(v[:20])}" for k, v in out.items()), dict(out)


@SKILLS.add("tethys_press", r"(?:press|click|choose|tick) (?:the )?(?:button |menu |box )?[\"“']?(?P<c>[^\"”']+?)[\"”']?(?: button| menu| box)? in (?:the )?(?P<w>.+?)(?: window)?", r"type [\"“'](?P<t>.+)[\"”'] (?:in|into) (?:the )?(?P<c2>.+?)(?: field| box)? (?:in|of) (?:the )?(?P<w2>.+?)(?: window)?")
def press(te: Any, text: str, m: dict) -> Any:
    """Press a named button or fill a named field in a program, after a yes.

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``c`` (the control), ``w`` (the window) and ``t`` (text to type).

    Returns:
        Any: A question, or what happened.

    Raises:
        ValueError: When the control isn't there or there are several.
    """
    here(te)
    want, title, words = m.get("c") or m.get("c2") or "", m.get("w") or m.get("w2") or "", m.get("t") or ""
    if _NOT_THERE.search(want):
        raise ValueError("I don't fill in passwords, PINs or payment details")
    w = window(title)
    hit = [c for c in w.descendants() if (c.window_text() or "").strip().lower() == want.lower() and c.is_enabled() and c.is_visible()]
    if not hit:
        raise ValueError(f"I see no \"{want}\" there. Ask \"what buttons are in {title}\"")
    if len(hit) > 1 and len({str(c.rectangle()) for c in hit}) > 1:
        raise ValueError(f"There are {len(hit)} controls called \"{want}\" there, so I won't guess")
    if not m.get("sure"):
        return confirm("tethys_press", {"c": want, "w": title, "t": words}, (f"Type \"{words}\" into" if words else "Press") + f" \"{want}\" in {w.window_text()}?", f"use \"{want}\" in {title}")
    c = hit[0]
    if words:
        c.set_edit_text(words)
    elif hasattr(c, "invoke"):
        c.invoke()
    else:
        c.click_input()
    return (f"I filled in \"{want}\"." if words else f"I pressed \"{want}\"."), {"control": want}
