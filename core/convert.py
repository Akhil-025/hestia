"""
core/convert.py

Turns files into other kinds of file, on this computer: documents, tables, data, pictures, sound, film, 3D models and subtitles. Also
joins and splits PDFs, makes files smaller, and packs and unpacks zip files. The original is never changed.
"""
from __future__ import annotations

import csv
import io
import json
import re
import shutil
import sqlite3
import struct
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Optional

from core import documents
from core.image_formats import enable_heic

PICTURES = ("png", "jpg", "jpeg", "webp", "gif", "bmp", "tif", "tiff", "ico", "heic", "heif", "avif")
SOUNDS = ("mp3", "wav", "m4a", "ogg", "opus", "flac", "aac", "wma", "amr")
FILMS = ("mp4", "webm", "mkv", "mov", "avi", "wmv", "m4v", "3gp")
TABLES = ("csv", "tsv", "xlsx", "sqlite", "db", "sql")
DATA = ("json", "yaml", "yml", "xml", "toml")
SOLIDS = ("stl", "obj", "3mf")
SUBS = ("srt", "vtt")
#: Every ending that can be opened.
ALL = tuple(dict.fromkeys((*documents.READS, *PICTURES, "svg", *SOUNDS, *FILMS, *TABLES, *DATA, *SOLIDS, *SUBS)))
_TO_DOC = documents.KINDS
#: What each kind of file can become.
WAYS: dict[tuple[str, ...], tuple[str, ...]] = {
    ("pdf",): (*_TO_DOC, "png", "jpg"), ("svg",): ("png", "jpg", "webp", "pdf", "ico"), PICTURES: ("png", "jpg", "webp", "gif", "bmp", "tiff", "ico", "pdf"), SOUNDS: ("mp3", "wav", "m4a", "ogg", "opus", "flac"),
    FILMS: ("mp4", "webm", "mkv", "mov", "gif", "mp3", "wav", "m4a", "jpg", "png"), TABLES: ("csv", "tsv", "xlsx", "json", "yaml", "sqlite", "sql", "html", "md", "pdf", "docx"), DATA: ("json", "yaml", "xml", "toml", "csv", "xlsx", "tsv", "sqlite", "sql", "html", "md", "pdf"),
    SOLIDS: ("stl", "obj", "glb", "3mf"), SUBS: ("srt", "vtt", "txt", "md", "docx", "pdf"), documents.READS: _TO_DOC}
_SAME = {"jpeg": "jpg", "tif": "tiff", "yml": "yaml", "htm": "html", "db": "sqlite"}


def ways(kind: str) -> tuple[str, ...]:
    """What a kind of file can become.

    Args:
        kind (str): Its ending without the dot.

    Returns:
        tuple[str, ...]: The endings; none when it can't be opened.
    """
    k = kind.lower()
    return next((tuple(t for t in to if t != _SAME.get(k, k)) for of, to in WAYS.items() if k in of), ())


def ffmpeg(args: list[str]) -> None:
    """Run ffmpeg.

    Args:
        args (list[str]): Its arguments, without the program.

    Raises:
        ValueError: When it isn't installed or fails.
    """
    exe = shutil.which("ffmpeg")
    if not exe:
        raise ValueError("That needs ffmpeg. Install it with \"winget install ffmpeg\" and start me again")
    r = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True, text=True, errors="replace", timeout=3600, encoding="utf-8")
    if r.returncode:
        raise ValueError(f"ffmpeg couldn't do that: {(r.stderr.strip().splitlines() or ['no reason given'])[-1][:200]}")


# -- tables and data ---------------------------------------------------------------------------------------------------------

def value(x: Any) -> Any:
    """A cell as a number where it is one. Codes with a leading zero, and long numbers, stay as they are.

    Args:
        x (Any): The cell.

    Returns:
        Any: A number, or the cell.
    """
    s = str(x).strip() if isinstance(x, str) else x
    if isinstance(s, str) and re.fullmatch(r"-?(?:0|[1-9]\d{0,14})(?:\.\d+)?", s):
        return float(s) if "." in s else int(s)
    return s


def rows_of(d: Any) -> list[list[Any]]:
    """Data as a table.

    Args:
        d (Any): A list of objects or lists, or an object.

    Returns:
        list[list[Any]]: The headings and the rows.
    """
    flat = lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v                      # noqa: E731
    if isinstance(d, dict):
        inner = next((v for v in d.values() if isinstance(v, list) and v and isinstance(v[0], dict)), None)
        if inner is None or len(d) > 3:
            return [["name", "value"], *[[k, flat(v)] for k, v in d.items()]]
        d = inner
    if isinstance(d, list) and d and all(isinstance(r, dict) for r in d):
        head = list(dict.fromkeys(k for r in d for k in r))
        return [head, *[[flat(r.get(k)) for k in head] for r in d]]
    if isinstance(d, list) and d and all(isinstance(r, list) for r in d):
        return [[flat(v) for v in r] for r in d]
    return [["value"], *[[flat(v)] for v in (d if isinstance(d, list) else [d])]]


def _load(p: Path) -> Any:
    """Open JSON, YAML, TOML or XML.

    Args:
        p (Path): The file.

    Returns:
        Any: What it holds.

    Raises:
        ValueError: When it isn't valid.
    """
    k, text = p.suffix[1:].lower(), p.read_text(encoding="utf-8-sig", errors="replace")
    try:
        if k == "json":
            return json.loads(text)
        if k == "toml":
            try:
                import tomllib
            except ImportError:
                raise ValueError("Opening TOML needs Python 3.11 or newer") from None
            return tomllib.loads(text)
        if k == "xml":
            return _from_xml(text)
        import yaml
        return yaml.safe_load(text)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"{p.name} isn't valid {k.upper()}: {str(exc).splitlines()[0][:160]}") from exc


def _from_xml(text: str) -> Any:
    """XML as plain data.

    Args:
        text (str): The source.

    Returns:
        Any: Objects, lists and words.

    Raises:
        ValueError: When it declares entities, which can blow up, or isn't valid.
    """
    from xml.etree import ElementTree
    if re.search(r"<!(?:ENTITY|DOCTYPE)", text, re.I):
        raise ValueError("That XML declares entities or a document type; for safety I don't open such files")
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as exc:
        raise ValueError(f"That isn't valid XML: {exc}") from exc

    def data(e: Any) -> Any:
        """One element.

        Args:
            e (Any): It.

        Returns:
            Any: Its content.
        """
        out: dict[str, Any] = {f"@{k}": v for k, v in e.attrib.items()}
        for c in e:
            tag, v = c.tag.rpartition("}")[2], data(c)
            if tag in out:
                out[tag] = [*(out[tag] if isinstance(out[tag], list) else [out[tag]]), v]
            else:
                out[tag] = v
        t = (e.text or "").strip()
        return ({**out, **({"text": t} if t else {})}) if out else value(t)
    return {root.tag.rpartition("}")[2]: data(root)}


def _xml(d: Any, name: str = "data") -> str:
    """Data as XML.

    Args:
        d (Any): It.
        name (str): The element. Defaults to ``'data'``.

    Returns:
        str: The source.
    """
    import html
    tag = re.sub(r"[^\w.-]", "_", str(name).lstrip("@")) or "item"
    tag = f"_{tag}" if not re.match(r"[A-Za-z_]", tag) else tag
    if isinstance(d, dict):
        return f"<{tag}>{''.join(''.join(_xml(x, k) for x in v) if isinstance(v, list) else _xml(v, k) for k, v in d.items())}</{tag}>"
    if isinstance(d, list):
        return f"<{tag}>{''.join(_xml(x, 'item') for x in d)}</{tag}>"
    return f"<{tag}>{'' if d is None else html.escape(str(d))}</{tag}>"


def _toml(d: Any, at: str = "") -> str:
    """Data as TOML.

    Args:
        d (Any): An object.
        at (str): The table it stands in. Defaults to ``''``.

    Returns:
        str: The source.

    Raises:
        ValueError: When it has no names on top.
    """
    if not isinstance(d, dict):
        raise ValueError("TOML needs names on top; a bare list has none. JSON or YAML can hold it")
    key = lambda k: str(k) if re.fullmatch(r"[\w-]+", str(k)) else json.dumps(str(k), ensure_ascii=False)              # noqa: E731

    def val(v: Any) -> str:
        """One value.

        Args:
            v (Any): It.

        Returns:
            str: As TOML.
        """
        if isinstance(v, dict):
            return "{ " + ", ".join(f"{key(k)} = {val(x)}" for k, x in v.items() if x is not None) + " }"
        if isinstance(v, list):
            return "[" + ", ".join(val(x) for x in v if x is not None) + "]"
        return json.dumps(v if isinstance(v, (bool, int, float)) else str(v), ensure_ascii=False)
    out = [f"{key(k)} = {val(v)}" for k, v in d.items() if v is not None and not isinstance(v, dict)]
    for k, v in d.items():
        if isinstance(v, dict):
            name = f"{at}.{key(k)}" if at else key(k)
            out += ["", f"[{name}]", _toml(v, name).strip("\n")]
    return "\n".join(out).strip("\n") + "\n"


def dump(d: Any, kind: str) -> str:
    """Data as text.

    Args:
        d (Any): It.
        kind (str): "json", "yaml", "xml" or "toml".

    Returns:
        str: The source.
    """
    if kind == "json":
        return json.dumps(d, ensure_ascii=False, indent=2, default=str) + "\n"
    if kind == "xml":
        one = isinstance(d, dict) and len(d) == 1 and not isinstance(next(iter(d.values())), list)
        return '<?xml version="1.0" encoding="UTF-8"?>\n' + (_xml(next(iter(d.values())), next(iter(d))) if one else _xml(d)) + "\n"
    if kind == "toml":
        return _toml(d)
    import yaml
    return yaml.safe_dump(d, allow_unicode=True, sort_keys=False, width=120)


def table(p: Path) -> list[list[Any]]:
    """Read a table.

    Args:
        p (Path): CSV, TSV, a workbook, a SQLite file, or data.

    Returns:
        list[list[Any]]: The headings and the rows.

    Raises:
        ValueError: When there is none in it.
    """
    k = p.suffix[1:].lower()
    if k in ("csv", "tsv"):
        raw = p.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", "replace")
        try:
            by = "\t" if k == "tsv" else csv.Sniffer().sniff(text[:8000], ",;\t|").delimiter
        except csv.Error:
            by = ","
        rows = [[value(c) for c in r] for r in csv.reader(io.StringIO(text), delimiter=by) if any(c.strip() for c in r)]
    elif k in ("xlsx", "xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(p, data_only=True, read_only=True)
        rows = [list(r) for r in wb.worksheets[0].iter_rows(values_only=True) if any(c is not None for c in r)]
        wb.close()
    elif k in ("sqlite", "db"):
        db = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)
        try:
            names = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
            if not names:
                raise ValueError(f"{p.name} has no tables")
            c = db.execute('SELECT * FROM "{}"'.format(names[0].replace('"', '""')))
            rows = [[d[0] for d in c.description], *map(list, c.fetchall())]
        except sqlite3.DatabaseError as exc:
            raise ValueError(f"{p.name} isn't a SQLite database that I can open") from exc
        finally:
            db.close()
    elif k == "sql":
        raise ValueError("I can write SQL, but reading it back would mean running it. Open it with your database instead")
    else:
        rows = rows_of(_load(p))
    if not rows:
        raise ValueError(f"{p.name} is empty")
    return rows


def _names(head: list[Any]) -> list[str]:
    """Headings as names of columns, each once.

    Args:
        head (list[Any]): The headings.

    Returns:
        list[str]: Headings as names of columns, each once.
    """
    out: list[str] = []
    for i, h in enumerate(head, 1):
        n = re.sub(r"\W+", "_", str(h if h is not None else "").strip().lower()).strip("_") or f"column_{i}"
        out.append(n if n not in out else f"{n}_{i}")
    return out


def write_table(rows: list[list[Any]], path: Path, title: str = "", total: tuple[int, ...] = ()) -> Path:
    """Write rows into a table file, with a line of totals if wanted.

    Args:
        rows (list[list[Any]]): The headings and the rows.
        path (Path): Where to; the ending says how.
        title (str): Its title. Defaults to ``''``.
        total (tuple[int, ...]): Columns to add up in a workbook. Defaults to none.

    Returns:
        Path: The file.

    Raises:
        ValueError: For another ending.
    """
    k, n = path.suffix[1:].lower(), max(map(len, rows))
    rows = [[*r, *[None] * (n - len(r))] for r in rows]
    if k in ("csv", "tsv"):
        with open(path, "w", encoding="utf-8-sig" if k == "csv" else "utf-8", newline="") as f:
            csv.writer(f, delimiter="\t" if k == "tsv" else ",").writerows([["" if c is None else c for c in r] for r in rows])
    elif k == "xlsx":
        import openpyxl
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = re.sub(r"[\[\]:*?/\\]", " ", title or "Table")[:31]
        for r in rows:
            ws.append([c if c is None or isinstance(c, (int, float, bool)) else str(c) if not hasattr(c, "year") else c for c in r])
        for row in ws.iter_rows():
            for c in row:
                c.alignment = Alignment(vertical="top", wrap_text=len(str(c.value or "")) > 45)
                if isinstance(c.value, str) and c.value.startswith("="):
                    c.data_type = "s"                                                  # words that look like a formula stay words
        for c in ws[1]:
            c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="2F5F66")
        for i in range(1, n + 1):
            ws.column_dimensions[get_column_letter(i)].width = min(48, max(10, 3 + max(len(str(r[i - 1] if r[i - 1] is not None else "")) for r in rows[:300])))
        ws.freeze_panes, ws.auto_filter.ref = "A2", ws.dimensions
        if total and len(rows) > 1:
            at = len(rows) + 1
            if 0 not in total:
                ws.cell(at, 1, "Total").font = Font(bold=True)
            for i in total:
                a = get_column_letter(i + 1)
                ws.cell(at, i + 1, f"=SUM({a}2:{a}{at - 1})").font = Font(bold=True)
        wb.save(path)
    elif k in ("sqlite", "sql"):
        names = _names(rows[0])
        kinds = ["INTEGER" if v and all(isinstance(x, int) for x in v) else "REAL" if v and all(isinstance(x, (int, float)) for x in v) else "TEXT" for v in ([r[i] for r in rows[1:] if r[i] is not None and r[i] != ""] for i in range(n))]
        tab = _names([title or path.stem])[0][:40]
        make = f'CREATE TABLE "{tab}" ({", ".join(f"{chr(34)}{a}{chr(34)} {b}" for a, b in zip(names, kinds))})'
        plain = [[v if v is None or isinstance(v, (int, float)) else str(v) for v in r] for r in rows[1:]]
        if k == "sqlite":
            path.unlink(missing_ok=True)
            db = sqlite3.connect(path)
            db.execute(make)
            db.executemany(f'INSERT INTO "{tab}" VALUES ({",".join("?" * n)})', plain)
            db.commit()
            db.close()
        else:
            say = lambda v: "NULL" if v is None else str(v) if isinstance(v, (int, float)) else "'" + v.replace("'", "''") + "'"        # noqa: E731
            path.write_text(f"{make};\n" + "".join(f'INSERT INTO "{tab}" VALUES ({", ".join(map(say, r))});\n' for r in plain), encoding="utf-8")
    elif k in DATA:
        head = [str(h if h is not None else f"column {i}") for i, h in enumerate(rows[0], 1)]
        d: Any = [dict(zip(head, (v.isoformat() if hasattr(v, "isoformat") else v for v in r))) for r in rows[1:]]
        path.write_text(dump({"rows": d} if k == "toml" else d, "yaml" if k == "yml" else k), encoding="utf-8")
    elif k == "pdf":
        cells = [["" if c is None else str(c) for c in r] for r in rows]
        documents.pdf([("table", cells)], title or path.stem, path, wide=n > 5)
    elif k in documents.KINDS:
        cells = [["" if c is None else str(c).replace("|", "/").replace("\n", " ") for c in r] for r in rows]
        documents.write("\n".join("| " + " | ".join(r) + " |" for r in cells), title or path.stem, path)
    else:
        raise ValueError(f"I can't write a table as .{k}")
    return path


# -- pictures ----------------------------------------------------------------------------------------------------------------

def open_picture(p: Path) -> Any:
    """Open a picture the right way up, also a HEIC of an iPhone and an SVG.

    Args:
        p (Path): The file.

    Returns:
        Any: A Pillow image.

    Raises:
        ValueError: When it can't be opened.
    """
    from PIL import Image, ImageOps
    k = p.suffix[1:].lower()
    if k in ("heic", "heif"):
        enable_heic()
    if k == "svg":
        return svg_picture(p.read_text(encoding="utf-8", errors="replace"))
    try:
        im = Image.open(p)
        im.load()
        return im if getattr(im, "is_animated", False) else ImageOps.exif_transpose(im)
    except OSError as exc:
        raise ValueError(f"{p.name} isn't a picture that I can open") from exc


def _flat(svg: str) -> str:
    """An SVG with its gradients as single colours, because the renderer here has none.

    Args:
        svg (str): The source.

    Returns:
        str: The source.
    """
    mean: dict[str, str] = {}
    for m in re.finditer(r"<(?:linear|radial)Gradient\b[^>]*\bid=\"([^\"]+)\"[^>]*>(.*?)</(?:linear|radial)Gradient>", svg, re.S):
        c = re.findall(r"stop-color\s*[=:]\s*[\"']?\s*(#[0-9a-fA-F]{3,6}|\w+)", m[2])
        full = [x if len(x) == 7 else "#" + "".join(2 * ch for ch in x[1:]) for x in c if re.fullmatch(r"#(?:[0-9a-fA-F]{3}){1,2}", x)]
        mean[m[1]] = "#" + "".join(f"{sum(int(x[i:i + 2], 16) for x in full) // len(full):02x}" for i in (1, 3, 5)) if full else (c or ["#888888"])[0]
    return re.sub(r"url\(['\"]?#([^)'\"]+)['\"]?\)", lambda m: mean.get(m[1], "none"), svg)


def svg_picture(svg: str, dots: int = 1600) -> Any:
    """An SVG as a picture.

    Args:
        svg (str): The source.
        dots (int): The longer side in pixels. Defaults to ``1600``.

    Returns:
        Any: A Pillow image with a clear ground.

    Raises:
        ValueError: When it can't be drawn.
    """
    import fitz
    from PIL import Image
    try:
        with fitz.open(stream=_flat(svg).encode(), filetype="svg") as d:
            r = d[0].rect
            k = dots / max(r.width, r.height)
            pix = d[0].get_pixmap(matrix=fitz.Matrix(k, k), alpha=True)
            return Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)
    except (RuntimeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("That SVG can't be drawn") from exc


def save_picture(im: Any, path: Path, quality: int = 90) -> Path:
    """Save a picture in the format of its ending, and keep its colour profile.

    Args:
        im (Any): A Pillow image.
        path (Path): Where to; the ending says how.
        quality (int): Of JPG and WebP. Defaults to ``90``.

    Returns:
        Path: The file.
    """
    from PIL import Image, ImageSequence
    k = path.suffix[1:].lower()
    more = {"icc_profile": im.info["icc_profile"]} if im.info.get("icc_profile") and k in ("jpg", "png", "webp", "tiff") else {}
    if k in ("jpg", "bmp", "pdf"):
        if im.mode in ("RGBA", "LA", "P", "PA"):
            im = im.convert("RGBA")
            ground = Image.new("RGB", im.size, "white")
            ground.paste(im, mask=im.getchannel("A"))
            im = ground
        im = im.convert("RGB")
        im.save(path, **({"quality": quality} if k == "jpg" else {"resolution": 150} if k == "pdf" else {}), **more)
    elif k == "ico":
        side = max(im.size)
        sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        sq.paste(im.convert("RGBA"), ((side - im.width) // 2, (side - im.height) // 2))
        sq.resize((256, 256), Image.Resampling.LANCZOS).save(path, sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
    elif k in ("webp", "gif") and getattr(im, "is_animated", False):
        pics = [f.copy() for f in ImageSequence.Iterator(im)]
        pics[0].save(path, save_all=True, append_images=pics[1:], loop=0, duration=im.info.get("duration", 80))
    else:
        im.save(path, **({"quality": quality} if k == "webp" else {}), **more)
    return path


# -- 3D ----------------------------------------------------------------------------------------------------------------------

def solid(p: Path) -> Any:
    """The triangles of a 3D file.

    Args:
        p (Path): STL, OBJ or 3MF.

    Returns:
        Any: An array of triangles, three corners each.

    Raises:
        ValueError: When there are none.
    """
    import numpy as np
    k, raw = p.suffix[1:].lower(), p.read_bytes()
    t = np.zeros((0, 3, 3))
    if k == "stl":
        n = struct.unpack("<I", raw[80:84])[0] if len(raw) > 84 else 0
        if n and len(raw) >= 84 + 50 * n:
            t = np.frombuffer(raw, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")], count=n, offset=84)["v"].astype(float)
        else:
            v = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", raw)
            t = np.array(v[:len(v) // 3 * 3], dtype=float).reshape(-1, 3, 3) if v else t
    elif k == "obj":
        v, f = [], []
        for line in raw.decode("utf-8", "replace").splitlines():
            q = line.split()
            if q and q[0] == "v":
                v.append([float(x) for x in q[1:4]])
            elif q and q[0] == "f":
                i = [int(x.split("/")[0]) for x in q[1:]]
                i = [x - 1 if x > 0 else len(v) + x for x in i]
                f += [(i[0], i[j], i[j + 1]) for j in range(1, len(i) - 1)]
        t = np.array(v)[np.array(f)] if v and f else t
    else:
        with zipfile.ZipFile(p) as z:
            parts = []
            for name in (n for n in z.namelist() if n.endswith(".model")):
                x = z.read(name).decode("utf-8", "replace")
                for mesh in re.findall(r"<mesh>.*?</mesh>", x, re.S):
                    v = np.array([[float(re.search(rf'\b{a}="([^"]+)"', m)[1]) for a in "xyz"] for m in re.findall(r"<vertex [^>]+>", mesh)])       # type: ignore[index]
                    f = np.array([[int(re.search(rf'\b{a}="(\d+)"', m)[1]) for a in ("v1", "v2", "v3")] for m in re.findall(r"<triangle [^>]+>", mesh)])       # type: ignore[index]
                    if len(v) and len(f):
                        parts.append(v[f])
            t = np.concatenate(parts) if parts else t
    if not len(t):
        raise ValueError(f"There is no solid in {p.name}")
    return t


# -- the ways ----------------------------------------------------------------------------------------------------------------

def _office(p: Path, to: Path) -> bool:
    """Let LibreOffice make a PDF, which keeps the layout.

    Args:
        p (Path): The document.
        to (Path): The PDF.

    Returns:
        bool: Whether it is there and did.
    """
    exe = shutil.which("soffice") or shutil.which("libreoffice") or next((str(q) for q in (Path("C:/Program Files/LibreOffice/program/soffice.exe"), Path("/Applications/LibreOffice.app/Contents/MacOS/soffice")) if q.is_file()), "")
    if not exe:
        return False
    import tempfile
    with tempfile.TemporaryDirectory() as at:
        try:
            subprocess.run([exe, f"-env:UserInstallation={Path(at).as_uri()}/profile", "--headless", "--convert-to", "pdf", "--outdir", at, str(p)], capture_output=True, timeout=180)
        except (OSError, subprocess.TimeoutExpired):
            return False
        got = Path(at) / f"{p.stem}.pdf"
        if not got.is_file():
            return False
        shutil.copyfile(got, to)
    return True


def convert(p: Path, to: Path) -> tuple[list[Path], str]:
    """Turn a file into another kind.

    Args:
        p (Path): The file.
        to (Path): Where to; its ending is the wanted kind.

    Returns:
        tuple[list[Path], str]: The new files, and what to know about them.

    Raises:
        ValueError: When there is no way.
    """
    a, b = p.suffix[1:].lower(), to.suffix[1:].lower()
    if b not in ways(a):
        can = ways(a)
        raise ValueError(f"I can't turn .{a} into .{b}. " + (f"It can become {', '.join(can)}" if can else "I can't open that kind of file"))
    note = ""
    if a == "pdf" and b in ("png", "jpg"):
        import fitz
        with fitz.open(p) as d:
            if d.needs_pass:
                raise ValueError(f"{p.name} has a password")
            out = [to] if len(d) == 1 else [to.with_name(f"{to.stem} {i + 1:03d}{to.suffix}") for i in range(min(len(d), 300))]
            for pg, q in zip(d, out):
                pg.get_pixmap(dpi=200).save(q)
        return out, ""
    if a in PICTURES or a == "svg":
        if a == "svg" and b == "pdf":
            import fitz
            with fitz.open(stream=_flat(p.read_text(encoding="utf-8", errors="replace")).encode(), filetype="svg") as d:
                to.write_bytes(d.convert_to_pdf())
        else:
            save_picture(open_picture(p), to)
        if a == "svg" and "Gradient" in p.read_text(encoding="utf-8", errors="replace"):
            note = "Its gradients became single colours."
    elif a in SOUNDS:
        ffmpeg(["-i", str(p), "-vn", *{"mp3": ["-b:a", "192k"], "m4a": ["-c:a", "aac", "-b:a", "192k"], "ogg": ["-c:a", "libvorbis", "-q:a", "5"], "opus": ["-b:a", "128k"]}.get(b, []), str(to)])
    elif a in FILMS:
        if b == "gif":
            ffmpeg(["-t", "20", "-i", str(p), "-vf", "fps=12,scale='min(480,iw)':-2:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse", str(to)])
            note = "A GIF holds the first 20 seconds, 480 pixels wide."
        elif b in ("jpg", "png"):
            ffmpeg(["-i", str(p), "-vf", "thumbnail", "-frames:v", "1", str(to)])
        elif b in SOUNDS:
            ffmpeg(["-i", str(p), "-vn", *(["-c:a", "aac"] if b == "m4a" else []), str(to)])
        else:
            ffmpeg(["-i", str(p), *(["-c:v", "libvpx-vp9", "-crf", "33", "-b:v", "0", "-row-mt", "1", "-c:a", "libopus"] if b == "webm" else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:a", "aac", "-movflags", "+faststart"]), str(to)])
    elif a in SOLIDS:
        from core import meshes
        meshes.save([("part", "#8a97a3", solid(p))], to)
    elif a in SUBS and b in SUBS:
        t = p.read_text(encoding="utf-8-sig", errors="replace").replace("\r", "")
        if b == "vtt":
            to.write_text("WEBVTT\n\n" + re.sub(r"(\d\d:\d\d:\d\d),(\d{3})", r"\1.\2", t), encoding="utf-8")
        else:
            cues = re.findall(r"((?:\d+:)?\d\d:\d\d\.\d{3}) --> ((?:\d+:)?\d\d:\d\d\.\d{3})[^\n]*\n(.+?)(?:\n\n|\Z)", t, re.S)
            full = lambda x: ("" if x.count(":") == 2 else "00:") + x.replace(".", ",")                                    # noqa: E731
            to.write_text("\n".join(f"{i}\n{full(s)} --> {full(e)}\n{w.strip()}\n" for i, (s, e, w) in enumerate(cues, 1)), encoding="utf-8")
    elif a in TABLES or a in DATA:
        if a in DATA and b in DATA:
            to.write_text(dump(_load(p), b), encoding="utf-8")
        else:
            write_table(table(p), to, p.stem)
        if a in ("xlsx", "sqlite", "db"):
            note = "Only the first sheet or table is in it."
    elif b == "pdf" and a in ("docx", "pptx", "odt", "rtf") and _office(p, to):
        pass
    else:
        documents.write(documents.read(p), p.stem, to)
        note = "The words, headings, lists and tables are in it; pictures and the exact layout aren't." if a in ("docx", "pdf", "pptx", "odt", "rtf", "epub", "html", "htm") else ""
        if b == "pdf" and a in ("docx", "pptx"):
            note += " With LibreOffice installed (free) I keep the layout too."
    return [to], note


def join_pdfs(files: list[Path], to: Path) -> int:
    """Join PDFs, and pictures too, in this order.

    Args:
        files (list[Path]): The PDF files, in the order in which to join them.
        to (Path): The new PDF.

    Returns:
        int: Its pages.

    Raises:
        ValueError: When one can't be opened.
    """
    import fitz
    with fitz.open() as out:
        for p in files:
            if p.suffix.lower() == ".pdf":
                with fitz.open(p) as d:
                    if d.needs_pass:
                        raise ValueError(f"{p.name} has a password")
                    out.insert_pdf(d)
            else:
                b = io.BytesIO()
                open_picture(p).convert("RGB").save(b, "PDF", resolution=150)
                with fitz.open(stream=b.getvalue(), filetype="pdf") as d:
                    out.insert_pdf(d)
        n = len(out)
        out.save(to, garbage=3, deflate=True)
    return n


def pages_of(words: str, last: int) -> list[int]:
    """The pages that some words name.

    Args:
        words (str): "3, 5-8", "2 to 4" or "the last page".
        last (int): How many there are.

    Returns:
        list[int]: Their numbers, from 1.
    """
    out: list[int] = []
    for m in re.finditer(r"(\d+)(?:\s*(?:-|–|to)\s*(\d+|end|last))?", words):
        end = last if m[2] in ("end", "last") else int(m[2] or m[1])
        out += [n for n in range(int(m[1]), min(end, last) + 1) if n >= 1]
    return out or ([last] if re.search(r"\blast\b", words) else [])


def cut_pdf(p: Path, pages: list[int], to: Path) -> None:
    """Take pages out of a PDF into a new one.

    Args:
        p (Path): The PDF.
        pages (list[int]): Their numbers, from 1.
        to (Path): The new PDF.

    Raises:
        ValueError: When none of them exist.
    """
    import fitz
    with fitz.open(p) as d:
        some = [n - 1 for n in pages if 1 <= n <= len(d)]
        if not some:
            raise ValueError(f"{p.name} has {len(d)} pages; none of those is among them")
        d.select(some)
        d.save(to, garbage=4, deflate=True)


def smaller(p: Path, to: Path) -> Path:
    """A smaller version of a picture, PDF, film or sound.

    Args:
        p (Path): The file.
        to (Path): Where to; its ending may be changed.

    Returns:
        Path: The new file.

    Raises:
        ValueError: When it can't be made smaller.
    """
    k = p.suffix[1:].lower()
    if k in PICTURES:
        im = open_picture(p)
        im.thumbnail((2000, 2000))
        clear = im.mode in ("RGBA", "LA", "PA") and im.convert("RGBA").getchannel("A").getextrema()[0] < 255
        to = to.with_suffix(".webp" if clear else ".jpg")
        save_picture(im, to, 78)
    elif k == "pdf":
        import fitz
        with fitz.open(p) as d:
            if hasattr(d, "rewrite_images"):
                d.rewrite_images(dpi_threshold=170, dpi_target=130, quality=70)
            d.save(to, garbage=4, deflate=True, clean=True)
    elif k in FILMS:
        to = to.with_suffix(".mp4")
        ffmpeg(["-i", str(p), "-c:v", "libx264", "-preset", "medium", "-crf", "28", "-pix_fmt", "yuv420p", "-vf", "scale='trunc(min(1280,iw)/2)*2':-2", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(to)])
    elif k in SOUNDS:
        to = to.with_suffix(".mp3")
        ffmpeg(["-i", str(p), "-vn", "-b:a", "96k", str(to)])
    else:
        with zipfile.ZipFile(to := to.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            z.write(p, p.name)
    if to.stat().st_size >= p.stat().st_size * 0.98:
        to.unlink(missing_ok=True)
        raise ValueError(f"{p.name} is about as small as it gets without losing quality you would see")
    return to


_LEAVE = re.compile(r"^\.env|\.(?:key|pem|pfx|p12|kdbx|jks)$|^id_(?:rsa|ed25519)|credentials|secrets_report", re.I)


def pack(source: Path, to: Path) -> tuple[int, int]:
    """Pack a file or folder into a zip file; files with keys and passwords stay out.

    Args:
        source (Path): It.
        to (Path): The zip file.

    Returns:
        tuple[int, int]: How many files are in it, and how many were left out.

    Raises:
        ValueError: When there is nothing, or far too much.
    """
    files = [source] if source.is_file() else [f for f in source.rglob("*") if f.is_file() and not f.is_symlink() and not {"node_modules", "__pycache__", ".git", ".venv", "venv"} & set(f.relative_to(source).parts)]
    some = [f for f in files if not _LEAVE.search(f.name) and f.resolve() != to.resolve()]
    if not some:
        raise ValueError(f"There is nothing in {source.name} to pack")
    if len(some) > 50_000 or sum(f.stat().st_size for f in some) > 8e9:
        raise ValueError("That is more than 8 GB or 50,000 files; name a smaller folder")
    with zipfile.ZipFile(to, "w", zipfile.ZIP_DEFLATED, strict_timestamps=False) as z:
        for f in some:
            z.write(f, f.name if source.is_file() else str(Path(source.name) / f.relative_to(source)))
    return len(some), len(files) - len(some)


def unpack(p: Path, to: Path) -> int:
    """Unpack a zip file into a new folder; nothing can land outside it.

    Args:
        p (Path): The zip file.
        to (Path): The folder.

    Returns:
        int: How many files.

    Raises:
        ValueError: When it is broken, locked, or grows beyond reason.
    """
    try:
        with zipfile.ZipFile(p) as z:
            rows = [i for i in z.infolist() if not i.is_dir()]
            if any(i.flag_bits & 1 for i in rows):
                raise ValueError(f"{p.name} has a password")
            if sum(i.file_size for i in rows) > max(2e9, 200 * p.stat().st_size) or len(rows) > 100_000:
                raise ValueError(f"{p.name} would grow to an unreasonable size; I leave it alone")
            home = to.resolve()
            for i in rows:
                if not (home / i.filename).resolve().is_relative_to(home):
                    raise ValueError(f"{p.name} holds a file that would land outside its folder; I leave it alone")
            to.mkdir(parents=True, exist_ok=True)
            for i in rows:
                z.extract(i, to)
            return len(rows)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"{p.name} isn't a zip file that I can open") from exc


def kind_there(words: str) -> Optional[str]:
    """The ending that a name of a format stands for.

    Args:
        words (str): Such as "word", "a PDF" or "excel".

    Returns:
        Optional[str]: The ending; None when it isn't a format.
    """
    w = re.sub(r"^(?:an?|the) |\b(?:format|file|files|document|version|images?|pictures?)\b", "", words.lower().strip(" .")).strip(" .")
    names = {"word": "docx", "doc": "docx", "excel": "xlsx", "xls": "xlsx", "spreadsheet": "xlsx", "workbook": "xlsx", "powerpoint": "pptx", "power point": "pptx", "ppt": "pptx", "slides": "pptx", "presentation": "pptx", "text": "txt", "plain text": "txt", "markdown": "md", "web page": "html", "webpage": "html", "e-book": "epub", "ebook": "epub", "latex": "tex", "jpeg": "jpg", "icon": "ico", "tif": "tiff", "yml": "yaml", "database": "sqlite", "db": "sqlite", "audio": "mp3", "sound": "mp3", "video": "mp4", "image": "png", "picture": "png", "gltf": "glb"}
    k = names.get(w, w)
    return k if any(k in to for to in WAYS.values()) else None
