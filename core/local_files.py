"""
core/local_files.py

Finds the file you mean ("results.csv", "D:/data/run 3.xlsx", "the latest pdf in downloads") and gives new files a place.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable, Optional

_SKIP = {"node_modules", "__pycache__", ".git", "venv", ".venv", "appdata", "library", "$recycle.bin", "site-packages"}
_SECRET = re.compile(r"^\.env|\.(?:key|pem|pfx|p12|kdbx|jks)$|^id_(?:rsa|ed25519)|credentials|secrets_report", re.I)


def homes() -> list[Path]:
    """Folders where your files usually are.

    Returns:
        list[Path]: Those that exist.
    """
    h = Path.home()
    return [p for p in (Path.cwd(), h / "Desktop", h / "Documents", h / "Downloads", h / "OneDrive" / "Desktop", h / "OneDrive" / "Documents", h / "Pictures", h / "Videos", h / "Music") if p.is_dir()]


def pick(text: str, endings: Iterable[str], *, folders: bool = False) -> Optional[Path]:
    """The file or folder that a sentence names.

    Args:
        text (str): The sentence.
        endings (Iterable[str]): Endings that fit, such as ``.csv``.
        folders (bool): Whether a folder is meant. Defaults to ``False``.

    Returns:
        Optional[Path]: The file, or None.
    """
    ends = tuple(e.lower() for e in endings)

    def fits(p: Path) -> bool:
        """Whether a path is what was asked for.

        Args:
            p (Path): The path.

        Returns:
            bool: True if so.
        """
        try:
            return (p.is_dir() if folders else p.is_file() and p.suffix.lower() in ends) and not _SECRET.search(p.name)
        except OSError:
            return False
    names = re.findall(r"[\"“']([^\"”']{2,300})[\"”']", text)
    if folders:
        names += re.findall(r"(?:[A-Za-z]:[\\/]|~[\\/]|\.{0,2}/)[^\s\"']+", text)
        for w, p in {"desktop": "Desktop", "documents": "Documents", "downloads": "Downloads", "pictures": "Pictures"}.items():
            if re.search(rf"\b{w}\b", text, re.I):
                names.append(str(Path.home() / p))
    else:
        tail = "|".join(re.escape(e[1:]) for e in ends)
        names += [m[0].strip() for m in re.finditer(rf"(?:[A-Za-z]:[\\/]|~[\\/]|\.{{0,2}}[\\/])[^\"'\n]*?\.(?:{tail})\b", text, re.I)]
        words = re.findall(rf"[^\s\"',;]+\.(?:{tail})\b", text, re.I)
        names += words
        for w in words:                                        # names with spaces: try longer and longer pieces to the left
            left = text[:text.find(w)].split()
            names += [" ".join(left[-k:] + [w]) for k in range(1, min(6, len(left)) + 1)]
    for n in names:
        p = Path(os.path.expanduser(n.strip()))
        if fits(p):
            return p.resolve()
    want = {Path(n.replace("\\", "/")).name.lower() for n in names}
    latest = re.search(r"\b(?:latest|newest|last|most recent)\b", text, re.I) and not folders
    best: Optional[Path] = None
    for home in homes():
        for at, dirs, files in os.walk(home):
            dirs[:] = [d for d in dirs if d.lower() not in _SKIP and not d.startswith(".")]
            if len(Path(at).relative_to(home).parts) > 5:
                dirs[:] = []
            for f in dirs if folders else files:
                p = Path(at) / f
                if (f.lower() in want or latest and not want) and fits(p) and (best is None or p.stat().st_mtime > best.stat().st_mtime):
                    best = p
    return best.resolve() if best else None


def need(text: str, endings: Iterable[str], what: str = "file") -> Path:
    """As ``pick``, but say so when there is none.

    Args:
        text (str): The sentence.
        endings (Iterable[str]): Endings that fit.
        what (str): What it is called in the message. Defaults to ``'file'``.

    Returns:
        Path: The file.

    Raises:
        ValueError: When it can't be found.
    """
    ends = tuple(endings)
    p = pick(text, ends)
    if p is None:
        raise ValueError(f"I can't find that {what}. Give its name with the ending ({', '.join(ends[:4])}), or its full path in quotes")
    return p


def new(module: str, name: str) -> Path:
    """A free place for a file that Hestia makes.

    Args:
        module (str): The name of the module.
        name (str): The wanted name.

    Returns:
        Path: ``data/<module>/made/<name>``, with a number if that exists.
    """
    home = Path("data") / module / "made"
    home.mkdir(parents=True, exist_ok=True)
    clean = re.sub(r"[^\w .()-]+", "_", name).strip(" .")[:80] or "file"
    p, n = home / clean, 2
    while p.exists():
        p, n = home / f"{Path(clean).stem} ({n}){Path(clean).suffix}", n + 1
    return p.resolve()
