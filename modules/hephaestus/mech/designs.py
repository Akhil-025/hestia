"""
modules/hephaestus/mech/designs.py

Design versions. Every part Hephaestus generates is kept as a numbered
version of a named design ("pump mount", or the kind of part when you don't
name it): what you asked for, the description, the files and the volume.
You can list a design's versions, compare two (which numbers changed, and by
how much the volume moved), and go back to an earlier one, which writes its
OpenSCAD source out again as a new file so nothing is overwritten.

Kept in ``designs.json`` in the engineering output folder.
"""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

_NUM_ASSIGN = re.compile(r"\b([a-z]\w{0,8})\s*=\s*(-?\d+(?:\.\d+)?)", re.I)
_SCAD_CALL = re.compile(r"\b(d|h|r)\s*=\s*(-?\d+(?:\.\d+)?)")


def design_name(text: str, part: str) -> str:
    """The design a request belongs to: "for the pump mount" names it; otherwise the kind of part.

    Args:
        text (str): The request.
        part (str): The generated part's name (``bracket_40x40x30``).

    Returns:
        str: The design name, lower case.
    """
    m = re.search(r"\b(?:for|called|named)\s+(?:the|my|a)?\s*([a-z][a-z0-9 \-]{2,40}?)(?:[,.]|\s+(?:with|in|made|that|\d)|$)",
                  text or "", re.I)
    if m and not re.search(r"\d", m.group(1)):
        return " ".join(m.group(1).lower().split())
    return re.split(r"_", part or "part")[0]


def numbers(version: dict) -> dict[str, float]:
    """The named numbers in a version's OpenSCAD source (``t=4; a=40`` and ``d=``/``h=`` arguments).

    Args:
        version (dict): A stored version.

    Returns:
        dict[str, float]: Name to value; repeated names are numbered (``d``, ``d2`` ...).
    """
    out: dict[str, float] = {}
    for name, val in _NUM_ASSIGN.findall(version.get("scad") or ""):
        if name.lower() in ("fn",):
            continue
        key, i = name, 2
        while key in out:
            key, i = f"{name}{i}", i + 1
        out[key] = float(val)
    return out


class DesignBook:
    """All designs and their versions, as JSON."""

    def __init__(self, path: str | Path) -> None:
        """Open the book.

        Args:
            path (str | Path): The JSON file.
        """
        self.path = Path(path)
        self._lock = threading.Lock()
        self._data: dict[str, list[dict]] = {}
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self._data = {}

    def _save(self) -> None:
        """Write the book to disk."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            pass

    def add(self, design: str, request: str, desc: str, files: list[str], scad: str,
            volume_mm3: Optional[float] = None) -> int:
        """Record a new version of *design*.

        Args:
            design (str): Design name.
            request (str): What you asked for.
            desc (str): The description Hephaestus gave.
            files (list[str]): Files written.
            scad (str): The OpenSCAD source.
            volume_mm3 (Optional[float]): Volume, when known. Optional.

        Returns:
            int: The version number.
        """
        with self._lock:
            versions = self._data.setdefault(design, [])
            v = len(versions) + 1
            versions.append({"v": v, "at": datetime.now().isoformat(timespec="seconds"), "request": request[:300],
                             "desc": desc[:300], "files": list(files), "scad": scad[:20000],
                             "volume_mm3": volume_mm3})
            self._save()
        return v

    def names(self) -> list[str]:
        """Return the design names, most recently changed first.

        Returns:
            list[str]: The design names.
        """
        with self._lock:
            return sorted(self._data, key=lambda n: self._data[n][-1]["at"] if self._data[n] else "", reverse=True)

    def versions(self, design: str) -> list[dict]:
        """Return a design's versions, oldest first.

        Args:
            design (str): Design name.

        Returns:
            list[dict]: A design's versions.
        """
        with self._lock:
            return list(self._data.get(design, []))

    def find(self, words: str) -> Optional[str]:
        """The design a phrase names ("the pump mount" -> ``pump mount``), or the most recent when none is named.

        Args:
            words (str): What you said.

        Returns:
            Optional[str]: The design name, or None when there are none.
        """
        names = self.names()
        w = " ".join(re.findall(r"[a-z0-9]+", (words or "").lower()))
        for n in names:
            if n and n in w:
                return n
        hits = [n for n in names if all(t in w for t in n.split())]
        if hits:
            return hits[0]
        named = re.search(r"\bof (?:the |my |our )?([a-z][a-z0-9 ]*?)(?: design| part| model)?$", w)
        if named and not re.fullmatch(r"(?:it|that|this|last|latest|current|same)(?: one| design| part)?|design|part|model|design \w+", named[1]):
            return None                                                     # another part was named: never work on the wrong one
        return names[0] if names else None

    def unknown(self, words: str) -> str:
        """What to say when ``find`` gives None.

        Args:
            words (str): What you said.

        Returns:
            str: A sentence.
        """
        names = self.names()
        return f"I have no design of that name. I have: {', '.join(names[:8])}." if names else "No designs yet."


def compare(a: dict, b: dict) -> list[str]:
    """What changed between two versions.

    Args:
        a (dict): The earlier version.
        b (dict): The later version.

    Returns:
        list[str]: One line per changed number, the two descriptions when they differ, and the volume change.
    """
    na, nb = numbers(a), numbers(b)
    lines = []
    for k in sorted(set(na) | set(nb)):
        x, y = na.get(k), nb.get(k)
        if x != y:
            if x is None:
                lines.append(f"{k}: added ({y:g})")
            elif y is None:
                lines.append(f"{k}: removed (was {x:g})")
            else:
                lines.append(f"{k}: {x:g} -> {y:g}")
    if (a.get("desc") or "") != (b.get("desc") or ""):
        lines.append(f"was: {a.get('desc')}; now: {b.get('desc')}")
    va, vb = a.get("volume_mm3"), b.get("volume_mm3")
    if va and vb:
        lines.append(f"volume: {va / 1000:,.2f} -> {vb / 1000:,.2f} cm3 ({(vb - va) / va:+.0%})")
    return lines
