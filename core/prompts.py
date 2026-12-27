"""
core/prompts.py

Keeps every version of the texts that steer Hestia's language model, so that a change can be compared and taken back.

A version is saved when Hestia starts and a file differs from the last saved one. A benchmark result can be attached to a
version (``scripts/benchmark.py`` does that), and going back saves the current text first.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import time
from pathlib import Path
from typing import Optional

FILES = ("config/nlu_prompt.txt", "config/nlu_examples.yaml", "config/nlu_examples_extra.yaml", "config/intent_aliases.yaml")


class Prompts:
    """The versions."""

    def __init__(self, root: str = ".", store: str = "data/hecate/prompts") -> None:
        """Open the history.

        Args:
            root (str): Hestia's folder. Defaults to ``'.'``.
            store (str): Where versions are kept, below it. Defaults to ``'data/hecate/prompts'``.
        """
        self._root = Path(root)
        self._dir = self._root / store
        self._index = self._dir / "versions.json"

    def versions(self) -> list[dict]:
        """Every version, oldest first.

        Returns:
            list[dict]: ``n``, ``at``, ``note``, ``files`` (name to hash) and ``score``.
        """
        return json.loads(self._index.read_text(encoding="utf-8")) if self._index.exists() else []

    def _now(self) -> dict[str, str]:
        """The files as they are.

        Returns:
            dict[str, str]: Name to text.
        """
        return {f: (self._root / f).read_bytes().decode("utf-8") for f in FILES if (self._root / f).exists()}

    def save(self, note: str = "") -> Optional[int]:
        """Save the files if they changed.

        Args:
            note (str): Why. Defaults to ``''``.

        Returns:
            Optional[int]: The new version, or None when nothing changed.
        """
        now, rows = self._now(), self.versions()
        marks = {f: hashlib.sha256(t.encode()).hexdigest()[:20] for f, t in now.items()}
        if not marks or rows and rows[-1]["files"] == marks:
            return None
        self._dir.mkdir(parents=True, exist_ok=True)
        for f, t in now.items():
            p = self._dir / marks[f]
            if not p.exists():
                p.write_bytes(t.encode())
        rows.append({"n": (rows[-1]["n"] + 1 if rows else 1), "at": time.time(), "note": note, "files": marks, "score": None})
        self._index.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        return int(rows[-1]["n"])

    def _get(self, n: int) -> dict:
        """One version.

        Args:
            n (int): Its number.

        Returns:
            dict: The version.

        Raises:
            ValueError: When it doesn't exist.
        """
        row = next((r for r in self.versions() if r["n"] == n), None)
        if row is None:
            raise ValueError(f"There is no version {n} of the prompts")
        return row

    def difference(self, a: int, b: Optional[int] = None) -> str:
        """What changed between two versions.

        Args:
            a (int): The older one.
            b (Optional[int]): The newer one; the files as they are when omitted. Optional.

        Returns:
            str: A unified diff.
        """
        old = {f: (self._dir / h).read_bytes().decode() for f, h in self._get(a)["files"].items()}
        new = {f: (self._dir / h).read_bytes().decode() for f, h in self._get(b)["files"].items()} if b else self._now()
        return "\n".join(line for f in sorted(set(old) | set(new)) for line in difflib.unified_diff(old.get(f, "").splitlines(), new.get(f, "").splitlines(), f"{f} (version {a})", f"{f} ({f'version {b}' if b else 'now'})", lineterm="", n=1))

    def back(self, n: int) -> list[str]:
        """Put an old version back; the current one is saved first.

        Args:
            n (int): The version.

        Returns:
            list[str]: The files that changed.
        """
        row = self._get(n)
        self.save(f"before going back to {n}")
        now, out = self._now(), []
        for f, h in row["files"].items():
            text = (self._dir / h).read_bytes()
            if now.get(f, "").encode() != text:
                (self._root / f).write_bytes(text)
                out.append(f)
        self.save(f"version {n} again")
        return out

    def score(self, n: int, value: dict) -> None:
        """Attach a benchmark result to a version.

        Args:
            n (int): The version.
            value (dict): The value.
        """
        rows = self.versions()
        for r in rows:
            if r["n"] == n:
                r["score"] = value
        self._index.write_text(json.dumps(rows, indent=1), encoding="utf-8")
