"""
core/ledger.py

A record of everything Hestia did that had consequences: when, what, who asked, how it was allowed and how it ended.

Every line carries the hash of the line before it. Changing, removing or reordering an old line breaks the chain from there
on, and ``check`` says where. The newest hash is also kept in a second file, so cutting off the end shows too. This makes
tampering visible; it can't stop somebody who controls the computer and rewrites both files.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

_HIDE = ("password", "token", "secret", "key", "code", "pin", "body", "text", "raw_query")


class Ledger:
    """The log."""

    def __init__(self, folder: str = "data/ledger") -> None:
        """Open the log.

        Args:
            folder (str): Where it is kept. Defaults to ``'data/ledger'``.
        """
        self._dir = Path(folder)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._file, self._tip, self._lock = self._dir / "ledger.jsonl", self._dir / "tip", threading.Lock()
        key = self._dir / "key"
        if not key.exists():
            fd = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(os.urandom(32))
        self._key = key.read_bytes()
        self._n, self._last = self._end()

    def _end(self) -> tuple[int, str]:
        """Where the log stops.

        Returns:
            tuple[int, str]: How many lines it has and the last hash.
        """
        n, last = 0, "0" * 64
        if self._file.exists():
            with self._file.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                        n, last = int(d["n"]), str(d["hash"])
                    except (ValueError, KeyError, TypeError):
                        continue
        return n, last

    def _hash(self, d: dict) -> str:
        """The hash of a line.

        Args:
            d (dict): The line without its hash.

        Returns:
            str: Keyed SHA-256.
        """
        return hmac.new(self._key, json.dumps(d, sort_keys=True, ensure_ascii=False).encode(), hashlib.sha256).hexdigest()

    def write(self, action: str, *, who: str = "", allowed: str = "", outcome: str = "", details: Optional[dict] = None) -> int:
        """Add a line.

        Args:
            action (str): What was done, such as an intent.
            who (str): Where the request came from. Defaults to ``''``.
            allowed (str): Why it was allowed. Defaults to ``''``.
            outcome (str): How it ended. Defaults to ``''``.
            details (Optional[dict]): Its parameters. Contents and secrets are left out. Optional.

        Returns:
            int: The line's number.
        """
        safe = {str(k): ("(left out)" if any(h in str(k).lower() for h in _HIDE) else str(v)[:80]) for k, v in (details or {}).items() if v not in (None, "", [], {})}
        with self._lock:
            d: dict[str, Any] = {"n": self._n + 1, "at": round(time.time(), 3), "action": action, "who": who, "allowed": allowed, "outcome": outcome, "details": safe, "before": self._last}
            d["hash"] = self._hash({k: v for k, v in d.items() if k != "hash"})
            with self._file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                f.flush()
            self._n, self._last = d["n"], d["hash"]
            self._tip.write_text(f"{self._n} {self._last}", encoding="utf-8")
            return self._n

    def lines(self, most: int = 50, find: str = "") -> list[dict]:
        """The newest lines.

        Args:
            most (int): How many. Defaults to ``50``.
            find (str): Only lines with this text. Defaults to ``''``.

        Returns:
            list[dict]: Newest first.
        """
        if not self._file.exists():
            return []
        out = []
        for line in reversed(self._file.read_text(encoding="utf-8").splitlines()):
            if find.lower() in line.lower():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
            if len(out) >= most:
                break
        return out

    def check(self) -> dict:
        """Follow the chain from the first line.

        Returns:
            dict: ``ok``, ``lines`` and, when it is broken, ``at`` and ``why``.
        """
        before, n = "0" * 64, 0
        with self._lock:
            for i, line in enumerate(self._file.read_text(encoding="utf-8").splitlines() if self._file.exists() else [], 1):
                try:
                    d = json.loads(line)
                    good = hmac.compare_digest(str(d.pop("hash")), self._hash(d))
                except (ValueError, KeyError, TypeError, AttributeError):
                    return {"ok": False, "lines": n, "at": i, "why": "the line can't be read"}
                if not good:
                    return {"ok": False, "lines": n, "at": i, "why": "the line was changed"}
                if d["before"] != before or d["n"] != n + 1:
                    return {"ok": False, "lines": n, "at": i, "why": "a line before it is missing or moved"}
                before, n = json.loads(line)["hash"], n + 1
            tip = self._tip.read_text(encoding="utf-8").split() if self._tip.exists() else []
        if tip and (int(tip[0]) != n or tip[1] != before):
            return {"ok": False, "lines": n, "at": n + 1, "why": "the end is missing"}
        return {"ok": True, "lines": n}
