"""
core/book.py

A small store for records that belong to one module: experiments, lab results, syllabi, workspaces. Each record has a kind
and named fields, kept as JSON. Its layout is versioned (``core/migrations.py``), and fields can be encrypted at rest.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Optional

from core.crypto_store import decrypt_text, encrypt_text
from core.migrations import Step, migrate
from core.safe_sqlite import SafeConnection

STEPS: tuple[Step, ...] = (
    ("records", "CREATE TABLE book_records (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL DEFAULT '', data TEXT NOT NULL, made REAL NOT NULL, changed REAL NOT NULL);"
     "CREATE INDEX book_kind ON book_records (kind, name)", "DROP TABLE book_records"),
)
_open: dict[str, "Book"] = {}
_lock = threading.Lock()


class Book:
    """Records of one module."""

    def __init__(self, path: str, private: Iterable[str] = ()) -> None:
        """Open or make the store.

        Args:
            path (str): The file.
            private (Iterable[str]): Kinds whose content is encrypted when encryption at rest is on. Optional.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path, self._private, self._lock = path, frozenset(private), threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False, factory=SafeConnection)
        self._db.execute("PRAGMA journal_mode=WAL")
        migrate(self._db, STEPS)

    def _out(self, r: tuple) -> dict:
        """A row as a record.

        Args:
            r (tuple): The row.

        Returns:
            dict: Its fields with ``id``, ``name``, ``made`` and ``changed``.
        """
        return {**json.loads(decrypt_text(r[2]) or "{}"), "id": r[0], "name": r[1], "made": r[3], "changed": r[4]}

    def _pack(self, kind: str, data: dict) -> str:
        """Fields as they are stored.

        Args:
            kind (str): Which kind it is.
            data (dict): The fields.

        Returns:
            str: JSON, encrypted for a private kind.
        """
        doc = json.dumps({k: v for k, v in data.items() if k not in ("id", "name", "made", "changed")}, ensure_ascii=False, default=str)
        return encrypt_text(doc) if kind in self._private else doc

    def add(self, kind: str, name: str = "", **data: Any) -> int:
        """Store a record.

        Args:
            kind (str): Which kind it is.
            name (str): What it is called. Defaults to ``''``.
            **data (Any): Its fields.

        Returns:
            int: Its number.
        """
        now = time.time()
        with self._lock, self._db:
            return int(self._db.execute("INSERT INTO book_records (kind, name, data, made, changed) VALUES (?, ?, ?, ?, ?)", (kind, name.strip(), self._pack(kind, data), now, now)).lastrowid)

    def all(self, kind: str, name: Optional[str] = None, **where: Any) -> list[dict]:
        """Records of a kind, oldest first.

        Args:
            kind (str): Which kind it is.
            name (Optional[str]): Only with this name, whatever its capitals. Optional.
            **where (Any): Only where these fields have these values.

        Returns:
            list[dict]: The records.
        """
        with self._lock:
            rows = self._db.execute("SELECT id, name, data, made, changed FROM book_records WHERE kind=?" + (" AND lower(name)=?" if name is not None else "") + " ORDER BY id", (kind, *([name.strip().lower()] if name is not None else []))).fetchall()
        out = [self._out(r) for r in rows]
        return [r for r in out if all(r.get(k) == v for k, v in where.items())]

    def one(self, kind: str, name: str) -> Optional[dict]:
        """The newest record with a name, or with a name that contains it.

        Args:
            kind (str): Which kind it is.
            name (str): The name.

        Returns:
            Optional[dict]: The record.
        """
        same = self.all(kind, name)
        if same:
            return same[-1]
        w = name.strip().lower()
        near = [r for r in self.all(kind) if w and w in r["name"].lower()]
        return near[-1] if near else None

    def change(self, number: int, **data: Any) -> bool:
        """Change some fields of a record.

        Args:
            number (int): The record.
            **data (Any): The new values; ``name`` renames it.

        Returns:
            bool: Whether it exists.
        """
        with self._lock, self._db:
            r = self._db.execute("SELECT id, name, data, made, changed, kind FROM book_records WHERE id=?", (number,)).fetchone()
            if r is None:
                return False
            doc = {**self._out(r[:5]), **data}
            self._db.execute("UPDATE book_records SET name=?, data=?, changed=? WHERE id=?", (str(doc["name"]), self._pack(r[5], doc), time.time(), number))
            return True

    def put(self, kind: str, name: str, **data: Any) -> int:
        """Change the record with this name, or add it.

        Args:
            kind (str): Which kind it is.
            name (str): The name.
            **data (Any): Its fields.

        Returns:
            int: Its number.
        """
        have = self.all(kind, name)
        if have:
            self.change(have[-1]["id"], **data)
            return int(have[-1]["id"])
        return self.add(kind, name, **data)

    def drop(self, number: int) -> bool:
        """Delete a record.

        Args:
            number (int): The record.

        Returns:
            bool: Whether it existed.
        """
        with self._lock, self._db:
            return bool(self._db.execute("DELETE FROM book_records WHERE id=?", (number,)).rowcount)


def book(module: str, private: Iterable[str] = ()) -> Book:
    """The store of a module, opened once.

    Args:
        module (str): The module, such as ``athena``.
        private (Iterable[str]): Kinds to encrypt. Optional.

    Returns:
        Book: The store at ``data/<module>/book.db``.
    """
    path = str((Path("data") / module / "book.db").resolve())
    with _lock:
        if path not in _open:
            _open[path] = Book(path, private)
        return _open[path]
