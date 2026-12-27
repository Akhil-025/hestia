"""
core/migrations.py

Numbered, reversible changes to a database's layout.

Each step is ``(name, up, down)``: SQL (or a function that takes the connection) to go forward and to go back. A copy of
the file is made before anything changes, every step runs in a transaction, and a table in the database records what ran
with a fingerprint, so an edited old step is noticed instead of being trusted.
"""
from __future__ import annotations

import hashlib
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Sequence, Union

logger = logging.getLogger(__name__)
Change = Union[str, Callable[[sqlite3.Connection], None]]
Step = tuple[str, Change, Change]


class MigrationError(RuntimeError):
    """A database can't be brought to the version that was asked for."""


def _print(change: Change) -> str:
    """A fingerprint of a change.

    Args:
        change (Change): SQL or a function.

    Returns:
        str: Its hash; a function counts by name.
    """
    return hashlib.sha256((change if isinstance(change, str) else change.__name__).encode()).hexdigest()[:16]


def _apply(db: sqlite3.Connection, change: Change) -> None:
    """Carry out one change inside the open transaction.

    Args:
        db (sqlite3.Connection): The database.
        change (Change): SQL statements, separated by semicolons, or a function.
    """
    if callable(change):
        change(db)
        return
    buf = ""
    for part in change.split(";"):                         # executescript would commit first
        buf += part + ";"
        if sqlite3.complete_statement(buf):
            if buf.strip(" ;\n"):
                db.execute(buf)
            buf = ""


def version(db: sqlite3.Connection) -> int:
    """How many steps a database has had.

    Args:
        db (sqlite3.Connection): The database.

    Returns:
        int: The number.
    """
    db.execute("CREATE TABLE IF NOT EXISTS schema_steps (n INTEGER PRIMARY KEY, name TEXT NOT NULL, mark TEXT NOT NULL, at REAL NOT NULL)")
    return int(db.execute("SELECT coalesce(max(n), 0) FROM schema_steps").fetchone()[0])


def migrate(db: sqlite3.Connection, steps: Sequence[Step], to: int = -1) -> int:
    """Bring a database forward or back.

    Args:
        db (sqlite3.Connection): The database.
        steps (Sequence[Step]): Every step ever released, in order.
        to (int): The version wanted; the newest when negative. Defaults to ``-1``.

    Returns:
        int: The version it has now.

    Raises:
        MigrationError: When it was made by a newer Hestia, an old step was edited, or a step fails.
    """
    goal, now = len(steps) if to < 0 else to, version(db)
    if now > len(steps) or goal > len(steps):
        raise MigrationError(f"This database has version {now}, but this Hestia knows {len(steps)}. Update Hestia or restore a backup.")
    for n, name, mark in db.execute("SELECT n, name, mark FROM schema_steps ORDER BY n").fetchall():
        if mark != _print(steps[n - 1][1]):
            raise MigrationError(f"Step {n} ({name}) was changed after it ran. Add a new step instead.")
    if goal == now:
        return now
    _copy(db, now)
    db.commit()
    for n in range(now, goal) if goal > now else range(now - 1, goal - 1, -1):
        name, up, down = steps[n]
        try:
            db.execute("BEGIN IMMEDIATE")
            _apply(db, up if goal > now else down)
            if goal > now:
                db.execute("INSERT INTO schema_steps VALUES (?, ?, ?, ?)", (n + 1, name, _print(up), time.time()))
            else:
                db.execute("DELETE FROM schema_steps WHERE n = ?", (n + 1,))
            db.commit()
        except Exception as exc:
            db.rollback()
            raise MigrationError(f"Step {n + 1} ({name}) failed, and the database is as it was before it: {exc}") from exc
    return version(db)


def _copy(db: sqlite3.Connection, now: int) -> None:
    """Keep the file as it was before a change of layout.

    Args:
        db (sqlite3.Connection): The database.
        now (int): Its version; a new database needs no copy.
    """
    path = next((r[2] for r in db.execute("PRAGMA database_list").fetchall() if r[1] == "main"), "")
    if not path or now == 0:
        return
    db.commit()
    to = Path(path).with_name(f"{Path(path).name}.v{now}.bak")
    with sqlite3.connect(str(to)) as out:
        db.backup(out)
    out.close()
    logger.info("Kept %s before changing the layout.", to.name)


def status(db: sqlite3.Connection, steps: Sequence[Step]) -> dict[str, Any]:
    """Where a database stands.

    Args:
        db (sqlite3.Connection): The database.
        steps (Sequence[Step]): Every step.

    Returns:
        dict[str, Any]: ``version``, ``newest`` and ``waiting`` names.
    """
    v = version(db)
    return {"version": v, "newest": len(steps), "waiting": [s[0] for s in steps[v:]]}
