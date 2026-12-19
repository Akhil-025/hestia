"""
modules/artemis/migrate.py

Moves goals out of older databases into Artemis, which owns goals.

Mnemosyne used to keep a small ``goals`` table. Artemis now holds every goal,
so on start-up the active ones are copied into Artemis's tracker once.
"""
from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def migrate_goals_from(old_db: str, tracker: Any) -> int:
    """Copy active goals from an older ``goals`` table into Artemis's tracker.

    Goals whose name Artemis already has are skipped, so calling this on
    every start is safe. Invalid rows (an unreadable due date, a name that is
    too long) are skipped with a log line.

    Args:
        old_db (str): Database that may hold the old ``goals`` table (Mnemosyne's).
        tracker (Any): Artemis's tracker (``get_goals()`` and ``add_goal(name, due_date=)``).

    Returns:
        int: Number of goals copied.
    """
    if not old_db or not Path(old_db).exists():
        return 0
    try:
        src = sqlite3.connect(f"file:{Path(old_db).as_posix()}?mode=ro", uri=True)
    except sqlite3.Error:
        return 0
    try:
        if not src.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='goals'").fetchone():
            return 0
        rows = src.execute("SELECT text, due_date FROM goals WHERE status = 'active'").fetchall()
    except sqlite3.Error:
        logger.exception("migrate_goals_from: could not read %s", old_db)
        return 0
    finally:
        src.close()
    have = {str(n).strip().lower() for n in (tracker.get_goals() or {})}
    copied = 0
    for text, due in rows:
        name = str(text or "").strip()
        if not name or name.lower() in have:
            continue
        due_date = str(due)[:10] if due else None
        try:
            tracker.add_goal(name, due_date=due_date)
        except (ValueError, TypeError):
            logger.info("migrate_goals_from: skipped goal %r", name[:60])
            continue
        have.add(name.lower())
        copied += 1
    return copied
