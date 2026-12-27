"""
core/inbox.py - one inbox for everything that wants your attention

Two kinds of item land here:

* **Live items from modules.** Any module can define ``inbox_items() -> list[dict]``; the orchestrator calls each
  one when you open the inbox. Each item is ``{"key", "title", "detail"?, "kind"?, "priority"? (0 low, 1 normal,
  2 urgent), "due"? (ISO)}``; ``key`` must be stable (a reminder id, a bill name + month) so an item you have seen
  stays seen. When a module stops reporting an item (the reminder fired, the bill was paid), it leaves the inbox.
  Modules that provide items: Chronos (reminders due in the next day or overdue), Artemis (streaks that end unless
  you do the habit today), Pluto (bills due this week, budgets past 80%), Mnemosyne (facts due for review),
  Prometheus (watched pages that changed), Ares (decisions due for review), Hermes (follow-ups still unanswered).
* **Held notifications.** Alerts that arrive while focus mode / do-not-disturb is on are stored here instead of being
  read out in one long burst afterwards.

Items are kept in ``data/inbox.db``. Opening the inbox marks what it showed as seen; "clear my inbox" marks
everything seen. Seen items stay out of the inbox; held notifications are deleted after 14 days.
"""
from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional
from core.safe_sqlite import SafeConnection

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HELD = "notifications"
#: Items Hestia's attention engine (core/attention.py) kept for you rather than speaking.
RAISED = "raised"
_KEEP_HELD_DAYS = 14
_PRIORITY_WORD = {2: "urgent", 1: "", 0: "low"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS inbox_items (
    id        INTEGER PRIMARY KEY,
    module    TEXT NOT NULL,
    key       TEXT NOT NULL,
    kind      TEXT NOT NULL DEFAULT '',
    title     TEXT NOT NULL,
    detail    TEXT NOT NULL DEFAULT '',
    priority  INTEGER NOT NULL DEFAULT 1,
    due       TEXT,
    created   TEXT NOT NULL,
    seen_at   TEXT,
    gone_at   TEXT,
    UNIQUE (module, key)
);
CREATE INDEX IF NOT EXISTS inbox_open ON inbox_items (seen_at, gone_at);
"""


def _now() -> str:
    """The present time in UTC, as text.

    Returns:
        str: The present time in UTC, as text.
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clean_item(module: str, raw: Any) -> Optional[dict]:
    """Check an item that a module offers for the inbox; None when it has no title.

    Args:
        module (str): The module to work with.
        raw (Any): The entry as the module gave it.

    Returns:
        Optional[dict]: The cleaned item.
    """
    if not isinstance(raw, dict):
        return None
    title = " ".join(str(raw.get("title") or "").split())[:200]
    key = str(raw.get("key") or "").strip()[:200]
    if not title or not key:
        return None
    try:
        prio = max(0, min(2, int(raw.get("priority", 1))))
    except (TypeError, ValueError):
        prio = 1
    return {"module": str(module), "key": key, "kind": str(raw.get("kind") or "")[:40],
            "title": title, "detail": " ".join(str(raw.get("detail") or "").split())[:400],
            "priority": prio, "due": (str(raw["due"])[:25] if raw.get("due") else None)}


class InboxStore:
    """Inbox store."""
    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        """Initialise the ``InboxStore``.

        Args:
            db_path (Optional[str | Path]): Path of the SQLite database file. Optional.
        """
        path = Path(db_path) if db_path else PROJECT_ROOT / "data" / "inbox.db"
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._conn = sqlite3.connect(str(path), check_same_thread=False, factory=SafeConnection)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            if str(path) != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(_SCHEMA)

    # -- writing ------------------------------------------------------------

    def hold(self, text: str, module: str = "") -> None:
        """Store a notification that arrived while focus mode was on.

        Args:
            text (str): The text to work on.
            module (str): The module to work with. Defaults to ``''``.
        """
        text = " ".join(str(text or "").split())
        if not text:
            return
        key = hashlib.sha1(f"{_now()[:16]}|{text}".encode("utf-8")).hexdigest()[:16]
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO inbox_items (module, key, kind, title, priority, created) VALUES (?,?,?,?,?,?)",
                (HELD, key, module or "alert", text[:200], 1, _now()))

    def add(self, source: str, key: str, title: str, kind: str = "", detail: str = "", priority: int = 1) -> None:
        """Keep one item a module raised (through core/attention.py) until you have seen it.

        Pushed items are not part of any module's live list, so a module's next
        refresh never clears them; they are pruned like held notifications.

        Args:
            source (str): The module that raised it (shown with the item).
            key (str): Stable key; the same key is stored once.
            title (str): What to show.
            kind (str): Item kind. Defaults to ``''``.
            detail (str): Why it is here. Defaults to ``''``.
            priority (int): 0 low, 1 normal, 2 urgent. Defaults to ``1``.
        """
        title = " ".join(str(title or "").split())
        if not title:
            return
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO inbox_items (module, key, kind, title, detail, priority, created) "
                "VALUES (?,?,?,?,?,?,?)",
                (RAISED, f"{source}:{key}"[:200], kind or source or "alert", title[:200],
                 str(detail or "")[:300], max(0, min(2, int(priority))), _now()))

    def sync_module(self, module: str, items: Iterable[Any]) -> int:
        """Replace *module*'s live items with *items*: new ones are added, ones it no longer reports are marked
        gone, and ones you already saw stay seen. Returns how many it reported.

        Args:
            module (str): The name of the module.
            items (Iterable[Any]): The entries that are open now.

        Returns:
            int: How many it reported.
        """
        clean = [c for c in (_clean_item(module, i) for i in items or []) if c]
        keys = {c["key"] for c in clean}
        now = _now()
        with self._lock, self._conn:
            for c in clean:
                self._conn.execute(
                    """INSERT INTO inbox_items (module, key, kind, title, detail, priority, due, created)
                       VALUES (:module, :key, :kind, :title, :detail, :priority, :due, :created)
                       ON CONFLICT(module, key) DO UPDATE SET title=excluded.title, detail=excluded.detail,
                           kind=excluded.kind, priority=excluded.priority, due=excluded.due, gone_at=NULL""",
                    dict(c, created=now))
            open_keys = [r["key"] for r in self._conn.execute(
                "SELECT key FROM inbox_items WHERE module=? AND gone_at IS NULL", (module,))]
            for k in open_keys:
                if k not in keys:
                    self._conn.execute("UPDATE inbox_items SET gone_at=? WHERE module=? AND key=?", (now, module, k))
        return len(clean)

    def mark_seen(self, ids: Iterable[int]) -> None:
        """Mark some items as seen.

        Args:
            ids (Iterable[int]): The numbers of the entries.
        """
        ids = list(ids)
        if not ids:
            return
        with self._lock, self._conn:
            self._conn.executemany("UPDATE inbox_items SET seen_at=? WHERE id=? AND seen_at IS NULL",
                                   [(_now(), i) for i in ids])

    def mark_module_seen(self, module: str) -> int:
        """Mark all items of one module as seen.

        Args:
            module (str): The module to work with.

        Returns:
            int: How many entries were changed.
        """
        with self._lock, self._conn:
            return self._conn.execute("UPDATE inbox_items SET seen_at=? WHERE module=? AND seen_at IS NULL",
                                      (_now(), module)).rowcount

    def mark_all_seen(self) -> int:
        """Mark everything as seen.

        Returns:
            int: How many entries were changed.
        """
        with self._lock, self._conn:
            cur = self._conn.execute("UPDATE inbox_items SET seen_at=? WHERE seen_at IS NULL AND gone_at IS NULL",
                                     (_now(),))
            return cur.rowcount

    def prune(self, keep_days: int = _KEEP_HELD_DAYS) -> int:
        """Delete finished entries that are old.

        Args:
            keep_days (int): Whether to keep days. Defaults to ``_KEEP_HELD_DAYS``.

        Returns:
            int: How many entries were changed.
        """
        cutoff = (datetime.now(timezone.utc) - timedelta(days=keep_days)).isoformat(timespec="seconds")
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM inbox_items WHERE (module IN (?, ?) AND created < ?) "
                "OR (gone_at IS NOT NULL AND gone_at < ?)",
                (HELD, RAISED, cutoff, cutoff))
            return cur.rowcount

    # -- reading ------------------------------------------------------------

    def unseen(self, limit: int = 50) -> list[dict]:
        """List the unseen items, the most urgent first.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``50``.

        Returns:
            list[dict]: The unseen items.
        """
        with self._lock:
            rows = self._conn.execute(
                """SELECT * FROM inbox_items WHERE seen_at IS NULL AND gone_at IS NULL
                   ORDER BY priority DESC, (due IS NULL), due, created LIMIT ?""", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def unseen_count(self) -> int:
        """Count the unseen items.

        Returns:
            int: How many unseen items.
        """
        with self._lock:
            return self._conn.execute(
                "SELECT COUNT(*) FROM inbox_items WHERE seen_at IS NULL AND gone_at IS NULL").fetchone()[0]


_STORE: Optional[InboxStore] = None
_STORE_LOCK = threading.Lock()


def get_store(db_path: Optional[str | Path] = None) -> InboxStore:
    """The process-wide inbox (created on first use; *db_path* only matters the first time).

    Args:
        db_path (Optional[str | Path]): The file of the database. Optional.

    Returns:
        InboxStore: The process-wide inbox (created on first use; *db_path* only matters the first
            time).
    """
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = InboxStore(db_path)
        return _STORE


def refresh(store: InboxStore, providers: dict[str, Callable[[], Any]]) -> dict[str, str]:
    """Ask every provider for its items and sync them. Returns {module: error} for providers that failed (their
    previous items are kept rather than wiped).

    Args:
        store (InboxStore): Storage backend.
        providers (dict[str, Callable[[], Any]]): Providers to try, in order.

    Returns:
        dict[str, str]: What was collected, with ``str`` keys.
    """
    errors: dict[str, str] = {}
    for module, fn in providers.items():
        try:
            store.sync_module(module, fn() or [])
        except Exception as exc:
            logger.warning("inbox: %s.inbox_items failed", module, exc_info=True)
            errors[module] = type(exc).__name__
    return errors


def format_inbox(items: list[dict], max_items: int = 12) -> str:
    """Write the inbox as a list, the urgent first.

    Args:
        items (list[dict]): Items to work on.
        max_items (int): How many to give at most. Defaults to ``12``.

    Returns:
        str: The formatted inbox.
    """
    if not items:
        return "Your Hestia inbox is clear."
    urgent = sum(1 for i in items if i["priority"] >= 2)
    head = f"{len(items)} thing{'s' if len(items) != 1 else ''} in your Hestia inbox"
    head += f", {urgent} urgent" if urgent else ""
    lines = [head + ":"]
    for it in items[:max_items]:
        source = ("held alert" if it["module"] == HELD
                  else str(it.get("key") or "").split(":", 1)[0] or "alert" if it["module"] == RAISED
                  else it["module"])
        flag = "URGENT " if it["priority"] >= 2 else ""
        detail = f" - {it['detail']}" if it.get("detail") else ""
        lines.append(f"- {flag}[{source}] {it['title']}{detail}")
    if len(items) > max_items:
        lines.append(f'...and {len(items) - max_items} more. Ask "what needs my attention" again for the rest.')
    return "\n".join(lines)
