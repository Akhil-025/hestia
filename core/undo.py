"""
core/undo.py - an undo window for destructive actions, in every module

Before a destructive intent runs (anything the registry marks DESTRUCTIVE: delete notes, forget a fact, remove a
habit, goal, bill, loan, playbook...), the module's local data is snapshotted: every SQLite database it has open and
every JSON state file it keeps. After the action, the snapshot is compared with the new state and only the
difference is kept: the rows that were deleted or changed, and the JSON entries that were removed or changed.

"Undo that" puts back exactly those rows and entries. Anything else written since (a newly logged expense, the
conversation log) is left alone, and a row that has been changed again since the deletion is not overwritten: it is
reported as skipped instead. Entries expire after ``window_minutes`` (default 30); at most ``max_entries`` are kept.

Only local data can be restored. A Google Calendar deletion (Hermes) happens in Google and is not journalled; the
reply says so. Vector-store entries (ChromaDB) are not snapshotted: a module that keeps one can implement
``after_undo(restored)`` to re-index the rows that came back (Mnemosyne does).
"""
from __future__ import annotations

import copy
import json
import logging
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAX_ROWS_PER_TABLE = 200_000          # bigger tables are not snapshotted (logged); undo then reports it
_FTS_SHADOW_SUFFIXES = ("_content", "_data", "_idx", "_docsize", "_config", "_segments", "_segdir", "_stat")
# Actions whose data lives somewhere else, so a local snapshot could never bring it back.
REMOTE_INTENTS = {"delete_events", "hermes_delete_events"}


# ---------------------------------------------------------------------------
# Finding a module's data
# ---------------------------------------------------------------------------

def _db_file(conn: sqlite3.Connection) -> Optional[Path]:
    """Find the file behind a database connection.

    Args:
        conn (sqlite3.Connection): Open database connection.

    Returns:
        Optional[Path]: The file behind a database connection. None when there is nothing to give.
    """
    try:
        for _seq, name, path in conn.execute("PRAGMA database_list"):
            if name == "main" and path:
                return Path(path).resolve()
    except sqlite3.Error:
        return None
    return None


def discover_data_files(obj: Any, max_depth: int = 3) -> tuple[list[Path], list[Path]]:
    """(SQLite database files, JSON state files) that *obj* (a module) uses, found by walking its attributes:
    open ``sqlite3.Connection`` objects and path attributes ending in ``.json`` / ``.db``. A module can override
    this by defining ``undo_paths() -> list[str | Path]``.

    Args:
        obj (Any): The object whose files are looked for.
        max_depth (int): Maximum depth. Defaults to ``3``.

    Returns:
        tuple[list[Path], list[Path]]: (SQLite database files, JSON state files) that *obj* (a
            module) uses, found by walking its attributes: open ``sqlite3.Connection`` objects and
            path attributes ending in ``.json`` / ``.db``.
    """
    custom = getattr(obj, "undo_paths", None)
    if callable(custom):
        paths = [Path(p).resolve() for p in custom()]
        return ([p for p in paths if p.suffix != ".json"], [p for p in paths if p.suffix == ".json"])
    dbs: dict[str, Path] = {}
    jsons: dict[str, Path] = {}
    seen: set[int] = set()
    stack: list[tuple[Any, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        if id(cur) in seen or depth > max_depth:
            continue
        seen.add(id(cur))
        if isinstance(cur, sqlite3.Connection):
            p = _db_file(cur)
            if p and p.is_file():
                dbs[str(p)] = p
            continue
        if isinstance(cur, (str, Path)):
            s = str(cur)
            if s.endswith((".json", ".db", ".sqlite", ".sqlite3")) and len(s) < 1024:
                p = Path(s)
                try:
                    p = p.resolve()
                    if p.is_file():
                        (jsons if p.suffix == ".json" else dbs)[str(p)] = p
                except OSError:
                    pass
            continue
        if isinstance(cur, (int, float, bool, bytes, type(None))) or callable(cur) and not hasattr(cur, "__dict__"):
            continue
        if isinstance(cur, dict):
            children = list(cur.values())
        elif isinstance(cur, (list, tuple, set)):
            children = list(cur)[:50]
        else:
            try:
                children = list(vars(cur).values())
            except TypeError:
                children = []
            for slot in getattr(type(cur), "__slots__", ()) or ():
                try:
                    children.append(getattr(cur, slot))
                except AttributeError:
                    pass
        for child in children:
            if isinstance(child, threading.Thread):
                continue
            stack.append((child, depth + 1))
    # chroma.sqlite3 is a vector store's internals: restoring rows under ChromaDB would corrupt its index.
    db_list = [p for p in dbs.values() if p.name != "chroma.sqlite3" and "chroma" not in p.parent.name.lower()]
    return sorted(db_list), sorted(jsons.values())


# ---------------------------------------------------------------------------
# Snapshots and diffs
# ---------------------------------------------------------------------------

def _tables(conn: sqlite3.Connection) -> list[str]:
    """List the tables whose changes can be undone.

    Args:
        conn (sqlite3.Connection): Open database connection.

    Returns:
        list[str]: The tables whose changes can be undone.
    """
    rows = conn.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
    virtual = {n for n, sql in rows if sql and sql.upper().startswith("CREATE VIRTUAL")}
    out = []
    for name, sql in rows:
        if name in virtual or any(name.startswith(v) and name[len(v):] in _FTS_SHADOW_SUFFIXES for v in virtual):
            continue
        if sql and "WITHOUT ROWID" in sql.upper():
            continue
        out.append(name)
    return out


def snapshot_db(path: Path) -> dict[str, dict]:
    """{table: {"cols": [...], "rows": {rowid: tuple}}} for every ordinary table. Read-only.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        dict[str, dict]: What was collected, with ``str`` keys.
    """
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
    try:
        out: dict[str, dict] = {}
        for t in _tables(conn):
            n = conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            if n > MAX_ROWS_PER_TABLE:
                logger.info("undo: %s.%s has %d rows; not snapshotted", path.name, t, n)
                out[t] = {"skipped": True}
                continue
            cur = conn.execute(f'SELECT rowid, * FROM "{t}"')
            cols = [d[0] for d in cur.description][1:]
            out[t] = {"cols": cols, "rows": {r[0]: tuple(r[1:]) for r in cur}}
        return out
    finally:
        conn.close()


def diff_db(before: dict, after: dict, include_added: bool = False) -> dict[str, dict]:
    """Per table: rows that disappeared ("deleted": {rowid: row}) and rows that changed ("changed": {rowid:
    [old, new]}). Rows that were added are only recorded ("added": {rowid: row}) when *include_added* is set:
    an ordinary undo puts things back and does not delete, but undoing a whole plan also removes what it created.

    Args:
        before (dict): Snapshot taken before the action.
        after (dict): Snapshot taken after the action.
        include_added (bool): If True, also record rows the action added. Defaults to ``False``.

    Returns:
        dict[str, dict]: The changes per table.
    """
    out: dict[str, dict] = {}
    for t, b in before.items():
        if b.get("skipped"):
            continue
        a = after.get(t)
        if a is None or a.get("skipped"):
            continue
        deleted = {rid: row for rid, row in b["rows"].items() if rid not in a["rows"]}
        changed = {rid: [row, a["rows"][rid]] for rid, row in b["rows"].items()
                   if rid in a["rows"] and a["rows"][rid] != row}
        added = {rid: row for rid, row in a["rows"].items() if rid not in b["rows"]} if include_added else {}
        if deleted or changed or added:
            out[t] = {"cols": b["cols"], "deleted": deleted, "changed": changed}
            if added:
                out[t]["added"] = added
    return out


_MISSING = object()


def diff_json(before: Any, after: Any, path: tuple = ()) -> list[tuple[tuple, Any, Any]]:
    """[(key path, old value, new value)] for keys removed (new = _MISSING) or values changed, recursing into
    dicts so that removing one habit is one entry, not "the whole file changed".

    Args:
        before (Any): The data before the change.
        after (Any): The data after the change.
        path (tuple): Filesystem path to work on. Defaults to ``()``.

    Returns:
        list[tuple[tuple, Any, Any]]: The entries, each a ``tuple``.
    """
    out: list[tuple[tuple, Any, Any]] = []
    if isinstance(before, dict) and isinstance(after, dict):
        for k, v in before.items():
            if k not in after:
                out.append((path + (k,), v, _MISSING))
            elif after[k] != v:
                out.extend(diff_json(v, after[k], path + (k,)))
        return out
    if before != after:
        out.append((path, before, after))
    return out


def _get(obj: Any, path: tuple) -> Any:
    """Read a value deep inside nested data.

    Args:
        obj (Any): The object to look into.
        path (tuple): Filesystem path to work on.

    Returns:
        Any: A value deep inside nested data.
    """
    for k in path:
        if not isinstance(obj, dict) or k not in obj:
            return _MISSING
        obj = obj[k]
    return obj


def _set(obj: Any, path: tuple, value: Any) -> bool:
    """Set a value deep inside nested data.

    Args:
        obj (Any): The object to look into.
        path (tuple): Filesystem path to work on.
        value (Any): The value to work on.

    Returns:
        bool: True if that was done, otherwise False.
    """
    for k in path[:-1]:
        if not isinstance(obj, dict):
            return False
        obj = obj.setdefault(k, {})
    if not isinstance(obj, dict):
        return False
    obj[path[-1]] = value
    return True


# ---------------------------------------------------------------------------
# The journal
# ---------------------------------------------------------------------------

@dataclass
class UndoEntry:
    """Undo entry record."""
    id: str
    module: str
    intent: str
    label: str
    created: float
    db_changes: dict[str, dict] = field(default_factory=dict)     # db path -> diff_db result
    json_changes: dict[str, list] = field(default_factory=dict)   # json path -> diff_json result
    undone: bool = False
    group: Optional[str] = None       # plan id: every step of one plan is undone together

    @property
    def empty(self) -> bool:
        """Whether the action changed nothing.

        Returns:
            bool: True if the action changed nothing, otherwise False.
        """
        return not self.db_changes and not self.json_changes

    def summary(self) -> str:
        """Say what an undo would bring back.

        Returns:
            str: The finished text.
        """
        rows = sum(len(t["deleted"]) + len(t["changed"]) + len(t.get("added", {}))
                   for d in self.db_changes.values() for t in d.values())
        keys = sum(len(v) for v in self.json_changes.values())
        n = rows + keys
        return f"{self.label} ({n} item{'s' if n != 1 else ''})"


@dataclass
class _Pending:
    """Pending record."""
    module: str
    intent: str
    label: str
    dbs: dict[str, dict]
    jsons: dict[str, Any]
    obj: Any
    group: Optional[str] = None
    track_added: bool = False


class UndoJournal:
    """Undo journal."""
    def __init__(self, window_minutes: float = 30, max_entries: int = 20, enabled: bool = True,
                 clock: Callable[[], float] = time.time) -> None:
        """Initialise the ``UndoJournal``.

        Args:
            window_minutes (float): How many minutes a change can be undone. Defaults to ``30``.
            max_entries (int): Maximum entries. Defaults to ``20``.
            enabled (bool): Whether this is switched on. Defaults to ``True``.
            clock (Callable[[], float]): Clock function returning the current time. Defaults to ``time.time``.
        """
        self.window = max(1.0, float(window_minutes)) * 60
        self.max_entries = max(1, int(max_entries))
        self.enabled = bool(enabled)
        self._clock = clock
        self._entries: list[UndoEntry] = []
        self._lock = threading.Lock()

    def configure(self, window_minutes: Optional[float] = None, max_entries: Optional[int] = None,
                  enabled: Optional[bool] = None) -> None:
        """Set how long and how many actions can be undone.

        Args:
            window_minutes (Optional[float]): How many minutes a change can be undone. Optional.
            max_entries (Optional[int]): Maximum entries. Optional.
            enabled (Optional[bool]): Whether undoing is on; None leaves it as it is.
        """
        if window_minutes is not None:
            self.window = max(1.0, float(window_minutes)) * 60
        if max_entries is not None:
            self.max_entries = max(1, int(max_entries))
        if enabled is not None:
            self.enabled = bool(enabled)

    # -- recording ----------------------------------------------------------

    def begin(self, module_name: str, module: Any, intent: str, label: str = "",
              group: Optional[str] = None, track_added: bool = False) -> Optional[_Pending]:
        """Snapshot *module*'s data before a destructive call. Never raises; None means nothing to journal.

        Args:
            module_name (str): The name of the module.
            module (Any): The module object whose databases and JSON files are snapshotted.
            intent (str): Intent name.
            label (str): Label text. Defaults to ``''``.
            group (Optional[str]): Undo group (a plan id); entries of one group are undone together. Optional.
            track_added (bool): If True, rows the action adds are removed again on undo. Defaults to ``False``.

        Returns:
            Optional[_Pending]: The state before the change. None when there is nothing to give.
        """
        if not self.enabled or intent in REMOTE_INTENTS:
            return None
        try:
            dbs, jsons = discover_data_files(module)
            snap_db = {}
            for p in dbs:
                try:
                    snap_db[str(p)] = snapshot_db(p)
                except sqlite3.Error:
                    logger.debug("undo: could not snapshot %s", p, exc_info=True)
            snap_json = {}
            for p in jsons:
                try:
                    snap_json[str(p)] = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    logger.debug("undo: could not read %s", p, exc_info=True)
            if not snap_db and not snap_json:
                return None
            return _Pending(module_name, intent, label or intent.replace("_", " "), snap_db, snap_json, module,
                            group=group, track_added=track_added)
        except Exception:
            logger.debug("undo: snapshot failed for %s.%s", module_name, intent, exc_info=True)
            return None

    def commit(self, pending: Optional[_Pending]) -> Optional[UndoEntry]:
        """Compare with the state after the call and keep the difference. Never raises.

        Args:
            pending (Optional[_Pending]): The state before the change.

        Returns:
            Optional[UndoEntry]: The comparison. None when there is nothing to give.
        """
        if pending is None:
            return None
        try:
            entry = UndoEntry(uuid.uuid4().hex[:10], pending.module, pending.intent, pending.label, self._clock(),
                              group=pending.group)
            for p, before in pending.dbs.items():
                try:
                    d = diff_db(before, snapshot_db(Path(p)), include_added=pending.track_added)
                except sqlite3.Error:
                    continue
                if d:
                    entry.db_changes[p] = d
            for p, before in pending.jsons.items():
                try:
                    after = json.loads(Path(p).read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                d = diff_json(before, after)
                if d:
                    entry.json_changes[p] = d
            if entry.empty:
                return None
            entry._module_obj = pending.obj  # type: ignore[attr-defined]
            with self._lock:
                self._entries.append(entry)
                self._entries = self._entries[-self.max_entries:]
            logger.info("undo: journalled %s.%s: %s", entry.module, entry.intent, entry.summary())
            return entry
        except Exception:
            logger.debug("undo: commit failed", exc_info=True)
            return None

    # -- reading ------------------------------------------------------------

    def available(self) -> list[UndoEntry]:
        """The actions that can still be undone, the latest first.

        Returns:
            list[UndoEntry]: The actions that can still be undone, the latest first.
        """
        now = self._clock()
        with self._lock:
            return [e for e in reversed(self._entries) if not e.undone and now - e.created <= self.window]

    # -- undoing ------------------------------------------------------------

    def undo_last(self, module: Optional[str] = None) -> dict:
        """Undo the newest undoable entry (of *module*, if given). Returns {"ok", "text", "restored", "skipped"}.

        Args:
            module (Optional[str]): The name of the module. Optional.

        Returns:
            dict: A dictionary with the details.
        """
        entries = [e for e in self.available() if module is None or e.module == module]
        if not entries:
            minutes = round(self.window / 60)
            return {"ok": False, "restored": 0, "skipped": 0,
                    "text": f"There's nothing to undo from the last {minutes} minutes."}
        return self.undo(entries[0])

    def undo(self, entry: UndoEntry) -> dict:
        """Undo a change, except where something was changed again since.

        Args:
            entry (UndoEntry): The change to undo.

        Returns:
            dict: A dictionary with ``ok``, ``text``, ``restored``, ``skipped`` and ``module``.
        """
        restored = skipped = 0
        notes: list[str] = []
        restored_rows: dict[str, list[dict]] = {}
        for p, tables in entry.db_changes.items():
            try:
                conn = sqlite3.connect(p, timeout=10)
            except sqlite3.Error as exc:
                notes.append(f"{Path(p).name} could not be opened ({exc})")
                continue
            try:
                with conn:
                    for t, d in tables.items():
                        cols = d["cols"]
                        qcols = ", ".join(f'"{c}"' for c in cols)
                        for rid, row in d["deleted"].items():
                            rid = int(rid)
                            if conn.execute(f'SELECT 1 FROM "{t}" WHERE rowid=?', (rid,)).fetchone():
                                skipped += 1      # something else took that row id since; never overwrite it
                                continue
                            try:
                                conn.execute(f'INSERT INTO "{t}" (rowid, {qcols}) VALUES (?, {", ".join("?" * len(cols))})',
                                             (rid, *row))
                                restored += 1
                                restored_rows.setdefault(t, []).append(dict(zip(cols, row)))
                            except sqlite3.IntegrityError:
                                skipped += 1      # e.g. a unique key re-created since
                        for rid, row in d.get("added", {}).items():
                            rid = int(rid)
                            cur = conn.execute(f'SELECT {qcols} FROM "{t}" WHERE rowid=?', (rid,)).fetchone()
                            if cur is None:
                                continue          # already gone
                            if tuple(cur) != tuple(row):
                                skipped += 1      # edited since it was created: keep it
                                continue
                            conn.execute(f'DELETE FROM "{t}" WHERE rowid=?', (rid,))
                            restored += 1
                        for rid, (old, new) in d["changed"].items():
                            rid = int(rid)
                            cur = conn.execute(f'SELECT {qcols} FROM "{t}" WHERE rowid=?', (rid,)).fetchone()
                            if cur is None or tuple(cur) != tuple(new):
                                skipped += 1      # changed again since: keep the newer version
                                continue
                            sets = ", ".join(f'"{c}"=?' for c in cols)
                            conn.execute(f'UPDATE "{t}" SET {sets} WHERE rowid=?', (*old, rid))
                            restored += 1
            except sqlite3.Error as exc:
                notes.append(f"{Path(p).name}: {exc}")
            finally:
                conn.close()
        for p, changes in entry.json_changes.items():
            try:
                current = json.loads(Path(p).read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                notes.append(f"{Path(p).name} could not be read ({exc})")
                continue
            for keypath, old, new in changes:
                keypath = tuple(keypath)
                now_val = _get(current, keypath)
                expected = _MISSING if new is _MISSING else new
                if now_val is not expected and now_val != expected:
                    skipped += 1
                    continue
                if _set(current, keypath, copy.deepcopy(old)):
                    restored += 1
            tmp = Path(p).with_suffix(".undo.tmp")
            tmp.write_text(json.dumps(current, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(p)
        entry.undone = True
        hook = getattr(getattr(entry, "_module_obj", None), "after_undo", None)
        if callable(hook) and restored_rows:
            try:
                hook(restored_rows)
            except Exception:
                logger.warning("undo: %s.after_undo failed", entry.module, exc_info=True)
        if restored == 0:
            text = f"I couldn't undo {entry.label}: everything it touched has changed since."
        else:
            text = f"Undone: {entry.label}. Restored {restored} item{'s' if restored != 1 else ''}"
            text += f"; left {skipped} that changed again since." if skipped else "."
        if notes:
            text += " " + "; ".join(notes)
        return {"ok": restored > 0, "text": text, "restored": restored, "skipped": skipped, "module": entry.module}

    def undo_group(self, group: str) -> dict:
        """Undo every entry of one group (a plan), newest first.

        Args:
            group (str): The group id.

        Returns:
            dict: ``ok``, ``text``, ``restored``, ``skipped`` and ``steps`` (entries undone).
        """
        entries = [e for e in self.available() if e.group == group]
        if not entries:
            return {"ok": False, "restored": 0, "skipped": 0, "steps": 0,
                    "text": "There's nothing from that plan left to undo."}
        restored = skipped = 0
        for e in entries:
            r = self.undo(e)
            restored += r.get("restored", 0)
            skipped += r.get("skipped", 0)
        text = (f"Undid the plan's {len(entries)} step{'s' if len(entries) != 1 else ''}: restored or removed "
                f"{restored} item{'s' if restored != 1 else ''}")
        text += f"; left {skipped} that changed again since." if skipped else "."
        return {"ok": restored > 0, "text": text, "restored": restored, "skipped": skipped, "steps": len(entries)}


UNDO = UndoJournal()

