"""
core/data_inventory.py - "what does Hestia know about me?"

A read-only map of every piece of personal data Hestia keeps on disk, grouped by the module that owns it:
each SQLite database with its tables, how many rows each holds and the date range they cover, plus vector
stores (ChromaDB) and other stored files by size. It reports counts and dates only, never contents, so the
report itself is safe to show on screen or paste into an issue.

    python -m core.data_inventory            # human-readable report
    python -m core.data_inventory --json     # machine-readable

Spoken through the ``hestia_data_inventory`` intent ("what do you know about me", "what data do you keep").
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from core.db_backup import is_sqlite

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Columns that usually hold when a row was written, best guess first.
_DATE_COLUMNS = ("created_at", "timestamp", "date", "ts", "logged_at", "added_at", "updated_at", "time", "day")
# Folders under data/ that are Hestia's own housekeeping, not things it knows about you.
_HOUSEKEEPING = {"backups", "exports", "ipc", "cache", "__pycache__"}
# Database file stems that belong to a module even though they sit directly in data/.
_STEM_OWNERS = {"hestia": "mnemosyne (core memory)", "events": "core", "quiz": "mnemosyne"}


@dataclass
class TableInfo:
    """Table info record."""
    name: str
    rows: int
    first: Optional[str] = None
    last: Optional[str] = None


@dataclass
class StoreInfo:
    """Store info record."""
    module: str
    path: str                 # relative to the project root
    kind: str                 # "database", "vector store" or "files"
    size_bytes: int
    tables: list[TableInfo] = field(default_factory=list)
    files: int = 0
    error: Optional[str] = None

    @property
    def rows(self) -> int:
        """The rows of all tables of this store.

        Returns:
            int: The rows of all tables of this store.
        """
        return sum(t.rows for t in self.tables)


def _owner(rel_parts: tuple[str, ...]) -> str:
    """The module a path under data/ belongs to: its first folder, or the database's name for files in data/.

    Args:
        rel_parts (tuple[str, ...]): The folders in which the file lies.

    Returns:
        str: The module a path under data/ belongs to: its first folder, or the database's name for
            files in data/.
    """
    if len(rel_parts) > 1:
        return rel_parts[0]
    stem = Path(rel_parts[0]).stem
    return _STEM_OWNERS.get(stem, stem)


def _size(path: Path) -> int:
    """Add up the size of a file or a folder.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        int: The size of a file or a folder.
    """
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            continue
    return total


def _date_range(conn: sqlite3.Connection, table: str) -> tuple[Optional[str], Optional[str]]:
    """Find the oldest and the newest date in a table.

    Args:
        conn (sqlite3.Connection): Open database connection.
        table (str): The name of the table.

    Returns:
        tuple[Optional[str], Optional[str]]: The oldest and the newest date in a table.
    """
    cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{table}")')]
    for want in _DATE_COLUMNS:
        if want in cols:
            row = conn.execute(f'SELECT MIN("{want}"), MAX("{want}") FROM "{table}" WHERE "{want}" IS NOT NULL').fetchone()
            if row and row[0] is not None:
                return str(row[0])[:19], str(row[1])[:19]
    return None, None


def inspect_database(path: Path) -> list[TableInfo]:
    """Every user table with its row count and, where a date-like column exists, the dates it covers. Read-only.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        list[TableInfo]: Every user table with its row count and, where a date-like column exists,
            the dates it covers.
    """
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
    try:
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        out = []
        for n in names:
            try:
                rows = conn.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0]
                first, last = _date_range(conn, n) if rows else (None, None)
            except sqlite3.Error:
                logger.debug("could not inspect table %s in %s", n, path, exc_info=True)
                continue
            out.append(TableInfo(n, int(rows), first, last))
        return out
    finally:
        conn.close()


def collect(root: Optional[Path] = None, extra: Iterable[Path] = ()) -> list[StoreInfo]:
    """Everything under ``<root>/data`` (and any *extra* paths), largest owners first. Never raises for one bad file.

    Args:
        root (Optional[Path]): Root directory to start from. Optional.
        extra (Iterable[Path]): More files to look at. Defaults to ``()``.

    Returns:
        list[StoreInfo]: What was collected.
    """
    root = Path(root) if root else PROJECT_ROOT
    data = root / "data"
    stores: list[StoreInfo] = []
    if not data.is_dir():
        return stores
    vector_dirs: set[Path] = set()
    for chroma in data.rglob("chroma.sqlite3"):
        vector_dirs.add(chroma.parent)
    seen: set[Path] = set()

    def rel(p: Path) -> str:
        """Write a path relative to Hestia's folder.

        Args:
            p (Path): The file.

        Returns:
            str: A path relative to Hestia's folder.
        """
        try:
            return str(p.relative_to(root))
        except ValueError:
            return str(p)

    for vdir in sorted(vector_dirs):
        parts = vdir.relative_to(data).parts
        if parts and parts[0] in _HOUSEKEEPING:
            continue
        info = StoreInfo(_owner(parts or ("data",)), rel(vdir), "vector store", _size(vdir),
                         files=sum(1 for p in vdir.rglob("*") if p.is_file()))
        try:
            # The collection sizes, from Chroma's own metadata table; read-only and without loading chromadb.
            info.tables = [t for t in inspect_database(vdir / "chroma.sqlite3") if t.name in ("embeddings", "collections")]
        except sqlite3.Error as exc:
            info.error = str(exc)
        stores.append(info)
        seen.update(p.resolve() for p in vdir.rglob("*"))

    candidates = list(data.rglob("*")) + [Path(p) for p in extra]
    loose: dict[str, StoreInfo] = {}
    for p in sorted(candidates):
        try:
            if not p.is_file() or p.resolve() in seen:
                continue
            parts = p.relative_to(data).parts if data in p.parents else (p.name,)
        except (OSError, ValueError):
            continue
        if parts[0] in _HOUSEKEEPING or p.suffix in (".db-wal", ".db-shm") or p.name.endswith(("-wal", "-shm", "-journal")):
            continue
        owner = _owner(parts)
        if is_sqlite(p):
            info = StoreInfo(owner, rel(p), "database", p.stat().st_size)
            try:
                info.tables = inspect_database(p)
            except sqlite3.Error as exc:
                info.error = f"could not be read ({exc})"
            stores.append(info)
        else:
            bucket = loose.setdefault(owner, StoreInfo(owner, rel(data / parts[0]) if len(parts) > 1 else rel(p),
                                                       "files", 0))
            bucket.size_bytes += p.stat().st_size
            bucket.files += 1
    stores.extend(loose.values())
    by_owner: dict[str, int] = {}
    for s in stores:
        by_owner[s.module] = by_owner.get(s.module, 0) + s.size_bytes
    stores.sort(key=lambda s: (-by_owner[s.module], s.module, s.kind != "database", s.path))
    return stores


def _human(n: int) -> str:
    """Write a size as B, KB, MB or GB.

    Args:
        n (int): The size in bytes.

    Returns:
        str: The size, such as ``1.5 MB``.
    """
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def by_module(stores: list[StoreInfo]) -> dict[str, dict]:
    """Add up stores, rows and sizes for each module.

    Args:
        stores (list[StoreInfo]): The stores of data.

    Returns:
        dict[str, dict]: What was collected, with ``str`` keys.
    """
    out: dict[str, dict] = {}
    for s in stores:
        m = out.setdefault(s.module, {"rows": 0, "size_bytes": 0, "stores": 0, "first": None, "last": None})
        m["rows"] += s.rows
        m["size_bytes"] += s.size_bytes
        m["stores"] += 1
        for t in s.tables:
            if t.first and (m["first"] is None or t.first < m["first"]):
                m["first"] = t.first
            if t.last and (m["last"] is None or t.last > m["last"]):
                m["last"] = t.last
    return out


def spoken_summary(stores: list[StoreInfo], top: int = 5) -> str:
    """Say in a few sentences how much is stored and where the most is.

    Args:
        stores (list[StoreInfo]): The stores of data.
        top (int): How many to name. Defaults to ``5``.

    Returns:
        str: The finished text.
    """
    if not stores:
        return "I don't have any stored data yet."
    mods = by_module(stores)
    total_rows = sum(m["rows"] for m in mods.values())
    total_size = sum(m["size_bytes"] for m in mods.values())
    ranked = sorted(mods.items(), key=lambda kv: -kv[1]["rows"])
    parts = [f"{name} {m['rows']:,} records" for name, m in ranked[:top] if m["rows"]]
    since = min((m["first"] for m in mods.values() if m["first"]), default=None)
    text = (f"I keep {total_rows:,} records across {len(mods)} modules, {_human(total_size)} on disk, all on this "
            f"computer.")
    if parts:
        text += " Most of it: " + ", ".join(parts) + "."
    if since:
        text += f" The oldest entry is from {since[:10]}."
    text += " Run python -m core.data_inventory for the full table-by-table list."
    return text


def format_report(stores: list[StoreInfo]) -> str:
    """Write which data are stored, by module.

    Args:
        stores (list[StoreInfo]): The stores of data.

    Returns:
        str: The formatted report.
    """
    if not stores:
        return "No data stored yet (nothing under data/)."
    lines = ["What Hestia keeps on this computer (counts and dates only, never contents)", ""]
    current = None
    for s in stores:
        if s.module != current:
            current = s.module
            lines.append(f"== {current}")
        head = f"  {s.path}  [{s.kind}, {_human(s.size_bytes)}"
        head += f", {s.files} files]" if s.kind != "database" else "]"
        lines.append(head + (f"  ERROR: {s.error}" if s.error else ""))
        for t in s.tables:
            span = f"  {t.first[:10]} .. {t.last[:10]}" if t.first and t.last else ""
            lines.append(f"      {t.name:<32} {t.rows:>9,} rows{span}")
    mods = by_module(stores)
    lines += ["", f"Total: {sum(m['rows'] for m in mods.values()):,} rows, "
                  f"{_human(sum(m['size_bytes'] for m in mods.values()))} in {len(stores)} stores."]
    return "\n".join(lines)


def to_json(stores: list[StoreInfo]) -> dict:
    """Write it as JSON.

    Args:
        stores (list[StoreInfo]): The stores of data.

    Returns:
        dict: The JSON text.
    """
    return {"stores": [dict(asdict(s), rows=s.rows) for s in stores], "modules": by_module(stores)}


def main(argv: Optional[list[str]] = None) -> int:
    """List what Hestia stores, from the command line.

    Args:
        argv (Optional[list[str]]): Command-line arguments (defaults to ``sys.argv``).

    Returns:
        int: What Hestia stores.
    """
    ap = argparse.ArgumentParser(description="List what Hestia stores about you, by module (counts and dates only).")
    ap.add_argument("--root", type=Path, default=None, help="project folder (default: this checkout)")
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = ap.parse_args(argv)
    stores = collect(args.root)
    print(json.dumps(to_json(stores), indent=2) if args.json else format_report(stores))
    return 0


if __name__ == "__main__":
    sys.exit(main())
