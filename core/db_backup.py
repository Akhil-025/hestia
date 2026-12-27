"""
core/db_backup.py  (step 10: nightly SQLite backups with a restore test)

Hestia is local-first, so the SQLite files under data/ are the only copy of your expenses, goals, bills, memories and
habits. This takes a verified snapshot of each of them once a day and proves that a restore works.

Safety properties (each is tested in tests/test_db_backup.py):

* Snapshots use SQLite's online-backup API, so they are consistent even while Hestia is writing. The source is only read.
* A snapshot is written to ``*.partial``, integrity-checked, and only then renamed into place; a bad copy is deleted.
* A busy/locked database is reported as "retry", and the day is not marked done, so the next heartbeat tick tries again.
* Old snapshots are pruned only after a successful snapshot of that database. Retention is tiered: the newest ``keep``
  snapshots, plus the newest one of each of the last ``keep_weekly`` weeks and ``keep_monthly`` months, so a mistake
  noticed weeks later can still be undone without keeping every day forever.
* With ``mirror_dir`` (best: another disk or a synced folder), each verified snapshot is also copied there, verified
  again and pruned by the same rules. A failed mirror never fails the backup itself, but it is reported.
* Free disk space is checked first.
* A restore verifies the backup first, keeps a safety copy of the file it replaces, and removes stale -wal/-shm files.
* ``selftest`` backs up and restores every database into a temporary folder and compares them table by table, without
  touching the real files or the real backup folder.

Command line (stop Hestia before a restore):

    python -m core.db_backup run
    python -m core.db_backup list
    python -m core.db_backup verify data/backups/<db>/<file>.db.bak
    python -m core.db_backup selftest
    python -m core.db_backup restore <backup> <target.db> --yes
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUFFIX = ".db.bak"            # deliberately not "*.db", so backups are never discovered as databases themselves
PARTIAL = ".partial"
_SQLITE_MAGIC = b"SQLite format 3\x00"
_STAMP = "%Y%m%d-%H%M%S"
_NAME_RE = re.compile(r"^(?P<key>.+)-(?P<stamp>\d{8}-\d{6})(?:-(?P<n>\d+))?" + re.escape(SUFFIX) + "$")
_RETRY_WORDS = ("locked", "busy")
DISK_HEADROOM = 1.2           # need this many times the database size free, plus DISK_MARGIN
DISK_MARGIN = 1 * 1024 * 1024


class BackupError(RuntimeError):
    """A restore or verify that must not go ahead."""


# ---------------------------------------------------------------------------
# Low-level helpers (module level so tests can patch them)
# ---------------------------------------------------------------------------

def is_sqlite(path: Path) -> bool:
    """Return whether sqlite.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        bool: True if sqlite, otherwise False.
    """
    try:
        with open(path, "rb") as fh:
            return fh.read(16) == _SQLITE_MAGIC
    except OSError:
        return False


def snapshot(source: Path, dest: Path, timeout: float = 30.0) -> None:
    """Consistent copy of *source* into *dest* with the SQLite online-backup API. Reads the source only.

    Args:
        source (Path): The file to copy.
        dest (Path): Where the copy goes.
        timeout (float): Timeout in seconds. Defaults to ``30.0``.
    """
    src = sqlite3.connect(f"file:{source}?mode=ro", uri=True, timeout=timeout)
    try:
        dst = sqlite3.connect(str(dest))
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()


def integrity(path: Path) -> tuple[bool, str]:
    """(ok, detail) from PRAGMA integrity_check, read-only. Never raises.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        tuple[bool, str]: (ok, detail) from PRAGMA integrity_check, read-only.
    """
    if not Path(path).is_file():
        return False, "file does not exist"
    if not is_sqlite(Path(path)):
        return False, "not a SQLite file"
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
        try:
            rows = conn.execute("PRAGMA integrity_check").fetchall()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return False, f"cannot be read ({exc})"
    msgs = [str(r[0]) for r in rows]
    if msgs == ["ok"]:
        return True, "ok"
    return False, "; ".join(msgs[:3])


def table_counts(path: Path) -> dict[str, int]:
    """Row count of every user table, read-only.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        dict[str, int]: Row count of every user table, read-only.
    """
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
    try:
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        return {n: conn.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0] for n in names}
    finally:
        conn.close()


def _unique(path: Path) -> Path:
    """*path*, or the same name with -1, -2 ... before the suffix if it is taken.

    Args:
        path (Path): Where the file is.

    Returns:
        Path: The ``Path``.
    """
    if not path.exists():
        return path
    name = path.name
    stem = name[: -len(SUFFIX)] if name.endswith(SUFFIX) else path.stem
    suffix = SUFFIX if name.endswith(SUFFIX) else path.suffix
    k = 1
    while True:
        cand = path.with_name(f"{stem}-{k}{suffix}")
        if not cand.exists():
            return cand
        k += 1


def _remove_sidecars(db: Path) -> None:
    """Delete the helper files that SQLite leaves next to a database.

    Args:
        db (Path): Database handle.
    """
    for ext in ("-wal", "-shm", "-journal"):
        side = Path(str(db) + ext)
        try:
            side.unlink()
        except FileNotFoundError:
            pass


def _free_space(target_dir: Path) -> int:
    """Read the free space on the disk that holds a folder.

    Args:
        target_dir (Path): Path of the target folder.

    Returns:
        int: The free space on the disk that holds a folder.
    """
    p = Path(target_dir)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free


def restore_backup(backup: Path, target: Path, now: Optional[datetime] = None) -> Optional[Path]:
    """Replace *target* with *backup*. Returns the safety copy of the old target (None if there was no old target).

    The backup is integrity-checked first; a bad or missing backup raises BackupError and nothing is changed.
    STOP HESTIA FIRST: a running module holding the database open would keep using the old file.

    Args:
        backup (Path): Replace *target* with *backup*.
        target (Path): Replace *target* with *backup*.
        now (Optional[datetime]): Current time (injectable for tests). Optional.

    Returns:
        Optional[Path]: The safety copy of the old target.

    Raises:
        BackupError: If ``not ok``.
    """
    backup, target = Path(backup), Path(target)
    if not backup.is_file():
        raise BackupError(f"backup {backup} does not exist")
    ok, detail = integrity(backup)
    if not ok:
        raise BackupError(f"refusing to restore {backup.name}: it failed its integrity check ({detail})")
    target.parent.mkdir(parents=True, exist_ok=True)
    safety: Optional[Path] = None
    if target.exists():
        stamp = (now or datetime.now()).strftime(_STAMP)
        safety = Path(str(target) + f".before-restore-{stamp}")
        k = 1
        while safety.exists():
            safety = Path(str(target) + f".before-restore-{stamp}-{k}")
            k += 1
        if is_sqlite(target):
            try:
                snapshot(target, safety)                     # consistent, includes anything still in the WAL
            except sqlite3.Error:
                shutil.copy2(target, safety)
        else:
            shutil.copy2(target, safety)
    tmp = Path(str(target) + ".restoring")
    try:
        shutil.copy2(backup, tmp)
        ok, detail = integrity(tmp)
        if not ok:
            raise BackupError(f"the copied backup failed its integrity check ({detail}); nothing was changed")
        _remove_sidecars(target)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()
    logger.info("db_backup: restored %s from %s (safety copy: %s)", target, backup, safety)
    return safety


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class BackupResult:
    """Backup result record."""
    source: str
    backup: Optional[Path]
    ok: bool
    detail: str
    size: int = 0
    retry: bool = False


@dataclass
class BackupReport:
    """Backup report record."""
    results: list[BackupResult] = field(default_factory=list)
    pruned: list[Path] = field(default_factory=list)
    mirror_errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Whether every database was backed up.

        Returns:
            bool: True if every database was backed up, otherwise False.
        """
        return all(r.ok for r in self.results)

    @property
    def needs_retry(self) -> bool:
        """Whether a database was locked and should be tried again soon.

        Returns:
            bool: True if a database was locked and should be tried again soon, otherwise False.
        """
        return any(r.retry for r in self.results)

    def summary(self) -> str:
        """Say in a sentence how the backup went.

        Returns:
            str: The finished text.
        """
        if not self.results:
            return "No databases to back up."
        good = sum(r.ok for r in self.results)
        text = f"{good} of {len(self.results)} databases backed up and verified."
        bad = [f"{os.path.basename(r.source)}: {r.detail}" for r in self.results if not r.ok]
        if bad:
            text += " Failed: " + "; ".join(bad) + "."
        if self.mirror_errors:
            text += " Mirror copy failed: " + "; ".join(self.mirror_errors) + "."
        return text


# ---------------------------------------------------------------------------
# The service
# ---------------------------------------------------------------------------

class DBBackup:
    """DB backup."""
    def __init__(self, root: Optional[Path] = None, *, backup_dir: Optional[Path] = None, keep: int = 7,
                 paths: Optional[Iterable[str | Path]] = None, start_hour: int = 2,
                 state_path: Optional[Path] = None, keep_weekly: int = 0, keep_monthly: int = 0,
                 mirror_dir: Optional[Path] = None) -> None:
        """Initialise the ``DBBackup``.

        Args:
            root (Optional[Path]): Root directory to start from. Optional.
            backup_dir (Optional[Path]): Path of the backup folder. Optional.
            keep (int): Whether to keep. Defaults to ``7``.
            paths (Optional[Iterable[str | Path]]): The files. Optional.
            start_hour (int): The hour from which copies are made. Defaults to ``2``.
            state_path (Optional[Path]): The file that remembers the last run. Optional.
            keep_weekly (int): Whether to keep weekly. Defaults to ``0``.
            keep_monthly (int): Whether to keep monthly. Defaults to ``0``.
            mirror_dir (Optional[Path]): Path of the mirror folder. Optional.
        """
        self.root = Path(root) if root else PROJECT_ROOT
        self.data_dir = self.root / "data"
        self.backup_dir = Path(backup_dir) if backup_dir else self.data_dir / "backups"
        self.keep = max(1, int(keep))
        self.keep_weekly = max(0, int(keep_weekly))
        self.keep_monthly = max(0, int(keep_monthly))
        self.mirror_dir = Path(mirror_dir) if mirror_dir else None
        self.start_hour = min(23, max(0, int(start_hour)))
        self._extra = [Path(p) for p in (paths or [])]
        self.state_path = Path(state_path) if state_path else self.backup_dir / "backup_state.json"

    # ------------------------------------------------------------ discovery

    def databases(self) -> list[Path]:
        """Find every SQLite database of Hestia, except the backups themselves.

        Returns:
            list[Path]: Every SQLite database of Hestia.
        """
        found: dict[str, Path] = {}
        bdir = self.backup_dir.resolve()
        if self.data_dir.is_dir():
            for p in self.data_dir.rglob("*.db"):
                rp = p.resolve()
                if p.is_file() and bdir not in rp.parents:
                    found[str(rp)] = rp
        for p in self._extra:
            if p.is_file():
                found[str(p.resolve())] = p.resolve()
        return sorted(found.values())

    def key_for(self, db: Path) -> str:
        """Name the backup folder of a database after its place below ``data``.

        Args:
            db (Path): Database handle.

        Returns:
            str: The backup folder of a database after its place below ``data``.
        """
        db = Path(db).resolve()
        try:
            rel = db.relative_to(self.data_dir.resolve())
            parts = list(rel.parts)
        except ValueError:
            parts = ["external", db.name]
        parts[-1] = parts[-1][:-3] if parts[-1].endswith(".db") else parts[-1]
        return "__".join(re.sub(r"[^A-Za-z0-9._-]+", "_", x) for x in parts)

    def backups_for(self, key: str, base: Optional[Path] = None) -> list[Path]:
        """List the backups of a database, the oldest first.

        Args:
            key (str): Lookup key.
            base (Optional[Path]): The file whose copies are wanted. Optional.

        Returns:
            list[Path]: The backups of a database.
        """
        folder = (base or self.backup_dir) / key
        if not folder.is_dir():
            return []
        rows = []
        for p in folder.glob("*" + SUFFIX):
            m = _NAME_RE.match(p.name)
            if m and m.group("key") == key:
                rows.append(((m.group("stamp"), int(m.group("n") or 0)), p))
        return [p for _, p in sorted(rows)]

    # ------------------------------------------------------------ state

    def _load_state(self) -> dict:
        """Read when the last backup ran and how it went.

        Returns:
            dict: When the last backup ran and how it went.
        """
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_state(self, state: dict) -> None:
        """Save when the last backup ran, without ever leaving half a file.

        Args:
            state (dict): Current state.
        """
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except OSError:
            logger.warning("db_backup: couldn't save the state file.", exc_info=True)

    def last_run(self) -> Optional[date]:
        """Date of the last run that completed (no database left to retry).

        Returns:
            Optional[date]: Date of the last run that completed (no database left to retry). None if
                ``(TypeError, ValueError)`` is caught.
        """
        raw = self._load_state().get("last_complete_run")
        try:
            return date.fromisoformat(raw) if raw else None
        except (TypeError, ValueError):
            return None

    def due(self, now: datetime) -> bool:
        """Whether it is time for today's backup.

        Args:
            now (datetime): Current time (injectable for tests).

        Returns:
            bool: True if it is time for today's backup, otherwise False.
        """
        return now.hour >= self.start_hour and self.last_run() != now.date()

    # ------------------------------------------------------------ backing up

    def _backup_one(self, db: Path, now: datetime) -> BackupResult:
        """Copy one database while it is in use, check the copy, and only then keep it.

        Args:
            db (Path): Database handle.
            now (datetime): Current time (injectable for tests).

        Returns:
            BackupResult: The ``BackupResult``.
        """
        src = str(db)
        if not is_sqlite(db):
            return BackupResult(src, None, False, "not a SQLite file")
        size = db.stat().st_size
        key = self.key_for(db)
        folder = self.backup_dir / key
        try:
            if _free_space(folder) < size * DISK_HEADROOM + DISK_MARGIN:
                return BackupResult(src, None, False, "not enough disk space")
        except OSError as exc:
            return BackupResult(src, None, False, f"cannot check disk space ({exc})")
        final = _unique(folder / f"{key}-{now.strftime(_STAMP)}{SUFFIX}")
        partial = Path(str(final) + PARTIAL)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            snapshot(db, partial)
            ok, detail = integrity(partial)
            if not ok:
                return BackupResult(src, None, False, f"the copy failed its integrity check ({detail})")
            os.replace(partial, final)
        except sqlite3.OperationalError as exc:
            retry = any(w in str(exc).lower() for w in _RETRY_WORDS)
            return BackupResult(src, None, False, f"database busy, will retry ({exc})" if retry else str(exc), retry=retry)
        except (sqlite3.Error, OSError) as exc:
            return BackupResult(src, None, False, f"{type(exc).__name__}: {exc}")
        finally:
            if partial.exists():
                try:
                    partial.unlink()
                except OSError:
                    logger.warning("db_backup: couldn't remove %s", partial)
        return BackupResult(src, final, True, "verified", size=final.stat().st_size)

    def keep_set(self, files: list[Path]) -> set[Path]:
        """Which snapshots the tiered retention keeps (files ordered oldest -> newest).

        Args:
            files (list[Path]): The copies there are.

        Returns:
            set[Path]: Which snapshots the tiered retention keeps (files ordered oldest -> newest).
        """
        keep = set(files[-self.keep:])
        stamps = []
        for p in files:
            m = _NAME_RE.match(p.name)
            try:
                stamps.append((datetime.strptime(m.group("stamp"), _STAMP), p) if m else None)
            except ValueError:
                stamps.append(None)
        for count, bucket in ((self.keep_weekly, lambda d: d.isocalendar()[:2]), (self.keep_monthly, lambda d: (d.year, d.month))):
            if not count:
                continue
            newest: dict = {}
            for row in stamps:
                if row:
                    newest[bucket(row[0])] = row[1]          # later files overwrite: the newest in each period
            for k in sorted(newest)[-count:]:
                keep.add(newest[k])
        return keep

    def _prune(self, key: str, base: Optional[Path] = None) -> list[Path]:
        """Delete copies that are no longer needed.

        Args:
            key (str): Lookup key.
            base (Optional[Path]): The folder to begin with. Optional.

        Returns:
            list[Path]: The entries, each a ``Path``.
        """
        files = self.backups_for(key, base)
        keep = self.keep_set(files)
        gone = []
        for p in [f for f in files if f not in keep]:
            try:
                p.unlink()
                gone.append(p)
            except OSError:
                logger.warning("db_backup: couldn't prune %s", p)
        return gone

    def run(self, now: Optional[datetime] = None) -> BackupReport:
        """Copy every database, check the copies and delete old ones.

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            BackupReport: The ``BackupReport``.
        """
        now = now or datetime.now()
        report = BackupReport()
        for db in self.databases():
            try:
                r = self._backup_one(db, now)
            except Exception as exc:                          # one bad file never stops the others
                logger.exception("db_backup: unexpected error on %s", db)
                r = BackupResult(str(db), None, False, f"unexpected error: {exc}")
            report.results.append(r)
            if r.ok:
                report.pruned += self._prune(self.key_for(db))
                if self.mirror_dir is not None:
                    err = self._mirror(r.backup, self.key_for(db))
                    if err:
                        report.mirror_errors.append(f"{os.path.basename(r.source)}: {err}")
                    else:
                        report.pruned += self._prune(self.key_for(db), self.mirror_dir)
            else:
                logger.warning("db_backup: %s: %s", os.path.basename(r.source), r.detail)
        if not report.needs_retry:
            state = self._load_state()
            state.update(last_complete_run=now.date().isoformat(), last_ok=report.ok, summary=report.summary(),
                         mirror_errors=report.mirror_errors)
            self._save_state(state)
        return report

    def _mirror(self, backup: Path, key: str) -> Optional[str]:
        """Copy one verified snapshot to the mirror folder, verify it there. Returns an error text, or None.

        Args:
            backup (Path): The copy to repeat in the second folder.
            key (str): Lookup key.

        Returns:
            Optional[str]: An error text, or None. None when there is nothing to give.
        """
        dest = self.mirror_dir / key / backup.name
        tmp = Path(str(dest) + PARTIAL)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if _free_space(dest.parent) < backup.stat().st_size * DISK_HEADROOM + DISK_MARGIN:
                return "not enough disk space on the mirror"
            shutil.copy2(backup, tmp)
            ok, detail = integrity(tmp)
            if not ok:
                return f"the mirror copy failed its integrity check ({detail})"
            os.replace(tmp, dest)
            return None
        except OSError as exc:
            return f"{type(exc).__name__}: {exc}"
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def prune_all(self) -> list[Path]:
        """Apply the retention rules now to every database's snapshots (and the mirror's).

        Returns:
            list[Path]: The entries, each a ``Path``.
        """
        gone: list[Path] = []
        for base in [self.backup_dir] + ([self.mirror_dir] if self.mirror_dir else []):
            if base.is_dir():
                for folder in sorted(p for p in base.iterdir() if p.is_dir()):
                    gone += self._prune(folder.name, base)
        return gone

    # ------------------------------------------------------------ restore, test, status

    def restore_latest(self, db: Path, now: Optional[datetime] = None) -> Optional[Path]:
        """Bring a database back from its newest backup.

        Args:
            db (Path): Database handle.
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            Optional[Path]: The ``Path``.

        Raises:
            BackupError: If ``not files``.
        """
        files = self.backups_for(self.key_for(db))
        if not files:
            raise BackupError(f"no backup exists for {Path(db).name}")
        return restore_backup(files[-1], db, now=now)

    def selftest(self) -> list[dict]:
        """Back up and restore every database inside a temporary folder and compare table row counts. Touches nothing real.

        Returns:
            list[dict]: Back up and restore every database inside a temporary folder and compare
                table row counts.
        """
        rows = []
        with tempfile.TemporaryDirectory(prefix="hestia-backup-selftest-") as tmp:
            tmp = Path(tmp)
            probe = DBBackup(self.root, backup_dir=tmp / "backups", keep=1, paths=self._extra,
                             state_path=tmp / "state.json")
            now = datetime.now()
            for db in self.databases():
                row = {"database": db.name, "backup_ok": False, "restore_ok": False, "same_tables": False, "detail": ""}
                r = probe._backup_one(db, now)
                row["backup_ok"] = r.ok
                row["detail"] = r.detail
                if r.ok:
                    target = tmp / "restored" / f"{probe.key_for(db)}.db"
                    try:
                        restore_backup(r.backup, target)
                        row["restore_ok"] = integrity(target)[0]
                        row["same_tables"] = table_counts(target) == table_counts(r.backup)
                    except (BackupError, sqlite3.Error, OSError) as exc:
                        row["detail"] = str(exc)
                rows.append(row)
        return rows

    def status(self, now: Optional[datetime] = None) -> dict:
        """Report the last run, the databases and any errors, for the status page.

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            dict: A dictionary with ``databases``, ``backups``, ``databases_without_backup``,
                ``last_complete_run``, ``days_since_complete_run``, ``last_run_ok``, ``stale``,
                ``backup_dir``, ``mirror_dir``, ``mirror_ok``, ``mirror_backups`` and
                ``last_mirror_errors``.
        """
        now = now or datetime.now()
        last = self.last_run()
        dbs = self.databases()
        counts = {db.name: len(self.backups_for(self.key_for(db))) for db in dbs}
        days = (now.date() - last).days if last else None
        state = self._load_state()
        return {
            "databases": len(dbs),
            "backups": sum(counts.values()),
            "databases_without_backup": sorted(n for n, c in counts.items() if c == 0),
            "last_complete_run": last.isoformat() if last else None,
            "days_since_complete_run": days,
            "last_run_ok": state.get("last_ok"),
            "stale": days is None or days >= 2,
            "backup_dir": str(self.backup_dir),
            "mirror_dir": str(self.mirror_dir) if self.mirror_dir else None,
            "mirror_ok": None if self.mirror_dir is None else (self.mirror_dir.is_dir() and os.access(self.mirror_dir, os.W_OK)),
            "mirror_backups": sum(len(self.backups_for(self.key_for(db), self.mirror_dir)) for db in dbs) if self.mirror_dir else 0,
            "last_mirror_errors": state.get("mirror_errors") or [],
        }


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> int:
    """Make, check, list or restore database backups from the command line.

    Args:
        argv (Optional[list[str]]): Command-line arguments (defaults to ``sys.argv``).

    Returns:
        int: The exit code: 0 when all went well.
    """
    ap = argparse.ArgumentParser(prog="python -m core.db_backup", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(PROJECT_ROOT), help="Hestia folder (default: this checkout)")
    ap.add_argument("--dir", default=None, help="backup folder (default: <root>/data/backups)")
    ap.add_argument("--keep", type=int, default=7)
    ap.add_argument("--keep-weekly", type=int, default=4)
    ap.add_argument("--keep-monthly", type=int, default=6)
    ap.add_argument("--mirror", default=None, help="also copy each snapshot here (another disk)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="back up every database now")
    sub.add_parser("list", help="list the backups")
    sub.add_parser("prune", help="apply the retention rules now")
    sub.add_parser("selftest", help="prove that backup and restore work, in a temporary folder")
    v = sub.add_parser("verify", help="integrity-check one backup file")
    v.add_argument("backup")
    r = sub.add_parser("restore", help="restore one backup over a database (stop Hestia first)")
    r.add_argument("backup")
    r.add_argument("target")
    r.add_argument("--yes", action="store_true", help="really do it")
    a = ap.parse_args(argv)
    svc = DBBackup(Path(a.root), backup_dir=Path(a.dir) if a.dir else None, keep=a.keep, keep_weekly=a.keep_weekly,
                   keep_monthly=a.keep_monthly, mirror_dir=Path(a.mirror) if a.mirror else None)

    if a.cmd == "run":
        rep = svc.run()
        for res in rep.results:
            print(f"{'OK  ' if res.ok else 'FAIL'} {os.path.basename(res.source)}: {res.detail}")
        print(rep.summary())
        return 0 if rep.ok else 1
    if a.cmd == "list":
        dbs = svc.databases()
        any_backup = False
        for db in dbs:
            key = svc.key_for(db)
            files = svc.backups_for(key)
            if files:
                any_backup = True
                print(f"{key}: {len(files)} backup(s), newest {files[-1].name}")
        if not any_backup:
            print("no backups yet (run: python -m core.db_backup run)")
        return 0
    if a.cmd == "prune":
        gone = svc.prune_all()
        print(f"removed {len(gone)} old snapshot(s)")
        return 0
    if a.cmd == "verify":
        ok, detail = integrity(Path(a.backup))
        print(f"{'OK' if ok else 'BAD'} {a.backup}: {detail}")
        return 0 if ok else 1
    if a.cmd == "selftest":
        rows = svc.selftest()
        if not rows:
            print("no databases found")
        for row in rows:
            passed = row["backup_ok"] and row["restore_ok"] and row["same_tables"]
            print(f"{'PASS' if passed else 'FAIL'} {row['database']}" + ("" if passed else f": {row['detail']}"))
        return 0 if all(r["backup_ok"] and r["restore_ok"] and r["same_tables"] for r in rows) else 1
    if a.cmd == "restore":
        if not a.yes:
            print(f"This replaces {a.target} with {a.backup} (a safety copy of the current file is kept).\n"
                  "Stop Hestia first, then re-run with --yes.")
            return 2
        try:
            safety = restore_backup(Path(a.backup), Path(a.target))
        except BackupError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"restored {a.target}" + (f"; the previous file is kept as {safety}" if safety else ""))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
