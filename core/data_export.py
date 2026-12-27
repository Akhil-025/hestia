"""
core/data_export.py - export everything, checkpoints, verify and restore

One portable archive of everything Hestia knows: every SQLite database (copied with SQLite's online-backup API, so
each is consistent even while Hestia runs), the ChromaDB vector stores and every other file under ``data/``. Each
archive carries a ``MANIFEST.json`` with a SHA-256 for every file, so a silently corrupted archive is caught by
``verify`` long before you need it, and ``restore`` refuses to unpack one that fails.

    python -m core.data_export export                      # data/exports/hestia_export_<time>.zip
    python -m core.data_export checkpoint "before trying the new budget rules"
    python -m core.data_export list
    python -m core.data_export verify <archive.zip>
    python -m core.data_export restore <archive.zip> --yes # stop Hestia first; your current data/ is archived first
    python -m core.data_export prune --keep 5

What is left out, on purpose: ``data/backups`` and ``data/exports`` themselves (the archive would grow without
bound), SQLite ``-wal``/``-shm`` side files (the snapshot already contains their contents), and secrets. ``.env``,
``config/google_credentials.json``, Google tokens and ``config/laptop_config.yaml`` are never included unless you
pass ``--include-config`` (and even then ``.env`` and credentials are not). ChromaDB's index files are copied as
they are, so for a guaranteed-consistent vector store stop Hestia before exporting; the SQLite parts are always
consistent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from core.db_backup import integrity, is_sqlite, snapshot

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FORMAT_VERSION = 1
MANIFEST = "MANIFEST.json"
_SKIP_DIRS = {"backups", "exports", "__pycache__"}
_SKIP_SUFFIXES = ("-wal", "-shm", "-journal")
_SECRET_NAMES = {".env", "google_credentials.json", "token.json", "google_token.json", "credentials.json"}
_CHUNK = 1 << 20


class ExportError(RuntimeError):
    """An export, verify or restore that cannot go ahead."""


@dataclass
class VerifyResult:
    """Verify result record."""
    archive: Path
    ok: bool
    files: int = 0
    problems: list[str] = field(default_factory=list)
    manifest: dict = field(default_factory=dict)

    def summary(self) -> str:
        """Say in one line whether an archive is whole.

        Returns:
            str: The finished text.
        """
        if self.ok:
            label = self.manifest.get("label")
            return (f"{self.archive.name}: OK, {self.files} files match their checksums"
                    + (f" (checkpoint: {label})" if label else "") + ".")
        return f"{self.archive.name}: FAILED - " + "; ".join(self.problems[:5])


def sha256_file(path: Path) -> str:
    """Fingerprint a file, to notice any change to it.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        str: Fingerprint a file, to notice any change to it.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _registry_version(root: Path) -> Optional[str]:
    """Read the version of the intent registry without importing it.

    Args:
        root (Path): Root directory to start from.

    Returns:
        Optional[str]: The version of the intent registry without importing it. None when there is
            nothing to give.
    """
    try:
        text = (root / "modules" / "hecate" / "intent_registry.py").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("REGISTRY_VERSION"):
            return line.split("=", 1)[1].strip().strip('"\'')
    return None


def _files_to_export(root: Path, include_config: bool) -> list[tuple[Path, str]]:
    """(source path, name inside the archive) for everything that belongs in an export.

    Args:
        root (Path): Root directory to start from.
        include_config (bool): Whether to add the settings.

    Returns:
        list[tuple[Path, str]]: The entries, each a ``tuple``.
    """
    data = root / "data"
    out: list[tuple[Path, str]] = []
    if data.is_dir():
        for p in sorted(data.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            if rel.parts[1:2] and rel.parts[1] in _SKIP_DIRS:
                continue
            if p.name.endswith(_SKIP_SUFFIXES) or p.name in _SECRET_NAMES or (p.name.startswith("token") and p.suffix == ".json"):
                continue
            out.append((p, rel.as_posix()))
    if include_config:
        cfg = root / "config" / "laptop_config.yaml"
        if cfg.is_file():
            out.append((cfg, "config/laptop_config.yaml"))
    return out


def export(root: Optional[Path] = None, out_dir: Optional[Path] = None, label: str = "",
           include_config: bool = False, now: Optional[datetime] = None) -> Path:
    """Write one archive and return its path. The archive is verified before this returns; a bad one is deleted.

    Args:
        root (Optional[Path]): Root directory to start from. Optional.
        out_dir (Optional[Path]): Path of the out folder. Optional.
        label (str): Label text. Defaults to ``''``.
        include_config (bool): Whether to add the settings. Defaults to ``False``.
        now (Optional[datetime]): Current time (injectable for tests). Optional.

    Returns:
        Path: Where the archive is.

    Raises:
        ExportError: If ``not result.ok``.
    """
    root = Path(root) if root else PROJECT_ROOT
    now = now or datetime.now()
    out_dir = Path(out_dir) if out_dir else root / "data" / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    kind = "checkpoint" if label else "export"
    target = out_dir / f"hestia_{kind}_{now:%Y%m%d-%H%M%S}.zip"
    n = 1
    while target.exists():
        target = out_dir / f"hestia_{kind}_{now:%Y%m%d-%H%M%S}-{n}.zip"
        n += 1
    files = _files_to_export(root, include_config)
    if not files:
        raise ExportError(f"nothing to export: {root / 'data'} is empty or missing")
    need = sum(p.stat().st_size for p, _ in files)
    free = shutil.disk_usage(out_dir).free
    if free < need * 1.1:
        raise ExportError(f"not enough free space in {out_dir}: need about {need // 2**20} MB, have {free // 2**20} MB")

    entries: dict[str, dict] = {}
    partial = target.with_suffix(".zip.partial")
    with tempfile.TemporaryDirectory(prefix="hestia_export_") as tmp:
        with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
            for src, arcname in files:
                source = src
                entry = {"bytes": 0, "sqlite": False}
                if is_sqlite(src):
                    # A consistent copy even while Hestia is writing; falls back to the raw file if it is locked.
                    copy = Path(tmp) / hashlib.sha1(arcname.encode()).hexdigest()
                    try:
                        snapshot(src, copy)
                        source = copy
                        entry["sqlite"] = True
                    except sqlite3.Error as exc:
                        logger.warning("export: %s could not be snapshotted (%s); copying the file as it is", src, exc)
                entry["sha256"] = sha256_file(source)
                entry["bytes"] = source.stat().st_size
                zf.write(source, arcname)
                entries[arcname] = entry
            manifest = {
                "format": FORMAT_VERSION,
                "created": now.isoformat(timespec="seconds"),
                "label": label,
                "kind": kind,
                "registry_version": _registry_version(root),
                "include_config": include_config,
                "files": entries,
            }
            zf.writestr(MANIFEST, json.dumps(manifest, indent=2, sort_keys=True))
    os.replace(partial, target)
    result = verify(target)
    if not result.ok:
        target.unlink(missing_ok=True)
        raise ExportError("the new archive failed verification and was deleted: " + "; ".join(result.problems[:3]))
    logger.info("export: wrote %s (%d files)", target, len(entries))
    return target


def checkpoint(label: str, root: Optional[Path] = None, out_dir: Optional[Path] = None,
               now: Optional[datetime] = None) -> Path:
    """A labelled export, for "snapshot everything before I try something risky".

    Args:
        label (str): Label text.
        root (Optional[Path]): Root directory to start from. Optional.
        out_dir (Optional[Path]): Path of the out folder. Optional.
        now (Optional[datetime]): Current time (injectable for tests). Optional.

    Returns:
        Path: A labelled export, for "snapshot everything before I try something risky".
    """
    label = (label or "").strip() or "checkpoint"
    return export(root, out_dir, label=label, now=now)


def verify(archive: Path, deep: bool = True) -> VerifyResult:
    """Check every file against the manifest's SHA-256; with *deep*, also run SQLite's integrity check on each
    database. Never raises for a bad archive: problems are reported in the result.

    Args:
        archive (Path): The file with the exported data.
        deep (bool): Whether to open the databases too, which takes longer. Defaults to ``True``.

    Returns:
        VerifyResult: What was found.
    """
    archive = Path(archive)
    res = VerifyResult(archive, ok=False)
    try:
        zf = zipfile.ZipFile(archive)
    except (OSError, zipfile.BadZipFile) as exc:
        res.problems.append(f"not a readable zip ({exc})")
        return res
    with zf, tempfile.TemporaryDirectory(prefix="hestia_verify_") as tmp:
        try:
            manifest = json.loads(zf.read(MANIFEST))
        except (KeyError, ValueError) as exc:
            res.problems.append(f"no valid {MANIFEST} ({exc})")
            return res
        res.manifest = {k: v for k, v in manifest.items() if k != "files"}
        files = manifest.get("files") or {}
        names = set(zf.namelist()) - {MANIFEST}
        for missing in sorted(set(files) - names):
            res.problems.append(f"missing: {missing}")
        for extra in sorted(names - set(files)):
            res.problems.append(f"not in the manifest: {extra}")
        for name, meta in files.items():
            if name not in names:
                continue
            if not _safe_member(name):
                res.problems.append(f"unsafe path: {name}")
                continue
            h = hashlib.sha256()
            with zf.open(name) as fh:
                for block in iter(lambda: fh.read(_CHUNK), b""):
                    h.update(block)
            if h.hexdigest() != meta.get("sha256"):
                res.problems.append(f"checksum mismatch: {name}")
                continue
            res.files += 1
            if deep and meta.get("sqlite"):
                out = Path(tmp) / "check.db"
                with zf.open(name) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst, _CHUNK)
                ok, detail = integrity(out)
                out.unlink(missing_ok=True)
                if not ok:
                    res.problems.append(f"database damaged: {name} ({detail})")
    res.ok = not res.problems
    return res


def _safe_member(name: str) -> bool:
    """Whether a file in an archive may be unpacked: only below ``data`` and ``config``, and never
    outside.

    Args:
        name (str): Name to use.

    Returns:
        bool: True if a file in an archive may be unpacked, otherwise False.
    """
    p = Path(name)
    return not p.is_absolute() and ".." not in p.parts and (p.parts[:1] in (("data",), ("config",)))


def restore(archive: Path, root: Optional[Path] = None, yes: bool = False,
            now: Optional[datetime] = None) -> dict:
    """Replace ``data/`` with the archive's contents. Refuses without *yes*, refuses an archive that fails
    verification, and first saves the current ``data/`` (minus exports and backups) as a safety export.
    Stop Hestia first: a running process holds the databases open.

    Args:
        archive (Path): The file with the exported data.
        root (Optional[Path]): Root directory to start from. Optional.
        yes (bool): Refuses without *yes*, refuses an archive that fails verification, and first saves the
            current ``data/`` (minus exports and backups) as a safety export. Defaults to ``False``.
        now (Optional[datetime]): Current time (injectable for tests). Optional.

    Returns:
        dict: A dictionary with ``restored``, ``safety_copy`` and ``archive``.

    Raises:
        ExportError: If ``not yes``.
    """
    root = Path(root) if root else PROJECT_ROOT
    archive = Path(archive)
    result = verify(archive)
    if not result.ok:
        raise ExportError("refusing to restore: " + result.summary())
    if not yes:
        raise ExportError("restore replaces everything under data/; stop Hestia and re-run with --yes")
    data = root / "data"
    safety = None
    if data.is_dir() and _files_to_export(root, include_config=False):
        safety = export(root, data / "exports", label="before restore", now=now)
    with zipfile.ZipFile(archive) as zf:
        members = json.loads(zf.read(MANIFEST))["files"]
        # Clear what the archive will replace, but never the exports/backups folders that hold the safety copy.
        if data.is_dir():
            for child in data.iterdir():
                if child.name in _SKIP_DIRS:
                    continue
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
        restored = 0
        for name in members:
            if name.startswith("config/") and not result.manifest.get("include_config"):
                continue
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst, _CHUNK)
            restored += 1
    return {"restored": restored, "safety_copy": str(safety) if safety else None, "archive": str(archive)}


def list_archives(root: Optional[Path] = None, out_dir: Optional[Path] = None) -> list[dict]:
    """List the exports with their date, size and label.

    Args:
        root (Optional[Path]): Root directory to start from. Optional.
        out_dir (Optional[Path]): Path of the out folder. Optional.

    Returns:
        list[dict]: The exports with their date.
    """
    root = Path(root) if root else PROJECT_ROOT
    out_dir = Path(out_dir) if out_dir else root / "data" / "exports"
    rows = []
    for p in sorted(out_dir.glob("hestia_*.zip")) if out_dir.is_dir() else []:
        row = {"path": str(p), "bytes": p.stat().st_size, "label": "", "created": ""}
        try:
            with zipfile.ZipFile(p) as zf:
                m = json.loads(zf.read(MANIFEST))
            row.update(label=m.get("label", ""), created=m.get("created", ""), files=len(m.get("files", {})))
        except (OSError, KeyError, ValueError, zipfile.BadZipFile):
            row["label"] = "(unreadable)"
        rows.append(row)
    return rows


def prune(keep: int = 5, root: Optional[Path] = None, out_dir: Optional[Path] = None) -> list[Path]:
    """Delete all but the newest *keep* plain exports. Labelled checkpoints are kept until you delete them.

    Args:
        keep (int): How many to keep. Defaults to ``5``.
        root (Optional[Path]): Root directory to start from. Optional.
        out_dir (Optional[Path]): Path of the out folder. Optional.

    Returns:
        list[Path]: The entries, each a ``Path``.
    """
    rows = [r for r in list_archives(root, out_dir) if not r["label"]]
    rows.sort(key=lambda r: r["path"])
    doomed = [Path(r["path"]) for r in rows[:-max(1, keep)]] if len(rows) > max(1, keep) else []
    for p in doomed:
        p.unlink(missing_ok=True)
    return doomed


def main(argv: Optional[list[str]] = None) -> int:
    """Make, check, list or restore exports from the command line.

    Args:
        argv (Optional[list[str]]): Command-line arguments (defaults to ``sys.argv``).

    Returns:
        int: The exit code: 0 when all went well.
    """
    ap = argparse.ArgumentParser(description="Export, checkpoint, verify and restore all of Hestia's data.")
    ap.add_argument("--root", type=Path, default=None, help="project folder (default: this checkout)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="write one archive of everything under data/")
    e.add_argument("--out", type=Path, default=None, help="folder for the archive (default data/exports)")
    e.add_argument("--include-config", action="store_true", help="also include config/laptop_config.yaml")
    c = sub.add_parser("checkpoint", help="a labelled export to come back to")
    c.add_argument("label")
    sub.add_parser("list", help="list archives in data/exports")
    v = sub.add_parser("verify", help="check an archive's checksums and databases")
    v.add_argument("archive", type=Path)
    r = sub.add_parser("restore", help="replace data/ with an archive (stop Hestia first)")
    r.add_argument("archive", type=Path)
    r.add_argument("--yes", action="store_true", help="really replace data/")
    p = sub.add_parser("prune", help="keep only the newest plain exports (checkpoints are kept)")
    p.add_argument("--keep", type=int, default=5)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "export":
            print(f"wrote {export(args.root, args.out, include_config=args.include_config)}")
        elif args.cmd == "checkpoint":
            print(f"wrote {checkpoint(args.label, args.root)}")
        elif args.cmd == "list":
            rows = list_archives(args.root)
            for row in rows:
                print(f"{Path(row['path']).name}  {row['bytes'] / 2**20:8.1f} MB  {row.get('created', '')}  {row['label']}")
            if not rows:
                print("no archives yet")
        elif args.cmd == "verify":
            res = verify(args.archive)
            print(res.summary())
            return 0 if res.ok else 1
        elif args.cmd == "restore":
            out = restore(args.archive, args.root, yes=args.yes)
            print(f"restored {out['restored']} files from {out['archive']}"
                  + (f"; your previous data is saved in {out['safety_copy']}" if out["safety_copy"] else ""))
        elif args.cmd == "prune":
            gone = prune(args.keep, args.root)
            print(f"removed {len(gone)} old export(s)")
    except ExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
