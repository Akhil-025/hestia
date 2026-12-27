"""
core/log_setup.py - JSON logs, an optional log file and log retention

Everything is opt-in through environment variables (logging is configured before the YAML config is read), so the
default console output is unchanged:

    HESTIA_LOG_FORMAT=json            one JSON object per line instead of the human-readable format
    HESTIA_LOG_FILE=logs/hestia.log   also write to this file, rotated at HESTIA_LOG_MAX_MB (default 10)
                                      keeping HESTIA_LOG_BACKUPS old files (default 5)

``prune_logs`` deletes old files from the logs folder (the heartbeat runs it once a day; config
``logging.retention_days``, default 30), always keeping the newest few of each kind so a quiet month never leaves
you with no logs at all.

    python -m core.log_setup prune --days 30 [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

HUMAN_FORMAT = "%(asctime)s  %(levelname)-8s  req=%(request_id)s  %(name)s  %(message)s"
_STANDARD = set(vars(logging.LogRecord("x", 0, "", 0, "", (), None))) | {"message", "asctime", "request_id"}


class JsonFormatter(logging.Formatter):
    """One JSON object per record: time (UTC, ISO 8601), level, logger, request id, message, plus any ``extra=``
    fields and the formatted exception. Never raises on odd values (they are stringified).
    """

    def format(self, record: logging.LogRecord) -> str:
        """Write a log line as JSON.

        Args:
            record (logging.LogRecord): The record to work on.

        Returns:
            str: The formatted text.
        """
        out = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "req": getattr(record, "request_id", None),
            "msg": record.getMessage(),
        }
        for key, value in vars(record).items():
            if key not in _STANDARD and not key.startswith("_"):
                out[key] = value
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str, ensure_ascii=False)


def formatter_from_env(env: Optional[dict] = None) -> logging.Formatter:
    """Choose readable or JSON log lines by the ``HESTIA_LOG_FORMAT`` setting.

    Args:
        env (Optional[dict]): The environment variables; the real ones when left out.

    Returns:
        logging.Formatter: The writer for log lines.
    """
    env = os.environ if env is None else env
    if str(env.get("HESTIA_LOG_FORMAT", "")).strip().lower() == "json":
        return JsonFormatter()
    return logging.Formatter(HUMAN_FORMAT, datefmt="%H:%M:%S")


def file_handler_from_env(env: Optional[dict] = None, root: Optional[Path] = None) -> Optional[logging.Handler]:
    """A rotating file handler when HESTIA_LOG_FILE is set, else None. A relative path is under the project root.

    Args:
        env (Optional[dict]): The environment variables; the real ones when left out.
        root (Optional[Path]): Root directory to start from. Optional.

    Returns:
        Optional[logging.Handler]: A rotating file handler when HESTIA_LOG_FILE is set, else None.
    """
    env = os.environ if env is None else env
    target = str(env.get("HESTIA_LOG_FILE", "")).strip()
    if not target:
        return None
    path = Path(target)
    if not path.is_absolute():
        path = (Path(root) if root else Path(__file__).resolve().parents[1]) / path
    try:
        max_mb = max(1, int(env.get("HESTIA_LOG_MAX_MB", 10)))
        backups = max(1, int(env.get("HESTIA_LOG_BACKUPS", 5)))
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(path, maxBytes=max_mb * 2**20, backupCount=backups,
                                                       encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"Hestia: could not open log file {path}: {exc}", file=sys.stderr)
        return None
    # Files are for later analysis, so they always carry the full date, whatever the console shows.
    handler.setFormatter(JsonFormatter() if isinstance(formatter_from_env(env), JsonFormatter)
                         else logging.Formatter(HUMAN_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
    return handler


def apply(env: Optional[dict] = None, root: Optional[Path] = None, filters: tuple = ()) -> None:
    """Give the root logger's handlers the configured format and add the file handler if one is configured.
    Safe to call again (the file handler is not added twice).

    Args:
        env (Optional[dict]): The environment variables; the real ones when left out.
        root (Optional[Path]): Root directory to start from. Optional.
        filters (tuple): What is done with each line before it is written. Defaults to ``()``.
    """
    root_logger = logging.getLogger()
    fmt = formatter_from_env(env)
    if isinstance(fmt, JsonFormatter):
        for h in root_logger.handlers:
            if not isinstance(h, logging.handlers.RotatingFileHandler):
                h.setFormatter(fmt)
    if any(getattr(h, "_hestia_log_file", False) for h in root_logger.handlers):
        return
    fh = file_handler_from_env(env, root)
    if fh is not None:
        fh._hestia_log_file = True  # type: ignore[attr-defined]
        for f in filters:
            fh.addFilter(f)
        root_logger.addHandler(fh)


def _family(name: str) -> str:
    """Files that rotate together: 'hestia.log.3' and 'hestia.log' are one family; 'test_run_2026...' another.

    Args:
        name (str): Name to use.

    Returns:
        str: Files that rotate together: 'hestia.log.3' and 'hestia.log' are one family;
            'test_run_2026...' another.
    """
    base = name.split(".log")[0] if ".log" in name else Path(name).stem
    return base.rstrip("0123456789-_") or base


def prune_logs(logs_dir: Path, keep_days: int = 30, keep_min: int = 3, dry_run: bool = False,
               now: Optional[float] = None) -> list[Path]:
    """Delete regular files in *logs_dir* (not subfolders) older than *keep_days*, but keep the newest *keep_min*
    of each family. Returns what was (or would be) deleted. Missing folder: nothing to do.

    Args:
        logs_dir (Path): The folder with the logs.
        keep_days (int): How many days to keep. Defaults to ``30``.
        keep_min (int): How many files to keep in any case. Defaults to ``3``.
        dry_run (bool): Report what would happen without changing anything. Defaults to ``False``.
        now (Optional[float]): Current time (injectable for tests). Optional.

    Returns:
        list[Path]: The entries, each a ``Path``.
    """
    logs_dir = Path(logs_dir)
    if keep_days <= 0 or not logs_dir.is_dir():
        return []
    now = time.time() if now is None else now
    cutoff = now - keep_days * 86400
    families: dict[str, list[Path]] = {}
    for p in logs_dir.iterdir():
        if p.is_file() and not p.is_symlink():
            families.setdefault(_family(p.name), []).append(p)
    doomed: list[Path] = []
    for files in families.values():
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in files[keep_min:]:
            if p.stat().st_mtime < cutoff:
                doomed.append(p)
    if not dry_run:
        for p in doomed:
            try:
                p.unlink()
            except OSError:
                logging.getLogger(__name__).debug("could not delete old log %s", p, exc_info=True)
    return sorted(doomed)


def main(argv: Optional[list[str]] = None) -> int:
    """Tidy up old log files from the command line.

    Args:
        argv (Optional[list[str]]): Command-line arguments (defaults to ``sys.argv``).

    Returns:
        int: The tidied value.
    """
    ap = argparse.ArgumentParser(description="Hestia log housekeeping.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prune", help="delete old log files")
    p.add_argument("--dir", type=Path, default=Path(__file__).resolve().parents[1] / "logs")
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--keep-min", type=int, default=3)
    p.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    gone = prune_logs(args.dir, args.days, args.keep_min, args.dry_run)
    print(("would delete" if args.dry_run else "deleted") + f" {len(gone)} file(s)")
    for g in gone:
        print(f"  {g.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
