"""
core/status.py  (step 11: "hestia status")

The slow-burn problems that per-module health probes can't see, in one place:

    backups      a verified backup in the last day or two (core/db_backup.py)
    databases    every data/**/*.db opens and is SQLite; --deep runs a full integrity check
    libraries    which optional libraries are missing, and so which features are degraded
    ollama       the local model server answers (skipped with --no-network)
    google token Gmail/Calendar sign-in present and refreshable
    disk         free space where data/ lives
    tax figures  config/india_rules.yaml is not past its review date
    nlu prompt   legacy mode would not send an oversized prompt on every call
    config       config/laptop_config.yaml exists
    performance  per-module error rates and latency since start-up (core/metrics.py)
    python       a supported Python version (3.10+)
    secrets      .env and the Google credential/token files are not readable by other users (POSIX)
    dependencies the installed libraries still match requirements.lock (scripts/freeze_lock.py)
    data size    how much space data/ and its backups take

Each check returns OK, INFO (worth knowing, nothing broken), WARN (do something) or ERROR, with a one-line detail and, for
WARN/ERROR, a fix. A check that cannot run reports itself as WARN rather than raising.

    python -m core.status                 # every check, with a quick Ollama probe
    python -m core.status --no-network    # skip the probe
    python -m core.status --deep          # also PRAGMA integrity_check on every database
    python -m core.status --json

Also behind the `system_health` intent ("run a system health check") and `GET /health/status`, which use ``public_view``:
states and short details only, never paths, database names or secrets.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sqlite3
import sys
import urllib.request
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[1]

OK, INFO, WARN, ERROR = "ok", "info", "warn", "error"
_RANK = {OK: 0, INFO: 1, WARN: 2, ERROR: 3}

LEGACY_PROMPT_WARN_CHARS = 60_000      # same threshold as core.nlu.legacy_prompt_warning
DISK_WARN_BYTES = 2 * 1024 ** 3
DISK_ERROR_BYTES = 300 * 1024 ** 2

# (import name, what stops working without it). Missing ones are INFO: Hestia degrades gracefully without them.
OPTIONAL_LIBRARIES = (
    ("chromadb", "semantic memory and document search (Mnemosyne, Athena, Iris)"),
    ("sentence_transformers", "text and image embeddings"),
    ("lightgbm", "Pluto spending forecasts"),
    ("pypfopt", "Pluto portfolio optimisation"),
    ("vectorbt", "Pluto strategy backtests"),
    ("faster_whisper", "speech-to-text"),
    ("vosk", "wake word"),
    ("pytesseract", "OCR in Athena"),
    ("fitz", "PDF reading in Athena"),
)
# Missing ones are WARN: core features need them.
REQUIRED_LIBRARIES = ("yaml", "requests", "flask", "fastapi", "pydantic", "numpy")


@dataclass
class Check:
    """Check record."""
    name: str
    state: str
    detail: str
    fix: str = ""


def _safe(name: str, fn: Callable[[], Check]) -> Check:
    """Run a check; one that fails itself becomes a warning.

    Args:
        name (str): Name to use.
        fn (Callable[[], Check]): Function to call.

    Returns:
        Check: The ``Check``.
    """
    try:
        return fn()
    except Exception as exc:                                   # a check must never take the report down
        return Check(name, WARN, f"the check itself failed ({type(exc).__name__})", "see the log")


def _load_config(root: Path) -> dict:
    """Read the config; empty when it can't be read.

    Args:
        root (Path): Root directory to start from.

    Returns:
        dict: The config.
    """
    p = root / "config" / "laptop_config.yaml"
    try:
        import yaml
        data = yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def check_config(root: Path) -> Check:
    """Check that the config file is there.

    Args:
        root (Path): Root directory to start from.

    Returns:
        Check: What was found.
    """
    if (root / "config" / "laptop_config.yaml").exists():
        return Check("config", OK, "the config file is present")
    return Check("config", WARN, "the config file is missing, so built-in defaults are in use",
                 "copy config/laptop_config.example.yaml to config/laptop_config.yaml and edit it")


def check_databases(root: Path, deep: bool = False) -> list[Check]:
    """Check that every database can be opened, and with ``deep`` that it is whole.

    Args:
        root (Path): Root directory to start from.
        deep (bool): Whether to look into the databases too, which takes longer. Defaults to
            ``False``.

    Returns:
        list[Check]: What was found.
    """
    from core.db_backup import DBBackup, integrity, is_sqlite
    dbs = DBBackup(root).databases()
    if not dbs:
        return [Check("databases", INFO, "no databases yet (they are created on first use)")]
    bad: list[str] = []
    for db in dbs:
        if not is_sqlite(db):
            bad.append(f"{db.name} (not SQLite)")
            continue
        try:
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)
            try:
                conn.execute("PRAGMA schema_version").fetchone()
            finally:
                conn.close()
        except sqlite3.Error as exc:
            bad.append(f"{db.name} ({exc})")
    out = []
    if bad:
        out.append(Check("databases", ERROR, f"{len(dbs)} databases, {len(bad)} FAILED; " + ", ".join(bad),
                         "restore from data/backups with python -m core.db_backup restore"))
    else:
        out.append(Check("databases", OK, f"{len(dbs)} databases, all readable"))
    if deep:
        corrupt = [f"{db.name} ({d})" for db in dbs if is_sqlite(db) for ok, d in [integrity(db)] if not ok]
        if corrupt:
            out.append(Check("database integrity", ERROR, f"{len(corrupt)} of {len(dbs)} FAILED integrity check; " + ", ".join(corrupt),
                             "stop Hestia and restore the newest good backup (python -m core.db_backup list)"))
        else:
            out.append(Check("database integrity", OK, f"{len(dbs)} databases passed a full integrity check"))
    return out


def check_backups(root: Path, now: Optional[datetime] = None, config: Optional[dict] = None) -> Check:
    """Check that backups are on and recent.

    Args:
        root (Path): Root directory to start from.
        now (Optional[datetime]): Current time (injectable for tests). Optional.
        config (Optional[dict]): Configuration mapping. Optional.

    Returns:
        Check: What was found.
    """
    from core.db_backup import DBBackup
    cfg = (config or {}).get("backup") or {}
    if cfg.get("enabled", True) is False:
        return Check("backups", WARN, "daily backups are turned off", "set backup.enabled: true in the config")
    svc = DBBackup(root, backup_dir=Path(cfg["dir"]) if cfg.get("dir") else None,
                   mirror_dir=Path(cfg["mirror_dir"]) if cfg.get("mirror_dir") else None)
    s = svc.status(now)
    if s["databases"] == 0:
        return Check("backups", INFO, "nothing to back up yet")
    if s["last_complete_run"] is None:
        return Check("backups", WARN, "no backup has run yet",
                     "leave Hestia running past 02:00, or run python -m core.db_backup run")
    if s["stale"]:
        return Check("backups", WARN, f"the last complete backup was {s['days_since_complete_run']} days ago",
                     "check the log for backup errors, or run python -m core.db_backup run")
    if s["last_run_ok"] is False:
        return Check("backups", WARN, "the last backup run had failures", "run python -m core.db_backup run to see which")
    if s["mirror_dir"] and not s["mirror_ok"]:
        return Check("backups", WARN, "the mirror folder for backups is missing or read-only",
                     "plug in or mount the backup disk, or fix backup.mirror_dir")
    if s["last_mirror_errors"]:
        return Check("backups", WARN, f"the last mirror copy failed for {len(s['last_mirror_errors'])} database(s)",
                     "run python -m core.db_backup run --mirror <dir> to see why")
    if s["databases_without_backup"]:
        return Check("backups", INFO, f"{len(s['databases_without_backup'])} new database(s) not backed up yet")
    mirrored = f", {s['mirror_backups']} mirrored" if s["mirror_dir"] else ", no second-disk mirror"
    return Check("backups", OK, f"{s['backups']} verified snapshots{mirrored}; last run {s['days_since_complete_run']} day(s) ago")


def check_libraries(find_spec: Callable = importlib.util.find_spec) -> list[Check]:
    """Check that the packages for voice, documents and pictures are installed.

    Args:
        find_spec (Callable): Looks for a package; for tests. Defaults to
            ``importlib.util.find_spec``.

    Returns:
        list[Check]: What was found.
    """
    def missing(name: str) -> bool:
        """Whether a package isn't installed.

        Args:
            name (str): Name to use.

        Returns:
            bool: True if a package isn't installed, otherwise False.
        """
        try:
            return find_spec(name) is None
        except (ImportError, ValueError):
            return True
    req = [n for n in REQUIRED_LIBRARIES if missing(n)]
    opt = [(n, what) for n, what in OPTIONAL_LIBRARIES if missing(n)]
    out = []
    if req:
        out.append(Check("libraries", WARN, "missing required: " + ", ".join(req), "pip install -r requirements.txt"))
    elif opt:
        out.append(Check("libraries", INFO, f"{len(opt)} optional missing, so these are off: "
                         + "; ".join(f"{n} ({what})" for n, what in opt)))
    else:
        out.append(Check("libraries", OK, "all required and optional libraries are installed"))
    return out


def check_ollama(config: dict, probe: bool = True, timeout: float = 2.0) -> Check:
    """Check that Ollama runs and has a model.

    Args:
        config (dict): Configuration mapping.
        probe (bool): Whether to ask Ollama itself. Defaults to ``True``.
        timeout (float): Timeout in seconds. Defaults to ``2.0``.

    Returns:
        Check: What was found.
    """
    if not probe:
        return Check("ollama", INFO, "not probed")
    o = config.get("ollama") or {}
    url = f"http://{o.get('host', '127.0.0.1')}:{o.get('port', 11434)}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            models = [m.get("name") for m in json.loads(resp.read().decode("utf-8")).get("models", [])]
    except Exception:
        return Check("ollama", WARN, "the local model server is not answering", "start it with: ollama serve")
    want = o.get("model", "mistral")
    if models and not any(str(m).split(":")[0] == str(want).split(":")[0] for m in models):
        return Check("ollama", WARN, f"running, but the configured model '{want}' is not pulled", f"ollama pull {want}")
    return Check("ollama", OK, f"running with {len(models)} model(s)")


def check_google_token(root: Path) -> Check:
    """Check that the Google sign-in is still valid.

    Args:
        root (Path): Root directory to start from.

    Returns:
        Check: What was found.
    """
    p = root / "data" / "google_token.json"
    if not p.exists():
        return Check("google token", INFO, "Gmail and Calendar are not connected")
    try:
        tok = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Check("google token", WARN, "the sign-in token cannot be read", "delete data/google_token.json and sign in again")
    if tok.get("refresh_token"):
        return Check("google token", OK, "signed in, and the token can refresh itself")
    expiry = tok.get("expiry")
    if expiry:
        try:
            exp = datetime.fromisoformat(str(expiry).replace("Z", "+00:00"))
            if exp.timestamp() < datetime.now().timestamp():
                return Check("google token", WARN, "the sign-in has expired and cannot refresh", "sign in to Google again")
        except ValueError:
            pass
    return Check("google token", INFO, "signed in, but the token has no refresh token; you will need to sign in again when it expires")


def check_disk(root: Path, usage: Callable = shutil.disk_usage) -> Check:
    """Check that there is room on the disk.

    Args:
        root (Path): Root directory to start from.
        usage (Callable): Says how full a drive is; for tests. Defaults to ``shutil.disk_usage``.

    Returns:
        Check: What was found.
    """
    p = root / "data"
    if not p.exists():
        p = root
    u = usage(p)
    free_gb = u.free / 1024 ** 3
    if u.free < DISK_ERROR_BYTES:
        return Check("disk", ERROR, f"only {free_gb:.2f} GB free", "free some space: backups and SQLite writes will fail")
    if u.free < DISK_WARN_BYTES or (u.total and u.free / u.total < 0.05):
        return Check("disk", WARN, f"{free_gb:.1f} GB free", "free some space soon")
    return Check("disk", OK, f"{free_gb:.0f} GB free")


def check_tax_rules(today: Optional[date] = None) -> Check:
    """Check that the tax figures are those of this year.

    Args:
        today (Optional[date]): Today's date (injectable for tests). Optional.

    Returns:
        Check: What was found.
    """
    from modules.pluto import rules
    s = rules.status(today or date.today())
    if s["stale"]:
        return Check("tax figures", WARN, f"FY {s['financial_year']} figures were due for review on {s['review_by']}",
                     "update config/india_rules.yaml and modules/pluto/rules.py (see docs/OPERATIONS.md)")
    if s["days_to_review"] <= 45:
        return Check("tax figures", INFO, f"FY {s['financial_year']} figures; review due in {s['days_to_review']} days")
    return Check("tax figures", OK, f"FY {s['financial_year']} figures, review due {s['review_by']}")


def check_nlu_prompt(root: Path, config: dict) -> Check:
    """Check the size of the prompt that reads your requests.

    Args:
        root (Path): Root directory to start from.
        config (dict): Configuration mapping.

    Returns:
        Check: What was found.
    """
    p = root / "config" / "nlu_prompt.txt"
    try:
        n = len(p.read_text(encoding="utf-8"))
    except OSError:
        return Check("nlu prompt", WARN, "the NLU prompt file cannot be read")
    mode = (config.get("nlu") or {}).get("prompt_mode", "retrieval")
    if mode != "retrieval" and n > LEGACY_PROMPT_WARN_CHARS:
        return Check("nlu prompt", WARN, f"legacy mode sends the whole {n // 1000} KB prompt on every call",
                     "set nlu.prompt_mode: retrieval (compare with scripts/eval_golden.py --live first)")
    return Check("nlu prompt", OK, f"{n // 1000} KB prompt, {mode} mode")


def check_performance() -> Check:
    """Report how many requests were answered and how many failed.

    Returns:
        Check: The ``Check``.
    """
    from core.metrics import METRICS
    snap = METRICS.snapshot()
    if not snap["total_calls"] and not snap["total_rejected"]:
        return Check("performance", INFO, "no module calls since start-up")
    problems = METRICS.problems()
    if problems:
        return Check("performance", WARN, "; ".join(problems), "check the log for that module's errors")
    return Check("performance", OK, f"{snap['total_calls']} calls since start-up, {snap['total_errors']} errors")


def check_python(version: tuple = tuple(sys.version_info[:3])) -> Check:
    """Check that this version of Python is supported.

    Args:
        version (tuple): The version of Python. Defaults to ``tuple(sys.version_info[:3])``.

    Returns:
        Check: What was found.
    """
    v = ".".join(str(x) for x in version[:3])
    if tuple(version[:2]) < (3, 10):
        return Check("python", ERROR, f"Python {v} is too old", "use Python 3.10 or newer (Hestia is developed on 3.12)")
    return Check("python", OK, f"Python {v}")


SECRET_FILES = (".env", "config/google_credentials.json", "data/google_token.json")


def check_secrets(root: Path, posix: bool = (sys.platform != "win32")) -> Check:
    """Check that files with passwords can only be read by you.

    Args:
        root (Path): Root directory to start from.
        posix (bool): Whether the system has file rights as on Linux; found out when left out.
            Defaults to ``sys.platform != 'win32'``.

    Returns:
        Check: What was found.
    """
    present = [rel for rel in SECRET_FILES if (root / rel).is_file()]
    if not present:
        return Check("secrets", INFO, "no secret files found")
    if not posix:
        return Check("secrets", INFO, f"{len(present)} secret file(s); permissions are not checked on Windows")
    loose = [rel for rel in present if (root / rel).stat().st_mode & 0o077]
    if loose:
        return Check("secrets", WARN, f"{len(loose)} of {len(present)} secret file(s) can be read by other users on this machine",
                     "chmod 600 " + " ".join(loose))
    return Check("secrets", OK, f"{len(present)} secret file(s), readable only by you")


def check_dependencies(root: Path) -> Check:
    """Check that the installed packages are the tested versions.

    Args:
        root (Path): Root directory to start from.

    Returns:
        Check: What was found.
    """
    lock = root / "requirements.lock"
    req = root / "requirements.txt"
    if not lock.exists():
        return Check("dependencies", INFO, "no requirements.lock yet",
                     "after a green test run: python scripts/freeze_lock.py")
    spec = importlib.util.spec_from_file_location("_freeze_lock", root / "scripts" / "freeze_lock.py")
    fl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fl)
    names = fl.parse_requirement_names(req.read_text(encoding="utf-8")) if req.exists() else []
    found, _ = fl.closure(names, fl.installed_version, fl.installed_requires)
    d = fl.drift(fl.parse_lock(lock.read_text(encoding="utf-8")), found)
    if d["changed"] or d["missing"]:
        return Check("dependencies", WARN, f"{len(d['changed'])} package(s) changed version and {len(d['missing'])} are missing "
                     "since requirements.lock was written", "python scripts/freeze_lock.py --check shows which")
    return Check("dependencies", OK, f"{len(found)} packages match requirements.lock")


def check_packages() -> Check:
    """Whether everything in requirements.txt is installed.

    Returns:
        Check: The ``Check``.
    """
    from core import packages
    lacking = packages.missing()
    if lacking:
        return Check("packages", WARN, packages.sentence(lacking), packages.HOW)
    return Check("packages", OK, "everything in requirements.txt is installed")


def _tree_size(path: Path) -> int:
    """Add up the files in a folder.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        int: The files in a folder.
    """
    total = 0
    if path.is_dir():
        for p in path.rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
            except OSError:
                pass
    return total


def check_data_size(root: Path) -> Check:
    """Report how much room data and backups take.

    Args:
        root (Path): Root directory to start from.

    Returns:
        Check: The ``Check``.
    """
    data, backups = root / "data", root / "data" / "backups"
    b = _tree_size(backups)
    d = _tree_size(data) - b
    return Check("data size", INFO, f"data {d / 1024 ** 2:.1f} MB, backups {b / 1024 ** 2:.1f} MB")


# ---------------------------------------------------------------------------
# Collecting and wording
# ---------------------------------------------------------------------------

def collect(root: Optional[Path] = None, probe_network: bool = True, deep: bool = False,
            now: Optional[datetime] = None) -> list[Check]:
    """Run every check for the status page.

    Args:
        root (Optional[Path]): Root directory to start from. Optional.
        probe_network (bool): Whether to try services over the network. Defaults to ``True``.
        deep (bool): Whether to look into the databases too, which takes longer. Defaults to
            ``False``.
        now (Optional[datetime]): Current time (injectable for tests). Optional.

    Returns:
        list[Check]: What was collected.
    """
    root = Path(root) if root else ROOT
    cfg = _load_config(root)
    now = now or datetime.now()
    checks: list[Check] = [_safe("config", lambda: check_config(root))]
    try:
        checks += check_databases(root, deep=deep)
    except Exception as exc:
        checks.append(Check("databases", WARN, f"the check itself failed ({type(exc).__name__})", "see the log"))
    checks.append(_safe("backups", lambda: check_backups(root, now, cfg)))
    try:
        checks += check_libraries()
    except Exception as exc:
        checks.append(Check("libraries", WARN, f"the check itself failed ({type(exc).__name__})", "see the log"))
    checks.append(_safe("ollama", lambda: check_ollama(cfg, probe=probe_network)))
    checks.append(_safe("google token", lambda: check_google_token(root)))
    checks.append(_safe("disk", lambda: check_disk(root)))
    checks.append(_safe("tax figures", lambda: check_tax_rules(now.date())))
    checks.append(_safe("nlu prompt", lambda: check_nlu_prompt(root, cfg)))
    checks.append(_safe("performance", check_performance))
    checks.append(_safe("python", check_python))
    checks.append(_safe("secrets", lambda: check_secrets(root)))
    checks.append(_safe("dependencies", lambda: check_dependencies(root)))
    checks.append(_safe("packages", check_packages))
    checks.append(_safe("data size", lambda: check_data_size(root)))
    return checks


def overall(checks: list[Check]) -> str:
    """Sum up all checks as ok, degraded or error.

    Args:
        checks (list[Check]): The results of the checks.

    Returns:
        str: The finished text.
    """
    worst = max((_RANK.get(c.state, 2) for c in checks), default=0)
    return {0: "ok", 1: "ok", 2: "degraded", 3: "error"}[worst]


def public_view(checks: list[Check]) -> dict:
    """What an unauthenticated endpoint or a spoken reply may show: no paths, database names or fixes.

    Args:
        checks (list[Check]): The results of the checks.

    Returns:
        dict: A dictionary with ``status`` and ``checks``.
    """
    def detail(c: Check) -> str:
        """Database names can appear after a ';' in these two checks; keep only the counts.

        Args:
            c (Check): The check.

        Returns:
            str: Database names can appear after a ';' in these two checks; keep only the counts.
        """
        return c.detail.split(";")[0].split(" FAILED")[0] if c.name in ("databases", "database integrity") else c.detail
    return {"status": overall(checks), "checks": [{"name": c.name, "state": c.state, "detail": detail(c)} for c in checks]}


def spoken_summary(checks: list[Check]) -> str:
    """Say in a sentence what isn't in order.

    Args:
        checks (list[Check]): The results of the checks.

    Returns:
        str: The finished text.
    """
    view = public_view(checks)
    bad = [c for c in view["checks"] if c["state"] in (WARN, ERROR)]
    if not bad:
        return f"Everything looks healthy: {len(checks)} checks passed or are only informational."
    head = "1 thing needs attention" if len(bad) == 1 else f"{len(bad)} things need attention"
    return head + ": " + "; ".join(f"{c['name']}: {c['detail']}" for c in bad) + "."


def format_report(checks: list[Check]) -> str:
    """Write the results of the checks, with how to repair what is wrong.

    Args:
        checks (list[Check]): The results of the checks.

    Returns:
        str: The formatted report.
    """
    mark = {OK: "OK  ", INFO: "info", WARN: "WARN", ERROR: "FAIL"}
    lines = [f"Hestia status: {overall(checks).upper()}"]
    for c in checks:
        lines.append(f"  [{mark.get(c.state, '?   ')}] {c.name:<18} {c.detail}")
        if c.fix and c.state in (WARN, ERROR):
            lines.append(f"  {'':<25} fix: {c.fix}")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    """Show the status from the command line; the exit code tells how bad it is.

    Args:
        argv (Optional[list[str]]): Command-line arguments (defaults to ``sys.argv``).

    Returns:
        int: The status from the command line.
    """
    ap = argparse.ArgumentParser(prog="python -m core.status", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-network", action="store_true", help="skip the Ollama probe")
    ap.add_argument("--deep", action="store_true", help="full integrity check of every database (slower)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    checks = collect(Path(a.root), probe_network=not a.no_network, deep=a.deep)
    if a.json:
        print(json.dumps({"status": overall(checks), "checks": [asdict(c) for c in checks]}, indent=1))
    else:
        print(format_report(checks))
    return {"ok": 0, "degraded": 1, "error": 2}[overall(checks)]


if __name__ == "__main__":
    sys.exit(main())
