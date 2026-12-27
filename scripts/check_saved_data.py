"""
scripts/check_saved_data.py

Find entries that earlier versions saved wrongly, and optionally repair them.

    python scripts/check_saved_data.py            # report only; changes nothing
    python scripts/check_saved_data.py --apply    # back up each database, then repair

Repairs (only where your own words are stored, so nothing is guessed):

* workouts saved as "general, 30 min" although you said "5k run, 28 minutes"
* moods that include the command ("log my mood: tired but okay")
* investments named after the request ("track bitcoin's price")

Listed for you to check, never changed: goals due on the last day of a month
("August 20th" used to become 31 August), goals with steps, and permissions that
differ from the default. Stop Hestia before using ``--apply``.
"""
from __future__ import annotations

import argparse
import calendar
import json
import shutil
import sqlite3
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _rows(path: Path, sql: str) -> list[sqlite3.Row]:
    """Read rows from a database, opened read-only.

    Args:
        path (Path): The database file.
        sql (str): The query.

    Returns:
        list[sqlite3.Row]: The rows; empty when the file or table doesn't exist.
    """
    from core import crypto_store
    if not path.is_file():
        return []
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    con.row_factory = crypto_store.DecryptingRow
    try:
        return con.execute(sql).fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        con.close()


def find_repairs(data: Path) -> list[dict]:
    """Entries that can be repaired from your own stored words.

    Args:
        data (Path): Hestia's data folder.

    Returns:
        list[dict]: ``db``, ``sql``, ``args`` and a readable ``what`` for each.
    """
    from modules.apollo.engine import _MOOD_LEAD_RE, _parse_duration, _parse_workout_text
    from modules.pluto.personal_finance import _clean_asset_name
    apollo, pluto = data / "apollo" / "apollo.db", data / "pluto" / "pluto.db"
    out = []
    for r in _rows(apollo, "SELECT id, type, duration, notes FROM workouts"):
        kind, minutes = _parse_workout_text(r["notes"])
        new_type = kind if kind and r["type"] == "general" else r["type"]
        spoken, err = _parse_duration(minutes) if minutes else (r["duration"], None)
        new_minutes = spoken if not err and r["duration"] == 30 else r["duration"]
        if (new_type, new_minutes) != (r["type"], r["duration"]):
            out.append({"db": apollo, "sql": "UPDATE workouts SET type = ?, duration = ? WHERE id = ?",
                        "args": (new_type, new_minutes, r["id"]),
                        "what": f"workout {r['id']}: {r['type']} {r['duration']} min -> {new_type} {new_minutes} min (\"{r['notes']}\")"})
    for r in _rows(apollo, "SELECT id, mood FROM mood_logs"):
        old = str(r["mood"] or "")
        new = _MOOD_LEAD_RE.sub("", old).strip()
        if new and new != old and "mood" in old.lower():
            out.append({"db": apollo, "sql": "UPDATE mood_logs SET mood = ? WHERE id = ?", "args": (new, r["id"]),
                        "what": f"mood {r['id']}: \"{old}\" -> \"{new}\""})
    for r in _rows(pluto, "SELECT id, name FROM investments"):
        old = str(r["name"] or "")
        new = _clean_asset_name(old)
        if new and new != old and old.lower().split()[0] in ("track", "watch", "follow", "monitor"):
            out.append({"db": pluto, "sql": "UPDATE investments SET name = ? WHERE id = ?", "args": (new, r["id"]),
                        "what": f"investment {r['id']}: \"{old}\" -> \"{new}\""})
    return out


def find_reviews(data: Path) -> list[str]:
    """Things worth a look that can't be repaired safely.

    Args:
        data (Path): Hestia's data folder.

    Returns:
        list[str]: One line each.
    """
    out = []
    try:
        goals = json.loads((data / "artemis_state.json").read_text(encoding="utf-8")).get("goals", {})
    except (OSError, ValueError):
        goals = {}
    for name, g in goals.items():
        try:
            due = date.fromisoformat(str(g.get("due_date"))[:10])
        except ValueError:
            due = None
        if due and due.day == calendar.monthrange(due.year, due.month)[1]:
            out.append(f"goal '{name}' is due {due}: right only if you gave a month without a day")
        steps = g.get("milestones") or []
        if steps:
            out.append(f"goal '{name}' has {len(steps)} steps (first: \"{steps[0].get('title', '')}\"): check you asked for them")
    try:
        levels = json.loads((data / "hecate" / "autonomy.json").read_text(encoding="utf-8")).get("levels", {})
    except (OSError, ValueError):
        levels = {}
    from core.autonomy import default_level
    for intent, level in levels.items():
        if level == int(default_level(intent)):
            continue                                        # the same as if you had never said anything
        label = intent.split("_", 1)[-1].replace("_", " ")
        out.append(f"Hestia has a saved permission for '{intent.replace('_', ' ')}': say \"ask me before {label}\" if you didn't give it")
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Report, and with ``--apply`` repair, wrongly saved entries.

    Args:
        argv (Optional[Sequence[str]]): Command-line arguments. Optional.

    Returns:
        int: 0.
    """
    ap = argparse.ArgumentParser(description="Find entries earlier versions saved wrongly.")
    ap.add_argument("--data", default=str(ROOT / "data"), help="data folder (default: data/)")
    ap.add_argument("--apply", action="store_true", help="back up the databases and repair")
    args = ap.parse_args(argv)
    data = Path(args.data)
    repairs, reviews = find_repairs(data), find_reviews(data)
    print(f"Can be repaired: {len(repairs)}")
    for r in repairs:
        print("  - " + r["what"])
    print(f"For you to check: {len(reviews)}")
    for line in reviews:
        print("  - " + line)
    if not repairs:
        return 0
    if not args.apply:
        print("\nNothing was changed. Stop Hestia, then run again with --apply to repair the first list.")
        return 0
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for db in sorted({r["db"] for r in repairs}):
        backup = db.with_name(f"{db.stem}.before_repair_{stamp}{db.suffix}")
        con = sqlite3.connect(db)
        try:
            con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            shutil.copy2(db, backup)
            with con:
                for r in repairs:
                    if r["db"] == db:
                        con.execute(r["sql"], r["args"])
        finally:
            con.close()
        print(f"Repaired {db.name}; the original is {backup.name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
