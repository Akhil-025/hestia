#!/usr/bin/env python3
"""
scripts/update_intent_snapshot.py

Maintains tests/snapshots/intent_snapshot.json: every intent Hecate can route, and the module it routes to.
tests/test_intent_snapshot.py fails if any intent in the snapshot disappears or moves to another module, so a
refactor can't silently remove a feature. New intents are always allowed; run this script to record them.

    python scripts/update_intent_snapshot.py            # add new intents, keep everything already recorded
    python scripts/update_intent_snapshot.py --check    # exit 1 if the registry and snapshot differ
    python scripts/update_intent_snapshot.py --allow-removal   # also drop intents that no longer exist (deliberate!)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "tests" / "snapshots" / "intent_snapshot.json"
VERSION_FILE = ROOT / "tests" / "snapshots" / "registry_version.txt"


def current_registry(root: Path = ROOT) -> dict[str, str]:
    """The intents as they are now.

    Args:
        root (Path): Root directory to start from. Defaults to ``ROOT``.

    Returns:
        dict[str, str]: The intents as they are now.
    """
    sys.path.insert(0, str(root))
    from modules.hecate.intent_registry import INTENT_MODULE_MAP
    return dict(sorted(INTENT_MODULE_MAP.items()))


def current_version(root: Path = ROOT) -> str:
    """The present version of the registry.

    Args:
        root (Path): Root directory to start from. Defaults to ``ROOT``.

    Returns:
        str: The present version of the registry.
    """
    sys.path.insert(0, str(root))
    from modules.hecate.intent_registry import REGISTRY_VERSION
    return REGISTRY_VERSION


def load_snapshot(path: Path = SNAPSHOT) -> dict[str, str]:
    """Read the snapshot that the tests compare with.

    Args:
        path (Path): Filesystem path to work on. Defaults to ``SNAPSHOT``.

    Returns:
        dict[str, str]: The snapshot that the tests compare with.
    """
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def diff(snapshot: dict[str, str], registry: dict[str, str]) -> dict[str, list]:
    """Name the intents that were added, removed or moved.

    Args:
        snapshot (dict[str, str]): The intents as they were.
        registry (dict[str, str]): The intents as they are now.

    Returns:
        dict[str, list]: A dictionary with ``added``, ``removed`` and ``moved``.
    """
    return {
        "added": sorted(set(registry) - set(snapshot)),
        "removed": sorted(set(snapshot) - set(registry)),
        "moved": sorted(i for i in set(snapshot) & set(registry) if snapshot[i] != registry[i]),
    }


def main(argv=None) -> int:
    """Bring the snapshot up to date after an intended change.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).

    Returns:
        int: The exit code: 0 when all went well.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only report; exit 1 if anything differs")
    ap.add_argument("--allow-removal", action="store_true", help="drop intents that no longer exist")
    ap.add_argument("--snapshot", default=str(SNAPSHOT))
    args = ap.parse_args(argv)
    path = Path(args.snapshot)
    snap, reg = load_snapshot(path), current_registry()
    d = diff(snap, reg)
    for k in ("added", "removed", "moved"):
        if d[k]:
            print(f"{k}: {', '.join(d[k])}")
    if args.check:
        return 1 if any(d.values()) else 0
    if (d["removed"] or d["moved"]) and not args.allow_removal:
        print("Refusing to update: intents were removed or moved. If that is deliberate, re-run with --allow-removal.")
        return 1
    new = dict(snap)
    new.update({i: reg[i] for i in d["added"]})
    for i in d["moved"]:
        new[i] = reg[i]
    for i in d["removed"]:
        new.pop(i, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(sorted(new.items())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if path == SNAPSHOT:
        VERSION_FILE.write_text(current_version() + "\n", encoding="utf-8")
    print(f"snapshot has {len(new)} intents (REGISTRY_VERSION {current_version()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
