#!/usr/bin/env python3
"""
scripts/freeze_lock.py

Writes requirements.lock: the exact version of every package in requirements.txt and everything they pull in, as installed in
THIS environment. requirements.txt is left alone (it stays the human-edited list of what Hestia wants); the lock records what is
known to work, so a fresh install can be reproduced and a surprise upgrade (a new pandas, chromadb, numpy ...) is noticed.

    python scripts/freeze_lock.py            # write requirements.lock from the current environment
    python scripts/freeze_lock.py --check    # exit 1 if the environment has drifted from requirements.lock
    pip install -r requirements.lock         # reproduce it elsewhere (use a venv)

Run it on the machine where Hestia works, after a green test run, so the lock describes a working setup.
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from importlib import metadata
from pathlib import Path
from typing import Callable, Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def norm(name: str) -> str:
    """Write a package's name in the usual form.

    Args:
        name (str): Name to use.

    Returns:
        str: A package's name in the usual form.
    """
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_requirement_names(text: str) -> list[str]:
    """Package names from requirements.txt text; ignores comments, blank lines, options (-r, -e, --index-url) and URLs.

    Args:
        text (str): The text to work on.

    Returns:
        list[str]: The parsed requirement names.
    """
    out: list[str] = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-") or "://" in line:
            continue
        m = _NAME.match(line)
        if m:
            out.append(norm(m.group(1)))
    return sorted(set(out))


def _dep_name(requirement: str) -> Optional[str]:
    """Name of a dependency from a metadata line, or None if it is only needed for an optional extra.

    Args:
        requirement (str): The line that names a package.

    Returns:
        Optional[str]: Name of a dependency from a metadata line, or None if it is only needed for
            an optional extra.
    """
    spec, _, marker = requirement.partition(";")
    if "extra" in marker:
        return None
    m = _NAME.match(spec)
    return norm(m.group(1)) if m else None


def closure(names: Iterable[str], get_version: Callable[[str], Optional[str]],
            get_requires: Callable[[str], list[str]]) -> tuple[dict[str, str], list[str]]:
    """Every installed package reachable from *names*, with versions, plus the names that are not installed.

    Args:
        names (Iterable[str]): The names.
        get_version (Callable[[str], Optional[str]]): Says which version is installed; for tests.
        get_requires (Callable[[str], list[str]]): Says what a package needs; for tests.

    Returns:
        tuple[dict[str, str], list[str]]: Every installed package reachable from *names*, with
            versions, plus the names that are not installed.
    """
    found: dict[str, str] = {}
    missing: list[str] = []
    todo = list(names)
    seen: set[str] = set()
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        v = get_version(n)
        if v is None:
            missing.append(n)
            continue
        found[n] = v
        for r in get_requires(n):
            d = _dep_name(r)
            if d and d not in seen:
                todo.append(d)
    return dict(sorted(found.items())), sorted(missing)


def installed_version(name: str) -> Optional[str]:
    """The version of a package; None when it isn't installed.

    Args:
        name (str): Name to use.

    Returns:
        Optional[str]: The version of a package; None when it isn't installed.
    """
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def installed_requires(name: str) -> list[str]:
    """What a package needs.

    Args:
        name (str): Name to use.

    Returns:
        list[str]: What a package needs.
    """
    try:
        return list(metadata.requires(name) or [])
    except metadata.PackageNotFoundError:
        return []


def render(found: dict[str, str], missing: list[str], today: Optional[date] = None) -> str:
    """Write the list of exact versions.

    Args:
        found (dict[str, str]): The versions that were found.
        missing (list[str]): The packages that aren't installed.
        today (Optional[date]): Today's date (injectable for tests). Optional.

    Returns:
        str: The list of exact versions.
    """
    head = [f"# requirements.lock - generated {today or date.today()} by scripts/freeze_lock.py on Python {sys.version.split()[0]}",
            "# Exact versions from the environment where Hestia was last known to work. Regenerate after a green test run."]
    if missing:
        head.append("# In requirements.txt but not installed when this was written: " + ", ".join(missing))
    return "\n".join(head + [f"{n}=={v}" for n, v in found.items()]) + "\n"


def parse_lock(text: str) -> dict[str, str]:
    """Read the list of exact versions.

    Args:
        text (str): The text to work on.

    Returns:
        dict[str, str]: The parsed lock.
    """
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "==" in line:
            n, v = line.split("==", 1)
            out[norm(n)] = v.strip()
    return out


def drift(locked: dict[str, str], current: dict[str, str]) -> dict[str, list]:
    """Say what changed since the list was written.

    Args:
        locked (dict[str, str]): The versions in the list.
        current (dict[str, str]): The versions that are installed.

    Returns:
        dict[str, list]: A dictionary with ``changed``, ``missing`` and ``new``.
    """
    return {
        "changed": sorted(f"{n}: {locked[n]} -> {current[n]}" for n in set(locked) & set(current) if locked[n] != current[n]),
        "missing": sorted(set(locked) - set(current)),
        "new": sorted(set(current) - set(locked)),
    }


def main(argv=None, get_version=installed_version, get_requires=installed_requires) -> int:
    """Write or check the list of exact versions.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).
        get_version: Says which version is installed; for tests. Defaults to ``installed_version``.
        get_requires: Says what a package needs; for tests. Defaults to ``installed_requires``.

    Returns:
        int: The exit code: 0 when all went well.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--requirements", default=str(ROOT / "requirements.txt"))
    ap.add_argument("--lock", default=str(ROOT / "requirements.lock"))
    args = ap.parse_args(argv)
    names = parse_requirement_names(Path(args.requirements).read_text(encoding="utf-8"))
    found, missing = closure(names, get_version, get_requires)
    lock = Path(args.lock)
    if args.check:
        if not lock.exists():
            print(f"{lock.name} does not exist; run without --check first")
            return 1
        d = drift(parse_lock(lock.read_text(encoding="utf-8")), found)
        for k, rows in d.items():
            if rows:
                print(f"{k}: " + "; ".join(rows))
        return 1 if (d["changed"] or d["missing"]) else 0
    lock.write_text(render(found, missing), encoding="utf-8")
    print(f"wrote {lock} with {len(found)} packages" + (f" ({len(missing)} from requirements.txt not installed: {', '.join(missing)})" if missing else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
