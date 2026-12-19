"""
scripts/build_manifests.py

Refresh the generated parts of every module's ``manifest.yaml`` (intents,
published and subscribed events, autonomy defaults, the list of tables) and
regenerate ``config/ownership.yaml``.

    python scripts/build_manifests.py           # update the files
    python scripts/build_manifests.py --check   # exit 1 if anything is out of date

Hand-written fields (domain, owned nouns, table nouns, queries, jobs, health
checks) are kept. A new table gets the noun ``unassigned`` until you fill it
in; the boundary tests refuse that.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import manifest as mf  # noqa: E402


def refreshed(module: str) -> mf.Manifest:
    """Return *module*'s manifest with its generated fields brought up to date.

    Args:
        module (str): Module name.

    Returns:
        mf.Manifest: The refreshed manifest (not yet written).
    """
    man = mf.find_manifest(module) or mf.Manifest(module=module, path=mf.manifest_path(module))
    for key, value in mf.generated_fields(module).items():
        setattr(man, key, value)
    scanned = mf.scan_tables(module)
    man.tables = {t: man.tables.get(t, "unassigned") for t in sorted(scanned) if t not in man.legacy_tables}
    man.legacy_tables = {t: o for t, o in sorted(man.legacy_tables.items()) if t in scanned}
    declared = mf.scan_query_docs(module)
    known = {q["name"]: q for q in man.queries_exposed}
    man.queries_exposed = [known.get(name) or {"name": name, "description": doc, "version": 1}
                           for name, doc in sorted(declared.items())]
    return man


def main(argv=None) -> int:
    """Update or check the manifests and the ownership map.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``). Optional.

    Returns:
        int: 0 when everything is (now) up to date, 1 when ``--check`` found differences.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="report differences instead of writing")
    args = ap.parse_args(argv)
    stale = []
    manifests = {}
    for module in mf.MODULE_DIRS:
        man = refreshed(module)
        manifests[module] = man
        current = mf.find_manifest(module)
        if current is None or current.to_doc() != man.to_doc():
            stale.append(str(man.path.relative_to(ROOT)))
            if not args.check:
                mf.save(man)
    own_path = ROOT / "config" / "ownership.yaml"
    text = mf.ownership_text(manifests)
    if not own_path.exists() or own_path.read_text(encoding="utf-8") != text:
        stale.append("config/ownership.yaml")
        if not args.check:
            own_path.write_text(text, encoding="utf-8")
    if args.check:
        if stale:
            print("Out of date (run python scripts/build_manifests.py):\n  " + "\n  ".join(stale))
            return 1
        print("Manifests and ownership map are up to date.")
        return 0
    print(f"Updated {len(stale)} file(s)." if stale else "Nothing to update.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
