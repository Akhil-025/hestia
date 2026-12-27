#!/usr/bin/env python3
"""
scripts/vault.py

Puts passwords and keys into Hestia's encrypted vault, and takes them out again in your terminal only.

    python scripts/vault.py put NAME ["what it is for"]     asks for the value without showing it
    python scripts/vault.py list | show NAME | drop NAME

In the config, write ``vault:NAME`` where the value belongs.
"""
from __future__ import annotations

import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    """The command line.

    Args:
        argv (list[str] | None): Arguments. Optional.

    Returns:
        int: The exit status.
    """
    from core.vault import Vault
    a = list(sys.argv[1:] if argv is None else argv)
    if not a or a[0] not in ("put", "list", "show", "drop") or a[0] != "list" and len(a) < 2:
        print(__doc__)
        return 2
    v = Vault(str(ROOT / "data/vault"))
    if a[0] == "put":
        value = getpass.getpass(f"{a[1]}: ") if sys.stdin.isatty() else sys.stdin.readline().rstrip("\n")
        v.put(a[1], value, " ".join(a[2:]))
        print(f"Stored. The key that opens the vault is in {v.where}.")
    elif a[0] == "list":
        for r in v.names():
            print(f"{r['name']}  {r['note']}")
    elif a[0] == "show":
        got = v.get(a[1])
        print(got if got is not None else "Nothing has that name.")
        return 0 if got is not None else 1
    else:
        print("Deleted." if v.drop(a[1]) else "Nothing has that name.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
