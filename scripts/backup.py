#!/usr/bin/env python3
"""
scripts/backup.py

Encrypted backups from the command line; also the way back on a new computer.

    python scripts/backup.py make [FOLDER]
    python scripts/backup.py phrase                 show the recovery phrase to write down
    python scripts/backup.py test FILE              can it be opened
    python scripts/backup.py restore FILE           stop Hestia first
"""
from __future__ import annotations

import getpass
import sys
import tempfile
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
    from core import data_export, safe_backup
    from core.vault import Vault
    a = list(sys.argv[1:] if argv is None else argv)
    if not a or a[0] not in ("make", "phrase", "test", "restore") or a[0] in ("test", "restore") and len(a) < 2:
        print(__doc__)
        return 2
    try:
        if a[0] in ("make", "phrase"):
            vault = Vault(str(ROOT / "data/vault"))
            words = vault.get("backup phrase")
            if not words:
                words = safe_backup.phrase()
                vault.put("backup phrase", words, "opens the encrypted backups")
            if a[0] == "phrase":
                print(f"{words}\nWrite it down and keep it away from this computer.")
            else:
                r = safe_backup.make(ROOT, Path(a[1]) if len(a) > 1 else ROOT / "data/exports/encrypted", words)
                print(f"{r['file']} ({r['mb']} MB), opened and checked.")
            return 0
        words = getpass.getpass("Recovery phrase: ") if sys.stdin.isatty() else sys.stdin.readline()
        if a[0] == "test":
            with tempfile.TemporaryDirectory() as tmp:
                safe_backup.unseal(Path(a[1]), Path(tmp) / "x.zip", words)
                print(data_export.verify(Path(tmp) / "x.zip").summary())
        else:
            safe_backup.restore(Path(a[1]), ROOT, words)
            print("Everything is back. Start Hestia.")
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
