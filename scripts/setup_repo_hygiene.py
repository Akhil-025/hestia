#!/usr/bin/env python3
"""
scripts/setup_repo_hygiene.py

Fixes the mixed CRLF / LF line endings that make diffs noisy, without touching any behaviour.

    python scripts/setup_repo_hygiene.py                 # report files that mix endings, and say whether .gitattributes exists
    python scripts/setup_repo_hygiene.py --gitattributes # create .gitattributes if there is none (never overwrites yours)
    python scripts/setup_repo_hygiene.py --normalize     # show what would be rewritten (dry run)
    python scripts/setup_repo_hygiene.py --normalize --apply   # rewrite mixed files to their majority ending

After --gitattributes in a git checkout, `git add --renormalize .` makes git store one ending for every text file.
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".md", ".txt", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini", ".html", ".css", ".js", ".sh", ".bat", ".sql"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", "static", "data", "venv", ".venv", "backups",
             ".upgrade_backups", "hestia_upgrade"}

GITATTRIBUTES = """# Normalise line endings: git stores LF, your editor keeps whatever is native to your OS.
* text=auto

# Never touch binary files.
*.png binary
*.jpg binary
*.jpeg binary
*.gif binary
*.ico binary
*.pdf binary
*.zip binary
*.db binary
*.sqlite binary
*.wav binary
*.mp3 binary
*.onnx binary
"""


def count_endings(data: bytes) -> tuple[int, int]:
    """(CRLF count, bare-LF count).

    Args:
        data (bytes): Input data.

    Returns:
        tuple[int, int]: The computed endings.
    """
    crlf = data.count(b"\r\n")
    return crlf, data.count(b"\n") - crlf


def iter_text_files(root: Path):
    """Go through the text files, without those of Git and packages.

    Args:
        root (Path): Root directory to start from.

    Yields:
        Each item in turn.
    """
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES and not (set(p.relative_to(root).parts[:-1]) & SKIP_DIRS):
            yield p


def mixed_files(root: Path) -> list[tuple[Path, int, int]]:
    """Find files with two kinds of line endings.

    Args:
        root (Path): Root directory to start from.

    Returns:
        list[tuple[Path, int, int]]: The entries, each a ``tuple``.
    """
    out = []
    for p in iter_text_files(root):
        try:
            data = p.read_bytes()
        except OSError:
            continue
        crlf, lf = count_endings(data)
        if crlf and lf:
            out.append((p, crlf, lf))
    return out


def tally(root: Path) -> dict[str, int]:
    """How many text files use CRLF throughout, LF throughout, or a mix.

    Args:
        root (Path): Root directory to start from.

    Returns:
        dict[str, int]: A dictionary with ``crlf``, ``lf`` and ``mixed``.
    """
    t = {"crlf": 0, "lf": 0, "mixed": 0}
    for p in iter_text_files(root):
        try:
            crlf, lf = count_endings(p.read_bytes())
        except OSError:
            continue
        if crlf and lf:
            t["mixed"] += 1
        elif crlf:
            t["crlf"] += 1
        elif lf:
            t["lf"] += 1
    return t


def normalise(path: Path, crlf: int, lf: int) -> str:
    """Rewrite *path* so every line uses its majority ending. Returns 'crlf' or 'lf'.

    Args:
        path (Path): Where the file is.
        crlf (int): How many lines end in the Windows way.
        lf (int): How many lines end in the Unix way.

    Returns:
        str: The cleaned value.
    """
    data = path.read_bytes()
    target = "crlf" if crlf >= lf else "lf"
    text = data.replace(b"\r\n", b"\n")
    if target == "crlf":
        text = text.replace(b"\n", b"\r\n")
    path.write_bytes(text)
    return target


def main(argv=None, root: Path = ROOT) -> int:
    """Set up the checks that run before each commit, and repair line endings.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).
        root (Path): Root directory to start from. Defaults to ``ROOT``.

    Returns:
        int: The exit code: 0 when all went well.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gitattributes", action="store_true")
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--apply", action="store_true", help="with --normalize: actually rewrite the files")
    args = ap.parse_args(argv)
    ga = root / ".gitattributes"
    if args.gitattributes:
        if ga.exists():
            print(".gitattributes already exists; left unchanged. Make sure it has a `* text=auto` line.")
        else:
            ga.write_text(GITATTRIBUTES, encoding="utf-8")
            print("created .gitattributes. In a git checkout now run: git add --renormalize .")
    files = mixed_files(root)
    if args.normalize:
        for p, crlf, lf in files:
            tgt = "crlf" if crlf >= lf else "lf"
            if args.apply:
                normalise(p, crlf, lf)
            print(f"{'rewrote' if args.apply else 'would rewrite'} {p.relative_to(root)} to {tgt} ({crlf} CRLF, {lf} LF)")
        if not args.apply and files:
            print("dry run: nothing changed. Add --apply to rewrite.")
        return 0
    if not args.gitattributes:
        print(f".gitattributes: {'present' if ga.exists() else 'missing (run with --gitattributes)'}")
        t = tally(root)
        print(f"text files: {t['crlf']} use CRLF, {t['lf']} use LF, {t['mixed']} mix both in the same file")
        print(f"{len(files)} text file(s) mix CRLF and LF" + (":" if files else "."))
        for p, crlf, lf in files[:40]:
            print(f"  {p.relative_to(root)}: {crlf} CRLF, {lf} LF")
        if len(files) > 40:
            print(f"  ... and {len(files) - 40} more")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
