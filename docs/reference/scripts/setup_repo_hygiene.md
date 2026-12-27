# scripts/setup_repo_hygiene.py

[Source](../../../scripts/setup_repo_hygiene.py) · [Index](../README.md)

Fixes the mixed CRLF / LF line endings that make diffs noisy, without touching any behaviour.

    python scripts/setup_repo_hygiene.py                 # report files that mix endings, and say whether .gitattributes exists
    python scripts/setup_repo_hygiene.py --gitattributes # create .gitattributes if there is none (never overwrites yours)
    python scripts/setup_repo_hygiene.py --normalize     # show what would be rewritten (dry run)
    python scripts/setup_repo_hygiene.py --normalize --apply   # rewrite mixed files to their majority ending

After --gitattributes in a git checkout, `git add --renormalize .` makes git store one ending for every text file.

## count_endings

```python
count_endings(data: bytes) -> tuple[int, int]
```

(CRLF count, bare-LF count).

**Arguments**

- `data` (`bytes`): Input data.

**Returns**

- `tuple[int, int]`: The computed endings.

## iter_text_files

```python
iter_text_files(root: Path)
```

Go through the text files, without those of Git and packages.

**Arguments**

- `root` (`Path`): Root directory to start from.

**Yields**

- Each item in turn.

## mixed_files

```python
mixed_files(root: Path) -> list[tuple[Path, int, int]]
```

Find files with two kinds of line endings.

**Arguments**

- `root` (`Path`): Root directory to start from.

**Returns**

- `list[tuple[Path, int, int]]`: The entries, each a ``tuple``.

## tally

```python
tally(root: Path) -> dict[str, int]
```

How many text files use CRLF throughout, LF throughout, or a mix.

**Arguments**

- `root` (`Path`): Root directory to start from.

**Returns**

- `dict[str, int]`: A dictionary with ``crlf``, ``lf`` and ``mixed``.

## normalise

```python
normalise(path: Path, crlf: int, lf: int) -> str
```

Rewrite *path* so every line uses its majority ending. Returns 'crlf' or 'lf'.

**Arguments**

- `path` (`Path`): Where the file is.
- `crlf` (`int`): How many lines end in the Windows way.
- `lf` (`int`): How many lines end in the Unix way.

**Returns**

- `str`: The cleaned value.

## main

```python
main(argv=None, root: Path=ROOT) -> int
```

Set up the checks that run before each commit, and repair line endings.

**Arguments**

- `argv`: Command-line arguments (defaults to ``sys.argv``).
- `root` (`Path`): Root directory to start from. Defaults to ``ROOT``.

**Returns**

- `int`: The exit code: 0 when all went well.
