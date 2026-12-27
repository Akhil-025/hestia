# modules/hephaestus/repo_summary.py

[Source](../../../../modules/hephaestus/repo_summary.py) · [Index](../../README.md)

Local code-repository summary for Hephaestus.

Point it at a folder and get the shape of the project: languages and size,
where the code lives, entry points and manifests, how much of it has tests,
and a short list of things worth a look.

The scan is deterministic and offline. Every number can be checked, and the
summary holds only names, counts and line numbers, never file *content*. What
it looks for depends on the language:

* Python: very long functions, files that don't parse, bare ``except:``,
  ``eval``/``exec`` calls and mutable default arguments (parsed with ``ast``).
* JavaScript/TypeScript, Go and Rust: very long functions (found by brace
  matching after comments and strings are blanked out), plus empty ``catch``
  blocks, ``eval``, ``any``/``@ts-ignore`` (TS), ``panic`` (Go) and
  ``unwrap``/``unsafe`` (Rust). These are heuristics, not a parser: a file
  whose braces don't balance after blanking is skipped for function lengths
  rather than guessed at.
* Every language: TODO/FIXME markers, long files, test ratio.
* Dependencies: package counts from requirements.txt, package.json, go.mod
  and Cargo.toml, and how many Python requirements are unpinned.

``build_review_prompt`` builds the *optional* LLM review (see the engine's
``repo_review`` setting). That is the one path that reads file content, and
only a few redacted, size-capped excerpts of the files the scan flagged.

It never follows symlinks, skips dependency/build folders, and caps how much
it reads, so pointing it at a huge folder is safe (``truncated`` says so when a
cap was hit).

## _is_test_file

```python
_is_test_file(rel: str) -> bool
```

Return whether test file.

**Arguments**

- `rel` (`str`): The file's place in the folder.

**Returns**

- `bool`: True if test file, otherwise False.

## _python_findings

```python
_python_findings(source: str, rel: str, out: dict[str, Any]) -> None
```

Note functions without explanation, broad error handling and other weak points.

**Arguments**

- `source` (`str`): Where the data came from.
- `rel` (`str`): The file's place in the folder.
- `out` (`dict[str, Any]`): Where to write the output.

## _blank_noncode

```python
_blank_noncode(source: str, lang: str) -> str
```

Return *source* with comments and the insides of string literals
replaced by spaces (newlines kept), so braces and keywords in them can't
confuse brace matching. Line numbers and offsets are preserved.

Handles ``//`` and ``/* */`` comments and ``'``, ``"`` and backtick strings.
In Rust a ``'`` is a string delimiter only when it closes within a few
characters (``'x'``, ``'\n'``), since ``'a`` is a lifetime. A JavaScript
regex literal containing a quote can still fool this; the caller treats an
unbalanced result as "can't tell" and skips function lengths for the file.

**Arguments**

- `source` (`str`): Where the data came from.
- `lang` (`str`): Language code.

**Returns**

- `str`: The text.

## _rust_char_at

```python
_rust_char_at(source: str, i: int) -> bool
```

True if the ``'`` at *i* starts a Rust char literal rather than a lifetime.

**Arguments**

- `source` (`str`): Where the data came from.
- `i` (`int`): The place in the text.

**Returns**

- `bool`: True if the ``'`` at *i* starts a Rust char literal rather than a lifetime, otherwise
  False.

## _brace_function_lengths

```python
_brace_function_lengths(clean: str, lang: str) -> Optional[list[tuple[int, int, str]]]
```

``[(length_in_lines, start_line, name), ...]`` for each function found
in comment/string-blanked source, or None if the braces don't balance.

**Arguments**

- `clean` (`str`): The source without comments and texts.
- `lang` (`str`): Language code.

**Returns**

- `Optional[list[tuple[int, int, str]]]`: The entries, each a ``tuple``.

## _brace_findings

```python
_brace_findings(source: str, rel: str, lang: str, out: dict[str, Any], is_test: bool) -> None
```

JavaScript/TypeScript, Go and Rust findings (see the module docstring).

**Arguments**

- `source` (`str`): Where the data came from.
- `rel` (`str`): The file's place in the folder.
- `lang` (`str`): Language code.
- `out` (`dict[str, Any]`): Where to write the output.
- `is_test` (`bool`): Whether the file holds tests, which are judged less strictly.

## _dependency_counts

```python
_dependency_counts(root: str, manifests: list[str]) -> dict[str, dict[str, int]]
```

Package counts from the manifests found near the top of the project.
Only counts are returned, never package names or versions.

**Arguments**

- `root` (`str`): Root directory to start from.
- `manifests` (`list[str]`): The files that name a project's packages.

**Returns**

- `dict[str, dict[str, int]]`: What was collected, with ``str`` keys.

## summarize_repo

```python
summarize_repo(path: str) -> dict[str, Any]
```

Scan *path* and return a plain dict (see ``format_summary``).

Raises ``NotADirectoryError`` if *path* isn't a directory.

**Arguments**

- `path` (`str`): The project's folder.

**Returns**

- `dict[str, Any]`: The text.

**Raises**

- `NotADirectoryError`: If ``not os.path.isdir(root)``.

## format_summary

```python
format_summary(s: dict[str, Any], name: str='') -> str
```

Short spoken-style summary of a ``summarize_repo`` result.

**Arguments**

- `s` (`dict[str, Any]`): What was found out about the project.
- `name` (`str`): Name to use. Defaults to ``''``.

**Returns**

- `str`: The formatted summary.

## _redact

```python
_redact(line: str) -> str
```

Blank a line that looks like it assigns a secret.

**Arguments**

- `line` (`str`): One line of text.

**Returns**

- `str`: Blank a line that looks like it assigns a secret.

## _review_files

```python
_review_files(root: str, summary: dict[str, Any], max_files: int) -> list[str]
```

Relative paths worth showing a reviewer, most interesting first: entry
points, then files the scan flagged. Always inside *root*.

**Arguments**

- `root` (`str`): Always inside *root*.
- `summary` (`dict[str, Any]`): What was found out about the project.
- `max_files` (`int`): Maximum files.

**Returns**

- `list[str]`: Relative paths worth showing a reviewer, most interesting first: entry points,
  then files the scan flagged.

## build_review_prompt

```python
build_review_prompt(summary: dict[str, Any], max_chars: int=6000, max_files: int=4) -> str
```

Prompt asking a local model to review a project from its scan result
plus short excerpts of the files the scan flagged.

Only the first ``_MAX_REVIEW_FILE_LINES`` lines of at most *max_files*
files are included, lines that look like they assign a secret are removed,
and the whole prompt is cut to *max_chars*. The model is told the scan
numbers are measured facts and to say so when it is guessing.

**Arguments**

- `summary` (`dict[str, Any]`): What was found out about the project.
- `max_chars` (`int`): How many characters at most. Defaults to ``6000``.
- `max_files` (`int`): Maximum files. Defaults to ``4``.

**Returns**

- `str`: Prompt asking a local model to review a project from its scan result plus short
  excerpts of the files the scan flagged.
