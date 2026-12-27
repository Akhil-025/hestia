# modules/hephaestus/software_skills.py

[Source](../../../../modules/hephaestus/software_skills.py) · [Index](../../README.md)

Looks after code: a map of a repository, a review of its weak spots, known vulnerabilities in what it depends on, a list of
those parts (SBOM), and running a piece of Python shut away from your files.

## root

```python
root(text: str) -> Path
```

The project a sentence means.

**Arguments**

- `text` (`str`): The sentence.

**Returns**

- `Path`: Its folder; Hestia's own for "your code" and "hestia".

**Raises**

- `ValueError`: When it can't be found.

## sources

```python
sources(top: Path, ending: str='.py') -> Iterator[Path]
```

The source files of a project.

**Arguments**

- `top` (`Path`): Its folder.
- `ending` (`str`): The file ending, such as ``.py``. Defaults to ``'.py'``.

**Yields**

- `Path`: Each file.

## tree

```python
tree(p: Path) -> ast.Module | None
```

A parsed file.

**Arguments**

- `p` (`Path`): The file.

**Returns**

- `ast.Module | None`: The tree; None when it isn't valid Python.

## circles

```python
circles(uses: dict[str, set[str]]) -> list[list[str]]
```

Groups of files that need each other in a circle (Tarjan's strongly connected components).

**Arguments**

- `uses` (`dict[str, set[str]]`): Which file imports which.

**Returns**

- `list[list[str]]`: The groups with more than one file.

## repo_map

```python
repo_map(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

What a Python project consists of, what depends on what, or where a function is used.

Say, for example: "map your code".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request with the folder.
- `m` (`dict`): ``fn``, a function to look for.

**Returns**

- `tuple[str, dict]`: What a Python project consists of, what depends on what, or where a
  function is used.

## review

```python
review(p: Path, t: ast.Module) -> list[tuple[int, str, str]]
```

Weak spots in one file.

**Arguments**

- `p` (`Path`): The file.
- `t` (`ast.Module`): Its tree.

**Returns**

- `list[tuple[int, str, str]]`: Line, weight (``high``, ``medium``, ``low``) and what it is.

## code_review

```python
code_review(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Bugs, risky constructs and hard-to-read places in Python code.

Say, for example: "review your code".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request with a file or folder.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The findings, most serious first.

## parts

```python
parts(top: Path) -> list[dict]
```

What a project depends on, with versions where they are known.

**Arguments**

- `top` (`Path`): Its folder.

**Returns**

- `list[dict]`: ``name``, ``version``, ``eco`` (PyPI or npm) and ``pinned``.

## advisories

```python
advisories(rows: list[dict], opener: Any=None) -> dict[str, list[dict]]
```

Known vulnerabilities, from the open database osv.dev. Only package names and versions are sent.

**Arguments**

- `rows` (`list[dict]`): From ``parts``.
- `opener` (`Any`): Sends a request; the standard library's when omitted.

**Returns**

- `dict[str, list[dict]]`: Package to ``id``, ``what``, ``severity`` and ``fixed``.

**Raises**

- `ValueError`: When it can't be reached.

## dependency_check

```python
dependency_check(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Known vulnerabilities in the packages a project uses.

Say, for example: "check your dependencies".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request with a folder, or "your dependencies".
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The vulnerable packages and the version that repairs them.

## sbom

```python
sbom(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

A list of a project's parts in the CycloneDX format.

Say, for example: "make an sbom for hestia".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request with a folder; Hestia's own without one.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The file.

## run_code

```python
run_code(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Run Python shut away from your files and the network.

Say, for example: "run this code in the sandbox: print(2**10)".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request; line breaks are kept.
- `m` (`dict`): ``code`` or ``file``.

**Returns**

- `tuple[str, dict]`: The output and any files it made.
