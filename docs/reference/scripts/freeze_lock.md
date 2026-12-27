# scripts/freeze_lock.py

[Source](../../../scripts/freeze_lock.py) · [Index](../README.md)

Writes requirements.lock: the exact version of every package in requirements.txt and everything they pull in, as installed in
THIS environment. requirements.txt is left alone (it stays the human-edited list of what Hestia wants); the lock records what is
known to work, so a fresh install can be reproduced and a surprise upgrade (a new pandas, chromadb, numpy ...) is noticed.

    python scripts/freeze_lock.py            # write requirements.lock from the current environment
    python scripts/freeze_lock.py --check    # exit 1 if the environment has drifted from requirements.lock
    pip install -r requirements.lock         # reproduce it elsewhere (use a venv)

Run it on the machine where Hestia works, after a green test run, so the lock describes a working setup.

## norm

```python
norm(name: str) -> str
```

Write a package's name in the usual form.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `str`: A package's name in the usual form.

## parse_requirement_names

```python
parse_requirement_names(text: str) -> list[str]
```

Package names from requirements.txt text; ignores comments, blank lines, options (-r, -e, --index-url) and URLs.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[str]`: The parsed requirement names.

## _dep_name

```python
_dep_name(requirement: str) -> Optional[str]
```

Name of a dependency from a metadata line, or None if it is only needed for an optional extra.

**Arguments**

- `requirement` (`str`): The line that names a package.

**Returns**

- `Optional[str]`: Name of a dependency from a metadata line, or None if it is only needed for
  an optional extra.

## closure

```python
closure(names: Iterable[str], get_version: Callable[[str], Optional[str]], get_requires: Callable[[str], list[str]]) -> tuple[dict[str, str], list[str]]
```

Every installed package reachable from *names*, with versions, plus the names that are not installed.

**Arguments**

- `names` (`Iterable[str]`): The names.
- `get_version` (`Callable[[str], Optional[str]]`): Says which version is installed; for tests.
- `get_requires` (`Callable[[str], list[str]]`): Says what a package needs; for tests.

**Returns**

- `tuple[dict[str, str], list[str]]`: Every installed package reachable from *names*, with
  versions, plus the names that are not installed.

## installed_version

```python
installed_version(name: str) -> Optional[str]
```

The version of a package; None when it isn't installed.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Optional[str]`: The version of a package; None when it isn't installed.

## installed_requires

```python
installed_requires(name: str) -> list[str]
```

What a package needs.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `list[str]`: What a package needs.

## render

```python
render(found: dict[str, str], missing: list[str], today: Optional[date]=None) -> str
```

Write the list of exact versions.

**Arguments**

- `found` (`dict[str, str]`): The versions that were found.
- `missing` (`list[str]`): The packages that aren't installed.
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `str`: The list of exact versions.

## parse_lock

```python
parse_lock(text: str) -> dict[str, str]
```

Read the list of exact versions.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `dict[str, str]`: The parsed lock.

## drift

```python
drift(locked: dict[str, str], current: dict[str, str]) -> dict[str, list]
```

Say what changed since the list was written.

**Arguments**

- `locked` (`dict[str, str]`): The versions in the list.
- `current` (`dict[str, str]`): The versions that are installed.

**Returns**

- `dict[str, list]`: A dictionary with ``changed``, ``missing`` and ``new``.

## main

```python
main(argv=None, get_version=installed_version, get_requires=installed_requires) -> int
```

Write or check the list of exact versions.

**Arguments**

- `argv`: Command-line arguments (defaults to ``sys.argv``).
- `get_version`: Says which version is installed; for tests. Defaults to ``installed_version``.
- `get_requires`: Says what a package needs; for tests. Defaults to ``installed_requires``.

**Returns**

- `int`: The exit code: 0 when all went well.
