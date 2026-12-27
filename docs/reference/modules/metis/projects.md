# modules/metis/projects.py

[Source](../../../../modules/metis/projects.py) · [Index](../../README.md)

Writing projects: a report, a thesis chapter, an article, with a word target
and a date. Log words as you write ("wrote 800 words on the thesis report"),
and Metis tells you where you stand: words so far, what's left, and how many
words a day the date now asks for. Fiction projects (word sprints, stories)
are Orpheus's; this is for non-fiction writing.

Kept in ``projects.db`` next to Metis's database.

## _key

```python
_key(name: str) -> str
```

Normalise a project name.

**Arguments**

- `name` (`str`): The name.

**Returns**

- `str`: Lower-case, single-spaced.

## ProjectStore

```python
class ProjectStore
```

SQLite store of writing projects and words logged.

### ProjectStore.__init__

```python
__init__(db_path: str | Path) -> None
```

Open (and create) the store.

**Arguments**

- `db_path` (`str | Path`): SQLite file, or ``:memory:``.

### ProjectStore.start

```python
start(name: str, target_words: int=0, due: Optional[date]=None) -> dict
```

Start (or update) a project.

**Arguments**

- `name` (`str`): Project name.
- `target_words` (`int`): Word target. Defaults to ``0`` (none).
- `due` (`Optional[date]`): Deadline. Optional.

**Returns**

- `dict`: The project.

### ProjectStore.get

```python
get(name: str) -> Optional[dict]
```

Return a project with its words so far.

**Arguments**

- `name` (`str`): Project name.

**Returns**

- `Optional[dict]`: The project (``words`` included), or None.

### ProjectStore.active

```python
active() -> list[dict]
```

The projects you are working on.

**Returns**

- `list[dict]`: Projects with ``words``.

### ProjectStore.match

```python
match(words: str) -> Optional[dict]
```

The project a phrase refers to (the only active one when the phrase names none).

**Arguments**

- `words` (`str`): What you said.

**Returns**

- `Optional[dict]`: The project, or None.

### ProjectStore.log

```python
log(name: str, words: int, day: Optional[date]=None) -> Optional[dict]
```

Add words written to a project.

**Arguments**

- `name` (`str`): Project name.
- `words` (`int`): Words written.
- `day` (`Optional[date]`): The day it is about. Optional.

**Returns**

- `Optional[dict]`: The project after logging, or None when it doesn't exist.

## status_line

```python
status_line(p: dict, today: date) -> str
```

Where a project stands, in one sentence.

**Arguments**

- `p` (`dict`): A project with ``words``.
- `today` (`date`): The day that counts as today.

**Returns**

- `str`: The sentence.
