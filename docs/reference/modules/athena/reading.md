# modules/athena/reading.py

[Source](../../../../modules/athena/reading.py) · [Index](../../README.md)

Two things about your library that the index alone can't tell you:

* **Reading state.** Which documents you are reading, have finished or put
  aside, how far you got (a page or a percentage), and when you last opened
  them. "What am I reading?", "I'm on page 40 of the fuel cell review",
  "mark the PEM paper as read".
* **Disagreements.** "Do my documents disagree about membrane humidification?"
  Athena pulls the passages on that topic from several documents and asks the
  model to point out claims that conflict, each with the file it came from.
  A disagreement is only reported between two different documents, and only
  with the passages quoted, so you can check it yourself.

## _now

```python
_now() -> str
```

Return the current UTC time as ISO text.

**Returns**

- `str`: The time.

## ReadingStore

```python
class ReadingStore
```

SQLite store of what you are reading.

### ReadingStore.__init__

```python
__init__(db_path: str | Path) -> None
```

Open (and create) the store.

**Arguments**

- `db_path` (`str | Path`): SQLite file, or ``:memory:``.

### ReadingStore.set

```python
set(file_name: str, state: Optional[str]=None, page: Optional[int]=None, percent: Optional[float]=None, note: str='') -> dict
```

Update one document's reading state.

**Arguments**

- `file_name` (`str`): The document.
- `state` (`Optional[str]`): One of ``STATES``. Optional; a page or percent alone means "reading".
- `page` (`Optional[int]`): Page you are on. Optional.
- `percent` (`Optional[float]`): How far, 0 to 100. Optional; 100 marks it read.
- `note` (`str`): A short note. Defaults to ``''``.

**Returns**

- `dict`: The stored state.

### ReadingStore.get

```python
get(file_name: str) -> Optional[dict]
```

Return one document's state.

**Arguments**

- `file_name` (`str`): The document.

**Returns**

- `Optional[dict]`: The row, or None.

### ReadingStore.all

```python
all() -> list[dict]
```

Return every tracked document, most recently updated first.

**Returns**

- `list[dict]`: Rows.

## match_file

```python
match_file(name: str, files: list[str]) -> Optional[str]
```

Find the library file a spoken name refers to ("the PEM review" -> ``pem_review_2023.pdf``).

**Arguments**

- `name` (`str`): What you called it.
- `files` (`list[str]`): Library file names.

**Returns**

- `Optional[str]`: The file, or None when nothing (or more than one thing) matches.

## find_disagreements

```python
find_disagreements(topic: str, hits: list[tuple[str, str]], llm_json: Callable[[str], Any], max_sources: int=6) -> list[dict]
```

Ask the model for contradictions between passages from different documents.

**Arguments**

- `topic` (`str`): What the passages are about.
- `hits` (`list[tuple[str, str]]`): ``(file_name, passage)`` pairs, best first.
- `llm_json` (`Callable[[str], Any]`): Sends a prompt, returns parsed JSON (or raises).
- `max_sources` (`int`): Most passages to compare. Defaults to ``6``.

**Returns**

- `list[dict]`: Conflicts with ``file_a``, ``claim_a``, ``file_b``, ``claim_b`` and ``why``; only pairs from
  two different files whose claims really appear in their passages.
