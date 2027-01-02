# modules/athena/zotero_skills.py

[Source](../../../../modules/athena/zotero_skills.py) · [Index](../../README.md)

Your Zotero library on this computer, through the door that Zotero 7 and later opens for programs beside it. It reads and never writes, and
nothing leaves the computer.

## ask

```python
ask(path: str, params: dict) -> requests.Response
```

Ask Zotero on this computer.

**Arguments**

- `path` (`str`): Such as ``/items/top``.
- `params` (`dict`): Query values.

**Returns**

- `requests.Response`: The answer.

**Raises**

- `ValueError`: With the next step, when Zotero is closed or doesn't allow it.

## line

```python
line(d: dict) -> str
```

One entry as a line.

**Arguments**

- `d` (`dict`): Its ``data`` from Zotero.

**Returns**

- `str`: Authors, year, title, where, DOI.

## zotero

```python
zotero(at: Any, text: str, m: dict) -> tuple[str, dict]
```

Search your own Zotero library, also inside its PDFs, or write a BibTeX file from it.

Say, for example: "find membrane humidity in my zotero library".

**Arguments**

- `at` (`Any`): Athena.
- `text` (`str`): "find membrane humidity in my zotero library".
- `m` (`dict`): ``q`` is what to look for, ``bib`` asks for a BibTeX file.

**Returns**

- `tuple[str, dict]`: The entries.

**Raises**

- `ValueError`: When Zotero can't be reached.
