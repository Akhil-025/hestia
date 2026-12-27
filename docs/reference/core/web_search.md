# core/web_search.py

[Source](../../../core/web_search.py) · [Index](../README.md)

core/web_search.py - "find everything related to X".

One query is sent to Mnemosyne (facts, notes, past conversations, summaries),
Athena (document passages) and Iris (photos and videos) at the same time. Each
source answers on its own: if Athena is slow or Iris is switched off, the other
two still show up, and the response says which source failed and why.

Nothing here calls the language model. Athena's own "search" intent writes an
answer; this uses its retrieval step only (``AthenaEngine.search_sources``).

## snippet

```python
snippet(text: Any, query: str, width: int=180) -> str
```

A short excerpt of *text* around the first occurrence of the query.

**Arguments**

- `text` (`Any`): The text.
- `query` (`str`): The user's query.
- `width` (`int`): How many characters to show. Defaults to ``180``.

**Returns**

- `str`: A short excerpt of *text* around the first occurrence of the query.

## _memory_hits

```python
_memory_hits(ui, q: str, limit: int) -> list[dict]
```

Search notes, facts and past conversations.

**Arguments**

- `ui`: The web app, which knows all modules.
- `q` (`str`): The search query.
- `limit` (`int`): Maximum number of items to return.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

## _athena_hits

```python
_athena_hits(ui, q: str, limit: int) -> list[dict]
```

Search the document library.

**Arguments**

- `ui`: The web app, which knows all modules.
- `q` (`str`): The search query.
- `limit` (`int`): Maximum number of items to return.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

## _iris_hits

```python
_iris_hits(ui, q: str, limit: int) -> list[dict]
```

Search the photos by caption and tags.

**Arguments**

- `ui`: The web app, which knows all modules.
- `q` (`str`): The search query.
- `limit` (`int`): Maximum number of items to return.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

## search_all

```python
search_all(ui, query: str, limit: int=8, timeout: float=DEFAULT_TIMEOUT) -> dict
```

Run the three searches in parallel; always returns a complete payload.

**Arguments**

- `ui`: The web app, which knows all modules.
- `query` (`str`): The user's query.
- `limit` (`int`): Maximum number of items to return. Defaults to ``8``.
- `timeout` (`float`): Timeout in seconds. Defaults to ``DEFAULT_TIMEOUT``.

**Returns**

- `dict`: A dictionary with ``query``, ``groups`` and ``total``.
