# modules/mnemosyne/memory_web.py

[Source](../../../../modules/mnemosyne/memory_web.py) · [Index](../../README.md)

Mnemosyne's memory web: everything Hestia remembers, connected the way a mind connects things.

Every memory (a fact, a conversation, a summary, a note, a document in your library, a photo) is a node. So is every
concept it mentions (names, places, projects, technical terms). Memories link to their concepts, concepts that turn
up together link to each other, and conversations link to the one before. Recall then works by spreading activation:
the words of a question light up their concepts, activation flows along the links (weakening each step, and split
across busy hubs so "Hestia" or "today" doesn't drown everything), and the memories that end up most active are the
ones recalled. That finds things that share no words with the question: "my thesis" -> PEMFC -> the conversation
where you chose Nafion 212.

It also learns: memories recalled together get a direct link (Hebbian, "fire together, wire together") that fades
if it isn't used again, and each recall says which path it came through, so answers can show why something came up.

Pure SQLite (FTS5 for the first hit), no embedding model, incremental: only new or changed memories are added.

## _stem

```python
_stem(w: str) -> str
```

Cut a word's ending.

**Arguments**

- `w` (`str`): The word.

**Returns**

- `str`: The finished text.

## concepts_in

```python
concepts_in(text: str, limit: int=12) -> list[tuple[str, str]]
```

(norm, label) concepts in *text*: proper names and #tags first, then distinctive content words.

**Arguments**

- `text` (`str`): The text.
- `limit` (`int`): Maximum number of items to return. Defaults to ``12``.

**Returns**

- `list[tuple[str, str]]`: The entries, each a ``tuple``.

## Recalled

```python
class Recalled
```

Recalled record.

### Recalled.why

```python
why() -> str
```

The path on which a memory was reached.

**Returns**

- `str`: The path on which a memory was reached.

## MemoryWeb

```python
class MemoryWeb
```

The web. *db_path* may be ':memory:' for tests.

### MemoryWeb.__init__

```python
__init__(db_path: str, clock: Callable[[], float]=time.time) -> None
```

Initialise the ``MemoryWeb``.

**Arguments**

- `db_path` (`str`): *db_path* may be ':memory:' for tests.
- `clock` (`Callable[[], float]`): Clock function returning the current time. Defaults to ``time.time``.

### MemoryWeb._node

```python
_node(ref: str, kind: str, label: str, text: str='', created: float | None=None, importance: float=0.5, h: str | None=None) -> int
```

Add a memory or update it.

**Arguments**

- `ref` (`str`): The reference.
- `kind` (`str`): Kind of item.
- `label` (`str`): Label text.
- `text` (`str`): The text to work on. Defaults to ``''``.
- `created` (`float | None`): When it was made; now when left out.
- `importance` (`float`): How important it is. Defaults to ``0.5``.
- `h` (`str | None`): The fingerprint of the text. Optional.

**Returns**

- `int`: The number of the new entry.

### MemoryWeb._link

```python
_link(a: int, b: int, kind: str, w: float, cap: float | None=None) -> None
```

Connect two memories, or strengthen their connection.

**Arguments**

- `a` (`int`): The number of the first memory.
- `b` (`int`): The number of the second memory.
- `kind` (`str`): Kind of item.
- `w` (`float`): How strong the connection is.
- `cap` (`float | None`): The greatest strength of a connection. Optional.

### MemoryWeb.add

```python
add(ref: str, kind: str, label: str, text: str='', created: float | None=None, importance: float=0.5, extra_concepts: Iterable[str]=()) -> bool
```

Add or refresh one memory. False when it is already in the web unchanged.

**Arguments**

- `ref` (`str`): The reference.
- `kind` (`str`): Kind of item.
- `label` (`str`): Label text.
- `text` (`str`): The text to work on. Defaults to ``''``.
- `created` (`float | None`): When it was made; now when left out.
- `importance` (`float`): How important it is. Defaults to ``0.5``.
- `extra_concepts` (`Iterable[str]`): Terms that belong to it as well. Defaults to ``()``.

**Returns**

- `bool`: True if that was done, otherwise False.

### MemoryWeb.link_sequence

```python
link_sequence(ref_a: str, ref_b: str, weight: float=0.5) -> None
```

Conversations that followed each other (same sitting) are linked.

**Arguments**

- `ref_a` (`str`): The earlier memory.
- `ref_b` (`str`): The later memory.
- `weight` (`float`): How strong it is. Defaults to ``0.5``.

### MemoryWeb.remove

```python
remove(ref: str) -> bool
```

Remove a memory from the web.

**Arguments**

- `ref` (`str`): The reference.

**Returns**

- `bool`: True if that was done, otherwise False.

### MemoryWeb.refs

```python
refs(prefix: str) -> set[str]
```

The marks of all memories of a kind.

**Arguments**

- `prefix` (`str`): How the marks begin.

**Returns**

- `set[str]`: The marks of all memories of a kind.

### MemoryWeb.meta

```python
meta(k: str, v: str | None=None) -> str | None
```

Read or set a note of the web, such as when it was last updated.

**Arguments**

- `k` (`str`): The name of the note.
- `v` (`str | None`): The value to save; left out for reading.

**Returns**

- `str | None`: The text.

### MemoryWeb._weight

```python
_weight(row: sqlite3.Row, now: float) -> float
```

How strong a connection is now; those from use fade.

**Arguments**

- `row` (`sqlite3.Row`): Database row.
- `now` (`float`): Current time (injectable for tests).

**Returns**

- `float`: How strong a connection is now; those from use fade.

### MemoryWeb._neighbours

```python
_neighbours(ids: list[int], now: float) -> dict[int, list[tuple[int, float]]]
```

What is directly connected with some memories.

**Arguments**

- `ids` (`list[int]`): The marks of the entries.
- `now` (`float`): Current time (injectable for tests).

**Returns**

- `dict[int, list[tuple[int, float]]]`: What is directly connected with some memories.

### MemoryWeb.seeds

```python
seeds(query: str, k: int=12) -> dict[int, float]
```

Starting activation: the question's own concepts, plus memories that share its words (FTS5).

**Arguments**

- `query` (`str`): The user's query.
- `k` (`int`): How many items to return. Defaults to ``12``.

**Returns**

- `dict[int, float]`: Starting activation: the question's own concepts, plus memories that
  share its words (FTS5).

### MemoryWeb.activate

```python
activate(seeds: dict[int, float]) -> tuple[dict[int, float], dict[int, int]]
```

Spreading activation from *seeds*. Returns (activation per node, best parent per node).

**Arguments**

- `seeds` (`dict[int, float]`): Spreading activation from *seeds*.

**Returns**

- `tuple[dict[int, float], dict[int, int]]`: In this order: ``act`` and ``parent``.

### MemoryWeb.recall

```python
recall(query: str, n: int=5, kinds: Iterable[str] | None=None, learn: bool=True) -> list[Recalled]
```

Find memories that belong to a question, also over several steps.

**Arguments**

- `query` (`str`): The user's query.
- `n` (`int`): How many items to return. Defaults to ``5``.
- `kinds` (`Iterable[str] | None`): Which kinds to include. Optional.
- `learn` (`bool`): Whether to strengthen the connections that were used. Defaults to
  ``True``.

**Returns**

- `list[Recalled]`: The entries, each a ``Recalled``.

### MemoryWeb._strengthen

```python
_strengthen(ids: list[int], now: float) -> None
```

Strengthen the connections between memories that were used together.

**Arguments**

- `ids` (`list[int]`): The marks of the entries.
- `now` (`float`): Current time (injectable for tests).

### MemoryWeb.concept

```python
concept(name: str) -> Optional[dict]
```

Find a term in the web.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Optional[dict]`: A term in the web.

### MemoryWeb.associations

```python
associations(name: str, n: int=8) -> tuple[list[tuple[str, float]], list[Recalled]]
```

Concepts most associated with *name* and the memories that tie them together.

**Arguments**

- `name` (`str`): The name.
- `n` (`int`): How many items to return. Defaults to ``8``.

**Returns**

- `tuple[list[tuple[str, float]], list[Recalled]]`: Concepts most associated with *name* and
  the memories that tie them together.

### MemoryWeb.path

```python
path(a: str, b: str, max_depth: int=5) -> list[str]
```

Shortest chain of concepts and memories linking two things.

**Arguments**

- `a` (`str`): Where to start.
- `b` (`str`): Where to go.
- `max_depth` (`int`): Maximum depth. Defaults to ``5``.

**Returns**

- `list[str]`: Shortest chain of concepts and memories linking two things.

### MemoryWeb.stats

```python
stats() -> dict
```

Count the memories and connections by kind.

**Returns**

- `dict`: A dictionary with ``nodes``, ``by_kind`` and ``links``.

### MemoryWeb.graph

```python
graph(max_nodes: int=200, focus: str | None=None) -> dict
```

Nodes and links for drawing: the most connected part of the web, or the neighbourhood of *focus*.

**Arguments**

- `max_nodes` (`int`): How many points to draw at most. Defaults to ``200``.
- `focus` (`str | None`): What to put in the middle. Optional.

**Returns**

- `dict`: A dictionary with ``nodes`` and ``links``.

### MemoryWeb.close

```python
close() -> None
```

Close the web of memories.

## _ts

```python
_ts(v) -> float | None
```

Read a time in any of the stored forms.

**Arguments**

- `v`: The value.

**Returns**

- `float | None`: A time in any of the stored forms. None when there is nothing to give.

## sync_from

```python
sync_from(web: MemoryWeb, db, *, documents: Optional[list]=None, photos: Optional[list]=None, readable: Callable[[str], str] | None=None, max_talk: int=2000) -> dict
```

Bring new or changed memories into the web. Cheap to call often: unchanged ones are skipped by hash.

**Arguments**

- `web` (`MemoryWeb`): The web of memories.
- `db`: Database handle.
- `documents`: Library documents from Athena's ``library_documents`` query (name and subject only). Optional.
- `photos`: Photo records from Iris's ``media_index`` query. Optional.
- `readable` (`Callable[[str], str] | None`): Turns stored text into readable text. Optional.
- `max_talk` (`int`): Maximum talk. Defaults to ``2000``.

**Returns**

- `dict`: A dictionary with the details.

## describe

```python
describe(recalled: Iterable[Recalled]) -> str
```

Write memories as a list, with how each was reached.

**Arguments**

- `recalled` (`Iterable[Recalled]`): The memories that were found.

**Returns**

- `str`: The text.

## render_html

```python
render_html(graph: dict) -> str
```

Draw the web as a page that needs nothing from the internet.

**Arguments**

- `graph` (`dict`): The graph to work on.

**Returns**

- `str`: The web as a page that needs nothing from the internet.
