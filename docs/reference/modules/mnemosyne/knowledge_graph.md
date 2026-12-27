# modules/mnemosyne/knowledge_graph.py

[Source](../../../../modules/mnemosyne/knowledge_graph.py) · [Index](../../README.md)

Knowledge graph over Mnemosyne's facts and notes, plus the
node/link export the web UI draws.

What it stores
--------------
* **Entities** — people, places, organisations, concepts, notes.
* **Edges** — a directed, labelled relation between two entities
  ("You --sister name--> Priya"), or an undirected ``related_to`` for plain
  co-occurrence in the same sentence.
* **Sources** — every entity and edge remembers *which* fact/note produced
  it (``source_ref`` such as ``fact:sister_name`` or ``note:Thermo.md``).
  Weights and mention counts are derived from the number of distinct
  sources, so re-extracting the same text is idempotent, and forgetting a
  fact cleanly removes exactly what only that fact contributed
  (``remove_source``) instead of leaving a ghost in the graph.

Extraction is two-tier, on purpose:
  1. ``extract_heuristic`` — rule-based, instant, no LLM. Runs inline when a
     fact is learned, so the graph is always current.
  2. ``extract_with_llm`` — richer subject/relation/object triples from the
     local model, used by the explicit rebuild. If the model is down or
     returns junk it falls back to (1); it never raises.

Like ``core/quiz_store.py`` and ``spaced_repetition.py`` this module owns
its tables (``CREATE TABLE IF NOT EXISTS`` on open), so an existing
database needs no migration.

## normalise_name

```python
normalise_name(name: str) -> str
```

Lower-case, punctuation-light, single-spaced lookup key.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `str`: The cleaned name.

## _clean_candidate

```python
_clean_candidate(text: str) -> Optional[str]
```

Tidy a name that was found in a text; None when it can't be one.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[str]`: The cleaned candidate.

## extract_entities_heuristic

```python
extract_entities_heuristic(text: str) -> list[tuple[str, str]]
```

Pull ``(name, type)`` candidates out of *text* without an LLM.

Sources, in confidence order: ``[[wikilinks]]`` (concept), ``#tags``
(tag), then runs of Capitalised words (thing). Order is preserved and
duplicates (case-insensitively) are dropped.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `list[tuple[str, str]]`: The parsed entities heuristic.

## extract_from_fact

```python
extract_from_fact(key: str, value: str) -> tuple[list[tuple[str, str]], list[tuple[str, str, str]]]
```

Turn one user-stated fact into entities and relations.

``sister_name = Priya`` becomes ``You --sister name--> Priya``: the
fact's *key* is the relation label, which is exactly the wording the
user would use to ask ("who is my sister"). Long values are prose, so
instead of one giant object node they go through the text extractor and
each proper noun is linked to You with the key as the relation.

**Arguments**

- `key` (`str`): Lookup key.
- `value` (`str`): The value to work on.

**Returns**

- The parsed from fact.

## extract_cooccurrence

```python
extract_cooccurrence(text: str) -> tuple[list[tuple[str, str]], list[tuple[str, str, str]]]
```

Entities for a block of prose, plus ``related to`` links between
entities mentioned in the *same sentence* (paragraph-wide co-occurrence
links everything to everything and drowns the graph in noise).

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- The parsed cooccurrence.

## parse_llm_extraction

```python
parse_llm_extraction(raw: Any) -> tuple[list[tuple[str, str]], list[tuple[str, str, str]]]
```

Validate model output into ``(entities, relations)``. Anything malformed
is dropped piecemeal rather than rejecting the whole response, because
a small local model commonly gets most of a list right.

**Arguments**

- `raw` (`Any`): What the language model wrote.

**Returns**

- The parsed llm extraction.

## extract_with_llm

```python
extract_with_llm(llm: Any, text: str, max_items: int=12) -> tuple[list[tuple[str, str]], list[tuple[str, str, str]]]
```

LLM extraction with a heuristic fallback; never raises.

**Arguments**

- `llm` (`Any`): Language-model client.
- `text` (`str`): The text to work on.
- `max_items` (`int`): How many to give at most. Defaults to ``12``.

**Returns**

- The parsed with llm.

## content_hash

```python
content_hash(text: str) -> str
```

Fingerprint a text, to notice changes.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: Fingerprint a text, to notice changes.

## KnowledgeGraph

```python
class KnowledgeGraph
```

SQLite-backed entity/relation graph with source tracking.

### KnowledgeGraph.__init__

```python
__init__(db_path: str) -> None
```

Initialise the ``KnowledgeGraph``.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file.

### KnowledgeGraph._upsert_entity

```python
_upsert_entity(name: str, etype: str, source_ref: str) -> Optional[int]
```

Add a thing to the graph, or note another place that mentions it.

**Arguments**

- `name` (`str`): Name to use.
- `etype` (`str`): The kind of thing, such as ``person``.
- `source_ref` (`str`): Where it was mentioned.

**Returns**

- `Optional[int]`: The number of the new entry.

### KnowledgeGraph.add_extraction

```python
add_extraction(source_ref: str, entities: Iterable[tuple[str, str]], relations: Iterable[tuple[str, str, str]]) -> dict
```

Record one source's entities and relations. Idempotent: adding the
same thing from the same source twice changes nothing. Returns
``{"entities": n, "edges": n}`` counts of what this source touched.

**Arguments**

- `source_ref` (`str`): Where it was mentioned.
- `entities` (`Iterable[tuple[str, str]]`): Entities the NLU extracted for this request.
- `relations` (`Iterable[tuple[str, str, str]]`): Which things are connected, and how.

**Returns**

- `dict`: A dictionary with ``entities`` and ``edges``.

**Raises**

- `ValueError`: If ``not source_ref``.

### KnowledgeGraph.remove_source

```python
remove_source(source_ref: str) -> dict
```

Withdraw everything *source_ref* contributed. Entities and edges
that no other source supports are deleted; shared ones stay.

**Arguments**

- `source_ref` (`str`): Withdraw everything *source_ref* contributed.

**Returns**

- `dict`: A dictionary with ``entities_removed`` and ``edges_removed``.

### KnowledgeGraph.is_processed

```python
is_processed(source_ref: str, hash_: str) -> bool
```

Return whether processed.

**Arguments**

- `source_ref` (`str`): Where it was mentioned.
- `hash_` (`str`): The fingerprint of the text.

**Returns**

- `bool`: True if processed, otherwise False.

### KnowledgeGraph.mark_processed

```python
mark_processed(source_ref: str, hash_: str) -> None
```

Note that a text was read in its present form.

**Arguments**

- `source_ref` (`str`): Where it was mentioned.
- `hash_` (`str`): The fingerprint of the text.

### KnowledgeGraph.find_entity

```python
find_entity(name: str) -> Optional[dict]
```

Resolve a spoken/typed name to an entity: exact, then substring
(prefers the shortest containing name), then a close fuzzy match —
so "priya" and "Priya" and "my sister priya" all land on one node.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Optional[dict]`: A spoken/typed name to an entity. None if ``not norm`` or ``not rows``.

### KnowledgeGraph.neighbors

```python
neighbors(entity_id: int, limit: int=25) -> list[dict]
```

Direct connections of one entity, strongest first. Each row:
``{id, name, type, relation, direction, weight}`` where direction is
``out`` (entity -> other), ``in`` (other -> entity) or ``both``
(undirected ``related to``).

**Arguments**

- `entity_id` (`int`): Identifier of the entity.
- `limit` (`int`): Maximum number of items to return. Defaults to ``25``.

**Returns**

- `list[dict]`: Direct connections of one entity, strongest first.

### KnowledgeGraph.find_path

```python
find_path(start_id: int, end_id: int, max_depth: int=4) -> Optional[list[dict]]
```

Shortest chain of connections between two entities (BFS, edges
treated as undirected for reachability). Returns a list of hops
``{from, relation, direction, to}`` or None when not connected
within *max_depth*. ``[]`` means start and end are the same node.

**Arguments**

- `start_id` (`int`): Identifier of the start.
- `end_id` (`int`): Identifier of the end.
- `max_depth` (`int`): Returns a list of hops ``{from, relation, direction, to}`` or None when not
  connected within *max_depth*. Defaults to ``4``.

**Returns**

- `Optional[list[dict]]`: A list of hops ``{from, relation, direction, to}`` or None when
  not connected within *max_depth*. None when there is nothing to give.

### KnowledgeGraph._unwind_path

```python
_unwind_path(parent: dict, end_id: int) -> list[dict]
```

Turn a search result into the steps from one thing to the other.

**Arguments**

- `parent` (`dict`): Parent object.
- `end_id` (`int`): Identifier of the end.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

### KnowledgeGraph._entity_name

```python
_entity_name(entity_id: int) -> str
```

The name of a thing.

**Arguments**

- `entity_id` (`int`): Identifier of the entity.

**Returns**

- `str`: The name of a thing.

### KnowledgeGraph.sources_for

```python
sources_for(entity_id: int, limit: int=10) -> list[str]
```

Where a thing was mentioned.

**Arguments**

- `entity_id` (`int`): Identifier of the entity.
- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `list[str]`: Where a thing was mentioned.

### KnowledgeGraph.graph_data

```python
graph_data(max_nodes: int=150, min_weight: int=1) -> dict
```

Nodes and links for the force-directed view.

Keeps the *max_nodes* best-connected entities (degree, then number
of sources) and only the links whose both ends survived — a graph
of everything is an unreadable hairball, and D3's force layout
slows down well before a few hundred nodes.

**Arguments**

- `max_nodes` (`int`): How many points to draw at most. Defaults to ``150``.
- `min_weight` (`int`): Minimum weight. Defaults to ``1``.

**Returns**

- `dict`: A dictionary with ``nodes`` and ``links``.

### KnowledgeGraph.stats

```python
stats() -> dict
```

Count the things and connections.

**Returns**

- `dict`: A dictionary with ``entities`` and ``edges``.

## describe_connections

```python
describe_connections(entity: dict, neighbours: list[dict], limit: int=8) -> str
```

One spoken-style answer to "what connects to X".

**Arguments**

- `entity` (`dict`): The thing in the graph.
- `neighbours` (`list[dict]`): What is connected with it.
- `limit` (`int`): Maximum number of items to return. Defaults to ``8``.

**Returns**

- `str`: The text.

## describe_path

```python
describe_path(path: Optional[list[dict]]) -> str
```

Say in words how two things are connected.

**Arguments**

- `path` (`Optional[list[dict]]`): Filesystem path to work on.

**Returns**

- `str`: The text.
