# core/entity_coerce.py

[Source](../../../core/entity_coerce.py) · [Index](../README.md)

Generic boundary coercion for NLU entities.

The model sometimes emits the wrong *type* for an entity (``topic=['gaps']``
instead of ``"gaps"``; ``amount=500`` vs ``"500"``). Modules generally call
``.strip()`` / ``.lower()`` on string entities, so a list there raised
``AttributeError`` (the logged Ares crash). This module normalises values once,
before any module sees them.

Rules
-----
* ``None`` values are dropped.
* A list/tuple/set of scalars under a ``STRING_FIELDS`` key becomes a
  ", "-joined string. Any other key (and lists of non-scalars) is unchanged.
* Keys starting with '_' (internal orchestrator state) are never touched.
* Scalars (str/int/float/bool) keep their type, so numeric fields stay numeric.
* Text is sanitised once for every module: control characters other than tab and newline are
  removed (a NUL byte breaks SQLite LIKE queries and log lines) and any single value longer than
  ``MAX_TEXT_CHARS`` is cut there, with a warning in the log. This applies to strings, including those inside
  lists, but not to '_' keys.
* Never raises; returns a new dict.

## sanitize_text

```python
sanitize_text(value: str, key: str='') -> str
```

*value* without control characters (tab, newline and carriage return are kept), cut at MAX_TEXT_CHARS.

**Arguments**

- `value` (`str`): The value.
- `key` (`str`): Lookup key. Defaults to ``''``.

**Returns**

- `str`: The cleaned text.

## _sanitize

```python
_sanitize(value: Any, key: str) -> Any
```

Clean a value of control characters and excess length, also inside lists and dicts.

**Arguments**

- `value` (`Any`): The value to work on.
- `key` (`str`): Lookup key.

**Returns**

- `Any`: The cleaned value.

## coerce_entities

```python
coerce_entities(entities: Any) -> Dict[str, Any]
```

Give the details of a request the types the modules expect; what can't be converted stays as
it was.

**Arguments**

- `entities` (`Any`): Entities the NLU extracted for this request.

**Returns**

- `Dict[str, Any]`: The cleaned entities.
