# core/entity_specs.py

[Source](../../../core/entity_specs.py) · [Index](../README.md)

Per-intent entity contracts: field name, type,
required, and accepted aliases, for the most-used intents. Generic coercion
(core/entity_coerce.py) still covers every other intent.

``apply_spec(intent, entities)`` -> (entities, missing_required)
    * renames alias keys onto the canonical key (never overwriting it),
    * coerces values to the declared type (list -> str, "Rs 500" -> 500.0 for
      numbers, "true"/"yes" -> True for bools); un-coercible values are dropped
      so the module re-asks instead of crashing,
    * reports required fields that are absent.
Never raises.

## F

```python
class F
```

F record.

## _to_str

```python
_to_str(v: Any) -> str
```

Read a value as text.

**Arguments**

- `v` (`Any`): The value.

**Returns**

- `str`: The text.

## _to_num

```python
_to_num(v: Any)
```

Read a value as a number.

**Arguments**

- `v` (`Any`): The value.

**Returns**

- The number.

## _to_bool

```python
_to_bool(v: Any)
```

Read a value as yes or no.

**Arguments**

- `v` (`Any`): The value.

**Returns**

- True or False.

## requires_entities

```python
requires_entities(intent: str) -> bool
```

True if the intent has a required entity (so a classifier-only guess,
which extracts no entities, is not enough).

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True if the intent has a required entity (so a classifier-only guess, which extracts
  no entities, is not enough), otherwise False.

## _clean_placeholders

```python
_clean_placeholders(intent: str, ents: Dict[str, Any]) -> Dict[str, Any]
```

Remove "not specified"-style values and leaked memory facts.

**Arguments**

- `intent` (`str`): Intent name.
- `ents` (`Dict[str, Any]`): The details that were read.

**Returns**

- `Dict[str, Any]`: The cleaned placeholders.

## apply_spec

```python
apply_spec(intent: str, entities: Any) -> Tuple[Dict[str, Any], List[str]]
```

Fill in and convert an intent's details by its description, and name the required ones that
are missing.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`Any`): Entities the NLU extracted for this request.

**Returns**

- `Tuple[Dict[str, Any], List[str]]`: In this order: ``ents`` and ``missing``.
