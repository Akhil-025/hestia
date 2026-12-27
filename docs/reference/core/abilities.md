# core/abilities.py

[Source](../../../core/abilities.py) · [Index](../README.md)

Everything Hestia can do, by module, with a sentence for each: for the Abilities page and the written guide
(``scripts/build_module_guide.py``). It comes from the intent registry, the manifests and the examples, so it is never out of date.

## example_phrases

```python
example_phrases() -> dict[str, str]
```

One short example phrase per intent.

**Returns**

- `dict[str, str]`: Intent to phrase, for the intents that have an example.

## _all

```python
_all() -> tuple[dict, ...]
```

The catalogue, read once.

**Returns**

- `tuple[dict, ...]`: ``key``, ``name``, ``about`` and ``abilities`` (``id``, ``say`` and ``asks``) for each module.

## catalogue

```python
catalogue(on: Optional[set]=None) -> list[dict]
```

Every module and what you can say to it.

**Arguments**

- `on` (`Optional[set]`): The modules that run; all count as running when omitted. Optional.

**Returns**

- `list[dict]`: As in ``_all``, with ``on``.
