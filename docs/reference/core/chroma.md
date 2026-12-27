# core/chroma.py

[Source](../../../core/chroma.py) · [Index](../README.md)

Imports ChromaDB, the store behind document search (Athena), semantic memory (Mnemosyne) and photo search (Iris).

ChromaDB imports a telemetry exporter it never uses here. When another package upgraded one half of that exporter and
not the other, the import fails, and all three used to switch themselves off because of it. ``load`` then puts an empty
exporter in its place and tries again. Nothing is lost: Hestia sends no telemetry from ChromaDB.

## _drop

```python
_drop(prefix: str) -> None
```

Forget half-imported modules, so that the next import starts afresh.

**Arguments**

- `prefix` (`str`): The package.

## _stand_in

```python
_stand_in() -> None
```

Put an exporter that does nothing where the broken one would be.

## load

```python
load() -> Any
```

The ``chromadb`` package.

**Returns**

- `Any`: The module.

**Raises**

- `ImportError`: When ChromaDB isn't installed, or is broken in a way that has nothing to do with telemetry.
