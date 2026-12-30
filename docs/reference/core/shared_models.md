# core/shared_models.py

[Source](../../../core/shared_models.py) · [Index](../README.md)

One process-wide cache for SentenceTransformer models.

Why this exists
---------------
Mnemosyne, Athena, the intent classifier and Pluto each used to construct
their own ``SentenceTransformer("all-MiniLM-L6-v2")``. Four independent
copies of the same weights (plus four copies of the tokenizer and inference
buffers) sit in RAM for no benefit. ``get_sentence_transformer`` loads a
given (model, device) pair once and hands every caller the same instance.

Behaviour notes
---------------
* Thread-safe: concurrent first calls load the model exactly once.
* ``sentence_transformers`` is imported on every call (cheap once it is in
  ``sys.modules``) so a missing library still raises ``ImportError`` at the
  call site, exactly as a direct ``from sentence_transformers import ...``
  would. Callers that already wrap model loading in try/except keep working.
* ``device=None`` auto-picks CUDA when available and the card has room beside the language model (8 GB), else CPU.
* ``clear_cache()`` drops every cached model (used by tests and available to
  callers that want to free RAM, e.g. after a long idle period).

## _resolve_device

```python
_resolve_device(device: Optional[str]) -> str
```

Choose the graphics card if there is one, else the processor.

**Arguments**

- `device` (`Optional[str]`): The device that calculates: ``cpu``, ``cuda`` or ``auto``.

**Returns**

- `str`: The graphics card if there is one.

## get_sentence_transformer

```python
get_sentence_transformer(model_name: str, device: Optional[str]=None) -> Any
```

Return the shared ``SentenceTransformer`` for *model_name* / *device*.

**Arguments**

- `model_name` (`str`): The name of the model.
- `device` (`Optional[str]`): The device that calculates: ``cpu``, ``cuda`` or ``auto``. Optional.

**Returns**

- `Any`: The shared ``SentenceTransformer`` for *model_name* / *device*.

## loaded_models

```python
loaded_models() -> list[Tuple[str, str]]
```

``[(model_name, device), ...]`` currently held in the cache.

**Returns**

- `list[Tuple[str, str]]`: The entries, each a ``Tuple``.

## clear_cache

```python
clear_cache() -> None
```

Drop every cached model so its memory can be reclaimed.
