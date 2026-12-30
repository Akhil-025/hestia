# core/answers.py

[Source](../../../core/answers.py) · [Index](../README.md)

The shape of an answer to a named question: a state, when it was true, and the values.

## answer

```python
answer(state: str=OK, reason: str='', **values) -> dict
```

An answer. ``unavailable`` is "can't look", ``unknown`` is "looked, and can't tell".

## inside_data

```python
inside_data(path: str) -> Path | None
```

The file, only if it is one of Hestia's own under data/.
