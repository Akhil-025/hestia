# core/everyday.py

[Source](../../../core/everyday.py) · [Index](../README.md)

The things people say every day, put into the words that an ability knows, so that "wake me up at 6:30" needs no language model. Also
two checks: whether something heard after an answer was meant for her at all, and whether a language model's choice has anything to do
with what was said.

## known_as

```python
known_as(text: str) -> Optional[str]
```

An everyday request in the words an ability knows.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[str]`: The other wording, or None when no rule fits.

## _bare

```python
_bare(text: str) -> str
```

A request without her name and without courtesies before it.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `str`: The rest, with single spaces.

## certain

```python
certain(text: str) -> Optional[dict[str, Any]]
```

The ability for a request that can only mean one thing.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[dict[str, Any]]`: ``intent`` and ``text``, the words to give it; None when no rule fits.

## meant

```python
meant(text: str) -> bool
```

Whether words that were heard without her name sound like a request, and not like people talking in the room.

**Arguments**

- `text` (`str`): What was heard.

**Returns**

- `bool`: True for a request.

## _stems

```python
_stems(text: str) -> set[str]
```

The telling words of a text, cut to their beginnings.

**Arguments**

- `text` (`str`): Any text.

**Returns**

- `set[str]`: The beginnings.

## supported

```python
supported(text: str, intent: str, examples: Iterable[str]) -> bool
```

Whether a request shares at least one telling word with an ability that a language model chose for it.

**Arguments**

- `text` (`str`): The request.
- `intent` (`str`): The chosen ability.
- `examples` (`Iterable[str]`): How people ask for that ability.

**Returns**

- `bool`: False when nothing in the request speaks for it.
