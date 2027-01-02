# core/mcp/veil.py

[Source](../../../../core/mcp/veil.py) · [Index](../../README.md)

Puts a token such as ``[[private-1]]`` in the place of everything in a text that Hestia knows belongs to you: names, contacts, places,
addresses, numbers, files. An app can work with the token and hand it back, and only here does it become the real value again.

It hides what Hestia knows and what has a telling form. A name she never heard of stays readable, which is why a module's texts are only
given to apps after you opened that module.

## Veil

```python
class Veil
```

The tokens of one app. The same value always gets the same token, so that the app can tell two people apart.

### Veil.__init__

```python
__init__() -> None
```

Begin without tokens.

### Veil._token

```python
_token(value: str, kind: str) -> str
```

The token of a value.

**Arguments**

- `value` (`str`): The real text.
- `kind` (`str`): Such as "email".

**Returns**

- `str`: Such as ``[[email-1]]``.

### Veil.mask

```python
mask(text: str, given: str='') -> str
```

A text without anything that gives you away.

**Arguments**

- `text` (`str`): What an ability answered.
- `given` (`str`): What the app itself wrote; the words in it are no news to it. Defaults to ``''``.

**Returns**

- `str`: With tokens. A sentence that still holds something of yours is left out; when Hestia can't tell, all of them are.

### Veil._shows

```python
_shows(sentence: str, known: str) -> bool
```

Whether a masked sentence still gives something away.

**Arguments**

- `sentence` (`str`): The sentence.
- `known` (`str`): What the app wrote itself, in small letters.

**Returns**

- `bool`: True if so.

### Veil.unmask

```python
unmask(text: str) -> str
```

The real text behind the tokens.

**Arguments**

- `text` (`str`): What an app wrote.

**Returns**

- `str`: With the values.

**Raises**

- `ValueError`: For a token that was never given out.
