# core/stance.py

[Source](../../../core/stance.py) · [Index](../README.md)

How a request is meant. "Don't remind me every Monday", "what would happen if I said ..." and "I never drank that" hold all the
words of an order and are none. Every way of recognising an intent looks at words, so this check comes after all of them:
an ability that changes something doesn't run on such a sentence, unless its own examples are phrased that way
("don't suggest Inception again").

## of

```python
of(text: str) -> str
```

How a sentence is meant.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `str`: "" for an order or a plain question, else "not", "past", "ask", "told" or "if".

## _phrased_so

```python
_phrased_so() -> dict[str, frozenset]
```

Which abilities have an example that is phrased in one of these ways.

**Returns**

- `dict[str, frozenset]`: The intents for each way.

## held_back

```python
held_back(text: str, intent: str) -> str
```

Why an ability must not run on a sentence.

**Arguments**

- `text` (`str`): The request as you typed it.
- `intent` (`str`): The ability that was recognised.

**Returns**

- `str`: The kind of sentence ("not", "past", "ask", "told", "if", "later" or "other"), or "" when it may run.

## say

```python
say(kind: str, text: str) -> str
```

The reply to a sentence that was held back.

**Arguments**

- `kind` (`str`): From ``held_back``.
- `text` (`str`): The request.

**Returns**

- `str`: The reply.
