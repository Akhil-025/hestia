# core/urgent.py

[Source](../../../core/urgent.py) · [Index](../README.md)

Emergencies come before everything else: before a lesson, a game, a question that waits for a yes, and the language model.

``emergency`` finds them in English and Hinglish and leaves the answer to Apollo's first aid. ``dose_question`` finds questions
about how much medicine to take or give, which no language model may answer with a number.

## emergency

```python
emergency(text: str) -> bool
```

Whether somebody needs help at once, in words that the module's own phrases don't cover.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `bool`: True for a likely overdose, poisoning or a Hinglish emergency.

## is_overdose

```python
is_overdose(text: str) -> bool
```

Whether an emergency is about something swallowed.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `bool`: True if so.

## dose_question

```python
dose_question(text: str) -> str
```

The answer to a question about a dose, which is never a number from a language model.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `str`: The answer, or "" when it isn't such a question.
