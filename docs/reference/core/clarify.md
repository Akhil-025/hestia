# core/clarify.py

[Source](../../../core/clarify.py) · [Index](../README.md)

Targeted clarification instead of a generic "I didn't understand". Only fires
when the utterance is genuinely ambiguous between a small, known set of
intents, and names those options so a one-word reply resolves it.

## ambiguous_search_question

```python
ambiguous_search_question(text: str) -> Optional[str]
```

Question for a bare "search X" naming no source, else None. Deterministic,
so it runs before the model (which guessed pluto_forecast_spending for
"search taxes").

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[str]`: Question for a bare "search X" naming no source, else None.

## clarification_for

```python
clarification_for(text: str, intent: str, confidence: float) -> Optional[str]
```

A clarifying question, or None. Called when the classifier fell back to
chat / low confidence.

**Arguments**

- `text` (`str`): The text to work on.
- `intent` (`str`): Intent name.
- `confidence` (`float`): How sure Hestia was, from 0 to 1.

**Returns**

- `Optional[str]`: A clarifying question, or None.
