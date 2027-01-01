# core/slot_extract.py

[Source](../../../core/slot_extract.py) · [Index](../README.md)

Deterministic regex slot extraction for entity-bearing commands.
Runs before the LLM, like the existing
``save_name`` fast path. Aliases only set the *intent*; these patterns also
fill the entities the module needs, which is why "Log an expense: Rs500 for
groceries" used to re-ask for the amount. Amounts may be in digits, shorthand
("2k", "1.5 lakh") or words ("four hundred fifty").

``extract_slots(text)`` returns ``{"intent": ..., "entities": {...}}`` or
``None``. Question-form input (ends with '?' or starts with an interrogative)
never matches: a question must not become a write.

## is_question

```python
is_question(text: str) -> bool
```

Return whether question.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `bool`: True if question, otherwise False.

## words_to_number

```python
words_to_number(text: str) -> Optional[float]
```

A number written in words, Indian scales included: "four hundred fifty" -> 450, "two lakh" -> 200000.

**Arguments**

- `text` (`str`): The words.

**Returns**

- `Optional[float]`: The number, or None when any word isn't part of one.

## expense_fields

```python
expense_fields(m)
```

The amount and currency of a spoken expense.

**Arguments**

- `m` (`re.Match`): A match with ``amt``, ``cur`` and ``cur2``.

**Returns**

- `dict`: The entities, or ``invalid_expense`` when the number is written oddly.

## extract_slots

```python
extract_slots(text: str) -> Optional[dict]
```

Read a note, reminder or goal straight from its wording, without a language model; None for
anything else.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[dict]`: The parsed slots.

## guard_unasked_intent

```python
guard_unasked_intent(intent: str, text: str) -> str
```

Turn an ability nothing in the request asks for into ordinary conversation.

**Arguments**

- `intent` (`str`): What the request was taken to be about.
- `text` (`str`): The request.

**Returns**

- `str`: ``chat``, or the intent as it was.

## guard_write_intent

```python
guard_write_intent(intent: str, text: str) -> str
```

Return the intent to use: the read twin if a write intent was chosen
for a question-form utterance, else *intent* unchanged.

**Arguments**

- `intent` (`str`): What the request is about, such as ``chronos_set_reminder``.
- `text` (`str`): The text to work on.

**Returns**

- `str`: The intent to use.
