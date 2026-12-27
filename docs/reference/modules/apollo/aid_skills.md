# modules/apollo/aid_skills.py

[Source](../../../../modules/apollo/aid_skills.py) · [Index](../../README.md)

When something is wrong: first aid step by step, what symptoms mean for how fast you need help, the emergency card, and an
answer for the worst hours. All of it works without the internet and without the language model.

## support

```python
support(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Answer someone who doesn't want to go on: take it seriously, ask, and name people who help day and night.

Say, for example: "I feel hopeless".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` or ``h``, the words.

**Returns**

- `tuple[str, dict]`: The answer. Nothing is stored.

## first_aid

```python
first_aid(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

What to do until help comes, in short steps.

Say, for example: "first aid for burns".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` what happened.

**Returns**

- `tuple[str, dict]`: The steps, the emergency numbers first when they are needed.

## _first

```python
_first(m: dict) -> bool
```

Whether a sentence describes something first aid is for, and not a wish, a game or the past.

**Arguments**

- `m` (`dict`): The parts of the sentence.

**Returns**

- `bool`: True if so.

## symptoms

```python
symptoms(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

How fast you need help with what you feel, what you can do yourself, and what would change that. Not a diagnosis.

Say, for example: "I have a fever and a headache since yesterday".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` the symptoms.

**Returns**

- `tuple[str, dict]`: The level and the advice.

**Raises**

- `ValueError`: When no symptom is recognised.

## _ill

```python
_ill(m: dict) -> bool
```

Whether a sentence is about something felt in the body now.

**Arguments**

- `m` (`dict`): The parts.

**Returns**

- `bool`: True if so.

## emergency_card

```python
emergency_card(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

A card for your wallet or lock screen: blood group, allergies, conditions, medicines and whom to call.

Say, for example: "make my emergency card".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` and ``p`` a contact to add, ``x`` one to remove.

**Returns**

- `tuple[str, dict]`: Where the card is.

**Raises**

- `ValueError`: When there is nothing to put on it, or no such contact.
