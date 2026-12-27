# modules/apollo/mind_skills.py

[Source](../../../../modules/apollo/mind_skills.py) · [Index](../../README.md)

Calming down now, and a careful look at how you have been: guided breathing, grounding, and the two questionnaires doctors use
for low mood (PHQ-9) and anxiety (GAD-7), both free to use. Answers are kept encrypted in the medical file, for you alone.

## breath

```python
breath(words: str) -> tuple[str, str, tuple[int, int, int, int], int, str]
```

The breathing that fits some words.

**Arguments**

- `words` (`str`): Such as "box" or "to sleep".

**Returns**

- `tuple[str, str, tuple[int, int, int, int], int, str]`: A row of ``BREATHS``.

## breathe

```python
breathe(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Guided breathing: box, even, long exhale or double sigh. /apollo shows it as a moving circle.

Say, for example: "guide my breathing".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): Which, or what for.

**Returns**

- `tuple[str, dict]`: The rhythm, and the seconds of each part.

## _asking

```python
_asking(m: dict) -> bool
```

Whether a questionnaire waits for an answer.

**Arguments**

- `m` (`dict`): Unused.

**Returns**

- `bool`: True for half an hour after the last question.

## _question

```python
_question(kind: str, n: int) -> str
```

One question.

**Arguments**

- `kind` (`str`): Of ``SCALES``.
- `n` (`int`): Its place from 0.

**Returns**

- `str`: The words with the answers.

## mind_answer

```python
mind_answer(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Take an answer and ask the next question, or give the result.

Say, for example: "nearly every day".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``a`` the answer, ``stop`` or ``back``.

**Returns**

- `tuple[str, dict]`: The next question or the result.

**Raises**

- `ValueError`: When no questionnaire is open.

## mind_check

```python
mind_check(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Begin the questionnaire for low mood or for anxiety, one question at a time; or show earlier results.

Say, for example: "check my mood".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): Which, or ``h`` for the earlier ones.

**Returns**

- `tuple[str, dict]`: The first question.
