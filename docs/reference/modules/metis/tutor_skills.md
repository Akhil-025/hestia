# modules/metis/tutor_skills.py

[Source](../../../../modules/metis/tutor_skills.py) · [Index](../../README.md)

Metis as the tutor: she explains an idea again in another way, starting from the mistake that was made, and judges answers given in your
own words.

## explain_again

```python
explain_again(met: Any, text: str, m: dict) -> tuple[str, dict]
```

Explain an idea in another way.

Say, for example: "explain this more simply: entropy measures how spread out energy is".

**Arguments**

- `met` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``idea``, ``way``; and from Hecate ``miss``, the wrong answer that was given, and ``name``.

**Returns**

- `tuple[str, dict]`: The explanation.

**Raises**

- `ValueError`: Without an idea, or without a model.

## judge_answer

```python
judge_answer(met: Any, text: str, m: dict) -> tuple[str, dict]
```

Judge an answer given in your own words.

Say, for example: "judge my answer: it always grows; question: what does entropy do in a closed
system".

**Arguments**

- `met` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``answer``, ``question`` and, where known, ``right``.

**Returns**

- `tuple[str, dict]`: What is right and what is missing; ``share`` from 0 to 1.

**Raises**

- `ValueError`: Without an answer or a question.
