# modules/mnemosyne/tutor_skills.py

[Source](../../../../modules/mnemosyne/tutor_skills.py) · [Index](../../README.md)

Four weeks of evening lessons of about 20 minutes. A short test first, so that what you know is skipped; then one idea a day with
something to do, old questions coming back when you are about to forget them, a hint before the answer, and a look back every week.

## _course

```python
_course(name: str='') -> dict
```

The course that is running.

**Arguments**

- `name` (`str`): Its skill; the latest when empty. Defaults to ``''``.

**Returns**

- `dict`: The record.

**Raises**

- `ValueError`: When there is none.

## right

```python
right(answer: str, model: str, question: str='') -> Optional[bool]
```

Whether an answer says what it should, judged by its words and figures.

**Arguments**

- `answer` (`str`): What you said.
- `model` (`str`): The right answer.
- `question` (`str`): The question; words of it prove nothing. Defaults to ``''``.

**Returns**

- `Optional[bool]`: True or False when it is clear, None when somebody should judge.

## judged

```python
judged(answer: str, model: str, question: str) -> tuple[bool, str]
```

The verdict on an answer, with the reason; a model is asked only when words alone don't settle it.

**Arguments**

- `answer` (`str`): What you said.
- `model` (`str`): The right answer.
- `question` (`str`): The question.

**Returns**

- `tuple[bool, str]`: Whether it is right, and why not.

## course_start

```python
course_start(mn: Any, text: str, m: dict) -> tuple[str, dict]
```

Plan four weeks around one project of yours, and begin with a short test of what you already know.

Say, for example: "start an evening course in CFD, project: flow over my car model".

**Arguments**

- `mn` (`Any`): Mnemosyne.
- `text` (`str`): The request.
- `m` (`dict`): ``s`` the skill, ``p`` the project.

**Returns**

- `tuple[str, dict]`: The test.

## _next_idea

```python
_next_idea(c: dict) -> Optional[int]
```

The next idea that isn't learned.

**Arguments**

- `c` (`dict`): The course.

**Returns**

- `Optional[int]`: Its place, or None at the end.

## _ask

```python
_ask(c: dict, today: date) -> Optional[dict]
```

An old question that is due.

**Arguments**

- `c` (`dict`): The course.
- `today` (`date`): The day that counts as today.

**Returns**

- `Optional[dict]`: The card, those you got wrong first.

## _lesson

```python
_lesson(c: dict, i: int, facts: str) -> dict
```

An idea with an example from your work, something to do and a question.

**Arguments**

- `c` (`dict`): The course.
- `i` (`int`): The idea.
- `facts` (`str`): What Hestia knows about your work.

**Returns**

- `dict`: ``idea``, ``example``, ``do``, ``question``, ``answer`` and ``hint``.

## course_today

```python
course_today(mn: Any, text: str, m: dict) -> tuple[str, dict]
```

This evening's part: first an old question that is due, then one new idea with something to do.

Say, for example: "today's lesson".

**Arguments**

- `mn` (`Any`): Mnemosyne.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The question, or the lesson.

## course_answer

```python
course_answer(mn: Any, text: str, m: dict) -> tuple[str, dict]
```

Your answer in the evening course: a hint before the solution, and a plain word when it is wrong.

Say, for example: "course answer: the pressure drops where the flow is fast".

**Arguments**

- `mn` (`Any`): Mnemosyne.
- `text` (`str`): The request.
- `m` (`dict`): ``a``, the answer.

**Returns**

- `tuple[str, dict]`: The verdict and what comes next.

**Raises**

- `ValueError`: When no question is open.

## _look_back

```python
_look_back(c: dict) -> str
```

What was missed, and what that changes.

**Arguments**

- `c` (`dict`): The course.

**Returns**

- `str`: Sentences.

## course_review

```python
course_review(mn: Any, text: str, m: dict) -> tuple[str, dict]
```

What you keep missing, and the plan changed for it; or end the course.

Say, for example: "how is my course going".

**Arguments**

- `mn` (`Any`): Mnemosyne.
- `text` (`str`): The request.
- `m` (`dict`): ``stop`` to end it.

**Returns**

- `tuple[str, dict]`: The look back.
