# modules/hecate/lesson.py

[Source](../../../../modules/hecate/lesson.py) · [Index](../../README.md)

A lesson, taught by the whole team under Hecate: Mnemosyne brings what you already know and told her, Athena the documents, the facts and
the order of the ideas, Iris the drawing, Orpheus the narration, Metis another explanation when one didn't land and a judgement of answers
in your own words.

The lesson adapts. A wrong answer is explained from the mistake; when what an idea rests on wasn't firm either, the lesson goes back there
first. What stayed unclear is asked again at the end, and the next lesson on the subject begins with it.

## Teacher

```python
class Teacher
```

Gives lessons with the team.

### Teacher.__init__

```python
__init__(conductor: Conductor) -> None
```

Take over the class.

**Arguments**

- `conductor` (`Conductor`): Hecate.

### Teacher.now

```python
now() -> Optional[dict]
```

The lesson that was touched last and isn't finished.

**Returns**

- `Optional[dict]`: Its record.

### Teacher.warm

```python
warm() -> bool
```

Whether a short reply such as "b" or "next" belongs to a lesson.

**Returns**

- `bool`: True if so.

### Teacher.fits

```python
fits(words: str) -> bool
```

Whether some words can be an answer to the open question: they speak of what it speaks of.

**Arguments**

- `words` (`str`): What you said.

**Returns**

- `bool`: True if so.

### Teacher._of

```python
_of(topic: str) -> Optional[dict]
```

The latest lesson on a subject.

**Arguments**

- `topic` (`str`): The subject.

**Returns**

- `Optional[dict]`: Its record.

### Teacher.teach

```python
teach(topic: str, level: str='', wait: float=60.0) -> Run
```

Prepare a lesson with the team and give its first part.

**Arguments**

- `topic` (`str`): The subject.
- `level` (`str`): For whom, such as "a beginner". Defaults to ``''``.
- `wait` (`float`): Seconds to wait before answering that it is under way. Defaults to ``60.0``.

**Returns**

- `Run`: The work; its answer is the beginning of the lesson.

### Teacher._open

```python
_open(run: Run, topic: str, level: str, weak: list[str]) -> None
```

Write the lesson down and say its beginning.

**Arguments**

- `run` (`Run`): The finished preparation.
- `topic` (`str`): The subject.
- `level` (`str`): For whom.
- `weak` (`list[str]`): What was unclear last time.

### Teacher._get

```python
_get(number: int) -> dict
```

A lesson's record.

**Arguments**

- `number` (`int`): Its number.

**Returns**

- `dict`: The record.

### Teacher._part

```python
_part(r: dict) -> str
```

The current step with its question.

**Arguments**

- `r` (`dict`): The lesson.

**Returns**

- `str`: The text.

### Teacher._lesson

```python
_lesson() -> dict
```

The running lesson.

**Returns**

- `dict`: Its record.

**Raises**

- `ValueError`: When there is none.

### Teacher.answer

```python
answer(words: str) -> tuple[str, dict]
```

Judge an answer and go on from there.

**Arguments**

- `words` (`str`): A letter, one of the answers, or your own words.

**Returns**

- `tuple[str, dict]`: What comes next, and how the answer was.

### Teacher._mend

```python
_mend(r: dict, c: dict, chosen: str, said: str) -> tuple[str, dict]
```

After a wrong answer: go back to what it rests on, explain it another way, or move on and ask again at the end.

**Arguments**

- `r` (`dict`): The lesson.
- `c` (`dict`): The idea.
- `chosen` (`str`): The wrong answer.
- `said` (`str`): Metis's judgement, or empty.

**Returns**

- `tuple[str, dict]`: What comes next.

### Teacher._other

```python
_other(r: dict, c: dict, miss: str='', way: str='') -> str
```

An idea in another way.

**Arguments**

- `r` (`dict`): The lesson.
- `c` (`dict`): The idea.
- `miss` (`str`): The wrong answer that was given. Defaults to ``''``.
- `way` (`str`): How, such as "with an example". Defaults to ``''``.

**Returns**

- `str`: Metis's explanation, else the one that Athena planned for this.

### Teacher.again

```python
again(way: str='') -> tuple[str, dict]
```

Explain the current step once more, differently.

**Arguments**

- `way` (`str`): How. Defaults to ``''``.

**Returns**

- `tuple[str, dict]`: The explanation and the question.

### Teacher.aloud

```python
aloud() -> tuple[str, dict]
```

Have Orpheus read the current step.

**Returns**

- `tuple[str, dict]`: The file.

**Raises**

- `ValueError`: When there is no voice.

### Teacher.next

```python
next() -> tuple[str, dict]
```

Go to the next step without an answer; it comes back at the end.

**Returns**

- `tuple[str, dict]`: The step, or the end.

### Teacher._go_on

```python
_go_on(r: dict) -> tuple[str, dict]
```

The next step: a new one, then what has to be asked again, then the end.

**Arguments**

- `r` (`dict`): The lesson.

**Returns**

- `tuple[str, dict]`: Its text and ``step``, or the result.

### Teacher._end

```python
_end(r: dict) -> tuple[str, dict]
```

The result, and the offer to keep what wasn't firm for reviews.

**Arguments**

- `r` (`dict`): The lesson.

**Returns**

- `tuple[str, dict]`: The result, and the offer to keep what wasn't firm for reviews.

### Teacher.stop

```python
stop() -> str
```

End the lesson early; it can be continued.

**Returns**

- `str`: What stays.

### Teacher.go_on

```python
go_on() -> tuple[str, dict]
```

Take up a lesson that was stopped.

**Returns**

- `tuple[str, dict]`: The current step.

### Teacher.progress

```python
progress() -> tuple[str, dict]
```

Every lesson and how firm its ideas are.

**Returns**

- `tuple[str, dict]`: The list.

**Raises**

- `ValueError`: Without lessons.

### Teacher._firm

```python
_firm(r: dict) -> dict[str, float]
```

How firm each idea is that was asked; the latest answers count most.

**Arguments**

- `r` (`dict`): The lesson.

**Returns**

- `dict[str, float]`: Idea -> 0 to 1.

### Teacher._help

```python
_help(strength: str, topic: str, give: dict) -> dict
```

Ask one module for something, with details.

**Arguments**

- `strength` (`str`): What for.
- `topic` (`str`): The subject.
- `give` (`dict`): Its entities.

**Returns**

- `dict`: ``text`` and ``data``; empty when nobody could.

## _concepts

```python
_concepts(run: Run) -> list[dict]
```

The ideas that Athena planned.

**Arguments**

- `run` (`Run`): The preparation.

**Returns**

- `list[dict]`: They; empty when she couldn't.

## _question

```python
_question(c: dict) -> str
```

A question with its answers.

**Arguments**

- `c` (`dict`): The idea.

**Returns**

- `str`: The text.

## _spoken

```python
_spoken(c: dict) -> str
```

A step as it is read aloud.

**Arguments**

- `c` (`dict`): The idea.

**Returns**

- `str`: The text.

## fits

```python
fits(words: str) -> bool
```

Whether some words answer the open question of a lesson.

**Arguments**

- `words` (`str`): What you said.

**Returns**

- `bool`: True if so.

## warm

```python
warm() -> bool
```

Whether a short reply belongs to a lesson.

**Returns**

- `bool`: True if so.
