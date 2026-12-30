# modules/hestia/team_skills.py

[Source](../../../../modules/hestia/team_skills.py) · [Index](../../README.md)

Words for Hecate as the head of the team (``modules/hecate/conductor.py``) and for lessons (``modules/hecate/lesson.py``). What a single
module can do alone stays with it: these phrases step aside when another ability knows the whole request.

## _alone

```python
_alone(text: str) -> bool
```

Whether one module knows a whole request.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `bool`: True if so.

## _asks

```python
_asks(text: str) -> bool
```

Whether a sentence is a request of its own, not an answer to a lesson's question.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `bool`: True if so.

## _joint

```python
_joint(m: dict) -> bool
```

Whether a request is one for the team.

**Arguments**

- `m` (`dict`): ``all``, the request.

**Returns**

- `bool`: True if so.

## _lead

```python
_lead(core: Any) -> Any
```

Hecate.

**Arguments**

- `core` (`Any`): Hestia's core module.

**Returns**

- `Any`: Her conductor.

**Raises**

- `ValueError`: When she isn't there.

## _class

```python
_class(core: Any) -> Any
```

The teacher.

**Arguments**

- `core` (`Any`): Hestia's core module.

**Returns**

- `Any`: The teacher.

**Raises**

- `ValueError`: When there is none.

## _strength

```python
_strength(words: str) -> str
```

The strength that some words mean.

**Arguments**

- `words` (`str`): Such as "the weather" or "what people say".

**Returns**

- `str`: Its name, or empty.

## team_run

```python
team_run(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Have several modules work on one goal: planned, side by side, checked and put together.

Say, for example: "research solid state batteries and make a presentation about it".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused; the whole request is the goal.

**Returns**

- `tuple[str, dict]`: The joint answer, or that they are at work.

## team_report

```python
team_report(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Who did what for the last goal, how useful it was and who stepped in.

Say, for example: "show how the team worked".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: Who did what for the last goal, how useful it was and who stepped in.

## team_stop

```python
team_stop(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Leave the goal that the team works on.

Say, for example: "stop the team".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: Whether there was one.

## team_rate

```python
team_rate(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Say whether the team's last answer helped, so that Hecate asks the right ones next time.

Say, for example: "that was really helpful".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``w``.

**Returns**

- `tuple[str, dict]`: What she takes from it.

## team_wish

```python
team_wish(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Say what the team should always look at, or leave out, for a kind of goal.

Say, for example: "always include the weather for trips".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``s`` what, ``k`` the kind of goal, ``off`` to leave it out.

**Returns**

- `tuple[str, dict]`: What was noted.

**Raises**

- `ValueError`: When the words name nothing that the team can look at.

## team_who

```python
team_who(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Who is good at what, and what Hecate learned about it.

Say, for example: "who is good at what".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The list.

## team_teach

```python
team_teach(core: Any, text: str, m: dict) -> tuple[str, dict]
```

A lesson by the whole team, step by step, that adapts to your answers.

Say, for example: "teach me thermodynamics".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``t`` the subject, ``lv`` for whom.

**Returns**

- `tuple[str, dict]`: The first step with a question.

**Raises**

- `ValueError`: Without a subject.

## team_lesson

```python
team_lesson(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Within a lesson: an answer, the next step, another explanation, or have it read aloud.

Say, for example: "my answer is b".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``a``, ``l`` or ``w`` an answer, ``n`` next, ``x`` another way, ``r`` aloud.

**Returns**

- `tuple[str, dict]`: What comes next.

## team_lessons

```python
team_lessons(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Your lessons and how firm their ideas are; go on with one, or stop it.

Say, for example: "show my lessons".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``go`` or ``stop``.

**Returns**

- `tuple[str, dict]`: The list or the step.
