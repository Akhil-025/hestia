# modules/hestia/desk_skills.py

[Source](../../../../modules/hestia/desk_skills.py) · [Index](../../README.md)

What Hestia does herself at the desk: the few things today that only you can decide; a last check of finished work, which trusts
nobody's word; a look at her own mistakes that turns repeated corrections into rules; and the regular jobs that go with all of it.
Each module still does its own part; this file only asks them and puts the answers together.

## sort_day

```python
sort_day(mail: list, events: list, tasks: list, bills: list, promises: list, today: date) -> dict[str, list]
```

Put what is on the desk into three piles.

**Arguments**

- `mail` (`list`): Mail that waits, from Hermes.
- `events` (`list`): Events of today and tomorrow, from Hermes.
- `tasks` (`list`): Open tasks, from Hermes.
- `bills` (`list`): Bills due, from Pluto.
- `promises` (`list`): Promises due, from Hermes.
- `today` (`date`): The day that counts as today.

**Returns**

- `dict[str, list]`: ``decide``, ``hand`` and ``wait``. A decision has ``what``, ``by``, ``else`` (what happens otherwise), ``advice`` and ``from``.

## day_desk

```python
day_desk(core: Any, text: str, m: dict) -> tuple[str, dict]
```

One short page for the day: what only you can decide, what you can hand on, and what can wait, with drafts for the answers.

Say, for example: "what needs my decision today".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The page.

## _calc

```python
_calc(expr: str) -> Optional[float]
```

Work out a sum with the usual order of operations.

**Arguments**

- `expr` (`str`): Such as "12 + 3 x 4".

**Returns**

- `Optional[float]`: The result; None when it can't be worked out.

## _close

```python
_close(a: float, said: str) -> bool
```

Whether a result fits what was written, to the digits written.

**Arguments**

- `a` (`float`): The result.
- `said` (`str`): The written figure.

**Returns**

- `bool`: True if so.

## inspect

```python
inspect(work: str, sources: list[tuple[str, str]], links: dict[str, str]) -> list[dict]
```

Every checkable statement in some work, with a verdict.

**Arguments**

- `work` (`str`): The text.
- `sources` (`list[tuple[str, str]]`): Name and text of each source.
- `links` (`dict[str, str]`): Address to ``ok`` or what is wrong with it.

**Returns**

- `list[dict]`: ``item``, ``verdict`` (``pass``, ``fix`` or ``hold``) and ``why``.

## work_check

```python
work_check(core: Any, text: str, m: dict) -> tuple[str, dict]
```

The last look before work leaves your desk: every figure, name, date and link traced to a source, sums done again, and the result compared with what you asked for.

Say, for example: "check the finished work report.docx against data.pdf and notes.txt, I asked for a one-page summary of the tests".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``f`` the work, ``s`` the sources, ``a`` what you asked for; or ``t`` the text itself.

**Returns**

- `tuple[str, dict]`: The verdict, what must be repaired, and what I hold back.

**Raises**

- `ValueError`: When the work can't be found or holds nothing.

## lessons

```python
lessons(talk: list[dict]) -> list[dict]
```

Corrections that came more than once, by cause.

**Arguments**

- `talk` (`list[dict]`): ``query``, ``response`` and ``intent``, oldest first.

**Returns**

- `list[dict]`: ``cause``, ``times``, ``rule``, ``right`` and ``cases`` (the task, the old answer and your correction), the most frequent first.

## rules_for_chat

```python
rules_for_chat() -> str
```

The rules you agreed to, for the prompt of a talk.

**Returns**

- `str`: One line each, or "".

## coach_review

```python
coach_review(core: Any, text: str, m: dict) -> tuple[str, dict]
```

What you corrected more than once in the past week, one short rule for each, tried on one of those tasks.

Say, for example: "what should you learn from my corrections".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The rules, with before and after, and the exact change to my instructions.

## coach_rules

```python
coach_rules(core: Any, text: str, m: dict) -> Any
```

Adopt a rule that I offered, drop one, or show those I follow when we talk.

Say, for example: "adopt rule 1" or "show your rules".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``do`` with ``n``, or ``d``.

**Returns**

- `Any`: The rules, or a question first.

**Raises**

- `ValueError`: When there is no such rule.

## _times

```python
_times(when: dict) -> str
```

A trigger in words.

**Arguments**

- `when` (`dict`): The trigger.

**Returns**

- `str`: Such as "Monday at 08:40".

## _flows

```python
_flows(core: Any) -> Any
```

The workflows, which run what is regular.

**Arguments**

- `core` (`Any`): Hestia's core module.

**Returns**

- `Any`: They, or None when the background services are off.

## routine_list

```python
routine_list(core: Any, text: str, m: dict) -> tuple[str, dict]
```

The regular jobs by module, what to say for each, and which are on.

Say, for example: "show my routines".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The list.

## routine_set

```python
routine_set(core: Any, text: str, m: dict) -> Any
```

Let a regular job run by itself, or stop it. What comes out waits for you; nothing is sent.

Say, for example: "turn on the routine cash forecast at 7:30" or "turn off the routine lead finder".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``s``, ``n``, ``at`` and ``x``, a role or file that the job needs.

**Returns**

- `Any`: A question first, then the confirmation.

**Raises**

- `ValueError`: When there is no such job, or something it needs is missing.

## _reaches

```python
_reaches(say: str) -> str
```

Which ability a sentence of the list leads to.

**Arguments**

- `say` (`str`): The sentence.

**Returns**

- `str`: The intent, or "".

## _clock_time

```python
_clock_time(t: str) -> str
```

A time of day as "HH:MM".

**Arguments**

- `t` (`str`): Such as "7", "7.30", "7:30 pm".

**Returns**

- `str`: The time, or "" when there is none.
