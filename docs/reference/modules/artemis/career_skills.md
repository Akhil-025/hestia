# modules/artemis/career_skills.py

[Source](../../../../modules/artemis/career_skills.py) · [Index](../../README.md)

The one skill to prove next for the job you want: real openings are counted, compared with what your resume shows, and the gap that
opens the most doors becomes a project for two weekends. Your resume stays on this computer; only the role and place are searched.

## skills_in

```python
skills_in(text: str) -> set[str]
```

The skills a text names.

**Arguments**

- `text` (`str`): An advert or resume.

**Returns**

- `set[str]`: Their names.

## shown

```python
shown(resume: str) -> dict[str, str]
```

What a resume says about each skill it names.

**Arguments**

- `resume` (`str`): Its text.

**Returns**

- `dict[str, str]`: Skill to ``proved`` (something was done with it) or ``claimed`` (it is only listed).

## years_in

```python
years_in(text: str) -> float
```

How many years of experience an advert asks for.

**Arguments**

- `text` (`str`): The advert.

**Returns**

- `float`: The lower number; -1 when it says nothing.

## resume_set

```python
resume_set(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

Remember where your resume is.

Say, for example: "my resume is resume.pdf".

**Arguments**

- `ar` (`Any`): Artemis.
- `text` (`str`): The request.
- `m` (`dict`): ``f``, the file.

**Returns**

- `tuple[str, dict]`: What it shows.

## _project

```python
_project(skill: str, role: str, have: list[str]) -> list[str]
```

A project for two weekends that proves a skill.

**Arguments**

- `skill` (`str`): The skill.
- `role` (`str`): The job.
- `have` (`list[str]`): What you can prove already.

**Returns**

- `list[str]`: Lines: what, the four days, what to publish.

## career_gap

```python
career_gap(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

What current openings for a role ask for, what of it your resume proves, and the one gap to close with a two-weekend project.

Say, for example: "which skill should I prove next to become a design engineer in Pune".

**Arguments**

- `ar` (`Any`): Artemis.
- `text` (`str`): The request.
- `m` (`dict`): ``role``, ``place`` and ``f``, a resume or other work.

**Returns**

- `tuple[str, dict]`: The skills in three groups, the gap, the project and the links.

**Raises**

- `ValueError`: Without a resume, or when too few openings can be read.
