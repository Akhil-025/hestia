# modules/metis/listen_skills.py

[Source](../../../../modules/metis/listen_skills.py) · [Index](../../README.md)

Texts that other people or your own notes hold: what customers complain about most, in their words, and a task you did once turned
into steps for somebody on their first day. Names, contact details and passwords are taken out before anything is shown or written.

## rows_of

```python
rows_of(path: Path) -> list[dict]
```

What customers wrote, from a table or a text.

**Arguments**

- `path` (`Path`): A .csv, .xlsx, .txt or other readable file; in a text every paragraph or list item is one voice.

**Returns**

- `list[dict]`: ``text``, ``who`` (to count each person once), ``day`` (or None) and ``link``.

**Raises**

- `ValueError`: When a table has no column with texts.

## _day

```python
_day(t: str) -> Optional[date]
```

A date in a cell.

**Arguments**

- `t` (`str`): Such as "2026-12-03 10:22" or "3/12/2026".

**Returns**

- `Optional[date]`: The day.

## hide

```python
hide(text: str, names: set[str]) -> str
```

A quote without names, addresses and numbers of people.

**Arguments**

- `text` (`str`): The words.
- `names` (`set[str]`): Names that stand in the table.

**Returns**

- `str`: The rest is exact.

## group

```python
group(texts: list[str]) -> list[int]
```

Put texts about the same problem together.

**Arguments**

- `texts` (`list[str]`): What people wrote.

**Returns**

- `list[int]`: The group of each.

## _label

```python
_label(texts: list[str]) -> str
```

A plain name for a group: the words most of its texts share.

**Arguments**

- `texts` (`list[str]`): The texts.

**Returns**

- `str`: Two or three words.

## feedback

```python
feedback(me: Any, text: str, m: dict) -> tuple[str, dict]
```

The five problems that most customers have, with two exact quotes each, whether they grow, what to fix first, and what people love.

Say, for example: "analyse the customer feedback in reviews.csv".

**Arguments**

- `me` (`Any`): Metis.
- `text` (`str`): The request with one or more files.
- `m` (`dict`): ``rest`` of it.

**Returns**

- `tuple[str, dict]`: The themes.

**Raises**

- `ValueError`: When there is too little to sort.

## tasks_in

```python
tasks_in(text: str) -> list[str]
```

The actions in some notes, in order.

**Arguments**

- `text` (`str`): Notes or a transcript.

**Returns**

- `list[str]`: One action each.

## _named

```python
_named(steps: list[int]) -> str
```

Some steps in words.

**Arguments**

- `steps` (`list[int]`): Their numbers.

**Returns**

- `str`: "step 2" or "steps 1 and 4".

## process_guide

```python
process_guide(me: Any, text: str, m: dict) -> tuple[str, dict]
```

A task you did once as steps for somebody's first day, with the places where they would get stuck and which steps a program could take over.

Say, for example: "write a procedure for the weekly report: I open the sales sheet, filter the last week, then export it and send it".

**Arguments**

- `me` (`Any`): Metis.
- `text` (`str`): The request with notes, or a file or recording.
- `m` (`dict`): ``t`` or ``t2`` the task, ``q`` or ``q2`` the notes, ``f`` a file.

**Returns**

- `tuple[str, dict]`: The steps, the open questions, and the file.

**Raises**

- `ValueError`: When the notes hold no steps.
