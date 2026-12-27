# modules/hermes/skills.py

[Source](../../../../modules/hermes/skills.py) · [Index](../../README.md)

Hermes's deeper abilities: a brief before a meeting, and the promises made in recent email, by you and to you. Both
read only what Gmail and Google Calendar return for the search, and send nothing.

## _need

```python
_need(he: Any) -> Any
```

The Google connection.

**Arguments**

- `he` (`Any`): Hermes.

**Returns**

- `Any`: The connection.

**Raises**

- `ValueError`: If Google isn't connected.

## _name

```python
_name(sender: str) -> str
```

The person in an address line.

**Arguments**

- `sender` (`str`): Such as ``Priya Rao <priya@example.com>``.

**Returns**

- `str`: The name, or the address before the @.

## promises

```python
promises(text: str, today: date) -> list[dict]
```

Promises and requests in one message, with a day when one is named.

**Arguments**

- `text` (`str`): The message or its preview.
- `today` (`date`): The day it was sent, for "by Friday".

**Returns**

- `list[dict]`: ``kind`` (``promise`` or ``request``), ``text`` and ``due``.

## commitments

```python
commitments(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Promises you made and requests waiting for you, from the last weeks of email.

Say, for example: "what did I promise people by email".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: Both lists, the soonest first.

## _line

```python
_line(r: dict, d: Optional[date], who: bool) -> str
```

One entry in words.

**Arguments**

- `r` (`dict`): The entry.
- `d` (`Optional[date]`): When it is due.
- `who` (`bool`): Whether to name the person.

**Returns**

- `str`: One entry in words.

## _sent

```python
_sent(header: str) -> Optional[date]
```

The day of a message.

**Arguments**

- `header` (`str`): Its date header.

**Returns**

- `Optional[date]`: The day.

## meeting_brief

```python
meeting_brief(he: Any, text: str, m: dict) -> tuple[str, dict]
```

What you need before a meeting: when and where, recent mail with the people in it, and what is open between you.

Say, for example: "prepare me for my meeting with Priya".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``what`` and ``who`` name the meeting; the next one when empty.

**Returns**

- `tuple[str, dict]`: What you need before a meeting: when and where, recent mail with the
  people in it, and what is open between you.
