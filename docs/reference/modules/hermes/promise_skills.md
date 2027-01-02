# modules/hermes/promise_skills.py

[Source](../../../../modules/hermes/promise_skills.py) · [Index](../../README.md)

The log of promises, yours and other people's, kept from email and notes; and a brief before each meeting with somebody from
outside. Both read message previews only. Reminders and answers are written out for you to use; nothing is sent.

## _address

```python
_address(line: str) -> str
```

The first address in a header.

**Arguments**

- `line` (`str`): Such as ``Priya Rao <priya@example.com>``.

**Returns**

- `str`: In small letters, or "".

## _content

```python
_content(text: str) -> set[str]
```

The words that say what a promise is about.

**Arguments**

- `text` (`str`): The sentence.

**Returns**

- `set[str]`: Words of four letters and more, without the usual ones, cut to six letters.

## _topic

```python
_topic(subject: str) -> str
```

A subject without "Re:" and "Fwd:".

**Arguments**

- `subject` (`str`): The subject line.

**Returns**

- `str`: In small letters.

## between

```python
between(google: Any, who: str, days: int, most: int=25) -> list[dict]
```

Mail with one person or company, both ways.

**Arguments**

- `google` (`Any`): The Google connection.
- `who` (`str`): A name, address or domain.
- `days` (`int`): How far back.
- `most` (`int`): Messages each way. Defaults to ``25``.

**Returns**

- `list[dict]`: ``day``, ``mine``, ``who``, ``subject`` and ``text``, newest first.

## found

```python
found(mails: list, mine: bool, today: date) -> list[dict]
```

Clear promises in some mails.

**Arguments**

- `mails` (`list`): The messages, all sent by you or all received.
- `mine` (`bool`): Whether you sent them.
- `today` (`date`): For mails without a readable date.

**Returns**

- `list[dict]`: ``by``, ``who``, ``text``, ``due``, ``subject``, ``mail`` and ``said`` (the day).

## proof

```python
proof(p: dict, mails: list) -> str
```

A later mail that shows a promise was kept: from the one who made it, in the same thread or about the same thing.

**Arguments**

- `p` (`dict`): The promise.
- `mails` (`list`): Mail of the same side, sent or received.

**Returns**

- `str`: The passage with its day, or "".

## pressing

```python
pressing(today: date, days: int=2) -> list[dict]
```

Open promises that are late or due soon.

**Arguments**

- `today` (`date`): The day that counts as today.
- `days` (`int`): How far ahead. Defaults to ``2``.

**Returns**

- `list[dict]`: The entries, the longest overdue first.

## note

```python
note(r: dict, today: date) -> str
```

A short message for a promise: a friendly reminder, or a word about your own.

**Arguments**

- `r` (`dict`): The promise.
- `today` (`date`): The day that counts as today.

**Returns**

- `str`: The text.

## promise_log

```python
promise_log(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Bring the log of promises up to date and show what is late or due in the next two days, with a note for each.

Say, for example: "check my promise log".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: What is pressing, and the notes.

## _promised

```python
_promised(text: str, today: date) -> list[dict]
```

Clear promises in a note.

**Arguments**

- `text` (`str`): The note.
- `today` (`date`): The day that counts as today.

**Returns**

- `list[dict]`: As ``promises`` gives them.

## promise_set

```python
promise_set(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Mark a promise as done, drop it, or add one that wasn't in your mail.

Say, for example: "promise 3 is done" or "log a promise: Asha sends the drawings by Friday".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` with ``s``, or ``new``.

**Returns**

- `tuple[str, dict]`: A confirmation.

**Raises**

- `ValueError`: When there is no such entry.

## outsiders

```python
outsiders(e: Any) -> list[tuple[str, str]]
```

Who in a meeting isn't from your own organisation.

**Arguments**

- `e` (`Any`): The calendar event.

**Returns**

- `list[tuple[str, str]]`: Address and name; people with a free address count unless they are you.

## brief

```python
brief(he: Any, e: Any, now: datetime) -> list[str]
```

One minute's reading about a meeting.

**Arguments**

- `he` (`Any`): Hermes.
- `e` (`Any`): The event.
- `now` (`datetime`): The time.

**Returns**

- `list[str]`: Lines; what is known and what is guessed are marked.

## meetings_brief

```python
meetings_brief(he: Any, text: str, m: dict) -> tuple[str, dict]
```

A one-minute brief for each of today's meetings with somebody from outside; internal ones are left out.

Say, for example: "brief me on today's external meetings".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): Unused; "tomorrow" in the request moves it by a day.

**Returns**

- `tuple[str, dict]`: The briefs.
