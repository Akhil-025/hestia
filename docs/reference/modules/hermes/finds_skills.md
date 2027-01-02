# modules/hermes/finds_skills.py

[Source](../../../../modules/hermes/finds_skills.py) · [Index](../../README.md)

What is buried in your mail: bills with their dates, parcels on their way, tickets, files that somebody sent, a whole conversation; and a mail
turned into a task, a file sent to somebody, and groups of people.

## _date_near

```python
_date_near(text: str, rx: re.Pattern, today: date) -> Optional[date]
```

The day that stands after certain words.

**Arguments**

- `text` (`str`): The mail.
- `rx` (`re.Pattern`): The words.
- `today` (`date`): Today.

**Returns**

- `Optional[date]`: The day.

## bills

```python
bills(he: Any, today: date) -> list[dict]
```

Bills in the mail of the last weeks that don't look paid.

**Arguments**

- `he` (`Any`): Hermes.
- `today` (`date`): Today.

**Returns**

- `list[dict]`: ``who``, ``what``, ``amount``, ``due`` and ``mail``, the soonest first.

## mail_dues

```python
mail_dues(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Bills that came by mail: who, how much and until when.

Say, for example: "which bills came by mail".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The bills, the soonest first.

## _lay

```python
_lay(rows: list[dict]) -> None
```

Number these mails, so that "open 1" works.

**Arguments**

- `rows` (`list[dict]`): Each with its ``mail``.

## parcels

```python
parcels(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Your orders and how far they are, from the shops' mails.

Say, for example: "where are my parcels".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``who``, one shop.

**Returns**

- `tuple[str, dict]`: The open ones first.

## mail_tickets

```python
mail_tickets(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Tickets and bookings in your mail, those still to come first.

Say, for example: "any tickets in my mail".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The bookings with day and number.

## mail_files

```python
mail_files(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Files that somebody sent you, numbered by their mail.

Say, for example: "find the pdf Raj sent me".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``k``, the kind of file, ``who`` and ``about``.

**Returns**

- `tuple[str, dict]`: The files with their mails.

**Raises**

- `ValueError`: When there is none.

## conversation

```python
conversation(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Both sides of a mail conversation in order, oldest first.

Say, for example: "show my conversation with Raj".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``who`` and ``about``; the open mail when nothing is said.

**Returns**

- `tuple[str, dict]`: The mails.

**Raises**

- `ValueError`: When there is none.

## _open_now

```python
_open_now() -> bool
```

Whether a mail is open.

**Returns**

- `bool`: True if so.

## mail_task

```python
mail_task(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Put what the open mail asks of you onto your to-do list.

Say, for example: "turn this email into a task".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: What was noted.

**Raises**

- `ValueError`: When no mail is open or the list can't be reached.

## people

```python
people(he: Any, words: str) -> tuple[list[str], list[str]]
```

The addresses behind "Raj, Priya and my project group".

**Arguments**

- `he` (`Any`): Hermes.
- `words` (`str`): Names, addresses or groups.

**Returns**

- `tuple[list[str], list[str]]`: The addresses, and the names without one.

## mail_group

```python
mail_group(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Give several people one name, so that one sentence writes to all of them.

Say, for example: "my project group is Raj, Priya and Anil".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``g`` the name, ``p`` the people.

**Returns**

- `tuple[str, dict]`: Who is in it.

## send_file

```python
send_file(he: Any, text: str, m: dict) -> Any
```

Mail a file from this laptop to somebody. You see which file and who, and say yes first.

Say, for example: "email report.pdf to Priya".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``f`` the file, ``to`` and perhaps ``b``, a word with it.

**Returns**

- `Any`: A question, then that it went.

**Raises**

- `ValueError`: When the file or the address isn't found.

## mail_brief

```python
mail_brief(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Your mail and day at a glance: who waits for an answer, bills soon due, parcels today, the next appointments and what goes out later.

Say, for example: "give me my mail briefing".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The overview.
