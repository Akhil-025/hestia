# modules/hermes/later_skills.py

[Source](../../../../modules/hermes/later_skills.py) · [Index](../../README.md)

What happens by the clock: a word before each appointment, mail that goes out later, mail that comes back to you, and standing rules for the
inbox. One thread looks at all of it.

## moment

```python
moment(text: str, now: datetime, morning: int=9) -> Optional[datetime]
```

A time to do something, from words.

**Arguments**

- `text` (`str`): Such as "tomorrow at 9" or "on Monday".
- `now` (`datetime`): The present time.
- `morning` (`int`): The hour when only a day is said. Defaults to ``9``.

**Returns**

- `Optional[datetime]`: The time; None when none is named.

## _said

```python
_said(t: datetime, now: datetime) -> str
```

A time in a sentence.

**Arguments**

- `t` (`datetime`): The time.
- `now` (`datetime`): The present time.

**Returns**

- `str`: Such as ``tomorrow, Saturday 2 January, at 9 AM``.

## lead_for

```python
lead_for(e: Any) -> int
```

How many minutes before an appointment you want to hear of it.

**Arguments**

- `e` (`Any`): The appointment.

**Returns**

- `int`: The minutes; 0 for never.

## reminders

```python
reminders(he: Any, now: datetime, events: list[Any]) -> list[str]
```

Appointments that begin soon, each told once.

**Arguments**

- `he` (`Any`): Hermes.
- `now` (`datetime`): The present time.
- `events` (`list[Any]`): What comes in the next hours.

**Returns**

- `list[str]`: What to tell you.

## outbox

```python
outbox(he: Any, now: float) -> list[str]
```

Send the mail whose time has come. Each is marked before it goes, so a crash can't send it twice.

**Arguments**

- `he` (`Any`): Hermes.
- `now` (`float`): The time.

**Returns**

- `list[str]`: What to tell you.

## _send_row

```python
_send_row(he: Any, r: dict, now: float) -> str
```

Send one waiting mail.

**Arguments**

- `he` (`Any`): Hermes.
- `r` (`dict`): It.
- `now` (`float`): The time.

**Returns**

- `str`: How it went.

## snoozed

```python
snoozed(he: Any, now: float) -> list[str]
```

Mail that you wanted to see again now.

**Arguments**

- `he` (`Any`): Hermes.
- `now` (`float`): The time.

**Returns**

- `list[str]`: What to tell you.

## tidy_up

```python
tidy_up(he: Any) -> int
```

Apply your standing rules to new mail.

**Arguments**

- `he` (`Any`): Hermes.

**Returns**

- `int`: How many mails were filed.

## start_clock

```python
start_clock(he: Any) -> None
```

Look at the clock every half minute, and at new mail every three. Only one such thread runs.

**Arguments**

- `he` (`Any`): Hermes.

## remind_before

```python
remind_before(he: Any, text: str, m: dict) -> tuple[str, dict]
```

How long before appointments you hear of them: ten minutes unless you change it, for all or for one.

Say, for example: "remind me 15 minutes before every meeting".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` and ``u``, the time; ``w`` one appointment; ``off`` to stop.

**Returns**

- `tuple[str, dict]`: How it is now.

**Raises**

- `ValueError`: When the appointment isn't found.

## put_out

```python
put_out(he: Any, d: dict, at: datetime) -> tuple[str, dict]
```

Keep a mail until its time.

**Arguments**

- `he` (`Any`): Hermes.
- `d` (`dict`): ``to``, ``address``, ``subject``, ``body`` and perhaps ``answers`` and ``files``.
- `at` (`datetime`): When it goes.

**Returns**

- `tuple[str, dict]`: A confirmation.

## send_later

```python
send_later(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Let the mail that I just read out to you go at another time; or send now what missed its time.

Say, for example: "send it tomorrow at 9 am".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``t``, the time.

**Returns**

- `tuple[str, dict]`: When it goes.

**Raises**

- `ValueError`: When there is no such mail or time.

## outbox_show

```python
outbox_show(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Mail that goes out later, or stop one.

Say, for example: "which mails are waiting to go out".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``stop`` and ``who``.

**Returns**

- `tuple[str, dict]`: The list, or that it was stopped.

**Raises**

- `ValueError`: When none fits.

## snooze

```python
snooze(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Bring the open mail back to you at another time.

Say, for example: "remind me of this mail tomorrow at 9".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``t``, the time; tomorrow morning when left out.

**Returns**

- `tuple[str, dict]`: When it comes back.

**Raises**

- `ValueError`: When no mail is open or the time has passed.

## _looking

```python
_looking() -> bool
```

Whether a mail is in front of you.

**Returns**

- `bool`: True if so.

## mail_rule

```python
mail_rule(he: Any, text: str, m: dict) -> Any
```

A standing rule for somebody's mail: archive it, star it or count it as read. It only touches new mail, and never bins any.

Say, for example: "always archive mail from Flipkart".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``do`` and ``who``; ``off`` to end one.

**Returns**

- `Any`: A question, then that it holds; or the rules.

**Raises**

- `ValueError`: When it can't be done.
