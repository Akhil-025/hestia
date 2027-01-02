# modules/hermes/triage_skills.py

[Source](../../../../modules/hermes/triage_skills.py) · [Index](../../README.md)

Sorts your inbox by what it wants from you, warns of mail that looks like fraud, and reminds you of people you want to stay in
touch with. It never answers, deletes or opens a link by itself.

## sort_mail

```python
sort_mail(sender: str, subject: str, body: str, sent: date, known: bool) -> dict
```

What a mail wants.

**Arguments**

- `sender` (`str`): The From line.
- `subject` (`str`): The title of the mail.
- `body` (`str`): Its text or preview.
- `sent` (`date`): When.
- `known` (`bool`): Whether you ever wrote to this person.

**Returns**

- `dict`: ``box`` (``fraud``, ``reply``, ``pay``, ``read`` or ``skip``), ``score`` and ``why``.

## waiting

```python
waiting(google: Any, today: date) -> list[dict]
```

Unread mail that wants an answer or a payment.

**Arguments**

- `google` (`Any`): The Google connection.
- `today` (`date`): The day that counts as today.

**Returns**

- `list[dict]`: ``who``, ``subject``, ``why``, ``kind``, ``text``, ``due`` and ``score``, the most pressing first.

## triage

```python
triage(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Your unread mail by what it wants from you.

Say, for example: "sort my inbox".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The groups.

## keep_touch

```python
keep_touch(he: Any, text: str, m: dict) -> tuple[str, dict]
```

People you want to hear from regularly.

Say, for example: "stay in touch with priya every 3 weeks".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``p`` with ``n`` and ``u``; or ``d``, someone you were in touch with.

**Returns**

- `tuple[str, dict]`: A confirmation or who is due.

**Raises**

- `ValueError`: When nobody is on the list.
