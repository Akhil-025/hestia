# modules/hermes/imap.py

[Source](../../../../modules/hermes/imap.py) · [Index](../../README.md)

Any mailbox with an address and an app password: Gmail, Yahoo, iCloud, Zoho, Fastmail, a college or a company. It only needs Python's own library.

Gmail understands its own search words here too; for other providers they are translated.

## _q

```python
_q(text: str) -> str
```

A value for an IMAP command. Nothing in it can end the command.

**Arguments**

- `text` (`str`): The value.

**Returns**

- `str`: In quotation marks.

## translate

```python
translate(query: str, today: Optional[date]=None) -> tuple[str, list[str]]
```

Gmail's search words as an IMAP search.

**Arguments**

- `query` (`str`): Such as ``from:raj is:unread newer_than:7d invoice``.
- `today` (`Optional[date]`): The day that counts as today. Optional.

**Returns**

- `tuple[str, list[str]]`: The folder (``inbox``, ``sent`` or ``all``) and the search words.

## Mailbox

```python
class Mailbox
```

One mailbox.

### Mailbox.__init__

```python
__init__(address: str, password: str, name: str='', incoming: str='', outgoing: str='', owner: str='') -> None
```

Say where it is; the connection is made when it is first needed.

**Arguments**

- `address` (`str`): The address.
- `password` (`str`): The app password.
- `name` (`str`): What you call it, such as "college". Defaults to the address.
- `incoming` (`str`): The IMAP server; known for common providers. Defaults to ``''``.
- `outgoing` (`str`): The SMTP server. Defaults to ``''``.
- `owner` (`str`): Your name, for the From line. Defaults to ``''``.

### Mailbox._why

```python
_why(exc: Exception) -> PostError
```

A failure in words that help.

**Arguments**

- `exc` (`Exception`): What happened.

**Returns**

- `PostError`: The words.

### Mailbox._conn

```python
_conn(folder: str='INBOX', write: bool=False) -> Any
```

The connection, with a folder open.

**Arguments**

- `folder` (`str`): The folder. Defaults to ``'INBOX'``.
- `write` (`bool`): Whether something will be changed. Defaults to ``False``.

**Returns**

- `Any`: The IMAP connection.

**Raises**

- `PostError`: When it can't be made.

### Mailbox.check

```python
check() -> None
```

Try both directions.

**Raises**

- `PostError`: When one doesn't work.

### Mailbox.folder

```python
folder(role: str) -> str
```

The name of a special folder.

**Arguments**

- `role` (`str`): ``inbox``, ``sent``, ``trash``, ``all`` or ``archive``.

**Returns**

- `str`: Its name here, or "" when there is none.

### Mailbox.search

```python
search(query: str, most: int=10) -> list[Mail]
```

Look for mails.

**Arguments**

- `query` (`str`): In Gmail's search words.
- `most` (`int`): How many at most, the newest. Defaults to ``10``.

**Returns**

- `list[Mail]`: The newest first.

**Raises**

- `PostError`: When the mailbox can't be read.

### Mailbox._has_all

```python
_has_all() -> bool
```

Whether one folder holds every mail.

**Returns**

- `bool`: True if so.

### Mailbox._search_in

```python
_search_in(folder: str, query: str, words: list[str], most: int) -> list[Mail]
```

Look for mails in one folder.

**Arguments**

- `folder` (`str`): The folder.
- `query` (`str`): In Gmail's search words.
- `words` (`list[str]`): The same for other providers.
- `most` (`int`): How many at most.

**Returns**

- `list[Mail]`: The newest first.

**Raises**

- `PostError`: When the folder can't be read.

### Mailbox._unicode_search

```python
_unicode_search(c: Any, query: str) -> tuple
```

Gmail's search with letters beyond English.

**Arguments**

- `c` (`Any`): The connection.
- `query` (`str`): The search.

**Returns**

- `tuple`: The server's answer.

### Mailbox._rows

```python
_rows(c: Any, folder: str, ids: list[bytes]) -> list[Mail]
```

The lines for some mails.

**Arguments**

- `c` (`Any`): The connection.
- `folder` (`str`): The folder.
- `ids` (`list[bytes]`): The mails.

**Returns**

- `list[Mail]`: The newest first.

### Mailbox.letter

```python
letter(folder: str, uid: str) -> Letter
```

A whole mail. Reading it doesn't mark it as read.

**Arguments**

- `folder` (`str`): The folder.
- `uid` (`str`): The mail.

**Returns**

- `Letter`: It.

**Raises**

- `PostError`: When it is gone or can't be read.

### Mailbox.change

```python
change(folder: str, uids: list[str], what: str) -> int
```

Change mails.

**Arguments**

- `folder` (`str`): Their folder.
- `uids` (`list[str]`): The mails.
- `what` (`str`): ``read``, ``unread``, ``star``, ``archive`` or ``trash``. Nothing is ever deleted for good.

**Returns**

- `int`: How many.

**Raises**

- `PostError`: When it didn't work.

### Mailbox._smtp

```python
_smtp() -> Any
```

The way out.

**Returns**

- `Any`: The SMTP connection, signed in.

**Raises**

- `PostError`: When it can't be made.

### Mailbox.send

```python
send(mail: EmailMessage) -> None
```

Send a mail.

**Arguments**

- `mail` (`EmailMessage`): It, without From.

**Raises**

- `PostError`: When it surely didn't go.

## when_of

```python
when_of(header: str) -> float
```

When a mail was sent, for sorting.

**Arguments**

- `header` (`str`): Its date line.

**Returns**

- `float`: Seconds since 1970; 0 when it can't be read.

## local

```python
local(header: str, tz: Any) -> Optional[datetime]
```

When a mail was sent, on your clock.

**Arguments**

- `header` (`str`): Its date line.
- `tz` (`Any`): Your time zone.

**Returns**

- `Optional[datetime]`: The time.
