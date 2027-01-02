# modules/hermes/letters.py

[Source](../../../../modules/hermes/letters.py) · [Index](../../README.md)

One mail in full, whatever mailbox it came from: its text without signature, quotation and markup, its attachments, the way to leave
the mailing list, and codes or appointments in it. Nothing here opens a link or runs anything.

## PostError

```python
class PostError(RuntimeError)
```

Something about mail or calendar that didn't work, in words for you.

## Mail

```python
class Mail
```

A line in a list of mails. The same fields as the Google connection gives.

### Mail.to_dict

```python
to_dict() -> dict[str, str]
```

Write it as a plain dictionary.

**Returns**

- `dict[str, str]`: The fields by name.

## Letter

```python
class Letter
```

A whole mail.

## words_of

```python
words_of(value: Any) -> str
```

A header in readable letters.

**Arguments**

- `value` (`Any`): Such as ``=?UTF-8?B?...?=``.

**Returns**

- `str`: The words, on one line.

## _Plain

```python
class _Plain(HTMLParser)
```

Turns a web page's text into lines.

### _Plain.__init__

```python
__init__() -> None
```

Start empty.

### _Plain.handle_starttag

```python
handle_starttag(tag: str, attrs: list) -> None
```

A tag begins.

**Arguments**

- `tag` (`str`): Its name.
- `attrs` (`list`): Its attributes.

### _Plain.handle_endtag

```python
handle_endtag(tag: str) -> None
```

A tag ends.

**Arguments**

- `tag` (`str`): Its name.

### _Plain.handle_data

```python
handle_data(data: str) -> None
```

Text between tags.

**Arguments**

- `data` (`str`): The text.

## plain

```python
plain(page: str) -> str
```

The text of an HTML mail.

**Arguments**

- `page` (`str`): The HTML.

**Returns**

- `str`: Its text.

## tidy

```python
tidy(text: str) -> str
```

Text without invisible letters, long links and runs of empty lines.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `str`: The same, readable.

## own_part

```python
own_part(text: str) -> str
```

What the sender wrote, without the quoted mail under it and the signature.

**Arguments**

- `text` (`str`): The mail's text.

**Returns**

- `str`: The new part; all of it when nothing would be left.

## read

```python
read(mail: Message, number: str) -> Letter
```

A mail as it was sent, read into its parts.

**Arguments**

- `mail` (`Message`): The mail.
- `number` (`str`): Where it is kept.

**Returns**

- `Letter`: The parts.

## code_in

```python
code_in(text: str) -> Optional[str]
```

The sign-in code in a mail.

**Arguments**

- `text` (`str`): Subject and text.

**Returns**

- `Optional[str]`: The code, or None.

## ways_out

```python
ways_out(header: str) -> dict[str, str]
```

How a mailing list can be left.

**Arguments**

- `header` (`str`): The ``List-Unsubscribe`` line.

**Returns**

- `dict[str, str]`: ``web`` and ``mail`` where given.
