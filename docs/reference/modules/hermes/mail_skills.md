# modules/hermes/mail_skills.py

[Source](../../../../modules/hermes/mail_skills.py) · [Index](../../README.md)

Working with mail, not only listing it: open one, hear it in full or in short, answer it, file it, save its attachments, get a sign-in code,
leave a mailing list, and be told when somebody writes.

The mails of the last list are numbered, and the one you opened is "it" until you open another.

## _Desk

```python
class _Desk
```

What lies in front of you: the last list and the open mail.

### _Desk.__init__

```python
__init__() -> None
```

Start empty.

### _Desk.fresh

```python
fresh() -> bool
```

Whether you looked at mail a short while ago, so that "it" can mean one.

**Returns**

- `bool`: True if so.

## preview

```python
preview(draft: dict) -> None
```

Remember the mail that is being read out, so that you can give it a time instead of a yes.

**Arguments**

- `draft` (`dict`): ``to``, ``address``, ``subject``, ``body`` and perhaps ``answers`` and ``files``.

## opened

```python
opened() -> Optional[Letter]
```

The mail you opened last.

**Returns**

- `Optional[Letter]`: It, or None after twenty minutes.

## open_sender

```python
open_sender() -> str
```

The address that an answer to the open mail goes to.

**Returns**

- `str`: The address, or "".

## _address

```python
_address(line: str) -> str
```

The address in a From line.

**Arguments**

- `line` (`str`): Such as ``Raj <raj@x.in>``.

**Returns**

- `str`: The address, or "".

## _mine

```python
_mine(m: dict) -> bool
```

Whether a phrase like "archive it" means a mail: it says so, or you just looked at one.

**Arguments**

- `m` (`dict`): The named parts.

**Returns**

- `bool`: True if so.

## _ago

```python
_ago(header: str, tz: Any) -> str
```

When a mail came, in words.

**Arguments**

- `header` (`str`): Its date line.
- `tz` (`Any`): Your time zone.

**Returns**

- `str`: Such as ``10 minutes ago``, ``yesterday`` or ``3 Dec``.

## show_list

```python
show_list(he: Any, emails: list[Any], unread: bool=False, head: str='') -> dict
```

A numbered list of mails.

**Arguments**

- `he` (`Any`): Hermes.
- `emails` (`list[Any]`): They.
- `unread` (`bool`): Whether these are the unread ones. Defaults to ``False``.
- `head` (`str`): The first line; made up when empty. Defaults to ``''``.

**Returns**

- `dict`: The reply.

## _post

```python
_post(he: Any) -> Any
```

The mailboxes.

**Arguments**

- `he` (`Any`): Hermes.

**Returns**

- `Any`: The connections.

**Raises**

- `ValueError`: When there is none.

## _pick

```python
_pick(he: Any, m: dict) -> tuple[Any, str]
```

The mail that somebody means.

**Arguments**

- `he` (`Any`): Hermes.
- `m` (`dict`): The parts of ``_WHICH``.

**Returns**

- `tuple[Any, str]`: The connections and the mail's id.

**Raises**

- `ValueError`: When it can't be told.

## _quoted

```python
_quoted(v: str) -> str
```

A value for a search.

**Arguments**

- `v` (`str`): The value.

**Returns**

- `str`: In quotation marks when it has spaces.

## _open

```python
_open(he: Any, m: dict) -> tuple[Any, Letter]
```

Open the mail that somebody means.

**Arguments**

- `he` (`Any`): Hermes.
- `m` (`dict`): The parts of ``_WHICH``.

**Returns**

- `tuple[Any, Letter]`: The connections and the mail.

## _warn

```python
_warn(le: Letter) -> str
```

A warning about a mail that looks like fraud.

**Arguments**

- `le` (`Letter`): The mail.

**Returns**

- `str`: The warning, or "".

## open_mail

```python
open_mail(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Open a mail and give its text, without the quoted history under it. As in any mail program it then counts as read.

Say, for example: "read the latest email from Raj".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): Which one.

**Returns**

- `tuple[str, dict]`: The mail.

**Raises**

- `ValueError`: When there is none, or no further one.

## _read_now

```python
_read_now(g: Any, number: str) -> None
```

Count a mail as read, where that is allowed.

**Arguments**

- `g` (`Any`): The connections.
- `number` (`str`): The mail.

## _size

```python
_size(n: int) -> str
```

A file's size in words.

**Arguments**

- `n` (`int`): Bytes.

**Returns**

- `str`: Such as ``2.1 MB``.

## find_mail

```python
find_mail(he: Any, text: str, m: dict) -> dict
```

Mails from somebody or about something, numbered so that you can open one.

Say, for example: "find emails from Raj about the stack".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``who``, ``about`` and ``t``, the time.

**Returns**

- `dict`: The list.

## mail_summary

```python
mail_summary(he: Any, text: str, m: dict) -> tuple[str, dict]
```

What a mail says and what it wants from you, in a few lines. It is read by the language model on this laptop.

Say, for example: "summarise the latest email".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): Which one.

**Returns**

- `tuple[str, dict]`: The summary.

## reply

```python
reply(he: Any, text: str, m: dict) -> Any
```

Answer a mail with your words, in the same conversation. You hear the whole answer and say yes before it goes.

Say, for example: "reply to the latest email from Raj saying I will be there at 5".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): Which one, and ``b`` what to say.

**Returns**

- `Any`: A question, then that it went.

**Raises**

- `ValueError`: When it can't be answered.

## _worded

```python
_worded(he: Any, words: str, name: str) -> str
```

Your words as a mail: a greeting, what you said, your name. Nothing is added to what you said.

**Arguments**

- `he` (`Any`): Hermes.
- `words` (`str`): What you said.
- `name` (`str`): The other person.

**Returns**

- `str`: The text.

## write_mail

```python
write_mail(he: Any, text: str, m: dict) -> Any
```

Write to somebody with your own words. You hear it all and say yes before it goes.

Say, for example: "send an email to Priya saying the drawings are ready".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``to``, ``b`` what to say and perhaps ``s``, the subject.

**Returns**

- `Any`: A question, then that it went.

## forward

```python
forward(he: Any, text: str, m: dict) -> Any
```

Send a mail on to somebody else, with its attachments. You say yes first.

Say, for example: "forward the latest email from Raj to priya@example.com".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): Which one, ``to`` and perhaps ``b``, a word with it.

**Returns**

- `Any`: A question, then that it went.

**Raises**

- `ValueError`: When the address isn't known.

## file_mail

```python
file_mail(he: Any, text: str, m: dict) -> Any
```

Archive a mail, put it into the bin, star it or mark it as read. The bin and anything with several mails ask first; nothing is deleted for good.

Say, for example: "archive the latest email from Flipkart".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): Which one and what to do.

**Returns**

- `Any`: What was done, or a question.

**Raises**

- `ValueError`: When nothing is meant.

## attachments

```python
attachments(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Save what is attached to a mail into Downloads/Hestia. Programs and scripts are left out, because that is how most malware comes.

Say, for example: "save the attachments from the latest email from Raj".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): Which one; the open mail when nothing is said.

**Returns**

- `tuple[str, dict]`: Where they are.

**Raises**

- `ValueError`: When nothing is attached.

## _safe_name

```python
_safe_name(name: str) -> str
```

A file name that stays in its folder.

**Arguments**

- `name` (`str`): From the mail.

**Returns**

- `str`: The name without a path or odd letters.

## mail_code

```python
mail_code(he: Any, text: str, m: dict) -> tuple[str, dict]
```

The sign-in code from a mail of the last half hour. It is shown to you only; give it to nobody who calls.

Say, for example: "what's the verification code".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``who`` sent it.

**Returns**

- `tuple[str, dict]`: The code and who sent it.

**Raises**

- `ValueError`: When there is none.

## newsletters

```python
newsletters(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Who sends you bulk mail, the busiest first.

Say, for example: "which newsletters do I get".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The senders.

## unsubscribe

```python
unsubscribe(he: Any, text: str, m: dict) -> Any
```

Leave a mailing list in the way that the sender states for it. I never open a link from the text of a mail.

Say, for example: "unsubscribe from Flipkart".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``who``, or the open mail.

**Returns**

- `Any`: A question, then what was done.

**Raises**

- `ValueError`: When the sender offers no way.

## _one_click

```python
_one_click(url: str) -> None
```

Leave a list with the single request that the standard defines (RFC 8058).

**Arguments**

- `url` (`str`): The address from the mail's header.

**Raises**

- `PostError`: When it points into your own network or doesn't work.

## contact

```python
contact(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Remember somebody's address, or look it up in your mail.

Say, for example: "Priya's email is priya@example.com".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``p`` and ``a``, or ``p2``.

**Returns**

- `tuple[str, dict]`: The address.

**Raises**

- `ValueError`: When it isn't known.

## address_of

```python
address_of(he: Any, who: str, ask: bool=True) -> Optional[str]
```

Somebody's address: one you told me, or the one you exchanged mail with.

**Arguments**

- `he` (`Any`): Hermes.
- `who` (`str`): The name.
- `ask` (`bool`): Whether several people of that name are a reason to give up. Defaults to ``True``.

**Returns**

- `Optional[str]`: The address, or None when it isn't clear.

## watch_mail

```python
watch_mail(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Be told when a person writes, or when an important mail comes. I look every three minutes.

Say, for example: "tell me when Priya emails me".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``who`` to watch; ``imp`` for important mail; ``off`` to end one.

**Returns**

- `tuple[str, dict]`: What is watched.

## look

```python
look(he: Any, now: float) -> list[str]
```

New mail that you wanted to hear about, each only once.

**Arguments**

- `he` (`Any`): Hermes.
- `now` (`float`): The time.

**Returns**

- `list[str]`: What to tell you.

## start_watch

```python
start_watch(he: Any) -> None
```

Begin to look at the clock and for new mail, if that doesn't run yet.

**Arguments**

- `he` (`Any`): Hermes.

## connection

```python
connection(he: Any, text: str, m: dict) -> tuple[str, dict]
```

What is connected and what is wrong with it; "connect google" opens the sign-in page.

Say, for example: "is my email connected" or "connect google".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``go`` to sign in to Google.

**Returns**

- `tuple[str, dict]`: The state and what to do.

**Raises**

- `ValueError`: When nothing can be tried.
