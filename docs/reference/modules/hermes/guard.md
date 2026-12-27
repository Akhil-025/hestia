# modules/hermes/guard.py

[Source](../../../../modules/hermes/guard.py) · [Index](../../README.md)

The send guard. Before an email goes out, it is checked for the usual
regrets: a recipient who isn't among your contacts, "attached" with nothing
attached, something that looks like a password, card or account number, a
message sent in the middle of the night, or a body that is mostly capitals.
Each warning is added to the confirmation question; you still decide.
(Sorting unread mail is ``inbox_zero``'s job, in the engine.)

## check_draft

```python
check_draft(to: str, subject: str, body: str, *, known: Iterable[str]=(), now: Optional[datetime]=None, has_attachment: bool=False) -> list[str]
```

Warnings worth hearing before an email is sent.

**Arguments**

- `to` (`str`): Recipient address.
- `subject` (`str`): Subject line.
- `body` (`str`): Body text.
- `known` (`Iterable[str]`): Your saved contacts' addresses. Defaults to ``()``.
- `now` (`Optional[datetime]`): The time of sending (local). Optional; now.
- `has_attachment` (`bool`): Whether a file is attached. Defaults to ``False``.

**Returns**

- `list[str]`: Short warnings, most important first; empty when nothing stands out.
