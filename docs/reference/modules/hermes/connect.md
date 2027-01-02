# modules/hermes/connect.py

[Source](../../../../modules/hermes/connect.py) · [Index](../../README.md)

Which mailboxes and calendars you connected. Passwords and calendar addresses are in the vault; the list beside it holds only names.

## accounts

```python
accounts() -> dict[str, list[dict]]
```

What is connected.

**Returns**

- `dict[str, list[dict]]`: ``mailboxes`` and ``calendars``.

## keep

```python
keep(kind: str, row: dict, by: str) -> None
```

Add an account to the list, or replace it.

**Arguments**

- `kind` (`str`): ``mailboxes`` or ``calendars``.
- `row` (`dict`): What to keep; no secret.
- `by` (`str`): The field that names it.

## forget

```python
forget(kind: str, value: str) -> bool
```

Take an account off the list.

**Arguments**

- `kind` (`str`): ``mailboxes`` or ``calendars``.
- `value` (`str`): Its address or name.

**Returns**

- `bool`: Whether it was there.

## _write

```python
_write(d: dict) -> None
```

Keep the list.

**Arguments**

- `d` (`dict`): The list.

## hub_from

```python
hub_from(config: dict, google: Any, tz: str, owner: Optional[Callable[[], str]]=None, vault: Any=None) -> Hub
```

Everything you connected, put together.

**Arguments**

- `config` (`dict`): The ``hermes`` section.
- `google` (`Any`): The Google connection. Optional in effect.
- `tz` (`str`): Your time zone.
- `owner` (`Optional[Callable[[], str]]`): Your name, for the From line. Optional.
- `vault` (`Any`): The store of secrets. Optional.

**Returns**

- `Hub`: The connections.
