# core/party_web.py

[Source](../../../core/party_web.py) · [Index](../README.md)

The party on the web. ``/party`` is the host's page, ``/party/screen`` the big screen, and ``/play`` what guests open on their
phones. Guests have no key of Hestia: while the room is open, the code lets them reach ``/play`` and ``/api/play`` and nothing
else (``core/device_web.gate`` asks ``guest_may``). When the room is closed these addresses are closed too.

The rules, the secrets and the points are in ``modules/dionysus/arcade.py``.

## room_of

```python
room_of(ui: Any) -> Optional[Any]
```

The open room.

**Arguments**

- `ui` (`Any`): The web UI.

**Returns**

- `Optional[Any]`: The room, or None.

## guest_may

```python
guest_may(ui: Any, path: str, method: str) -> bool
```

Whether somebody without a key may open an address now.

**Arguments**

- `ui` (`Any`): The web UI.
- `path` (`str`): The address.
- `method` (`str`): What the guest wants to do.

**Returns**

- `bool`: Only for the guests' page and only while the room is open.

## _slim

```python
_slim(state: dict) -> dict
```

Leave out the lines of a drawing that the page has already.

**Arguments**

- `state` (`dict`): What somebody may see.

**Returns**

- `dict`: The same, with ``from`` when lines were left out.

## register

```python
register(ui: Any) -> None
```

Add the pages.

**Arguments**

- `ui` (`Any`): The web UI; ``ui.dionysus`` is the module.

## _open

```python
_open(ui: Any, host: bool) -> dict
```

The state of the room for the host or the big screen.

**Arguments**

- `ui` (`Any`): The web UI.
- `host` (`bool`): Whether the host asks.

**Returns**

- `dict`: ``open`` and what is in it.

## _do

```python
_do(d: Any, b: dict) -> None
```

Carry out a button of the host.

**Arguments**

- `d` (`Any`): Dionysus.
- `b` (`dict`): ``do`` and its details.

**Raises**

- `ValueError`: When it can't be done now.
