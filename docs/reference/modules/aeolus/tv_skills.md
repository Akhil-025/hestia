# modules/aeolus/tv_skills.py

[Source](../../../../modules/aeolus/tv_skills.py) · [Index](../../README.md)

The television: play, pause, volume, inputs, apps and the buttons of its remote, through Home Assistant.

A command goes to a television or to nothing: it never falls back to this computer's volume or screen. What the television's integration
says it can do decides, and "done" means that the hub reports the new state. Buttons and most apps report nothing back, so for those the
answer is that it was sent.

## _is_tv

```python
_is_tv(d: Device) -> bool
```

Whether a media player is a television rather than a speaker.

**Arguments**

- `d` (`Device`): The device.

**Returns**

- `bool`: True if so.

## _television

```python
_television(ae: Any, m: dict) -> tuple[Device, list[Device]]
```

The television that is meant.

**Arguments**

- `ae` (`Any`): Aeolus.
- `m` (`dict`): ``room`` or ``room2``.

**Returns**

- `tuple[Device, list[Device]]`: The television and all devices.

**Raises**

- `ValueError`: When there is none, it isn't clear which, you may not use it, or it is offline.

## _need

```python
_need(d: Device, what: str) -> None
```

Refuse what the television's integration can't do.

**Arguments**

- `d` (`Device`): The television.
- `what` (`str`): Of ``_CAN``.

**Raises**

- `ValueError`: When it can't, with what it can.

## _after

```python
_after(ae: Any, d: Device, right: Any) -> Optional[Device]
```

Look at the television again until it shows what was asked.

**Arguments**

- `ae` (`Any`): Aeolus.
- `d` (`Device`): The television.
- `right` (`Any`): Says whether a new state is the wanted one.

**Returns**

- `Optional[Device]`: The television in the wanted state, or None when it never showed it.

## _level

```python
_level(d: Device) -> Optional[int]
```

The volume in percent.

**Arguments**

- `d` (`Device`): The television.

**Returns**

- `Optional[int]`: The volume, or None when it doesn't say.

## _say

```python
_say(ok: Any, done: str, name: str) -> tuple[str, dict]
```

An answer that says no more than the television confirmed.

**Arguments**

- `ok` (`Any`): Whether the new state was seen.
- `done` (`str`): What to say then.
- `name` (`str`): The television's name.

**Returns**

- `tuple[str, dict]`: The words and their status.

## tv

```python
tv(ae: Any, text: str, m: dict) -> tuple[str, dict]
```

Control the television: play, pause, skip, volume, mute, inputs, apps, channels and the buttons of its remote.

Say, for example: "pause the tv".

**Arguments**

- `ae` (`Any`): Aeolus.
- `text` (`str`): The request.
- `m` (`dict`): What to do and on which television.

**Returns**

- `tuple[str, dict]`: What the television confirmed, or that it was only sent.

**Raises**

- `ValueError`: When there is no such television or it can't do that.
