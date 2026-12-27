# modules/aeolus/commands.py

[Source](../../../../modules/aeolus/commands.py) · [Index](../../README.md)

Turns a sentence into something to do in the house, finds the devices it means, and builds the Home Assistant calls.

``parse_command`` looks only at the words, so the router can use it without contacting the house. ``find`` matches the
words to real devices: a name you gave, a group, a room or floor with a kind of device, or everything of a kind.

## names

```python
names(words: Iterable[str]) -> None
```

Tell the router the names of real devices, rooms and groups, so "turn on Aladdin" is understood.

**Arguments**

- `words` (`Iterable[str]`): The names.

## seconds

```python
seconds(n: str, unit: str) -> int
```

A spoken duration in seconds.

**Arguments**

- `n` (`str`): The number, "a", "an" or "half an".
- `unit` (`str`): The unit of time.

**Returns**

- `int`: A spoken duration in seconds.

## strip_the

```python
strip_the(text: str) -> str
```

Drop articles and politeness around a name.

**Arguments**

- `text` (`str`): The words.

**Returns**

- `str`: The name.

## is_home_thing

```python
is_home_thing(text: str) -> bool
```

Whether some words name something in a house.

**Arguments**

- `text` (`str`): The words.

**Returns**

- `bool`: True for a kind of device or a name Aeolus knows.

## parse_command

```python
parse_command(text: str) -> Optional[dict]
```

Read one command.

**Arguments**

- `text` (`str`): Such as "turn off the bedroom lights".

**Returns**

- `Optional[dict]`: ``verb``, ``target``, its values, and ``delay`` or ``hold`` in seconds; None when it isn't about
  the house.

## split_commands

```python
split_commands(text: str) -> list[dict]
```

Read several commands joined by "and", "then" or commas. "Turn off the fan and the lights" shares its verb.

**Arguments**

- `text` (`str`): The commands.

**Returns**

- `list[dict]`: The commands; empty unless every part is one.

## kinds_in

```python
kinds_in(text: str) -> tuple[str, ...]
```

The kinds of device some words mean.

**Arguments**

- `text` (`str`): The words.

**Returns**

- `tuple[str, ...]`: The kinds; empty when no kind is named.

## _same

```python
_same(a: str, b: str) -> bool
```

Whether two names are the same, ignoring case, plural and punctuation.

**Arguments**

- `a` (`str`): One name.
- `b` (`str`): The other.

**Returns**

- `bool`: True if so.

## find

```python
find(devices: list[Device], target: str, groups: Optional[dict[str, list[str]]]=None, only: tuple[str, ...]=()) -> list[Device]
```

The devices some words mean.

**Arguments**

- `devices` (`list[Device]`): Every device in the property.
- `target` (`str`): The words.
- `groups` (`Optional[dict[str, list[str]]]`): Your groups. Optional.
- `only` (`tuple[str, ...]`): Kinds the command makes sense for. Defaults to ``()``.

**Returns**

- `list[Device]`: The devices; empty when nothing fits.

## _shares

```python
_shares(name: str, text: str, place: str) -> bool
```

Whether a device's name has the thing word of a request in it.

**Arguments**

- `name` (`str`): The device's name.
- `text` (`str`): The request's words.
- `place` (`str`): The room in them, which doesn't count.

**Returns**

- `bool`: True if so.

## _narrow

```python
_narrow(fit: list[Device], text: str, place: str) -> list[Device]
```

For loose words such as "geyser" or "pump", keep the devices whose name has the word.

**Arguments**

- `fit` (`list[Device]`): Devices of a possible kind.
- `text` (`str`): The request's words.
- `place` (`str`): The room in them.

**Returns**

- `list[Device]`: The devices.

## fits

```python
fits(command: dict) -> tuple[str, ...]
```

The kinds of device a command makes sense for.

**Arguments**

- `command` (`dict`): The command to check.

**Returns**

- `tuple[str, ...]`: The kinds.

## sensitive

```python
sensitive(command: dict, d: Device) -> bool
```

Whether a command lets someone into the house or turns protection off, so it always needs a yes.

**Arguments**

- `command` (`dict`): The command to check.
- `d` (`Device`): The device.

**Returns**

- `bool`: True if so.

## calls

```python
calls(command: dict, d: Device) -> list[tuple[str, dict]]
```

The Home Assistant calls for one device.

**Arguments**

- `command` (`dict`): The command to check.
- `d` (`Device`): The device.

**Returns**

- `list[tuple[str, dict]]`: Service and values.

**Raises**

- `ValueError`: If the device can't do that. The message is shown to the user.

## wanted

```python
wanted(command: dict, d: Device) -> tuple[str, ...]
```

The states that show a command worked; empty when the state can't tell.

**Arguments**

- `command` (`dict`): The command to check.
- `d` (`Device`): The device.

**Returns**

- `tuple[str, ...]`: The states.

## describe

```python
describe(command: dict, name: str) -> str
```

A command in words, for confirmations and lists.

**Arguments**

- `command` (`dict`): The command to check.
- `name` (`str`): The device or target.

**Returns**

- `str`: Such as ``turn off the bedroom lights``.
