# core/device_words.py

[Source](../../../core/device_words.py) · [Index](../README.md)

Which words mean one of your devices.

"Lock my desktop" is an errand for a desktop only if one is connected; otherwise it belongs to Tethys, and "turn off the
TV" belongs to the house. The device hub keeps this list up to date, and the phrases in ``modules/hestia/devices.py`` ask it.

## names

```python
names(rows: list[tuple[str, str, bool]]) -> None
```

Keep the connected devices.

**Arguments**

- `rows` (`list[tuple[str, str, bool]]`): Name, kind, and whether the companion runs on it.

## hub

```python
hub(kind: str) -> None
```

Say what the hub itself runs on, so that "my laptop" can keep meaning this computer.

**Arguments**

- `kind` (`str`): ``laptop`` or ``desktop``.

## hub_kind

```python
hub_kind() -> str
```

What the hub itself runs on.

**Returns**

- `str`: ``laptop`` or ``desktop``.

## plain

```python
plain(words: str) -> str
```

A device's name without "my" and "the".

**Arguments**

- `words` (`str`): Such as "my work laptop".

**Returns**

- `str`: Such as "work laptop".

## named_in

```python
named_in(text: str) -> str
```

The device a whole request is about, when nothing says which of its words are the name.

**Arguments**

- `text` (`str`): Such as "how much battery does my phone have".

**Returns**

- `str`: Such as "phone"; the longest connected name first, then a kind of device, else "".

## is_device

```python
is_device(words: str) -> bool
```

Whether some words mean a device, connected or not.

**Arguments**

- `words` (`str`): The words.

**Returns**

- `bool`: True for a kind of device or a connected device's name.

## means

```python
means(words: str, errand: bool=False) -> bool
```

Whether some words mean a connected device.

**Arguments**

- `words` (`str`): The words.
- `errand` (`bool`): Only devices that can carry out errands, and not this computer. Defaults to ``False``.

**Returns**

- `bool`: True if so.

## connected

```python
connected() -> list[tuple[str, str, bool]]
```

The connected devices.

**Returns**

- `list[tuple[str, str, bool]]`: Name in small letters, kind, and whether the companion runs on it.
