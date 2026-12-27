# core/device_links.py

[Source](../../../core/device_links.py) · [Index](../README.md)

Where the things a device hands in belong: a phone's location to Mnemosyne, health figures to Apollo, photos to Iris; and
what a TV page may show of your day. ``main.py`` calls ``connect`` once.

## connect

```python
connect(hub: DeviceHub, *, memory: Any=None, apollo: Any=None, iris: Any=None, chronos: Any=None, ask: Optional[Callable[[str, str, dict], dict]]=None) -> None
```

Connect the hub to the modules that are there.

**Arguments**

- `hub` (`DeviceHub`): The part that keeps the paired devices.
- `memory` (`Any`): Mnemosyne, for the location.
- `apollo` (`Any`): Apollo, for health figures.
- `iris` (`Any`): Iris, for photos.
- `chronos` (`Any`): Chronos, for the TV's agenda.
- `ask` (`Optional[Callable[[str, str, dict], dict]]`): Asks a module for something. Optional.

## _location

```python
_location(hub: DeviceHub, memory: Any, d: Device, v: dict) -> None
```

Take a device's place as yours, if it is the one you carry.

A tablet, laptop or TV may be at home while you are not, so they only count when no phone has said where it is today.

**Arguments**

- `hub` (`DeviceHub`): The part that keeps the paired devices.
- `memory` (`Any`): Mnemosyne.
- `d` (`Device`): The device.
- `v` (`dict`): ``lat`` and ``lon``.

## _Photos

```python
class _Photos
```

Adds new photos to Iris, together rather than one by one.

### _Photos.__init__

```python
__init__(iris: Any, folder: str, wait: float=20.0) -> None
```

Remember where the photos arrive.

**Arguments**

- `iris` (`Any`): Iris, who knows your pictures.
- `folder` (`str`): The folder to watch.
- `wait` (`float`): Seconds without a new photo before they are added. Defaults to ``20.0``.

### _Photos.new

```python
new(d: Device, path: str) -> None
```

A photo arrived.

**Arguments**

- `d` (`Device`): Where it came from.
- `path` (`str`): The file.

### _Photos._add

```python
_add() -> None
```

Add everything new in the folder.

## _tv

```python
_tv(hub: DeviceHub, chronos: Any, ask: Optional[Callable]) -> Callable[[], dict]
```

What the TV page shows by itself.

**Arguments**

- `hub` (`DeviceHub`): The part that keeps the paired devices.
- `chronos` (`Any`): Chronos, who knows your reminders.
- `ask` (`Optional[Callable]`): Asks a module. Optional.

**Returns**

- `Callable[[], dict]`: Gives ``agenda``, ``holiday`` and ``weather``, each at most a few minutes old.
