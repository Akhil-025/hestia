# modules/tethys/ops/devices.py

[Source](../../../../../modules/tethys/ops/devices.py) · [Index](../../../README.md)

Hardware, drivers, peripherals and processes (sections 4, 5 and 12).

## _devices

```python
_devices(id: str, title: str, phrases: 'str | list[str]', where: str, covers: str) -> None
```

Add a list of one kind of device.

**Arguments**

- `id` (`str`): Operation id.
- `title` (`str`): What it shows.
- `phrases` (`'str | list[str]'`): What you can say.
- `where` (`str`): PowerShell condition on each device.
- `covers` (`str`): Feature numbers.
