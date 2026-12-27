# core/resources.py

[Source](../../../core/resources.py) · [Index](../README.md)

Keeps Hestia's background work from slowing the computer down: how busy it is, and how many heavy things may run at once.

## gpu

```python
gpu() -> Optional[dict]
```

The graphics card.

**Returns**

- `Optional[dict]`: ``name``, ``used`` percent, ``free_gb``, ``total_gb`` and ``celsius``; None without an NVIDIA card.

## idle

```python
idle() -> Optional[float]
```

How long nobody has touched keyboard and mouse.

**Returns**

- `Optional[float]`: Seconds; None where it can't be known.

## Resources

```python
class Resources
```

How busy the computer is, and the limits for heavy work.

### Resources.__init__

```python
__init__(config: Optional[dict]=None) -> None
```

Set the limits.

**Arguments**

- `config` (`Optional[dict]`): The ``resources:`` section. Optional.

### Resources.now

```python
now() -> dict
```

The computer's state, at most ten seconds old.

**Returns**

- `dict`: ``cpu``, ``free_ram_gb``, ``free_disk_gb``, ``battery``, ``plugged``, ``celsius`` and ``gpu``, as far as known.

### Resources.busy

```python
busy() -> str
```

Why background work should wait.

**Returns**

- `str`: The reason, or empty to go on.

### Resources.slot

```python
slot(what: str='heavy', wait: float=600.0) -> Iterator[None]
```

Hold one of the places for heavy or network work.

**Arguments**

- `what` (`str`): ``heavy`` or ``network``. Defaults to ``'heavy'``.
- `wait` (`float`): Seconds to wait for a place. Defaults to ``600.0``.

**Yields**

- `None`: Nothing.

**Raises**

- `TimeoutError`: When no place became free.
