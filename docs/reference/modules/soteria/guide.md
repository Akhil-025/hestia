# modules/soteria/guide.py

[Source](../../../../modules/soteria/guide.py) · [Index](../../README.md)

What to set by hand where no program may do it: Android, iPhone and iPad, a TV, the router, and a computer without the
companion. Each point says where the setting is. What Hestia can measure itself is measured; the rest you tick off.

## _p

```python
_p(id: str, title: str, area: str, why: str, how: str, weight: int=2, strict: bool=False) -> dict
```

One point of a guide.

**Arguments**

- `id` (`str`): Its id.
- `title` (`str`): What should be so.
- `area` (`str`): One of ``core.shield.AREAS``.
- `why` (`str`): Why it matters.
- `how` (`str`): Where to set it.
- `weight` (`int`): How much it counts. Defaults to ``2``.
- `strict` (`bool`): Belongs to "maximum". Defaults to ``False``.

**Returns**

- `dict`: The point.

## points

```python
points(kind: str, platform: str='') -> tuple[str, tuple[dict, ...]]
```

The guide for a device.

**Arguments**

- `kind` (`str`): Its kind, such as ``phone``; ``router`` for the home network.
- `platform` (`str`): What it runs on. Defaults to ``''``.

**Returns**

- `tuple[str, tuple[dict, ...]]`: The guide's name and its points.

## table

```python
table(name: str) -> dict[str, Any]
```

A guide's points by id.

**Arguments**

- `name` (`str`): The guide.

**Returns**

- `dict[str, Any]`: The points.
