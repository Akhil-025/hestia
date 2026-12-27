# modules/tethys/inventory.py

[Source](../../../../modules/tethys/inventory.py) · [Index](../../README.md)

A picture of the laptop's setup that can be compared with a later one: hardware, drivers, services, partitions,
Windows features, programs, accounts, permissions, policies, firewall, network and every registry setting Tethys
knows how to change. Taking it changes nothing and needs no administrator rights.

## watched

```python
watched() -> list[list[str]]
```

The registry values Tethys can change, read from the operations themselves.

**Returns**

- `list[list[str]]`: ``[key, name]`` pairs.

## compare

```python
compare(old: dict, new: dict) -> dict[str, dict]
```

What differs between two snapshots.

A section either snapshot couldn't read is left out, so a failed read never looks like everything being removed.

**Arguments**

- `old` (`dict`): The earlier snapshot's data.
- `new` (`dict`): The later one's.

**Returns**

- `dict[str, dict]`: Section -> item -> ``(old, new)``; None means absent.

## explained

```python
explained(section: str, item: str, changes: list[dict]) -> bool
```

Whether one of Tethys's own changes accounts for a difference.

**Arguments**

- `section` (`str`): The section it is in.
- `item` (`str`): What differs.
- `changes` (`list[dict]`): Tethys's changes since the earlier snapshot.

**Returns**

- `bool`: True when a change names the item, or saved its earlier value.
