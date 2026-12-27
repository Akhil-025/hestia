# modules/tethys/ops/windows.py

[Source](../../../../../modules/tethys/ops/windows.py) · [Index](../../../README.md)

Windows itself: settings, features, services, accounts, UAC, policy, registry, shell, power (sections 1, 9 and 11).

## _power

```python
_power(id: str, title: str, phrases: 'str | list[str]', sub: str, setting: str, value: str, covers: str, note: str='') -> None
```

Add a setting of the current power plan. Undo puts back both values.

**Arguments**

- `id` (`str`): Operation id.
- `title` (`str`): What it does.
- `phrases` (`'str | list[str]'`): What you can say.
- `sub` (`str`): The powercfg group.
- `setting` (`str`): The powercfg setting.
- `value` (`str`): PowerShell that gives the new value.
- `covers` (`str`): Feature numbers.
- `note` (`str`): Said afterwards. Defaults to ``''``.
