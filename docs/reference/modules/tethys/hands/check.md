# modules/tethys/hands/check.py

[Source](../../../../../modules/tethys/hands/check.py) · [Index](../../../README.md)

Tries Hestia's hands on this computer, step by step, and says what works: ``python -m modules.tethys.hands.check``. It opens the calculator and
types a sum; it saves, sends and deletes nothing. Add ``--model`` to try the language model that works out steps as well.

## _shown

```python
_shown(view: View) -> str
```

Everything a window says, for looking up a result.

**Arguments**

- `view` (`View`): The window.

**Returns**

- `str`: Names and contents without separators in numbers.

## main

```python
main() -> int
```

Run the checks.

**Returns**

- `int`: 0 when all went well.
