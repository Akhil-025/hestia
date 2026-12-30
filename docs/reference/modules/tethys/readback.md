# modules/tethys/readback.py

[Source](../../../../modules/tethys/readback.py) · [Index](../../README.md)

How Tethys finds out whether a change really happened.

A command can end without an error and still have changed nothing. So after every change the state is read again, in the same process, and
compared with what was asked. Each changing operation has one of these:

* ``CHECKS``: PowerShell that gives true when the wanted state is there. It sees ``$P``, ``$On``, ``$B`` (the state before) and ``$R.output``.
* registry writes: ``RegSet`` notes what it wrote and every value is read back; nothing has to be listed here.
* ``MANUAL``: what to look at yourself, where Windows has no answer that could be trusted.

``kind`` tells which one an operation has. tests/test_readback.py fails when an operation has none, and runs the checks in PowerShell
against a state that is right and one that is wrong.

## _derive

```python
_derive(o: Op) -> str
```

A check that follows from the operation's own script: Windows features, packages by their exact id, and power settings.

**Arguments**

- `o` (`Op`): The operation.

**Returns**

- `str`: PowerShell, or empty.

## check

```python
check(o: Op) -> str
```

The PowerShell that says whether an operation's change is there.

**Arguments**

- `o` (`Op`): The operation.

**Returns**

- `str`: The check; empty when only registry writes are read back, or when you have to look yourself.

## kind

```python
kind(o: Op) -> str
```

How an operation is verified.

**Arguments**

- `o` (`Op`): The operation.

**Returns**

- `str`: ``read``, ``check``, ``registry``, ``manual``, or empty when nothing is known.

## after_undo

```python
after_undo(o: Op) -> str
```

The PowerShell that says whether an undo put the old state back.

**Arguments**

- `o` (`Op`): The operation that was undone.

**Returns**

- `str`: It compares with the saved state, or asks whether the change is gone; empty when neither can be told.

## summary

```python
summary() -> dict[str, int]
```

How many operations are verified in which way.

**Returns**

- `dict[str, int]`: Kind to number.

## manual

```python
manual(op: str) -> Optional[str]
```

What to look at yourself after an operation.

**Arguments**

- `op` (`str`): Its id.

**Returns**

- `Optional[str]`: The sentence, or None.
