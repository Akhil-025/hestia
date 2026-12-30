# modules/tethys/hands/near.py

[Source](../../../../../modules/tethys/hands/near.py) · [Index](../../../README.md)

The part of Hestia's hands that runs on another computer of yours, inside the companion. It carries out one small thing at a time (read the
window, click here, type this) and stops when the person there presses Esc twice or moves the mouse. What to do, and what needs a yes, is
decided by Hestia; nothing here thinks. Standard library only, besides what ``windows.py`` or ``linux.py`` need.

## desktop

```python
desktop() -> Any
```

This computer's screen, mouse and keyboard.

**Returns**

- `Any`: ``windows.Hands`` or ``linux.Hands``.

**Raises**

- `ValueError`: On another system.

## Near

```python
class Near
```

Does what it is told on this screen.

### Near.__init__

```python
__init__(hands: Any=None, banner: Any=None) -> None
```

Get ready.

**Arguments**

- `hands` (`Any`): The desktop; this computer's when omitted. Optional.
- `banner` (`Any`): Makes the notice; for tests. Optional.

### Near._watch

```python
_watch() -> None
```

While there is work: wait for Esc twice, and take the notice away once it is quiet.

### Near.do

```python
do(a: dict) -> dict
```

One thing.

**Arguments**

- `a` (`dict`): ``call`` and its details; ``job`` is the same for everything that belongs to one request.

**Returns**

- `dict`: What came of it; ``stopped`` with a sentence when the person there stopped it.

**Raises**

- `ValueError`: When it can't be done.

### Near._one

```python
_one(call: str, a: dict, h: Any) -> dict
```

The thing itself.

**Arguments**

- `call` (`str`): Which one.
- `a` (`dict`): Its details.
- `h` (`Any`): The desktop.

**Returns**

- `dict`: What came of it.

**Raises**

- `ValueError`: When it isn't one of the known things.

## do

```python
do(a: dict) -> dict
```

One thing on this computer, with the desktop connected once.

**Arguments**

- `a` (`dict`): As ``Near.do``.

**Returns**

- `dict`: What came of it.
