# modules/tethys/hands/far.py

[Source](../../../../../modules/tethys/hands/far.py) · [Index](../../../README.md)

Hestia's hands on another device: the same abilities as on this computer, each sent over as a small errand. On a computer the companion
carries them out (``near.py``), on an Android phone Hestia's app does (``HandsService``).

## Interrupted

```python
class Interrupted(Exception)
```

The person at the other device stopped it.

## Hands

```python
class Hands
```

The screen of another device.

### Hands.__init__

```python
__init__(hub: Any, device: Any) -> None
```

Connect.

**Arguments**

- `hub` (`Any`): The device hub (``core/devices.py``).
- `device` (`Any`): The device.

### Hands.tell

```python
tell(text: str) -> None
```

What the notice on the other screen says from the next step on.

**Arguments**

- `text` (`str`): In a few words.

### Hands._do

```python
_do(call: str, wait: float=25.0, **a: Any) -> dict
```

Send one thing and wait until it is done.

**Arguments**

- `call` (`str`): Which one.
- `wait` (`float`): Seconds. Defaults to ``25.0``.
- `**a` (`Any`): Its details.

**Returns**

- `dict`: What came of it.

**Raises**

- `Interrupted`: When the person there stopped it.
- `ValueError`: When it failed or the device doesn't answer.

### Hands.read

```python
read(window: Any=None) -> View
```

What is in a window.

**Arguments**

- `window` (`Any`): Its number there; the one in front when omitted. Optional.

**Returns**

- `View`: Its items.

### Hands.window

```python
window(name: str) -> Any
```

An open window by its title or program.

**Arguments**

- `name` (`str`): Part of it.

**Returns**

- `Any`: Its number there, or None.

### Hands.focus

```python
focus(window: Any) -> bool
```

Bring a window to the front.

**Arguments**

- `window` (`Any`): Its number there.

**Returns**

- `bool`: Whether it is there now.

### Hands.open

```python
open(name: str) -> str
```

Start a program or app.

**Arguments**

- `name` (`str`): What it is called there.

**Returns**

- `str`: "" or why not.

### Hands.web

```python
web(address: str) -> str
```

Open a website.

**Arguments**

- `address` (`str`): The address.

**Returns**

- `str`: "" or why not.

### Hands.pointer

```python
pointer() -> tuple[int, int]
```

Where the last click went. The other device watches its own mouse.

**Returns**

- `tuple[int, int]`: Pixels.

### Hands.move

```python
move(x: int, y: int) -> None
```

Nothing: the other device moves its mouse when it clicks.

**Arguments**

- `x` (`int`): Unused.
- `y` (`int`): Unused.

### Hands.click

```python
click(x: int, y: int, how: str='') -> None
```

Click or tap.

**Arguments**

- `x` (`int`): Pixels from the left.
- `y` (`int`): Pixels from the top.
- `how` (`str`): "", ``double`` or ``right``. Defaults to ``''``.

### Hands.type

```python
type(text: str, stopped: Callable[[], bool]=lambda: False) -> None
```

Type a text, in pieces so that it can be stopped from here too.

**Arguments**

- `text` (`str`): The text.
- `stopped` (`Callable[[], bool]`): Says when to give up. Optional.

### Hands.press

```python
press(keys: str) -> None
```

Press a key or combination.

**Arguments**

- `keys` (`str`): Such as ``ctrl+s``.

### Hands.scroll

```python
scroll(way: str, view: View) -> None
```

Scroll a window.

**Arguments**

- `way` (`str`): ``up`` or ``down``.
- `view` (`View`): The window.

### Hands.escape

```python
escape() -> bool
```

Nothing to watch here: the other device does it.

**Returns**

- `bool`: Always False.

### Hands.end

```python
end() -> None
```

Say that the job is over, so that the notice goes away.

## able

```python
able(device: Any) -> Optional[str]
```

Why Hestia can't work on a device's screen, if she can't.

**Arguments**

- `device` (`Any`): The device.

**Returns**

- `Optional[str]`: The reason with what to do about it, or None when she can.
