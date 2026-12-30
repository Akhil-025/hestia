# modules/tethys/hands/linux.py

[Source](../../../../../modules/tethys/hands/linux.py) · [Index](../../../README.md)

Hestia's eyes and hands on Linux with X11: the accessibility bus (AT-SPI) names what is in a window, ``xdotool`` moves the mouse and types.
Needs the packages ``xdotool``, ``x11-utils``, ``at-spi2-core`` and ``python3-gi`` with ``gir1.2-atspi-2.0``. Wayland doesn't let programs do this.

## _x

```python
_x(*args: str) -> str
```

Run xdotool.

**Arguments**

- `*args` (`str`): Its arguments.

**Returns**

- `str`: What it printed; "" when it failed.

## Hands

```python
class Hands
```

A Linux desktop.

### Hands.__init__

```python
__init__() -> None
```

Connect to the desktop.

**Raises**

- `ValueError`: When something is missing here.

### Hands._windows

```python
_windows() -> list[tuple[str, str, int]]
```

The open windows, the one in front first.

**Returns**

- `list[tuple[str, str, int]]`: X's number, the title and the process of each.

### Hands.window

```python
window(name: str) -> Optional[str]
```

An open window by its title or program.

**Arguments**

- `name` (`str`): Part of it.

**Returns**

- `Optional[str]`: Its number.

### Hands._program

```python
_program(pid: int) -> str
```

The name of a process.

**Arguments**

- `pid` (`int`): Its number.

**Returns**

- `str`: Such as ``gnome-calculator``; "" when unknown.

### Hands.read

```python
read(window: Optional[str]=None) -> View
```

What is in a window.

**Arguments**

- `window` (`Optional[str]`): Its number; the one in front when omitted. Optional.

**Returns**

- `View`: Its items, from top to bottom.

**Raises**

- `ValueError`: When there is no such window.

### Hands._frame

```python
_frame(w: tuple[str, str, int]) -> Any
```

A window on the accessibility bus.

**Arguments**

- `w` (`tuple[str, str, int]`): From ``_windows``.

**Returns**

- `Any`: Its top element, or None.

### Hands._collect

```python
_collect(node: Any, out: list[Item], depth: int) -> None
```

Gather what is visible below an element.

**Arguments**

- `node` (`Any`): The element.
- `out` (`list[Item]`): Takes the items.
- `depth` (`int`): How deep it is.

### Hands.focus

```python
focus(window: str) -> bool
```

Bring a window to the front.

**Arguments**

- `window` (`str`): Its number.

**Returns**

- `bool`: Whether it, or a dialog of it, is there now.

### Hands.programs

```python
programs() -> list[str]
```

What the menu lists.

**Returns**

- `list[str]`: The names.

### Hands.open

```python
open(name: str) -> str
```

Start a program, or go to it when it is open.

**Arguments**

- `name` (`str`): As the menu calls it.

**Returns**

- `str`: "" or why not.

### Hands.web

```python
web(address: str) -> str
```

Open a website in the browser.

**Arguments**

- `address` (`str`): With or without https.

**Returns**

- `str`: "" or why not.

### Hands.pointer

```python
pointer() -> tuple[int, int]
```

Where the mouse is.

**Returns**

- `tuple[int, int]`: Pixels from the left and the top.

### Hands.move

```python
move(x: int, y: int) -> None
```

Move the mouse.

**Arguments**

- `x` (`int`): Pixels from the left.
- `y` (`int`): Pixels from the top.

### Hands.click

```python
click(x: int, y: int, how: str='') -> None
```

Click.

**Arguments**

- `x` (`int`): Pixels from the left.
- `y` (`int`): Pixels from the top.
- `how` (`str`): "", ``double`` or ``right``. Defaults to ``''``.

### Hands.type

```python
type(text: str, stopped: Callable[[], bool]=lambda: False) -> None
```

Type a text.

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

Turn the wheel in the middle of a window.

**Arguments**

- `way` (`str`): ``up`` or ``down``.
- `view` (`View`): The window.

### Hands.escape

```python
escape() -> bool
```

Whether Esc is held down now.

**Returns**

- `bool`: True if so.
