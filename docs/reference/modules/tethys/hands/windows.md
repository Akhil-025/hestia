# modules/tethys/hands/windows.py

[Source](../../../../../modules/tethys/hands/windows.py) · [Index](../../../README.md)

Hestia's eyes and hands on Windows: UI Automation, which screen readers use, names what is in a window, and Windows' own input
functions move the mouse and type. There are two ways into UI Automation: the package ``comtypes`` (it comes with ``pywinauto``), and
without it, or when it fails, a PowerShell that stays open. The second needs nothing installed and is a little slower.

A whole window is read in one call. Everything runs in one thread, because UI Automation objects belong to the thread that made them,
and because that thread sees real pixels also when Windows shows everything at 125 or 150 percent.

## _Mouse

```python
class _Mouse(ctypes.Structure)
```

A mouse event, as Windows wants it.

## _Key

```python
class _Key(ctypes.Structure)
```

A key event, as Windows wants it.

## _Either

```python
class _Either(ctypes.Union)
```

One of the two.

## Input

```python
class Input(ctypes.Structure)
```

What ``SendInput`` takes: 40 bytes on 64-bit Windows.

## Shell

```python
class Shell
```

The PowerShell that reads windows when ``comtypes`` can't.

### Shell.__init__

```python
__init__() -> None
```

Nothing is started before it is needed.

### Shell.rows

```python
rows(window: int) -> list[tuple]
```

What is in a window.

**Arguments**

- `window` (`int`): Its handle.

**Returns**

- `list[tuple]`: As ``Hands._rows``.

**Raises**

- `ValueError`: When Windows doesn't let it.

## key_events

```python
key_events(text: str) -> list[Input]
```

The key events that type a text, in any script and with emoji.

**Arguments**

- `text` (`str`): Without line breaks.

**Returns**

- `list[Input]`: Down and up for each UTF-16 unit.

## stroke_events

```python
stroke_events(code: int, scan: int, caps: bool=False) -> list[Input]
```

The strokes of a real key for a character, as a keyboard sends them. Every program understands these.

**Arguments**

- `code` (`int`): From ``VkKeyScanExW``: the key in the low byte; 256 for Shift.
- `scan` (`int`): The key's place on the keyboard.
- `caps` (`bool`): Whether Caps Lock is on. Defaults to ``False``.

**Returns**

- `list[Input]`: Down and up, with Shift around them when the character needs it.

## combo_events

```python
combo_events(keys: str) -> list[Input]
```

The key events of a combination: all down in order, then up in reverse.

**Arguments**

- `keys` (`str`): Such as ``ctrl+s``.

**Returns**

- `list[Input]`: The events.

## _own_thread

```python
_own_thread(fn: Callable) -> Callable
```

Run a method in the one thread that owns the connection to Windows.

**Arguments**

- `fn` (`Callable`): The method.

**Returns**

- `Callable`: The method, safe to call from any thread.

## Hands

```python
class Hands
```

A Windows desktop.

### Hands.__init__

```python
__init__() -> None
```

Connect to the desktop.

**Raises**

- `ValueError`: When the package is missing.

### Hands._connect

```python
_connect() -> None
```

Prepare the thread: real pixels and UI Automation.

**Raises**

- `ValueError`: When the package is missing.

### Hands._connect_com

```python
_connect_com() -> None
```

Connect to UI Automation directly.

### Hands._text

```python
_text(h: int, get: str='GetWindowTextW') -> str
```

The title or class of a window.

**Arguments**

- `h` (`int`): Its handle.
- `get` (`str`): Which function reads it. Defaults to ``'GetWindowTextW'``.

**Returns**

- `str`: The text.

### Hands._program

```python
_program(h: int) -> str
```

The program of a window.

**Arguments**

- `h` (`int`): Its handle.

**Returns**

- `str`: Such as ``notepad``; "" when Windows doesn't say.

### Hands._windows

```python
_windows() -> list[tuple[int, str]]
```

The open windows, the one in front first, without the taskbar and Hestia's own.

**Returns**

- `list[tuple[int, str]]`: Handle and title of each.

### Hands._find

```python
_find(name: str) -> Optional[int]
```

An open window by its title or program.

**Arguments**

- `name` (`str`): Part of it.

**Returns**

- `Optional[int]`: Its handle.

### Hands.window

```python
window(name: str) -> Optional[int]
```

An open window by its title or program.

**Arguments**

- `name` (`str`): Part of it.

**Returns**

- `Optional[int]`: Its handle.

### Hands.read

```python
read(window: Optional[int]=None) -> View
```

What is in a window, in one call.

**Arguments**

- `window` (`Optional[int]`): Its handle; the one in front when omitted. Optional.

**Returns**

- `View`: Its items, from top to bottom.

**Raises**

- `ValueError`: When there is no such window, or it doesn't answer.

### Hands._rows

```python
_rows(h: int) -> list[tuple]
```

Everything in a window, read the first way, or the second when that fails.

**Arguments**

- `h` (`int`): The window's handle.

**Returns**

- `list[tuple]`: Number of the kind, name, left, top, right, bottom, has the keyboard, is a password, enabled, value, toggle and selected.

### Hands._pid

```python
_pid(h: int) -> int
```

The process of a window.

**Arguments**

- `h` (`int`): Its handle.

**Returns**

- `int`: The number.

### Hands.focus

```python
focus(window: int) -> bool
```

Bring a window to the front.

**Arguments**

- `window` (`int`): Its handle.

**Returns**

- `bool`: Whether it, or a dialog of the same program, is there now.

### Hands.programs

```python
programs() -> list[str]
```

What the Start menu lists, read once.

**Returns**

- `list[str]`: The names.

### Hands.open

```python
open(name: str) -> str
```

Start a program from the Start menu, or go to it when it is open.

**Arguments**

- `name` (`str`): As the Start menu calls it.

**Returns**

- `str`: "" or why not.

### Hands.web

```python
web(address: str) -> str
```

Open a website in your browser.

**Arguments**

- `address` (`str`): With or without https.

**Returns**

- `str`: "" or why not.

### Hands._send

```python
_send(events: list[Input]) -> None
```

Hand events to Windows.

**Arguments**

- `events` (`list[Input]`): The events.

**Raises**

- `ValueError`: When Windows takes none, as it does for a program that runs as administrator.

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

Type a text, whatever the keyboard's language.

**Arguments**

- `text` (`str`): The text.
- `stopped` (`Callable[[], bool]`): Says when to give up. Optional.

### Hands._stroke

```python
_stroke(ch: str) -> None
```

Type one character: with its real key when the keyboard has one, because some programs (the calculator) ignore anything else.

**Arguments**

- `ch` (`str`): The character.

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

Whether Esc is held down now, or was tapped since the last look.

**Returns**

- `bool`: True if so.

## best_app

```python
best_app(name: str, apps: list[tuple[str, str]]) -> Optional[tuple[str, str]]
```

The Start menu entry a name means.

**Arguments**

- `name` (`str`): Such as "vs code".
- `apps` (`list[tuple[str, str]]`): Name and id of each entry.

**Returns**

- `Optional[tuple[str, str]]`: The entry.
