# modules/tethys/basic_skills.py

[Source](../../../../modules/tethys/basic_skills.py) · [Index](../../README.md)

The laptop's everyday controls: sound, playback, brightness, closing and minimising windows, usual folders, a screenshot, locking, sleep.
No language model takes part, so they answer at once. Your other computers have the same through ``modules/hestia/device_skills.py``.

## _windows

```python
_windows() -> None
```

Refuse a guest, and a computer that these controls aren't made for.

**Raises**

- `ValueError`: When it can't be done.

## _press

```python
_press(code: int, times: int=1) -> None
```

Press one of the keyboard's media keys.

**Arguments**

- `code` (`int`): The key.
- `times` (`int`): How often. Defaults to ``1``.

## sound

```python
sound(te: Any, text: str, m: dict) -> tuple[str, dict]
```

Louder, quieter, a certain volume, or no sound on this computer.

Say, for example: "set volume to 40".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``way``, ``n`` in percent, ``mute`` or ``full``.

**Returns**

- `tuple[str, dict]`: How it is now.

## playback

```python
playback(te: Any, text: str, m: dict) -> tuple[str, dict]
```

Pause, go on or skip in whatever is playing on this computer.

Say, for example: "pause the music".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``do``.

**Returns**

- `tuple[str, dict]`: What was pressed.

## brightness

```python
brightness(te: Any, text: str, m: dict) -> tuple[str, dict]
```

Make this laptop's screen brighter or darker.

Say, for example: "set brightness to 60".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``way``, or ``n`` in percent.

**Returns**

- `tuple[str, dict]`: How bright it is now.

**Raises**

- `ValueError`: When the screen doesn't let itself be set.

## window

```python
window(te: Any, text: str, m: dict) -> tuple[str, dict]
```

Close, minimise or maximise a program's window, or show the desktop. A program with unsaved work asks you itself.

Say, for example: "close calculator".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``do`` and ``w``, the program; "the app" is the one in front.

**Returns**

- `tuple[str, dict]`: What happened.

**Raises**

- `ValueError`: When no such window is open.

## _closes

```python
_closes(name: str) -> bool
```

Whether "close ..." is about a window: "the app", or a program that this computer has.

**Arguments**

- `name` (`str`): What is to be closed.

**Returns**

- `bool`: True if so.

## open_place

```python
open_place(te: Any, text: str, m: dict) -> tuple[str, dict]
```

Open the desktop, the downloads or a folder of yours in the file explorer.

Say, for example: "open my downloads folder".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``p`` is the usual place, ``n`` the folder in it.

**Returns**

- `tuple[str, dict]`: What was opened.

**Raises**

- `ValueError`: When there is no such folder.

## _show

```python
_show(path: Path) -> None
```

Open a folder or a file the way a double click does.

**Arguments**

- `path` (`Path`): The folder or file.

**Raises**

- `ValueError`: When this computer can't.

## screenshot

```python
screenshot(te: Any, text: str, m: dict) -> tuple[str, dict]
```

Keep a picture of this computer's screen in Pictures, Screenshots.

Say, for example: "take a screenshot".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: Where it is.

**Raises**

- `ValueError`: When the screen can't be read.

## rest

```python
rest(te: Any, text: str, m: dict) -> Any
```

Lock this computer, or put it to sleep after your yes.

Say, for example: "lock the laptop".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``do``, or ``sure`` after your yes.

**Returns**

- `Any`: What happened, or a question.

## battery

```python
battery(te: Any, text: str, m: dict) -> tuple[str, dict]
```

How full this laptop's battery is.

Say, for example: "how much battery is left".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The charge, and the time left when it is running on it.

**Raises**

- `ValueError`: When this computer has no battery.

## new_file

```python
new_file(te: Any, text: str, m: dict) -> tuple[str, dict]
```

Make an empty Word, Excel, PowerPoint or text file with a name, and open it.

Say, for example: "create a word file called family on the desktop".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``k`` is the kind, ``n`` the name, ``p`` the place.

**Returns**

- `tuple[str, dict]`: Where it is.

**Raises**

- `ValueError`: When there is no such folder, or it can't be written.
