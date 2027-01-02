# modules/tethys/phone_screen.py

[Source](../../../../modules/tethys/phone_screen.py) · [Index](../../README.md)

The screen of your Android phone in a window on this computer, through scrcpy (Genymobile, Apache 2.0). Mouse and keyboard work in that
window. Nothing goes through the internet: it runs over the cable or your own network.

## program

```python
program(name: str) -> Optional[str]
```

Where scrcpy or adb is.

**Arguments**

- `name` (`str`): ``scrcpy`` or ``adb``.

**Returns**

- `Optional[str]`: The program; None when it isn't installed.

## phones

```python
phones(adb: str, run: Callable[..., Any]=subprocess.run) -> list[tuple[str, str]]
```

The phones that adb sees.

**Arguments**

- `adb` (`str`): The program.
- `run` (`Callable[..., Any]`): Runs it; another one in tests. Defaults to ``subprocess.run``.

**Returns**

- `list[tuple[str, str]]`: Number and state: ``device`` when ready, ``unauthorized`` when the phone still asks.

## phone_screen

```python
phone_screen(te: Any, text: str, m: dict) -> tuple[str, dict]
```

Your Android phone's screen in a window here, to look at, to use with mouse and keyboard, or to record.

Say, for example: "mirror my phone screen".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): "mirror my phone with the phone's screen off".
- `m` (`dict`): ``stop`` ends it, ``rec`` records.

**Returns**

- `tuple[str, dict]`: What happened.

**Raises**

- `ValueError`: With the next step, when something is missing.
