# modules/tethys/app_time.py

[Source](../../../../modules/tethys/app_time.py) · [Index](../../README.md)

How long you use each program on this computer. It is off until you say "track my app time". Only the names of programs and minutes a
day are kept, never what a window is called, and nothing is counted while you are away.

## _front_windows

```python
_front_windows() -> str
```

The program in front on Windows, unless you are away.

**Returns**

- `str`: Such as ``chrome``; "" for none.

## _front_linux

```python
_front_linux() -> str
```

The program in front on Linux with X11.

**Returns**

- `str`: Such as ``firefox``; "" for none.

## shown

```python
shown(program: str) -> str
```

A program's name as people say it.

**Arguments**

- `program` (`str`): Such as ``winword``.

**Returns**

- `str`: Such as "Word".

## Clock

```python
class Clock
```

Counts in the background.

### Clock.__init__

```python
__init__(front: Optional[Callable[[], str]]=None) -> None
```

Prepare it.

**Arguments**

- `front` (`Optional[Callable[[], str]]`): Names the program in front; for tests. Optional.

### Clock.tick

```python
tick(seconds: float=EVERY) -> None
```

Count the program in front for some seconds.

**Arguments**

- `seconds` (`float`): How long since the last time. Defaults to ``5.0``.

### Clock.save

```python
save() -> None
```

Write what was counted.

### Clock.start

```python
start() -> None
```

Count from now on.

### Clock.stop

```python
stop() -> None
```

Stop counting.

### Clock._loop

```python
_loop() -> None
```

Look every few seconds, and write once a minute.

## _on

```python
_on() -> bool
```

Whether you switched it on.

**Returns**

- `bool`: True if so.

## resume

```python
resume() -> None
```

Go on counting after a start, if it was on.

## app_time

```python
app_time(te: Any, text: str, m: dict) -> tuple[str, dict]
```

How long you used each program on this computer.

Say, for example: "track my app time", then "what apps did I use on my laptop today".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``on``, ``off``, ``gone``, ``app`` or ``when``.

**Returns**

- `tuple[str, dict]`: The hours by program.

**Raises**

- `ValueError`: When nothing was counted.
