# modules/tethys/hands/banner.py

[Source](../../../../../modules/tethys/hands/banner.py) · [Index](../../../README.md)

The notice on the screen while Hestia works there: what it does now and how to stop it. It runs as a program of its own, takes its text from
its input, one line at a time, and closes when that ends. It never takes the keyboard, and clicks go through it on Windows.

## Banner

```python
class Banner
```

The notice, seen from Hestia. Without a screen or tkinter it does nothing.

### Banner.__init__

```python
__init__() -> None
```

Open it.

### Banner.say

```python
say(text: str) -> None
```

Show what happens now.

**Arguments**

- `text` (`str`): In a few words.

### Banner.close

```python
close() -> None
```

Take it away.

## show

```python
show() -> None
```

Draw it, in its own program.
