# scripts/fast_mode.py

[Source](../../../scripts/fast_mode.py) · [Index](../README.md)

Makes Hestia answer faster on a laptop, and proves it: it measures, changes, measures again, and keeps only what helped.

    python scripts/fast_mode.py            only measure what you have now
    python scripts/fast_mode.py --apply    get the faster parts, compare, and change the settings where it helps
    python scripts/fast_mode.py --undo     put your settings back as they were

What it may change: the language model (``qwen3.5:4b`` fits completely on a 6 GB card), how long the model stays in memory, the voice
(Kokoro) and the speech model (Hindi and English). A smaller model is kept only when it is faster **and** understands as many of
twelve freely worded requests as the old one, or nearly. Your settings are saved first as ``config/laptop_config.yaml.before-fast``.

## understands

```python
understands(model: str, host: str, port: int) -> int
```

How many of the twelve requests a model places.

**Arguments**

- `model` (`str`): The model.
- `host` (`str`): Where Ollama runs.
- `port` (`int`): Its port.

**Returns**

- `int`: From 0 to 12.

## first_words

```python
first_words(model: str, host: str, port: int) -> Optional[float]
```

How long the first words of an answer take when the model is in memory.

**Arguments**

- `model` (`str`): The model.
- `host` (`str`): Where Ollama runs.
- `port` (`int`): Its port.

**Returns**

- `Optional[float]`: Seconds; None when nothing came.

## measure

```python
measure(model: str, host: str, port: int, say: Callable[[str], None]=print) -> dict
```

Everything about one model.

**Arguments**

- `model` (`str`): The model.
- `host` (`str`): Where Ollama runs.
- `port` (`int`): Its port.
- `say` (`Callable[[str], None]`): Gets the progress. Defaults to ``print``.

**Returns**

- `dict`: ``model``, ``words`` a second, ``first`` words in seconds, ``on_card`` in percent and ``right`` of 12.

## better

```python
better(old: dict, new: dict) -> tuple[bool, str]
```

Whether to change the model.

**Arguments**

- `old` (`dict`): What ``measure`` gave for the present one.
- `new` (`dict`): And for the other.

**Returns**

- `tuple[bool, str]`: The decision and the reason.

## changed

```python
changed(text: str, changes: dict[str, Any]) -> str
```

The settings file with some values changed; comments and everything else stay.

**Arguments**

- `text` (`str`): The file.
- `changes` (`dict[str, Any]`): Places such as ``tts.engine`` with their values.

**Returns**

- `str`: The new file.

**Raises**

- `RuntimeError`: When anything else would have changed.

## pull

```python
pull(model: str, host: str, port: int, say: Callable[[str], None]=print) -> bool
```

Let Ollama download a model.

**Arguments**

- `model` (`str`): The model.
- `host` (`str`): Where Ollama runs.
- `port` (`int`): Its port.
- `say` (`Callable[[str], None]`): Gets the progress. Defaults to ``print``.

**Returns**

- `bool`: Whether it is there now.

## undo

```python
undo(path: Path, kept: Path) -> int
```

Put back what this script changed. What you changed yourself since then stays.

**Arguments**

- `path` (`Path`): The settings.
- `kept` (`Path`): The settings as they were before.

**Returns**

- `int`: 0 when it worked.

## table

```python
table(rows: list[dict]) -> str
```

The measurements side by side.

**Arguments**

- `rows` (`list[dict]`): What ``measure`` gave.

**Returns**

- `str`: Lines of text.

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

The command line.

**Arguments**

- `argv` (`Optional[list[str]]`): The arguments. Optional.

**Returns**

- `int`: 0 when it worked.
