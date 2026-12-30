# core/gpu.py

[Source](../../../core/gpu.py) · [Index](../README.md)

Makes good use of the graphics card. A laptop card with 6 GB just holds a 7B language model, so what matters is that nothing else
sits in its memory: every layer of the model that doesn't fit runs on the processor, and one slow layer slows the whole answer.

Hestia therefore calculates the small text embeddings on the processor when the card is small, loads the speech model in a compact
form, has the language model ready before you ask, and starts Ollama with a compact context memory.

``python -m core.gpu`` shows what runs where and how fast; ``compare`` times the processor too; ``setup`` and ``undo`` change
Ollama's two memory settings for your Windows account; ``free`` empties the card, for CAD or a game.

## total_gb

```python
total_gb() -> float
```

The memory of the graphics card.

**Returns**

- `float`: Gigabytes; 0 without an NVIDIA card.

## small

```python
small() -> bool
```

Whether the card is needed for the language model alone.

**Returns**

- `bool`: True for a card with less than 8 GB; False for a larger one and for none.

## speech_type

```python
speech_type(compute_type: str) -> str
```

How exactly the speech model should calculate on the card.

**Arguments**

- `compute_type` (`str`): What the settings say.

**Returns**

- `str`: ``int8_float16`` instead of ``float16`` on a small card, which takes about half the memory; else the same.

## loaded

```python
loaded(host: str='127.0.0.1', port: int=11434) -> Optional[list[dict]]
```

The language models in memory.

**Arguments**

- `host` (`str`): Where Ollama runs. Defaults to ``'127.0.0.1'``.
- `port` (`int`): Its port. Defaults to ``11434``.

**Returns**

- `Optional[list[dict]]`: ``name``, ``gb`` and ``on_card`` (percent) of each; None when Ollama doesn't answer.

## preload

```python
preload(model: str, host: str='127.0.0.1', port: int=11434) -> bool
```

Bring the language model into memory before it is needed, so that the first answer doesn't wait for it.

**Arguments**

- `model` (`str`): The model.
- `host` (`str`): Where Ollama runs. Defaults to ``'127.0.0.1'``.
- `port` (`int`): Its port. Defaults to ``11434``.

**Returns**

- `bool`: Whether it was loaded now; False without a card, when it was there already, and when Ollama refused.

## preload_soon

```python
preload_soon(cfg: Optional[dict]) -> None
```

``preload`` in the background.

**Arguments**

- `cfg` (`Optional[dict]`): The ``ollama:`` settings.

## free

```python
free(host: str='127.0.0.1', port: int=11434) -> list[str]
```

Take the language models out of memory. The next request brings them back.

**Arguments**

- `host` (`str`): Where Ollama runs. Defaults to ``'127.0.0.1'``.
- `port` (`int`): Its port. Defaults to ``11434``.

**Returns**

- `list[str]`: What was taken out.

## speed

```python
speed(model: str, host: str='127.0.0.1', port: int=11434, card: bool=True) -> Optional[float]
```

How fast a model writes.

**Arguments**

- `model` (`str`): The model.
- `host` (`str`): Where Ollama runs. Defaults to ``'127.0.0.1'``.
- `port` (`int`): Its port. Defaults to ``11434``.
- `card` (`bool`): False to use the processor only. Defaults to ``True``.

**Returns**

- `Optional[float]`: Word pieces per second; None when it failed.

## in_words

```python
in_words(host: str='127.0.0.1', port: int=11434) -> tuple[str, dict]
```

What the card does right now.

**Arguments**

- `host` (`str`): Where Ollama runs. Defaults to ``'127.0.0.1'``.
- `port` (`int`): Its port. Defaults to ``11434``.

**Returns**

- `tuple[str, dict]`: Sentences, and ``card`` with ``models``.

## setup

```python
setup(on: bool) -> list[str]
```

Set or remove Ollama's memory settings for this Windows account. Ollama reads them when it starts.

**Arguments**

- `on` (`bool`): False to remove them.

**Returns**

- `list[str]`: What was changed.

**Raises**

- `ValueError`: On a computer without Windows, or when Windows refuses.

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

The command line.

**Arguments**

- `argv` (`Optional[list[str]]`): ``compare``, ``setup``, ``undo`` or ``free``. Optional.

**Returns**

- `int`: 0 when it worked.
