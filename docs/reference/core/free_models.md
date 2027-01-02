# core/free_models.py

[Source](../../../core/free_models.py) · [Index](../README.md)

Asks large language models on the internet that are free with a key. A question goes there when you say "ask the cloud ...", or by itself
with ``models.free.enabled`` when it is about the world and not about you (``core/cloud_gate.py`` decides). That question is sent with what
Hestia calculated or looked up in public for it (``core/aide.py``), never your notes, files, memory or earlier talk about you. Secrets are hidden first (core/redact.py), and a text that holds something of yours is
refused here, whoever asks.

When one service has reached its free limit or doesn't answer, the next one is asked, and the first one rests for a while. When none is
left, the caller goes on with the model on this computer.

## Private

```python
class Private(ValueError)
```

The text holds something of yours, so it wasn't sent.

## on

```python
on() -> bool
```

Whether Hestia may use them by herself.

**Returns**

- `bool`: ``models.free.enabled``, unless you switched the cloud off, and only when at least one has a key.

## configure

```python
configure(config: Optional[dict]) -> None
```

Take the switch, the order and other model names from the config.

**Arguments**

- `config` (`Optional[dict]`): The ``models.free`` section. Optional.

## named

```python
named(word: str) -> str
```

The service a person means.

**Arguments**

- `word` (`str`): Such as "gemini"; "the cloud" means whichever answers.

**Returns**

- `str`: Its short name, or "".

## available

```python
available() -> list[str]
```

The services that have a key.

**Returns**

- `list[str]`: Their short names, in the order they are asked.

## ask

```python
ask(prompt: str, *, only: str='', most: int=900, timeout: float=60.0, agreed: bool=False) -> tuple[str, str]
```

Ask the first free model that answers.

**Arguments**

- `prompt` (`str`): The question; this is sent, without anything that looks like a secret.
- `only` (`str`): One service, when you named it. Defaults to ``''``.
- `most` (`int`): Tokens of the answer. Defaults to ``900``.
- `timeout` (`float`): Seconds for each. Defaults to ``60.0``.
- `agreed` (`bool`): You saw this very text and said yes to sending it. Defaults to ``False``.

**Returns**

- `tuple[str, str]`: The answer, and which service and model gave it.

**Raises**

- `Private`: When it holds something of yours and you didn't agree.
- `ValueError`: When none answers.

## _chain

```python
_chain(prompt: str, only: str, most: int, timeout: float) -> tuple[str, str]
```

Ask one after the other.

**Arguments**

- `prompt` (`str`): What is sent.
- `only` (`str`): One service, or "".
- `most` (`int`): Tokens of the answer.
- `timeout` (`float`): Seconds for each.

**Returns**

- `tuple[str, str]`: The answer, and which service and model gave it.

**Raises**

- `ValueError`: When none answers.
