# core/free_models.py

[Source](../../../core/free_models.py) · [Index](../README.md)

Asks large language models on the internet that are free with a key. Two rules: a question goes there only when you say "ask the
cloud ..." (or switch on ``models.free.enabled`` for hard questions that hold nothing about you), and only that question is sent, never
your notes, files or the conversation. Passwords, keys, card numbers and one-time codes in it are hidden first (core/redact.py).

When one service has reached its free limit, the next one is asked.

## configure

```python
configure(config: Optional[dict]) -> None
```

Take other model names from ``models.free.models``.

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
ask(prompt: str, *, only: str='', most: int=900, timeout: float=60.0) -> tuple[str, str]
```

Ask the first free model that answers.

**Arguments**

- `prompt` (`str`): The question; this is sent, without anything that looks like a secret.
- `only` (`str`): One service, when you named it. Defaults to ``''``.
- `most` (`int`): Tokens of the answer. Defaults to ``900``.
- `timeout` (`float`): Seconds for each. Defaults to ``60.0``.

**Returns**

- `tuple[str, str]`: The answer, and which service and model gave it.
