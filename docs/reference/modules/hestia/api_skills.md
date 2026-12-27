# modules/hestia/api_skills.py

[Source](../../../../modules/hestia/api_skills.py) · [Index](../../README.md)

Which services Hestia is connected to, how to get a key, a test of the keys, and questions to the free models on the internet.

## api_status

```python
api_status(core: Any, text: str, m: dict) -> tuple[str, dict]
```

What works, what is connected and what still waits for a key.

Say, for example: "show my api keys".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The overview, without any key.

## api_key_help

```python
api_key_help(core: Any, text: str, m: dict) -> tuple[str, dict]
```

The steps to a key, what it is for and what it costs.

Say, for example: "how do I get a key for TMDB".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): ``s`` is the service.

**Returns**

- `tuple[str, dict]`: The steps.

**Raises**

- `ValueError`: When the service isn't known.

## api_test

```python
api_test(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Ask every connected service one small thing.

Say, for example: "test my api keys".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): ``s`` is one service.

**Returns**

- `tuple[str, dict]`: What works and what doesn't.

**Raises**

- `ValueError`: When the service isn't known or no key is there.

## ask_free_model

```python
ask_free_model(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Put one question to a large free model on the internet. Only the question is sent.

Say, for example: "ask the cloud why bearings fail".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` is which, ``q`` the question.

**Returns**

- `tuple[str, dict]`: The answer and who gave it.

**Raises**

- `ValueError`: When there is no question.
