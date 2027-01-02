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
ask_free_model(core: Any, text: str, m: dict) -> Any
```

Put one question to a large free model on the internet. Hestia adds what she can calculate or look up, and checks the answer.

Say, for example: "ask the cloud why bearings fail".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` is which, ``q`` the question.

**Returns**

- `Any`: The answer and who gave it; first a question when it holds something of yours.

**Raises**

- `ValueError`: When there is no question.

## cloud_switch

```python
cloud_switch(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Stop every use of language models on the internet at once, or allow it again.

Say, for example: "switch the cloud off".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): ``s`` is on or off.

**Returns**

- `tuple[str, dict]`: How it is now.

## cloud_sent

```python
cloud_sent(core: Any, text: str, m: dict) -> tuple[str, dict]
```

The latest texts that went to language models on the internet, word for word.

Say, for example: "what did you send to the cloud".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: Time, service and text of each.

**Raises**

- `ValueError`: When a guest asks, or a room full of people could hear it.
