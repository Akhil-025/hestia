# modules/hestia/mcp_skills.py

[Source](../../../../modules/hestia/mcp_skills.py) · [Index](../../README.md)

Your side of ``core/mcp``: which AI apps are connected, what they may read, and your yes or no to what they ask for.

## _service

```python
_service() -> Any
```

The running service, for the owner only.

**Returns**

- `Any`: The service.

**Raises**

- `ValueError`: When a guest asks, or it is switched off.

## _module

```python
_module(said: str) -> str
```

The module that somebody means.

**Arguments**

- `said` (`str`): Such as "my calendar" or "chronos".

**Returns**

- `str`: The module.

**Raises**

- `ValueError`: When there is none.

## mcp_access

```python
mcp_access(core: Any, text: str, m: dict) -> Any
```

Open or close a part of Hestia for the AI apps on this computer.

Say, for example: "let AI apps read my calendar".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): ``how`` is read, calculate with or change; ``w`` the part.

**Returns**

- `Any`: How it is now, or a question first when it is being opened.

**Raises**

- `ValueError`: When the part can't be opened.

## mcp_apps

```python
mcp_apps(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Which AI apps are connected, and what is open for them.

Say, for example: "which AI apps are connected".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The apps and the open parts.

## mcp_waiting

```python
mcp_waiting(core: Any, text: str, m: dict) -> tuple[str, dict]
```

What AI apps asked for and you didn't answer yet.

Say, for example: "what are the AI apps waiting for".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The requests with their numbers.

## mcp_decide

```python
mcp_decide(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Say yes or no to what an AI app wants to do.

Say, for example: "approve request 3".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): ``do`` and ``n``, the number.

**Returns**

- `tuple[str, dict]`: What happened.

## mcp_answer

```python
mcp_answer(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Answer a question of an AI app.

Say, for example: "answer request 4: the blue one".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` is the number, ``a`` your answer.

**Returns**

- `tuple[str, dict]`: That it was passed on.

## mcp_given

```python
mcp_given(core: Any, text: str, m: dict) -> tuple[str, dict]
```

What AI apps asked lately, and what they got, word for word.

Say, for example: "show me what AI apps got".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The latest ten.
