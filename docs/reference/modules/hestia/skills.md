# modules/hestia/skills.py

[Source](../../../../modules/hestia/skills.py) · [Index](../../README.md)

Hestia's own deeper abilities: the agent that works towards a goal with every module (``core/agent.py``).

## _agent

```python
_agent(core: Any) -> Any
```

Find the agent, or say that it isn't running.

**Arguments**

- `core` (`Any`): Hestia's core module.

**Returns**

- `Any`: The agent.

**Raises**

- `ValueError`: If it isn't running.

## run

```python
run(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Work towards a goal.

Say, for example: "figure out whether I can afford a Goa trip in January and still finish my
thesis".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``goal``.

**Returns**

- `tuple[str, dict]`: The answer and what was done.

## report

```python
report(core: Any, text: str, m: dict) -> tuple[str, dict]
```

The steps of the latest goal.

Say, for example: "show me how you worked that out".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The steps.

## abilities

```python
abilities(core: Any, text: str, m: dict) -> tuple[str, dict]
```

The abilities Hecate would pick for a goal.

Say, for example: "which abilities would you use to plan a wedding" or "what can you do".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``goal``.

**Returns**

- `tuple[str, dict]`: The list.
