# core/think.py

[Source](../../../core/think.py) · [Index](../README.md)

Asks the language model for one well-defined part of a job and does without it when it doesn't answer. Used by the abilities that
work out everything they can themselves and leave only the wording or a judgement to a model.

What goes into these prompts is yours (mail, contracts, notes), so it stays on this computer unless ``creative.own_text`` is on.

## think

```python
think(prompt: str, good: Callable[[Any], bool], *, mine: bool=True, most: int=1500) -> Optional[Any]
```

Ask for an answer with parts.

**Arguments**

- `prompt` (`str`): The task, ending with the form of the answer as JSON.
- `good` (`Callable[[Any], bool]`): Whether an answer can be used.
- `mine` (`bool`): Whether the prompt holds words of yours and must stay here. Defaults to ``True``.
- `most` (`int`): Tokens of the answer. Defaults to ``1500``.

**Returns**

- `Optional[Any]`: The parts, or None when no model gave a usable answer.

## must

```python
must(prompt: str, good: Callable[[Any], bool], what: str, *, mine: bool=True, most: int=2500) -> Any
```

As ``think``, for jobs that can't be done without a model.

**Arguments**

- `prompt` (`str`): The task, ending with the form of the answer as JSON.
- `good` (`Callable[[Any], bool]`): Whether an answer can be used.
- `what` (`str`): The job, for the message, such as ``"Attacking a plan"``.
- `mine` (`bool`): Whether the prompt holds words of yours and must stay here. Defaults to ``True``.
- `most` (`int`): Tokens of the answer. Defaults to ``2500``.

**Returns**

- `Any`: The parts.

**Raises**

- `ValueError`: When no model gave a usable answer.
