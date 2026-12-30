# core/repair_shared.py

[Source](../../../core/repair_shared.py) · [Index](../README.md)

Code that several modules used to have copies of: asking a language model, and finding reminders by their text.

## shared_llm

```python
shared_llm(prompt, generate, LLMError)
```

Ask a module's language model for text.

**Arguments**

- `self` (`Any`): The module's client, with ``_llm_instance`` and ``_cfg``.
- `prompt` (`str`): The question.
- `generate` (`Callable`): Asks Ollama when the client has no model of its own.
- `LLMError` (`type`): What to raise when nothing comes back.

**Returns**

- `str`: The answer.

**Raises**

- `LLMError`: When the answer is empty.

## shared_llm_json

```python
shared_llm_json(prompt, generate, LLMResponseError, fit, shape_of)
```

Ask a module's language model for JSON.

**Arguments**

- `self` (`Any`): The module's client, with ``_llm_instance`` and ``_cfg``.
- `prompt` (`str`): The question.
- `generate` (`Callable`): Asks Ollama when the client has no model of its own.
- `LLMResponseError` (`type`): What to raise for an unusable answer.
- `fit` (`Callable`): Puts the answer in the expected form.
- `shape_of` (`Callable`): Reads that form from the prompt.

**Returns**

- `Any`: The parsed answer.

**Raises**

- `LLMResponseError`: When it is empty or isn't JSON.

## shared_find_reminders_by_text

```python
shared_find_reminders_by_text(needle, status='pending')
```

Reminders whose text holds some words.

**Arguments**

- `self` (`Any`): A store with a ``_conn``.
- `needle` (`str`): The words.
- `status` (`Optional[str]`): Only those in this state; None for all, the latest first. Defaults to ``'pending'``.

**Returns**

- `list[dict]`: The reminders.
