# modules/athena/hestia_llm_adapter.py

[Source](../../../../modules/athena/hestia_llm_adapter.py) · [Index](../../README.md)

Bridges Hestia's LLM interface → Athena's expected interface.
QueryService calls self.ai.generate(prompt) and self.ai.generate_answer(question, sources).

## HestiaLLMAdapter

```python
class HestiaLLMAdapter
```

Wraps any Hestia LLM object so Athena's QueryService can call it.

Hestia LLM must expose:
    llm.generate(prompt: str) -> str   (plain string response)

### HestiaLLMAdapter.__init__

```python
__init__(hestia_llm) -> None
```

Initialise the ``HestiaLLMAdapter``.

**Arguments**

- `hestia_llm`: Hestia's language model.

### HestiaLLMAdapter.generate

```python
generate(prompt: str, timeout: int=60) -> Dict[str, Any]
```

Generate a response and return a normalized dict.
Athena expects: {"text": str, "error": str|None, "meta": dict}

**Arguments**

- `prompt` (`str`): Prompt sent to the language model.
- `timeout` (`int`): Timeout in seconds. Defaults to ``60``.

**Returns**

- `Dict[str, Any]`: The generated result.

### HestiaLLMAdapter.generate_answer

```python
generate_answer(question: str, sources: List[SourceDocument], use_cloud: bool=False) -> str
```

Build a full RAG prompt from sources and generate an answer.
Returns the answer string (not a dict).

**Arguments**

- `question` (`str`): The user's question.
- `sources` (`List[SourceDocument]`): The sources.
- `use_cloud` (`bool`): Whether a language model on the internet may be asked. Defaults to
  ``False``.

**Returns**

- `str`: The generated answer.

**Raises**

- `RuntimeError`: If ``result.get('error')``.

### HestiaLLMAdapter.has_cloud_llm

```python
has_cloud_llm() -> bool
```

Athena checks this before trying a cloud fallback.

**Returns**

- `bool`: True for yes, False for no.
