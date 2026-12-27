# modules/pluto/llm_client.py

[Source](../../../../modules/pluto/llm_client.py) · [Index](../../README.md)

Unified LLM client with fallback and structured output.

## OutputFormat

```python
class OutputFormat(str, Enum)
```

Possible output format values.

## LLMClient

```python
class LLMClient
```

Client for LLM interactions (Ollama or Kimi).

### LLMClient.__init__

```python
__init__(config: PlutoConfig, fallback_llm: Optional[Any]=None)
```

Initialise the ``LLMClient``.

**Arguments**

- `config` (`PlutoConfig`): Configuration mapping.
- `fallback_llm` (`Optional[Any]`): The language model to use when the first doesn't answer.
  Optional.

### LLMClient.generate

```python
generate(prompt: str, output_format: OutputFormat=OutputFormat.TEXT, **kwargs) -> Union[str, Dict[str, Any]]
```

Generate a response from the LLM.

**Arguments**

- `prompt`: The prompt to send.
- `output_format`: Expected output format.
- `**kwargs`: Additional parameters.

**Returns**

- Either a string or a dictionary (if JSON format requested).

### LLMClient._call_ollama

```python
_call_ollama(prompt: str, **kwargs) -> str
```

Call Ollama API.

**Arguments**

- `prompt` (`str`): Prompt sent to the language model.
- `**kwargs`: Extra keyword arguments, passed through.

**Returns**

- `str`: The text.
