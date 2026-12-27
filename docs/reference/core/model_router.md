# core/model_router.py

[Source](../../../core/model_router.py) · [Index](../README.md)

Chooses which language model answers: the small local one for simple things, the large local one for hard things, and a
model on the internet only if you set one up, only for text that isn't private, and only within your monthly budget.

    models:
      small: qwen2.5:3b
      large: mistral
      cloud:
        enabled: false
        style: anthropic            # or openai, for any service with that interface
        url: https://api.anthropic.com
        model: your-model-name
        key: vault:anthropic
        dollars_per_million_in: 3
        dollars_per_million_out: 15
        dollars_per_month: 5

## Choice

```python
class Choice
```

Which model, why, and what it will take.

## tokens

```python
tokens(text: str) -> int
```

About how many tokens a text has.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `int`: One for each four Latin letters, more for other scripts.

## ModelRouter

```python
class ModelRouter
```

Picks a model and asks it.

### ModelRouter.__init__

```python
__init__(config: Optional[dict], ollama: Optional[dict], usage_file: str='data/hecate/model_usage.json', local: Optional[Callable[..., str]]=None, opener: Optional[Callable]=None) -> None
```

Read the settings.

**Arguments**

- `config` (`Optional[dict]`): The ``models:`` section. Optional.
- `ollama` (`Optional[dict]`): The ``ollama:`` section. Optional.
- `usage_file` (`str`): Remembers speed and spending. Defaults to ``'data/hecate/model_usage.json'``.
- `local` (`Optional[Callable[..., str]]`): Asks a local model; Ollama when omitted. Optional.
- `opener` (`Optional[Callable]`): Sends a web request. Optional.

### ModelRouter.model

```python
model(tier: str) -> str
```

The model of a tier.

**Arguments**

- `tier` (`str`): ``small``, ``large`` or ``cloud``.

**Returns**

- `str`: Its name.

### ModelRouter.spent

```python
spent() -> float
```

What the internet model cost this month.

**Returns**

- `float`: Dollars.

### ModelRouter.choose

```python
choose(prompt: str, *, private: bool=True, hurry: bool=False, hard: Optional[bool]=None, answer: int=400) -> Choice
```

Pick a model.

**Arguments**

- `prompt` (`str`): What will be asked.
- `private` (`bool`): Whether it holds anything about you. Defaults to ``True``: say so only when it surely doesn't.
- `hurry` (`bool`): Whether a quick answer matters more than a good one. Defaults to ``False``.
- `hard` (`Optional[bool]`): Whether it is a hard question; judged from the words when omitted. Optional.
- `answer` (`int`): Tokens expected back. Defaults to ``400``.

**Returns**

- `Choice`: The model with its reason and estimate.

### ModelRouter.ask

```python
ask(prompt: str, *, fmt: Optional[str]=None, timeout: float=120.0, options: Optional[dict]=None, **how: Any) -> str
```

Ask the model that fits; the other local model answers when it fails.

**Arguments**

- `prompt` (`str`): What the language model is asked.
- `fmt` (`Optional[str]`): ``json`` to get JSON. Optional.
- `timeout` (`float`): Seconds. Defaults to ``120.0``.
- `options` (`Optional[dict]`): For Ollama. Optional.
- `**how` (`Any`): As ``choose``.

**Returns**

- `str`: The answer.

**Raises**

- `RuntimeError`: When no model can be reached.

### ModelRouter._near

```python
_near(prompt: str, model: str, fmt: Optional[str], timeout: float, options: Optional[dict]) -> str
```

Ask Ollama here, then on your other computers.

**Arguments**

- `prompt` (`str`): What the language model is asked.
- `model` (`str`): The name of the language model.
- `fmt` (`Optional[str]`): The format.
- `timeout` (`float`): Seconds.
- `options` (`Optional[dict]`): Its options.

**Returns**

- `str`: The answer.

**Raises**

- `Exception`: The last failure.

### ModelRouter._cloud

```python
_cloud(prompt: str, most: int, timeout: float) -> str
```

Ask the internet model.

**Arguments**

- `prompt` (`str`): What the language model is asked.
- `most` (`int`): Tokens expected; four times as many are allowed.
- `timeout` (`float`): Seconds.

**Returns**

- `str`: The answer.

### ModelRouter._note

```python
_note(tier: str, model: str, prompt: str, out: str, seconds: float) -> None
```

Remember how fast a model was and what it cost.

**Arguments**

- `tier` (`str`): How strong the model is.
- `model` (`str`): The name of the language model.
- `prompt` (`str`): What was asked.
- `out` (`str`): The answer.
- `seconds` (`float`): How long it took.
