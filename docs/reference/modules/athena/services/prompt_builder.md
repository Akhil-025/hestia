# modules/athena/services/prompt_builder.py

[Source](../../../../../modules/athena/services/prompt_builder.py) · [Index](../../../README.md)

Prompt building — fixed for Hestia (relative imports).

## PromptMode

```python
class PromptMode(Enum)
```

Possible prompt mode values.

## PromptTemplate

```python
class PromptTemplate
```

Prompt template record.

### PromptTemplate.render

```python
render(question: str, context: str, **kwargs: Any) -> str
```

Put the question and the passages into the pattern.

**Arguments**

- `question` (`str`): The user's question.
- `context` (`str`): Conversation context (recent turns, user details and similar).
- `**kwargs` (`Any`): Extra keyword arguments, passed through.

**Returns**

- `str`: The finished text.

## PromptTemplateLibrary

```python
class PromptTemplateLibrary
```

Prompt template library.

### PromptTemplateLibrary.get_template

```python
get_template(mode: PromptMode) -> PromptTemplate
```

The prompt for a kind of model.

**Arguments**

- `mode` (`PromptMode`): Mode to run in.

**Returns**

- `PromptTemplate`: The prompt for a kind of model.

## PromptBuilder

```python
class PromptBuilder
```

Prompt builder.

### PromptBuilder.__init__

```python
__init__(mode: Optional[PromptMode]=None, template: Optional[PromptTemplate]=None, context_config: Optional[ContextConfig]=None)
```

Initialise the ``PromptBuilder``.

**Arguments**

- `mode` (`Optional[PromptMode]`): Mode to run in. Optional.
- `template` (`Optional[PromptTemplate]`): The pattern for the prompt. Optional.
- `context_config` (`Optional[ContextConfig]`): Context settings. Optional.

### PromptBuilder.build

```python
build(question: str, sources: List[SourceDocument], **template_vars: Any) -> str
```

Write the request to the language model from the question and the sources.

**Arguments**

- `question` (`str`): The user's question.
- `sources` (`List[SourceDocument]`): The sources.
- `**template_vars` (`Any`): Extra keyword arguments, passed through.

**Returns**

- `str`: The request to the language model from the question and the sources.

### PromptBuilder.for_local_llm

```python
for_local_llm(chat_mode: bool=False) -> 'PromptBuilder'
```

Prompts for a model on this computer.

**Arguments**

- `chat_mode` (`bool`): Whether the model expects a conversation instead of one text. Defaults
  to ``False``.

**Returns**

- `'PromptBuilder'`: Prompts for a model on this computer.

### PromptBuilder.for_cloud_llm

```python
for_cloud_llm(advanced: bool=True) -> 'PromptBuilder'
```

Prompts for a model on the internet.

**Arguments**

- `advanced` (`bool`): Whether to ask for a longer, structured answer. Defaults to ``True``.

**Returns**

- `'PromptBuilder'`: Prompts for a model on the internet.
