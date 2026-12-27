# modules/athena/services/context_assembler.py

[Source](../../../../../modules/athena/services/context_assembler.py) · [Index](../../../README.md)

Context assembly — fixed for Hestia (relative imports).

## FormattingStrategy

```python
class FormattingStrategy(Enum)
```

Possible formatting strategy values.

## ContextConfig

```python
class ContextConfig
```

Context config record.

### ContextConfig.for_local_llm

```python
for_local_llm() -> 'ContextConfig'
```

Settings for a model on this computer: few, short sources.

**Returns**

- `'ContextConfig'`: Settings for a model on this computer: few, short sources.

### ContextConfig.for_cloud_llm

```python
for_cloud_llm() -> 'ContextConfig'
```

Settings for a model on the internet: longer, numbered sources.

**Returns**

- `'ContextConfig'`: Settings for a model on the internet: longer, numbered sources.

## DetailedFormatter

```python
class DetailedFormatter
```

Detailed formatter.

### DetailedFormatter.format_source

```python
format_source(source: SourceDocument, index: int) -> str
```

Write a passage with everything about its source.

**Arguments**

- `source` (`SourceDocument`): Where the data came from.
- `index` (`int`): Its number in the list.

**Returns**

- `str`: The formatted source.

## CompactFormatter

```python
class CompactFormatter
```

Compact formatter.

### CompactFormatter.format_source

```python
format_source(source: SourceDocument, index: int) -> str
```

Write a passage with number, file and page.

**Arguments**

- `source` (`SourceDocument`): Where the data came from.
- `index` (`int`): Its number in the list.

**Returns**

- `str`: The formatted source.

## PlainFormatter

```python
class PlainFormatter
```

Plain formatter.

### PlainFormatter.format_source

```python
format_source(source: SourceDocument, index: int) -> str
```

Write a passage without its source.

**Arguments**

- `source` (`SourceDocument`): Where the data came from.
- `index` (`int`): Its number in the list.

**Returns**

- `str`: The formatted source.

## NumberedFormatter

```python
class NumberedFormatter
```

Numbered formatter.

### NumberedFormatter.format_source

```python
format_source(source: SourceDocument, index: int) -> str
```

Write a passage with its source in one line.

**Arguments**

- `source` (`SourceDocument`): Where the data came from.
- `index` (`int`): Its number in the list.

**Returns**

- `str`: The formatted source.

## ContextAssembler

```python
class ContextAssembler
```

Context assembler.

### ContextAssembler.__init__

```python
__init__(config: Optional[ContextConfig]=None)
```

Initialise the ``ContextAssembler``.

**Arguments**

- `config` (`Optional[ContextConfig]`): Configuration mapping. Optional.

### ContextAssembler.assemble

```python
assemble(sources: List[SourceDocument], max_sources: Optional[int]=None, max_chars_per_source: Optional[int]=None) -> str
```

Write sources as the text that a language model gets, within the limits.

**Arguments**

- `sources` (`List[SourceDocument]`): The sources.
- `max_sources` (`Optional[int]`): Maximum sources. Optional.
- `max_chars_per_source` (`Optional[int]`): Maximum chars per source. Optional.

**Returns**

- `str`: The finished text.

### ContextAssembler._truncate_sources

```python
_truncate_sources(sources: List[SourceDocument], max_chars: int) -> List[SourceDocument]
```

Shorten the sources that are too long.

**Arguments**

- `sources` (`List[SourceDocument]`): The sources.
- `max_chars` (`int`): How many characters at most.

**Returns**

- `List[SourceDocument]`: The entries, each a ``SourceDocument``.

### ContextAssembler._smart_truncate

```python
_smart_truncate(text: str, max_chars: int) -> str
```

Cut a text at the end of a sentence near the limit.

**Arguments**

- `text` (`str`): The text to work on.
- `max_chars` (`int`): How many characters at most.

**Returns**

- `str`: The finished text.

### ContextAssembler.from_search_results

```python
from_search_results(search_results: SearchResults, config: Optional[ContextConfig]=None) -> str
```

Build an instance from search results.

**Arguments**

- `search_results` (`SearchResults`): What the search found.
- `config` (`Optional[ContextConfig]`): Configuration mapping. Optional.

**Returns**

- `str`: An instance from search results.

## assemble_context

```python
assemble_context(sources: List[SourceDocument], include_headers: bool=True) -> str
```

Write sources as the text that a language model gets.

**Arguments**

- `sources` (`List[SourceDocument]`): The sources.
- `include_headers` (`bool`): Whether each passage gets a line with its source. Defaults to
  ``True``.

**Returns**

- `str`: The finished text.
