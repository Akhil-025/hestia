# modules/athena/services/query_service.py

[Source](../../../../../modules/athena/services/query_service.py) · [Index](../../../README.md)

Full query pipeline — fixed for Hestia (relative imports).

## AnswerQuality

```python
class AnswerQuality(Enum)
```

Possible answer quality values.

## QueryMetrics

```python
class QueryMetrics
```

Query metrics record.

### QueryMetrics.to_dict

```python
to_dict() -> Dict[str, Any]
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `Dict[str, Any]`: The fields by name.

## QueryContext

```python
class QueryContext
```

Query context record.

## AnswerQualityAssessor

```python
class AnswerQualityAssessor
```

Answer quality assessor.

### AnswerQualityAssessor.assess

```python
assess(answer: str) -> AnswerQuality
```

Rate an answer by its length and by phrases such as "I don't know".

**Arguments**

- `answer` (`str`): The text of the answer.

**Returns**

- `AnswerQuality`: The rating.

## CacheManager

```python
class CacheManager
```

Cache manager.

### CacheManager.generate_key

```python
generate_key(question: str, sources: List[SourceDocument], use_cloud: bool) -> str
```

Name an answer by its question and sources, to find it again.

**Arguments**

- `question` (`str`): The user's question.
- `sources` (`List[SourceDocument]`): The sources.
- `use_cloud` (`bool`): Whether a language model on the internet may be asked.

**Returns**

- `str`: The generated key.

### CacheManager.load

```python
load(cache_key: str) -> Optional[Dict[str, Any]]
```

Read an answer that was given before; None when there is none.

**Arguments**

- `cache_key` (`str`): The key under which the answer is stored.

**Returns**

- `Optional[Dict[str, Any]]`: What was read. None when that is not possible.

### CacheManager.save

```python
save(cache_key, answer, sources, use_cloud, quality) -> bool
```

Keep an answer for the next time.

**Arguments**

- `cache_key`: The key under which the answer is stored.
- `answer`: The text of the answer.
- `sources`: The sources.
- `use_cloud`: Whether to use cloud.
- `quality`: How good the answer is.

**Returns**

- `bool`: True for yes, False for no.

### CacheManager.reconstruct_sources

```python
reconstruct_sources(cached_data: Dict[str, Any], fallback: List[SourceDocument]) -> List[SourceDocument]
```

Restore the sources of a remembered answer.

**Arguments**

- `cached_data` (`Dict[str, Any]`): The stored answer.
- `fallback` (`List[SourceDocument]`): The sources to use when none were stored.

**Returns**

- `List[SourceDocument]`: The entries, each a ``SourceDocument``.

## QueryService

```python
class QueryService
```

Orchestrates the full Athena pipeline:
search → cache check → LLM generate → quality assess → cache save

### QueryService.__init__

```python
__init__(rag, ai_integration)
```

Initialise the ``QueryService``.

**Arguments**

- `rag`: MergedLocalRAG instance
- `ai_integration`: HestiaLLMAdapter (wraps Hestia's LLM)

### QueryService.execute

```python
execute(question: str, use_cloud: bool=False, subject_filter: Optional[str]=None, module_filter: Optional[str]=None, n_results: Optional[int]=None, force_refresh: bool=False) -> QueryResult
```

Answer a question from your documents: search, write, check and keep the answer.

**Arguments**

- `question` (`str`): The user's question.
- `use_cloud` (`bool`): Whether a language model on the internet may be asked. Defaults to
  ``False``.
- `subject_filter` (`Optional[str]`): Only documents on this subject. Optional.
- `module_filter` (`Optional[str]`): Only documents of this module. Optional.
- `n_results` (`Optional[int]`): Number of results. Optional.
- `force_refresh` (`bool`): Whether to work it out again instead of using the stored result.
  Defaults to ``False``.

**Returns**

- `QueryResult`: The ``QueryResult``.

**Raises**

- `QueryError`: When the wrapped operation fails.

### QueryService._execute_search

```python
_execute_search(ctx: QueryContext) -> None
```

Search the documents and note how long it took.

**Arguments**

- `ctx` (`QueryContext`): Conversation context (recent turns, user details and similar).

**Raises**

- `RAGError`: When the wrapped operation fails.

### QueryService._try_cache

```python
_try_cache(ctx: QueryContext) -> Optional[QueryResult]
```

Look for a remembered answer.

**Arguments**

- `ctx` (`QueryContext`): Conversation context (recent turns, user details and similar).

**Returns**

- `Optional[QueryResult]`: The ``QueryResult``. None if ``not cached``.

### QueryService._generate_answer

```python
_generate_answer(ctx: QueryContext) -> str
```

Have an answer written from the sources.

**Arguments**

- `ctx` (`QueryContext`): Conversation context (recent turns, user details and similar).

**Returns**

- `str`: The generated answer.

**Raises**

- `LLMError`: If ``result.get('error')``.

### QueryService._try_fallback

```python
_try_fallback(ctx, current_answer, current_quality) -> str
```

Only fallback from local → cloud; adapter doesn't distinguish, so skip.

**Arguments**

- `ctx`: Conversation context (recent turns, user details and similar).
- `current_answer`: The answer so far.
- `current_quality`: How good the answer so far is.

**Returns**

- `str`: Only fallback from local → cloud; adapter doesn't distinguish, so skip.

### QueryService._build_result

```python
_build_result(ctx: QueryContext, answer: str) -> QueryResult
```

Join question, answer, sources and check into the result.

**Arguments**

- `ctx` (`QueryContext`): Conversation context (recent turns, user details and similar).
- `answer` (`str`): The text of the answer.

**Returns**

- `QueryResult`: The ``QueryResult``.

### QueryService.execute_query

```python
execute_query(*args, **kwargs) -> QueryResult
```

Answer a question; the older name of ``execute``.

**Arguments**

- `*args`: Extra positional arguments, passed through.
- `**kwargs`: Extra keyword arguments, passed through.

**Returns**

- `QueryResult`: The ``QueryResult``.
