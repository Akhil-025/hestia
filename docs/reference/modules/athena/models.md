# modules/athena/models.py

[Source](../../../../modules/athena/models.py) · [Index](../../README.md)

Data classes shared across the Athena pipeline.
Replaces the old C:\Athena\models\ package.

## SourceDocument

```python
class SourceDocument
```

Source document record.

### SourceDocument.to_dict

```python
to_dict(include_score_breakdown: bool=False) -> Dict[str, Any]
```

Write it as a plain dictionary, so that it can be saved or sent.

**Arguments**

- `include_score_breakdown` (`bool`): Whether to say how the rating came about. Defaults to
  ``False``.

**Returns**

- `Dict[str, Any]`: The fields by name.

## SearchResults

```python
class SearchResults
```

Search results record.

### SearchResults.from_rag_response

```python
from_rag_response(response: Any) -> 'SearchResults'
```

Build SearchResults from either:
- old dict-based RAG responses
- new SearchResponse objects

**Arguments**

- `response` (`Any`): Response to inspect.

**Returns**

- `'SearchResults'`: The ``SearchResults``.

### SearchResults.to_source_documents

```python
to_source_documents() -> List[SourceDocument]
```

Convert to a flat list of SourceDocument objects.

**Returns**

- `List[SourceDocument]`: The value as source documents.

## QueryResult

```python
class QueryResult
```

Query result record.

### QueryResult.to_dict

```python
to_dict() -> Dict[str, Any]
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `Dict[str, Any]`: The fields by name.
