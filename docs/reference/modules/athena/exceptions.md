# modules/athena/exceptions.py

[Source](../../../../modules/athena/exceptions.py) · [Index](../../README.md)

The errors that Athena raises, so that callers can tell them apart.

## AthenaError

```python
class AthenaError(Exception)
```

Base exception for all Athena errors.

## QueryError

```python
class QueryError(AthenaError)
```

Raised when the full query pipeline fails.

## LLMError

```python
class LLMError(AthenaError)
```

Raised when LLM generation fails.

## RAGError

```python
class RAGError(AthenaError)
```

Raised when retrieval fails.
