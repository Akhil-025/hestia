# modules/athena/utils/llm_cache.py

[Source](../../../../../modules/athena/utils/llm_cache.py) · [Index](../../../README.md)

LLM response caching — fixed for Hestia (relative config import).

## question_hash

```python
question_hash(question: str, context_ids: list) -> str
```

Name a question with its sources, to find its answer again.

**Arguments**

- `question` (`str`): The user's question.
- `context_ids` (`list`): The passages that the answer is based on.

**Returns**

- `str`: A question with its sources.

## load_cached_answer

```python
load_cached_answer(qhash: str)
```

Read a remembered answer.

**Arguments**

- `qhash` (`str`): The question's fingerprint.

**Returns**

- A remembered answer. None when there is nothing to give.

## save_cached_answer

```python
save_cached_answer(qhash: str, payload: dict)
```

Remember an answer.

**Arguments**

- `qhash` (`str`): The question's fingerprint.
- `payload` (`dict`): Request or event payload.
