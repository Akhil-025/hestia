# core/nlu_cache.py

[Source](../../../core/nlu_cache.py) · [Index](../README.md)

Short-TTL cache for NLU classification results.

Why
---
Classification runs on every query, costs an Ollama round-trip (plus up to
three retries), and is by far the most repeated call during development:
re-running the same test phrase twenty times while tuning a module pays
the full classification cost twenty times for an answer that cannot have
changed. Same for the web UI and Telegram bot, where re-sending an
identical message is a normal thing for a user to do.

Design
------
- **Short TTL by default (90 s).** Classification is *not* a pure function
  of the query text: ``HestiaNLU._build_prompt`` folds in recent
  conversation context and memory facts, so the same words can legitimately
  classify differently ten minutes apart. A short TTL captures the "I just
  sent that" case without pinning a stale answer for the session.
- **Context-aware key.** The cache key includes a fingerprint of the
  context turns passed in, so a repeat of the same text in a *different*
  conversational state is a miss, not a wrong hit.
- **Never caches failures.** A result is only stored when it looks like a
  real classification (an intent that isn't the generic error fallback).
  Caching "Sorry, I had trouble understanding that" would turn one bad
  Ollama moment into 90 seconds of guaranteed failure.
- **Bounded.** LRU eviction at ``max_entries`` so a long session can't grow
  it without limit.
- **Thread-safe.** The web UI, Telegram bot and heartbeat all call
  ``understand()`` from different threads in the single process.

## _fingerprint_context

```python
_fingerprint_context(context: Optional[Iterable[Any]]) -> str
```

Stable short hash of the context passed to the NLU.

Uses a hash rather than the raw context so the key stays small and no
conversation text is held in a second place in memory.

**Arguments**

- `context` (`Optional[Iterable[Any]]`): Conversation context (recent turns, user details and similar).

**Returns**

- `str`: Stable short hash of the context passed to the NLU.

## NLUCache

```python
class NLUCache
```

Bounded, TTL-expiring, thread-safe cache of classification results.

### NLUCache.__init__

```python
__init__(ttl_seconds: float=_DEFAULT_TTL_SECONDS, max_entries: int=_DEFAULT_MAX_ENTRIES) -> None
```

Initialise the ``NLUCache``.

**Arguments**

- `ttl_seconds` (`float`): How many seconds it counts. Defaults to ``_DEFAULT_TTL_SECONDS``.
- `max_entries` (`int`): Maximum entries. Defaults to ``_DEFAULT_MAX_ENTRIES``.

### NLUCache.make_key

```python
make_key(text: str, context: Optional[Iterable[Any]]=None) -> str
```

Build a key.

**Arguments**

- `text` (`str`): The text to work on.
- `context` (`Optional[Iterable[Any]]`): Conversation context (recent turns, user details and similar).
  Optional.

**Returns**

- `str`: A key.

### NLUCache.clear

```python
clear() -> None
```

Drop every cached answer (after the alias layer changes, a cached result may be stale).

### NLUCache.get

```python
get(text: str, context: Optional[Iterable[Any]]=None) -> Optional[dict[str, Any]]
```

Return a cached result for *text*, or None on miss/expiry.

**Arguments**

- `text` (`str`): The request.
- `context` (`Optional[Iterable[Any]]`): Conversation context (recent turns, user details and similar).
  Optional.

**Returns**

- `Optional[dict[str, Any]]`: A cached result for *text*, or None on miss/expiry.

### NLUCache.put

```python
put(text: str, result: dict[str, Any], context: Optional[Iterable[Any]]=None) -> bool
```

Store *result* unless it represents a failure. Returns True if stored.

**Arguments**

- `text` (`str`): The text to work on.
- `result` (`dict[str, Any]`): What was understood.
- `context` (`Optional[Iterable[Any]]`): Conversation context (recent turns, user details and similar).
  Optional.

**Returns**

- `bool`: True if that was done, otherwise False.

### NLUCache.is_cacheable

```python
is_cacheable(result: dict[str, Any]) -> bool
```

False for the NLU's error/fallback shapes (see module docstring).

**Arguments**

- `result` (`dict[str, Any]`): Result to inspect.

**Returns**

- `bool`: True for yes, False for no.

### NLUCache.invalidate

```python
invalidate() -> None
```

Drop everything (used by config/prompt reloads and tests).

### NLUCache.stats

```python
stats() -> dict[str, Any]
```

Report how many answers came from memory.

**Returns**

- `dict[str, Any]`: A dictionary with ``entries``, ``max_entries``, ``ttl_seconds``,
  ``hits``, ``misses`` and ``hit_rate``.
