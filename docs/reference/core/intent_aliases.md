# core/intent_aliases.py

[Source](../../../core/intent_aliases.py) · [Index](../README.md)

Config-driven phrase aliases for intent classification.

The problem
-----------
Some phrasings are unambiguous to a human and reliably mis-handled by a
small local model — "log my sleep" and "I slept for seven hours" are the
same request, but only one of them looks like the few-shot examples in
``config/nlu_prompt.txt``. The previous answer to this was to keep adding
phrasings to a 41 KB prompt file, which makes every classification call
longer and slower without ever converging.

This module instead resolves known phrasings *before* the LLM is called:
a match short-circuits classification entirely (no Ollama round-trip, no
retry loop), and a miss costs one dict lookup plus a few prefix checks.

Contract
--------
- Aliases live in ``config/intent_aliases.yaml`` — data, not code, so a
  new phrasing is a config edit rather than a prompt-engineering session.
- Every alias target is validated against ``intent_registry.ALL_INTENTS``
  at load time. An alias pointing at a non-existent intent is dropped with
  a warning rather than silently producing an intent Hecate can't route
  and the NLU schema would reject. The registry stays the source of truth.
- Aliases never *override* a confident LLM classification, because they
  run first and only fire on a match; anything unmatched follows the
  normal path unchanged.
- Entity extraction is NOT attempted here. An alias supplies the intent
  only; entities come from the normal pipeline or from the module's own
  parsing of ``raw_query`` (which is how Apollo/Pluto already read
  amounts and durations). Returning a confident intent with empty
  entities is exactly what the existing ``_FAST_INTENTS`` regexes in
  core/nlu.py already do.

Matching rules (in priority order, first match wins):
  1. ``exact``    — the whole normalised query equals the phrase.
  2. ``prefix``   — the query starts with the phrase (so "log my sleep for
                    7 hours" matches the "log my sleep" alias).
  3. ``contains`` — the phrase appears as a whole-word substring. Lowest
                    priority and opt-in per alias, since it's the rule most
                    likely to fire on something it shouldn't.

## fix_trigger_typo

```python
fix_trigger_typo(q: str) -> str
```

Repair a mistyped leading trigger word ("remeber that ..." -> "remember that ...").

*q* must already be normalised. Anything that is not within a couple of
edits of a known trigger word is returned unchanged.

**Arguments**

- `q` (`str`): *q* must already be normalised.

**Returns**

- `str`: The text.

## normalise

```python
normalise(text: str) -> str
```

Lower-case, strip punctuation, and collapse whitespace.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The cleaned value.

## IntentAliasResolver

```python
class IntentAliasResolver
```

Loads alias definitions once and resolves queries against them.

Constructed with no arguments in the normal case; tests pass
``aliases=`` directly to avoid touching the filesystem.

### IntentAliasResolver.__init__

```python
__init__(path: str | Path | None=_DEFAULT_PATH, aliases: Optional[dict[str, Any]]=None, valid_intents: Optional[frozenset[str]]=None, learned_path: str | Path | None='default') -> None
```

Initialise the ``IntentAliasResolver``.

**Arguments**

- `path` (`str | Path | None`): Filesystem path to work on. Defaults to ``_DEFAULT_PATH``.
- `aliases` (`Optional[dict[str, Any]]`): Fixed phrases and the intent of each. Optional.
- `valid_intents` (`Optional[frozenset[str]]`): The intents that exist. Optional.
- `learned_path` (`str | Path | None`): The file with the phrases that were learned. Defaults
  to ``'default'``.

### IntentAliasResolver._load

```python
_load(path: str | Path | None) -> dict[str, Any]
```

Read the phrases from the file; nothing when there is none.

**Arguments**

- `path` (`str | Path | None`): Filesystem path to work on.

**Returns**

- `dict[str, Any]`: What was read.

### IntentAliasResolver._add_learned

```python
_add_learned(raw: dict[str, Any]) -> None
```

Learned shortcuts: exact phrases only, skipped when your own aliases already decide the phrase, when the
intent isn't registered, or when it deletes data or acts outside Hestia.

**Arguments**

- `raw` (`dict[str, Any]`): The phrases from the file.

### IntentAliasResolver._compile

```python
_compile(raw: dict[str, Any]) -> None
```

Accepts either shape per intent:

    apollo_track_sleep:
      - "log my sleep"              # defaults to prefix matching
      - phrase: "i slept for"
        match: prefix
      - phrase: "hours of sleep"
        match: contains

**Arguments**

- `raw` (`dict[str, Any]`): The phrases from the file.

### IntentAliasResolver.count

```python
count() -> int
```

Total number of loaded alias phrases.

**Returns**

- `int`: Total number of loaded alias phrases.

### IntentAliasResolver.phrases

```python
phrases() -> list[tuple[str, str]]
```

All (phrase, intent) pairs, e.g. to seed example retrieval.

**Returns**

- `list[tuple[str, str]]`: All (phrase, intent) pairs, e.g. to seed example retrieval.

### IntentAliasResolver.resolve

```python
resolve(text: str) -> Optional[str]
```

Return the aliased intent for *text*, or None if no alias matches.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[str]`: The aliased intent for *text*, or None if no alias matches.

### IntentAliasResolver.resolve_result

```python
resolve_result(text: str) -> Optional[dict[str, Any]]
```

Return a full NLU-shaped result for an alias hit, or None.

Matches the dict shape ``HestiaNLU.understand`` returns so callers
can use it interchangeably.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[dict[str, Any]]`: Response dict with the reply text under ``response``.
