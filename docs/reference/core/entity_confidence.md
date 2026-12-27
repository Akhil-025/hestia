# core/entity_confidence.py

[Source](../../../core/entity_confidence.py) · [Index](../README.md)

Per-entity confidence scores.

Overall classification confidence (the top-level `confidence` field
`core/nlu.py` already returns) answers "how sure is the model that this is
the right INTENT". It says nothing about whether any individual EXTRACTED
VALUE is trustworthy — a query can classify as `send_email` with 0.95
confidence while the extracted `to` field is empty, garbled, or a
hallucinated placeholder. Those are two different questions, and this
module answers the second one.

Design: heuristics, not a second LLM call
------------------------------------------
Asking the model to self-report a confidence number per field was
considered and rejected: small local models are unreliable at introspecting
their own uncertainty on demand (they tend to report high confidence
regardless), and it would mean a second round-trip — or restructuring the
JSON schema and every few-shot example — for a number that wouldn't be
trustworthy anyway.

Instead, each entity is scored against what can actually be VERIFIED about
its shape, keyed off the entity's name (a handful of recognised key
patterns covering dates/times, emails, and numeric amounts — the types
that have a checkable structure), with a conservative default heuristic
(length/non-emptiness) for anything else. This never touches the LLM
again and is deterministic — same input, same score, every time.

This module only SCORES; it doesn't act on the scores. Whether a low score
should trigger a clarifying question is a decision for the caller (the
existing slot-filling mechanism in modules/hermes/engine.py's _clarify(),
or a future consumer) — conflating "compute a number" with "decide what
to do about it" here would make this module's job harder to test and its
output harder to reuse for something other than re-prompting.

## _matches_any

```python
_matches_any(key: str, hints: tuple[str, ...]) -> bool
```

Whether a detail's name contains one of the given hints.

**Arguments**

- `key` (`str`): Lookup key.
- `hints` (`tuple[str, ...]`): Words that show it.

**Returns**

- `bool`: True if a detail's name contains one of the given hints, otherwise False.

## _score_date_time

```python
_score_date_time(value: Any) -> float
```

Confidence for a date/time-shaped entity, via dateparser if available.

dateparser is an existing project dependency (modules/chronos and
Hermes already use it for the same purpose), so this doesn't add a
new one. A successful parse is treated as reasonably trustworthy
(0.85) rather than maximal (1.0) — dateparser can resolve genuinely
ambiguous input ("Friday" with no reference date, "the 5th" with no
month) to *some* datetime without any signal here that it had to
guess, so this stays a notch below what a verified email or a
directly-echoed number gets.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `float`: The computed date time.

## _score_email

```python
_score_email(value: Any) -> float
```

Rate whether a text is an e-mail address.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `float`: The computed email.

## _score_amount

```python
_score_amount(value: Any, raw_query: str) -> float
```

Confidence for a numeric entity: high if it's a real number AND that
same number appears in the original query text (so it was extracted,
not invented), lower if only one of those holds.

**Arguments**

- `value` (`Any`): The value to work on.
- `raw_query` (`str`): Your own words.

**Returns**

- `float`: The computed amount.

## _score_generic_text

```python
_score_generic_text(value: Any) -> float
```

Rate whether a free text says anything at all.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `float`: The computed generic text.

## score_entities

```python
score_entities(entities: dict[str, Any], raw_query: str='') -> dict[str, float]
```

Score every entity in *entities* against its key-name-inferred type.

Returns a flat ``{key: confidence}`` dict, confidence in [0, 1].
Never raises: an entity whose value can't be scored for any reason
(an unexpected type, a scorer's own internal error) gets the
conservative generic-text fallback rather than aborting the whole
call, since one bad field must never hide the other entities'
otherwise-valid scores.

**Arguments**

- `entities` (`dict[str, Any]`): The details that were read out of the request.
- `raw_query` (`str`): Your own words. Defaults to ``''``.

**Returns**

- `dict[str, float]`: The computed entities.

## lowest_confidence_entity

```python
lowest_confidence_entity(scores: dict[str, float]) -> tuple[str, float] | None
```

The single lowest-scored entity, or None if *scores* is empty.

A small convenience for a caller that wants "is there anything here
worth double-checking" without writing its own min() over an
empty-dict-safe comparison.

**Arguments**

- `scores` (`dict[str, float]`): How sure each detail is.

**Returns**

- `tuple[str, float] | None`: The single lowest-scored entity, or None if *scores* is empty.
