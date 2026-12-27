# core/route_guards.py

[Source](../../../core/route_guards.py) · [Index](../README.md)

Post-classification routing guards.
Each guard fixes a *logged* misroute using evidence in the utterance itself and
only ever moves an intent to a sibling in the same family:

* write -> read twin for question-form text ("What notes do I have?")
* creative requests (poem / story / brainstorm / lyrics) never go to
  Dionysus recommendations
* search is split by source: web / documents / photos
* photo-of-an-object requests ("pictures of my dog") are not person lookups

## _query_from

```python
_query_from(text: str) -> str
```

Take the subject out of a request: what follows "about", "for" or "of".

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The subject.

## apply_guards

```python
apply_guards(intent: str, entities: Dict[str, Any], text: str) -> Tuple[str, Dict[str, Any]]
```

Correct intents that a language model is known to mistake, by the words of the request.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`Dict[str, Any]`): Entities the NLU extracted for this request.
- `text` (`str`): The text to work on.

**Returns**

- `Tuple[str, Dict[str, Any]]`: In this order: ``intent`` and ``ents``.
