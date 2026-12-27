# core/query_splitter.py

[Source](../../../core/query_splitter.py) · [Index](../README.md)

Compound-query splitting: "log my workout and tell me the
weather" is two requests, not one, and used to be handled entirely by
whichever single intent the NLU happened to pick for the whole sentence
— usually whichever half came first, with the second half silently
dropped.

Design
------
Splitting text on conjunctions is easy; knowing whether a *given* split is
actually two separate requests (rather than one request that happens to
contain the word "and" — "log my workout and how I felt", "remind me to
buy milk and eggs") is not solvable by string matching alone. So this
module deliberately does the cheap, safe half only:

  `candidate_segments(text)` finds *plausible* split points and returns
  the candidate segments. It over-generates: for ambiguous input it
  returns more than one candidate split, or none, and never claims
  confidence it doesn't have.

The actual decision — "are these really two different intents, or was
splitting a mistake?" — is made by the CALLER (`Hestia.process_text`),
which classifies each candidate segment through the real NLU and only
commits to the split if the segments resolve to two DIFFERENT, concrete
(non-chat) registered intents. That keeps a wrong split cheap to detect
and impossible to act on by accident: the worst case of a bad split is
one extra NLU call that gets discarded, not a wrong action taken.

## candidate_segments

```python
candidate_segments(text: str) -> list[str]
```

Return plausible split points for *text*, longest/most-explicit
connector first. An empty or single-element result means "don't
split" — the caller should fall through to normal single-query
handling.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `list[str]`: Plausible split points for *text*, longest/most-explicit connector first.

## looks_compound

```python
looks_compound(text: str) -> bool
```

Cheap pre-check: is it even worth running candidate_segments()?

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `bool`: True for yes, False for no.
