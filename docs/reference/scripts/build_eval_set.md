# scripts/build_eval_set.py

[Source](../../../scripts/build_eval_set.py) · [Index](../README.md)

Build tests/golden/eval_set.yaml: 300-500 labelled
utterances covering clean, typo, Hinglish, ambiguous, conversational and
adversarial (false-write trap) cases. Deterministic (fixed seed) so diffs are
reviewable. Sources: config/nlu_examples.yaml, config/intent_aliases.yaml and
hand-written traps below.

Labels:  intent (exact), optional entities, `must_not_write: true` for traps.
`layer`: deterministic (alias/slots/guards must resolve it) | llm (needs Ollama).

## typo

```python
typo(s: str, rng: random.Random) -> str
```

Put a typing mistake into a sentence.

**Arguments**

- `s` (`str`): The sentence.
- `rng` (`random.Random`): Random number generator.

**Returns**

- `str`: The finished text.

## main

```python
main() -> int
```

Build the list of test sentences.

**Returns**

- `int`: The list of test sentences.
