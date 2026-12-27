# core/classifier_augment.py

[Source](../../../core/classifier_augment.py) · [Index](../README.md)

Extra training examples for the intent classifier.

Why: about half of the registered intents have one or two training examples.
A classifier cannot generalise from one sentence, and real queries are
messier than the examples: typos, a polite opener, a Hinglish tail.

What it does: for every intent with fewer than ``target_per_intent`` examples
it writes variants of THAT intent's own examples and nothing else:

  * a typo in one long word (swap, drop or double a letter),
  * a conversational opener ("please", "hey hestia", "can you"),
  * a conversational tail ("please", "yaar", "karo", "now").

It invents no new wording or intents, never touches words containing digits,
and never alters an intent that already has enough examples. Variants are
deterministic for a given ``seed``, carry a lower weight than real examples,
and record their ``parent`` so cross-validation can keep a variant in the same
fold as the example it came from.

Leakage guard: ``forbidden`` (the held-out golden prompts) is checked against
every variant, so augmentation can never put a test prompt into training.
Whether it helps is measured: ``python scripts/classifier_bench.py --augment both``.

## _key

```python
_key(text: str) -> str
```

Reduce a text to the form in which two spellings of the same request are equal.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The text.

## typo

```python
typo(text: str, rng: random.Random) -> Optional[str]
```

One slip in one long alphabetic word, or None if there is none.

**Arguments**

- `text` (`str`): The text to work on.
- `rng` (`random.Random`): Random number generator.

**Returns**

- `Optional[str]`: One slip in one long alphabetic word, or None if there is none.

## opener

```python
opener(text: str, rng: random.Random) -> Optional[str]
```

Put a greeting such as "hey" before a request, unless it has one.

**Arguments**

- `text` (`str`): The text to work on.
- `rng` (`random.Random`): Random number generator.

**Returns**

- `Optional[str]`: The finished text. None when there is nothing to give.

## tail

```python
tail(text: str, rng: random.Random) -> Optional[str]
```

Put a friendly ending after a request, unless it has one.

**Arguments**

- `text` (`str`): The text to work on.
- `rng` (`random.Random`): Random number generator.

**Returns**

- `Optional[str]`: The finished text. None when there is nothing to give.

## augment_examples

```python
augment_examples(examples: Sequence[Example], *, target_per_intent: int=DEFAULT_TARGET, seed: int=0, weight: float=AUGMENT_WEIGHT, forbidden: Iterable[str]=()) -> list[Example]
```

Variants for under-represented intents. The input is not modified and is
NOT included in the result (callers concatenate).

**Arguments**

- `examples` (`Sequence[Example]`): Example sentences with the right intent.
- `target_per_intent` (`int`): How many examples each intent should have. Defaults to
  ``DEFAULT_TARGET``.
- `seed` (`int`): Random seed. Defaults to ``0``.
- `weight` (`float`): How much a made-up example counts. Defaults to ``AUGMENT_WEIGHT``.
- `forbidden` (`Iterable[str]`): Sentences that must not appear. Defaults to ``()``.

**Returns**

- `list[Example]`: Variants for under-represented intents.
