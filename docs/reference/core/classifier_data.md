# core/classifier_data.py

[Source](../../../core/classifier_data.py) · [Index](../README.md)

Training data for the trained intent classifier: where the
labelled queries come from, and how it is scored.

Sources, in the order they are trusted
--------------------------------------
``label``   Queries you labelled by hand (``data/classifier_labels.jsonl``,
            written by ``add_label`` / ``python main.py --label QUERY INTENT``).
            Weighted x3: these are the corrections that matter most.
``prompt``  The few-shot examples in ``config/nlu_prompt.txt`` (``User:`` line
            followed by a JSON line naming the intent).
``alias``   Phrases in ``config/intent_aliases.yaml`` (exact answers by
            construction).
``log``     Past classifications from ``logs/routing.jsonl`` that the LLM was
            confident about (>= 0.8) and that you did NOT flag with
            ``report_mistake`` afterwards. Records classified by the cache,
            an alias or this classifier itself are skipped, so the model never
            trains on its own output.

Held-out prompts
----------------
Any query that appears in ``hestia_test_prompts.md`` is removed from the
training set, so ``evaluate_on_golden`` measures prompts the model has never
seen. Without that the accuracy figure would just be memorisation.

Every label is checked against ``ALL_INTENTS``; an unknown intent is dropped,
never trained on.

## normalise

```python
normalise(text: str) -> str
```

Comparison key: lower-cased, numbers collapsed, whitespace collapsed.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The cleaned value.

## prompt_examples

```python
prompt_examples(path: 'str | Path'=DEFAULT_PROMPT_PATH) -> list[Example]
```

``User:`` / JSON pairs from the NLU prompt file.

**Arguments**

- `path` (`'str | Path'`): Filesystem path to work on. Defaults to ``DEFAULT_PROMPT_PATH``.

**Returns**

- `list[Example]`: The entries, each a ``Example``.

## alias_examples

```python
alias_examples(path: 'str | Path'=DEFAULT_ALIAS_PATH) -> list[Example]
```

Every phrase in the alias file, as a training example.

**Arguments**

- `path` (`'str | Path'`): Filesystem path to work on. Defaults to ``DEFAULT_ALIAS_PATH``.

**Returns**

- `list[Example]`: Every phrase in the alias file, as a training example.

## _read_jsonl

```python
_read_jsonl(path: Path) -> list[dict]
```

Read a file with one JSON record per line, and skip damaged lines.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `list[dict]`: A file with one JSON record per line.

## label_examples

```python
label_examples(path: 'str | Path'=DEFAULT_LABELS_PATH) -> list[Example]
```

Hand-labelled queries (``{"query": ..., "intent": ...}`` per line).

**Arguments**

- `path` (`'str | Path'`): Filesystem path to work on. Defaults to ``DEFAULT_LABELS_PATH``.

**Returns**

- `list[Example]`: The entries, each a ``Example``.

## add_label

```python
add_label(query: str, intent: str, path: 'str | Path'=DEFAULT_LABELS_PATH) -> bool
```

Append one hand label. False (and nothing written) for an unknown intent.

**Arguments**

- `query` (`str`): The user's query.
- `intent` (`str`): Intent name.
- `path` (`'str | Path'`): Filesystem path to work on. Defaults to ``DEFAULT_LABELS_PATH``.

**Returns**

- `bool`: True for yes, False for no.

## log_examples

```python
log_examples(routing_log: 'str | Path'='logs/routing.jsonl', feedback_log: 'str | Path'='logs/feedback.jsonl', min_confidence: float=MIN_LOG_CONFIDENCE) -> list[Example]
```

Confident past LLM classifications that weren't flagged as wrong.

**Arguments**

- `routing_log` (`'str | Path'`): The file with past decisions. Defaults to
  ``'logs/routing.jsonl'``.
- `feedback_log` (`'str | Path'`): The file with your corrections. Defaults to
  ``'logs/feedback.jsonl'``.
- `min_confidence` (`float`): How sure it must be, from 0 to 1, to count. Defaults to
  ``MIN_LOG_CONFIDENCE``.

**Returns**

- `list[Example]`: Confident past LLM classifications that weren't flagged as wrong.

## feedback_count

```python
feedback_count(feedback_log: 'str | Path'='logs/feedback.jsonl') -> int
```

Count the corrections you have given so far.

**Arguments**

- `feedback_log` (`'str | Path'`): The file with your corrections. Defaults to
  ``'logs/feedback.jsonl'``.

**Returns**

- `int`: How many corrections you have given so far.

## golden_cases

```python
golden_cases(path: 'str | Path'=DEFAULT_GOLDEN_PATH)
```

Scored cases from ``hestia_test_prompts.md`` (module- and intent-level).

**Arguments**

- `path` (`'str | Path'`): Filesystem path to work on. Defaults to ``DEFAULT_GOLDEN_PATH``.

**Returns**

- Scored cases from ``hestia_test_prompts.md`` (module- and intent-level).

## held_out_queries

```python
held_out_queries(path: 'str | Path'=DEFAULT_GOLDEN_PATH) -> set[str]
```

Normalised text of EVERY quoted prompt in the golden file.

**Arguments**

- `path` (`'str | Path'`): Filesystem path to work on. Defaults to ``DEFAULT_GOLDEN_PATH``.

**Returns**

- `set[str]`: Normalised text of EVERY quoted prompt in the golden file.

## collect_examples

```python
collect_examples(*, prompt_path: 'str | Path'=DEFAULT_PROMPT_PATH, alias_path: 'str | Path'=DEFAULT_ALIAS_PATH, labels_path: 'str | Path'=DEFAULT_LABELS_PATH, routing_log: 'str | Path'='logs/routing.jsonl', feedback_log: 'str | Path'='logs/feedback.jsonl', golden_path: 'str | Path'=DEFAULT_GOLDEN_PATH, hold_out_golden: bool=True, augment: bool=False, augment_target: int=6) -> list[Example]
```

All training examples, golden prompts removed, exact duplicates merged
(the most trusted source wins, so a hand label overrides a log line).

``augment`` adds variants (typos, polite openers, Hinglish tails) for intents
with fewer than ``augment_target`` examples, see ``core/classifier_augment.py``.
The golden prompts are always passed to it as forbidden.

**Arguments**

- `prompt_path` (`'str | Path'`): The file with the instructions. Defaults to
  ``DEFAULT_PROMPT_PATH``.
- `alias_path` (`'str | Path'`): The file with fixed phrases. Defaults to ``DEFAULT_ALIAS_PATH``.
- `labels_path` (`'str | Path'`): The file with sentences that a person labelled. Defaults to
  ``DEFAULT_LABELS_PATH``.
- `routing_log` (`'str | Path'`): The file with past decisions. Defaults to
  ``'logs/routing.jsonl'``.
- `feedback_log` (`'str | Path'`): The file with your corrections. Defaults to
  ``'logs/feedback.jsonl'``.
- `golden_path` (`'str | Path'`): The file with test sentences. Defaults to
  ``DEFAULT_GOLDEN_PATH``.
- `hold_out_golden` (`bool`): Whether to leave out the sentences that are kept for testing.
  Defaults to ``True``.
- `augment` (`bool`): ``augment`` adds variants (typos, polite openers, Hinglish tails) for intents with
  fewer than ``augment_target`` examples, see ``core/classifier_augment.py``. Defaults to ``False``.
- `augment_target` (`int`): ``augment`` adds variants (typos, polite openers, Hinglish tails) for intents
  with fewer than ``augment_target`` examples, see ``core/classifier_augment.py``. Defaults to
  ``6``.

**Returns**

- `list[Example]`: All training examples, golden prompts removed, exact duplicates merged (the
  most trusted source wins, so a hand label overrides a log line).

## make_examples_fn

```python
make_examples_fn(**kwargs) -> Callable[[], list[Example]]
```

A zero-argument callable for ``ClassifierService(examples_fn=...)``.

**Arguments**

- `**kwargs`: Extra keyword arguments, passed through.

**Returns**

- `Callable[[], list[Example]]`: A zero-argument callable for
  ``ClassifierService(examples_fn=...)``.

## evaluate_on_golden

```python
evaluate_on_golden(service, cases: Optional[Iterable]=None) -> dict
```

Score a ``ClassifierService`` on the golden prompts.

Reports, separately, how often it ANSWERED, and how often the answers were
right (module-level for Section 1 cases, exact intent for Section 2). A
model that declines is not counted wrong: declining hands the query to the
existing tiers, which is the designed behaviour.

**Arguments**

- `service`: The classifier to test.
- `cases` (`Optional[Iterable]`): The test sentences. Optional.

**Returns**

- `dict`: A dictionary with ``cases``, ``answered``, ``right``, ``coverage``, ``precision`` and
  ``wrong``.

## wilson_interval

```python
wilson_interval(right: int, answered: int, z: float=1.96) -> tuple[float, float]
```

95% confidence interval for ``right / answered`` (Wilson score). With ~60
answered cases it is wide, which is the point of printing it.

**Arguments**

- `right` (`int`): How many of them were right.
- `answered` (`int`): How many were answered.
- `z` (`float`): How sure the range should be; 1.96 stands for 95 percent. Defaults to ``1.96``.

**Returns**

- `tuple[float, float]`: The values, in a fixed order: ``float``, ``float``.

## gate_decision

```python
gate_decision(baseline: dict, candidate: dict) -> tuple[bool, list[str]]
```

Should *candidate* (an ``evaluate_on_golden`` result) replace *baseline*?

All of: enough cases to judge (the same set for both); coverage up by at
least ``GATE_MIN_COVERAGE_GAIN``; precision not down by more than
``GATE_MAX_PRECISION_DROP``; precision at least ``GATE_MIN_PRECISION``.
Returns ``(passed, reasons)``; reasons always explain the verdict. This is a
safety net against a worse model, not proof of a better one: the golden set
is small.

**Arguments**

- `baseline` (`dict`): The results of the classifier in use.
- `candidate` (`dict`): The results of the new classifier.

**Returns**

- `tuple[bool, list[str]]`: In this order: ``ok`` and ``reasons``.
