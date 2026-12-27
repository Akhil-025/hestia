# core/self_improve.py

[Source](../../../core/self_improve.py) · [Index](../README.md)

core/self_improve.py - Hestia learns from its own routing mistakes (rectification)

Before: "that was wrong, I meant my sleep log" was logged as a complaint and the classifier stopped trusting that
one decision, but Hestia never learned what was right: someone had to run ``main.py --label`` by hand.

Now the loop closes:

1. **Explicit corrections.** The part of the correction after "I meant" / "it should be" is routed on its own; if
   that gives a real intent different from the wrong one, the original question is saved as a training label for
   that intent (``data/classifier_labels.jsonl``, which the classifier weighs 3x) and the classifier is retrained
   in the background. An intent name said outright ("should be pluto_log_expense") is accepted as is.
2. **Learned shortcuts.** When the same question has been corrected to the same intent twice, it becomes an exact
   alias in ``data/learned_aliases.yaml``, loaded after ``config/intent_aliases.yaml``: from then on it routes
   instantly, without the model. Never for an intent that deletes data or acts outside Hestia, never over one of
   your own aliases, and "forget the shortcut for X" removes one.
3. **Implicit corrections.** A rephrase within 90 seconds that lands on a different intent marks the first answer
   as doubtful in ``logs/feedback.jsonl``, so it is not learned as correct. Doubt only: no label is written.

Everything here is local, never blocks a reply, and never raises into the caller.

## correction_text

```python
correction_text(note: str) -> str
```

The useful half of a correction: "that was wrong, I meant my sleep log" -> "my sleep log".

**Arguments**

- `note` (`str`): Note text.

**Returns**

- `str`: The useful half of a correction: "that was wrong, I meant my sleep log" -> "my sleep
  log".

## normalise

```python
normalise(text: str) -> str
```

Write a request the way the learned phrases are stored.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The cleaned value.

## _similar

```python
_similar(a: str, b: str) -> float
```

Rate how alike two requests are by the words they share.

**Arguments**

- `a` (`str`): The first text.
- `b` (`str`): The second text.

**Returns**

- `float`: The rating.

## _now

```python
_now() -> str
```

The present time in UTC, as text.

**Returns**

- `str`: The present time in UTC, as text.

## Lesson

```python
class Lesson
```

Lesson record.

## Rectifier

```python
class Rectifier
```

Learns from your corrections: a wording that you corrected goes to the right intent from then
on.

### Rectifier.__init__

```python
__init__(*, router: Optional[Callable[[str], tuple[str, float]]]=None, retrain: Optional[Callable[[], Any]]=None, on_aliases_changed: Optional[Callable[[], Any]]=None, labels_path: Path | str=DEFAULT_LABELS, learned_path: Path | str=DEFAULT_LEARNED, feedback_path: Path | str=DEFAULT_FEEDBACK, promote_after: int=PROMOTE_AFTER, min_confidence: float=0.6, clock: Callable[[], float]=time.time) -> None
```

Initialise the ``Rectifier``.

**Arguments**

- `router` (`Optional[Callable[[str], tuple[str, float]]]`): Names the module that would
  answer. Optional.
- `retrain` (`Optional[Callable[[], Any]]`): Trains the classifier anew. Optional.
- `on_aliases_changed` (`Optional[Callable[[], Any]]`): Is called when a phrase was learned or
  forgotten. Optional.
- `labels_path` (`Path | str`): The file with sentences that a person labelled. Defaults to
  ``DEFAULT_LABELS``.
- `learned_path` (`Path | str`): The file with the phrases that were learned. Defaults to
  ``DEFAULT_LEARNED``.
- `feedback_path` (`Path | str`): The file that keeps your corrections. Defaults to
  ``DEFAULT_FEEDBACK``.
- `promote_after` (`int`): After how many equal corrections a phrase is learned. Defaults to
  ``PROMOTE_AFTER``.
- `min_confidence` (`float`): How sure it must be, from 0 to 1, to count. Defaults to ``0.6``.
- `clock` (`Callable[[], float]`): Clock function returning the current time. Defaults to ``time.time``.

### Rectifier.learn

```python
learn(query: str, wrong_intent: str, note: str) -> Lesson
```

Learn from "that was wrong, I meant ..." about the previous *query* routed to *wrong_intent*.

**Arguments**

- `query` (`str`): What you said.
- `wrong_intent` (`str`): The intent that was wrong.
- `note` (`str`): Note text.

**Returns**

- `Lesson`: The ``Lesson``.

### Rectifier._count_labels

```python
_count_labels(query: str, intent: str) -> int
```

Count how often a request was already corrected to the same intent.

**Arguments**

- `query` (`str`): The user's query.
- `intent` (`str`): Intent name.

**Returns**

- `int`: The computed labels.

### Rectifier._promote

```python
_promote(query: str, intent: str) -> bool
```

Learn a corrected phrase for good, except when the intent could do harm.

**Arguments**

- `query` (`str`): The user's query.
- `intent` (`str`): Intent name.

**Returns**

- `bool`: True if that was done, otherwise False.

### Rectifier._user_alias_owner

```python
_user_alias_owner(key: str) -> Optional[str]
```

The intent your own config/intent_aliases.yaml already sends *key* to, if any (never overridden).

**Arguments**

- `key` (`str`): The phrase.

**Returns**

- `Optional[str]`: The intent your own config/intent_aliases.yaml already sends *key* to, if
  any (never overridden). None if ``Exception`` is caught.

### Rectifier.learned

```python
learned() -> dict[str, str]
```

{normalised phrase: intent} learned so far.

**Returns**

- `dict[str, str]`: What was collected, with ``str`` keys.

### Rectifier._write_learned

```python
_write_learned(data: dict[str, str]) -> None
```

Save the learned phrases by intent, without ever leaving half a file.

**Arguments**

- `data` (`dict[str, str]`): Input data.

### Rectifier.forget

```python
forget(phrase: str) -> Optional[str]
```

Remove the learned shortcut for *phrase*. Returns the intent it pointed to, or None.

**Arguments**

- `phrase` (`str`): What you said.

**Returns**

- `Optional[str]`: The intent it pointed to, or None.

### Rectifier.remove_learned

```python
remove_learned(keys: list[str]) -> int
```

Drop these learned phrases (used by the self-check). Returns how many were removed.

**Arguments**

- `keys` (`list[str]`): The phrases.

**Returns**

- `int`: How many were removed.

### Rectifier.summary

```python
summary() -> dict
```

Report what was learned, what is doubtful, and the latest corrections.

**Returns**

- `dict`: A dictionary with ``corrections``, ``shortcuts``, ``doubted`` and ``recent``.

### Rectifier.observe

```python
observe(record: dict) -> bool
```

Called with each routing record. Returns True when *record* looks like a rephrase of the previous query
that landed somewhere else, in which case the previous decision is marked doubtful.

**Arguments**

- `record` (`dict`): Returns True when *record* looks like a rephrase of the previous query that landed
  somewhere else, in which case the previous decision is marked doubtful.

**Returns**

- `bool`: True for yes, False for no.

### Rectifier._retrain_async

```python
_retrain_async() -> None
```

Train the classifier again in the background.

### Rectifier._aliases_changed

```python
_aliases_changed() -> None
```

Tell the understanding part that the learned phrases changed.

### Rectifier._append_jsonl

```python
_append_jsonl(path: Path, rec: dict) -> None
```

Add a record to a file with one JSON record per line.

**Arguments**

- `path` (`Path`): Filesystem path to work on.
- `rec` (`dict`): The entry to write.

### Rectifier._read_jsonl

```python
_read_jsonl(path: Path) -> list[dict]
```

Read a file with one JSON record per line, and skip damaged lines.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `list[dict]`: A file with one JSON record per line.
