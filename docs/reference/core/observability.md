# core/observability.py

[Source](../../../core/observability.py) · [Index](../README.md)

Cross-cutting observability for a single Hestia process. Four concerns,
deliberately kept in one small module because they all answer the same
question — "what did Hestia just do, and why?":

1. Request IDs
   A short id generated once per query in ``Hestia.process_text`` and
   attached to a ``contextvars.ContextVar``. Every log record emitted while
   that query is in flight carries it (see ``RequestIdFilter``), so one
   query's full trace across ``core/``, ``modules/`` and ``api.py`` can be
   grepped in one shot:  ``grep 'req=a1b2c3d4' hestia.log``.

2. Routing log
   Every intent classification + routing decision appended as one JSON
   object per line to a size-rotating file (default ``logs/routing.jsonl``).
   JSONL rather than free text because the point of keeping it is later
   analysis — confusion matrices, low-confidence review, per-intent
   accuracy — all of which want to be read by a script, not a human.

3. Decision ring buffer
   The last N routing records held in memory so a "why did you route this
   there?" query can be answered conversationally without re-reading the
   log file. Bounded, so it can never grow without limit.

4. Feedback log
   An explicit "that was wrong" record, written to its own JSONL file so a
   user correction is a labelled data point rather than a complaint that
   vanishes into the chat history.

None of this imports any Hestia module, so it's safe to import from
``core/``, ``modules/`` and ``main.py`` alike without creating a cycle.
Every public function is failure-tolerant: observability must never be the
reason a query fails, so file-write errors are logged at debug level and
swallowed.

## new_request_id

```python
new_request_id() -> str
```

Generate, set as current, and return a fresh short request id.

**Returns**

- `str`: The text.

## current_request_id

```python
current_request_id() -> str
```

Return the in-flight request id, or ``"-"`` outside any request.

**Returns**

- `str`: The in-flight request id.

## set_request_id

```python
set_request_id(rid: str) -> None
```

Adopt an externally supplied request id (e.g. an HTTP header).

**Arguments**

- `rid` (`str`): The number of the request.

## RequestIdFilter

```python
class RequestIdFilter(logging.Filter)
```

Injects ``%(request_id)s`` into every record.

A ``Filter`` rather than a custom ``Formatter`` so it composes with
whatever format string ``main._configure_logging`` uses, and so records
from third-party libraries (which never set the attribute themselves)
don't blow up formatting with a ``KeyError``.

### RequestIdFilter.filter

```python
filter(record: logging.LogRecord) -> bool
```

Put the number of the request into every log line.

**Arguments**

- `record` (`logging.LogRecord`): The record to work on.

**Returns**

- `bool`: True if that was done, otherwise False.

## _JsonlLog

```python
class _JsonlLog
```

Append-only JSONL file with size-based rotation.

Built on ``RotatingFileHandler`` rather than hand-rolled file writes so
rotation, encoding and locking come from the stdlib. The handler is
attached to a private, non-propagating logger so these records never
leak into Hestia's console output.

### _JsonlLog.__init__

```python
__init__(filename: str, logger_name: str) -> None
```

Initialise the ``_JsonlLog``.

**Arguments**

- `filename` (`str`): Name of the file.
- `logger_name` (`str`): The name of the log.

### _JsonlLog.enabled

```python
enabled() -> bool
```

Whether this log is being written.

**Returns**

- `bool`: True if this log is being written, otherwise False.

### _JsonlLog.write

```python
write(record: dict[str, Any]) -> None
```

Write one entry to the log; a failure never stops Hestia.

**Arguments**

- `record` (`dict[str, Any]`): The record to work on.

## _read_jsonl_since

```python
_read_jsonl_since(path: Path, cutoff_ts: float) -> list[dict[str, Any]]
```

Read *path* as JSONL, returning records whose ``ts`` field parses to a
timestamp at or after *cutoff_ts*.

Shared by every log-window query in this module
(`low_confidence_since`, `per_intent_accuracy`) so "how do we read a
rotating JSONL log and treat malformed lines" has exactly one answer:
skip lines that aren't valid JSON, skip records with no parseable
``ts``, and return an empty list rather than raising if the file
doesn't exist yet (a brand-new install with no traffic yet).

Reads only *path* itself, not its rotated `.1`/`.2`/`.3` backups — see
`Diagnostics.low_confidence_since`'s docstring for why that's a
documented approximation rather than a bug for realistic personal-use
volume.

**Arguments**

- `path` (`Path`): Where the file is.
- `cutoff_ts` (`float`): Only what is on the right side of this time.

**Returns**

- `list[dict[str, Any]]`: The entries, each a ``dict``.

## Diagnostics

```python
class Diagnostics
```

Single place Hestia records what it decided, and the single place the
``explain_routing`` / ``modules_status`` / ``report_mistake`` intents
read from.

``main.Hestia`` constructs exactly one of these and injects it into
``CoreModule`` (for the three diagnostic intents) and into
``api.create_app`` (for ``/health/modules``). Nothing else needs it.

### Diagnostics.__init__

```python
__init__(orchestrator: Any=None) -> None
```

Initialise the ``Diagnostics``.

**Arguments**

- `orchestrator` (`Any`): The Hestia orchestrator. Optional.

### Diagnostics.bind_orchestrator

```python
bind_orchestrator(orchestrator: Any) -> None
```

Attach the orchestrator after construction.

Needed because ``Diagnostics`` is created before the orchestrator
exists (the routing log has to be ready for the very first query),
while ``modules_status`` needs the orchestrator to enumerate
modules.

**Arguments**

- `orchestrator` (`Any`): The Hestia orchestrator.

### Diagnostics.record_classification

```python
record_classification(*, query: str, intent: str, confidence: float, module: str, reason: str='', latency_ms: float=0.0, source: str='nlu', checked: Optional[list]=None) -> dict[str, Any]
```

Log one classification+routing decision and return the record.

Called once per query from ``Hestia.process_text``. ``source``
distinguishes a real LLM classification from a cache hit, an alias
match, or a dry run, so analysis scripts can exclude the cheap
paths when measuring the model itself.

**Arguments**

- `query` (`str`): The user's query.
- `intent` (`str`): Intent name.
- `confidence` (`float`): How sure the decision was, from 0 to 1.
- `module` (`str`): The module to work with.
- `reason` (`str`): Why. Defaults to ``''``.
- `latency_ms` (`float`): How long it took, in milliseconds. Defaults to ``0.0``.
- `source` (`str`): Where the data came from. Defaults to ``'nlu'``.
- `checked` (`Optional[list]`): What was looked at before the decision. Optional.

**Returns**

- `dict[str, Any]`: A dictionary with ``ts``, ``request_id``, ``query``, ``intent``,
  ``confidence``, ``module``, ``script``, ``reason``, ``latency_ms`` and ``source``.

### Diagnostics.attach_rectifier

```python
attach_rectifier(rectifier) -> None
```

Connect the part that learns from corrections, so that it shows in the report.

**Arguments**

- `rectifier`: Corrects what was understood, from your corrections.

### Diagnostics.last_decision

```python
last_decision() -> Optional[dict[str, Any]]
```

Most recent routing record, or None if nothing routed yet.

**Returns**

- `Optional[dict[str, Any]]`: Most recent routing record, or None if nothing routed yet.

### Diagnostics.recent_decisions

```python
recent_decisions(limit: int=10) -> list[dict[str, Any]]
```

Up to *limit* most recent routing records, newest last.

**Arguments**

- `limit` (`int`): How many to give. Defaults to ``10``.

**Returns**

- `list[dict[str, Any]]`: Up to *limit* most recent routing records, newest last.

### Diagnostics.explain_last

```python
explain_last() -> str
```

Human-readable explanation of the previous routing decision.

Deliberately returns prose rather than a dict: this is what the
``explain_routing`` intent speaks back, and it's read aloud in
voice mode as often as it's read on screen.

**Returns**

- `str`: The text.

### Diagnostics.audit_last

```python
audit_last() -> str
```

The ordered list of everything Hecate examined before the previous
answer ("what did you check before answering that?").

Where ``explain_last`` says *where* a query went and the one-line
reason, this lists each check in the order it ran, including the ones
that did not decide anything — that is the part you want when a
routing looks wrong ("did it even consider my documents?").

**Returns**

- `str`: The ordered list of everything Hecate examined before the previous answer ("what
  did you check before answering that?").

### Diagnostics.record_feedback

```python
record_feedback(note: str='') -> str
```

Log an explicit user correction against the previous decision.

Returns the confirmation string the ``report_mistake`` intent
speaks back.

**Arguments**

- `note` (`str`): Note text. Defaults to ``''``.

**Returns**

- `str`: The confirmation string the ``report_mistake`` intent speaks back.

### Diagnostics.feedback_count

```python
feedback_count() -> int
```

Number of feedback records on disk (0 if the log is unwritable).

**Returns**

- `int`: Number of feedback records on disk (0 if the log is unwritable).

### Diagnostics.low_confidence_since

```python
low_confidence_since(hours: float=24.0, threshold: float=0.6) -> list[dict[str, Any]]
```

Routing records from the last *hours* with confidence below
*threshold*, read straight from ``logs/routing.jsonl``.

Reads the log file rather than the in-memory ring buffer
deliberately: the ring only holds the last 50 decisions
(_RING_SIZE), nowhere near a full day's traffic, and this is
explicitly a "yesterday" report. Reads only the CURRENT log file,
not its rotated backups — a day's worth of classifications is
smaller than one rotation (5 MB) for any realistic personal-use
volume, so this is a documented approximation, not a bug: if the
file happens to have rotated mid-window, the oldest part of the
window is silently missed rather than the call failing.

**Arguments**

- `hours` (`float`): How many hours to look back. Defaults to ``24.0``.
- `threshold` (`float`): Below which certainty a decision counts as unsure. Defaults to
  ``0.6``.

**Returns**

- `list[dict[str, Any]]`: Routing records from the last *hours* with confidence below
  *threshold*, read straight from ``logs/routing.jsonl``.

### Diagnostics.write_review_queue

```python
write_review_queue(hours: float=24.0, threshold: float=0.6) -> int
```

Append yesterday's low-confidence classifications to
``logs/review_queue.jsonl`` for manual labelling, deduplicated
against what's already queued by request id.

Called once a day by ``core.heartbeat.HestiaHeartbeat``
rather than exposing this only as something you'd have to
remember to run — "surfaces them for you to manually label" only
works if surfacing doesn't depend on remembering to ask. Returns
the number of NEW entries appended (0 is not an error — it means
classification was confident all day, which is the goal, not a
failure of this method).

**Arguments**

- `hours` (`float`): Duration in hours. Defaults to ``24.0``.
- `threshold` (`float`): Threshold to compare against. Defaults to ``0.6``.

**Returns**

- `int`: The number of NEW entries appended.

### Diagnostics.review_queue_summary

```python
review_queue_summary() -> str
```

Prose summary of the review queue, for the heartbeat's log line
and for a future "review my low-confidence queue" intent to speak.

**Returns**

- `str`: Prose summary of the review queue, for the heartbeat's log line and for a future
  "review my low-confidence queue" intent to speak.

### Diagnostics.per_intent_accuracy

```python
per_intent_accuracy(days: float=7.0, min_samples: int=_MIN_SAMPLES_FOR_ACCURACY) -> dict[str, dict[str, Any]]
```

Per-intent accuracy estimate over the last *days*, derived from
two logs that already exist for other reasons: `routing.jsonl`
supplies how many times each intent was classified at all, and
`feedback.jsonl` supplies how many of those were explicitly
flagged wrong via the `report_mistake` intent — an
explicit correction, not a guess at silent dissatisfaction.

This is an ESTIMATE, not ground truth, and the name says so:
accuracy_estimate = 1 - (flagged_wrong / total). It only reflects
mistakes the user bothered to report, so it's a lower bound on
the true error rate, not a measurement of it — a wrong
classification the user never mentioned counts as correct here.
Intents with fewer than *min_samples* total classifications in
the window are excluded entirely rather than reported with a
misleadingly precise-looking 0% or 100%, since a single
classification's outcome is not a rate.

Reads ONLY the current routing/feedback log files, same documented
approximation as `low_confidence_since` — see that method's
docstring for why.

**Arguments**

- `days` (`float`): Number of days. Defaults to ``7.0``.
- `min_samples` (`int`): Minimum samples. Defaults to ``_MIN_SAMPLES_FOR_ACCURACY``.

**Returns**

- `dict[str, dict[str, Any]]`: What was collected, with ``str`` keys.

### Diagnostics.worst_performing_intents

```python
worst_performing_intents(days: float=7.0, min_samples: int=_MIN_SAMPLES_FOR_ACCURACY, top_n: int=5) -> list[tuple[str, dict[str, Any]]]
```

The *top_n* lowest-accuracy intents over the window, worst first.

Ties broken by sample count descending — a 70% estimate from 20
samples is a more useful thing to look at than a 70% estimate
from 3, even though the estimate itself is identical.

**Arguments**

- `days` (`float`): Number of days. Defaults to ``7.0``.
- `min_samples` (`int`): Minimum samples. Defaults to ``_MIN_SAMPLES_FOR_ACCURACY``.
- `top_n` (`int`): How many to give. Defaults to ``5``.

**Returns**

- `list[tuple[str, dict[str, Any]]]`: The *top_n* lowest-accuracy intents over the window,
  worst first.

### Diagnostics.weekly_accuracy_summary

```python
weekly_accuracy_summary(days: float=7.0) -> str
```

Prose report for the heartbeat's weekly job and its log line —
the worst-performing intents in the window, or an honest "not
enough data" / "nothing flagged" when there's nothing to show.

**Arguments**

- `days` (`float`): Number of days. Defaults to ``7.0``.

**Returns**

- `str`: The text.

### Diagnostics.module_status

```python
module_status() -> dict[str, dict[str, Any]]
```

One place reporting every registered module's health.

Several modules already expose ``available()`` / ``ready()``
individually (Athena's RAG index, Iris's embedder, Pluto's market
feed); this asks each registered module for whichever it has and
normalises the answer, so a caller doesn't need to know which
module named the method what.

``state`` is one of:
  ``ready``     — the module says it's usable right now
  ``degraded``  — the module is registered but reports not ready
  ``running``   — it is loaded; it has no health check of its own
  ``unknown``   — the registry names it but it isn't there
  ``error``     — asking it raised

**Returns**

- `dict[str, dict[str, Any]]`: One place reporting every registered module's health.

### Diagnostics.status_summary

```python
status_summary() -> str
```

Prose version of ``module_status`` for the spoken/chat reply.

**Returns**

- `str`: Prose version of ``module_status`` for the spoken/chat reply.

## Timer

```python
class Timer
```

Context manager yielding elapsed milliseconds.

    with Timer() as t:
        ...
    t.ms  # float

Uses ``perf_counter`` (monotonic) so a system clock adjustment can't
produce a negative latency in the routing log.

### Timer.__init__

```python
__init__() -> None
```

Initialise the ``Timer``.

### Timer.__enter__

```python
__enter__() -> 'Timer'
```

Enter the context.

**Returns**

- `'Timer'`: The context object.

### Timer.__exit__

```python
__exit__(*exc: Any) -> None
```

Leave the context, cleaning up.

**Arguments**

- `*exc` (`Any`): The error that ended the block, if any; not used.

## StageTimings

```python
class StageTimings
```

Thread-safe rolling per-stage latency samples with p50/p95 summaries.

### StageTimings.__init__

```python
__init__(max_samples: int=500) -> None
```

Initialise the ``StageTimings``.

**Arguments**

- `max_samples` (`int`): Maximum samples. Defaults to ``500``.

### StageTimings.record

```python
record(stage: str, ms: float) -> None
```

Note how long a step took.

**Arguments**

- `stage` (`str`): The step, such as ``understand``.
- `ms` (`float`): How long it took, in milliseconds.

### StageTimings._pct

```python
_pct(sorted_vals: list[float], p: float) -> float
```

Read a percentile from sorted times.

**Arguments**

- `sorted_vals` (`list[float]`): The values, the smallest first.
- `p` (`float`): Which percentile, from 0 to 100.

**Returns**

- `float`: A percentile from sorted times.

### StageTimings.summary

```python
summary() -> dict[str, dict[str, float]]
```

Report how long each stage takes and whether it stays within its budget.

**Returns**

- `dict[str, dict[str, float]]`: What was collected, with ``str`` keys.

### StageTimings.format

```python
format() -> str
```

Write the times of all steps as a table.

**Returns**

- `str`: The formatted text.

### StageTimings.reset

```python
reset() -> None
```

Forget all measured times.
