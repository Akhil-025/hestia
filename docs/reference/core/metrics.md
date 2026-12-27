# core/metrics.py

[Source](../../../core/metrics.py) · [Index](../README.md)

core/metrics.py  (step 12: per-module error and latency counters)

In-memory counters for every module call the orchestrator makes: calls, errors, circuit-breaker skips ("rejected") and
latency (mean, p50, p95, max) per module and per module.intent. Nothing is written to disk and nothing leaves the process;
the heartbeat logs one summary line an hour (``HestiaHeartbeat._maybe_log_metrics``) and ``core.status`` shows the same
numbers as its "performance" row.

Design rules (each is tested in tests/test_metrics.py):

* Recording can never raise, and never poisons the numbers: a NaN, negative or non-numeric latency still counts the call
  but adds no latency sample; an odd module or intent name is tolerated.
* Memory is bounded: a fixed window of recent samples per module feeds the percentiles, and the per-intent table stops
  growing at ``MAX_INTENT_KEYS`` (later intents are folded into ``<module>.<other>``). Module totals stay exact.
* Thread-safe: one lock around every update and read.

How it is wired: ``instrument_orchestrator_class(HestiaOrchestrator)`` (called at the bottom of
modules/hestia/orchestrator.py) wraps ``_dispatch_primary``. A call is an error if it raised, or if the module's circuit
breaker counted a new failure during it; a call skipped because that breaker was already open counts as rejected.

## _clean_name

```python
_clean_name(value: Any) -> str
```

Shorten a name so that it fits in the statistics.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `str`: The cleaned name.

## _clean_ms

```python
_clean_ms(value: Any) -> Optional[float]
```

Read a duration, and refuse nonsense such as a negative one.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `Optional[float]`: The cleaned ms.

## _percentile

```python
_percentile(sorted_values: list, q: float) -> float
```

Nearest-rank percentile of an already sorted list (0 for an empty one).

**Arguments**

- `sorted_values` (`list`): The values, the smallest first.
- `q` (`float`): The search query.

**Returns**

- `float`: The number.

## _Stat

```python
class _Stat
```

Running figures for one intent: calls, errors, and times.

### _Stat.__init__

```python
__init__(max_samples: int) -> None
```

Initialise the ``_Stat``.

**Arguments**

- `max_samples` (`int`): Maximum samples.

### _Stat.add

```python
add(ok: bool, ms: Optional[float], intent: str, now: float) -> None
```

Count one answer, with its time and whether it failed.

**Arguments**

- `ok` (`bool`): Whether it went well.
- `ms` (`Optional[float]`): How long it took, in milliseconds.
- `intent` (`str`): Intent name.
- `now` (`float`): Current time (injectable for tests).

### _Stat.view

```python
view() -> dict
```

The figures for one module or intent.

**Returns**

- `dict`: A dictionary with ``calls``, ``errors``, ``rejected``, ``error_rate``,
  ``mean_ms``, ``p50_ms``, ``p95_ms``, ``max_ms``, ``last_error_intent`` and
  ``last_error_at``.

## ModuleMetrics

```python
class ModuleMetrics
```

Module metrics.

### ModuleMetrics.__init__

```python
__init__(max_samples: int=DEFAULT_SAMPLES, clock: Callable[[], float]=time.time) -> None
```

Initialise the ``ModuleMetrics``.

**Arguments**

- `max_samples` (`int`): Maximum samples. Defaults to ``DEFAULT_SAMPLES``.
- `clock` (`Callable[[], float]`): Clock function returning the current time. Defaults to ``time.time``.

### ModuleMetrics.configure_alerts

```python
configure_alerts(notify: Optional[Callable[[str], Any]], threshold: int=3, window_seconds: float=600.0, cooldown_seconds: float=3600.0) -> None
```

Call *notify(text)* when one module fails *threshold* times within *window_seconds*, at most once per
*cooldown_seconds* per module. ``notify=None`` turns alerts off. The callback runs outside the lock and
its exceptions are logged and swallowed.

**Arguments**

- `notify` (`Optional[Callable[[str], Any]]`): Gets the messages.
- `threshold` (`int`): How many failures lead to a message. Defaults to ``3``.
- `window_seconds` (`float`): In how many seconds the failures are counted. Defaults to
  ``600.0``.
- `cooldown_seconds` (`float`): How many seconds to wait before the next try or message.
  Defaults to ``3600.0``.

### ModuleMetrics._error_burst

```python
_error_burst(module: str, intent: str, now: float) -> Optional[str]
```

Under the lock: note one failure and return the alert text if this one completes a burst.

**Arguments**

- `module` (`str`): The module to work with.
- `intent` (`str`): Intent name.
- `now` (`float`): Current time (injectable for tests).

**Returns**

- `Optional[str]`: The text. None when there is nothing to give.

### ModuleMetrics._intent_key

```python
_intent_key(module: str, intent: str) -> str
```

Name an intent in the statistics; beyond a limit all others share one name.

**Arguments**

- `module` (`str`): The module to work with.
- `intent` (`str`): Intent name.

**Returns**

- `str`: An intent in the statistics.

### ModuleMetrics.record

```python
record(module: Any, intent: Any, ok: bool, ms: Any) -> None
```

One finished module call. Never raises.

**Arguments**

- `module` (`Any`): The module to work with.
- `intent` (`Any`): Intent name.
- `ok` (`bool`): Whether it went well.
- `ms` (`Any`): How long it took, in milliseconds.

### ModuleMetrics.record_rejected

```python
record_rejected(module: Any, intent: Any=None) -> None
```

A call that was not made because the module's circuit breaker was open. Never raises.

**Arguments**

- `module` (`Any`): The module to work with.
- `intent` (`Any`): Intent name. Optional.

### ModuleMetrics.reset

```python
reset() -> None
```

Set all figures back to zero.

### ModuleMetrics.snapshot

```python
snapshot() -> dict
```

A deep copy of every counter: {"modules": {...}, "intents": {...}, "total_calls", "total_errors", ...}.

**Returns**

- `dict`: A dictionary with ``since``, ``modules``, ``intents``, ``total_calls``,
  ``total_errors`` and ``total_rejected``.

### ModuleMetrics.slowest

```python
slowest(n: int=5, min_calls: int=3) -> list[tuple[str, dict]]
```

The module.intent rows with the highest p95 latency, ignoring rows with too few calls to judge.

**Arguments**

- `n` (`int`): How many items to return. Defaults to ``5``.
- `min_calls` (`int`): Minimum calls. Defaults to ``3``.

**Returns**

- `list[tuple[str, dict]]`: The module.intent rows with the highest p95 latency, ignoring
  rows with too few calls to judge.

### ModuleMetrics.most_errors

```python
most_errors(n: int=5) -> list[tuple[str, dict]]
```

List the intents that fail most often.

**Arguments**

- `n` (`int`): How many items to return. Defaults to ``5``.

**Returns**

- `list[tuple[str, dict]]`: The intents that fail most often.

### ModuleMetrics.problems

```python
problems() -> list[str]
```

Plain sentences about modules that fail often, are slow, or keep being skipped by their breaker.

**Returns**

- `list[str]`: Plain sentences about modules that fail often, are slow, or keep being
  skipped by their breaker.

### ModuleMetrics.summary

```python
summary() -> str
```

Say in a sentence how many calls there were, how fast and with how many errors.

**Returns**

- `str`: The finished text.

### ModuleMetrics.persist

```python
persist(directory: Path, now: Optional[datetime]=None, keep_days: int=30) -> Optional[Path]
```

Append one line (the per-module counters) to <directory>/metrics-YYYY-MM-DD.jsonl and delete day files older
than *keep_days*. The counters are cumulative since start-up. Never raises; returns the file written, or None.

**Arguments**

- `directory` (`Path`): Directory to work in.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.
- `keep_days` (`int`): How many days to keep. Defaults to ``30``.

**Returns**

- `Optional[Path]`: The file written, or None. None if ``not snap['total_calls'] and (not
  snap['total_rejected'])`` or ``Exception`` is caught.

## load_history

```python
load_history(directory: Path, days: int=7, now: Optional[datetime]=None) -> dict[str, dict]
```

Per day, the most complete line written that day (counters restart with the process, so the line with the
most calls is the best summary of the day). {"YYYY-MM-DD": line}.

**Arguments**

- `directory` (`Path`): Directory to work in.
- `days` (`int`): Number of days. Defaults to ``7``.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict[str, dict]`: What was collected, with ``str`` keys.

## history_report

```python
history_report(directory: Path, days: int=7, now: Optional[datetime]=None) -> str
```

Show the saved daily figures as a table.

**Arguments**

- `directory` (`Path`): Directory to work in.
- `days` (`int`): Number of days. Defaults to ``7``.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `str`: The saved daily figures as a table.

## main

```python
main(argv: Optional[list]=None) -> int
```

Show the present or saved figures from the command line.

**Arguments**

- `argv` (`Optional[list]`): Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The present or saved figures from the command line.

## _breaker_row

```python
_breaker_row(orch: Any, module: str) -> dict
```

Read a module's circuit breaker figures.

**Arguments**

- `orch` (`Any`): The Hestia orchestrator.
- `module` (`str`): The module to work with.

**Returns**

- `dict`: A module's circuit breaker figures.

## _is_open

```python
_is_open(row: dict) -> bool
```

Return whether open.

**Arguments**

- `row` (`dict`): Database row.

**Returns**

- `bool`: True if open, otherwise False.

## _failures

```python
_failures(row: dict) -> Optional[int]
```

Read how often a module's breaker has counted a failure.

**Arguments**

- `row` (`dict`): Database row.

**Returns**

- `Optional[int]`: How often a module's breaker has counted a failure.

## instrument_orchestrator_class

```python
instrument_orchestrator_class(cls: type) -> type
```

Wrap ``cls._dispatch_primary`` so every module call is counted. Idempotent; leaves the class alone if the
method is missing. The wrapper never changes what the dispatch returns or raises.

**Returns**

- `type`: The same class.
