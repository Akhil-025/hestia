# scripts/voice_latency.py

[Source](../../../scripts/voice_latency.py) · [Index](../README.md)

Latency measurement with a regression budget for the voice round trip
speech-to-text, NLU, dispatch and text-to-speech.

    python scripts/voice_latency.py                    # measure and compare with the budget
    python scripts/voice_latency.py --runs 20
    python scripts/voice_latency.py --wav sample.wav   # also time STT on a real recording
    python scripts/voice_latency.py --update-baseline  # record this machine's numbers

Two limits are checked per stage, on the 95th percentile (the slow turn you
actually notice, not the average):

* the **hard budget** in ``config/latency_budget.json`` (milliseconds, written
  with starting values on first run: edit them to what you consider acceptable);
* the **baseline** in ``data/latency_baseline.json``, the numbers recorded the
  last time you ran ``--update-baseline``, allowed to grow by ``--tolerance``
  (default 25%) before it counts as a regression.

Exit codes: 0 within both limits, 1 over a limit, 2 could not measure.

Honest scope: this measures the stages that can be driven without a person
speaking. STT is only timed when you give it a WAV file; without one the stage
is reported as skipped, never as passing. A measurement of an idle machine
says nothing about the same turn while a model is loading, so run it the way
you use Hestia. The in-process overhead of Hestia's own code (everything that
is not a model) is checked on every test run by tests/test_voice_latency.py.

The statistics and comparison are pure and tested without any model.

## percentile

```python
percentile(values: Sequence[float], pct: float) -> float
```

Linear-interpolated percentile; 0.0 for no data.

**Arguments**

- `values` (`Sequence[float]`): The values.
- `pct` (`float`): Which percentile, from 0 to 100.

**Returns**

- `float`: The number.

## StageStats

```python
class StageStats
```

Stage stats record.

### StageStats.p50

```python
p50() -> float
```

The usual time.

**Returns**

- `float`: The usual time.

### StageStats.p95

```python
p95() -> float
```

The time that 95 of 100 runs stay below.

**Returns**

- `float`: The time that 95 of 100 runs stay below.

## time_stage

```python
time_stage(fn: Callable[[], object], runs: int, *, clock: Callable[[], float]=time.perf_counter) -> list[float]
```

Milliseconds for each of *runs* calls to *fn*. One warm-up call is made
first and discarded: the first call after a model loads is a different
measurement from the ones you care about.

**Arguments**

- `fn` (`Callable[[], object]`): The function to measure.
- `runs` (`int`): How often to repeat it.
- `clock` (`Callable[[], float]`): Clock function returning the current time. Defaults to
  ``time.perf_counter``.

**Returns**

- `list[float]`: Milliseconds for each of *runs* calls to *fn*.

## load_json_numbers

```python
load_json_numbers(path: Path, defaults: Optional[dict]=None) -> dict[str, float]
```

A ``{name: number}`` file. Missing, unreadable or malformed => defaults;
individual non-numeric or non-positive entries fall back to the default.

**Arguments**

- `path` (`Path`): Filesystem path to work on.
- `defaults` (`Optional[dict]`): The values to use when the file has none. Optional.

**Returns**

- `dict[str, float]`: A ``{name: number}`` file.

## write_json

```python
write_json(path: Path, data: dict) -> None
```

Save JSON without ever leaving half a file.

**Arguments**

- `path` (`Path`): Filesystem path to work on.
- `data` (`dict`): Input data.

## Verdict

```python
class Verdict
```

Verdict record.

## judge

```python
judge(stats: StageStats, budget: dict[str, float], baseline: dict[str, float], tolerance: float=DEFAULT_TOLERANCE) -> Verdict
```

Judge one stage against its budget and the last good run.

**Arguments**

- `stats` (`StageStats`): The measured times.
- `budget` (`dict[str, float]`): The time allowed for each stage.
- `baseline` (`dict[str, float]`): The times of the last good run.
- `tolerance` (`float`): How much slower than the last good run is allowed, as a share. Defaults
  to ``DEFAULT_TOLERANCE``.

**Returns**

- `Verdict`: The verdict.

## format_report

```python
format_report(stats: Sequence[StageStats], verdicts: Sequence[Verdict]) -> str
```

Write how long each step took.

**Arguments**

- `stats` (`Sequence[StageStats]`): The measured times.
- `verdicts` (`Sequence[Verdict]`): The results for each stage.

**Returns**

- `str`: The formatted report.

## exit_code

```python
exit_code(verdicts: Sequence[Verdict]) -> int
```

The number that tells the shell whether all stages were fast enough.

**Arguments**

- `verdicts` (`Sequence[Verdict]`): The results for each stage.

**Returns**

- `int`: The number that tells the shell whether all stages were fast enough.

## read_wav

```python
read_wav(path: str)
```

16-bit mono PCM WAV -> float32 numpy array in [-1, 1], plus its rate.

**Arguments**

- `path` (`str`): Filesystem path to work on.

**Returns**

- In this order: ``audio`` and ``rate``.

**Raises**

- `ValueError`: If ``w.getsampwidth() != 2``.

## measure_stages

```python
measure_stages(hestia, prompts: Sequence[str], runs: int, wav: Optional[str]=None) -> tuple[list[StageStats], list[float]]
```

Time each stage on a booted Hestia; also each whole text turn.

**Arguments**

- `hestia`: The running assistant.
- `prompts` (`Sequence[str]`): The sentences to test with.
- `runs` (`int`): How often to repeat it.
- `wav` (`Optional[str]`): The sound as a WAV file. Optional.

**Returns**

- `tuple[list[StageStats], list[float]]`: The computed stages.

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

Measure how long a spoken request takes, from the command line.

**Arguments**

- `argv` (`Optional[list[str]]`): Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: What was measured.
