# scripts/classifier_bench.py

[Source](../../../scripts/classifier_bench.py) · [Index](../README.md)

scripts/classifier_bench.py - measure the intent classifier backends.

Trains each backend in memory (it never touches your live model files), scores
it on the held-out golden prompts (``hestia_test_prompts.md``, removed from
every training set), and prints one comparable row per run.

  coverage   share of golden prompts it ANSWERED; the rest it declines and the
             normal routing tiers handle them.
  precision  of the ones it answered, how many were right (with a 95% interval).

    python scripts/classifier_bench.py                          # tfidf, the baseline
    python scripts/classifier_bench.py --save-baseline          # record it in data/classifier_baseline.json
    python scripts/classifier_bench.py --backends tfidf,embedding,ensemble --augment both --show-wrong

The embedding and ensemble backends need ``sentence-transformers`` and the
all-MiniLM-L6-v2 model (the one the rest of Hestia already uses). The golden
set is small (~100 cases): differences of a few cases are noise, so read the
interval, not just the point value.

## run_one

```python
run_one(backend: str, augment: bool, *, embedder=None, embedding_model: Optional[str]=None, device: str='cpu', cases=None, examples=None) -> dict
```

Train *backend* in a temp dir and score it on the golden prompts.

**Arguments**

- `backend` (`str`): The kind of classifier, such as ``tfidf`` or ``embedding``.
- `augment` (`bool`): Whether to train with made-up variants too.
- `embedder`: Turns text into numbers that carry its meaning; loaded when left out.
- `embedding_model` (`Optional[str]`): The model that turns text into numbers. Optional.
- `device` (`str`): The device that calculates: ``cpu``, ``cuda`` or ``auto``. Defaults to
  ``'cpu'``.
- `cases`: The test sentences. Optional.
- `examples`: Example sentences with the right intent. Optional.

**Returns**

- `dict`: A dictionary with ``backend``, ``augment``, ``examples``, ``classes``,
  ``train_seconds``, ``thresholds``, ``cases``, ``answered``, ``right``, ``coverage``,
  ``precision``, ``precision_ci``, ``calibration`` and ``wrong``.

## format_row

```python
format_row(r: dict) -> str
```

Write one result as a line of the table.

**Arguments**

- `r` (`dict`): The row of the table.

**Returns**

- `str`: The formatted row.

## run_bench

```python
run_bench(backends: list[str], augment_modes: list[bool], *, embedder=None, embedding_model: Optional[str]=None, device: str='cpu', out: Callable[[str], None]=print) -> list[dict]
```

Train and test several kinds of classifier.

**Arguments**

- `backends` (`list[str]`): The kinds of classifier to compare.
- `augment_modes` (`list[bool]`): Whether to train with made-up variants, without them, or both.
- `embedder`: Turns text into numbers that carry its meaning; loaded when left out.
- `embedding_model` (`Optional[str]`): The model that turns text into numbers. Optional.
- `device` (`str`): The device that calculates: ``cpu``, ``cuda`` or ``auto``. Defaults to
  ``'cpu'``.
- `out` (`Callable[[str], None]`): Where to write the output. Defaults to ``print``.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

## save_baseline

```python
save_baseline(row: dict, path: Path=BASELINE_PATH) -> None
```

Save a result, to compare later ones with.

**Arguments**

- `row` (`dict`): Database row.
- `path` (`Path`): Filesystem path to work on. Defaults to ``BASELINE_PATH``.

## main

```python
main(argv: Optional[list[str]]=None, out: Callable[[str], None]=print, embedder=None, baseline_path: Path=BASELINE_PATH) -> int
```

Compare the kinds of classifier from the command line.

**Arguments**

- `argv` (`Optional[list[str]]`): Command-line arguments (defaults to ``sys.argv``).
- `out` (`Callable[[str], None]`): Where to write the output. Defaults to ``print``.
- `embedder`: Turns text into numbers that carry its meaning; loaded when left out.
- `baseline_path` (`Path`): The file with the saved result. Defaults to ``BASELINE_PATH``.

**Returns**

- `int`: The comparison.
