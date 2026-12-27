# scripts/eval_golden.py

[Source](../../../scripts/eval_golden.py) · [Index](../README.md)

Evaluate tests/golden/eval_set.yaml and report:
  * overall + per-category + per-intent accuracy
  * entity accuracy (expected entities must appear in the result)
  * false-write rate on adversarial cases (a question/statement that must not write)
  * latency p50/p95 per resolution stage

    python scripts/eval_golden.py                       # deterministic layer, no Ollama (CI)
    python scripts/eval_golden.py --live                # whole set through real NLU (needs Ollama)
    python scripts/eval_golden.py --live --json out.json   # save results for calibrate_thresholds.py
    python scripts/eval_golden.py --min-accuracy 0.95 --max-false-write 0

Exit 1 when a threshold is missed (use as a pre-push gate; CI has no Ollama so it
runs the deterministic layer only).

## _pct

```python
_pct(vals, p)
```

Read a percentile from a list.

**Arguments**

- `vals`: The values.
- `p`: Which percentile, from 0 to 1.

**Returns**

- A percentile from a list.

## build_nlu

```python
build_nlu(live: bool)
```

Prepare the understanding of requests, with or without a language model.

**Arguments**

- `live` (`bool`): Whether to ask the real language model.

**Returns**

- The understanding of requests.

## run

```python
run(cases, nlu, live: bool)
```

Run every test sentence and note what came out.

**Arguments**

- `cases`: The test sentences.
- `nlu`: The part that understands requests.
- `live` (`bool`): Whether to ask the real language model.

**Returns**

- The result.

## summarise

```python
summarise(rows)
```

Sum up how many were right and how fast.

**Arguments**

- `rows`: Database rows.

**Returns**

- The text.

## main

```python
main(argv=None) -> int
```

Run the test sentences from the command line.

**Arguments**

- `argv`: Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The exit code: 0 when all went well.
