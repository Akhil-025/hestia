# scripts/calibrate_thresholds.py

[Source](../../../scripts/calibrate_thresholds.py) · [Index](../README.md)

Pick confidence thresholds from MEASURED data instead of guessing. Input is the
JSON from `eval_golden.py --live --json out.json`. For each candidate threshold
it reports accuracy of the answers above it, the share of traffic they cover,
and the false-write rate, then recommends:

  execute   lowest threshold whose accuracy >= --target-acc (default 0.97)
            and has no false writes -> run the action
  validate  below execute, still >= 0.5 of the way -> ask "did you mean ...?"
  clarify   below validate -> ask a clarifying question
  fallback  below that -> chat

    python scripts/calibrate_thresholds.py out.json --target-acc 0.97

## table

```python
table(rows)
```

Show for each limit how much would be answered and how much would be right.

**Arguments**

- `rows`: Database rows.

**Returns**

- One row for each limit.

## main

```python
main(argv=None) -> int
```

Suggest limits from past results.

**Arguments**

- `argv`: Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The exit code: 0 when all went well.
