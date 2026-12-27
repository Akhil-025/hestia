# run_tests.py

[Source](../../run_tests.py) · [Index](README.md)

Runs Hestia's full test suite (everything under tests/) — a drop-in
stand-in for `python -m pytest` that also guarantees the repo root is on
sys.path, so `import modules.x` / `import core.x` resolve correctly no
matter what directory you happen to invoke this from.

Usage:
    python run_tests.py                    # run everything
    python run_tests.py -v                 # verbose
    python run_tests.py -x                 # stop at first failure
    python run_tests.py tests/test_hermes.py         # just one file
    python run_tests.py -k "confirm or cancel"       # pytest -k expression
    python run_tests.py --lf                # only rerun last failures
    python run_tests.py --coverage          # also report line coverage and compare
                                            # with the last recorded run
    python run_tests.py --cov-fail-under 70 # ...and fail below 70%
    python run_tests.py --coverage --no-record   # report without logging this run
    python run_tests.py --no-log            # don't save the output to logs/

Every run's output is saved to logs/test_run_<timestamp>.log (and copied to
logs/latest_test_run.log).

Any arguments you pass are forwarded straight to pytest, so every normal
pytest flag/expression works exactly as it would with `pytest ...` — this
just removes the need to remember to `cd` into the repo root or use
`python -m` for imports to resolve. The three coverage flags above are the
exception: they're handled here and need `pip install coverage`.
Each --coverage run is appended to tests/coverage_history.csv; commit that file
to keep the trend. See scripts/coverage_history.py.

## _run_logged

```python
_run_logged() -> int
```

Re-run this script as a child process and save its output to
logs/test_run_<timestamp>.log (also copied to logs/latest_test_run.log).

A child process is used because pytest writes below Python's sys.stdout
(file-descriptor capture), so replacing sys.stdout in-process captures nothing.

**Returns**

- `int`: The exit code: 0 when all went well.

## main

```python
main() -> int
```

`python -m pytest` gets the repo root on sys.path for free (that's what `-m` does); running this
file directly needs it done by hand, or `modules.pluto...`/`core.stt` imports inside the test
files would fail depending on CWD.

**Returns**

- `int`: The exit code: 0 when all went well.
