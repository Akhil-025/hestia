# scripts/coverage_history.py

[Source](../../../scripts/coverage_history.py) · [Index](../README.md)

Coverage reporting for ``run_tests.py --coverage``.

Two jobs:

1. Turn per-file (statements, missing) numbers into a short report: the total,
   the change since the last recorded run, and the least-covered files.
2. Append each run to a small CSV (``tests/coverage_history.csv`` by default)
   so the trend is visible in ``git log`` / a spreadsheet and a drop gets
   called out the next time someone runs the suite.

Everything here is pure or takes its collaborators as arguments, so it is
tested without ``coverage`` installed (tests/test_qa_tools.py). Only
``run_with_coverage`` touches the real library, and it takes the module as a
parameter for the same reason.

What the number means: *line* coverage of ``core/``, ``modules/`` and
``main.py`` while the test suite runs. It says which lines never executed, not
whether the tests assert anything useful about the ones that did; that is what
``scripts/mutation_check.py`` is for.

## Summary

```python
class Summary
```

Summary record.

## summarise

```python
summarise(per_file: dict[str, tuple[int, int]], worst_n: int=5) -> Summary
```

``per_file`` maps path -> ``(statements, missing)``.

Files with no statements (empty ``__init__.py``) are left out of the file
count and the ranking: they can't be covered or uncovered.

**Arguments**

- `per_file` (`dict[str, tuple[int, int]]`): The tested and untested lines of each file.
- `worst_n` (`int`): How many of the least tested files to name. Defaults to ``5``.

**Returns**

- `Summary`: The text.

## read_history

```python
read_history(path: str) -> list[dict[str, str]]
```

All recorded rows, oldest first. A missing or unreadable file is empty.

**Arguments**

- `path` (`str`): Filesystem path to work on.

**Returns**

- `list[dict[str, str]]`: All recorded rows, oldest first.

## append_history

```python
append_history(path: str, summary: Summary, *, commit: str='', tests_ok: bool=True, when: Optional[datetime]=None) -> None
```

Add one row, writing the header first if the file is new.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `summary` (`Summary`): The figures of this run.
- `commit` (`str`): The commit that was tested. Defaults to ``''``.
- `tests_ok` (`bool`): Whether the tests passed. Defaults to ``True``.
- `when` (`Optional[datetime]`): When it should happen. Optional.

## previous_percent

```python
previous_percent(history: list[dict[str, str]]) -> Optional[float]
```

The share of tested code at the last run.

**Arguments**

- `history` (`list[dict[str, str]]`): Conversation or value history.

**Returns**

- `Optional[float]`: The share of tested code at the last run. None when there is nothing to
  give.

## describe_change

```python
describe_change(previous: Optional[float], now: float) -> str
```

One line comparing this run with the last recorded one.

**Arguments**

- `previous` (`Optional[float]`): The share at the last run.
- `now` (`float`): Current time (injectable for tests).

**Returns**

- `str`: The text.

## format_report

```python
format_report(summary: Summary, change: str) -> str
```

Write how much of the code is tested, and which files least.

**Arguments**

- `summary` (`Summary`): What it comes to.
- `change` (`str`): What changed since the last run, in words.

**Returns**

- `str`: The formatted report.

## git_commit

```python
git_commit(root: str) -> str
```

Short hash of HEAD, or ``""`` outside a git checkout.

**Arguments**

- `root` (`str`): Root directory to start from.

**Returns**

- `str`: Short hash of HEAD, or ``""`` outside a git checkout.

## split_cov_args

```python
split_cov_args(argv: list[str]) -> tuple[dict[str, Any], list[str]]
```

Pull this script's flags out of *argv*; everything else is for pytest.

``--coverage``            measure and report
``--no-record``           don't append to the history file
``--cov-fail-under N``    exit non-zero when coverage is below N percent

**Arguments**

- `argv` (`list[str]`): The words of the command line.

**Returns**

- `tuple[dict[str, Any], list[str]]`: In this order: ``opts`` and ``rest``.

## iter_source_files

```python
iter_source_files(root: str, sources: Iterable[str]=DEFAULT_SOURCES) -> list[str]
```

Every ``.py`` file under the measured sources, so a module no test ever
imports counts as 0% instead of silently not existing.

**Arguments**

- `root` (`str`): Root directory to start from.
- `sources` (`Iterable[str]`): The sources. Defaults to ``DEFAULT_SOURCES``.

**Returns**

- `list[str]`: Every ``.py`` file under the measured sources, so a module no test ever imports
  counts as 0% instead of silently not existing.

## collect_per_file

```python
collect_per_file(cov: Any, files: Iterable[str], root: str) -> dict[str, tuple[int, int]]
```

Count the tested lines of each file.

**Arguments**

- `cov` (`Any`): The measurement of which lines were run.
- `files` (`Iterable[str]`): The files.
- `root` (`str`): Root directory to start from.

**Returns**

- `dict[str, tuple[int, int]]`: What was collected, with ``str`` keys.

## run_with_coverage

```python
run_with_coverage(pytest_args: list[str], *, pytest_main: Callable[[list[str]], int], coverage_module: Any, root: str, history_path: str, record: bool=True, fail_under: Optional[float]=None, printer: Callable[[str], None]=print) -> int
```

Run the suite under coverage, print a report, optionally record it.

**Arguments**

- `pytest_args` (`list[str]`): What to pass on to the tests.
- `pytest_main` (`Callable[[list[str]], int]`): Runs the tests; for tests of this script.
- `coverage_module` (`Any`): The package that measures it, passed in for tests.
- `root` (`str`): Root directory to start from.
- `history_path` (`str`): The file with the earlier results.
- `record` (`bool`): The record to work on. Defaults to ``True``.
- `fail_under` (`Optional[float]`): The least share of tested lines. Optional.
- `printer` (`Callable[[str], None]`): Writes a line; for tests. Defaults to ``print``.

**Returns**

- `int`: The number.
