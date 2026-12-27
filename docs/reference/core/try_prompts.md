# core/try_prompts.py

[Source](../../../core/try_prompts.py) · [Index](../README.md)

Asks Hestia every request in a file and writes the answers to a log: ``python main.py --try prompts.txt``.

Piping a file into the terminal works too, but PowerShell then writes the log in its own encoding, breaks long lines and
mixes in error text, and a run that is stopped has to start from the beginning. Here each answer is written as soon as
it is there, with the time it took, who answered and any error; a stopped run goes on where it was.

## _Collect

```python
class _Collect(logging.Handler)
```

Keeps warnings and errors while one request runs.

### _Collect.__init__

```python
__init__() -> None
```

Start empty.

### _Collect.emit

```python
emit(record: logging.LogRecord) -> None
```

Keep one record, with the last line of its traceback.

**Arguments**

- `record` (`logging.LogRecord`): The line of the log.

## prompts

```python
prompts(path: Path) -> list[str]
```

The requests in a file, one a line. Empty lines and lines starting with # are left out.

**Arguments**

- `path` (`Path`): The file.

**Returns**

- `list[str]`: The requests.

## already

```python
already(log: Path, wanted: list[str]) -> int
```

How many requests from the start of the list the log holds, in the same order.

**Arguments**

- `log` (`Path`): The file with the results.
- `wanted` (`list[str]`): The requests.

**Returns**

- `int`: How many to skip; 0 when the log belongs to another list.

## run

```python
run(hestia: Any, source: Path, log: Path, again: bool=False, say: Callable[[str], Any]=print, clock: Callable[[], float]=time.perf_counter) -> dict
```

Ask every request and write the log.

**Arguments**

- `hestia` (`Any`): The assistant; ``process_text`` answers a request.
- `source` (`Path`): The requests.
- `log` (`Path`): The file with the results.
- `again` (`bool`): Start from the beginning even if the log holds a part. Defaults to ``False``.
- `say` (`Callable[[str], Any]`): Shows the progress. Defaults to ``print``.
- `clock` (`Callable[[], float]`): Seconds; for tests.

**Returns**

- `dict`: ``asked``, ``skipped``, ``errors``, ``slow`` and ``stopped``.
