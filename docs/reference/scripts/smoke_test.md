# scripts/smoke_test.py

[Source](../../../scripts/smoke_test.py) · [Index](../README.md)

Pre-deploy gate: boot the real Hestia, send ten canonical
queries, and fail unless every one gets a proper reply.

    python scripts/smoke_test.py                       # boot, run, exit 0 / 1
    python scripts/smoke_test.py --config config/laptop_config.yaml
    python scripts/smoke_test.py --queries my_queries.txt     # one query per line
    python scripts/smoke_test.py --routing-only        # no handlers run at all
    python scripts/smoke_test.py --json                # machine-readable result

What it checks, per query: the reply is non-empty, is not one of Hestia's own
failure messages ("something went wrong", "my backend isn't responding", a
traceback...), and arrived within ``--max-seconds``. With ``--routing-only``
it uses ``Hestia.resolve_only`` instead, so nothing executes and nothing is
written; it then checks the query was routed to a module that accepts it.

The default queries are read-only: none logs, saves, sends or schedules
anything, so running this on your real install leaves your data alone. They
do exercise the live path (Ollama, the NLU, Hecate, a handful of modules),
which is the point: this tells you the whole thing starts and answers, not
that any one feature is right. Exit codes: 0 all passed, 1 a query failed,
2 Hestia would not start.

The pure parts (``looks_like_error``, ``evaluate``, ``run_queries``) take the
callables they need, so tests/test_qa_tools.py covers them without booting
anything. Only ``boot_hestia`` imports ``main``.

## QueryResult

```python
class QueryResult
```

Query result record.

## looks_like_error

```python
looks_like_error(reply: object) -> Optional[str]
```

Why *reply* is not an acceptable answer, or None if it is.

**Arguments**

- `reply` (`object`): The answer.

**Returns**

- `Optional[str]`: Why *reply* is not an acceptable answer, or None if it is.

## evaluate

```python
evaluate(query: str, reply: object, seconds: float, max_seconds: float) -> QueryResult
```

Judge one answer: an error, too slow, or fine.

**Arguments**

- `query` (`str`): The user's query.
- `reply` (`object`): Reply text.
- `seconds` (`float`): Duration in seconds.
- `max_seconds` (`float`): Maximum seconds.

**Returns**

- `QueryResult`: The verdict.

## run_queries

```python
run_queries(ask: Callable[[str], object], queries: Sequence[str], *, max_seconds: float=60.0, clock: Callable[[], float]=time.perf_counter) -> list[QueryResult]
```

Send each query through *ask*. An exception is a failure, never a crash.

**Arguments**

- `ask` (`Callable[[str], object]`): Send each query through *ask*.
- `queries` (`Sequence[str]`): The requests to test.
- `max_seconds` (`float`): Maximum seconds. Defaults to ``60.0``.
- `clock` (`Callable[[], float]`): Clock function returning the current time. Defaults to
  ``time.perf_counter``.

**Returns**

- `list[QueryResult]`: The entries, each a ``QueryResult``.

## routing_problem

```python
routing_problem(decision: object) -> Optional[str]
```

Why a ``resolve_only`` result is not an acceptable routing, or None.

**Arguments**

- `decision` (`object`): What the routing decided.

**Returns**

- `Optional[str]`: Why a ``resolve_only`` result is not an acceptable routing, or None.

## run_routing_only

```python
run_routing_only(resolve: Callable[[str], object], queries: Sequence[str], *, clock: Callable[[], float]=time.perf_counter) -> list[QueryResult]
```

Test only where requests go, without answering them.

**Arguments**

- `resolve` (`Callable[[str], object]`): Names the module and intent of a request.
- `queries` (`Sequence[str]`): The requests to test.
- `clock` (`Callable[[], float]`): Clock function returning the current time. Defaults to
  ``time.perf_counter``.

**Returns**

- `list[QueryResult]`: The entries, each a ``QueryResult``.

## load_queries

```python
load_queries(path: str) -> list[str]
```

One query per line; blank lines and ``#`` comments are ignored.

**Arguments**

- `path` (`str`): Filesystem path to work on.

**Returns**

- `list[str]`: One query per line; blank lines and ``#`` comments are ignored.

## format_report

```python
format_report(results: Sequence[QueryResult]) -> str
```

Write which questions were answered well.

**Arguments**

- `results` (`Sequence[QueryResult]`): The results.

**Returns**

- `str`: The formatted report.

## exit_code

```python
exit_code(results: Sequence[QueryResult]) -> int
```

The number that tells the shell whether all went well.

**Arguments**

- `results` (`Sequence[QueryResult]`): The results.

**Returns**

- `int`: The number that tells the shell whether all went well.

## boot_hestia

```python
boot_hestia(config_path: Optional[str]=None)
```

Construct the real application. Imported lazily: it is heavy, and the
rest of this module must stay importable without it.

**Arguments**

- `config_path` (`Optional[str]`): The settings file. Optional.

**Returns**

- What came out of it.

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

Start Hestia, ask her the usual questions and judge the answers.

**Arguments**

- `argv` (`Optional[list[str]]`): Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The exit code: 0 when all went well.
