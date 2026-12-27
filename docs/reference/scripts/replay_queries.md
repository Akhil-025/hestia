# scripts/replay_queries.py

[Source](../../../scripts/replay_queries.py) · [Index](../README.md)

Replay real (anonymised) past queries against the NLU to catch classification
regressions when the prompt or model changes.

    # 1. Build a corpus from your own routing log (anonymised on the way out):
    python scripts/replay_queries.py extract --log logs/routing.jsonl \
        --out data/nlu_replay_corpus.jsonl --name Rohan --name Priya

    # 2. Before editing config/nlu_prompt.txt, record how it does today:
    python scripts/replay_queries.py run --save data/nlu_replay_before.json

    # 3. After editing it, replay and compare with that run:
    python scripts/replay_queries.py run --against data/nlu_replay_before.json

    python scripts/replay_queries.py anonymise "mail priya@example.com 9876543210"   # preview

Corpus: one JSON object per line, ``{"query": ..., "expected": "<intent>",
"verified": false}``. Rows made by ``extract`` copy the intent the NLU chose at
the time and are marked ``"verified": false``: that is what the model *said*,
not what is *true*. A replay against unverified rows detects **change**, not
correctness. Edit the file, fix any wrong ``expected`` and set ``"verified":
true``; ``--verified-only`` then scores only what you have confirmed.

What a comparison reports: queries that were right and are now wrong
(regressions), wrong and now right (fixes), and, for unverified rows, any whose
intent changed at all. ``run`` exits 1 on a regression (or accuracy below
``--threshold``), 2 when the corpus is empty or the model can't be reached.

Anonymising is best effort and is for the *corpus*, which you may share or
commit: emails, URLs, phone and long numbers, IP addresses, Windows user
folders and any ``--name`` you give are replaced by placeholders. It cannot
recognise a name it wasn't told, or a street address, so read the file before
sharing it. ``logs/routing.jsonl`` itself is never modified.

The pure parts (anonymise, extract, replay, compare) take plain data and a
``classify`` callable, so tests/test_qa_tools.py runs them with no model.

## anonymise

```python
anonymise(text: str, names: Iterable[str]=()) -> str
```

Replace personal identifiers with placeholders. Amounts, times and short
numbers are kept: they are what the NLU needs to classify the query.

**Arguments**

- `text` (`str`): The text to work on.
- `names` (`Iterable[str]`): The names. Defaults to ``()``.

**Returns**

- `str`: The finished text.

## Row

```python
class Row
```

Row record.

## _norm_query

```python
_norm_query(q: str) -> str
```

Write a request without capitals and double spaces, for comparing.

**Arguments**

- `q` (`str`): The search query.

**Returns**

- `str`: A request without capitals and double spaces.

## extract_rows

```python
extract_rows(records: Iterable[dict], *, names: Iterable[str]=(), min_confidence: float=0.0, limit: Optional[int]=None, valid_intents: Optional[Iterable[str]]=None) -> list[Row]
```

Turn routing-log records into corpus rows.

Dropped: records without a query or intent, ones answered by a shortcut
rather than the model, chat (nothing to regress), anything below
*min_confidence*, an intent the registry no longer has, and duplicates
(compared case- and whitespace-insensitively, after anonymising). Newest
records are kept when *limit* bites.

**Arguments**

- `records` (`Iterable[dict]`): Records to work on.
- `names` (`Iterable[str]`): The names. Defaults to ``()``.
- `min_confidence` (`float`): How sure it must be, from 0 to 1, to count. Defaults to ``0.0``.
- `limit` (`Optional[int]`): Newest records are kept when *limit* bites. Optional.
- `valid_intents` (`Optional[Iterable[str]]`): The intents that exist. Optional.

**Returns**

- `list[Row]`: The parsed rows.

## read_jsonl

```python
read_jsonl(path: Path) -> list[dict]
```

Read a file with one JSON record per line.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `list[dict]`: A file with one JSON record per line.

## load_corpus

```python
load_corpus(path: Path) -> list[Row]
```

Read the collected requests with the right intent.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `list[Row]`: The collected requests with the right intent.

## write_corpus

```python
write_corpus(path: Path, rows: Sequence[Row]) -> None
```

Save collected requests.

**Arguments**

- `path` (`Path`): Filesystem path to work on.
- `rows` (`Sequence[Row]`): Database rows.

## Outcome

```python
class Outcome
```

Outcome record.

### Outcome.correct

```python
correct() -> bool
```

Whether the intent was right.

**Returns**

- `bool`: True if the intent was right, otherwise False.

## replay

```python
replay(rows: Sequence[Row], classify: Callable[[str], str]) -> list[Outcome]
```

Classify every row. An exception becomes ``got="<error>"``, never a stop.

**Arguments**

- `rows` (`Sequence[Row]`): Database rows.
- `classify` (`Callable[[str], str]`): Names the intent of a request.

**Returns**

- `list[Outcome]`: The group it belongs to.

## accuracy

```python
accuracy(outcomes: Sequence[Outcome], verified_only: bool=False) -> Optional[float]
```

The share of right answers, perhaps only among checked requests.

**Arguments**

- `outcomes` (`Sequence[Outcome]`): The results of each request.
- `verified_only` (`bool`): Whether only requests that a person checked count. Defaults to
  ``False``.

**Returns**

- `Optional[float]`: The share of right answers, perhaps only among checked requests.

## Comparison

```python
class Comparison
```

Comparison record.

### Comparison.clean

```python
clean() -> bool
```

Whether nothing got worse.

**Returns**

- `bool`: True if nothing got worse, otherwise False.

## compare

```python
compare(now: Sequence[Outcome], before: Sequence[Outcome]) -> Comparison
```

Compare two runs: what became right, wrong or only different.

**Arguments**

- `now` (`Sequence[Outcome]`): Current time (injectable for tests).
- `before` (`Sequence[Outcome]`): The results of the earlier run.

**Returns**

- `Comparison`: The comparison.

## outcomes_to_json

```python
outcomes_to_json(outcomes: Sequence[Outcome]) -> str
```

Write results as JSON.

**Arguments**

- `outcomes` (`Sequence[Outcome]`): The results of each request.

**Returns**

- `str`: The finished text.

## outcomes_from_json

```python
outcomes_from_json(text: str) -> list[Outcome]
```

Read results from JSON.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[Outcome]`: The entries, each a ``Outcome``.

## format_report

```python
format_report(outcomes: Sequence[Outcome], cmp: Optional[Comparison]=None, verified_only: bool=False, show: int=15) -> str
```

Write what became better or worse.

**Arguments**

- `outcomes` (`Sequence[Outcome]`): The results of each request.
- `cmp` (`Optional[Comparison]`): The comparison with the earlier run. Optional.
- `verified_only` (`bool`): Whether only requests that a person checked count. Defaults to
  ``False``.
- `show` (`int`): Whether to show. Defaults to ``15``.

**Returns**

- `str`: The formatted report.

## _build_classifier

```python
_build_classifier(args) -> Callable[[str], str]
```

Prepare the function that names a request's intent.

**Arguments**

- `args`: Parsed command-line arguments.

**Returns**

- `Callable[[str], str]`: The function that names a request's intent.

**Raises**

- `ConnectionError`: If ``not nlu._health_check()``.

## _cmd_extract

```python
_cmd_extract(args) -> int
```

Collect past requests from the log, without names and figures.

**Arguments**

- `args`: Parsed command-line arguments.

**Returns**

- `int`: Past requests from the log.

## _cmd_run

```python
_cmd_run(args) -> int
```

Run the collected requests again and compare.

**Arguments**

- `args`: Parsed command-line arguments.

**Returns**

- `int`: The exit code: 0 when all went well.

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

Collect or replay past requests, from the command line.

**Arguments**

- `argv` (`Optional[list[str]]`): Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The exit code: 0 when all went well.
