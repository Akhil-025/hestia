# scripts/benchmark.py

[Source](../../../scripts/benchmark.py) · [Index](../README.md)

Measures how well and how fast Hestia works, and compares it with the last time.

    python scripts/benchmark.py                 understanding, abilities and storage; no language model needed
    python scripts/benchmark.py --model         also the language model and the agent on small tasks with known answers
    python scripts/benchmark.py --save          make this the new baseline
    python scripts/benchmark.py --prompts       note the result beside the present version of the prompts

It ends with status 1 when something became clearly worse than the baseline (``data/benchmark.json``).

## timed

```python
timed(fn: Callable[[], Any], n: int=1) -> tuple[Any, float]
```

Run something and measure it.

**Arguments**

- `fn` (`Callable[[], Any]`): The work.
- `n` (`int`): How often. Defaults to ``1``.

**Returns**

- `tuple[Any, float]`: The last result and the median time in milliseconds.

## understanding

```python
understanding() -> dict
```

How many sentences of the golden set are understood without a language model.

**Returns**

- `dict`: ``accuracy``, ``false_writes``, ``ms`` and ``p95_ms``.

## abilities

```python
abilities() -> dict
```

Whether every example sentence still leads to its ability, and how fast.

**Returns**

- `dict`: ``right`` and ``ms``.

## storage

```python
storage() -> dict
```

How fast records and jobs are written and read.

**Returns**

- `dict`: ``write_ms``, ``read_ms`` and ``job_ms`` for each one.

## model

```python
model() -> dict
```

The language model on small tasks with known answers.

**Returns**

- `dict`: ``right``, ``seconds`` for each and ``failed``.

## compare

```python
compare(now: dict, old: dict) -> list[str]
```

What became clearly worse.

**Arguments**

- `now` (`dict`): The new results.
- `old` (`dict`): The baseline.

**Returns**

- `list[str]`: One line for each.

## agent

```python
agent(think: 'Callable[[str], str] | None'=None) -> dict
```

The agent on goals with scripted abilities.

**Arguments**

- `think` (`Callable[[str], str] | None`): The language model; the one from the settings when omitted. Optional.

**Returns**

- `dict`: ``right`` and ``steps``; ``error`` without a model.

## main

```python
main(argv: 'list[str] | None'=None) -> int
```

The command line.

**Arguments**

- `argv` (`list[str] | None`): Arguments. Optional.

**Returns**

- `int`: 1 when something became clearly worse.
