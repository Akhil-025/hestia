# modules/tethys/skills.py

[Source](../../../../modules/tethys/skills.py) · [Index](../../README.md)

Tethys's deeper care of the laptop: a diagnosis that runs many read-only checks and connects what they say, and a
forecast of when a drive will be full. Neither changes anything; every fix it names is a request you can make next,
which is then shown and confirmed as always.

## _rows

```python
_rows(out: Any) -> list[dict]
```

The records in an operation's output.

**Arguments**

- `out` (`Any`): The output.

**Returns**

- `list[dict]`: Its objects.

## _num

```python
_num(x: Any) -> float
```

A number in some text.

**Arguments**

- `x` (`Any`): Such as ``"87%"``.

**Returns**

- `float`: The number, or 0.

## findings

```python
findings(got: dict[str, Any]) -> list[dict]
```

What the checks mean, taken together.

**Arguments**

- `got` (`dict[str, Any]`): Operation -> output.

**Returns**

- `list[dict]`: ``weight`` (3 is urgent), ``text``, ``fix`` (a request, or empty) and ``about``, the check behind it.

## diagnose

```python
diagnose(te: Any, text: str, m: dict) -> tuple[str, dict]
```

Run the read-only checks that bear on a problem and say what they mean together.

Say, for example: "why is my laptop so slow".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``p``, the complaint.

**Returns**

- `tuple[str, dict]`: Findings with the most important first, each with a request that would help.

## measure

```python
measure(te: Any, usage: Optional[Any]=None) -> list[tuple[str, int, int]]
```

Note how full each drive is, at most every six hours.

**Arguments**

- `te` (`Any`): Tethys.
- `usage` (`Optional[Any]`): Reads one drive; the system's own when omitted. Optional.

**Returns**

- `list[tuple[str, int, int]]`: Drive, free and total bytes.

## disk_forecast

```python
disk_forecast(te: Any, text: str, m: dict) -> tuple[str, dict]
```

How fast each drive fills and when it will be full.

Say, for example: "when will my disk be full".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``d``, one drive.

**Returns**

- `tuple[str, dict]`: How fast each drive fills and when it will be full.
