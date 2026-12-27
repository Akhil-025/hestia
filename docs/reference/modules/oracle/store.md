# modules/oracle/store.py

[Source](../../../../modules/oracle/store.py) · [Index](../../README.md)

The Oracle's own records: progress snapshots (for pace forecasts), every
forecast it made with its outcome (for calibration), and the insights it
raised. Lives at ``data/oracle/oracle.db``. The Oracle never writes any other
module's data.

## OracleStore

```python
class OracleStore
```

SQLite store for the Oracle's snapshots, forecasts and insights.

### OracleStore.__init__

```python
__init__(path: str=':memory:') -> None
```

Open or create the store.

**Arguments**

- `path` (`str`): Database file; ``:memory:`` for tests. Defaults to ``':memory:'``.

### OracleStore.snapshot

```python
snapshot(goal: str, day: str, progress: float) -> None
```

Record a goal's progress on a day (one value per goal per day).

**Arguments**

- `goal` (`str`): Goal name.
- `day` (`str`): ISO date.
- `progress` (`float`): Progress from 0 to 1.

### OracleStore.snapshots

```python
snapshots(goal: str) -> list[tuple[str, float]]
```

Return a goal's progress history, oldest first.

**Arguments**

- `goal` (`str`): Goal name.

**Returns**

- `list[tuple[str, float]]`: ``(iso_day, progress)`` pairs.

### OracleStore.record_forecast

```python
record_forecast(kind: str, subject: str, made_on: str, predicted: str, low: Optional[str], high: Optional[str], due: Optional[str]) -> None
```

Record a forecast (one per kind, subject and day).

**Arguments**

- `kind` (`str`): Forecast kind, such as ``pace``.
- `subject` (`str`): What it is about (a goal name).
- `made_on` (`str`): ISO date it was made.
- `predicted` (`str`): Predicted ISO date.
- `low` (`Optional[str]`): Earliest likely ISO date.
- `high` (`Optional[str]`): Latest likely ISO date.
- `due` (`Optional[str]`): The deadline, if any.

### OracleStore.resolve

```python
resolve(kind: str, subject: str, actual: str) -> int
```

Record what actually happened for every open forecast about *subject*.

**Arguments**

- `kind` (`str`): Forecast kind.
- `subject` (`str`): What it is about.
- `actual` (`str`): The actual ISO date.

**Returns**

- `int`: Number of forecasts resolved.

### OracleStore.forecasts

```python
forecasts(kind: Optional[str]=None, resolved: Optional[bool]=None) -> list[dict]
```

List forecasts.

**Arguments**

- `kind` (`Optional[str]`): Only this kind. Optional.
- `resolved` (`Optional[bool]`): Only resolved (True) or open (False) ones. Optional.

**Returns**

- `list[dict]`: The forecasts, newest first.

### OracleStore.add_experiment

```python
add_experiment(what: str, metric: str, schedule: dict[str, int]) -> int
```

Keep a self-experiment.

**Arguments**

- `what` (`str`): What you do on the days that are on.
- `metric` (`str`): What is measured.
- `schedule` (`dict[str, int]`): ISO day -> 1 (on) or 0 (off).

**Returns**

- `int`: Its number.

### OracleStore.experiments

```python
experiments() -> list[dict]
```

Every self-experiment, newest first.

**Returns**

- `list[dict]`: ``id``, ``what``, ``metric``, ``schedule``, ``skipped`` and ``state``.

### OracleStore.update_experiment

```python
update_experiment(number: int, skipped: Optional[list[str]]=None, state: Optional[str]=None) -> None
```

Record a day that didn't go to plan, or the end of an experiment.

**Arguments**

- `number` (`int`): The experiment.
- `skipped` (`Optional[list[str]]`): ISO days to leave out. Optional.
- `state` (`Optional[str]`): ``running``, ``done`` or ``stopped``. Optional.

### OracleStore.add_insight

```python
add_insight(kind: str, text: str, evidence: Any) -> int
```

Save an insight with its evidence.

**Arguments**

- `kind` (`str`): Insight kind.
- `text` (`str`): The insight.
- `evidence` (`Any`): What it was based on (stores and dates); stored as JSON.

**Returns**

- `int`: The insight id.

### OracleStore.insights

```python
insights(limit: int=20) -> list[dict]
```

What Oracle found out, the latest first.

**Arguments**

- `limit` (`int`): Maximum number of insights. Defaults to ``20``.

**Returns**

- `list[dict]`: Newest first, with ``evidence`` decoded.
