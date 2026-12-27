# modules/pluto/metrics.py

[Source](../../../../modules/pluto/metrics.py) · [Index](../../README.md)

Prometheus metrics collection.

## MetricsCollector

```python
class MetricsCollector
```

Metrics collector.

### MetricsCollector.__init__

```python
__init__(registry: Optional[Registry]=None)
```

Initialise the ``MetricsCollector``.

**Arguments**

- `registry` (`Optional[Registry]`): Where the figures are collected. Optional.

### MetricsCollector.track_request

```python
track_request(intent: str) -> Callable
```

Decorator to track request metrics.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `Callable`: The ``Callable``.

### MetricsCollector.record_expense

```python
record_expense() -> None
```

Count an expense.

### MetricsCollector.record_investment_value

```python
record_investment_value(value: float) -> None
```

Note the value of the investments.

**Arguments**

- `value` (`float`): The value to work on.

### MetricsCollector.record_quant_score

```python
record_quant_score(ticker: str, score: float) -> None
```

Note a share's score.

**Arguments**

- `ticker` (`str`): Ticker symbol.
- `score` (`float`): The score.

## track_metrics

```python
track_metrics(intent: str) -> Callable
```

Decorator factory for tracking request metrics on *instance methods*.

`MetricsCollector.track_request` is itself an instance method, so it
can't be used as a class-body decorator (there is no `MetricsCollector`
instance yet when the class defining `handle()` is being built — e.g.
`@MetricsCollector.track_request("handle")` above a method definition
would bind the string "handle" to `self` and blow up at class-creation
time). This module-level decorator instead defers the metrics lookup
to call time, reading `self.metrics` off the wrapped method's first
argument, so it can be applied directly to a module's `handle()` method.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `Callable`: The ``Callable``.
