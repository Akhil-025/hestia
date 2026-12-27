# core/telemetry.py

[Source](../../../core/telemetry.py) · [Index](../README.md)

Traces and metrics in the OpenTelemetry format, for tools such as Grafana or Jaeger. Off unless ``telemetry.enabled`` is
true, and it sends nothing anywhere except to the address you set. Without the ``opentelemetry`` packages it does nothing.

Names of intents and modules, times and results are recorded. What you said and what Hestia answered are not.

## setup

```python
setup(config: Optional[dict], exporter: Any=None) -> bool
```

Switch tracing on.

**Arguments**

- `config` (`Optional[dict]`): The ``telemetry:`` section: ``enabled``, ``endpoint`` (OTLP over HTTP) or ``file``.
- `exporter` (`Any`): Where spans go; chosen from the config when omitted.

**Returns**

- `bool`: Whether it is on.

## span

```python
span(name: str, **facts: Any) -> Iterator[Any]
```

Time a piece of work.

**Arguments**

- `name` (`str`): What it is.
- `**facts` (`Any`): Short facts about it; never what you said.

**Yields**

- `Any`: The span, or None when tracing is off.

## prometheus

```python
prometheus(snapshot: dict, values: Optional[dict]=None) -> str
```

The counters in the text format Prometheus reads.

**Arguments**

- `snapshot` (`dict`): ``core.metrics`` counters by module or intent: ``calls``, ``errors`` and ``p95_ms``.

- `values` (`Optional[dict]`): Single numbers by name, such as ``jobs_waiting``. Optional.

**Returns**

- `str`: The text.
