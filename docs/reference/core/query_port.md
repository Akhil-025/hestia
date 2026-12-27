# core/query_port.py

[Source](../../../core/query_port.py) · [Index](../README.md)

The Query Port: the only way one module reads another module's data.

Modules never import or hold each other. A module that owns some data offers
named, read-only questions by declaring them::

    class ChronosEngine(BaseModule):
        QUERIES = {"free_windows": "query_free_windows"}

and listing them under ``queries_exposed`` in its ``manifest.yaml``. Another
module (or a plan, or the conference) then asks::

    port.ask("chronos", "free_windows", {"date": "2026-12-20"})

Rules:

* Only queries declared in both places exist; anything else is refused.
* Answers are deep-copied, so the caller can never change the owner's data.
* Calls are rate-limited per caller and logged with the request's
  correlation id.
* A module that is off or failing makes ``ask`` raise :class:`QueryUnavailable`,
  so the caller can degrade gracefully.

## QueryError

```python
class QueryError(Exception)
```

Base class for Query Port errors.

## QueryUnavailable

```python
class QueryUnavailable(QueryError)
```

The module or query does not exist, is switched off, or failed.

## QueryRateLimited

```python
class QueryRateLimited(QueryError)
```

The caller asked too often in a short time.

## QuerySpec

```python
class QuerySpec
```

One registered query.

## QueryPort

```python
class QueryPort
```

Registry and gatekeeper for cross-module reads.

### QueryPort.__init__

```python
__init__(rate: int=DEFAULT_RATE, window: float=DEFAULT_WINDOW, clock=time.monotonic) -> None
```

Create an empty port.

**Arguments**

- `rate` (`int`): Queries allowed per caller per window. Defaults to ``DEFAULT_RATE``.
- `window` (`float`): Length of the rate window in seconds. Defaults to ``DEFAULT_WINDOW``.
- `clock`: Monotonic clock function. Defaults to ``time.monotonic``.

### QueryPort.allow

```python
allow(module: str, query_names) -> None
```

Record which queries *module*'s manifest exposes.

**Arguments**

- `module` (`str`): The owning module.
- `query_names`: Names listed under ``queries_exposed``.

### QueryPort.register_module

```python
register_module(module: Any) -> list[str]
```

Register every query a module object declares in ``QUERIES``.

Queries missing from the manifest allow-list are skipped with a warning.

**Arguments**

- `module` (`Any`): A module with ``name`` and ``QUERIES``.

**Returns**

- `list[str]`: The query names registered.

### QueryPort.register

```python
register(module: str, name: str, handler: Callable[[dict], Any], version: int=1, description: str='') -> None
```

Register one query handler.

**Arguments**

- `module` (`str`): The owning module.
- `name` (`str`): Query name.
- `handler` (`Callable[[dict], Any]`): Function taking the params dict and returning plain data.
- `version` (`int`): Query version. Defaults to ``1``.
- `description` (`str`): One-line description. Defaults to ``''``.

### QueryPort.unregister_module

```python
unregister_module(module: str) -> None
```

Remove every query of *module*.

**Arguments**

- `module` (`str`): The owning module.

### QueryPort.set_enabled

```python
set_enabled(module: str, enabled: bool) -> None
```

Switch a module's queries off or back on.

**Arguments**

- `module` (`str`): The owning module.
- `enabled` (`bool`): False to refuse its queries.

### QueryPort.catalogue

```python
catalogue() -> list[dict]
```

List every registered query.

**Returns**

- `list[dict]`: ``module``, ``name``, ``version`` and ``description`` for each query.

### QueryPort.ask

```python
ask(module: str, name: str, params: Optional[dict]=None, *, caller: str='anonymous') -> Any
```

Ask *module* the read-only question *name*.

**Arguments**

- `module` (`str`): The module that owns the data.
- `name` (`str`): Query name.
- `params` (`Optional[dict]`): Query parameters. Optional.
- `caller` (`str`): Who is asking, for rate limits and the log. Defaults to ``'anonymous'``.

**Returns**

- `Any`: A deep copy of the owner's answer.

**Raises**

- `QueryUnavailable`: If the query is unknown, its module is off, or the handler failed.
- `QueryRateLimited`: If *caller* has asked too often recently.

### QueryPort.try_ask

```python
try_ask(module: str, name: str, params: Optional[dict]=None, *, caller: str='anonymous', default: Any=None) -> Any
```

Like :meth:`ask`, but return *default* instead of raising.

**Arguments**

- `module` (`str`): The module that owns the data.
- `name` (`str`): Query name.
- `params` (`Optional[dict]`): Query parameters. Optional.
- `caller` (`str`): Who is asking. Defaults to ``'anonymous'``.
- `default` (`Any`): Value returned when the query is unavailable or rate-limited. Optional.

**Returns**

- `Any`: The answer, or *default*.

### QueryPort.recent_calls

```python
recent_calls(limit: int=20) -> list[dict]
```

Return the latest calls, newest first.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``20``.

**Returns**

- `list[dict]`: One dict per call with caller, module, query, outcome, timing and correlation id.

### QueryPort._check_rate

```python
_check_rate(caller: str) -> None
```

Enforce the per-caller rate limit.

**Arguments**

- `caller` (`str`): Who is asking.

**Raises**

- `QueryRateLimited`: If *caller* is over the limit.
