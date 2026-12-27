# api.py

[Source](../../api.py) · [Index](README.md)

A small web interface (FastAPI) that keeps the memory of several devices in step.

``/sync/pull`` gives new entries and ``/sync/push`` takes them; both need the key in the header
``X-API-Key``. ``/health`` says whether Hestia is well. Each caller may only ask so many times a minute.
The large web app with pages and chat is in ``web_ui.py``.

## Interaction

```python
class Interaction(BaseModel)
```

One turn of a conversation, as another device or program sends it to be remembered.

### Interaction.strip_whitespace

```python
strip_whitespace(v: str) -> str
```

Remove spaces around text fields before they are checked.

**Arguments**

- `v` (`str`): The text.

**Returns**

- `str`: The cleaned whitespace.

## PushRequest

```python
class PushRequest(BaseModel)
```

Push request.

## PullResponse

```python
class PullResponse(BaseModel)
```

Pull response.

## PushResponse

```python
class PushResponse(BaseModel)
```

Push response.

## HealthResponse

```python
class HealthResponse(BaseModel)
```

Health response.

## ModuleHealth

```python
class ModuleHealth(BaseModel)
```

Per-module health as normalised by Diagnostics.module_status().

## ModulesHealthResponse

```python
class ModulesHealthResponse(BaseModel)
```

Aggregate health for the web UI to poll.

`status` is the rolled-up verdict across every module:
  ok        every module reports ready, or exposes no probe
  degraded  at least one module is degraded or errored
  unknown   diagnostics aren't wired up (no orchestrator bound)

## StatusCheck

```python
class StatusCheck(BaseModel)
```

Status check.

## StatusResponse

```python
class StatusResponse(BaseModel)
```

Status response.

## lifespan

```python
async lifespan(app: FastAPI)
```

Log the start and the stop of the API server.

**Arguments**

- `app` (`FastAPI`): The application object.

**Yields**

- Each item in turn.

## create_app

```python
create_app(device_name: str='laptop', api_key: Optional[str]=None, cors_origins: Optional[list[str]]=None, diagnostics: Optional[object]=None, nlu: Optional[object]=None, rate_limit_per_minute: Optional[int]=120) -> FastAPI
```

api_key: optional shared secret required (via X-API-Key header or
    ?api_key= query param) on every /sync/* request. If unset, /sync/*
    is unauthenticated — the caller (main.py's start_sync_api) is
    responsible for only allowing that when the server is bound to
    loopback, the same contract web_ui.py enforces for /api/*.
diagnostics: optional core.observability.Diagnostics instance. When
    supplied, /health/modules reports every registered module's state;
    without it that endpoint returns status="unknown" rather than
    failing, so the sync API still starts on a stripped-down process.
nlu: optional HestiaNLU instance, used only to surface classification
    cache counters on /health/modules.
cors_origins: browser origins allowed to call this API cross-origin.
    This is a device-to-device sync endpoint, not something a web page
    should be calling, so it defaults to none (no wildcard) rather
    than the previous allow_origins=["*"], which let any web page in
    any tab make authenticated-looking requests to it.
rate_limit_per_minute: requests allowed per client address per minute,
    as a token bucket so short bursts are fine. 0 or None
    turns it off. Over the limit the API answers 429 with Retry-After.

**Arguments**

- `device_name` (`str`): The name under which this computer is known. Defaults to ``'laptop'``.
- `api_key` (`Optional[str]`): Optional shared secret required (via X-API-Key header or ?api_key= query
  param) on every /sync/* request. If unset, /sync/* is unauthenticated — the caller (main.py's
  start_sync_api) is responsible for only allowing that when the server is bound to loopback, the
  same contract web_ui.py enforces for /api/*.
- `cors_origins` (`Optional[list[str]]`): Browser origins allowed to call this API cross-origin. This is a
  device-to-device sync endpoint, not something a web page should be calling, so it defaults to none
  (no wildcard) rather than the previous allow_origins=["*"], which let any web page in any tab make
  authenticated-looking requests to it.
- `diagnostics` (`Optional[object]`): Optional core.observability.Diagnostics instance. When supplied,
  /health/modules reports every registered module's state; without it that endpoint returns
  status="unknown" rather than failing, so the sync API still starts on a stripped-down process.
- `nlu` (`Optional[object]`): Optional HestiaNLU instance, used only to surface classification cache
  counters on /health/modules.
- `rate_limit_per_minute` (`Optional[int]`): Requests allowed per client address per minute, as a token
  bucket so short bursts are fine. 0 or None turns it off. Over the limit the API answers 429 with
  Retry-After. Defaults to ``120``.

**Returns**

- `FastAPI`: The ``FastAPI``.

## get_memory

```python
get_memory(request: Request)
```

Hand the running memory store to a route, or answer 503 while there is none.

**Arguments**

- `request` (`Request`): The incoming request.

**Returns**

- The memory store.

**Raises**

- `HTTPException`: If ``memory is None``.

## require_api_key

```python
require_api_key(request: Request, x_api_key: Optional[str]=Header(default=None, alias='X-API-Key'), api_key: Optional[str]=Query(default=None)) -> None
```

Guard for /sync/* routes. No-op if the app wasn't given an api_key
(unauthenticated single-device/loopback use); otherwise requires an
exact match via header or query param.

**Arguments**

- `request` (`Request`): The incoming request.
- `x_api_key` (`Optional[str]`): The key that came with the request. Defaults to
  ``Header(default=None, alias='X-API-Key')``.
- `api_key` (`Optional[str]`): The key that requests must carry; None allows none. Defaults to
  ``Query(default=None)``.

**Raises**

- `HTTPException`: If ``not supplied or not hmac.compare_digest(str(supplied).encode('utf-8...``.

## RateLimiter

```python
class RateLimiter
```

Per-client token bucket: *per_minute* requests a minute on average, bursts up to the same number.

In memory and per process, which is right for a single-user sync API; it is a guard against a runaway client or
a scan if the API is ever exposed beyond localhost, not a substitute for the API key. Remembers at most
*max_clients* addresses (least recently seen are forgotten first).

### RateLimiter.__init__

```python
__init__(per_minute: int, max_clients: int=1024, clock=time.monotonic) -> None
```

Initialise the ``RateLimiter``.

**Arguments**

- `per_minute` (`int`): Per-client token bucket: *per_minute* requests a minute on average, bursts up to
  the same number.
- `max_clients` (`int`): Remembers at most *max_clients* addresses (least recently seen are forgotten
  first). Defaults to ``1024``.
- `clock`: Clock function returning the current time. Defaults to ``time.monotonic``.

### RateLimiter.check

```python
check(client: str) -> float
```

0.0 if the request may go ahead (and uses a token), else seconds until one is available.

**Arguments**

- `client` (`str`): Test or API client.

**Returns**

- `float`: The number.

## _install_middleware

```python
_install_middleware(application: FastAPI) -> None
```

Attach request logging and the catch-all exception handler.

Same bug as the routes above: these were registered on the module-level
`app`, so the instance main.py actually serves had neither. Called from
create_app() so every instance gets both.

**Arguments**

- `application` (`FastAPI`): The web server to set up.

## health

```python
async health(request: Request)
```

Liveness only: "is this process answering HTTP?".

Deliberately does not probe any module — a client polling liveness
every few seconds shouldn't trigger 20 module health probes. Use
/health/modules for readiness. The registry version/fingerprint are
included here precisely because this is the cheap
endpoint a client can poll to notice the intent set changed.

**Arguments**

- `request` (`Request`): The incoming request.

**Returns**

- HTTP response for the client.

## health_modules

```python
async health_modules(request: Request)
```

Aggregate every registered module's health into one JSON blob,
so the web UI polls one endpoint instead of inferring
module health from whichever feature happens to break first.

Unauthenticated, like /health, and for the same reason: it reports
subsystem *state* only — no memory contents, no user data, no config
values. It is also read-only; nothing here can change module state.

Never 500s. A missing Diagnostics (a stripped-down process, or the
sync API started before the orchestrator was bound) reports
status="unknown" with an empty module map, because a monitoring
endpoint that throws is worse than one that admits it doesn't know.

**Arguments**

- `request` (`Request`): The incoming request.

**Returns**

- HTTP response for the client.

## health_status

```python
async health_status(request: Request)
```

The slow-burn problems /health/modules can't see: backups that stopped, a full disk, missing libraries, an overdue
review of the tax figures, an oversized NLU prompt, a module that fails often (core/status.py).

Unauthenticated, like /health, so it reports states and short details only: no paths, no database names, no secrets.
It does not probe Ollama (that adds latency to a polled endpoint). Never 500s: a check that cannot run reports itself as a
warning, and a failure of the whole collector reports status="unknown".

**Arguments**

- `request` (`Request`): The incoming request.

**Returns**

- HTTP response for the client.

## sync_pull

```python
async sync_pull(since: Optional[str]=Query(default=None, description='ISO-8601 timestamp; return only interactions pushed after this point', example='2024-01-01T00:00:00+00:00'), limit: int=Query(default=100, ge=1, le=1000), memory=Depends(get_memory))
```

Handle ``GET /sync/pull``.

**Arguments**

- `since` (`Optional[str]`): Only from this time on.
- `limit` (`int`): Maximum number of items to return. Defaults to ``Query(default=100, ge=1, le=1000)``.
- `memory`: Memory engine to use. Defaults to ``Depends(get_memory)``.

**Returns**

- HTTP response for the client.

**Raises**

- `HTTPException`: When the wrapped operation fails.

## sync_push

```python
async sync_push(payload: PushRequest, memory=Depends(get_memory))
```

Handle ``POST /sync/push``.

**Arguments**

- `payload` (`PushRequest`): Request or event payload.
- `memory`: Memory engine to use. Defaults to ``Depends(get_memory)``.

**Returns**

- HTTP response for the client.

**Raises**

- `HTTPException`: When the wrapped operation fails.
