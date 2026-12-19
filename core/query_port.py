"""
core/query_port.py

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
"""
from __future__ import annotations

import copy
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

DEFAULT_RATE = 30          # queries per caller ...
DEFAULT_WINDOW = 10.0      # ... per this many seconds


class QueryError(Exception):
    """Base class for Query Port errors."""


class QueryUnavailable(QueryError):
    """The module or query does not exist, is switched off, or failed."""


class QueryRateLimited(QueryError):
    """The caller asked too often in a short time."""


@dataclass(frozen=True)
class QuerySpec:
    """One registered query."""

    module: str
    name: str
    handler: Callable[[dict], Any]
    version: int = 1
    description: str = ""


class QueryPort:
    """Registry and gatekeeper for cross-module reads."""

    def __init__(self, rate: int = DEFAULT_RATE, window: float = DEFAULT_WINDOW, clock=time.monotonic) -> None:
        """Create an empty port.

        Args:
            rate (int): Queries allowed per caller per window. Defaults to ``DEFAULT_RATE``.
            window (float): Length of the rate window in seconds. Defaults to ``DEFAULT_WINDOW``.
            clock: Monotonic clock function. Defaults to ``time.monotonic``.
        """
        self._specs: dict[tuple[str, str], QuerySpec] = {}
        self._allowed: dict[str, set[str]] = {}
        self._disabled: set[str] = set()
        self._calls: dict[str, deque] = {}
        self._log: deque = deque(maxlen=200)
        self._rate, self._window, self._clock = int(rate), float(window), clock
        self._lock = threading.Lock()

    # -- registration --------------------------------------------------------
    def allow(self, module: str, query_names) -> None:
        """Record which queries *module*'s manifest exposes.

        Args:
            module (str): The owning module.
            query_names: Names listed under ``queries_exposed``.
        """
        with self._lock:
            self._allowed[module] = set(query_names or ())

    def register_module(self, module: Any) -> list[str]:
        """Register every query a module object declares in ``QUERIES``.

        Queries missing from the manifest allow-list are skipped with a warning.

        Args:
            module (Any): A module with ``name`` and ``QUERIES``.

        Returns:
            list[str]: The query names registered.
        """
        name = getattr(module, "name", "")
        declared = getattr(module, "QUERIES", None) or {}
        done = []
        for qname, method_name in declared.items():
            fn = getattr(module, method_name, None)
            if not callable(fn):
                logger.warning("%s: query %r points at missing method %r.", name, qname, method_name)
                continue
            with self._lock:
                allowed = self._allowed.get(name)
            if allowed is not None and qname not in allowed:
                logger.warning("%s: query %r is not in its manifest; not registered.", name, qname)
                continue
            doc = (getattr(fn, "__doc__", "") or "").strip().split("\n", 1)[0]
            self.register(name, qname, fn, description=doc)
            done.append(qname)
        return done

    def register(self, module: str, name: str, handler: Callable[[dict], Any], version: int = 1,
                 description: str = "") -> None:
        """Register one query handler.

        Args:
            module (str): The owning module.
            name (str): Query name.
            handler (Callable[[dict], Any]): Function taking the params dict and returning plain data.
            version (int): Query version. Defaults to ``1``.
            description (str): One-line description. Defaults to ``''``.
        """
        with self._lock:
            self._specs[(module, name)] = QuerySpec(module, name, handler, version, description)

    def unregister_module(self, module: str) -> None:
        """Remove every query of *module*.

        Args:
            module (str): The owning module.
        """
        with self._lock:
            for key in [k for k in self._specs if k[0] == module]:
                del self._specs[key]

    def set_enabled(self, module: str, enabled: bool) -> None:
        """Switch a module's queries off or back on.

        Args:
            module (str): The owning module.
            enabled (bool): False to refuse its queries.
        """
        with self._lock:
            (self._disabled.discard if enabled else self._disabled.add)(module)

    def catalogue(self) -> list[dict]:
        """List every registered query.

        Returns:
            list[dict]: ``module``, ``name``, ``version`` and ``description`` for each query.
        """
        with self._lock:
            specs = list(self._specs.values())
        return [{"module": s.module, "name": s.name, "version": s.version, "description": s.description}
                for s in sorted(specs, key=lambda s: (s.module, s.name))]

    # -- asking ----------------------------------------------------------------
    def ask(self, module: str, name: str, params: Optional[dict] = None, *, caller: str = "anonymous") -> Any:
        """Ask *module* the read-only question *name*.

        Args:
            module (str): The module that owns the data.
            name (str): Query name.
            params (Optional[dict]): Query parameters. Optional.
            caller (str): Who is asking, for rate limits and the log. Defaults to ``'anonymous'``.

        Returns:
            Any: A deep copy of the owner's answer.

        Raises:
            QueryUnavailable: If the query is unknown, its module is off, or the handler failed.
            QueryRateLimited: If *caller* has asked too often recently.
        """
        from core import trace
        with self._lock:
            spec = self._specs.get((module, name))
            off = module in self._disabled
        if spec is None:
            raise QueryUnavailable(f"{module} offers no query named {name!r}.")
        if off:
            raise QueryUnavailable(f"{module} is switched off.")
        self._check_rate(caller)
        started = time.perf_counter()
        ok = False
        try:
            answer = spec.handler(copy.deepcopy(dict(params or {})))
            ok = True
            return copy.deepcopy(answer)
        except QueryError:
            raise
        except Exception as exc:
            logger.exception("Query %s.%s failed.", module, name)
            raise QueryUnavailable(f"{module}.{name} failed: {type(exc).__name__}") from exc
        finally:
            with self._lock:
                self._log.append({"ts": time.time(), "caller": caller, "module": module, "query": name,
                                  "ok": ok, "ms": round((time.perf_counter() - started) * 1000, 1),
                                  "correlation_id": trace.current_correlation()})

    def try_ask(self, module: str, name: str, params: Optional[dict] = None, *, caller: str = "anonymous",
                default: Any = None) -> Any:
        """Like :meth:`ask`, but return *default* instead of raising.

        Args:
            module (str): The module that owns the data.
            name (str): Query name.
            params (Optional[dict]): Query parameters. Optional.
            caller (str): Who is asking. Defaults to ``'anonymous'``.
            default (Any): Value returned when the query is unavailable or rate-limited. Optional.

        Returns:
            Any: The answer, or *default*.
        """
        try:
            return self.ask(module, name, params, caller=caller)
        except QueryError:
            return default

    def recent_calls(self, limit: int = 20) -> list[dict]:
        """Return the latest calls, newest first.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``20``.

        Returns:
            list[dict]: One dict per call with caller, module, query, outcome, timing and correlation id.
        """
        with self._lock:
            return list(self._log)[-limit:][::-1]

    def _check_rate(self, caller: str) -> None:
        """Enforce the per-caller rate limit.

        Args:
            caller (str): Who is asking.

        Raises:
            QueryRateLimited: If *caller* is over the limit.
        """
        now = self._clock()
        with self._lock:
            q = self._calls.setdefault(caller, deque())
            while q and now - q[0] > self._window:
                q.popleft()
            if len(q) >= self._rate:
                raise QueryRateLimited(f"{caller} asked more than {self._rate} times in {self._window:g}s.")
            q.append(now)
