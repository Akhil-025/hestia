"""
core/metrics.py  (step 12: per-module error and latency counters)

In-memory counters for every module call the orchestrator makes: calls, errors, circuit-breaker skips ("rejected") and
latency (mean, p50, p95, max) per module and per module.intent. Nothing is written to disk and nothing leaves the process;
the heartbeat logs one summary line an hour (``HestiaHeartbeat._maybe_log_metrics``) and ``core.status`` shows the same
numbers as its "performance" row.

Design rules (each is tested in tests/test_metrics.py):

* Recording can never raise, and never poisons the numbers: a NaN, negative or non-numeric latency still counts the call
  but adds no latency sample; an odd module or intent name is tolerated.
* Memory is bounded: a fixed window of recent samples per module feeds the percentiles, and the per-intent table stops
  growing at ``MAX_INTENT_KEYS`` (later intents are folded into ``<module>.<other>``). Module totals stay exact.
* Thread-safe: one lock around every update and read.

How it is wired: ``instrument_orchestrator_class(HestiaOrchestrator)`` (called at the bottom of
modules/hestia/orchestrator.py) wraps ``_dispatch_primary``. A call is an error if it raised, or if the module's circuit
breaker counted a new failure during it; a call skipped because that breaker was already open counts as rejected.
"""
from __future__ import annotations

import functools
import inspect
import json
import logging
import math
import threading
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

MAX_INTENT_KEYS = 500          # distinct module.intent rows kept; the rest fold into <module>.<other>
MAX_NAME = 80                  # longer module/intent names are cut
OTHER = "<other>"
DEFAULT_SAMPLES = 512          # latency samples kept per module and per intent for the percentiles

# problems(): what counts as worth a warning
PROBLEM_MIN_CALLS = 10         # error rate is only judged after this many calls
PROBLEM_ERROR_RATE = 0.20
SLOW_MIN_CALLS = 5
SLOW_P95_MS = 5000.0


def _clean_name(value: Any) -> str:
    """Shorten a name so that it fits in the statistics.

    Args:
        value (Any): The value to work on.

    Returns:
        str: The cleaned name.
    """
    s = str(value).strip() if value is not None else ""
    return (s or "?")[:MAX_NAME]


def _clean_ms(value: Any) -> Optional[float]:
    """Read a duration, and refuse nonsense such as a negative one.

    Args:
        value (Any): The value to work on.

    Returns:
        Optional[float]: The cleaned ms.
    """
    try:
        ms = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(ms) or ms < 0:
        return None
    return ms


def _percentile(sorted_values: list, q: float) -> float:
    """Nearest-rank percentile of an already sorted list (0 for an empty one).

    Args:
        sorted_values (list): The values, the smallest first.
        q (float): The search query.

    Returns:
        float: The number.
    """
    if not sorted_values:
        return 0.0
    k = max(0, min(len(sorted_values) - 1, math.ceil(q * len(sorted_values)) - 1))
    return float(sorted_values[k])


class _Stat:
    """Running figures for one intent: calls, errors, and times."""
    __slots__ = ("calls", "errors", "rejected", "total_ms", "timed", "max_ms", "samples", "last_error_intent", "last_error_at")

    def __init__(self, max_samples: int) -> None:
        """Initialise the ``_Stat``.

        Args:
            max_samples (int): Maximum samples.
        """
        self.calls = 0
        self.errors = 0
        self.rejected = 0
        self.total_ms = 0.0
        self.timed = 0
        self.max_ms = 0.0
        self.samples: deque = deque(maxlen=max_samples)
        self.last_error_intent: Optional[str] = None
        self.last_error_at: Optional[float] = None

    def add(self, ok: bool, ms: Optional[float], intent: str, now: float) -> None:
        """Count one answer, with its time and whether it failed.

        Args:
            ok (bool): Whether it went well.
            ms (Optional[float]): How long it took, in milliseconds.
            intent (str): Intent name.
            now (float): Current time (injectable for tests).
        """
        self.calls += 1
        if not ok:
            self.errors += 1
            self.last_error_intent = intent
            self.last_error_at = now
        if ms is not None:
            self.total_ms += ms
            self.timed += 1
            self.max_ms = max(self.max_ms, ms)
            self.samples.append(ms)

    def view(self) -> dict:
        """The figures for one module or intent.

        Returns:
            dict: A dictionary with ``calls``, ``errors``, ``rejected``, ``error_rate``,
                ``mean_ms``, ``p50_ms``, ``p95_ms``, ``max_ms``, ``last_error_intent`` and
                ``last_error_at``.
        """
        s = sorted(self.samples)
        return {
            "calls": self.calls,
            "errors": self.errors,
            "rejected": self.rejected,
            "error_rate": round(self.errors / self.calls, 4) if self.calls else 0.0,
            "mean_ms": round(self.total_ms / self.timed, 1) if self.timed else 0.0,
            "p50_ms": round(_percentile(s, 0.50), 1),
            "p95_ms": round(_percentile(s, 0.95), 1),
            "max_ms": round(self.max_ms, 1),
            "last_error_intent": self.last_error_intent,
            "last_error_at": self.last_error_at,
        }


class ModuleMetrics:
    """Module metrics."""
    def __init__(self, max_samples: int = DEFAULT_SAMPLES, clock: Callable[[], float] = time.time) -> None:
        """Initialise the ``ModuleMetrics``.

        Args:
            max_samples (int): Maximum samples. Defaults to ``DEFAULT_SAMPLES``.
            clock (Callable[[], float]): Clock function returning the current time. Defaults to ``time.time``.
        """
        self.max_samples = max(1, int(max_samples))
        self._clock = clock
        self._lock = threading.Lock()
        self._modules: dict[str, _Stat] = {}
        self._intents: dict[str, _Stat] = {}
        self._since: Optional[float] = None
        # Error-burst alerts: off until configure_alerts is called.
        self._notify: Optional[Callable[[str], Any]] = None
        self._alert_threshold = 3
        self._alert_window = 600.0
        self._alert_cooldown = 3600.0
        self._recent_errors: dict[str, list[float]] = {}
        self._last_alert: dict[str, float] = {}

    def configure_alerts(self, notify: Optional[Callable[[str], Any]], threshold: int = 3,
                         window_seconds: float = 600.0, cooldown_seconds: float = 3600.0) -> None:
        """Call *notify(text)* when one module fails *threshold* times within *window_seconds*, at most once per
        *cooldown_seconds* per module. ``notify=None`` turns alerts off. The callback runs outside the lock and
        its exceptions are logged and swallowed.

        Args:
            notify (Optional[Callable[[str], Any]]): Gets the messages.
            threshold (int): How many failures lead to a message. Defaults to ``3``.
            window_seconds (float): In how many seconds the failures are counted. Defaults to
                ``600.0``.
            cooldown_seconds (float): How many seconds to wait before the next try or message.
                Defaults to ``3600.0``.
        """
        with self._lock:
            self._notify = notify
            self._alert_threshold = max(1, int(threshold))
            self._alert_window = max(1.0, float(window_seconds))
            self._alert_cooldown = max(0.0, float(cooldown_seconds))

    def _error_burst(self, module: str, intent: str, now: float) -> Optional[str]:
        """Under the lock: note one failure and return the alert text if this one completes a burst.

        Args:
            module (str): The module to work with.
            intent (str): Intent name.
            now (float): Current time (injectable for tests).

        Returns:
            Optional[str]: The text. None when there is nothing to give.
        """
        if self._notify is None:
            return None
        recent = [t for t in self._recent_errors.get(module, []) if now - t <= self._alert_window]
        recent.append(now)
        self._recent_errors[module] = recent[-max(self._alert_threshold, 1) * 4:]
        if len(recent) < self._alert_threshold:
            return None
        last = self._last_alert.get(module)
        if last is not None and now - last < self._alert_cooldown:
            return None
        self._last_alert[module] = now
        minutes = max(1, round(self._alert_window / 60))
        return (f"Heads up: the {module} module has failed {len(recent)} times in the last {minutes} minutes "
                f"(latest while handling {intent}). The details are in the log; say 'system health' for more.")

    # ------------------------------------------------------------ recording

    def _intent_key(self, module: str, intent: str) -> str:
        """Name an intent in the statistics; beyond a limit all others share one name.

        Args:
            module (str): The module to work with.
            intent (str): Intent name.

        Returns:
            str: An intent in the statistics.
        """
        key = f"{module}.{intent}"
        if key in self._intents or len(self._intents) < MAX_INTENT_KEYS:
            return key
        return f"{module}.{OTHER}"

    def record(self, module: Any, intent: Any, ok: bool, ms: Any) -> None:
        """One finished module call. Never raises.

        Args:
            module (Any): The module to work with.
            intent (Any): Intent name.
            ok (bool): Whether it went well.
            ms (Any): How long it took, in milliseconds.
        """
        try:
            m, i, lat = _clean_name(module), _clean_name(intent), _clean_ms(ms)
            with self._lock:
                now = self._clock()
                if self._since is None:
                    self._since = now
                self._modules.setdefault(m, _Stat(self.max_samples)).add(bool(ok), lat, i, now)
                key = self._intent_key(m, i)
                self._intents.setdefault(key, _Stat(self.max_samples)).add(bool(ok), lat, i, now)
                alert = None if ok else self._error_burst(m, i, now)
                notify = self._notify
        except Exception:
            logger.debug("metrics: could not record a call", exc_info=True)
            return
        if alert and notify is not None:
            logger.warning("metrics: %s", alert)
            try:
                notify(alert)
            except Exception:
                logger.debug("metrics: the error-burst notifier failed", exc_info=True)

    def record_rejected(self, module: Any, intent: Any = None) -> None:
        """A call that was not made because the module's circuit breaker was open. Never raises.

        Args:
            module (Any): The module to work with.
            intent (Any): Intent name. Optional.
        """
        try:
            m = _clean_name(module)
            with self._lock:
                if self._since is None:
                    self._since = self._clock()
                self._modules.setdefault(m, _Stat(self.max_samples)).rejected += 1
                if intent is not None:
                    key = self._intent_key(m, _clean_name(intent))
                    self._intents.setdefault(key, _Stat(self.max_samples)).rejected += 1
        except Exception:
            logger.debug("metrics: could not record a rejected call", exc_info=True)

    def reset(self) -> None:
        """Set all figures back to zero."""
        with self._lock:
            self._modules.clear()
            self._intents.clear()
            self._since = None
            self._recent_errors.clear()
            self._last_alert.clear()

    # ------------------------------------------------------------ reading

    def snapshot(self) -> dict:
        """A deep copy of every counter: {"modules": {...}, "intents": {...}, "total_calls", "total_errors", ...}.

        Returns:
            dict: A dictionary with ``since``, ``modules``, ``intents``, ``total_calls``,
                ``total_errors`` and ``total_rejected``.
        """
        with self._lock:
            modules = {k: v.view() for k, v in self._modules.items()}
            intents = {k: v.view() for k, v in self._intents.items()}
            since = self._since
        return {
            "since": since,
            "modules": dict(sorted(modules.items())),
            "intents": dict(sorted(intents.items())),
            "total_calls": sum(v["calls"] for v in modules.values()),
            "total_errors": sum(v["errors"] for v in modules.values()),
            "total_rejected": sum(v["rejected"] for v in modules.values()),
        }

    def slowest(self, n: int = 5, min_calls: int = 3) -> list[tuple[str, dict]]:
        """The module.intent rows with the highest p95 latency, ignoring rows with too few calls to judge.

        Args:
            n (int): How many items to return. Defaults to ``5``.
            min_calls (int): Minimum calls. Defaults to ``3``.

        Returns:
            list[tuple[str, dict]]: The module.intent rows with the highest p95 latency, ignoring
                rows with too few calls to judge.
        """
        rows = [(k, v) for k, v in self.snapshot()["intents"].items() if v["calls"] >= min_calls]
        rows.sort(key=lambda kv: (-kv[1]["p95_ms"], -kv[1]["mean_ms"], kv[0]))
        return rows[:n]

    def most_errors(self, n: int = 5) -> list[tuple[str, dict]]:
        """List the intents that fail most often.

        Args:
            n (int): How many items to return. Defaults to ``5``.

        Returns:
            list[tuple[str, dict]]: The intents that fail most often.
        """
        rows = [(k, v) for k, v in self.snapshot()["intents"].items() if v["errors"]]
        rows.sort(key=lambda kv: (-kv[1]["errors"], -kv[1]["error_rate"], kv[0]))
        return rows[:n]

    def problems(self) -> list[str]:
        """Plain sentences about modules that fail often, are slow, or keep being skipped by their breaker.

        Returns:
            list[str]: Plain sentences about modules that fail often, are slow, or keep being
                skipped by their breaker.
        """
        out: list[str] = []
        for name, v in self.snapshot()["modules"].items():
            if v["calls"] >= PROBLEM_MIN_CALLS and v["error_rate"] > PROBLEM_ERROR_RATE:
                out.append(f"{name} failed {v['errors']} of {v['calls']} calls ({v['error_rate']:.0%})")
            if v["calls"] >= SLOW_MIN_CALLS and v["p95_ms"] > SLOW_P95_MS:
                out.append(f"{name} is slow: p95 {v['p95_ms'] / 1000:.1f} s over {v['calls']} calls")
            if v["rejected"]:
                out.append(f"{name} was skipped {v['rejected']} time(s) because its circuit breaker was open")
        return out

    def summary(self) -> str:
        """Say in a sentence how many calls there were, how fast and with how many errors.

        Returns:
            str: The finished text.
        """
        s = self.snapshot()
        if not s["total_calls"] and not s["total_rejected"]:
            return "no module calls recorded yet"
        parts = []
        for name, v in sorted(s["modules"].items(), key=lambda kv: -kv[1]["calls"]):
            bit = f"{name} {v['calls']} calls"
            if v["errors"]:
                bit += f", {v['errors']} errors"
            if v["rejected"]:
                bit += f", {v['rejected']} skipped"
            if v["calls"]:
                bit += f", p95 {v['p95_ms']:.0f} ms"
            parts.append(bit)
        return f"{s['total_calls']} calls, {s['total_errors']} errors; " + "; ".join(parts)


    # ------------------------------------------------------------ history on disk

    def persist(self, directory: Path, now: Optional[datetime] = None, keep_days: int = 30) -> Optional[Path]:
        """Append one line (the per-module counters) to <directory>/metrics-YYYY-MM-DD.jsonl and delete day files older
        than *keep_days*. The counters are cumulative since start-up. Never raises; returns the file written, or None.

        Args:
            directory (Path): Directory to work in.
            now (Optional[datetime]): Current time (injectable for tests). Optional.
            keep_days (int): How many days to keep. Defaults to ``30``.

        Returns:
            Optional[Path]: The file written, or None. None if ``not snap['total_calls'] and (not
                snap['total_rejected'])`` or ``Exception`` is caught.
        """
        try:
            now = now or datetime.now()
            snap = self.snapshot()
            if not snap["total_calls"] and not snap["total_rejected"]:
                return None
            d = Path(directory)
            d.mkdir(parents=True, exist_ok=True)
            line = {"at": now.isoformat(timespec="seconds"), "since": snap["since"], "modules": snap["modules"],
                    "total_calls": snap["total_calls"], "total_errors": snap["total_errors"],
                    "total_rejected": snap["total_rejected"]}
            path = d / f"metrics-{now:%Y-%m-%d}.jsonl"
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(line, sort_keys=True) + "\n")
            cutoff = (now - timedelta(days=keep_days)).strftime("%Y-%m-%d")
            for old in d.glob("metrics-*.jsonl"):
                if old.stem[len("metrics-"):] < cutoff:
                    old.unlink()
            return path
        except Exception:
            logger.debug("metrics: could not persist", exc_info=True)
            return None


METRICS = ModuleMetrics()


def load_history(directory: Path, days: int = 7, now: Optional[datetime] = None) -> dict[str, dict]:
    """Per day, the most complete line written that day (counters restart with the process, so the line with the
    most calls is the best summary of the day). {"YYYY-MM-DD": line}.

    Args:
        directory (Path): Directory to work in.
        days (int): Number of days. Defaults to ``7``.
        now (Optional[datetime]): Current time (injectable for tests). Optional.

    Returns:
        dict[str, dict]: What was collected, with ``str`` keys.
    """
    now = now or datetime.now()
    first = (now - timedelta(days=days - 1)).strftime("%Y-%m-%d")
    out: dict[str, dict] = {}
    for f in sorted(Path(directory).glob("metrics-*.jsonl")):
        day = f.stem[len("metrics-"):]
        if day < first:
            continue
        best = None
        for raw in f.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            if best is None or row.get("total_calls", 0) >= best.get("total_calls", 0):
                best = row
        if best:
            out[day] = best
    return out


def history_report(directory: Path, days: int = 7, now: Optional[datetime] = None) -> str:
    """Show the saved daily figures as a table.

    Args:
        directory (Path): Directory to work in.
        days (int): Number of days. Defaults to ``7``.
        now (Optional[datetime]): Current time (injectable for tests). Optional.

    Returns:
        str: The saved daily figures as a table.
    """
    hist = load_history(directory, days, now)
    if not hist:
        return f"no metrics recorded in the last {days} day(s) (the heartbeat writes them hourly)"
    modules = sorted({m for row in hist.values() for m in row.get("modules", {})})
    lines = [f"Module calls / errors / p95 ms per day (last {days} days):",
             "module".ljust(14) + "".join(day[5:].rjust(18) for day in hist)]
    for m in modules:
        cells = []
        for row in hist.values():
            v = row.get("modules", {}).get(m)
            cells.append((f"{v['calls']}/{v['errors']}/{v['p95_ms']:.0f}" if v else "-").rjust(18))
        lines.append(m.ljust(14) + "".join(cells))
    return "\n".join(lines)


def main(argv: Optional[list] = None) -> int:
    """Show the present or saved figures from the command line.

    Args:
        argv (Optional[list]): Command-line arguments (defaults to ``sys.argv``).

    Returns:
        int: The present or saved figures from the command line.
    """
    import argparse
    ap = argparse.ArgumentParser(prog="python -m core.metrics", description="Per-module call history written by the heartbeat.")
    ap.add_argument("command", nargs="?", default="report", choices=("report",))
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parents[1] / "data" / "metrics"))
    ap.add_argument("--days", type=int, default=7)
    a = ap.parse_args(argv)
    print(history_report(Path(a.dir), max(1, a.days)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------------
# Orchestrator hook
# ---------------------------------------------------------------------------

def _breaker_row(orch: Any, module: str) -> dict:
    """Read a module's circuit breaker figures.

    Args:
        orch (Any): The Hestia orchestrator.
        module (str): The module to work with.

    Returns:
        dict: A module's circuit breaker figures.
    """
    try:
        status = getattr(orch, "circuit_breaker_status", None)
        if callable(status):
            status = status()
        row = (status or {}).get(module) or {}
        return row if isinstance(row, dict) else {}
    except Exception:
        return {}


def _is_open(row: dict) -> bool:
    """Return whether open.

    Args:
        row (dict): Database row.

    Returns:
        bool: True if open, otherwise False.
    """
    state = str(row.get("state", "")).lower()
    return state.endswith("open") and "half" not in state


def _failures(row: dict) -> Optional[int]:
    """Read how often a module's breaker has counted a failure.

    Args:
        row (dict): Database row.

    Returns:
        Optional[int]: How often a module's breaker has counted a failure.
    """
    v = row.get("total_failures")
    return v if isinstance(v, int) else None


def instrument_orchestrator_class(cls: type) -> type:
    """Wrap ``cls._dispatch_primary`` so every module call is counted. Idempotent; leaves the class alone if the
    method is missing. The wrapper never changes what the dispatch returns or raises.

    Returns:
        type: The same class.
    """
    original = getattr(cls, "_dispatch_primary", None)
    if original is None or getattr(original, "_hestia_metrics", False):
        return cls
    try:
        sig = inspect.signature(original)
    except (TypeError, ValueError):
        sig = None

    def _names(self, args, kwargs):
        """Find the module and intent in the arguments of a call.

        Args:
            args: Parsed command-line arguments.
            kwargs: The details by name.

        Returns:
            In this order: ``module`` and ``intent``.
        """
        module = intent = None
        if sig is not None:
            try:
                bound = sig.bind_partial(self, *args, **kwargs).arguments
                module = bound.get("primary_name") or bound.get("module") or bound.get("name")
                intent = bound.get("intent")
            except TypeError:
                pass
        if module is None:
            module = kwargs.get("primary_name", args[0] if args else None)
        if intent is None:
            intent = kwargs.get("intent", args[1] if len(args) > 1 else None)
        return module, intent

    @functools.wraps(original)
    def _dispatch_primary(self, *args, **kwargs):
        """Time a module's answer and note whether it failed.

        Args:
            *args: Extra positional arguments, passed through.
            **kwargs: Extra keyword arguments, passed through.

        Returns:
            The module's answer.
        """
        module, intent = _names(self, args, kwargs)
        before = _breaker_row(self, module)
        if _is_open(before):
            try:
                METRICS.record_rejected(module, intent)
            except Exception:
                logger.debug("Could not record module metrics.", exc_info=True)
            return original(self, *args, **kwargs)
        start = time.perf_counter()
        ok = False
        try:
            result = original(self, *args, **kwargs)
            ok = True
            return result
        finally:
            try:
                ms = (time.perf_counter() - start) * 1000
                if ok:
                    after = _breaker_row(self, module)
                    f1 = _failures(after)
                    # breakers are created lazily on the first failure, so no row before means zero failures
                    f0 = _failures(before) if before else (0 if f1 is not None else None)
                    if f0 is not None and f1 is not None and f1 > f0:
                        ok = False                    # the module failed and the orchestrator handled it
                METRICS.record(module, intent, ok, ms)
            except Exception:                         # never let bookkeeping fail a request
                logger.debug("Could not record module metrics.", exc_info=True)

    _dispatch_primary._hestia_metrics = True
    setattr(cls, "_dispatch_primary", _dispatch_primary)
    return cls
