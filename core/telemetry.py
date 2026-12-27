"""
core/telemetry.py

Traces and metrics in the OpenTelemetry format, for tools such as Grafana or Jaeger. Off unless ``telemetry.enabled`` is
true, and it sends nothing anywhere except to the address you set. Without the ``opentelemetry`` packages it does nothing.

Names of intents and modules, times and results are recorded. What you said and what Hestia answered are not.
"""
from __future__ import annotations

import logging
import re
from contextlib import contextmanager
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)
_tracer: Any = None


def setup(config: Optional[dict], exporter: Any = None) -> bool:
    """Switch tracing on.

    Args:
        config (Optional[dict]): The ``telemetry:`` section: ``enabled``, ``endpoint`` (OTLP over HTTP) or ``file``.
        exporter (Any): Where spans go; chosen from the config when omitted.

    Returns:
        bool: Whether it is on.
    """
    global _tracer
    cfg = config or {}
    if not cfg.get("enabled") and exporter is None:
        _tracer = None
        return False
    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor
        made = exporter
        if made is None and cfg.get("endpoint"):
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            made = OTLPSpanExporter(endpoint=str(cfg["endpoint"]))
        if made is None:
            from pathlib import Path
            path = Path(str(cfg.get("file") or "logs/traces.jsonl"))
            path.parent.mkdir(parents=True, exist_ok=True)
            made = ConsoleSpanExporter(out=path.open("a", encoding="utf-8"), formatter=lambda s: s.to_json(indent=None) + "\n")
        provider = TracerProvider(resource=Resource.create({"service.name": "hestia"}))
        provider.add_span_processor(SimpleSpanProcessor(made) if exporter is not None else BatchSpanProcessor(made))
        _tracer = provider.get_tracer("hestia")
        return True
    except ImportError:
        logger.warning("telemetry.enabled is set, but the opentelemetry packages aren't installed.")
        return False


@contextmanager
def span(name: str, **facts: Any) -> Iterator[Any]:
    """Time a piece of work.

    Args:
        name (str): What it is.
        **facts (Any): Short facts about it; never what you said.

    Yields:
        Any: The span, or None when tracing is off.
    """
    if _tracer is None:
        yield None
        return
    from core.trace import correlation_id
    with _tracer.start_as_current_span(name) as s:
        for k, v in {**facts, "hestia.request": correlation_id() or ""}.items():
            s.set_attribute(k, v if isinstance(v, (int, float, bool)) else str(v))
        yield s


def prometheus(snapshot: dict, values: Optional[dict] = None) -> str:
    """The counters in the text format Prometheus reads.

    Args:
        snapshot (dict): ``core.metrics`` counters by module or intent: ``calls``, ``errors`` and ``p95_ms``.

        values (Optional[dict]): Single numbers by name, such as ``jobs_waiting``. Optional.

    Returns:
        str: The text.
    """
    out = ["# TYPE hestia_calls_total counter", "# TYPE hestia_errors_total counter", "# TYPE hestia_latency_p95_ms gauge"]
    for name, r in sorted(snapshot.items()):
        tag = '{name="' + str(name).replace("\\", "").replace('"', "") + '"}'
        out += [f"hestia_calls_total{tag} {int(r.get('calls') or 0)}", f"hestia_errors_total{tag} {int(r.get('errors') or 0)}", f"hestia_latency_p95_ms{tag} {float(r.get('p95_ms') or 0):.1f}"]
    for name, v in sorted((values or {}).items()):
        key = "hestia_" + re.sub(r"\W+", "_", str(name))
        out += [f"# TYPE {key} gauge", f"{key} {float(v):g}"]
    return "\n".join(out) + "\n"
