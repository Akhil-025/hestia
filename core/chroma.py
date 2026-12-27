"""
core/chroma.py

Imports ChromaDB, the store behind document search (Athena), semantic memory (Mnemosyne) and photo search (Iris).

ChromaDB imports a telemetry exporter it never uses here. When another package upgraded one half of that exporter and
not the other, the import fails, and all three used to switch themselves off because of it. ``load`` then puts an empty
exporter in its place and tries again. Nothing is lost: Hestia sends no telemetry from ChromaDB.
"""
from __future__ import annotations

import importlib
import logging
import sys
import types
from typing import Any

logger = logging.getLogger(__name__)
_EXPORTER = "opentelemetry.exporter.otlp.proto.grpc"


def _drop(prefix: str) -> None:
    """Forget half-imported modules, so that the next import starts afresh.

    Args:
        prefix (str): The package.
    """
    for name in [n for n in sys.modules if n == prefix or n.startswith(prefix + ".")]:
        del sys.modules[name]


def _stand_in() -> None:
    """Put an exporter that does nothing where the broken one would be."""
    class OTLPSpanExporter:                                    # noqa: D401 - named like the class it replaces
        """Takes spans and drops them."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            """Accept whatever the real one accepts.

            Args:
                *args (Any): Ignored.
                **kwargs (Any): Ignored.
            """

        def export(self, spans: Any) -> int:
            """Drop the spans.

            Args:
                spans (Any): The colours of the parts.

            Returns:
                int: 0, which means success.
            """
            return 0

        def shutdown(self) -> None:
            """Nothing to close."""

        def force_flush(self, timeout_millis: int = 0) -> bool:
            """Nothing to flush.

            Args:
                timeout_millis (int): Ignored. Defaults to ``0``.

            Returns:
                bool: True.
            """
            return True

    _drop(_EXPORTER)
    package, module = types.ModuleType(_EXPORTER), types.ModuleType(_EXPORTER + ".trace_exporter")
    package.__path__ = []                                      # type: ignore[attr-defined]
    module.OTLPSpanExporter = OTLPSpanExporter                 # type: ignore[attr-defined]
    package.trace_exporter = module                            # type: ignore[attr-defined]
    sys.modules[_EXPORTER], sys.modules[_EXPORTER + ".trace_exporter"] = package, module


def load() -> Any:
    """The ``chromadb`` package.

    Returns:
        Any: The module.

    Raises:
        ImportError: When ChromaDB isn't installed, or is broken in a way that has nothing to do with telemetry.
    """
    try:
        return importlib.import_module("chromadb")
    except ImportError as exc:
        if "opentelemetry" not in f"{exc} {exc.name}":
            raise
        logger.info("ChromaDB's telemetry exporter is broken (%s); going on without it.", exc)
        _drop("chromadb")
        _stand_in()
        return importlib.import_module("chromadb")
