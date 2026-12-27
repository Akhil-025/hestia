"""Pluto, who looks after your money. The parts that other files need are named here."""

from .engine import PlutoEngine
from .config import PlutoConfig
from .db import DatabaseManager, PlutoDB
from .personal_finance import PersonalFinanceManager
from .market_intelligence import MarketIntelligenceManager
from .llm_client import LLMClient
from .health import HealthChecker
from .metrics import MetricsCollector
from .logging_config import configure_logging


def __getattr__(name):
    """LangGraphOrchestrator pulls in langgraph; load it only when asked for.

    Args:
        name: Name to use.

    Returns:
        The wanted class.

    Raises:
        AttributeError: For any other name.
    """
    if name == "LangGraphOrchestrator":
        from .agents import LangGraphOrchestrator
        return LangGraphOrchestrator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "PlutoEngine",
    "PlutoConfig",
    "DatabaseManager",
    "PlutoDB",
    "PersonalFinanceManager",
    "MarketIntelligenceManager",
    "LangGraphOrchestrator",
    "LLMClient",
    "HealthChecker",
    "MetricsCollector",
    "configure_logging",
]