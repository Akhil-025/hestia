"""
modules/athena/exceptions.py

The errors that Athena raises, so that callers can tell them apart.
"""

class AthenaError(Exception):
    """Base exception for all Athena errors."""


class QueryError(AthenaError):
    """Raised when the full query pipeline fails."""


class LLMError(AthenaError):
    """Raised when LLM generation fails."""


class RAGError(AthenaError):
    """Raised when retrieval fails."""
