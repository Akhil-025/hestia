"""
core/replies.py

The few small helpers that the module engines share for reading a request and shaping a reply.
"""
from __future__ import annotations

from typing import Any, Optional


def ok(
    response: str,
    data: Optional[dict[str, Any]] = None,
    confidence: float = 0.9,
) -> dict[str, Any]:
    """Build a normal answer.

    Args:
        response (str): Response to inspect.
        data (Optional[dict[str, Any]]): Input data. Optional.
        confidence (float): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

    Returns:
        dict[str, Any]: Response dict with the reply text under ``response``.
    """
    return {"response": response, "data": data or {}, "confidence": confidence}


def err(response: str) -> dict[str, Any]:
    """Build an answer for something that didn't work.

    Args:
        response (str): Response to inspect.

    Returns:
        dict[str, Any]: Response dict with the reply text under ``response``.
    """
    return {"response": response, "data": {}, "confidence": 0.0}


def clarify(question: str) -> dict[str, Any]:
    """Build a question back to you.

    Args:
        question (str): The user's question.

    Returns:
        dict[str, Any]: Response dict with the reply text under ``response``.
    """
    return {
        "response": question,
        "data": {"needs_clarification": True},
        "confidence": 0.5,
    }


def extract(entities: dict, *keys: str) -> str:
    """Return the first non-empty string value found under any of *keys*.

    Args:
        entities (dict): Entities the NLU extracted for this request.
        *keys (str): The names to try, in this order.

    Returns:
        str: The parsed value.
    """
    for key in keys:
        value = entities.get(key)
        if value and str(value).strip():
            return str(value).strip()
    return ""


def truthy(value: Any) -> bool:
    """True for True or a spoken-ish yes ("yes", "true", "review it"); False
    for None, False and anything else.

    Args:
        value (Any): The value to work on.

    Returns:
        bool: True for yes, False for no.
    """
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"true", "yes", "y", "1", "on", "submit", "review"}


def bounded_int(value: Any, default: int, low: int, high: int) -> int:
    """Read a whole number and keep it within limits; the default when it isn't one.

    Args:
        value (Any): The value to work on.
        default (int): Value to fall back to.
        low (int): The least allowed value.
        high (int): The greatest allowed value.

    Returns:
        int: The number, within the limits.
    """
    try:
        return max(low, min(int(value), high))
    except (TypeError, ValueError):
        return default
