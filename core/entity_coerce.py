"""
core/entity_coerce.py

Generic boundary coercion for NLU entities.

The model sometimes emits the wrong *type* for an entity (``topic=['gaps']``
instead of ``"gaps"``; ``amount=500`` vs ``"500"``). Modules generally call
``.strip()`` / ``.lower()`` on string entities, so a list there raised
``AttributeError`` (the logged Ares crash). This module normalises values once,
before any module sees them.

Rules
-----
* ``None`` values are dropped.
* A list/tuple/set of scalars under a ``STRING_FIELDS`` key becomes a
  ", "-joined string. Any other key (and lists of non-scalars) is unchanged.
* Keys starting with '_' (internal orchestrator state) are never touched.
* Scalars (str/int/float/bool) keep their type, so numeric fields stay numeric.
* Text is sanitised once for every module: control characters other than tab and newline are
  removed (a NUL byte breaks SQLite LIKE queries and log lines) and any single value longer than
  ``MAX_TEXT_CHARS`` is cut there, with a warning in the log. This applies to strings, including those inside
  lists, but not to '_' keys.
* Never raises; returns a new dict.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict

logger = logging.getLogger(__name__)

# Long enough for a pasted page of notes or an email body; short enough that a runaway paste or a bad client
# cannot push megabytes into a database row, an LLM prompt or a log line.
MAX_TEXT_CHARS = 50_000
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Keys that modules treat as free-text strings (they call .strip()/.lower()).
# Only these are flattened; every other key keeps its type, because modules
# legitimately use list values (e.g. Hermes ``ids``, ``attendees``).
STRING_FIELDS = frozenset({
    "topic", "query", "raw_query", "name", "content", "text", "title", "task",
    "description", "company", "location", "person", "subject", "category",
    "key", "value", "note", "message", "date", "time", "when", "goal",
    "habit", "event", "theme", "genre", "artist", "movie", "city", "source",
    "mode", "style", "language", "label", "pattern", "recipient", "sender",
})

_SCALARS = (str, int, float, bool)


def sanitize_text(value: str, key: str = "") -> str:
    """*value* without control characters (tab, newline and carriage return are kept), cut at MAX_TEXT_CHARS.

    Args:
        value (str): The value.
        key (str): Lookup key. Defaults to ``''``.

    Returns:
        str: The cleaned text.
    """
    cleaned = _CONTROL.sub("", value)
    if len(cleaned) > MAX_TEXT_CHARS:
        logger.warning("entity %r was %d characters; keeping the first %d", key, len(cleaned), MAX_TEXT_CHARS)
        cleaned = cleaned[:MAX_TEXT_CHARS]
    return cleaned


def _sanitize(value: Any, key: str) -> Any:
    """Clean a value of control characters and excess length, also inside lists and dicts.

    Args:
        value (Any): The value to work on.
        key (str): Lookup key.

    Returns:
        Any: The cleaned value.
    """
    if isinstance(value, str):
        return sanitize_text(value, key)
    if isinstance(value, list):
        return [sanitize_text(v, key) if isinstance(v, str) else v for v in value]
    if isinstance(value, tuple):
        return tuple(sanitize_text(v, key) if isinstance(v, str) else v for v in value)
    return value


def coerce_entities(entities: Any) -> Dict[str, Any]:
    """Give the details of a request the types the modules expect; what can't be converted stays as
    it was.

    Args:
        entities (Any): Entities the NLU extracted for this request.

    Returns:
        Dict[str, Any]: The cleaned entities.
    """
    if not isinstance(entities, dict):
        return {}
    out: Dict[str, Any] = {}
    for key, value in entities.items():
        if value is None:
            continue
        # "_"-prefixed keys are internal orchestrator state (e.g. the ids a
        # confirmation preview is bound to) and must keep their types.
        if (isinstance(value, (list, tuple, set))
                and str(key).lower() in STRING_FIELDS):
            items = list(value)
            if all(isinstance(v, _SCALARS) for v in items):
                value = ", ".join(str(v).strip() for v in items
                                  if str(v).strip())
        if not str(key).startswith("_"):
            try:
                value = _sanitize(value, str(key))
            except Exception:                     # never let sanitising lose the request
                logger.debug("could not sanitise entity %r", key, exc_info=True)
        out[key] = value
    return out
