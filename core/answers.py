"""The shape of an answer to a named question: a state, when it was true, and the values."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

OK, UNAVAILABLE, UNKNOWN = "ok", "unavailable", "unknown"


def answer(state: str = OK, reason: str = "", **values) -> dict:
    """An answer. ``unavailable`` is "can't look", ``unknown`` is "looked, and can't tell"."""
    return {"state": state, "reason": reason, "as_of": datetime.now(timezone.utc).isoformat(timespec="seconds"), **values}


def inside_data(path: str) -> Path | None:
    """The file, only if it is one of Hestia's own under data/."""
    root, found = Path("data").resolve(), Path(str(path or "")).resolve()
    return found if found.is_file() and root in found.parents else None
