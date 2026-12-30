"""What a module's answer proves: done, waiting for a yes, still going, failed, or unknown."""
from __future__ import annotations

import re
from typing import Any

DONE, CONFIRM, PENDING, FAILED, UNKNOWN = "done", "confirm", "pending", "failed", "unknown"

_STATUS = {
    DONE: "ok success successfully succeeded done completed verified created saved sent undone already_done applied processed indexed deleted booked paid scheduled exists",
    CONFIRM: "confirm needs_yes needs_phrase asking proposed planned",
    PENDING: "pending queued started running processing making waiting",
    FAILED: "failed cannot cannot_undo error unreachable offline not_allowed refused bad_value busy interrupted expired not_set_up module_unavailable "
            "missing_package not_windows no_radio unreadable too_long needs_input",
    UNKNOWN: "unknown unclear",
}
_BY_WORD = {word: state for state, words in _STATUS.items() for word in words.split()}
_BAD_START = re.compile(r"(?i)^(?:waiting|pending|awaiting|failed|error|unable to|could not|couldn't|cannot|please confirm|timed out)\b")
#: How the modules say that they did nothing, when they give no status.
_NOTHING = re.compile(r"(?i)^(?:(?:sorry|hm+)[,.]? )?(?:(?:i (?:can't|cannot|can not|couldn't|could not|didn't|did not|wasn't|won't|don't|do not|have no|found no|need)|there(?:'s| is| are| was) (?:no|nothing)|something went wrong|nothing (?:was|to)|that (?:didn't|doesn't|isn't|can't))\b"
                      r"|[^.!]{0,60}\b(?:isn't|aren't|not) (?:available|connected|set up|running|configured)\b)")
_UNSURE = re.compile(r"(?i)^i (?:can't|cannot|couldn't|could not) (?:confirm|tell whether|say whether|be sure)\b")


#: Sends whose handlers report a status, so words alone don't count as proof.
PROVEN = frozenset({"send_email", "create_event", "book_meeting_slot", "todoist_add_task", "todoist_complete_task", "post_channel"})


def consequential(intent: str) -> bool:
    """Whether repeating or wrongly assuming this could matter outside Hestia: a send, a payment, a deletion."""
    from core.autonomy import risk_of
    risk = str(risk_of(intent))
    if risk.upper().endswith("DESTRUCTIVE"):
        return True
    return risk.upper().endswith("EXTERNAL") and not intent.startswith("prometheus_")


def _did_nothing(raw: dict, message: str) -> bool:
    """Whether a reply without a status says that a change wasn't made: an excuse, a question back, or a module that is unsure itself.

    Args:
        raw (dict): The module's response.
        message (str): Its words.

    Returns:
        bool: True if so.
    """
    first = re.split(r"(?<=[.!?])\s", message, maxsplit=1)[0]
    try:
        unsure = raw.get("confidence") is not None and float(raw["confidence"]) < 0.5
    except (TypeError, ValueError):
        unsure = False
    return unsure or bool(_NOTHING.match(message)) or first.endswith("?") and message.rstrip().endswith(("?", first, ".", "\"")) and len(message) < 200 and not re.search(r"(?i)\b(?:logged|saved|added|set|done|created|blocked|noted)\b", message)


def outcome(raw: Any, *, writes: bool = False, proof: bool = False) -> str:
    """Classifies a response.

    Args:
        raw (Any): The module's response.
        writes (bool): The request changes something, so an unfamiliar status is not taken as success.
        proof (bool): Words alone are not enough: a done status or a true ``ok``/``success`` is needed.
    """
    if not isinstance(raw, dict):
        return UNKNOWN
    data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
    if raw.get("needs_confirmation") or data.get("needs_confirmation"):
        return CONFIRM
    states, unfamiliar, stated = [], False, False
    for result in (raw, data):
        if result.get("error") or any(key in result and result[key] is not None and not result[key] for key in ("success", "ok")):
            return FAILED
        stated = stated or result.get("ok") is True or result.get("success") is True or result.get("verified") is True
        word = str(result.get("status") or "").lower().strip()
        if word:
            state = _BY_WORD.get(word)
            states.append(state)
            unfamiliar = unfamiliar or state is None
    for state in (FAILED, UNKNOWN, CONFIRM, PENDING):
        if state in states:
            return state
    message = str(raw.get("response") or "").strip()
    if _UNSURE.match(message):
        return UNKNOWN
    if _BAD_START.match(message):
        return PENDING if re.match(r"(?i)^(?:waiting|pending|awaiting)", message) else FAILED
    stated = stated or DONE in states
    if stated:
        return DONE
    if writes and not proof and not states and _did_nothing(raw, message):
        return FAILED
    if proof or unfamiliar and writes:
        return UNKNOWN
    return DONE if message or data else UNKNOWN
