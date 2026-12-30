"""
modules/hermes/guard.py

The send guard. Before an email goes out, it is checked for the usual
regrets: a recipient who isn't among your contacts, "attached" with nothing
attached, something that looks like a password, card or account number, a
message sent in the middle of the night, or a body that is mostly capitals.
Each warning is added to the confirmation question; you still decide.
(Sorting unread mail is ``inbox_zero``'s job, in the engine.)
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Iterable, Optional

_ATTACH_RE = re.compile(r"\b(?:attached|attachment|enclosed|i'?ve attached)\b", re.I)
_SECRET_RE = re.compile(
    r"\b(?:password|passcode|pin|otp|one[- ]time code|cvv|ssn|aadhaar|pan number)\b(?:\s*[:=]\s*\S+|\s+is\s+\S+|\s+\d{3,}\b)"
    r"|\b(?:\d[ -]?){13,19}\b", re.I)


def check_draft(to: str, subject: str, body: str, *, known: Iterable[str] = (), now: Optional[datetime] = None,
                has_attachment: bool = False) -> list[str]:
    """Warnings worth hearing before an email is sent.

    Args:
        to (str): Recipient address.
        subject (str): Subject line.
        body (str): Body text.
        known (Iterable[str]): Your saved contacts' addresses. Defaults to ``()``.
        now (Optional[datetime]): The time of sending (local). Optional; now.
        has_attachment (bool): Whether a file is attached. Defaults to ``False``.

    Returns:
        list[str]: Short warnings, most important first; empty when nothing stands out.
    """
    warn = []
    text = f"{subject}\n{body}"
    if _SECRET_RE.search(text):
        warn.append("it seems to contain a password, code or card/account number")
    if _ATTACH_RE.search(body or "") and not has_attachment:
        warn.append("it mentions an attachment, but nothing is attached")
    known_l = {k.lower() for k in known if k}
    if known_l and to and to.lower() not in known_l:
        warn.append(f"{to} isn't one of your saved contacts")
    letters = [c for c in body or "" if c.isalpha()]
    if len(letters) > 40 and sum(c.isupper() for c in letters) / len(letters) > 0.6:
        warn.append("most of it is in capitals")
    hour = (now or datetime.now()).hour
    if hour >= 23 or hour < 6:
        warn.append("it's the middle of the night; it could wait until morning")
    return warn
