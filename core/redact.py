"""
core/redact.py

Hides passwords, keys, card numbers and one-time codes in a text before it leaves this computer or is written to a log.

It goes by patterns, so a secret with an unusual form can slip through. The values of your own keys (``.env``) are known exactly and
are always hidden.
"""
from __future__ import annotations

import os
import re

HIDDEN = "[hidden]"

_KEYS = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"
    r"|\b(?:sk|pk|rk)[-_][\w-]{16,}|\bnvapi-[\w-]{16,}|\bgsk_\w{20,}|\bhf_\w{20,}|\b(?:ghp|gho|ghu|ghs|github_pat)_\w{20,}|\bxox[abprs]-[\w-]{10,}"
    r"|\bAKIA[0-9A-Z]{16}\b|\bAIza[\w-]{30,}|\b\d{8,10}:AA[\w-]{30,}|\beyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]{8,}", re.S)
_NAMED = re.compile(r"(?i)\b((?:[\w-]*(?:password|passwd|passcode|passphrase|api[ _-]?key|access[ _-]?token|auth[ _-]?token|secret(?:[ _-]?key)?)|pwd|pin|cvv|cvc|upi pin|m-?pin)[\"']?\s*(?:is|:|=)\s*[\"']?)([^\s\"'&,;]{3,})")
_CODE = re.compile(r"(?i)\b(otp|one[- ]time (?:password|code|pin)|(?:verification|security|login|sign[- ]?in|confirmation) code)\b([^\n\d]{0,40}?)\b(\d{4,8})\b")
_CODE_FIRST = re.compile(r"(?i)\b(\d{4,8})(\s+is\s+(?:your|the)\s+[^\n.]{0,30}?(?:otp|code|password)\b)")
_LOGIN_URL = re.compile(r"(?i)([?&](?:access_token|refresh_token|id_token|api_?key|key|token|password|secret|session(?:id)?|auth|sig(?:nature)?)=)([^&#\s]+)|(://[^/\s:@]+:)([^@\s/]+)(?=@)")
_BEARER = re.compile(r"(?i)\b(bearer\s+)(?=\S*\d)[\w.~+/=-]{12,}")
_CARD = re.compile(r"(?<![\d.])\d(?:[ -]?\d){12,18}(?![\d.])")
_SECRET_NAME = re.compile(r"KEY|TOKEN|PASSWORD|SECRET|PASSPHRASE", re.I)


def _is_card(digits: str) -> bool:
    """Whether a number has the check digit of a payment card.

    Args:
        digits (str): Only digits.

    Returns:
        bool: True for 13 to 19 digits that pass the Luhn test.
    """
    total = 0
    for i, c in enumerate(reversed(digits)):
        n = int(c) * (1 + i % 2)
        total += n - 9 if n > 9 else n
    return 13 <= len(digits) <= 19 and total % 10 == 0


def redact(text: str) -> str:
    """Replace what looks like a secret with ``[hidden]``.

    Args:
        text (str): Any text.

    Returns:
        str: The same text without keys, passwords, one-time codes and card numbers.
    """
    if not text:
        return text
    own = {v.strip() for k, v in os.environ.items() if _SECRET_NAME.search(k) and len(v.strip()) >= 8 and not re.search(r"[/\\]", v)}
    for v in sorted(own, key=len, reverse=True):
        text = text.replace(v, HIDDEN)
    text = _KEYS.sub(HIDDEN, text)
    text = _LOGIN_URL.sub(lambda m: (m[1] or m[3]) + HIDDEN, text)
    text = _BEARER.sub(lambda m: m[1] + HIDDEN, text)
    text = _NAMED.sub(lambda m: m[1] + HIDDEN if m[2] != HIDDEN and (m[1].rstrip(" \"'")[-1:] in ":=" or re.search(r"\d", m[2])) else m[0], text)
    text = _CODE.sub(lambda m: m[1] + m[2] + HIDDEN, text)
    text = _CODE_FIRST.sub(lambda m: HIDDEN + m[2], text)
    return _CARD.sub(lambda m: HIDDEN if _is_card(re.sub(r"\D", "", m[0])) else m[0], text)
