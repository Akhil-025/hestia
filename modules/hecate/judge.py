"""
modules/hecate/judge.py

Hecate's judgement of what the modules bring back: whether a result is any use, whether two of them contradict each other, and what of
the goal is still uncovered. It works without a language model, so it never lets a result through because a model was in a good mood.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from core.evidence import numbers, sentences, words

#: Answers that say, in one way or another, that there is nothing to say.
_EMPTY = re.compile(r"^(?:I (?:remember|found|know|have|see) (?:nothing|no\b)|(?:There (?:is|are)|You have|You) (?:nothing|no|haven't)\b|No (?:relevant|matching|documents?|results?|papers?|headlines?|facts?|notes?|articles?)\b|Nothing (?:found|matches|recorded|to report)|None of\b|I haven't (?:tracked|got|saved)|Nobody\b)", re.I)
_FAILED = re.compile(r"^(?:I (?:couldn't|could not|can't|cannot|had trouble|don't have|don't know|can't judge|need (?:a|your|the|to know|more|signals))|Something went wrong|The model on this computer gave no text|No model could|Neither a free model|None of the free|That needs one more package|Wikipedia has no article|The \w+ module has been failing|Which\b.*\?$|What should I\b)", re.I)
_DOWN = ("cannot", "error", "unreachable", "offline", "not_set_up", "refused", "missing_package", "module_unavailable", "failed")
#: "Nothing presses this week" is a finding, not a missing answer.
_GOOD_NEWS = {"load", "goals", "body", "time", "mail"}
_UNIT = r"(?:%|°\s?[cf]|[cf]|kwh|kw|mw|wh|w|v|a|ah|mah|kg|g|mg|t|km/h|m/s|km|cm|mm|nm|m|mpa|gpa|kpa|pa|bar|psi|hz|khz|mhz|ghz|j|kj|mj|k|years?|days?|hours?|minutes?|seconds?|rupees|rs|inr|dollars|usd|euros?|eur|crores?|lakhs?|million|billion)"
_FIGURE = re.compile(rf"(?P<n>\d[\d,]*(?:\.\d+)?)\s*(?P<u>{_UNIT})\b", re.I)


def grade(response: Optional[dict], topic: str = "", about: bool = False, strength: str = "") -> tuple[float, str]:
    """How much use a result is.

    Args:
        response (Optional[dict]): What the module answered.
        topic (str): The subject. Defaults to ``''``.
        about (bool): Whether the answer has to be about the subject. Defaults to ``False``.
        strength (str): What was asked for. Defaults to ``''``.

    Returns:
        tuple[float, str]: 0 to 1, and why it isn't more.
    """
    if not isinstance(response, dict):
        return 0.0, "gave no answer"
    text = str(response.get("response") or "").strip()
    data: Any = response.get("data") if isinstance(response.get("data"), dict) else {}
    if not text:
        return 0.0, "gave no answer"
    if response.get("refused"):
        return 0.0, "isn't allowed to by your rules"
    if any(d.get("ok") is False or d.get("success") is False or
           str(d.get("status", "")).lower() in (*_DOWN, "waiting", "pending", "cancelled", "blocked", "denied", "timeout")
           for d in (response, data)):
        return 0.0, "provider did not complete"
    if response.get("error") or data.get("status") in _DOWN or _FAILED.match(text):
        return 0.0, _short(text)
    if _EMPTY.match(text) and strength not in _GOOD_NEWS:
        return 0.2, "had nothing on it"
    hits = data.get("hits")
    if strength == "known" and isinstance(hits, list) and hits and all(isinstance(h, dict) and h.get("kind") == "conversation" for h in hits):
        return 0.3, "only remembers that you talked about it"
    if response.get("needs_confirmation"):
        return 0.0, "wanted a yes from you first"
    if about and topic:
        want = words(topic)
        if want and not want & words(text):
            return 0.3, "answered something else"
    conf = response.get("confidence")
    try:
        sure = float(conf) if conf is not None else 0.8
    except (TypeError, ValueError):
        sure = 0.8
    if sure < 0.35:
        return 0.25, "wasn't sure of it"
    return round(min(0.95, 0.55 + 0.4 * sure) - (0.15 if len(text) < 25 and strength in ("overview", "web", "risks", "ideas") else 0), 2), ""


def _short(text: str) -> str:
    """The first sentence of an apology.

    Args:
        text (str): The answer.

    Returns:
        str: At most 120 characters.
    """
    one = re.split(r"(?<=[.!?])\s", " ".join(text.split()), maxsplit=1)[0]
    return one if len(one) <= 120 else one[:117].rsplit(" ", 1)[0] + "..."


def _figures(text: str) -> list[tuple[float, str, set, str]]:
    """The figures with units in a text, with the words around them.

    Args:
        text (str): The text.

    Returns:
        list[tuple[float, str, set, str]]: Value, unit, words and sentence.
    """
    out = []
    for s in sentences(text):
        for m in _FIGURE.finditer(s):
            u = re.sub(r"s$", "", m["u"].lower().replace(" ", ""))
            out.append((float(m["n"].replace(",", "")), u, words(_FIGURE.sub(" ", s)), s))
    return out


def clashes(rows: list[tuple[str, str]]) -> list[dict]:
    """Where two sources give different figures for the same thing.

    Args:
        rows (list[tuple[str, str]]): Who said it and the text.

    Returns:
        list[dict]: ``a`` and ``b`` (who), ``first`` and ``second`` (their sentences), ``about`` (the words they share).
    """
    seen, out = [(who, _figures(t)) for who, t in rows], []
    for i, (a, xs) in enumerate(seen):
        for b, ys in seen[i + 1:]:
            if a == b:
                continue
            for n, u, w, s in xs:
                for n2, u2, w2, s2 in ys:
                    both = w & w2
                    if u != u2 or len(both) < 3 or len(both) < 0.6 * min(len(w), len(w2)):
                        continue
                    if abs(n - n2) <= 0.05 * max(abs(n), abs(n2)) or any(abs(n - x) <= 0.05 * max(n, x) for x in numbers(s2)) or any(abs(n2 - x) <= 0.05 * max(n2, x) for x in numbers(s)):
                        continue
                    if not any(o["first"] == s and o["second"] == s2 for o in out):
                        out.append({"a": a, "b": b, "first": s[:240], "second": s2[:240], "about": " ".join(sorted(both))})
    return out[:4]
