"""
core/entity_ground.py

A number the language model takes out of a request must stand in the request. A small model turns "log 300 for tea" into 3000
now and then, and that would be saved as your expense. ``ground`` puts the number from your own words back where there can be
no doubt which one is meant, and otherwise leaves the value out, so that the module asks.
"""
from __future__ import annotations

import re
from typing import Any

_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
          "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_BIG = {"k": 1e3, "thousand": 1e3, "hazaar": 1e3, "hazar": 1e3, "hundred": 1e2, "sau": 1e2, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "l": 1e5, "crore": 1e7, "crores": 1e7, "cr": 1e7, "million": 1e6, "m": 1e6, "billion": 1e9, "dozen": 12}
_FIGURE = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?|\.\d+) ?(k|thousand|hazaa?r|hundred|sau|lakhs?|lacs?|crores?|cr|million|billion|dozen)?(?![\d])", re.I)
_PLAIN = re.compile(r"^\s*(?:rs\.?|inr|₹|\$|€|£)?\s*(-?\d[\d,]*(?:\.\d+)?)\s*(%|percent|rupees|rs|inr|kg|kgs|lbs?|g|ml|l|litres?|liters?|oz|km|miles?|kcal|cal|calories|hours?|hrs?|h|minutes?|mins?|min|days?|weeks?|months?|years?)?\s*$", re.I)
#: Values that are worked out from the words rather than copied.
_FREE = re.compile(r"date|time|day|due|deadline|when|start|end|until|id$|_id|phone|number$|version|url|path|zone|lat|lon|code|isbn|year$|horizon|seed", re.I)


def figures(text: str) -> list[float]:
    """Every number in a text, in digits or words.

    Args:
        text (str): The request.

    Returns:
        list[float]: The numbers.
    """
    out: list[float] = []
    for m in _FIGURE.finditer(text or ""):
        n = float(m[1].replace(",", ""))
        out.append(n * _BIG.get((m[2] or "").lower(), 1))
        if m[2]:
            out.append(n)
    total = part = 0.0
    seen = False
    for w in [*re.findall(r"[a-z]+", (text or "").lower()), ""]:
        if w in _UNITS:
            part, seen = part + _UNITS[w], True
        elif seen and w in _BIG:
            total, part = total + (part or 1) * _BIG[w], 0.0
        elif seen and w == "and":
            continue
        elif seen:
            out.append(total + part)
            total, part, seen = 0.0, 0.0, False
    if re.search(r"\bhalf\b", text or "", re.I):
        out += [0.5, *[n + 0.5 for n in out]]
    if re.search(r"\b(?:an?|single|once)\b", text or "", re.I):
        out.append(1.0)
    if re.search(r"\b(?:couple|twice|pair)\b", text or "", re.I):
        out.append(2.0)
    return out


def _scales(key: str) -> tuple[float, ...]:
    """What a value may have been converted by.

    Args:
        key (str): The name of the value.

    Returns:
        tuple[float, ...]: Factors.
    """
    k = key.lower()
    if re.search(r"hour|minute|duration|second|length", k):
        return (1, 60, 1 / 60, 3600)
    if re.search(r"ml|litre|liter|water|volume|weight|kg|gram|distance", k):
        return (1, 1000, 1 / 1000, 250, 2.20462, 1 / 2.20462)
    if re.search(r"percent|rate|prob|progress|share|return|inflation|growth", k):
        return (1, 100, 1 / 100)
    if re.search(r"year|month|tenure|term|period", k):
        return (1, 12, 1 / 12)
    return (1,)


def ground(entities: dict[str, Any], text: str) -> dict[str, Any]:
    """Keep only numbers that stand in the request.

    Args:
        entities (dict[str, Any]): What the language model took out of it.
        text (str): The request.

    Returns:
        dict[str, Any]: The same, with invented numbers put right or left out.
    """
    numeric: dict[str, float] = {}
    for k, v in (entities or {}).items():
        if isinstance(v, bool) or _FREE.search(k):
            continue
        if isinstance(v, (int, float)):
            numeric[k] = float(v)
        elif isinstance(v, str) and (m := _PLAIN.match(v)):
            numeric[k] = float(m[1].replace(",", ""))
    if not numeric:
        return entities
    said = figures(text)
    wrong = [k for k, v in numeric.items() if not any(abs(abs(v) - n * f) <= 0.011 * max(1.0, abs(v)) for n in said for f in _scales(k))]
    if not wrong:
        return entities
    out = dict(entities)
    digits = {float(m[1].replace(",", "")) * _BIG.get((m[2] or "").lower(), 1) for m in _FIGURE.finditer(text or "")}
    if len(wrong) == 1 and len(numeric) == 1 and len(digits) == 1:
        n = digits.pop()
        out[wrong[0]] = str(int(n) if n == int(n) else n) if isinstance(entities[wrong[0]], str) else n
        return out
    for k in wrong:
        out.pop(k)
    return out
