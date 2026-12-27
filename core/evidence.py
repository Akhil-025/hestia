"""
core/evidence.py

Checks an answer against what it was made from, sentence by sentence, without asking a language model: do the words, the
numbers and the "not"s of a claim occur together in one of the sources? The result is a label for each claim and one for the
whole. It finds claims with nothing behind them; it can't tell whether a source itself is right.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_STOP = frozenset("a an and are as at be been but by can did do does for from had has have he her his i if in into is it its may more most my no nor not of on or our she so some such than that the their them then there these they this those to was we were what when which who will with would you your also about over under between during".split())
_NOT = re.compile(r"\b(?:not|no|never|none|without|cannot|\w+n't|neither|failed to)\b", re.I)
_NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class Claim:
    """One sentence and how well it is backed."""

    text: str
    label: str
    score: float
    source: int
    quote: str = ""


def _stem(w: str) -> str:
    """A word without its usual endings.

    Args:
        w (str): The word.

    Returns:
        str: Its stem.
    """
    w = re.sub(r"(?:ies)$", "y", w)
    return re.sub(r"(?:ations?|ing|edly|ed|ly|es|s|e)$", "", w) if len(w) > 4 else w


def words(text: str) -> set[str]:
    """The words of a text that carry meaning.

    Args:
        text (str): The text.

    Returns:
        set[str]: Their stems.
    """
    return {_stem(w) for w in re.findall(r"[^\W\d_]{2,}", text.lower()) if w not in _STOP}


def numbers(text: str) -> set[float]:
    """The numbers in a text.

    Args:
        text (str): The text.

    Returns:
        set[float]: The numbers in a text.
    """
    return {float(x.replace(",", "")) for x in _NUM.findall(text)}


def sentences(text: str) -> list[str]:
    """A text in sentences.

    Args:
        text (str): The text.

    Returns:
        list[str]: A text in sentences.
    """
    return [s.strip(" -*•\t") for s in re.split(r"(?<=[.!?])\s+(?=[\"“'(]?[^\W\d_a-z]|\d)|\n+", text) if len(s.strip(" -*•\t")) > 2]


def support(claim: str, source: str) -> tuple[float, str]:
    """How well a source backs a claim.

    Args:
        claim (str): The statement to check.
        source (str): The text that should prove it.

    Returns:
        tuple[float, str]: 0 to 1, and the passage that backs it best.
    """
    w, nums, best, where = words(claim), numbers(claim), 0.0, ""
    if not w and not nums:
        return 1.0, ""
    parts = sentences(source)
    for i, s in enumerate(parts):
        for passage in (s, " ".join(parts[i:i + 2])):
            have, there = words(passage), numbers(passage)
            score = len(w & have) / len(w) if w else 1.0
            if nums:
                hit = sum(any(abs(n - t) <= max(1e-9, abs(n) * 0.006) for t in there) for n in nums) / len(nums)
                score = score * 0.5 + hit * 0.5 if hit == 1 else min(score, 0.45) * (0.5 + hit / 2)
            if bool(_NOT.search(claim)) != bool(_NOT.search(passage)) and score > 0.5:
                score *= 0.55
            if score > best:
                best, where = score, passage
    return round(best, 2), where[:300]


def check(answer: str, sources: list[str]) -> dict:
    """Check an answer.

    Args:
        answer (str): The answer to check.
        sources (list[str]): What it was made from.

    Returns:
        dict: ``claims``, ``confidence`` (0 to 1), ``label`` (well supported, partly supported or unsupported) and ``weak`` claims.
    """
    out = []
    for s in sentences(answer):
        if s.endswith("?") or len(words(s)) < 2 and not numbers(s):
            continue
        scored = [(*support(s, src), i) for i, src in enumerate(sources)]
        score, quote, i = max(scored, default=(0.0, "", -1))
        out.append(Claim(s, "supported" if score >= 0.7 else "partly" if score >= 0.45 else "unsupported", score, i if score >= 0.45 else -1, quote if score >= 0.45 else ""))
    if not out:
        return {"claims": [], "confidence": 0.0, "label": "nothing to check", "weak": []}
    conf = sum(c.score for c in out) / len(out) * (1 - 0.4 * sum(c.label == "unsupported" for c in out) / len(out))
    return {"claims": out, "confidence": round(conf, 2), "label": "well supported" if conf >= 0.7 and not any(c.label == "unsupported" for c in out) else "partly supported" if conf >= 0.4 else "unsupported", "weak": [c.text for c in out if c.label == "unsupported"]}
