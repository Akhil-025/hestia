"""
core/wake_phrase.py

Finds "Hey Hestia" at the start of what a phone heard. Speech recognition rarely knows the name and writes "Hey, Estia" or
"Hey has tia", so the words are compared by likeness. A greeting is needed unless the name itself was heard clearly.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

NAME = "hestia"
_GREETING = {"hey", "hay", "hei", "hi", "hello", "ok", "okay", "a", "he", "hate", "yo", "listen"}


def _like(word: str) -> float:
    """How much a word looks like the name.

    Args:
        word (str): The word in small letters.

    Returns:
        float: 0 to 1.
    """
    return SequenceMatcher(None, word, NAME).ratio()


def woke(text: str) -> tuple[bool, str]:
    """Whether some words begin with the wake phrase.

    Args:
        text (str): What was heard.

    Returns:
        tuple[bool, str]: Whether it did, and what you said after it.
    """
    words = [(m.group().lower(), m.end()) for m in re.finditer(r"[A-Za-z']+", text or "")][:5]
    for i in range(min(3, len(words))):                                 # "um, hey Hestia" still counts
        before = {w for w, _ in words[:i]}
        greeted = i > 0 and words[i - 1][0] in _GREETING
        if i > 0 and not greeted and before - _GREETING - {"um", "uh", "so", "and"}:
            break
        for n in (1, 2):                                                # one word, or a name split in two
            part = words[i:i + n]
            name = "".join(w for w, _ in part) if n == 1 or part[-1][0] in ("tia", "tea", "dia", "ia", "tiya", "deer", "dear") else ""
            if len(part) == n and _like(re.sub(r"(?:tea|dia|deer|dear|tiya)$", "tia", name) if n == 2 else name) >= (0.72 if greeted else 0.9):
                return True, re.sub(r"^[\s,.!?:;-]+", "", text[part[-1][1]:]).strip()
    return False, ""
