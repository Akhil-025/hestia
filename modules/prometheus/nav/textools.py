"""
Comet's "inline assistant", for any text: what you selected in the browser, what you copied, or text in the request.
Summarise, explain, define, translate, rephrase/fix/shorten/formalise, draft a reply, extract to-dos, and fact-check
(through the answer engine). Clipboard reading is optional (pyperclip or tkinter).
"""
from __future__ import annotations

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

OPS = [
    ("factcheck", r"fact[- ]?check|is (?:this|it) true|verify"),
    ("translate", r"translat|\bin (?:hindi|english|french|german|spanish|tamil|telugu|marathi|bengali|kannada|malayalam|gujarati|punjabi|urdu|japanese|chinese|arabic|russian|italian|portuguese)\b"),
    ("define", r"\bdefine\b|definition|what does .{1,40} mean|meaning of"),
    ("todo", r"to-?dos?|action items|tasks? from|what do i (?:need|have) to do"),
    ("reply", r"draft (?:a )?reply|reply to|respond to|write back"),
    ("rephrase", r"rephrase|rewrite|reword|fix (?:the )?grammar|proofread|polish|improve|shorten|make (?:it|this) (?:shorter|formal|casual|polite|friendly|professional|clearer)|simplify"),
    ("explain", r"\bexplain|eli5|in simple terms|what does (?:this|it) mean"),
    ("summarize", r"summari[sz]e|tl;?dr|gist|key points|sum up|brief me"),
]

LANGS = ("hindi english french german spanish tamil telugu marathi bengali kannada malayalam gujarati punjabi urdu "
         "japanese chinese korean arabic russian italian portuguese dutch").split()


def detect_op(text: str) -> str:
    """Recognise what should be done with a text: translate, explain, shorten.

    Args:
        text (str): The text to work on.

    Returns:
        str: What should be done with a text.
    """
    t = (text or "").lower()
    for op, rx in OPS:
        if re.search(rx, t):
            return op
    return "summarize"


def clipboard() -> Optional[str]:
    """Read what you copied.

    Returns:
        Optional[str]: What you copied. None if ``Exception`` is caught.
    """
    try:
        import pyperclip  # optional
        v = pyperclip.paste()
        if v:
            return v
    except Exception:
        logger.debug("pyperclip unavailable", exc_info=True)
    try:
        import tkinter
        r = tkinter.Tk()
        r.withdraw()
        try:
            return r.clipboard_get()
        finally:
            r.destroy()
    except Exception:
        return None


def inline_text(request: str) -> Optional[str]:
    """Text given in the request itself: quoted, or after a colon.

    Args:
        request (str): The incoming request.

    Returns:
        Optional[str]: Text given in the request itself: quoted, or after a colon. None when there
            is nothing to give.
    """
    m = re.search(r"[\"“](.{20,})[\"”]", request or "", re.S)
    if m:
        return m.group(1).strip()
    m = re.search(r":\s*(.{20,})$", request or "", re.S)
    if m and not re.match(r"\s*(?:https?://)", m.group(1)):
        return m.group(1).strip()
    return None


def prompt_for(op: str, text: str, request: str) -> str:
    """Write the instruction for the language model.

    Args:
        op (str): What to do with the text.
        text (str): The text to work on.
        request (str): The incoming request.

    Returns:
        str: The instruction for the language model.
    """
    t = request.lower()
    if op == "translate":
        lang = next((l for l in LANGS if re.search(rf"\b(?:to|into|in)\s+{l}\b", t)), "English")
        return f"Translate the text into {lang.capitalize()}. Keep names, numbers and formatting. Output only the translation.\n\nText:\n{text}"
    if op == "define":
        m = re.search(r"(?:define|meaning of|what does)\s+[\"']?([\w -]{1,40}?)[\"']?(?:\s+mean)?\s*\??$", request, re.I)
        word = m.group(1) if m else text[:60]
        return f"Define '{word}' clearly in one or two sentences, as used in this context, then one example.\n\nContext:\n{text[:3000]}"
    if op == "todo":
        return f"List every action item or to-do in the text as short bullets (who/what/when if stated). If none, say so.\n\nText:\n{text}"
    if op == "reply":
        return f"Draft a concise, friendly reply to this message in the user's voice. Do not invent facts or commitments.\n\nMessage:\n{text}"
    if op == "rephrase":
        style = next((s for s in ("shorter", "formal", "casual", "polite", "friendly", "professional", "clearer", "simpler")
                      if s in t or (s == "simpler" and "simplify" in t)), "")
        return (f"Rewrite the text{(' to be ' + style) if style else ''}, fixing grammar and clarity, keeping the meaning. "
                f"Output only the rewritten text.\n\nText:\n{text}")
    if op == "explain":
        return f"Explain this in simple terms for a smart non-expert, in under 150 words.\n\nText:\n{text[:6000]}"
    return f"Summarise this in 3-5 bullet points with the key facts and any numbers. No preamble.\n\nText:\n{text[:8000]}"
