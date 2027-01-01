"""
core/slot_extract.py

Deterministic regex slot extraction for entity-bearing commands.
Runs before the LLM, like the existing
``save_name`` fast path. Aliases only set the *intent*; these patterns also
fill the entities the module needs, which is why "Log an expense: Rs500 for
groceries" used to re-ask for the amount. Amounts may be in digits, shorthand
("2k", "1.5 lakh") or words ("four hundred fifty").

``extract_slots(text)`` returns ``{"intent": ..., "entities": {...}}`` or
``None``. Question-form input (ends with '?' or starts with an interrogative)
never matches: a question must not become a write.
"""
from __future__ import annotations

import re
from typing import Optional

_INTERROGATIVE_RE = re.compile(
    r"^\s*(?:what|what's|whats|which|who|whom|whose|when|where|why|how|"
    r"do|does|did|can|could|is|are|was|were|will|would|should|have|has)\b",
    re.I,
)


def is_question(text: str) -> bool:
    """Return whether question.

    Args:
        text (str): The text to work on.

    Returns:
        bool: True if question, otherwise False.
    """
    t = (text or "").strip()
    return t.endswith("?") or bool(_INTERROGATIVE_RE.match(t))


_NOTE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:take\s+(?:a\s+)?note|make\s+(?:a\s+)?note|note\s+down|"
    r"jot\s+down|write\s+down)\b\s*(?:that\b|this\b|:|-)?\s*[:\-]?\s*(?P<c>\S.*?)\s*$",
    re.I | re.S,
)
_HABIT_RE = re.compile(
    r"^\s*(?:please\s+)?(?:add|create|start|begin|track)\s+(?:a\s+|new\s+|a\s+new\s+)?"
    r"habit\b\s*(?:of\b|called\b|named\b|to\b|:|-)?\s*[:\-]?\s*(?P<n>\S.*?)\s*[.!]*\s*$",
    re.I,
)
_CUR = r"(?:rs\.?|inr|rupees?|₹|\$|usd|eur|€|£)"
_EXPENSE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:(?:log|add|record|track)\s+(?:an?\s+)?expense|(?:log|record)(?=\s+(?:rs\.?|inr|₹)?\s*\d[\d,.]*\s*(?:rs\.?|inr|rupees?|₹)?\s*(?:for|on|towards)\b)|"
    r"i\s+(?:spent|paid)|spent|paid)\s*[:\-]?\s*(?:of\s+)?"
    rf"(?P<cur>{_CUR})?\s*(?P<amt>\d[\d,]*(?:\.\d+)?)\s*(?P<cur2>{_CUR})?"
    r"\s*(?:for|on|towards)\s+(?P<d>\S.*?)\s*[.!]*\s*$",
    re.I,
)


_POEM_RE = re.compile(
    r"^\s*(?:please\s+)?(?:write|compose|make)\s+(?:me\s+)?(?:an?\s+)?(?:[\w\-]+\s+){0,3}?"
    r"(?:poem|poetry|haiku|sonnet|limerick)\s+(?:about|on|of|for)\s+(?P<t>\S.*?)\s*[.!]*\s*$", re.I)
_BRAIN_RE = re.compile(
    r"^\s*(?:please\s+)?(?:help\s+me\s+)?brainstorm(?:\s+(?:some\s+)?ideas)?"
    r"(?:\s+(?:for|about|on))?\s+(?P<t>\S.*?)\s*[.!]*\s*$", re.I)
_EVENT_A_RE = re.compile(
    r"^\s*(?:please\s+)?(?:create|add|schedule|set\s+up|book|make)\s+(?:an?\s+)?"
    r"(?:event|meeting|appointment)\s+(?P<when>.+?)\s+(?:called|named|titled)\s+(?P<title>\S.*?)\s*[.!]*\s*$",
    re.I)
_EVENT_B_RE = re.compile(
    r"^\s*(?:please\s+)?(?:create|add|schedule|set\s+up|book|make)\s+(?:an?\s+)?"
    r"(?:event|meeting|appointment)\s+(?:called|named|titled)\s+(?P<title>.+?)\s+"
    r"(?P<when>(?:tomorrow|today|tonight|on|at|next|this)\b.+?)\s*[.!]*\s*$", re.I)
_EVENT_DATE_FIRST = re.compile(
    _EVENT_B_RE.pattern.replace("on|at|next|this", r"on\s+\d+|next|this"), re.I)
_UPDATE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:make it|change it to|move it to|push it to|"
    r"reschedule(?:\s+it)?\s+to)\s+(?P<t>\S.*?)\s*(?:instead)?\s*[.!]*\s*$", re.I)
_WHEN_RE = re.compile(
    r"\d|\b(?:noon|midnight|tomorrow|today|tonight|monday|tuesday|wednesday|"
    r"thursday|friday|saturday|sunday)\b", re.I)


_NOTE_TO_RE = re.compile(r"^\s*(?:please\s+)?(?:take|make)\s+(?:a\s+)?note\s+to\s+(?!self\b)", re.I)
_SELF_NOTE_RE = re.compile(r"^\s*(?:(?:take|make)\s+(?:a\s+)?)?note\s+to\s+(?:self|myself)\s*[:,\-]?\s*(?P<c>\S.*?)\s*$", re.I | re.S)
_SELF_TIME_RE = re.compile(
    r"\bat\s+\d|\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b|\b(?:tomorrow|tonight|today|noon|midnight)\b|\bin\s+\d+\s+(?:min|hour|day|week)|"
    r"\b(?:on\s+|next\s+)?(?:mon|tues|wednes|thurs|fri|satur|sun)day\b", re.I)

_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_SCALES = {"hundred": 100, "thousand": 1_000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "crore": 10_000_000,
           "crores": 10_000_000, "million": 1_000_000}
_NUM_WORD = r"(?:" + "|".join([*_UNITS, *_TENS, *_SCALES]) + r")"
_SPOKEN_EXPENSE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:(?:log|add|record|track)\s+(?:an?\s+)?expense|i\s+(?:spent|paid)|spent|paid)\s*[:\-]?\s*(?:of\s+)?"
    rf"(?P<cur>{_CUR})?\s*(?P<amt>(?:an?\s+)?{_NUM_WORD}(?:[\s-]+(?:and\s+)?{_NUM_WORD})*|\d[\d,]*(?:\.\d+)?\s*(?:k|thousand|lakhs?|lac|crores?))"
    rf"\s*(?P<cur2>{_CUR}|bucks)?\s+(?:for|on|towards)\s+(?P<d>\S.*?)\s*[.!]*\s*$", re.I)


def words_to_number(text: str) -> Optional[float]:
    """A number written in words, Indian scales included: "four hundred fifty" -> 450, "two lakh" -> 200000.

    Args:
        text (str): The words.

    Returns:
        Optional[float]: The number, or None when any word isn't part of one.
    """
    total = current = 0
    seen = False
    for w in re.findall(r"[a-z]+", (text or "").lower()):
        if w in ("and", "a", "an"):
            if w != "and" and not seen:
                current = 1
            continue
        if w in _UNITS or w in _TENS:
            if w in _UNITS and current == 1 and not seen:
                current = 0
            current += _UNITS.get(w, _TENS.get(w, 0))
        elif w == "hundred":
            current = (current or 1) * 100
        elif w in _SCALES:
            total += (current or 1) * _SCALES[w]
            current = 0
        else:
            return None
        seen = True
    return float(total + current) if seen else None


def expense_fields(m):
    """The amount and currency of a spoken expense.

    Args:
        m (re.Match): A match with ``amt``, ``cur`` and ``cur2``.

    Returns:
        dict: The entities, or ``invalid_expense`` when the number is written oddly.
    """
    aliases = {"$":"USD", "usd":"USD", "€":"EUR", "eur":"EUR", "£":"GBP",
               "₹":"INR", "inr":"INR", "rs":"INR", "rupee":"INR", "rupees":"INR"}
    codes = {aliases.get(x.lower().rstrip("."), "unknown") for x in m.group("cur","cur2") if x}
    number = re.match(r"[\d,]+", m["amt"])
    if number and not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})", number[0]):
        return {"invalid_expense": True}
    if len(codes)>1 or "unknown" in codes:
        return {"invalid_expense": True}
    return {"currency": codes.pop()} if codes else {}

def extract_slots(text: str) -> Optional[dict]:
    """Read a note, reminder or goal straight from its wording, without a language model; None for
    anything else.

    Args:
        text (str): The text to work on.

    Returns:
        Optional[dict]: The parsed slots.
    """
    if not text or is_question(text):
        return None

    # "make it 6 instead" -> change the event just created. Needs
    # a time/date-looking tail so "make it shorter" is NOT captured.
    m = _UPDATE_RE.match(text)
    if m and _WHEN_RE.search(m.group("t")):
        return {"intent": "update_last_event",
                "entities": {"time": re.sub(r"\s*instead\s*$", "", m.group("t"), flags=re.I)}}

    m = _NOTE_RE.match(text)
    # "make a note that I am vegetarian" is a durable fact about the user
    # (learn_fact, via the alias list), not a free-form note.
    if m and not re.search(r"\b(?:note|jot down|write down)\s+that\s+(?:i|my)\b", text, re.I):
        content = m.group("c").strip()
        if _NOTE_TO_RE.match(text):                  # "take a note to buy milk" -> "buy milk"
            content = re.sub(r"^to\s+", "", content, flags=re.I)
        return {"intent": "take_note", "entities": {"content": content}}

    # "note to self: call the dentist" has no time, so it's a note; with a time it is a reminder.
    m = _SELF_NOTE_RE.match(text)
    if m and not _SELF_TIME_RE.search(m.group("c")):
        return {"intent": "take_note", "entities": {"content": m.group("c").strip()}}

    for rx in (_EVENT_A_RE, _EVENT_DATE_FIRST, _EVENT_B_RE):
        m = rx.match(text)
        if m and _WHEN_RE.search(m.group("when")):
            return {"intent": "create_event",
                    "entities": {"title": m.group("title").strip(),
                                 "time": m.group("when").strip()}}
    m = _POEM_RE.match(text)
    if m:
        return {"intent": "orpheus_write_poem", "entities": {"topic": m.group("t").strip()}}
    m = _BRAIN_RE.match(text)
    if m:
        return {"intent": "orpheus_brainstorm", "entities": {"topic": m.group("t").strip()}}

    m = _HABIT_RE.match(text)
    if m:
        return {"intent": "add_habit",
                "entities": {"name": m.group("n").strip()}}

    m = _EXPENSE_RE.match(text)
    if m:
        amount = m.group("amt").replace(",", "")
        desc = re.sub(r"^(?:my|the|a|an)\s+", "", m.group("d").strip(),
                      flags=re.I)
        return {"intent": "pluto_log_expense",
                "entities": {"amount": amount, "description": desc, **expense_fields(m)}}
    m = _SPOKEN_EXPENSE_RE.match(text)
    if m:
        said = m.group("amt")
        value = words_to_number(said) if not said[0].isdigit() else None
        desc = re.sub(r"^(?:my|the|a|an)\s+", "", m.group("d").strip(), flags=re.I)
        if value or said[0].isdigit():               # "2k" and "1.5 lakh" are read by Pluto's own parser
            return {"intent": "pluto_log_expense",
                    "entities": {"amount": f"{value:g}" if value and value < 1e6 else (str(value) if value else said.replace(",", "")),
                                 "description": desc, **expense_fields(m)}}
    return None


# ---------------------------------------------------------------------------
# Question-form guard
# ---------------------------------------------------------------------------
# A write intent (take_note, learn_fact, ...) must never fire for a question
# such as "What notes do I have?" — that is a read. Remap to the read twin.
_READ_QUESTION_RE = re.compile(
    r"^\s*(?:what|what's|whats|which|who|whom|where|when|how many|how much|"
    r"do i have|have i|did i|show me|list)\b",
    re.I,
)

WRITE_TO_READ = {
    "take_note": "get_notes",
    "learn_fact": "get_user_info",
    "save_name": "get_user_info",
    "remove_habit": "list_habits",
    "delete_notes": "get_notes",
    "mnemosyne_person_note": "mnemosyne_person_info",
}


# What must be in a request before a model's choice of these is believed. A small model picks them on a number or a
# phrase such as "in one sentence" or "in five words" alone.
_ASKED_FOR = {
    # Something to do with shortening, or something to shorten: "this ...", text after a colon, several lines.
    "metis_summarize_text": re.compile(
        r"summar|shorten|condense|tl\W?dr|\bgist\b|\bsum\b|recap|boil\b|key points|main points|short version|in brief|"
        r"\b(?:this|these|that|following|it)\b|:|\n", re.I),
    # Words you have written, not words Hestia should use.
    "orpheus_log_words": re.compile(
        r"\b(?:wr[io]t\w*|log\w*|add\w*|typed|drafted|finished|did|done|managed|count\w*|record\w*|track\w*)\b|"
        r"^\W*\d[\d,]* (?:more )?words\b|\bwords (?:today|yesterday|so far|this \w+)\b", re.I),
}


def guard_unasked_intent(intent: str, text: str) -> str:
    """Turn an ability nothing in the request asks for into ordinary conversation.

    Args:
        intent (str): What the request was taken to be about.
        text (str): The request.

    Returns:
        str: ``chat``, or the intent as it was.
    """
    needed = _ASKED_FOR.get(intent)
    return "chat" if needed and not needed.search(text or "") else intent


def guard_write_intent(intent: str, text: str) -> str:
    """Return the intent to use: the read twin if a write intent was chosen
    for a question-form utterance, else *intent* unchanged.

    Args:
        intent (str): What the request is about, such as ``chronos_set_reminder``.
        text (str): The text to work on.

    Returns:
        str: The intent to use.
    """
    target = WRITE_TO_READ.get(intent)
    if target and _READ_QUESTION_RE.match(text or ""):
        return target
    return intent
