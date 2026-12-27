"""
core/known_routes.py

Requests the local model kept sending to the wrong module, recognised by their
shape instead. Each rule comes from a logged misroute ("check my email" opened
the email templates, "critique this poem: ..." listed your personal facts).

Unlike config/intent_aliases.yaml these rules also pull out what was asked
about, so the text after "critique this poem:" reaches the module exactly as you
typed it. Every pattern matches the whole request, so an ordinary sentence that
merely contains the words still goes to the model.
"""
from __future__ import annotations

import re
from typing import Any, Collection, Optional

_P = r"^\s*(?:hey\s+hestia[,\s]+)?(?:please\s+|can you\s+|could you\s+)?"
_END = r"\s*[?.!]*\s*$"


def _rx(body: str, flags: int = re.I | re.S) -> "re.Pattern[str]":
    """Compile a whole-request pattern.

    Args:
        body (str): The pattern between the polite opening and the closing punctuation.
        flags (int): Regex flags. Defaults to ``re.I | re.S``.

    Returns:
        re.Pattern[str]: The pattern.
    """
    return re.compile(_P + body, flags)


# (pattern, intent). Named groups become entities.
_ROUTES: tuple[tuple["re.Pattern[str]", str], ...] = (
    # email
    (_rx(r"(?:check|read|open)\s+(?:my\s+|the\s+)?(?:new\s+|unread\s+|latest\s+)?e-?mails?" + _END), "read_email"),
    (_rx(r"(?:which|what)\s+(?:of\s+my\s+)?e-?mails?\s+(?:need|needs|require|are waiting for)\s+(?:a\s+)?(?:reply|response|replies)" + _END),
     "inbox_zero"),
    (_rx(r"(?:stop|end|quit|finish|cancel)\s+(?:the\s+|this\s+|my\s+)?quiz" + _END), "answer_quiz"),
    # dates and sleep
    (_rx(r"what\s+(?:day(?:\s+of\s+the\s+week)?|weekday)\s+(?:is|was|will)\s+(?!it\b|today\b|this\b)(?=.*(?:\d|january|february|march|april|may|"
         r"june|july|august|september|october|november|december)).+$"), "chronos_date_math"),
    (_rx(r"(?:how\s+many\s+)?(?:working|business)\s+days\s+(?:until|till|to|before|between|from)\s+.+$"), "chronos_date_math"),
    (_rx(r"how\s+(?:did|have)\s+i\s+(?:sleep|slept|been\s+sleeping)\b[^,;]{0,40}$"), "apollo_track_sleep"),
    (_rx(r"what(?:'s|\u2019s|\s+is)?\s+(?:the\s+)?(?:current\s+)?time(?:\s+is\s+it)?(?:\s+(?:right\s+)?now)?\s+in\s+(?P<place>(?!\d)[^\d?]{2,40}?)" + _END), "get_time"),
    (_rx(r"(?:how\s+(?:much|did)|what)\s+(?:did|have|do)?\s*i\s+spen[dt]\s+on\s+(?!my\s+phone|my\s+screen|(?:instagram|youtube|whatsapp|facebook|reddit|netflix)\b)(?P<category>\S.*?)"
         r"(?:\s+(?P<period>this|last)\s+(?:month|week|year)|\s+(?:today|yesterday|so\s+far))?" + _END), "pluto_spending_report"),
    # writing: "verb this thing: text"
    (_rx(r"(?:critique|review|give\s+(?:me\s+)?feedback\s+on)\s+(?:this|my)\s+(?:poem|story|verse|lyrics|scene|chapter|haiku|sonnet)\s*[:\-]\s*(?P<text>\S.+)$"),
     "orpheus_critique_writing"),
    (_rx(r"continue\s+(?:this|my|the)\s+(?:poem|story|verse|scene|chapter|lyrics)(?:\s+i\s+(?:started|wrote|began))?\s*[:\-]\s*(?P<text>\S.+)$"),
     "orpheus_continue_writing"),
    (_rx(r"check\s+(?:my|the|this)\s+(?:draft|story|chapter|manuscript|novel)\s+for\s+continuity(?:\s*[:\-]\s*(?P<text>\S.+))?$"),
     "orpheus_continuity_check"),
    (_rx(r"check\s+(?:for\s+)?plagiarism\s+(?:on|in|of|for)\s+(?:this|my|the)(?:\s+\w+)?\s*[:\-]\s*(?P<text>\S.+)$"), "metis_check_plagiarism"),
    (_rx(r"(?:correct|proofread|fix\s+the\s+(?:spelling|grammar|typos)\s+in)\s+(?:this|my|the\s+following)(?:\s+(?:text|sentence|paragraph|email|"
         r"message|essay))?\s*[:\-]\s*(?P<text>\S.+)$"), "metis_correct_text"),
    (_rx(r"check\s+(?:this|my|the)(?:\s+(?:text|draft|report|paragraph|section))?\s+for\s+(?=[^:]*\b(?:units?|acronyms?|references|citations?)\b)"
         r"[^:]{3,80}:\s*\S.+$"), "metis_technical_check"),
    (_rx(r"start\s+(?:a\s+)?(?:new\s+)?writing\s+project\b.+$"), "metis_project_start"),
    (_rx(r"(?:i\s+)?(?:wrote|written)\s+(?P<words>\d[\d,]*)\s+words\s+(?:on|for|of|in)\s+(?:the\s+|my\s+)?(?P<name>\S.*?)" + _END), "metis_project_log"),
    # places, photos
    (_rx(r"(?:find|suggest|recommend|show)\s+(?:me\s+)?(?:an?\s+|some\s+)?(?:good\s+|nice\s+|nearby\s+)?(?:restaurants?|cafes?|places?\s+to\s+eat)"
         r"(?:\s+(?:near|around|close to)\s+(?:me|here|by))?" + _END), "dionysus_find_restaurant"),
    (_rx(r"(?:find|show|get|open|search\s+for)\s+(?:me\s+)?(?:the|my|an?)\s+screen ?shots?\s+(?:that\s+says?|which\s+says?|saying|with|of|about)\s+"
         r"(?P<query>\S.*?)" + _END), "iris_search"),
    # habits
    (_rx(r"how\s+consistent\s+(?:have\s+i\s+been|am\s+i)\b.*$"), "weekly_habit_review"),
    # facts
    (_rx(r"(?:learn|remember|save)\s+this\s+(?:new\s+)?fact\s*[:,\-]?\s+\S.+$"), "learn_fact"),
    (_rx(r"what(?:'s|\u2019s|\s+is)\s+your\s+name" + _END), "get_user_info"),
)

_OUTCOME_RE = _rx(
    r"(?P<topic>(?:the|my|that|our)\s+.*?\b(?:decision|choice|plan|offer|bet|gamble|move|switch)\b.*?)\s+"
    r"(?P<verb>(?:has\s+|have\s+)?(?:(?:worked|turned|panned)\s+out|went|paid\s+off|backfired|failed|succeeded|flopped)\b.*?)" + _END)
_OUTCOME_WORDS = re.compile(
    r"\b(?:worked|paid off|succeeded|well|great|good|fine|right|bad|badly|poorly|wrong|awful|terribl[ey]|failed|backfired|flopped|mixed|okay|ok)\b", re.I)
_BAD_RE = re.compile(r"\b(?:bad|badly|poorly|wrong|awful|terribl[ey]|failed|backfired|flopped|didn'?t|not)\b", re.I)
_MIXED_RE = re.compile(r"\b(?:mixed|okay|ok|so-so)\b", re.I)

# Verbs that ask for something to be done, as opposed to conversation.
_ACTION_RE = re.compile(
    r"^\s*(?:please\s+|can you\s+|could you\s+)?(?:find|show|open|search|look\s+(?:up|for)|send|email|book|schedule|create|add|delete|remove|"
    r"cancel|set|save|log|track|play|download|upload|scan|read|check|get|fetch|update|move|rename|remind|order|buy|pay|call|text|post|turn|start|stop)\b", re.I)


def asks_for_action(text: str) -> bool:
    """Whether a request wants something done or looked up, rather than a chat.

    Args:
        text (str): The user's words.

    Returns:
        bool: True if so.
    """
    return bool(_ACTION_RE.match(text or ""))


def known_route(text: str, valid_intents: Optional[Collection[str]] = None) -> Optional[dict[str, Any]]:
    """The intent and entities for a request with a known shape, or None to let the model decide.

    Args:
        text (str): The user's words.
        valid_intents (Optional[Collection[str]]): Registered intents; a route to any other is ignored. Optional.

    Returns:
        Optional[dict[str, Any]]: ``intent`` and ``entities``.
    """
    if not text or len(text) > 20_000:
        return None

    def ok(intent: str) -> bool:
        """Whether *intent* is registered.

        Args:
            intent (str): Intent name.

        Returns:
            bool: True if so.
        """
        return not valid_intents or intent in valid_intents

    for pattern, intent in _ROUTES:
        m = pattern.match(text)
        if m and ok(intent):
            return {"intent": intent, "entities": {k: v.strip() for k, v in m.groupdict().items() if v}}
    m = _OUTCOME_RE.match(text) if "?" not in text and len(text) < 200 else None
    if m and _OUTCOME_WORDS.search(m.group("verb")) and ok("ares_record_outcome"):
        verb = m.group("verb")
        outcome = "mixed" if _MIXED_RE.search(verb) else "failed" if _BAD_RE.search(verb) else "success"
        topic = re.sub(r"^(?:the|my|that|our)\s+", "", m.group("topic").strip(), flags=re.I)
        topic = re.sub(r"\s+(?:decision|choice)$", "", topic, flags=re.I)
        return {"intent": "ares_record_outcome", "entities": {"topic": topic, "outcome": outcome, "note": text.strip()}}
    return None
