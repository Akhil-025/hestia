"""
core/stance.py

How a request is meant. "Don't remind me every Monday", "what would happen if I said ..." and "I never drank that" hold all the
words of an order and are none. Every way of recognising an intent looks at words, so this check comes after all of them:
an ability that changes something doesn't run on such a sentence, unless its own examples are phrased that way
("don't suggest Inception again").
"""
from __future__ import annotations

import re
from functools import lru_cache

_POLITE = r"^\W*(?:(?:hey|hi|hello|ok|okay|stop|wait|no|please|kindly|hestia|um|uh|well|actually|yaar|just|and|but|so)\b[\s,.!:-]*)*"
_RULES = (
    ("", re.compile(_POLITE + r"(?:don'?t|do not|never) (?:let me )?forget\b|" + _POLITE + r"(?:don'?t|do not|never) (?:mind|worry)\b", re.I)),
    ("not", re.compile(_POLITE + r"(?:(?:don'?t|do not|never|not)\b|(?:you|we) (?:should|must|need|do)(?: not|n'?t)\b|i (?:do not|don'?t) (?:want|need) (?:you to|any)\b|(?:there(?:'s| is) )?no need (?:to|for)\b|"
                       r"(?:i'd|i would) rather (?:you )?(?:not|didn'?t)\b|cancel nothing\b|mat\b)", re.I)),
    ("past", re.compile(_POLITE + r"(?:i|we)(?:'ve| have|'d| had)? ?(?:never|didn'?t|did not|haven'?t|have not|hadn'?t|wasn'?t|don'?t|do not)\b", re.I)),
    ("ask", re.compile(_POLITE + r"(?:what (?:would|will|if|happens|happened)\b|how (?:do|can|could|would|should|does|did) (?:i|you|we|one|someone)\b|should (?:i|we|you)\b|did (?:you|i|we)\b|do you (?:think|ever|always)\b|have (?:you|i|we)\b|"
                       r"why\b|(?:is|was) (?:it|that) (?:\w+ )?(?:good|bad|ok|okay|wise|smart|safe|worth|possible|right|wrong|better|time)\b|would (?:it|that) be\b|"
                       r"(?:i'?m|i was|i am|we were|i've been) (?:just )?(?:thinking|wondering|considering|curious)\b|remind me what happens\b)", re.I)),
    ("told", re.compile(_POLITE + r"(?:i (?:already |just |once )?(?:asked|told|said)\b|(?:my|his|her|our|a) [\w' ]{2,30}? (?:told|asked|said|says|wants)\b|(?:he|she|they|someone|somebody) (?:told|asked|said|says|wants?)\b|imagine\b|suppose\b|let'?s say\b)", re.I)),
    ("if", re.compile(_POLITE + r"(?:if|unless|in case|provided|assuming)\b", re.I)),
)
_IF_LATER = re.compile(r"\b(?:only (?:if|when)|unless|but not if|if (?:it|the|there|i|he|she|they|my)\b[^,]*(?:is|isn'?t|are|aren'?t|has|hasn'?t|doesn'?t|rains?|snows?|stops?|falls?|drops?|rises?|goes))\b", re.I)
#: Records about yourself, which someone else's day doesn't belong in.
_MINE = re.compile(r"^(?:pluto_log_expense|apollo_log_\w+|apollo_track_sleep|apollo_strength_log|apollo_caffeine|apollo_medicine_taken|apollo_vital_log|complete_habit)$")
_OTHER = re.compile(r"^\W*(?:(?:my|our|his|her) (?!wife and i|husband and i|friends? and i)[\w']+(?: [\w']+)?|he|she|they|(?!I\b|We\b|Log\b|Add\b|Spent\b|Paid\b|Bought\b|Ate\b|Drank\b|Slept\b|Had\b|Took\b|Maine\b)[A-Z][a-z]+(?: [A-Z][a-z]+)?) "
                    r"(?:has |had |have |just |already )*(?:spent|paid|bought|ate|eats|drank|drinks|slept|sleeps|weighs|weighed|ran|runs|walked|took|takes)\b")


def of(text: str) -> str:
    """How a sentence is meant.

    Args:
        text (str): The request.

    Returns:
        str: "" for an order or a plain question, else "not", "past", "ask", "told" or "if".
    """
    t = (text or "").replace("’", "'")[:400]
    for name, rule in _RULES:
        if rule.match(t):
            return name
    return ""


@lru_cache(maxsize=1)
def _phrased_so() -> dict[str, frozenset]:
    """Which abilities have an example that is phrased in one of these ways.

    Returns:
        dict[str, frozenset]: The intents for each way.
    """
    from pathlib import Path

    import yaml
    out: dict[str, set] = {}
    try:
        for e in yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "nlu_examples.yaml").read_text(encoding="utf-8"))["examples"]:
            for kind in {of(e["utterance"]), "later" if _IF_LATER.search(e["utterance"]) else ""} - {""}:
                out.setdefault(kind, set()).add(e["intent"])
    except (OSError, KeyError, ValueError):
        pass
    return {k: frozenset(v) for k, v in out.items()}


def held_back(text: str, intent: str) -> str:
    """Why an ability must not run on a sentence.

    Args:
        text (str): The request as you typed it.
        intent (str): The ability that was recognised.

    Returns:
        str: The kind of sentence ("not", "past", "ask", "told", "if", "later" or "other"), or "" when it may run.
    """
    if not intent or intent in ("chat", "general_chat", "clarify_intent"):
        return ""
    kind = of(text)
    if kind and intent in _phrased_so().get(kind, ()):
        return ""
    from modules.hecate.intent_registry import READ, risk_for
    if risk_for(intent) == READ:
        return kind if kind == "not" else ""
    if kind:
        return kind
    if _MINE.match(intent) and _OTHER.match(text or ""):
        return "other"
    # "Open notepad only if it is raining". Reminders, rules and the house know conditions of their own.
    if _IF_LATER.search(text or "") and intent not in _phrased_so().get("later", ()) and not re.match(r"(?:set_reminder|rule_\w+|aeolus_\w+|athena_\w+|metis_\w+|orpheus_\w+|take_note|learn_fact|ares_\w+|prometheus_watch\w*|watch_\w+|agent_run|team_run)$", intent):
        return "later"
    return ""


def say(kind: str, text: str) -> str:
    """The reply to a sentence that was held back.

    Args:
        kind (str): From ``held_back``.
        text (str): The request.

    Returns:
        str: The reply.
    """
    if kind == "not":
        return "Okay, I won't. Nothing was changed. If something is already set up and you want it gone, say \"cancel\" or \"delete\" and its name."
    if kind == "past":
        return "Okay, I recorded nothing. If an entry is wrong, say \"undo that\" or \"delete\" and its name."
    if kind == "ask":
        want = re.sub(_POLITE + r"(?:how (?:do|can|could|would|should) (?:i|you|we) |should (?:i|we|you) |did (?:you|i|we) (?:already )?|have (?:you|i|we) |what (?:would|will) happen if i (?:said|say|did|do) |is it (?:a )?(?:\w+ )?(?:idea|ok|okay|safe|wise|smart) to )", "", text, flags=re.I).strip(" ?.!")
        return f"That sounded like a question, so I did nothing. If you want it done, say \"{want}\"." if want and want.lower() != text.strip(" ?.!").lower() and len(want) < 160 else "That sounded like a question, so I did nothing. If you want it done, say it as a request."
    if kind == "told":
        return "I did nothing, because you were telling me about it. If you want it done now, say it as a request."
    if kind == "other":
        return "That was someone else's, so I didn't add it to your own records. If it was yours, say it with \"I\"."
    return "I can't tie that to a condition, so I did nothing. Ask me when the time has come, or say \"suggest home automations\" for rules in the house."
