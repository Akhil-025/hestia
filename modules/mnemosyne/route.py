"""
modules/mnemosyne/route.py

Recognises, without a language model, requests about what you told Hestia.

Whether "what's my test city" is about memory can't be seen from its words: it is when a fact called "test city" exists.
So this looks into the store, and leaves everything it finds nothing for to the usual understanding.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from modules.mnemosyne.keys import canonical_key
from modules.mnemosyne.notes import NOTE_PREFIX_RE, _matches_topic

_ASK = re.compile(r"(?:what(?:'s| is| are| was|s)|tell me|(?:do you )?(?:know|remember)(?: what)?|which is) my (?P<k>[\w' -]{2,50}?)(?: is| are)?(?: again)?[?.! ]*", re.I)
_CHANGE = re.compile(r"(?:actually|no|sorry|correction|wait|hestia)?[, ]*my (?P<k>[\w' -]{2,50}?) (?:is|are)(?: now| actually)?(?: called)? (?P<v>[^?]{1,120}?)(?: now| instead| actually)?[.! ]*", re.I)
_WHY = re.compile(r"(?:how|since when|why) (?:do|did) you (?:know|think|find out|learn)(?: that| what)? my (?P<k>[\w' -]{2,50}?)(?: is.*)?[?.! ]*", re.I)
_NOTED = re.compile(r"what (?:did|have) i (?:note|noted|write down|written down|jot down|jotted down|save|saved|wrote)(?: down)? (?:about|on|regarding|for) (?P<t>.+?)[?.! ]*", re.I)
_WHERE = re.compile(r"where (?:is|are|did i (?:put|leave|keep|store)|do i keep|have i put) (?:the |my |our )?(?P<t>[\w' -]{2,60}?)[?.! ]*", re.I)
_DROP = re.compile(r"(?:delete|remove|erase) (?:the|my|that|all) notes? (?:about|on|regarding|saying|for) (?P<t>.+?)[?.! ]*", re.I)
_A = re.compile(r"^(?:the|my|a|an|our) ", re.I)


def personal_route(text: str, db: Any) -> Optional[dict[str, Any]]:
    """The intent for a request about a fact or note that exists.

    Args:
        text (str): The request.
        db (Any): Mnemosyne's database.

    Returns:
        Optional[dict[str, Any]]: ``intent`` and ``entities``, or None when it isn't about something stored.
    """
    t = " ".join((text or "").split())
    if not t or len(t) > 240:
        return None

    def known(words: str) -> str:
        """The key of a fact, if there is one by that name.

        Args:
            words (str): What you call it.

        Returns:
            str: The key, or "".
        """
        k = canonical_key(words)
        return k if k and db.get_fact(k) else ""

    m = _DROP.fullmatch(t)
    if m:
        return {"intent": "delete_notes", "entities": {"topic": _A.sub("", m["t"])}}
    m = _NOTED.fullmatch(t)
    if m:
        return {"intent": "get_notes", "entities": {"topic": _A.sub("", m["t"])}}
    m = _WHY.fullmatch(t)
    if m and known(m["k"]):
        return {"intent": "mnemosyne_fact_provenance", "entities": {"key": known(m["k"])}}
    m = _ASK.fullmatch(t)
    if m and known(m["k"]):
        return {"intent": "get_user_info", "entities": {"key": known(m["k"])}}
    m = _CHANGE.fullmatch(t)
    if m and known(m["k"]):
        return {"intent": "learn_fact", "entities": {"key": known(m["k"]), "value": m["v"].strip()}}
    m = _WHERE.fullmatch(t)
    if m:
        topic = _A.sub("", m["t"]).lower()
        for row in db.get_notes_with_ids(300):
            said = row.get("response") or ""
            note = NOTE_PREFIX_RE.sub("", said) if NOTE_PREFIX_RE.match(said) else str(row.get("query") or "")
            if _matches_topic(note, topic):
                return {"intent": "get_notes", "entities": {"topic": topic}}
    return None
