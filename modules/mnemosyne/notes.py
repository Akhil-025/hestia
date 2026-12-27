"""
modules/mnemosyne/notes.py

Notes, your name and named preferences: the parts of memory you ask for
directly ("take a note", "what are my notes", "call me Sam", "set my
location preference to Mumbai"). Notes can be listed or deleted by topic, and
every deletion waits for a yes.

These used to be answered by Hestia's core module, which reached into
Mnemosyne's database to do it. Mnemosyne owns notes and preferences, so the
handlers live here and Hestia only routes to them.
"""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

NOTE_INTENTS = frozenset({"save_name", "take_note", "get_notes", "delete_notes", "set_preference"})

# Matches the "Note saved: " prefix that take_note stores in the logged reply.
NOTE_PREFIX_RE = re.compile(r"^Note saved:\s*", re.IGNORECASE)
_NOTE_LEAD_RE = re.compile(r"^(take a note|note down|jot down|remember|note)\s*[:\-]?\s*", re.IGNORECASE)

_LEAD_TO_RE = re.compile(r"^to\s+(?=[a-z])", re.IGNORECASE)
# "delete the note about dry cleaning", "remove my note on taxes", "what do my notes say about entropy"
_NOTE_TOPIC_RE = re.compile(
    r"\bnotes?\s+(?:(?:i\s+(?:made|took|wrote|saved|have)|you\s+(?:saved|took)|say|says|saying|that\s+says?|which\s+says?|"
    r"mention|mentions|mentioning)\s+)*(?:(?:anything|something)\s+)?"
    r"(?:about|on|regarding|for|called|titled|to|saying|that\s+says?|with|mentioning)\s+(?P<t>.+?)\s*[?.!]*\s*$", re.IGNORECASE)
_NOTE_ADJ_RE = re.compile(r"\b(?:the|my|that)\s+(?P<t>(?:[\w'-]+\s+){1,4}?)notes?\s*[?.!]*\s*$", re.IGNORECASE)
_ALL_NOTES_RE = re.compile(r"\b(?:all|every|everything|each)\b|\b(?:my|the|saved)\s+notes\s*[?.!]*\s*$|^\s*\w+\s+notes\s*[?.!]*\s*$",
                           re.IGNORECASE)
_LAST_NOTE_RE = re.compile(r"\b(?:last|latest|newest|most recent)\s+note\b", re.IGNORECASE)
_NOT_A_TOPIC = {"all", "of", "my", "the", "saved", "old", "every", "these", "those", "last", "latest", "newest", "most", "recent",
                "single", "entire", "whole", "existing", "previous", "other", "note", "notes", "me", "it", "them"}


def note_topic(raw: str) -> str:
    """The subject of "the note about X" or "my X note", or "" when none is named.

    Args:
        raw (str): The user's words.

    Returns:
        str: The topic, lower-cased.
    """
    text = (raw or "").strip()
    m = _NOTE_TOPIC_RE.search(text) or _NOTE_ADJ_RE.search(text)
    if not m:
        return ""
    topic = re.sub(r"^(?:my|the|a|an)\s+", "", m.group("t").strip().strip("\"'").lower())
    words = re.findall(r"[\w'-]+", topic)
    return "" if not words or all(w in _NOT_A_TOPIC for w in words) else topic


def _matches_topic(content: str, topic: str) -> bool:
    """Whether a note is about *topic*: the phrase itself, or all of its words.

    Args:
        content (str): The note.
        topic (str): The topic, lower-cased.

    Returns:
        bool: True if so.
    """
    low = content.lower()
    if topic in low:
        return True
    want = {w for w in re.findall(r"[\w']+", topic) if w not in ("a", "an", "the", "my", "to", "of", "on", "for", "and", "in")}
    have = re.findall(r"[\w']+", low)
    return bool(want) and all(any(h == w or (len(w) > 3 and (h.startswith(w) or (len(h) > 3 and w.startswith(h)))) for h in have)
                              for w in want)


def _note_text(response: str, query: str) -> str:
    """A note's text, from the logged reply or (older rows) the logged query.

    Args:
        response (str): The logged reply.
        query (str): The logged query.

    Returns:
        str: A note's text, from the logged reply or (older rows) the logged query.
    """
    resp = response or ""
    return NOTE_PREFIX_RE.sub("", resp).strip() if NOTE_PREFIX_RE.match(resp) else (query or "").strip()


class NotesMixin:
    """Note, name and preference handlers for MnemosyneEngine (needs ``self.db`` and ``self.learn``)."""

    def _dispatch_notes(self, intent: str, entities: dict, raw: str) -> dict:
        """Answer one of ``NOTE_INTENTS``.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            raw (str): The user's words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if intent == "save_name":
            return self._note_save_name(entities)
        if intent == "take_note":
            return self._note_take(entities, raw)
        if intent == "get_notes":
            if not (entities.get("topic") or entities.get("query")) and note_topic(raw):
                entities = {**entities, "topic": note_topic(raw)}
            return self._note_list(entities)
        if intent == "delete_notes":
            return self._note_delete(entities, raw)
        return self._note_set_preference(entities)

    def _note_save_name(self, entities: dict) -> dict:
        """Remember what to call you.

        Say, for example: "my name is Akhil".

        Args:
            entities (dict): ``name``.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        name = (entities.get("name") or "").strip().title()
        if not name:
            return {"response": "I didn't catch your name.", "data": {}, "confidence": 0.0}
        self.learn("user_name", name)
        return {"response": f"Got it! I'll remember you as {name}.", "data": {}, "confidence": 0.9}

    def _note_take(self, entities: dict, raw: str) -> dict:
        """Answer requests such as "ye note kar lo ki milk khatam ho gaya hai".

        The note is not written here: the orchestrator logs every turn, and
        that log (whose reply carries the parsed note after ``Note saved:``)
        is where notes are read back from.

        Args:
            entities (dict): ``content``, ``text`` or ``task``.
            raw (str): The user's words, used when no entity was extracted.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        note = entities.get("content") or entities.get("text") or entities.get("task") or ""
        if not note and raw:
            note = _NOTE_LEAD_RE.sub("", raw).strip()
        if raw and re.search(r"\bnote\s+to\s+(?!self\b)", raw, re.IGNORECASE):
            note = _LEAD_TO_RE.sub("", str(note))        # "take a note to buy milk" -> "buy milk"
        if not note:
            return {"response": "What would you like me to note down?", "data": {}, "confidence": 0.0}
        return {"response": f"Note saved: {note}", "data": {"note": note}, "confidence": 0.95}

    def _note_list(self, entities: dict | None = None) -> dict:
        """List your notes, most recent first, optionally only those about a topic.

        Say, for example: "show my notes".

        Args:
            entities (dict | None): ``topic`` or ``query``. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        entities = entities or {}
        topic = (entities.get("topic") or entities.get("query") or "").strip().lower()
        rows = self.db.get_by_intent("take_note", 200 if topic else 10)
        if not rows:
            return {"response": "No notes saved yet.", "data": {}, "confidence": 0.9}

        def _content(r) -> str:
            """Return a note's text, from its reply or (older rows) its query.

            Args:
                r: A logged interaction row.

            Returns:
                str: The note text.
            """
            resp = r["response"] or ""
            return NOTE_PREFIX_RE.sub("", resp).strip() if NOTE_PREFIX_RE.match(resp) else (r["query"] or "").strip()

        contents = [_content(r) for r in rows]
        if topic:
            matched = [c for c in contents if _matches_topic(c, topic)][:10]
            if not matched:
                return {"response": f"I don't have any notes about '{topic}'.",
                        "data": {"notes": [], "topic": topic}, "confidence": 0.85}
            body = f"Your notes about '{topic}':\n" + "\n".join(f"- {c}" for c in matched)
            return {"response": body, "data": {"notes": matched, "topic": topic}, "confidence": 0.9}
        body = "Your notes:\n" + "\n".join(f"- {c}" for c in contents[:10])
        return {"response": body, "data": {"notes": contents[:10]}, "confidence": 0.9}

    def _note_delete(self, entities: dict, raw: str) -> dict:
        """Delete the note(s) you named, or every note when you asked for all of them; always after a yes.

        Say, for example: "delete all my notes" or "clear my notes".

        Args:
            entities (dict): ``note_ids`` and ``_confirmed`` on the confirmed call.
            raw (str): The user's words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        ids = entities.get("note_ids")
        if entities.get("_confirmed") and ids:
            try:
                gone = self.db.delete_notes_by_id(list(ids))
            except Exception:
                logger.exception("delete_notes: deleting %d note(s) failed.", len(ids))
                return {"response": "I couldn't delete that note right now.", "data": {}, "confidence": 0.0}
            return {"response": f"Deleted {gone} note{'s' if gone != 1 else ''}." if gone else "That note was already gone.",
                    "data": {"deleted": gone}, "confidence": 0.95}
        if entities.get("_confirmed") or not raw:
            return self._note_delete_all(entities)
        topic, last = note_topic(raw), bool(_LAST_NOTE_RE.search(raw))
        if not topic and not last:
            if _ALL_NOTES_RE.search(raw):
                return self._note_delete_all(entities)
            return {"response": "Which note should I delete? Say \"delete the note about ...\", or \"delete all my notes\".",
                    "data": {}, "confidence": 0.5}
        try:
            notes = [(r["id"], _note_text(r["response"], r["query"])) for r in self.db.get_notes_with_ids()]
        except Exception:
            logger.exception("delete_notes: failed to read notes.")
            return {"response": "I couldn't check your notes right now.", "data": {}, "confidence": 0.0}
        hits = notes[:1] if last else [n for n in notes if _matches_topic(n[1], topic)]
        if not hits:
            return {"response": f"I don't have any notes about '{topic}'." if topic else "You don't have any notes to delete.",
                    "data": {"topic": topic}, "confidence": 0.85}
        shown = "; ".join(f"'{t}'" for _, t in hits[:5]) + (f" and {len(hits) - 5} more" if len(hits) > 5 else "")
        what = "this note" if len(hits) == 1 else f"these {len(hits)} notes"
        return {
            "response": f"Delete {what}: {shown}? Say yes to confirm.",
            "data": {"note_count": len(hits)}, "confidence": 0.9, "needs_confirmation": True,
            "confirm_intent": "delete_notes", "confirm_entities": {"note_ids": [i for i, _ in hits]},
            "confirm_label": "delete " + ("that note" if len(hits) == 1 else f"those {len(hits)} notes"),
        }

    def _note_delete_all(self, entities: dict) -> dict:
        """Delete every saved note, after you confirm.

        The first call only says how many would go and asks; the
        orchestrator's confirmation brings the second, confirmed call.

        Args:
            entities (dict): ``_confirmed`` on the confirmed call.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            note_count = self.db.get_interaction_stats().get("notes", 0)
        except Exception:
            logger.exception("delete_notes: failed to count notes.")
            return {"response": "I couldn't check your notes right now.", "data": {}, "confidence": 0.0}
        if not note_count:
            return {"response": "You don't have any notes to delete.", "data": {}, "confidence": 0.9}
        if not entities.get("_confirmed"):
            plural = "note" if note_count == 1 else "notes"
            return {
                "response": f"Delete all {note_count} saved {plural}? This can't be undone. Say yes to confirm.",
                "data": {"note_count": note_count}, "confidence": 0.9,
                "needs_confirmation": True, "confirm_intent": "delete_notes", "confirm_entities": {},
                "confirm_label": f"delete your {note_count} saved {plural}",
            }
        try:
            deleted = self.db.delete_by_intent("take_note")
        except Exception:
            logger.exception("delete_notes: DB delete failed.")
            return {"response": "I couldn't delete your notes right now.", "data": {}, "confidence": 0.0}
        if not deleted:
            return {"response": "You don't have any notes to delete.", "data": {}, "confidence": 0.9}
        return {"response": f"Deleted {deleted} note(s).", "data": {"deleted": deleted}, "confidence": 0.95}

    def _note_set_preference(self, entities: dict) -> dict:
        """Remember a named preference ("set my location preference to Mumbai").

        Args:
            entities (dict): ``key`` and ``value``.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        key, value = entities.get("key", ""), entities.get("value", "")
        if not value:
            return {"response": "What should I remember?", "data": {}, "confidence": 0.0}
        if not key or key == "preference":
            return {"response": "What should I call this preference? (e.g. 'set my location preference to Mumbai')",
                    "data": {}, "confidence": 0.3}
        self.learn(key, value)
        return {"response": "Got it, I'll remember that.", "data": {}, "confidence": 0.95}
