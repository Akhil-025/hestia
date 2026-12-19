"""
modules/mnemosyne/notes.py

Notes, your name and named preferences: the parts of memory you ask for
directly ("take a note", "what are my notes", "call me Sam", "set my
location preference to Mumbai").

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
            return self._note_list(entities)
        if intent == "delete_notes":
            return self._note_delete_all(entities)
        return self._note_set_preference(entities)

    def _note_save_name(self, entities: dict) -> dict:
        """Remember what to call you.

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
        """Take a note.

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
        if not note:
            return {"response": "What would you like me to note down?", "data": {}, "confidence": 0.0}
        return {"response": f"Note saved: {note}", "data": {"note": note}, "confidence": 0.95}

    def _note_list(self, entities: dict | None = None) -> dict:
        """List your notes, most recent first, optionally only those about a topic.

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
            matched = [c for c in contents if topic in c.lower()][:10]
            if not matched:
                return {"response": f"I don't have any notes about '{topic}'.",
                        "data": {"notes": [], "topic": topic}, "confidence": 0.85}
            body = f"Your notes about '{topic}':\n" + "\n".join(f"- {c}" for c in matched)
            return {"response": body, "data": {"notes": matched, "topic": topic}, "confidence": 0.9}
        body = "Your notes:\n" + "\n".join(f"- {c}" for c in contents[:10])
        return {"response": body, "data": {"notes": contents[:10]}, "confidence": 0.9}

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
