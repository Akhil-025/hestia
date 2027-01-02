"""
modules/mnemosyne/engine.py

MnemosyneEngine: unified entry point for memory, goals, and summarisation.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from core.request_origin import as_typed
from modules.base import BaseModule
from .config import get_config
from .db import MnemosyneDB
from .extensions import EXTENSION_INTENTS, MnemosyneExtensionsMixin
from .notes import NOTE_INTENTS, NotesMixin
from .knowledge import KNOWLEDGE_INTENTS, LIFELOG_EVENTS, KnowledgeMixin, KnowledgeStore

logger = logging.getLogger(__name__)

# A saved note's reply starts like this; what follows is the note itself.
_NOTE_PREFIX_RE = re.compile(r'^Note saved:\s*', re.IGNORECASE)

# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------

try:
    from .vector_store import MnemosyneVectorStore
    _CHROMA_AVAILABLE = True
except ImportError:
    logger.warning(
        "ChromaDB or sentence-transformers not available; semantic memory disabled."
    )
    _CHROMA_AVAILABLE = False

try:
    from .summariser import Summariser
    _SUMMARISER_AVAILABLE = True
except ImportError:
    logger.warning("Summariser not available; summarisation disabled.")
    _SUMMARISER_AVAILABLE = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string.

    Returns:
        str: The current UTC time as an ISO-8601 string.
    """
    return datetime.now(timezone.utc).isoformat()


def _readable(key: str) -> str:
    """Convert a snake_case key to a human-readable label.

    Args:
        key (str): Lookup key.

    Returns:
        str: The converted value.
    """
    return key.replace("_", " ")


def _months_delta(months: float):
    """A timedelta approximating *months* calendar months (30.44 days/month average).

    Args:
        months (float): How many months.

    Returns:
        A timedelta approximating *months* calendar months (30.44 days/month average).
    """
    from datetime import timedelta
    return timedelta(days=months * 30.44)


def _normalise_key(key: str) -> str:
    """Lowercase, underscore-stripped form of a fact key, for fuzzy-matching similar keys.

    Args:
        key (str): Lookup key.

    Returns:
        str: The cleaned key.
    """
    return (key or "").lower().replace("_", " ").strip()


# How sure Hestia is of a fact depends on where it came from; a
# user's own hedge ("I think my locker is 42") also lowers it. Recall words
# anything below _LOW_CONFIDENCE as uncertain.
_SOURCE_CONFIDENCE: dict[str, float] = {
    "user": 1.0, "study": 1.0, "device": 0.9,
    "imported": 0.8, "obsidian": 0.8, "inferred": 0.6, "generated": 0.6,
}
_HEDGED_CONFIDENCE = 0.6
_LOW_CONFIDENCE = 0.75
_VERY_LOW_CONFIDENCE = 0.5
_HEDGE_RE = re.compile(
    r"\b(?:i think|i guess|i believe|i suppose|i'm not (?:totally |entirely )?sure|"
    r"not (?:totally |entirely )?sure|maybe|probably|perhaps|possibly|might be|could be|"
    r"if i recall|if i remember|i vaguely)\b", re.I,
)


def _relative_day(ts: datetime) -> str:
    """'today' / 'yesterday' / 'on Tuesday' / 'on 2026-01-15' relative to now, for provenance phrasing.

    Args:
        ts (datetime): The time.

    Returns:
        str: The text.
    """
    now = datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    days = (now.date() - ts.date()).days
    if days == 0:
        return "today"
    if days == 1:
        return "yesterday"
    if 2 <= days <= 6:
        return f"on {ts.strftime('%A')}"
    return f"on {ts.strftime('%Y-%m-%d')}"


# ---------------------------------------------------------------------------
# Response builders
# ---------------------------------------------------------------------------

def _ok(response: str, data: Optional[dict] = None, confidence: float = 0.9) -> dict:
    """Build a normal answer.

    Args:
        response (str): Response to inspect.
        data (Optional[dict]): Input data. Optional.
        confidence (float): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

    Returns:
        dict: Response dict with the reply text under ``response``.
    """
    return {"response": response, "data": data or {}, "confidence": confidence}


def _miss(response: str = "I don't have anything on that.") -> dict:
    """Build an answer for something that wasn't found.

    Args:
        response (str): Response to inspect. Defaults to ``"I don't have anything on that."``.

    Returns:
        dict: Response dict with the reply text under ``response``.
    """
    return {"response": response, "data": {}, "confidence": 0.0}


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

#: A module's own result, such as a simulation. You never said it, so it isn't "something you told me".
_OWN_RESULT = re.compile(r"(?:ares|metis|orpheus)_", re.I)


class MnemosyneEngine(KnowledgeMixin, NotesMixin, MnemosyneExtensionsMixin, BaseModule):
    """
    Unified entry point for memory, goals, and summarisation.

    Responsibilities
    ----------------
    - Persist and retrieve interactions via SQLite (MnemosyneDB).
    - Provide semantic recall via an optional ChromaDB vector store.
    - Delegate periodic summarisation to an optional Summariser.
    - Expose a stable `handle` / `can_handle` interface for the dispatcher.
    """
    SKILLS = "modules.mnemosyne.skills"

    name = "mnemosyne"
    # Athena announces new papers and followed topics; Mnemosyne keeps the digest note and the interest.
    QUERIES = {"preference": "query_preference", "device_location": "query_device_location",
               "location_label": "query_location_label", "context_facts": "query_context_facts",
               "recall": "query_recall", "recent_talk": "query_recent_talk", "recent_notes": "query_recent_notes", "allergies": "query_allergies", "diet": "query_diet", "last_answer": "query_last_answer", "study_topics": "query_study_topics"}
    EVENT_SUBSCRIPTIONS = {"paper.discovered": "on_papers_discovered", "topic.followed": "on_topic_followed",
                           "topic.unfollowed": "on_topic_unfollowed", "fact.observed": "on_fact_observed",
                           # The lifelog: what you did, as other modules report it (modules/mnemosyne/knowledge.py).
                           **{t: "on_life_event" for t in LIFELOG_EVENTS}}

    _INTENTS: frozenset[str] = frozenset(
        {
            "remember",
            "recall",
            "get_facts",
            "learn_fact",
            "forget_fact",
            "get_user_info",
        }
    ) | EXTENSION_INTENTS | NOTE_INTENTS | KNOWLEDGE_INTENTS

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, hestia_llm: Any) -> None:
        """Initialise the ``MnemosyneEngine``.

        Args:
            hestia_llm (Any): Hestia's language model.
        """
        self.config = get_config()
        self.db = MnemosyneDB(self.config.db_path)
        self.hestia_llm = hestia_llm
        self.vector_store: Optional[MnemosyneVectorStore] = None
        self.summariser: Optional[Summariser] = None
        # Callbacks told about every precise device-location update
        # (Chronos uses this for "remind me when I get home").
        self._location_listeners: list[Any] = []
        # Fact history, contradictions, people and the lifelog, next to the main database.
        try:
            kpath = ":memory:" if str(self.config.db_path) == ":memory:" else \
                str(Path(self.config.db_path).with_name("knowledge.db"))
            self.knowledge: Optional[KnowledgeStore] = KnowledgeStore(kpath)
        except Exception:
            logger.warning("Mnemosyne's knowledge store couldn't be opened.", exc_info=True)
            self.knowledge = None

        if _CHROMA_AVAILABLE:
            self.vector_store = MnemosyneVectorStore(
                self.config.chroma_dir,
                self.config.embedding_model,
            )

        if _SUMMARISER_AVAILABLE:
            self.summariser = Summariser(self, hestia_llm)

        # Knowledge graph, study cards, episodes, quizzes, and the opt-in
        # Obsidian / paper-monitor features. See
        # extensions.py; each component degrades independently.
        self._init_extensions()

        logger.info(
            "MnemosyneEngine ready (vector_store=%s, summariser=%s)",
            self.vector_store is not None,
            self.summariser is not None,
        )

    # ------------------------------------------------------------------
    # BaseModule interface
    # ------------------------------------------------------------------

    def can_handle(self, intent: str) -> bool:
        """Return whether this module handles *intent*.

        Args:
            intent (str): Intent name.

        Returns:
            bool: True if this module handles *intent*, otherwise False.
        """
        return intent in self._INTENTS

    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Route an intent to the appropriate handler.

        Returns a response dict with keys: response, data, confidence.
        Never raises; errors are caught and returned as low-confidence misses.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            return self._dispatch(intent, entities, context)
        except Exception:
            logger.exception("handle() failed for intent=%s", intent)
            return _miss("Something went wrong retrieving that memory.")

    # ------------------------------------------------------------------
    # Dispatcher (private)
    # ------------------------------------------------------------------

    def _dispatch(self, intent: str, entities: dict, context: dict) -> dict:
        """Route *intent* to the handler that answers it.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        query: str = (
            entities.get("query")
            or entities.get("raw_query")
            or context.get("raw_query", "")
        )

        if intent in ("remember", "recall", "get_facts"):
            return self._handle_recall(query)

        if intent == "get_user_info":
            return self._handle_get_user_info(entities, query)

        if intent == "learn_fact":
            return self._handle_learn_fact(entities)

        if intent == "forget_fact":
            return self._handle_forget_fact(entities)

        if intent in KNOWLEDGE_INTENTS:
            return self._dispatch_knowledge(intent, entities, entities.get("raw_query") or context.get("raw_query", ""))

        if intent in NOTE_INTENTS:
            return self._dispatch_notes(intent, entities, entities.get("raw_query") or context.get("raw_query", ""))

        if intent in EXTENSION_INTENTS:
            result = self._dispatch_extension(intent, entities, context)
            if result is not None:
                return result

        return _miss()

    # ------------------------------------------------------------------
    # Intent handlers (private)
    # ------------------------------------------------------------------

    def _handle_recall(self, query: str) -> dict:
        """Answer what is remembered about something.

        Args:
            query (str): The user's query.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        response = self.remember(query)
        if not response:
            response = "I don't have any memories about that yet."
        return _ok(response, confidence=0.85)

    def _handle_get_user_info(self, entities: dict, query: str) -> dict:
        """`or ""` (not just a `.get(..., "")` default) because the NLU can emit the key explicitly as None
        (present but empty) rather than omitting it — a plain default only covers the missing-key case
        and `.strip()` on None would raise, turning this into a generic "something went wrong" instead
        of falling through to recall.

        Say, for example: "what do you know about me" or "tell me about myself".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            query (str): The user's query.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        key: str = (entities.get("key") or "").strip()

        if key:
            value = self.db.get_fact(key)
            if value:
                # Read the row BEFORE touching it: touch_fact clears the stale
                # flag, and the reply should still say the fact may be out of date.
                row = self.db.get_fact_row(key)
                self.db.touch_fact(key)
                label = "name" if key == "user_name" else _readable(key)
                provenance = (
                    self._provenance_phrase(
                        row.get("created_at"), row.get("source"),
                        row.get("confidence"), bool(row.get("stale")),
                    )
                    if row else ""
                )
                return _ok(f"Your {label} is {value}.{provenance}", confidence=0.95)
            return _ok("I don't have that information yet.", confidence=0.5)

        # Fallback: semantic recall
        response = self.remember(query)
        return _ok(response or "I don't have anything on that.", confidence=0.85)

    def _handle_learn_fact(self, entities: dict) -> dict:
        """Save a fact about you, and say when it contradicts an older one.

        Say, for example: "learn this fact: my sister's name is Priya" or "remember that I'm
        allergic to peanuts".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        key: str = str(entities.get("key") or "").strip()
        value: str = str(entities.get("value") or "").strip()

        if not key or not value:
            # Salvage "my sister's name is Priya" from the raw text instead
            # of discarding a fact the user clearly stated.
            from modules.mnemosyne.keys import salvage_fact
            salvaged = salvage_fact(str(entities.get("raw_query") or ""))
            if salvaged:
                key, value = salvaged
            else:
                return _ok("What should I remember?", confidence=0.0)

        from modules.mnemosyne.keys import canonical_key, is_junk
        key = canonical_key(key)
        if is_junk(key, value):
            return _ok("I couldn't tell what to remember from that. Could you "
                       "rephrase it, e.g. \"my sister's name is Priya\"?",
                       confidence=0.3)

        # Contradiction check runs BEFORE writing, against
        # the fact table as it stood before this call — checking after
        # the write risks the new row itself (if its key happens to fuzzy-
        # match something) being compared against, which is meaningless.
        conflict = self.check_for_contradiction(key, value)

        # "I think my locker is 42" is stored as a fact the user was
        # unsure of; an explicit numeric `confidence` entity beats the hedge.
        raw = str(entities.get("raw_query") or "")
        confidence: Optional[float] = None
        try:
            if entities.get("confidence") is not None:
                confidence = float(entities["confidence"])
        except (TypeError, ValueError):
            confidence = None
        hedged = confidence is None and bool(_HEDGE_RE.search(raw))
        if hedged:
            confidence = _HEDGED_CONFIDENCE

        value = as_typed(value)                                  # "Nashik", not "nashik"
        before = getattr(self.db, "get_fact", lambda _k: None)(key)
        result = self.learn(key, value, confidence=confidence)

        if before and str(before).lower() != value.lower() and not key.startswith("user_") and not result["deduplicated"]:
            return _ok(f"Changed: your {_readable(key)} is now {value} (it was {before}).", confidence=0.95, data={"previous": before})

        if result["deduplicated"]:
            other = _readable(result["matched_key"])
            return _ok(
                f"I already have that noted (as your {other}).", confidence=0.9,
                data={"deduplicated": True, "matched_key": result["matched_key"]},
            )

        if key.startswith("user_is_"):
            response = f"Got it — I'll remember that you're {_readable(key[8:])}."
        elif key.startswith(("user_likes_", "user_dislikes_")):
            verb = "like" if key.startswith("user_likes_") else "dislike"
            response = f"Got it — I'll remember that you {verb} {_readable(key.split('_', 2)[2])}."
        else:
            response = f"Got it — I'll remember your {_readable(key)}."
        if hedged or (confidence is not None and confidence < _LOW_CONFIDENCE):
            response += " I'll note that you weren't sure."
        if conflict:
            response += (
                f" Note: this seems to differ from what you told me about "
                f"your {_readable(conflict['key'])} (\"{conflict['value']}\") — "
                f"let me know if that one should be updated instead."
            )
        return _ok(response, confidence=0.95, data={"conflict": conflict} if conflict else {})

    def _handle_forget_fact(self, entities: dict) -> dict:
        """Forget a remembered fact — a single one by exact key, or every
        fact matching a pattern ("forget everything about
        X"). Both paths are gated by the orchestrator's confirmation
        mechanism (see HestiaOrchestrator._resolve_pending): the first
        call shows what's about to be forgotten and asks for confirmation
        instead of deleting immediately — forgetting is not undoable, and
        doubly so for a bulk delete.

        Say, for example: "forget that I'm allergic to peanuts".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        pattern: str = (entities.get("pattern") or entities.get("topic") or "").strip()
        if pattern:
            return self._handle_forget_matching(entities, pattern)

        key: str = (entities.get("key") or "").strip()
        if not key:
            # Alias hits arrive with no entities: derive the key from the raw
            # text ("forget that I work as an engineer" -> job).
            from modules.mnemosyne.keys import salvage_fact, canonical_key
            salvaged = salvage_fact(str(entities.get("raw_query") or ""))
            if salvaged:
                cand = canonical_key(salvaged[0])
                if self.db.get_fact(cand) is not None:
                    key = cand
                else:
                    return _ok(f"I don't have anything remembered for {_readable(cand)}.", confidence=0.5)
        if not key:
            import re
            said = re.match(r"(?:please )?forget (?:that |about )(.{4,})", str(entities.get("raw_query") or "").strip(" .!"), re.I)
            if said:
                return self._handle_forget_matching(entities, re.sub(r"^(?:my|i|i'm|i am) ", "", said[1], flags=re.I))
            return _ok("Which fact should I forget?", confidence=0.0)

        if self.db.get_fact(key) is None:                    # "my locker number" is kept as locker_number
            from modules.mnemosyne.keys import canonical_key
            key = canonical_key(key)
        if not entities.get("_confirmed"):
            current = self.db.get_fact(key)
            if not current:
                return _ok(f"I don't have anything remembered for {_readable(key)}.", confidence=0.5)
            return {
                "response": (
                    (f"Forget that you're {_readable(key[8:])}? " if key.startswith("user_is_")
                       else f"Forget your {_readable(key)} (\"{current}\")? ")
                    + "Say yes to confirm."
                ),
                "data": {"key": key, "value": current},
                "confidence": 0.9,
                "needs_confirmation": True,
                "confirm_intent": "forget_fact",
                "confirm_entities": {"key": key},
                "confirm_label": f"forget your {_readable(key)}",
            }

        self.forget(key)
        logger.info("Fact forgotten: key=%s", key)
        return _ok(f"Forgotten: {_readable(key)}.", confidence=0.9)

    def undo_action(self, intent: str) -> Any:
        """How "undo that" takes back what a snapshot can't see: a note is written with the conversation, after the reply.

        Args:
            intent (str): What was done.

        Returns:
            Any: Something to call that says whether it worked; None for other intents.
        """
        if intent != "take_note":
            return None
        last = max((n["id"] for n in self.db.get_notes_with_ids(1)), default=0)

        def take_back() -> bool:
            """Delete the first note written since.

            Returns:
                bool: Whether there was one.
            """
            newer = sorted(n["id"] for n in self.db.get_notes_with_ids(50) if n["id"] > last)
            return bool(self.db.delete_notes_by_id(newer[:1]))
        return take_back

    def _handle_forget_matching(self, entities: dict, pattern: str) -> dict:
        """Find the facts that a request to forget means, and ask before deleting.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            pattern (str): Pattern to match.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        matches = self.find_matching_facts(pattern)
        if not matches:
            return _ok(f"I don't have anything remembered about {pattern}.", confidence=0.5)

        if not entities.get("_confirmed"):
            listed = ", ".join(_readable(k) for k in matches[:10])
            more = f" and {len(matches) - 10} more" if len(matches) > 10 else ""
            return {
                "response": (
                    f"That would forget {len(matches)} thing(s) about {pattern}: "
                    f"{listed}{more}. Say yes to confirm."
                ),
                "data": {"pattern": pattern, "keys": matches},
                "confidence": 0.9,
                "needs_confirmation": True,
                "confirm_intent": "forget_fact",
                "confirm_entities": {"pattern": pattern},
                "confirm_label": f"forget everything about {pattern}",
            }

        removed = self.forget_matching(matches)
        logger.info("Bulk-forgot %d fact(s) matching %r: %s", len(removed), pattern, removed)
        return _ok(f"Forgotten: {len(removed)} thing(s) about {pattern}.", confidence=0.9)

    # ------------------------------------------------------------------
    # Core memory operations (public)
    # ------------------------------------------------------------------

    def push(
        self,
        user_text: str,
        hestia_response: str,
        intent: str,
        source_device: str = "hestia",
    ) -> None:
        """Persist an interaction and trigger summarisation if due.

        Args:
            user_text (str): What you said.
            hestia_response (str): What Hestia answered.
            intent (str): Intent name.
            source_device (str): The device you spoke to. Defaults to ``'hestia'``.
        """
        if not user_text or not hestia_response:
            logger.warning("push() called with empty user_text or hestia_response; skipping.")
            return

        self.db.push_interaction(user_text, hestia_response, intent, source_device)

        self._last_push = time.monotonic()
        if self.summariser and self.summariser.should_summarise():
            if self.summarise_when_quiet:
                self._summarise_later()
                return
            try:
                self.summariser.run()
            except Exception:
                logger.exception("Summarisation failed; continuing without it.")

    def route_personal(self, text: str) -> Optional[dict]:
        """Recognise a request about a fact or note you stored (modules/mnemosyne/route.py).

        Args:
            text (str): The request.

        Returns:
            Optional[dict]: ``intent`` and ``entities``, or None.
        """
        from .route import personal_route
        return personal_route(text, self.db)

    #: Set by the running assistant. The summary takes the language model 10 to 40 seconds, and your next request would wait for it.
    summarise_when_quiet = False
    _QUIET_SECONDS = 90.0
    _LONGEST_WAIT = 1800.0
    _last_push = 0.0
    _summary_waits = False

    def _summarise_later(self) -> None:
        """Write the summary once you have been quiet for a while, on a thread of its own."""
        if self._summary_waits:
            return
        self._summary_waits = True

        def work() -> None:
            """Wait for a quiet moment, then summarise."""
            began = time.monotonic()
            try:
                while time.monotonic() - self._last_push < self._QUIET_SECONDS and time.monotonic() - began < self._LONGEST_WAIT:
                    time.sleep(min(5.0, self._QUIET_SECONDS))
                if self.summariser is not None:
                    self.summariser.run()
            except Exception:
                logger.exception("Summarisation failed; continuing without it.")
            finally:
                self._summary_waits = False

        threading.Thread(target=work, daemon=True, name="MnemosyneSummary").start()

    def remember(self, query: str, n: int = 5) -> str:
        """Semantic recall over summaries and facts.

        Returns a natural-language string or an empty string when nothing
        is found (callers decide how to phrase the fallback).

        Args:
            query (str): The user's query.
            n (int): How many items to return. Defaults to ``5``.

        Returns:
            str: A natural-language string or an empty string when nothing is found .
        """
        if not query or not query.strip():
            return ""

        # Keyword recall works with no embedding model at all, and catches exact names and numbers that an
        # embedding blurs; vector results, when there are any, come first.
        keyword = self._keyword_recall(query, n)
        summaries, facts = [], []
        if self.vector_store:
            try:
                summaries = self.vector_store.search(
                    query,
                    n_results=n,
                    where={"type": {"$eq": "summary"}},
                )
                facts = self.vector_store.search(
                    query,
                    n_results=n,
                    where={"type": {"$eq": "fact"}},
                )
            except Exception:
                logger.exception("Vector search failed for query=%r; using keyword recall", query)
                summaries, facts = [], []

        try:
            notes = self._recall_notes(query, n)
        except Exception:
            logger.debug("note recall failed", exc_info=True)
            notes = []
        results = summaries + facts + notes + keyword + self._web_results(query, n)
        if not results:
            return ""

        # Deduplicate by id, sorted by relevance score descending.
        # `r["id"]` is the vector store's doc_id: for facts this is the fact
        # `key` (see `learn()` above), and for summaries it's the summary's
        # own row id (see `mnemosyne/summariser.py`). Both are non-empty
        # strings by construction — `learn()` rejects an empty key, and
        # summary ids are generated from an autoincrement primary key — so
        # `seen` correctly dedupes on a stable identifier rather than on
        # content, which two different facts/summaries could otherwise share.
        seen: set[str] = set()
        deduped = []
        for r in sorted(results, key=lambda x: x["score"], reverse=True):
            assert r.get("id"), f"vector_store result missing non-empty id: {r!r}"
            if r["id"] not in seen:
                deduped.append(r)
                seen.add(r["id"])

        # Vector search always returns up to `n_results` items even when
        # none of them are actually relevant to the query — for a vague
        # query like "what did we talk about yesterday?" the embedding
        # weakly matches everything in history (job offers, flights, pizza,
        # SWOT analyses), and without a floor all of it gets concatenated
        # into one answer, which reads as a hallucinated mashup even though
        # every individual line is real.
        # `score` is now 1/(1 + L2_distance) (see
        # vector_store.py::_distances_to_scores) — an absolute,
        # batch-independent similarity, not a per-query min-max rescale.
        # 0.5 is a starting point (score=0.5 <=> L2 distance=1.0 between
        # embeddings), not a measured value — I don't have a way to run
        # your actual embedding model here, so log the (query, score) pairs
        # for a week of real traffic and adjust this against where genuine
        # matches vs. noise actually fall for your embedding_model config.
        _MIN_RELEVANCE = 0.5
        deduped = [r for r in deduped if r.get("score", 0) >= _MIN_RELEVANCE]

        lines: list[str] = []
        for r in deduped[:n]:
            line = self._format_result(r)
            if line:
                lines.append(line)
            # Being recalled is direct evidence a fact is still relevant
            # (the frequency signal, and the decay job reads
            # this same access_count/last_accessed pair to know what NOT
            # to flag as stale).
            meta = r.get("metadata") or {}
            if meta.get("type") == "fact" and meta.get("key"):
                try:
                    self.db.touch_fact(meta["key"])
                except Exception:
                    logger.debug("touch_fact failed for key=%s", meta.get("key"))

        return " ".join(lines)

    def _web_results(self, query: str, n: int = 5) -> list[dict]:
        """Memories reached through the memory web, shaped like the other recall results. Facts it reaches are
        reported under their own key so they dedupe with keyword and vector hits.

        Args:
            query (str): The user's query.
            n (int): How many items to return. Defaults to ``5``.

        Returns:
            list[dict]: Memories reached through the memory web, shaped like the other recall
                results.
        """
        web_recall = getattr(self, "web_recall", None)
        if not callable(web_recall):
            return []
        found = web_recall(query, n=n)
        if not found:
            return []
        top = found[0].score or 1.0
        best_assoc = max((r.score for r in found if r.via), default=0.0) or 1.0
        out = []
        for r in found:
            if r.score < 0.25 * top and not r.via:
                continue
            kind, _, ident = r.ref.partition(":")
            meta = {"type": kind, "created_at": r.created, "via": r.why()}
            text = r.text
            if kind == "fact":
                meta["key"] = ident
                text = r.label.split(":", 1)[-1].strip()
            elif kind == "summary":
                ident = str(ident)
            # direct hits score like other recall (0.55-0.95); memories reached through links sit just above the
            # relevance floor, ordered among themselves, so they follow the direct answers
            score = 0.55 + 0.4 * r.score / top if r.score >= 0.25 * top else 0.52 + 0.1 * r.score / best_assoc
            out.append({"id": ident if kind in ("fact", "summary") else r.ref, "text": text, "metadata": meta,
                        "score": round(score, 3)})
        return out

    def _keyword_recall(self, query: str, n: int = 5) -> list[dict]:
        """BM25 over facts and summaries in SQLite, shaped like vector-store results (score 0.5-1.0).

        Args:
            query (str): The user's query.
            n (int): How many items to return. Defaults to ``5``.

        Returns:
            list[dict]: The entries, each a ``dict``.
        """
        try:
            from core.text_rank import BM25, terms
        except Exception:
            return []
        try:
            facts = self.db.get_all_facts(1000)
            sums = self.db.get_recent_summaries(200)
        except Exception:
            logger.debug("keyword recall: db read failed", exc_info=True)
            return []
        docs = []
        for f in facts:
            docs.append((f"{_readable(f['key'])} {f['key']} {f['value']}",
                         dict(id=f["key"], text=str(f["value"]), metadata=dict(
                             type="fact", key=f["key"], created_at=f.get("created_at"), source=f.get("source"),
                             confidence=f.get("confidence")))))
        for sm in sums:
            docs.append((f"{sm.get('topic') or ''} {sm.get('content') or ''}",
                         dict(id=str(sm.get("id")), text=str(sm.get("content") or ""), metadata=dict(
                             type="summary", topic=sm.get("topic"), created_at=sm.get("created_at")))))
        if not docs or not terms(query):
            return []
        scores = BM25([d[0] for d in docs]).score(query)
        top = max(scores) if scores else 0
        if top <= 0:
            return []
        out = []
        for (body, rec), sc in sorted(zip(docs, scores), key=lambda x: -x[1])[: n * 2]:
            if sc < 0.35 * top:
                break
            out.append({**rec, "score": 0.5 + 0.5 * sc / top})
        return out[:n]

    def personal_context(self, query: str = "", recent: int = 3, k: int = 5) -> str:
        """Compact context for a chat reply: the user's name, what's relevant to *query*, facts marked important, and
        the last few exchanges. Empty when memory holds nothing useful. Read-only (recall does not bump counts).

        Args:
            query (str): The words to look for. Defaults to ``''``.
            recent (int): How many of the latest facts to include. Defaults to ``3``.
            k (int): How many items to return. Defaults to ``5``.

        Returns:
            str: The text.
        """
        lines: list[str] = []
        try:
            name = self.db.get_fact("user_name")
            name = (name or {}).get("value") if isinstance(name, dict) else name
        except Exception:
            name = None
        if name:
            lines.append(f"The user's name is {name}.")
        relevant: list[str] = []
        if query and query.strip():
            hits = self._keyword_recall(query, k)
            if self.vector_store:
                try:
                    for r in self.vector_store.search(query, n_results=k, where={"type": {"$eq": "fact"}}):
                        if r.get("score", 0) >= 0.55:
                            hits.append(r)
                except Exception:
                    logger.debug("personal_context vector search failed", exc_info=True)
            seen = set()
            for r in sorted(hits, key=lambda x: -x.get("score", 0)):
                meta = r.get("metadata") or {}
                key = meta.get("key") or r.get("id")
                if key in seen or key == "user_name":
                    continue
                seen.add(key)
                if meta.get("type") == "fact":
                    if not self._may_use(str(meta.get("key", "")), str(r.get("text", "")), query):
                        continue
                    relevant.append(f"- {_readable(meta.get('key', ''))}: {r.get('text', '')}")
                elif r.get("text"):
                    relevant.append(f"- earlier: {str(r['text'])[:220]}")
                if len(relevant) >= k:
                    break
        try:
            important = [f for f in self.get_top_facts_scored(12) if float(f.get("importance") or 0.5) >= 0.8
                         and f.get("key") != "user_name"]
        except Exception:
            important = []
        for f in [f for f in important if self._may_use(f["key"], str(f["value"]), query)][:3]:
            line = f"- {_readable(f['key'])}: {f['value']}"
            if line not in relevant:
                relevant.append(line)
        if relevant:
            lines.append("Things the user has told you that may matter here:\n" + "\n".join(relevant))
        linked = []
        web_recall = getattr(self, "web_recall", None)
        if callable(web_recall):
            shown = "\n".join(relevant)
            for r in web_recall(query, n=4):
                if r.kind == "fact" and (r.label.split(":")[-1].strip() in shown or not self._may_use(r.label.split(":")[0], r.label.partition(":")[2], query)):
                    continue
                body = r.label if r.kind == "fact" else (r.text or r.label).replace("\n", " ")[:220]
                linked.append(f"- {body}" + (f" (linked through {r.why()})" if r.why() else ""))
        if linked:
            lines.append("Related memories (use only if they help):\n" + "\n".join(linked[:3]))
        try:
            turns = [t for t in self.db.get_recent_interactions(recent + 2) if t.get("query")][:recent]
        except Exception:
            turns = []
        if turns:
            conv = []
            for t in reversed(turns):
                conv.append(f"User: {str(t.get('query'))[:200]}")
                if t.get("response"):
                    conv.append(f"Hestia: {str(t.get('response'))[:240]}")
            lines.append("Recent conversation:\n" + "\n".join(conv))
        return "\n".join(lines)

    @staticmethod
    def _may_use(key: str, value: str, query: str) -> bool:
        """Whether a fact may go into this prompt (secrets never; private facts only when asked about, and not for guests).

        Args:
            key (str): The fact's key.
            value (str): Its value.
            query (str): What was asked.

        Returns:
            bool: True if so.
        """
        from modules.mnemosyne.memory_skills import may_use
        try:
            return may_use(key, value, query)
        except Exception:
            logger.debug("privacy check failed", exc_info=True)
            return False

    def learn(
        self, key: str, value: str, source: str = "user",
        confidence: Optional[float] = None,
    ) -> dict:
        """Persist a key/value fact to SQLite and the vector store.

        Returns {"deduplicated": bool, "matched_key": Optional[str]} —
        every existing caller (several modules call this as a fire-and-
        forget statement and never inspected the old None return) is
        unaffected by this becoming a dict instead of None.

        Deduplication only applies when *key* doesn't already exist:
        an update to an existing key is deliberate (the caller already
        knows the key) and goes through the normal upsert untouched. Only
        for a genuinely NEW key is the value checked against existing
        facts' values — if it closely matches one under a DIFFERENT key,
        that existing fact's reference count is bumped instead of writing
        a near-duplicate second copy.

        Args:
            key (str): Lookup key.
            value (str): The value to work on.
            source (str): Where the data came from. Defaults to ``'user'``.
            confidence (Optional[float]): How sure the answer is, from 0 to 1. Optional.

        Returns:
            dict: A dictionary with ``deduplicated``, ``matched_key`` and ``conflict``.

        Raises:
            ValueError: If ``not key or not value``.
        """
        if not key or not value:
            raise ValueError(f"learn() requires non-empty key and value; got key={key!r} value={value!r}")

        is_new_key = self.db.get_fact(key) is None
        if is_new_key:
            matched_key = self._find_duplicate_value(key, value)
            if matched_key:
                self.db.touch_fact(matched_key)
                logger.info(
                    "learn(): %r deduplicated against existing fact %r "
                    "(value similarity >= %.2f); no new row written.",
                    key, matched_key, self._DEDUP_VALUE_SIMILARITY,
                )
                return {"deduplicated": True, "matched_key": matched_key}

        # Something you said yourself is never overwritten by what a module inferred; the
        # disagreement is kept for you to settle ("show contradictions").
        change = self.check_fact_change(key, value, source)
        if change == "conflict":
            logger.info("learn(): %s from %s contradicts what you said; kept yours.", key, source)
            return {"deduplicated": False, "matched_key": None, "conflict": True}

        # Explicit *confidence* wins; else it follows from the source.
        if confidence is None:
            confidence = _SOURCE_CONFIDENCE.get(source, 1.0)
        confidence = max(0.0, min(1.0, float(confidence)))
        self.db.set_fact(key, value, source, confidence)

        if self.vector_store:
            metadata = {
                "type": "fact",
                "created_at": _utc_now(),
                "key": key,
                "source": source,
                "confidence": confidence,
            }
            try:
                self._add_fact_vector(key, value, metadata)
            except ImportError:
                # Embeddings are optional: the fact is saved, just not searchable by meaning.
                logger.info("Embeddings aren't installed; %s saved without a vector.", key)
            except Exception:
                logger.exception("Vector store add failed for key=%s", key)

        self._graph_learn_fact(key, value)      # Keep the graph current

        return {"deduplicated": False, "matched_key": None}

    def forget(self, key: str) -> None:
        """Remove a fact from SQLite and the vector store.

        Args:
            key (str): Lookup key.

        Raises:
            ValueError: If ``not key``.
        """
        if not key:
            raise ValueError("forget() requires a non-empty key.")

        self.db.delete_fact(key)
        self._graph_forget_fact(key)            # graph edges + study card go with it

        if self.vector_store:
            try:
                self.vector_store.delete(key)
            except Exception:
                logger.exception("Vector store delete failed for key=%s", key)

    # ------------------------------------------------------------------
    # Summarisation helpers (public)
    # ------------------------------------------------------------------

    def trigger_summarise(self) -> None:
        """Externally trigger an immediate summarisation run."""
        if not self.summariser:
            logger.warning("trigger_summarise() called but summariser is unavailable.")
            return
        try:
            self.summariser.run()
        except Exception:
            logger.exception("trigger_summarise() failed.")

    def add_summary(
        self,
        period_start: str,
        period_end: str,
        content: str,
        topic: str,
        interaction_count: int,
    ) -> int:
        """Write a summary to SQLite and embed it in the vector store.

        Args:
            period_start (str): When the time begins.
            period_end (str): When the time ends.
            content (str): Content to work on.
            topic (str): The subject.
            interaction_count (int): How many exchanges were summed up.

        Returns:
            int: A summary to SQLite and embed it in the vector store.

        Raises:
            ValueError: If ``not content or not content.strip()``.
        """
        if not content or not content.strip():
            raise ValueError("add_summary() requires non-empty content.")

        summary_id = self.db.add_summary(
            period_start, period_end, content, topic, interaction_count
        )

        if self.vector_store:
            metadata = {
                "type": "summary",
                "created_at": _utc_now(),
                "topic": topic,
            }
            try:
                self.vector_store.add(content, metadata, doc_id=str(summary_id))
            except Exception:
                logger.exception("Vector store add failed for summary_id=%d", summary_id)

        return summary_id

    def get_unsummarised(self, limit: int = 50) -> list[dict]:
        """Conversations that aren't part of a summary yet.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``50``.

        Returns:
            list[dict]: Conversations that aren't part of a summary yet.
        """
        return self.db.get_unsummarised(limit)

    def mark_summarised(self, ids: list[int]) -> None:
        """Mark conversations as summed up.

        Args:
            ids (list[int]): The marks of the entries.
        """
        if ids:
            self.db.mark_summarised(ids)

    # ------------------------------------------------------------------
    # Reminder helpers (public)
    # ------------------------------------------------------------------

    def add_reminder(self, text: str, due_time: str) -> None:
        """Ask Chronos, which owns reminders, to set one.

        Kept for older callers. The reminder is set through a plan step, so it
        lands in Chronos's store, not in Mnemosyne's.

        Args:
            text (str): What to be reminded of.
            due_time (str): When, as an ISO date and time.

        Raises:
            ValueError: If ``not text or not due_time``.
        """
        if not text or not due_time:
            raise ValueError("add_reminder() requires non-empty text and due_time.")
        if self.actions.request("set_reminder", {"task": text, "due": due_time},
                                label=f"remind: {text[:40]}") is None:
            logger.warning("add_reminder: Chronos isn't available; the reminder was not set.")

    def get_due_reminders(self) -> list[dict]:
        """Return the reminders that are due now, from Chronos.

        Returns:
            list[dict]: The due reminders (empty when Chronos isn't available).
        """
        return self.queries.ask("chronos", "due_reminders", {}, default=[]) or []

    def mark_reminder_done(self, rid: int) -> None:
        """Kept for older callers; it does nothing.

        Chronos marks its own reminders done when they fire, so Mnemosyne no
        longer changes reminder state.

        Args:
            rid (int): Ignored.
        """
        logger.debug("mark_reminder_done(%s) ignored: Chronos owns reminder state.", rid)

    # ------------------------------------------------------------------
    # Context and stats (public)
    # ------------------------------------------------------------------

    def inbox_items(self) -> list[dict]:
        """Facts due for spaced-repetition review today. Read-only.

        Returns:
            list[dict]: Facts due for spaced-repetition review today.
        """
        store = getattr(self, "study_store", None)
        if store is None:
            return []
        due = store.due_cards(limit=200)
        if not due:
            return []
        n = len(due)
        return [{"key": f"study:{datetime.now().date().isoformat()}", "kind": "study",
                 "title": f"{n} fact{'s' if n != 1 else ''} due for review", "detail": "say \"start review\"",
                 "priority": 0}]

    def after_undo(self, restored: dict) -> None:
        """core/undo.py put rows back into SQLite; put restored facts back into the vector store too, so semantic
        recall finds them again.

        Args:
            restored (dict): What was put back.
        """
        if not self.vector_store:
            return
        for row in restored.get("facts", []):
            key, value = row.get("key"), row.get("value")
            if not key or not value:
                continue
            meta = {"type": "fact", "created_at": _utc_now(), "key": key,
                    "source": row.get("source") or "user", "confidence": row.get("confidence") or 1.0}
            try:
                self._add_fact_vector(key, value, meta)
            except Exception:
                logger.warning("after_undo: could not re-index fact %r", key, exc_info=True)

    # -- Query Port (read-only answers for other modules) ------------------
    def query_preference(self, params: dict) -> Any:
        """One stored preference, such as ``location``.

        Args:
            params (dict): ``key``, the preference name.

        Returns:
            Any: The preference value, or None.
        """
        return self.get_preference(str(params.get("key") or ""))

    def query_device_location(self, params: dict) -> Optional[dict]:
        """Where the device was last reported to be.

        Args:
            params (dict): Unused.

        Returns:
            Optional[dict]: ``lat``, ``lon``, ``source``, ``label`` and ``updated_at``, or None.
        """
        return self.get_device_location()

    def query_location_label(self, params: dict) -> Optional[str]:
        """A readable name for the device's current position.

        Args:
            params (dict): Unused.

        Returns:
            Optional[str]: Such as ``"Andheri, Mumbai"``, or None.
        """
        return self.get_location_label()

    def query_context_facts(self, params: dict) -> str:
        """The most useful facts about the user, as text for a prompt.

        Args:
            params (dict): What to ask for.

        Returns:
            str: One fact per line.
        """
        return self.get_top_facts_for_context(limit=int(params.get("limit") or 8)) or ""

    def query_study_topics(self, params: dict) -> dict:
        """The topics of a subject you gave a syllabus for, with how well you know each.

        Args:
            params (dict): ``subject``; the latest when empty.

        Returns:
            dict: ``subject`` and ``topics`` (``name``, ``mastery`` from 0 to 1, ``tried``, ``needs``); empty without a syllabus.
        """
        from datetime import date

        from core.book import book
        from modules.mnemosyne.memory_skills import mastery
        want = str(params.get("subject") or "").strip()
        r = book("mnemosyne").one("syllabus", want) if want else (book("mnemosyne").all("syllabus") or [None])[-1]
        if r is None:
            return {}
        return {"subject": r["name"], "topics": [{"name": t["name"], "mastery": round(mastery(t["marks"], date.today()), 3), "tried": bool(t["marks"]), "needs": list(t["needs"])} for t in r["topics"]]}

    def query_last_answer(self, params: dict) -> str:
        """What Hestia answered last, leaving out what she said about work on the screen.

        Args:
            params (dict): Unused.

        Returns:
            str: The answer, or "".
        """
        for r in reversed(self.db.get_recent_interactions(6)):
            if "screen_" not in str(r.get("intent") or "") and r.get("response"):
                return str(r["response"])
        return ""

    def query_diet(self, params: dict) -> list[str]:
        """Facts about you that name a way of eating, such as vegetarian, for whoever plans food.

        Args:
            params (dict): Unused.

        Returns:
            list[str]: ``key: value`` each; facts about other people are left out.
        """
        return [f"{f['key']}: {f['value']}".replace("_", " ") for f in self.db.get_all_facts(limit=5000)
                if re.search(r"\b(?:vegetarian|vegan|eggetarian|pescatarian|jain food|gluten[- ]free|halal)\b", f"{f['key']} {f['value']}".replace("_", " "), re.I) and re.match(r"(?:user|my|i|diet|food)\b|is\b|vegetarian|vegan|eggetarian", f["key"].replace("_", " "), re.I)]

    def query_allergies(self, params: dict) -> list[str]:
        """Facts that mention an allergy or intolerance, for whoever suggests food.

        Args:
            params (dict): Unused.

        Returns:
            list[str]: One ``key: value`` each.
        """
        return [f"{f['key']}: {f['value']}" for f in self.db.get_all_facts(limit=5000) if re.search(r"allerg|intoleran", f"{f['key']} {f['value']}", re.I)]

    def query_recall(self, params: dict) -> str:
        """What Hestia remembers about a topic.

        Args:
            params (dict): ``query`` and optional ``n`` (default 5).

        Returns:
            str: The recalled memories as text.
        """
        return self.remember(str(params.get("query") or ""), n=int(params.get("n") or 5)) or ""

    def query_recent_talk(self, params: dict) -> list[dict]:
        """What was asked and answered lately, for Hestia's look at her own mistakes.

        Args:
            params (dict): ``days`` (1 to 31, default 7).

        Returns:
            list[dict]: ``query``, ``response``, ``intent`` and ``pushed_at``, oldest first.
        """
        from datetime import datetime, timedelta, timezone
        since = datetime.now(timezone.utc) - timedelta(days=max(1, min(31, int(params.get("days") or 7))))
        out = []
        for r in self.db.get_recent_interactions(2000):
            try:
                at = datetime.fromisoformat(str(r.get("pushed_at")).replace("Z", "+00:00"))
            except ValueError:
                continue
            if (at if at.tzinfo else at.replace(tzinfo=timezone.utc)) >= since:
                out.append(r)
        return out

    def query_recent_notes(self, params: dict) -> list[str]:
        """The latest notes the user took.

        Args:
            params (dict): What to ask for.

        Returns:
            list[str]: Note texts, newest first.
        """
        out = []
        for row in self.db.get_by_intent("take_note", int(params.get("limit") or 8)) or []:
            if not isinstance(row, dict):
                continue
            resp = (row.get("response") or "").strip()
            text = _NOTE_PREFIX_RE.sub("", resp).strip() if _NOTE_PREFIX_RE.match(resp) else (row.get("query") or "").strip()
            if text:
                out.append(text)
        return out

    def on_papers_discovered(self, envelope: dict) -> None:
        """Write the new-papers digest to your notes vault.

        Args:
            envelope (dict): The ``paper.discovered`` event.
        """
        p = envelope.get("payload") or {}
        if not p.get("digest"):
            return
        from datetime import datetime as _dt
        try:
            self.write_obsidian_note(f"New papers {_dt.now():%Y-%m-%d}", p["digest"],
                                     tags=["papers"] + list(p.get("sources") or []))
        except Exception:
            logger.exception("Paper digest write-back failed; continuing.")

    def on_fact_observed(self, envelope: dict) -> None:
        """Store a fact another module observed, tagged with that module as its source.

        Args:
            envelope (dict): The ``fact.observed`` event.
        """
        p = envelope.get("payload") or {}
        key, value = str(p.get("key") or "").strip(), str(p.get("value") or "")
        if key and value:
            try:
                self.learn(key, value, source=str(envelope.get("source") or "module"))
            except Exception:
                logger.exception("Could not store observed fact %r.", key)

    def on_topic_followed(self, envelope: dict) -> None:
        """Remember that you follow a research topic.

        Args:
            envelope (dict): The ``topic.followed`` event.
        """
        topic = str((envelope.get("payload") or {}).get("topic") or "").strip()
        if topic:
            self.learn(f"follows_research_topic_{re.sub(r'[^a-z0-9]+', '_', topic.lower()).strip('_')[:60]}",
                       topic, source="athena")

    def on_topic_unfollowed(self, envelope: dict) -> None:
        """Forget that you follow a research topic.

        Args:
            envelope (dict): The ``topic.unfollowed`` event.
        """
        topic = str((envelope.get("payload") or {}).get("topic") or "").strip()
        if topic:
            self.forget(f"follows_research_topic_{re.sub(r'[^a-z0-9]+', '_', topic.lower()).strip('_')[:60]}")

    def get_context(self) -> dict:
        """Return a lightweight context snapshot for NLU enrichment.
        Never raises; returns an empty dict on failure.

        Returns:
            dict: A dictionary with ``mnemosyne_facts``, ``mnemosyne_goals``,
                ``mnemosyne_summaries``, ``mnemosyne_recent``, ``mnemosyne_top_facts`` and
                ``device_location``.
        """
        try:
            s = self.status()
            recent = self.db.get_recent_interactions(3)
            recent_summary = [
                {"query": r["query"], "intent": r["intent"]} for r in recent
            ]
            facts = self.db.get_all_facts()
            top_facts = {f["key"]: f["value"] for f in facts[:5]}

            return {
                "mnemosyne_facts": s.get("facts", 0),
                "mnemosyne_goals": s.get("active_goals", 0),
                "mnemosyne_summaries": s.get("summaries", 0),
                "mnemosyne_recent": recent_summary,
                "mnemosyne_top_facts": top_facts,
                # Not guaranteed to appear in top_facts above (only the 5
                # most-recently-updated facts make that cut), but every god
                # that wants "near me" queries — Chronos for weather,
                # Dionysus for restaurants, Hephaestus for local search —
                # needs this reliably present, not just when it happens to
                # be the most recently touched fact.
                "device_location": self.get_device_location(),
            }
        except Exception:
            logger.exception("get_context() failed.")
            return {}

    # ------------------------------------------------------------------
    # Device location (public)
    # ------------------------------------------------------------------
    # Stored as a fact under a fixed key so it reuses existing
    # set_fact/get_fact plumbing rather than needing a new table. Priority
    # for *source* of the value (browser GPS > Telegram location > IP
    # lookup) is decided by the caller — see web_ui.py / telegram_bot.py /
    # main.py's CLI fallback — this method just persists/retrieves whatever
    # it's given.

    _DEVICE_LOCATION_KEY = "device_location"

    def set_device_location(
        self, lat: float, lon: float, source: str = "unknown", label: Optional[str] = None
    ) -> None:
        """Persist the device's current coordinates.

        Args:
            lat (float): Latitude in degrees.
            lon (float): Longitude in degrees.
            source (str): Where the data came from. Defaults to ``'unknown'``.
            label (Optional[str]): Label text. Optional.
        """
        payload = {
            "lat": lat,
            "lon": lon,
            "source": source,
            "label": label,
            "updated_at": _utc_now(),
        }
        self.db.set_fact(self._DEVICE_LOCATION_KEY, json.dumps(payload), source=source)
        # A coarse IP-derived fix can be kilometres off, which would make a
        # location reminder fire (or arm) spuriously - so only GPS-grade
        # sources are passed on.
        if source != "ip_geolocation":
            self.events.publish("location_changed", {"lat": float(lat), "lon": float(lon), "source": str(source),
                                                     "label": label or ""})
            for listener in list(self._location_listeners):
                try:
                    listener(lat, lon, source)
                except Exception:
                    logger.exception("Location listener failed; continuing.")

    def add_location_listener(self, callback: Any) -> None:
        """Register ``callback(lat, lon, source)`` to run on each location update.

        Args:
            callback (Any): Function to call.
        """
        if callable(callback) and callback not in self._location_listeners:
            self._location_listeners.append(callback)

    def get_device_location(self) -> Optional[dict]:
        """Return the last known {"lat", "lon", "source", "label", "updated_at"}
        dict, or None if no location has ever been recorded. Never raises —
        a malformed stored value is treated as "no location" rather than
        breaking every caller of get_context().

        Returns:
            Optional[dict]: The last known {"lat", "lon", "source", "label", "updated_at"} dict.
        """
        raw = self.db.get_fact(self._DEVICE_LOCATION_KEY)
        if not raw:
            return None
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            logger.warning("get_device_location: stored value is not valid JSON; ignoring.")
            return None

    def ensure_device_location_via_ip(self, timeout: float = 3.0) -> Optional[dict]:
        """Lowest-priority location source: IP-based geolocation, used only
        when nothing more precise has been recorded yet.

        Priority, per the device-location design, is:
          1. Browser GPS   (web_ui.py POST /api/location)
          2. Telegram location share (core/telegram_bot.py)
          3. IP lookup     (this method — CLI-only sessions have no sensor)

        A no-op if a location is already stored (whatever its source — this
        deliberately never overwrites a more precise GPS/Telegram fix with a
        coarser IP-based one). Best-effort: network failures are logged and
        swallowed rather than raised, since this is a convenience fallback,
        not a required startup step.

        Args:
            timeout (float): Timeout in seconds. Defaults to ``3.0``.

        Returns:
            Optional[dict]: A dictionary with the details. None when there is nothing to give.
        """
        existing = self.get_device_location()
        if existing is not None:
            # Keep any GPS/Telegram fix. An IP fix is only coarse, so renew it
            # once it is more than 6 hours old (laptop moved networks).
            if existing.get("source") != "ip_geolocation":
                return None
            try:
                from datetime import datetime, timezone
                age = (datetime.now(timezone.utc)
                       - datetime.fromisoformat(str(existing.get("updated_at")))).total_seconds()
                if age < 6 * 3600:
                    return None
            except Exception:
                logging.getLogger(__name__).debug("ignored error in ensure_device_location_via_ip", exc_info=True)

        try:
            import requests
            resp = requests.get("http://ip-api.com/json/", timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            if data.get("status") != "success":
                logger.info("ensure_device_location_via_ip: lookup unsuccessful (%s).", data.get("message"))
                return None
            lat, lon = data.get("lat"), data.get("lon")
            if lat is None or lon is None:
                return None
            label = ", ".join(p for p in (data.get("city"), data.get("country")) if p) or None
            self.set_device_location(float(lat), float(lon), source="ip_geolocation", label=label)
            logger.info("ensure_device_location_via_ip: set fallback location from IP (%s).", label)
            return self.get_device_location()
        except Exception:
            logger.info("ensure_device_location_via_ip: lookup failed; continuing without a location.", exc_info=True)
            return None

    def get_location_label(self, timeout: float = 4.0) -> Optional[str]:
        """Short place name for the live device location (e.g. "Powai, Mumbai").

        Uses the stored label if it has one. GPS and Telegram fixes carry none,
        so it is looked up once from OpenStreetMap Nominatim (no key) and saved
        back so later calls cost nothing. Returns None if there is no location.

        Args:
            timeout (float): Timeout in seconds. Defaults to ``4.0``.

        Returns:
            Optional[str]: Short place name for the live device location (e.g. None if ``not loc``
                or ``Exception`` is caught.
        """
        loc = self.get_device_location()
        if not loc:
            return None
        if loc.get("label"):
            return str(loc["label"])
        try:
            import requests
            r = requests.get(
                "https://nominatim.openstreetmap.org/reverse",
                params={"lat": loc["lat"], "lon": loc["lon"], "format": "jsonv2", "zoom": 14},
                headers={"User-Agent": "Hestia-personal-assistant/1.0"}, timeout=timeout)
            r.raise_for_status()
            a = r.json().get("address", {}) or {}
            local = a.get("suburb") or a.get("neighbourhood") or a.get("village") or a.get("town")
            city = a.get("city") or a.get("county") or a.get("state_district") or a.get("state")
            label = ", ".join(dict.fromkeys(p for p in (local, city) if p)) or None
        except Exception:
            logger.info("get_location_label: reverse geocode failed.", exc_info=True)
            return None
        if label:
            loc["label"] = label
            self.db.set_fact(self._DEVICE_LOCATION_KEY, json.dumps(loc), source=loc.get("source", "unknown"))
        return label

    def get_stats(self) -> dict:
        """Return aggregate statistics using SQL COUNT queries.

        Returns:
            dict: A dictionary with ``total_interactions``, ``notes``, ``facts_known`` and
                ``unique_intents``.
        """
        try:
            s = self.status()
            stats = self.db.get_interaction_stats()
            return {
                "total_interactions": stats["total"],
                "notes": stats["notes"],
                "facts_known": s.get("facts", 0),
                "unique_intents": stats["unique_intents"],
            }
        except Exception:
            logger.exception("get_stats() failed.")
            return {}

    def get_recent(self, limit: int = 5) -> list[dict]:
        """Return the most recent interactions (matches legacy HestiaMemory API).

        Args:
            limit (int): Maximum number of items to return. Defaults to ``5``.

        Returns:
            list[dict]: The most recent interactions (matches legacy HestiaMemory API).
        """
        try:
            return self.db.get_recent_interactions(limit)
        except Exception:
            logger.exception("get_recent() failed.")
            return []

    def get_preference(self, key: str, default: Any = None) -> Any:
        """Shim for modules that expect a preference lookup.

        Args:
            key (str): Lookup key.
            default (Any): Value to fall back to. Optional.

        Returns:
            Any: What came out of it.
        """
        try:
            value = self.db.get_fact(key)
            return value if value is not None else default
        except Exception:
            logger.exception("get_preference() failed for key=%s", key)
            return default

    def status(self) -> dict:
        """Return live counts for facts, active goals, and summaries.

        Returns:
            dict: A dictionary with ``facts``, ``active_goals`` and ``summaries``.
        """
        try:
            stats = self.db.get_memory_stats()
            return {
                "facts": stats["facts"],
                "active_goals": stats["goals"],
                "summaries": stats["summaries"],
            }
        except Exception:
            logger.exception("status() failed.")
            return {"facts": 0, "active_goals": 0, "summaries": 0}
        
    def get_top_facts_for_context(self, limit: int = 5) -> str:
        """The facts that matter most, as text for a language model; private ones are left out.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``5``.

        Returns:
            str: The facts that matter most, as text for a language model; private ones are left
                out.
        """
        try:
            facts = [f for f in self.get_top_facts_scored(limit + 10) if self._may_use(f["key"], str(f["value"]), "")][:limit]
        except Exception:
            logger.exception("Failed to fetch top facts")
            return ""

        if not facts:
            return ""

        return "\n".join(f"- {f['key']}: {f['value']}" for f in facts)

    # ------------------------------------------------------------------
    # Importance-weighted fact ranking
    # ------------------------------------------------------------------
    # Recency alone (the old ORDER BY updated_at DESC) means a fact
    # mentioned once, six months ago, that happens to have been the last
    # one touched, outranks a fact referenced constantly. Scoring blends
    # three signals, computed here in Python (not as one large SQL
    # expression) specifically so the weights are visible, unit-testable
    # constants rather than buried in a query string.

    # Tunable weights — see _score_fact for how each is combined. Kept as
    # class attributes (not module constants) so a subclass or a future
    # per-user config override could adjust them without editing this file.
    _RECENCY_HALF_LIFE_DAYS = 14.0   # a fact's recency contribution halves every ~2 weeks
    _WEIGHT_RECENCY = 0.4
    _WEIGHT_FREQUENCY = 0.3
    _WEIGHT_IMPORTANCE = 0.2
    _WEIGHT_CONFIDENCE = 0.1

    @classmethod
    def _score_fact(cls, fact: dict, now: Optional[datetime] = None) -> float:
        """Blend recency, access frequency, explicit importance, and
        confidence into one ranking score. Every component is normalised
        to roughly [0, 1] before weighting, so the weights above are
        directly comparable to each other rather than needing to also
        absorb unit conversions.

        Args:
            fact (dict): The fact to rate.
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            float: The computed fact.
        """
        import math

        now = now or datetime.now(timezone.utc)

        updated_at = fact.get("updated_at")
        recency = 0.0
        if updated_at:
            try:
                ts = datetime.fromisoformat(str(updated_at).replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                age_days = max((now - ts).total_seconds() / 86400.0, 0.0)
                recency = 0.5 ** (age_days / cls._RECENCY_HALF_LIFE_DAYS)
            except (TypeError, ValueError):
                recency = 0.0

        access_count = int(fact.get("access_count") or 0)
        # log1p so the 1st->2nd reference matters far more than the
        # 50th->51st — frequency should distinguish "never" from
        # "sometimes" much more than it distinguishes "a lot" from "a lot
        # more". Divided by log1p(20) so ~20 references saturates near 1.0.
        frequency = min(math.log1p(access_count) / math.log1p(20), 1.0)

        importance = max(0.0, min(1.0, float(fact.get("importance") if fact.get("importance") is not None else 0.5)))
        confidence = max(0.0, min(1.0, float(fact.get("confidence") if fact.get("confidence") is not None else 1.0)))

        return (
            cls._WEIGHT_RECENCY * recency
            + cls._WEIGHT_FREQUENCY * frequency
            + cls._WEIGHT_IMPORTANCE * importance
            + cls._WEIGHT_CONFIDENCE * confidence
        )

    def get_top_facts_scored(self, limit: int = 5) -> list[dict]:
        """Facts ranked by _score_fact, highest first — the replacement for pure recency.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``5``.

        Returns:
            list[dict]: Facts ranked by _score_fact, highest first — the replacement for pure
                recency.
        """
        candidates = [f for f in self.db.get_facts_for_scoring(limit=max(limit * 10, 50)) if not _OWN_RESULT.match(str(f["key"]))]
        now = datetime.now(timezone.utc)
        scored = sorted(candidates, key=lambda f: self._score_fact(f, now), reverse=True)
        return [{"key": f["key"], "value": f["value"]} for f in scored[:limit]]

    def set_fact_importance(self, key: str, importance: float) -> bool:
        """Explicitly weight a fact's ranking. Returns False if the key doesn't exist.

        Args:
            key (str): Lookup key.
            importance (float): How important it is.

        Returns:
            bool: True for yes, False for no.
        """
        return self.db.set_fact_importance(key, importance)

    # ------------------------------------------------------------------
    # Fact expiry / decay
    # ------------------------------------------------------------------
    # Decay FLAGS a fact for review; it never deletes one automatically —
    # "not referenced in months" is a reasonable prompt to double-check a
    # fact, not proof it's wrong or unwanted. Deletion stays an explicit
    # forget()/forget_matching() call.

    _DEFAULT_STALE_MONTHS = 6

    def run_decay_check(self, months: float = _DEFAULT_STALE_MONTHS) -> list[dict]:
        """Flag facts not accessed in *months* months. Returns the newly-
        flagged facts (empty if nothing qualified or everything
        qualifying was already flagged from a previous run).

        Args:
            months (float): How many months. Defaults to ``_DEFAULT_STALE_MONTHS``.

        Returns:
            list[dict]: The newly flagged facts .
        """
        cutoff = (datetime.now(timezone.utc) - _months_delta(months)).isoformat()
        try:
            candidates = self.db.get_stale_facts(cutoff)
        except Exception:
            logger.exception("run_decay_check: could not query stale facts.")
            return []
        if not candidates:
            return []
        keys = [c["key"] for c in candidates]
        self.db.flag_stale(keys)
        logger.info("Decay check flagged %d fact(s) as stale: %s", len(keys), keys)
        return candidates

    def get_stale_facts_for_review(self, limit: int = 50) -> list[dict]:
        """Previously-flagged stale facts, for a review UI or digest.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``50``.

        Returns:
            list[dict]: The entries, each a ``dict``.
        """
        try:
            return self.db.get_flagged_stale_facts(limit)
        except Exception:
            logger.exception("get_stale_facts_for_review failed.")
            return []

    # ------------------------------------------------------------------
    # Contradiction detection
    # ------------------------------------------------------------------
    # Deliberately keyed off KEY similarity, not value-embedding
    # similarity: two facts about genuinely different, unrelated topics
    # can have similar embeddings just for being ordinary English
    # sentences, which would make embedding-similarity-based contradiction
    # detection fire constantly on unrelated pairs. A near-identical KEY
    # ("favorite_color" vs "fav_colour") with a DIFFERENT value is a much
    # stronger, lower-false-positive signal that the user is re-stating
    # the same slot differently. Compare with _find_duplicate_value below,
    # which is the mirror case: same VALUE, different key.

    _CONTRADICTION_KEY_SIMILARITY = 0.8

    def check_for_contradiction(self, key: str, value: str) -> Optional[dict]:
        """If an EXISTING fact has a similarly-named key but a different
        value, return {"key": ..., "value": ...} for it — a candidate
        contradiction to surface to the user, never to block on. None if
        nothing looks like a conflict.

        Args:
            key (str): Lookup key.
            value (str): The value to work on.

        Returns:
            Optional[dict]: A dictionary with the details. None if ``Exception`` is caught.
        """
        import difflib

        try:
            existing = self.db.get_all_facts(limit=1000)
        except Exception:
            logger.exception("check_for_contradiction: could not list facts.")
            return None

        norm_key = _normalise_key(key)
        best: Optional[dict] = None
        best_ratio = 0.0
        for fact in existing:
            other_key = fact.get("key", "")
            if other_key == key:
                continue  # same key = an update, not a contradiction
            # "sister_name" vs "user_name" are different people, not a
            # contradiction, even though the key strings look alike.
            if (key.endswith("_name") and other_key.endswith("_name")
                    and key != other_key):
                continue
            ratio = difflib.SequenceMatcher(
                None, norm_key, _normalise_key(other_key)
            ).ratio()
            if ratio >= self._CONTRADICTION_KEY_SIMILARITY and ratio > best_ratio:
                if str(fact.get("value", "")).strip().lower() != str(value).strip().lower():
                    best, best_ratio = fact, ratio

        return {"key": best["key"], "value": best["value"]} if best else None

    # ------------------------------------------------------------------
    # Semantic deduplication on ingest
    # ------------------------------------------------------------------
    # Mirror case of contradiction detection above: same VALUE (high
    # embedding similarity), different key — the user restating a fact
    # they already told Hestia, under a new label. Rather than storing a
    # near-identical second copy, the existing fact's reference count is
    # bumped and no new row/embedding is written.

    _DEDUP_VALUE_SIMILARITY = 0.92

    def _add_fact_vector(self, key: str, value: str, metadata: dict) -> None:
        """Write a fact to the vector store. The embedded text is "<key>: <value>"
        so recall by KEY works ("what is my favourite color" -> favourite_color
        = teal); the stored document stays the bare value. Stores whose add()
        has no `embed_text` parameter (older/fake stores) get the value only.

        Args:
            key (str): Lookup key.
            value (str): The value to work on.
            metadata (dict): More about the entry.
        """
        import inspect
        add = self.vector_store.add
        try:
            takes_embed_text = "embed_text" in inspect.signature(add).parameters
        except (TypeError, ValueError):
            takes_embed_text = False
        if takes_embed_text:
            add(value, metadata, doc_id=key, embed_text=f"{_readable(key)}: {value}")
        else:
            add(value, metadata, doc_id=key)

    def reindex_facts(self) -> int:
        """One-shot upgrade: re-embed existing facts with their key so recall by
        key works for facts learned before that change. Returns the number
        re-embedded (0 when the store doesn't support it).

        Returns:
            int: One-shot upgrade: re-embed existing facts with their key so recall by key works for
                facts learned before that change.
        """
        fn = getattr(self.vector_store, "reembed_facts", None)
        if not callable(fn):
            return 0
        try:
            return int(fn())
        except Exception:
            logger.exception("reindex_facts failed.")
            return 0

    # How many nearest facts to re-score value-vs-value in the check.
    _DEDUP_CANDIDATES = 10
    _GENERIC_VALUES = frozenset({"yes", "no", "true", "false", "y", "n", "on", "off", "none"})

    def _find_duplicate_value(self, key: str, value: str) -> Optional[str]:
        """Return an existing DIFFERENT key whose stored value closely matches *value*, or None.

        Args:
            key (str): Lookup key.
            value (str): The value.

        Returns:
            Optional[str]: An existing DIFFERENT key whose stored value closely matches *value*, or
                None.
        """
        if not self.vector_store:
            return None
        # Generic/boolean values ("yes", "no", ...) say nothing about identity:
        # "vegetarian: yes" and "allergic to peanuts: yes" are NOT duplicates.
        if str(value).strip().lower() in self._GENERIC_VALUES or len(str(value).strip()) <= 3:
            return None
        try:
            results = self.vector_store.search(
                value, n_results=self._DEDUP_CANDIDATES, where={"type": {"$eq": "fact"}},
            )
        except ImportError:
            # Embeddings are optional (sentence-transformers not installed): no near-duplicate check.
            logger.info("_find_duplicate_value: embeddings aren't installed; skipping the duplicate check.")
            return None
        except Exception:
            logger.exception("_find_duplicate_value: vector search failed.")
            return None
        # Facts are embedded as "<key>: <value>", so the search score above mixes
        # key and value. Re-score each candidate value-vs-value so the 0.92
        # threshold still means "these two values are near-identical".
        similarity = getattr(self.vector_store, "similarity", None)
        for r in results:
            other_key = (r.get("metadata") or {}).get("key")
            if not other_key or other_key == key:
                continue
            score = r.get("score", 0)
            if callable(similarity) and r.get("text"):
                try:
                    score = similarity(value, r["text"])
                except Exception:
                    logger.debug("_find_duplicate_value: similarity failed", exc_info=True)
            if score >= self._DEDUP_VALUE_SIMILARITY:
                return other_key
        return None

    # ------------------------------------------------------------------
    # Memory provenance
    # ------------------------------------------------------------------

    @staticmethod
    def _provenance_phrase(
        created_at: Optional[str], source: Optional[str],
        confidence: Optional[float] = None, stale: bool = False,
    ) -> str:
        """*confidence* below _LOW_CONFIDENCE and a *stale* flag are
        voiced too, so recall can say it is unsure. Both default to "say
        nothing", so older two-argument callers are unchanged.


        A short "(you told me this on Tuesday)" / "(inferred)" clause,
        or "" when there's nothing useful to say (no timestamp, or a
        malformed one — never raises trying to build this).

        Args:
            created_at (Optional[str]): When it was made.
            source (Optional[str]): Where the data came from.
            confidence (Optional[float]): How sure the answer is, from 0 to 1. Optional.
            stale (bool): Whether the fact may be out of date. Defaults to ``False``.

        Returns:
            str: The text.
        """
        parts = []
        if created_at:
            try:
                ts = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
                parts.append(f"mentioned {_relative_day(ts)}")
            except (TypeError, ValueError):
                pass
        if source and source not in ("user",):
            parts.append(source)
        try:
            conf = float(confidence) if confidence is not None else None
        except (TypeError, ValueError):
            conf = None
        if conf is not None and conf < _VERY_LOW_CONFIDENCE:
            parts.append("I'm not confident this is right")
        elif conf is not None and conf < _LOW_CONFIDENCE:
            parts.append("I'm not fully certain of this")
        if stale:
            parts.append("it may be out of date")
        return f" ({', '.join(parts)})" if parts else ""

    # ------------------------------------------------------------------
    # Dated recall
    # ------------------------------------------------------------------

    def recall_on_date(self, date_str: str) -> str:
        """A first-class dated query — "what did I say on Tuesday" —
        distinct from semantic search (remember()), which has no notion
        of "on this specific day" at all. *date_str* must already be
        normalised to YYYY-MM-DD (callers resolve free text like
        "last Tuesday" via dateparser before calling this — see
        CoreModule/MnemosyneEngine's intent handler).

        Args:
            date_str (str): The day as you said it.

        Returns:
            str: A first-class dated query — "what did I say on Tuesday" — distinct from semantic
                search (remember()), which has no notion of "on this specific day" at all.
        """
        try:
            interactions = self.db.get_interactions_on_date(date_str)
            facts = self.db.get_facts_created_on_date(date_str)
        except Exception:
            logger.exception("recall_on_date failed for date=%s", date_str)
            return ""

        return self._format_dated_recall(interactions, facts)

    # Queries ABOUT memory aren't things the user "said" on a day.
    _META_RECALL_INTENTS = frozenset({
        "recall_on_date", "get_memory_stats", "export_memory", "review_stale_facts",
        "set_fact_importance", "recall", "remember", "get_history",
    })

    def _format_dated_recall(self, interactions: list[dict], facts: list[dict]) -> str:
        """Write what was talked about on a day.

        Args:
            interactions (list[dict]): The exchanges.
            facts (list[dict]): The facts to use.

        Returns:
            str: The formatted dated recall.
        """
        interactions = [i for i in interactions if i.get("intent") not in self._META_RECALL_INTENTS]
        if not interactions and not facts:
            return ""
        lines: list[str] = []
        for f in facts:
            lines.append(f"You told me your {_readable(f['key'])} is {f['value']}.")
        if interactions:
            topics = ", ".join(i["query"][:60] for i in interactions[:5] if i.get("query"))
            if topics:
                lines.append(f"You also talked about: {topics}.")
        return " ".join(lines)

    def recall_between(self, start, end) -> str:
        """Dated recall over an inclusive LOCAL date range; "" when nothing was recorded.

        Args:
            start: Start of the range.
            end: End of the range.

        Returns:
            str: Dated recall over an inclusive LOCAL date range; "" when nothing was recorded.
        """
        from .dates import local_day_bounds_utc

        lo, hi = local_day_bounds_utc(start, end)
        try:
            interactions = self.db.get_interactions_between(lo, hi)
            facts = self.db.get_facts_created_between(lo, hi)
        except Exception:
            logger.exception("recall_between failed for %s..%s", start, end)
            return ""
        return self._format_dated_recall(interactions, facts)

    # ------------------------------------------------------------------
    # Bulk forget
    # ------------------------------------------------------------------

    def find_matching_facts(self, pattern: str) -> list[str]:
        """Fact keys containing *pattern* as a substring — candidates for bulk forget.

        Args:
            pattern (str): A part of the name to look for.

        Returns:
            list[str]: Fact keys containing *pattern* as a substring — candidates for bulk forget.
        """
        try:
            return self.db.search_fact_keys(pattern)
        except Exception:
            logger.exception("find_matching_facts failed for pattern=%s", pattern)
            return []

    def forget_matching(self, keys: list[str]) -> list[str]:
        """Forget every fact in *keys* (SQL row + vector store entry each).
        Returns the keys actually removed. Reuses forget() per-key rather
        than a bulk SQL statement so each deletion gets the same vector-
        store cleanup and error isolation forget() already has — one bad
        vector-store delete must not abort the rest of the batch.

        Args:
            keys (list[str]): The names of the details to try, in this order.

        Returns:
            list[str]: The keys actually removed.
        """
        removed = []
        for key in keys:
            try:
                self.forget(key)
                removed.append(key)
            except Exception:
                logger.exception("forget_matching: failed to forget key=%s", key)
        return removed

    # ------------------------------------------------------------------
    # Memory export
    # ------------------------------------------------------------------

    def export_memory(self, fmt: str = "json") -> str:
        """Full facts/goals/summaries dump (no row cap). Reachable via the export_memory intent, /api/mnemosyne/export and scripts/export_memory.py.

        Args:
            fmt (str): The kind of file. Defaults to ``'json'``.

        Returns:
            str: Full facts/goals/summaries dump (no row cap).
        """
        from .export import build_export
        return build_export(self.db, fmt)

    def export_memory_to_file(self, fmt: str = "json", directory: Optional[str] = None) -> dict:
        """Write a timestamped export; returns {path, format, facts, summaries, goals}.

        Args:
            fmt (str): The kind of file. Defaults to ``'json'``.
            directory (Optional[str]): Directory to work in. Optional.

        Returns:
            dict: A timestamped export.
        """
        from pathlib import Path
        from .export import write_export
        target = directory or str(Path(self.config.db_path).parent / "exports")
        return write_export(self.db, target, fmt)

    # ------------------------------------------------------------------
    # Memory dashboard
    # ------------------------------------------------------------------

    def get_memory_dashboard(self) -> dict:
        """Facts/goals/summaries/interaction counts, stale-fact count, DB
        size on disk, and embedding count — everything `get_memory_stats`
        already had, plus the size/cost signals that method didn't cover.

        Returns:
            dict: A dictionary with the details.
        """
        try:
            stats = self.db.get_memory_stats()
        except Exception:
            logger.exception("get_memory_dashboard: stats query failed.")
            stats = {}

        try:
            db_size = self.db.get_db_size_bytes()
        except Exception:
            db_size = 0

        embedding_count = None
        if self.vector_store is not None:
            try:
                embedding_count = self.vector_store.collection.count()
            except Exception:
                logger.exception("get_memory_dashboard: embedding count failed.")

        return {**stats, "db_size_bytes": db_size, "embedding_count": embedding_count}

    # ------------------------------------------------------------------
    # Weekly/monthly digest
    # ------------------------------------------------------------------
    # Distinct from Summariser (count-based: every N raw interactions):
    # this is a TIME-based rollup over already-generated summaries — the
    # "what happened this week" digest, not "summarise these 20 messages".
    # Called by core/heartbeat.py on a 7-day / 30-day rolling gap, the
    # same pattern as the #6/#30 heartbeat jobs.

    _DIGEST_TOPICS = ("weekly_digest", "monthly_digest")
    _DIGEST_GAP_DAYS = {"weekly": 7, "monthly": 30}

    def digest_due(self, period: str, now: Optional[datetime] = None) -> bool:
        """Is a *period* digest owed? Persisted (newest ``<period>_digest`` row) so
        the cadence survives restarts. With no digest yet, one is owed once the
        oldest summary is a full period old.

        Args:
            period (str): Is a *period* digest owed?
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            bool: True for yes, False for no.
        """
        gap = timedelta(days=self._DIGEST_GAP_DAYS[period])
        now = now or datetime.now(timezone.utc)

        def parse(ts: Optional[str]) -> Optional[datetime]:
            """Read a saved time.

            Args:
                ts (Optional[str]): The time.

            Returns:
                Optional[datetime]: The parsed value.
            """
            if not ts:
                return None
            try:
                d = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
            except ValueError:
                return None
            return d if d.tzinfo else d.replace(tzinfo=timezone.utc)

        try:
            last = parse(self.db.get_latest_summary_time(f"{period}_digest"))
            if last is not None:
                return now - last >= gap
            oldest = parse(self.db.get_oldest_summary_time())
        except Exception:
            logger.exception("digest_due(%s) failed.", period)
            return False
        return oldest is not None and now - oldest >= gap

    def generate_periodic_digest(self, period: str = "weekly") -> Optional[str]:
        """Roll up recent summaries into one higher-level digest via the LLM
        and store it (topic="weekly_digest"/"monthly_digest") so it shows
        up in recall/remember() like any other summary. Returns the
        digest text, or None if there was nothing to summarise or
        generation failed — logged either way, never raised.

        Args:
            period (str): ``week`` or ``month``. Defaults to ``'weekly'``.

        Returns:
            Optional[str]: The generated periodic digest.
        """
        days = 7 if period == "weekly" else 30
        # Time-based: summaries from the last *days* days, never earlier digests.
        since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
        try:
            recent = self.db.get_summaries_since(since, exclude_topics=self._DIGEST_TOPICS)[-60:]
        except Exception:
            logger.exception("generate_periodic_digest: could not fetch summaries.")
            return None
        if not recent:
            logger.info("generate_periodic_digest(%s): nothing to summarise.", period)
            return None

        joined = "\n".join(
            f"- ({s.get('topic', 'General')}) {s.get('content', '')}" for s in recent
        )
        prompt = (
            f"Here are the last {len(recent)} conversation summaries. Write one "
            f"{period} digest paragraph (4-6 sentences) covering the recurring "
            f"themes and anything notable. Return only the paragraph, no preamble."
            f"\n\n{joined}"
        )
        try:
            digest = self.hestia_llm.generate(prompt).strip()
        except Exception:
            logger.exception("generate_periodic_digest: LLM call failed.")
            return None
        if not digest:
            return None

        now = _utc_now()
        self.add_summary(
            period_start=now, period_end=now, content=digest,
            topic=f"{period}_digest", interaction_count=len(recent),
        )
        # Opt-in write-back: a new note in the vault's Hestia folder.
        self.write_obsidian_note(
            f"{period.title()} digest {datetime.now():%Y-%m-%d}", digest,
            tags=[f"{period}-digest"],
        )
        return digest

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_result(result: dict) -> str:
        """Convert a vector-store search result into a readable sentence.

        Args:
            result (dict): Result to inspect.

        Returns:
            str: The formatted result.
        """
        meta: dict = result.get("metadata", {})
        text: str = result.get("text", "").strip()

        if not text:
            return ""

        kind = meta.get("type")
        provenance = MnemosyneEngine._provenance_phrase(
            meta.get("created_at"), meta.get("source"), meta.get("confidence"),
        )

        if kind == "fact":
            key = meta.get("key", "")
            label = _readable(key) if key else "detail"
            return f"Your {label} is {text}.{provenance}"

        if kind == "note":
            title = meta.get("title") or "an Obsidian note"
            return f"From your note {title}: {text}"

        if kind == "summary":
            topic = meta.get("topic", "")
            prefix = (
                f"Regarding {topic}: "
                if topic and topic.lower() != "general"
                else ""
            )
            return f"{prefix}{text}{provenance}"

        via = meta.get("via")
        why = f" (this came up through {via})" if via else ""
        if kind == "talk":
            first = text.split("\n", 1)[0].removeprefix("You: ").strip()
            return f"You once asked: \"{first[:160]}\"{why}."
        if kind == "doc":
            return f"Your library has {text.split(': ', 1)[-1][:120]}{why}."
        if kind == "photo":
            return f"A photo shows {text[:160]}{why}."

        return text