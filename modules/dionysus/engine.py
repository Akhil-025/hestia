"""Dionysus, who looks after films, music, outings and fun.

He recommends something that fits your taste, plans evenings, keeps lists and remembers what you
didn't like.
"""

# modules/dionysus/engine.py

from core.answers import OK, UNAVAILABLE, UNKNOWN, answer, inside_data
import json
import logging
import os
import time
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote_plus

import requests

from core.llm_shape import fit, shape_of
from core.ollama_client import generate
from core.free_apis import (
    FreeAPIError,
    audiodb_artist_lookup as _fa_audiodb_artist,
    audiodb_top_tracks as _fa_audiodb_top_tracks,
    meal_suggestion as _fa_meal_suggestion,
    cocktail_suggestion as _fa_cocktail_suggestion,
    trivia_question as _fa_trivia_question,
)
from core import food_safety
from core.skills import listed
from modules.base import BaseModule
from .db import DionysusDB
from . import group as group_mod

log = logging.getLogger(__name__)

_DB_PATH = str(Path(__file__).parent.parent.parent / "data" / "dionysus" / "dionysus.db")

OMDB_KEY          = os.getenv("OMDB_API_KEY", "")

# A dismissal stops counting after this many days, so a title can
# come back after a long gap. 0 / None = dismissals never expire.
_DEFAULT_DISMISS_EXPIRE_DAYS = 180.0

# Used when the user doesn't say when. Chronos parses the phrase.
_DEFAULT_RECHARGE_SCHEDULE = "every Sunday at 4pm"
_DEFAULT_RECHARGE_DURATION = "2 hours"

# Rough per-person ranges (rupees) for words like "cheap" or
# "fine dining". These are ballpark figures, not live prices; edit freely.
_BUDGET_TIERS = {
    "cheap":   (0, 500),
    "mid":     (500, 1500),
    "premium": (1500, None),
}
_TIER_WORDS = {
    "cheap": "cheap", "budget": "cheap", "inexpensive": "cheap",
    "affordable": "cheap", "low": "cheap",
    "mid": "mid", "moderate": "mid", "mid-range": "mid", "midrange": "mid",
    "premium": "premium", "expensive": "premium", "luxury": "premium",
    "splurge": "premium", "fine": "premium", "upscale": "premium",
}

# ── Prompts ───────────────────────────────────────────────────────────────────

_MOVIE_PROMPT = """You are Dionysus, an entertainment expert.
Recommend 3 movies for someone who wants: {mood_genre}
Avoid these already seen/dismissed: {dismissed}
{taste}
Respond with ONLY valid JSON:
{{
  "recommendations": [
    {{"title": "Movie Title", "year": "2021", "reason": "one sentence why"}}
  ]
}}
JSON only."""

_MUSIC_PROMPT = """You are Dionysus, a music expert.
Recommend 5 songs or artists for this mood: {mood}
Avoid these already recommended: {dismissed}
{taste}
Respond with ONLY valid JSON:
{{
  "recommendations": [
    {{"artist": "Artist Name", "track": "Track or Album", "reason": "one sentence why"}}
  ]
}}
JSON only."""

_OUTING_PROMPT = """You are Dionysus, a Mumbai lifestyle expert.
The user wants to plan an outing: {topic}
Available places found nearby:
{places}
{budget_rule}
Build a structured itinerary with morning, afternoon, and evening slots.
For each slot give "cost_per_person": a rough estimate in rupees as a plain
number (0 if free). These are estimates, not quoted prices.
Respond with ONLY valid JSON:
{{
  "title": "outing title",
  "slots": [
    {{
      "time": "Morning 10am",
      "place": "place name",
      "activity": "what to do there",
      "duration": "2 hours",
      "cost_per_person": 400,
      "travel_to_next": "15 min by auto"
    }}
  ],
  "tips": ["tip 1", "tip 2"]
}}
JSON only."""



def _normalise_recommendations(value, intent: str) -> list:
    """Local models sometimes return the recommendations as one string, a list of strings or null instead of a
    list of objects; the formatters then crashed with AttributeError / TypeError. Always a list of dicts here:
    'Inception (2010)' becomes {"title": "Inception", "year": "2010"}, 'Nujabes - Aruarian Dance' becomes
    {"artist": "Nujabes", "track": "Aruarian Dance"}.

    Args:
        value: The value to work on.
        intent (str): Intent name.

    Returns:
        list: The cleaned recommendations.
    """
    if value is None or value == "":
        return []
    if isinstance(value, dict):
        value = [value]
    elif isinstance(value, str):
        value = [p for p in re.split(r"\n+|;\s*", value) if p.strip()]
    elif not isinstance(value, (list, tuple)):
        return []
    music = "music" in intent
    out = []
    for item in value:
        if isinstance(item, dict):
            out.append(item)
            continue
        if item is None:
            continue
        text = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", str(item)).strip()
        if not text:
            continue
        if music:
            artist, _, track = text.partition(" - ")
            out.append({"artist": artist.strip(), "track": track.strip(), "reason": ""})
        else:
            m = re.match(r"^(.*?)\s*\((\d{4})\)\s*$", text)
            out.append({"title": m.group(1) if m else text, "year": m.group(2) if m else "", "reason": ""})
    return out


def _not_found(text: str) -> str:
    """Say that nothing was found, or that nobody could be asked.

    Args:
        text (str): What to say when the search itself worked.

    Returns:
        str: The reply.
    """
    from core.online import offline
    return "I can't reach the internet right now, so I couldn't search. Try again when you're online." if offline() else text


_MUMBAI = frozenset("bandra|powai|andheri|juhu|worli|dadar|colaba|kurla|goregaon|malad|borivali|kandivali|lower parel|parel|khar|santacruz|vile parle|versova|chembur|ghatkopar|mulund|vikhroli|fort|churchgate|byculla|sion|matunga|mahim|bkc|jogeshwari|dahisar|wadala".split("|"))


class DionysusEngine(BaseModule):
    """Dionysus engine."""
    SKILLS = "modules.dionysus.skills"
    name = "dionysus"
    QUERIES = {"activity_options": "query_activity_options"}
    _INTENTS = {
        # Your own lists: watch, read, play, listen
        "list_add", "show_list", "finish_item",
        "recommend_movie",
        "find_restaurant",
        "recommend_music",
        "plan_outing",
        "dismiss_recommendation",
        "mark_seen",
        "recommend_recipe",
        "find_events",
        "surprise_me",
        "schedule_recharge",
        "more_like_this",
        "less_like_this",
        "set_outing_preferences",
        "plan_group_outing",
        "clear_group_outing",
        # What fits right now: free time, fun budget, sleep and mood (modules/dionysus/fit.py).
        "what_fits",
    }

    def __init__(self, ollama_cfg: dict = None, browser_agent=None, memory=None, llm=None,
                 mood_aware: bool = True,
                 dismiss_expire_days: Optional[float] = _DEFAULT_DISMISS_EXPIRE_DAYS):
        """Initialise the ``DionysusEngine``.

        Args:
            ollama_cfg (dict): Ollama settings (``model``, ``host``, ``port``). Optional.
            browser_agent: Controls a browser without a window. Optional.
            memory: Unused; kept so older callers still work. Saved places and preferences come from
                Mnemosyne through the Query Port. Optional.
            llm: Language-model client. Optional.
            mood_aware (bool): Whether your mood influences suggestions. Defaults to ``True``.
            dismiss_expire_days (Optional[float]): The dismiss expire days. Defaults to
                ``_DEFAULT_DISMISS_EXPIRE_DAYS``.
        """
        self.devices: Any = None                                  # the device hub, set by main
        self.room: Any = None                                     # the party room while it is open (arcade.Room)
        self._ollama  = ollama_cfg or {}
        # ``dionysus.dismiss_expire_days``; 0 or None = never expire.
        self._expire_days = float(dismiss_expire_days) if dismiss_expire_days else None
        # Opt-out via ``dionysus.mood_aware: false``.
        self._mood_aware = bool(mood_aware)
        self._browser = browser_agent
        self._llm_instance = llm  # HestiaLLM | None — preferred path
        os.makedirs(os.path.dirname(_DB_PATH), exist_ok=True)
        self.db = DionysusDB(_DB_PATH)

    # The Oracle raises cross-domain risks; a burnout risk gets one recharge proposal (never a booking).
    EVENT_SUBSCRIPTIONS = {"risk.raised": "on_risk_raised"}

    def on_risk_raised(self, envelope: dict) -> None:
        """Propose a recharge break when the Oracle raises a burnout risk.

        The proposal is a plan that waits for the user; Chronos books the time
        only after they say yes. At most one proposal per week.

        Args:
            envelope (dict): The ``risk.raised`` event.
        """
        p = envelope.get("payload") or {}
        if p.get("kind") != "burnout" or p.get("level") not in ("watch", "elevated"):
            return
        week = time.strftime("%G-W%V")
        if getattr(self, "_recharge_proposed_week", None) == week:
            return
        task = "take a recharge break (1 hour): switch off work and do something just for you"
        plan_id = self.actions.propose("A recharge break, because strain signals are up", [
            {"intent": "set_reminder", "args": {"raw_query": f"remind me to {task} this saturday at 4pm", "task": task},
             "label": "book a recharge break on Saturday at 4 pm"}])
        if plan_id:
            self._recharge_proposed_week = week

    def attach_apollo(self, apollo) -> None:
        """Kept so older wiring still runs; it does nothing.

        A logged mood now comes from Apollo's ``recent_mood`` query, so Dionysus
        keeps no reference to Apollo.

        Args:
            apollo: Ignored.
        """

    def attach_chronos(self, chronos) -> None:
        """Kept so older wiring still runs; it does nothing.

        Recharge routines are booked by Chronos through a plan step
        (``set_reminder``), so Dionysus keeps no reference to Chronos.

        Args:
            chronos: Ignored.
        """

    # -- the party room, for its page (core/party_web.py) ------------------------------------------------------------

    def open_room(self) -> Any:
        """Open the party room, unless it is open.

        Returns:
            Any: The party room.
        """
        from modules.dionysus.arcade import Room
        if self.room is None or self.room.over:
            self.room = Room()
        return self.room

    def begin_game(self, key: str, about: str = "") -> str:
        """Start a game in the room.

        Args:
            key (str): Which.
            about (str): The subject, the artist or the kind. Defaults to ``''``.

        Returns:
            str: Its title.
        """
        from modules.dionysus.night_skills import begin
        return begin(self, key, about)

    def show_party(self) -> int:
        """Put the big screen on the TV.

        Returns:
            int: On how many TVs.

        Raises:
            ValueError: When none is on.
        """
        at = str(getattr(self.devices, "address", "") or "")
        n = int(self.devices.show(f"{at}/party/screen", kind="link", title="Party", seconds=3600)) if self.devices is not None and at else 0
        if not n:
            raise ValueError("No TV with Hestia's page is on. Open /tv on it first, or open /party/screen on any big screen")
        return n

    def _dismissed(self, type_: str) -> list[str]:
        """The titles you didn't want, as long as that still counts.

        Args:
            type_ (str): Which kind it is.

        Returns:
            list[str]: The titles you didn't want, as long as that still counts.
        """
        return self.db.dismissed_titles(type_, expire_days=self._expire_days)

    def _mood_hint(self, entities: dict, kind: str):
        """Recent logged mood to use when the request itself gave none.

        Returns None (use the request as-is) if mood-awareness is off,
        Apollo isn't attached, the user said a mood/genre, the query names
        something specific, or no mood was logged in the last 48 hours.
        Otherwise ``{"mood", "prompt", "header", "low_trend"}``.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            kind (str): Kind of item.

        Returns:
            A dictionary with ``mood``, ``prompt``, ``low_trend`` and ``header``. None when there is
                nothing to give.
        """
        if not self._mood_aware:
            return None
        if entities.get("mood") or entities.get("genre"):
            return None
        if not _is_generic_request(entities.get("raw_query")):
            return None
        ctx = self.queries.ask("apollo", "recent_mood", {}, default=None)
        if not ctx or not ctx.get("mood"):
            return None
        mood = ctx["mood"]
        if ctx.get("low_trend"):
            prompt = (
                f"gentle, comforting and warm, for someone who has felt low "
                f"lately (most recently: {mood}); avoid forced cheerfulness "
                f"and avoid anything bleak"
            )
            note = " Your recent moods have been low, so I've leaned toward comforting picks."
        else:
            prompt = f"suited to someone who is feeling {mood}"
            note = ""
        return {
            "mood": mood, "prompt": prompt, "low_trend": bool(ctx.get("low_trend")),
            "header": f"{kind} based on your logged mood: {mood}.{note}",
        }

    def can_handle(self, intent: str) -> bool:
        """Return whether this module handles *intent*.

        Args:
            intent (str): Intent name.

        Returns:
            bool: True if this module handles *intent*, otherwise False.
        """
        return intent in self._INTENTS

    def query_activity_options(self, params: dict) -> dict:
        """Things on your open lists and what kind of activity fits now.

        Args:
            params (dict): What to ask about.

        Returns:
            dict: A state, the time and the values.
        """
        from .fit import gather, suggest_kind
        try:
            saved = self.db.list_open()
            suits = suggest_kind(gather(self.queries.ask))
        except Exception:
            return answer(UNAVAILABLE, "Your lists can't be read")
        options = [{"title": r.get("title"), "kind": r.get("kind"), "duration_minutes": None, "cost": None} for r in saved[:8]]
        return answer(options=options, suits_now=suits, duration_and_cost="not recorded")

    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Send a request to the method that answers it.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if intent == "recommend_movie":
            return self._recommend_movie(entities)
        if intent == "find_restaurant":
            return self._find_restaurant(entities)
        if intent == "recommend_music":
            return self._recommend_music(entities)
        if intent == "plan_outing":
            return self._plan_outing(entities)
        if intent == "dismiss_recommendation":
            return self._dismiss_recommendation(entities)
        if intent == "mark_seen":
            return self._mark_seen(entities)
        if intent == "recommend_recipe":
            return self._recommend_recipe(entities)
        if intent == "find_events":
            return self._find_events(entities)
        if intent == "what_fits":
            return self._what_fits(entities)
        if intent == "surprise_me":
            return self._surprise_me(entities)
        if intent == "schedule_recharge":
            return self._schedule_recharge(entities)
        if intent == "more_like_this":
            return self._give_feedback(entities, +1)
        if intent == "less_like_this":
            return self._give_feedback(entities, -1)
        if intent == "set_outing_preferences":
            return self._set_outing_preferences(entities)
        if intent == "plan_group_outing":
            return self._plan_group_outing(entities)
        if intent == "clear_group_outing":
            return self._clear_group_outing(entities)
        if intent == "list_add":
            return self._list_add(entities)
        if intent == "show_list":
            return self._show_list(entities)
        if intent == "finish_item":
            return self._finish_item(entities)
        return {"response": "Unknown Dionysus intent.", "data": {}, "confidence": 0.0}

    # ── my lists (watch / read / play / listen) ──────────────────────────────
    # Recommendations come and go; these are the things the user has decided they want to get to. Finishing one with
    # a rating also feeds the same like/dislike signal "more like this" uses, so recommendations learn from it.

    def _list_add(self, entities: dict) -> dict:
        """Answer requests such as "add dune to my watchlist".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        title = _clean_title(entities.get("title") or entities.get("name"))
        raw = str(entities.get("raw_query") or "")
        kind = _list_kind(entities.get("list") or entities.get("type"), raw)
        if not title:
            return {"response": f"What should I add to your {_LIST_NAMES[kind]}?", "data": {}, "confidence": 0.5}
        note = str(entities.get("note") or "").strip()[:200]
        if self.db.list_add(kind, title, note) is None:
            return {"response": f"'{title}' is already on your {_LIST_NAMES[kind]}.", "data": {"kind": kind},
                    "confidence": 0.8}
        n = len(self.db.list_open(kind))
        return {"response": f"Added '{title}' to your {_LIST_NAMES[kind]} ({n} on it now).",
                "data": {"kind": kind, "title": title}, "confidence": 0.95}

    def _show_list(self, entities: dict) -> dict:
        """Answer requests such as "what's on my watchlist".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw = str(entities.get("raw_query") or "").lower()
        kind = _list_kind(entities.get("list") or entities.get("type"), raw, default=None)
        if entities.get("finished") or re.search(r"\b(finished|watched|read|played|done|completed)\b.*\b(this|last) "
                                                    r"(year|month)\b|\bwhat have i (watched|read|played|finished)\b", raw):
            return self._show_finished(kind, raw)
        items = self.db.list_open(kind)
        label = _LIST_NAMES[kind] if kind else "lists"
        if not items:
            return {"response": f"Your {label} {'is' if kind else 'are'} empty. Say \"add Dune to my watchlist\" to "
                                f"start one.", "data": {"items": []}, "confidence": 0.85}
        if entities.get("pick") or re.search(r"\b(pick|choose|suggest|what should i)\b", raw):
            # The one that has waited longest: the list is a queue, and an old entry is the one most at risk of
            # never happening. Short items first when the user says they don't have long.
            pool = items
            if re.search(r"\b(short|quick|not much time|tired)\b", raw):
                noted = [i for i in items if re.search(r"\bshort|\bquick|\b\d{2}\s*min", i["note"], re.I)]
                pool = noted or items
            pick = pool[0]
            waited = _days_since(pick["added_at"])
            wait_txt = "You added it today." if waited == 0 else \
                f"It's been waiting {waited} day{'s' if waited != 1 else ''}."
            return {"response": f"How about '{pick['title']}' from your {_LIST_NAMES[pick['kind']]}? {wait_txt}"
                                + (f" Your note: {pick['note']}." if pick["note"] else ""),
                    "data": {"pick": pick}, "confidence": 0.9}
        lines = []
        for k in ([kind] if kind else list(_LIST_NAMES)):
            these = [i for i in items if i["kind"] == k]
            if these:
                shown = ", ".join(i["title"] for i in these[:10]) + (f" and {len(these) - 10} more" if len(these) > 10 else "")
                lines.append(f"{_LIST_NAMES[k].capitalize()} ({len(these)}): {shown}.")
        return {"response": " ".join(lines), "data": {"items": items}, "confidence": 0.95}

    def _show_finished(self, kind: Optional[str], raw: str) -> dict:
        """Say what you finished this month or year.

        Args:
            kind (Optional[str]): Kind of item.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        today = date.today()
        since = (today.replace(day=1) if "month" in raw else today.replace(month=1, day=1)).isoformat()
        rows = self.db.list_finished(kind, since)
        span = "this month" if "month" in raw else "this year"
        if not rows:
            return {"response": f"Nothing finished from your lists {span} yet.", "data": {"items": []}, "confidence": 0.85}
        rated = [r for r in rows if r["rating"] is not None]
        best = max(rated, key=lambda r: r["rating"]) if rated else None
        text = f"{len(rows)} finished {span}: " + ", ".join(
            r["title"] + (f" ({_stars(r['rating'])})" if r["rating"] is not None else "") for r in rows[:12]) + "."
        if best and len(rated) > 1:
            text += f" Top rated: {best['title']}."
        return {"response": text, "data": {"items": rows}, "confidence": 0.95}

    def _finish_item(self, entities: dict) -> dict:
        """Answer requests such as "i finished dune, 4 stars".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        title = _clean_title(entities.get("title") or entities.get("name"))
        raw = str(entities.get("raw_query") or "")
        kind = _list_kind(entities.get("list") or entities.get("type"), raw, default=None)
        if not title:
            return {"response": "What did you finish?", "data": {}, "confidence": 0.5}
        rating = _parse_rating(entities.get("rating"), raw)
        item = self.db.list_find(title, kind)
        if item is None:
            # Finished something that was never on a list: still worth remembering (and learning from).
            kind = kind or "watch"
            item_id = self.db.list_add(kind, title)
            item = {"id": item_id, "title": title, "kind": kind}
        self.db.list_finish(item["id"], rating)
        rec_type = _LIST_REC_TYPE[item["kind"]]
        self.db.log(rec_type, item["title"], "finished from my list", rating)
        self.db.mark_seen(item["title"], rec_type)              # never recommended again
        taste = ""
        if rating is not None and rating >= 4:
            self.db.set_feedback(item["title"], 1, rec_type)
            taste = " I'll lean toward things like it."
        elif rating is not None and rating <= 2:
            self.db.set_feedback(item["title"], -1, rec_type)
            taste = " I'll steer away from things like it."
        self.events.publish("item_finished", {"kind": item["kind"], "title": item["title"], "rating": rating})
        left = len(self.db.list_open(item["kind"]))
        stars = f" ({_stars(rating)})" if rating is not None else ""
        return {"response": f"Marked '{item['title']}' as finished{stars}.{taste} "
                            f"{left} left on your {_LIST_NAMES[item['kind']]}.",
                "data": {"title": item["title"], "kind": item["kind"], "rating": rating}, "confidence": 0.95}

    def get_context(self) -> dict:
        """Share nothing with other modules in advance; they ask when they need something.

        Returns:
            dict: What other modules may know; empty when there is nothing.
        """
        return {}

    # ── dismiss_recommendation / mark_seen ──────────────────────────────────────
    # DionysusDB has always supported dismiss()/mark_seen()/seen_titles() —
    # used to keep repeat recommendations out of _recommend_movie's and
    # _recommend_music's prompts — but nothing ever called them, so users
    # had no way to say "not that one" or "already watched it".

    def _dismiss_recommendation(self, entities: dict) -> dict:
        """Answer requests such as "don't suggest Inception again".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        title = str(entities.get("title") or "").strip()
        if not title:
            said = re.fullmatch(r"\s*(?:please )?(?:(?:don'?t|do not|never|stop) (?:suggest(?:ing)?|recommend(?:ing)?|show(?:ing)?)(?: me)?|dismiss|no more)\s+(?P<t>.+?)(?:\s+(?:again|any ?more|ever again|to me))*\s*[.!]*",
                                str(entities.get("raw_query") or ""), re.I)
            title = (said["t"] if said else str(entities.get("raw_query") or "")).strip()
            title = "" if title.lower() in ("that", "it", "this", "that one") else title
        if not title:
            return {
                "response": "Which recommendation should I leave out? For example: don't suggest Inception again.",
                "data": {},
                "confidence": 0.5,
            }
        self.db.dismiss(title)
        return {
            "response": f"Got it, I won't suggest '{title}' again.",
            "data": {"title": title},
            "confidence": 0.9,
        }

    def _mark_seen(self, entities: dict) -> dict:
        """Answer requests such as "I already watched The Matrix".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        title = (entities.get("title") or entities.get("raw_query", "")).strip()
        if not title:
            return {
                "response": "Which movie should I mark as watched?",
                "data": {},
                "confidence": 0.5,
            }
        type_ = entities.get("type", "movie")
        updated = self.db.mark_seen(title, type_=type_)
        if not updated:
            return {
                "response": f"I don't have '{title}' in your recommendation history.",
                "data": {"title": title},
                "confidence": 0.4,
            }
        return {
            "response": f"Marked '{title}' as watched — I won't recommend it again.",
            "data": {"title": title},
            "confidence": 0.9,
        }

    # ── helpers ───────────────────────────────────────────────────────────────

    def _ollama_call(self, prompt: str) -> str:
        """Ask the language model for suggestions as JSON.

        Args:
            prompt (str): Prompt sent to the language model.

        Returns:
            str: The finished text.
        """
        self._shape = shape_of(prompt)
        if self._llm_instance is not None:
            return self._llm_instance.generate(prompt, fmt="json")
        return generate(
            prompt,
            model=self._ollama.get("model", "mistral"),
            host=self._ollama.get("host", "127.0.0.1"),
            port=self._ollama.get("port", 11434),
            fmt="json",
        )

    def _ollama_text(self, prompt: str) -> str:
        """Ask the language model for plain text.

        Args:
            prompt (str): Prompt sent to the language model.

        Returns:
            str: The finished text.
        """
        if self._llm_instance is not None:
            return self._llm_instance.generate(prompt)
        return generate(
            prompt,
            model=self._ollama.get("model", "mistral"),
            host=self._ollama.get("host", "127.0.0.1"),
            port=self._ollama.get("port", 11434),
        )

    def _parse(self, raw: str, intent: str) -> Optional[dict]:
        """Read what the language model wrote; None when it isn't usable.

        Args:
            raw (str): What the language model wrote.
            intent (str): Intent name.

        Returns:
            Optional[dict]: The parsed value.
        """
        try:
            parsed = json.loads(raw)
        except Exception:
            log.warning("Dionysus: failed to parse JSON for %s", intent)
            return None
        if not isinstance(parsed, dict):
            log.warning("Dionysus: expected a JSON object for %s, got %s", intent, type(parsed).__name__)
            return None
        parsed = fit(parsed, getattr(self, "_shape", {}))
        if "recommendations" in parsed:
            parsed["recommendations"] = _normalise_recommendations(parsed["recommendations"], intent)
        return parsed

    # ── recommend_movie ───────────────────────────────────────────────────────

    def _recommend_movie(self, entities: dict, surprise: bool = False) -> dict:
        """Answer requests such as "recommend a movie for tonight".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            surprise (bool): Whether to choose something outside your usual taste. Defaults to
                ``False``.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        mood_genre = (
            entities.get("mood")
            or entities.get("genre")
            or entities.get("raw_query", "something good")
        )
        hint = None if surprise else self._mood_hint(entities, "Movies")
        if hint:
            mood_genre = hint["prompt"]
        if surprise:
            mood_genre = "something different from my usual taste"
        # Exclude both explicitly dismissed titles and ones the user has
        # already marked as watched — previously only `dismissed_titles`
        # was consulted here, so a movie logged via mark_seen() could still
        # be recommended again.
        dismissed = self._dismissed("movie")
        seen = self.db.seen_titles("movie")
        # "More like this" titles are things the user already knows; "less like
        # this" ones are never wanted. Neither should be recommended back.
        taste_titles = (self.db.feedback_titles("movie", 1)
                        + self.db.feedback_titles("movie", -1))
        exclude = sorted(set(dismissed) | set(seen) | set(taste_titles))

        raw    = self._ollama_call(
            _MOVIE_PROMPT.format(
                mood_genre=mood_genre,
                dismissed=", ".join(exclude) or "none",
                taste=self._taste_block("movie", surprise),
            )
        )
        result = self._parse(raw, "recommend_movie")

        if not result:
            return {"response": "I had trouble finding movies.", "data": {}, "confidence": 0.3}

        recs   = result.get("recommendations", [])
        if surprise:
            lines = ["Surprise movies, outside your usual taste\n"]
        else:
            _g = str(mood_genre or "").strip()
            _generic = (not _g) or _g.lower() in {"something good", "not specified"} \
                or _g.lower() == str(entities.get("raw_query") or "").strip().lower()
            lines = [hint["header"] + "\n"] if hint else [
                "Movie picks\n" if _generic else f"Movies for '{_g}'\n"]
        enriched = []

        for rec in recs:
            title  = rec.get("title", "")
            year   = rec.get("year", "")
            reason = rec.get("reason", "")

            # OMDB live data
            omdb = self._fetch_omdb(title, year)
            rating   = omdb.get("imdbRating", "N/A") if omdb else "N/A"
            runtime  = omdb.get("Runtime", "")       if omdb else ""
            rating_note = self._rating_note(omdb) if omdb else ""

            lines.append(f"  {title} ({year})  ★ {rating}")
            if runtime:
                lines.append(f"    {runtime}")
            lines.append(f"    {reason}")
            if rating_note:
                lines.append(f"    {rating_note}")
            lines.append("")

            self.db.log("movie", title, reason,
                        float(rating) if rating != "N/A" else None)
            enriched.append({**rec, "imdb_rating": rating, "runtime": runtime})

        return {
            "response": "\n".join(lines).strip(),
            "data": {"recommendations": enriched},
            "confidence": 0.9,
        }

    def _fetch_omdb(self, title: str, year: str) -> Optional[dict]:
        """Look up a film in OMDb, if a key is set.

        Args:
            title (str): Title text.
            year (str): The year.

        Returns:
            Optional[dict]: A film in OMDb. None if ``not OMDB_KEY`` or ``Exception`` is caught.
        """
        if not OMDB_KEY:
            return None
        try:
            params = {"t": title, "apikey": OMDB_KEY}
            if year:
                params["y"] = year
            r = requests.get("https://www.omdbapi.com/", params=params, timeout=8)
            r.raise_for_status()
            data = r.json()
            return data if data.get("Response") == "True" else None
        except Exception as e:
            log.warning("OMDB fetch failed for %s: %s", title, e)
            return None

    @staticmethod
    def _rating_note(omdb: dict) -> str:
        """OMDB free tier doesn't give streaming — note availability from ratings.

        Args:
            omdb (dict): What the film service knows.

        Returns:
            str: OMDB free tier doesn't give streaming — note availability from ratings.
        """
        rated = omdb.get("Rated", "")
        genre = omdb.get("Genre", "")
        if rated or genre:
            return f"Rated {rated} | {genre}"
        return ""

    # ── find_restaurant ───────────────────────────────────────────────────────

    def _resolve_area(self, area: str) -> str:
        """Turn "", "near me", "nearby" into the user's live location label.

        Args:
            area (str): The place as you said it.

        Returns:
            str: The finished text.
        """
        area = (area or "").strip()
        if area and area.lower() not in _HERE_WORDS:
            return area
        label = self.queries.ask("mnemosyne", "location_label", {}, default=None)
        if label:
            return label
        pref = self.queries.ask("mnemosyne", "preference", {"key": "location"}, default="")
        return pref or "Mumbai"

    def _find_restaurant(self, entities: dict) -> dict:
        """Answer requests such as "suggest a restaurant near me".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        cuisine = entities.get("cuisine", "")
        _given  = (entities.get("area") or entities.get("location") or "").strip()
        area    = self._resolve_area(_given)
        _named  = bool(_given) and _given.lower() not in _HERE_WORDS
        budget  = entities.get("budget", "")

        # Nothing to search for ("I am hungry" was routed here with no
        # entities): ask, rather than searching for "best  restaurants".
        if not (cuisine or budget or entities.get("area")
                or entities.get("location") or entities.get("dish")):
            return {
                "response": "Sure — what are you in the mood for (cuisine or "
                            "dish), and roughly where?",
                "data": {"needs_clarification": True},
                "confidence": 0.6,
            }

        query = f"best {cuisine} restaurants in {area}" + (" Mumbai" if _named and "mumbai" not in area.lower() else "")
        query = query.replace("  ", " ")
        if budget:
            query += f" {budget} budget"

        if not self._browser:
            return {
                "response": "Browser agent not available for restaurant search.",
                "data": {},
                "confidence": 0.0,
            }

        raw_results = self._browser.search_web(query)

        if not raw_results or raw_results.startswith("No results"):
            return {
                "response": _not_found(f"Couldn't find restaurants for {cuisine} in {area}."),
                "data": {},
                "confidence": 0.3,
            }

        # log and format
        self.db.log("restaurant", query, raw_results)

        # Respect a budget. Search results are just titles, so we
        # never invent prices: we flag results that state a price over budget
        # and explain what the budget words usually mean.
        budget_info = _parse_budget(budget)
        lines = [f"Restaurants — {cuisine or 'any'} in {area}\n"]
        estimates = []
        for i, name in enumerate(raw_results.split(" | ")[:5], 1):
            flag = ""
            if budget_info and budget_info["amount"] is not None:
                price = _price_in_text(name)
                if price is not None and price > budget_info["amount"]:
                    flag = "  (price shown is over your budget)"
            # A per-result estimate, only from what the title
            # itself says (a price band like ₹₹, or a word like "fine dining").
            # A plain amount in the title is already visible, so it is not
            # repeated; a title that says nothing gets no estimate at all.
            est = _restaurant_estimate(name)
            estimates.append(est)
            extra = ""
            if est:
                extra = f"  [{_estimate_text(est)}"
                verdict = _estimate_verdict(est, budget_info)
                if verdict:
                    extra += f"; {verdict}"
                extra += "]"
            lines.append(f"  {i}. {name.strip()}{flag}{extra}")
        note = _budget_note(budget_info)
        if note:
            lines.extend(["", note])
        if any(estimates):
            lines.extend(["", "Bracketed figures are rough bands read from the listing "
                              "text, not quoted prices."])

        return {
            "response": "\n".join(lines).strip(),
            "data": {"query": query, "results": raw_results,
                     "budget": budget_info, "estimates": estimates},
            "confidence": 0.85,
        }

    # ── recommend_music ───────────────────────────────────────────────────────

    def _recommend_music(self, entities: dict, surprise: bool = False) -> dict:
        """Answer requests such as "recommend some music for studying".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            surprise (bool): Whether to choose something outside your usual taste. Defaults to
                ``False``.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        mood      = entities.get("mood") or entities.get("raw_query", "good vibes")
        hint      = None if surprise else self._mood_hint(entities, "Music")
        if hint:
            mood = hint["prompt"]
        if surprise:
            mood = "something different from my usual taste"
        dismissed = sorted(
            set(self._dismissed("music"))
            | set(self.db.feedback_titles("music", 1))
            | set(self.db.feedback_titles("music", -1))
        )

        # Ollama recommendations
        raw    = self._ollama_call(
            _MUSIC_PROMPT.format(
                mood=mood,
                dismissed=", ".join(dismissed) or "none",
                taste=self._taste_block("music", surprise),
            )
        )
        result = self._parse(raw, "recommend_music")

        if not result:
            return {"response": "I had trouble finding music.", "data": {}, "confidence": 0.3}

        recs  = result.get("recommendations", [])
        if surprise:
            lines = ["Surprise music, outside your usual taste\n"]
        else:
            lines = [hint["header"] + "\n"] if hint else [f"Music for '{mood}'\n"]
        enriched = []

        for rec in recs:
            artist = rec.get("artist", "")
            track  = rec.get("track", "")
            reason = rec.get("reason", "")

            # Deezer needs no key: a link, how popular the song is, and 30 seconds to try it. When it doesn't know the song,
            # TheAudioDB may still know what kind of music the artist makes.
            song = self._find_song(artist, track)
            popularity = song.get("popularity") if song else None
            listen = "https://music.youtube.com/search?q=" + quote_plus(f"{artist} {track}") if artist or track else ""

            audiodb_genre = None
            if not song:
                try:
                    artist_info = _fa_audiodb_artist(artist)
                except FreeAPIError:
                    artist_info = None
                if artist_info:
                    audiodb_genre = artist_info.get("genre")

            lines.append(f"  {artist} — {track}")
            lines.append(f"    {reason}")
            if popularity is not None:
                lines.append(f"    Popularity on Deezer: {popularity}/100")
            elif audiodb_genre:
                lines.append(f"    Genre (TheAudioDB): {audiodb_genre}")
            if song:
                lines.append(f"    30 seconds: {song['link']}")
            if listen:
                lines.append(f"    In full: {listen}")
            lines.append("")

            self.db.log("music", f"{artist} — {track}", reason)
            enriched.append({
                **rec,
                "link": song["link"] if song else "",
                "listen": listen,
                "popularity": popularity,
                "preview_url": song["preview"] if song else None,
                "audiodb_genre": audiodb_genre,
            })

        return {
            "response": "\n".join(lines).strip(),
            "data": {"recommendations": enriched},
            "confidence": 0.9,
        }

    def _find_song(self, artist: str, track: str) -> Optional[dict]:
        """A song at Deezer, which needs no key.

        Args:
            artist (str): The artist's name.
            track (str): The name of the song.

        Returns:
            Optional[dict]: ``link``, ``preview`` and ``popularity`` from 0 to 100; None when it isn't there.
        """
        from modules.dionysus.api_skills import find_song
        try:
            return find_song(artist, track)
        except (ValueError, KeyError, TypeError) as e:
            log.info("Deezer has nothing for %s — %s: %s", artist, track, e)
            return None

    # ── plan_outing ───────────────────────────────────────────────────────────

    def _plan_outing(self, entities: dict) -> dict:
        """Answer requests such as "help me plan an outing this weekend".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        topic = (
            entities.get("topic")
            or entities.get("time")
            or entities.get("raw_query", "a day out in Mumbai")
        )

        # Use the user's saved location preference, if any, to narrow the search.
        loc = self.queries.ask("mnemosyne", "preference", {"key": "location"}, default="")
        near = loc or ("" if re.search(r"\b(?:in|near|around|at) [A-Za-z]{3,}", str(topic)) else "Mumbai")
        if near:
            topic = f"{topic} near {near}"

        if not self._browser:
            return {
                "response": "Browser agent not available for outing planning.",
                "data": {},
                "confidence": 0.0,
            }

        # search for real places via Hephaestus
        place_types = ["restaurants", "parks", "attractions", "cafes"]
        place_results = []
        for ptype in place_types:
            result = self._browser.search_web(f"best {ptype} {topic}")
            if result and not result.startswith("No results"):
                place_results.append(f"{ptype.upper()}: {result}")

        places_block = "\n".join(place_results) or "No places found"

        # A stated budget steers the plan, and the total is
        # added up in code from the per-slot estimates (not taken on trust).
        # Without one, what's left in your fun budgets this month (from Pluto) stands in.
        from .fit import budget_cap, describe, gather
        fit = gather(self.queries.ask)
        if entities.get("budget") in (None, "") and budget_cap(fit) is not None:
            entities = dict(entities, budget=str(int(budget_cap(fit))))
        budget_info = _parse_budget(entities.get("budget"))
        budget_rule = ""
        limits = [p for p in describe(fit) if not p.startswith("mood")]
        fit_rule = ("\nRight now: " + "; ".join(limits) + ". Fit the plan to that.\n") if limits else ""
        if budget_info and budget_info["amount"] is not None:
            budget_rule = (
                f"\nThe user's budget is about \u20b9{budget_info['amount']:,.0f} per "
                f"person for the whole outing, so choose places and activities "
                f"that fit within it.\n"
            )
        elif budget_info and budget_info["tier"]:
            lo, hi = _BUDGET_TIERS[budget_info["tier"]]
            budget_rule = (
                f"\nThe user wants {budget_info['tier']} options "
                f"({_range_text(lo, hi)} per person overall).\n"
            )

        # Ollama builds the itinerary
        raw    = self._ollama_call(
            _OUTING_PROMPT.format(topic=topic, places=places_block,
                                  budget_rule=budget_rule + fit_rule)
        )
        result = self._parse(raw, "plan_outing")

        if not result:
            return {
                "response": "I had trouble planning the outing.",
                "data": {},
                "confidence": 0.3,
            }

        # A small model sometimes writes sentences where the plan should have parts.
        slots = result.get("slots")
        slots = [slots] if isinstance(slots, (str, dict)) else slots if isinstance(slots, list) else []
        result["slots"] = [s if isinstance(s, dict) else {"activity": str(s)} for s in slots if s]
        tips = result.get("tips")
        result["tips"] = [str(t) for t in tips if t] if isinstance(tips, list) else [str(tips)] if tips else []

        # Sprinkle in a couple of free, keyless extras so the plan feels
        # less generic: a food idea (TheMealDB) and, roughly half the
        # time, a trivia icebreaker (Open Trivia DB). Both are
        # best-effort — an outing plan must never fail because a bonus
        # API call did.
        extra_tips: list[str] = []
        try:
            meal, _ = self._safe_meal()
            if meal:
                extra_tips.append(f"Food idea: {meal.get('name')} ({meal.get('area', 'various')} cuisine)")
        except FreeAPIError:
            log.debug("plan_outing: meal suggestion unavailable.", exc_info=True)
        try:
            trivia = _fa_trivia_question()
            if trivia:
                extra_tips.append(f"Icebreaker: {trivia.get('question')}")
        except FreeAPIError:
            log.debug("plan_outing: trivia question unavailable.", exc_info=True)

        if extra_tips:
            result.setdefault("tips", [])
            result["tips"].extend(extra_tips)

        total = _outing_total(result)
        if total is not None:
            result["estimated_cost_per_person"] = total
            limit = budget_info["amount"] if budget_info else None
            if limit is None and budget_info and budget_info["tier"]:
                limit = _BUDGET_TIERS[budget_info["tier"]][1]
            if limit is not None:
                result["budget_per_person"] = limit
                if total > limit:
                    result["over_budget_by"] = total - limit

        response = self._format_outing(result)
        self.db.log("outing", result.get("title") or topic, response)

        return {
            "response": response,
            "data": result,
            "confidence": 0.9,
        }

    def _safe_meal(self, cuisine: Optional[str] = None) -> tuple[Optional[dict], set]:
        """A dish without anything you're allergic to in its name.

        Args:
            cuisine (Optional[str]): Such as ``"Indian"``. Optional.

        Returns:
            tuple[Optional[dict], set]: The dish, or None if none turned up, and what was avoided.
        """
        avoid = food_safety.yours(self.queries)
        for _ in range(8 if avoid else 1):
            pick = _fa_meal_suggestion(cuisine)
            if not pick or not food_safety.contains(f"{pick.get('name')} {pick.get('category') or ''}", avoid):
                return pick, avoid
        return None, avoid

    def _recommend_recipe(self, entities: dict) -> dict:
        """Suggest a meal or cocktail via TheMealDB / TheCocktailDB (both
        free, community test key "1" — fine for hobby/personal-scale
        use). New intent: `recommend_recipe`.

        Say, for example: "suggest a meal for dinner" or "give me an Indian meal idea".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        cuisine = (entities.get("cuisine") or entities.get("area") or "").strip() or None
        want_cocktail = (entities.get("category") or "").strip().lower() == "drink"

        try:
            if want_cocktail:
                pick = _fa_cocktail_suggestion()
                if not pick:
                    return {"response": "Couldn't find a cocktail suggestion right now.", "data": {}, "confidence": 0.3}
                response = f"Try: {pick['name']} (served in a {pick.get('glass', 'glass')})"
                data = {"type": "cocktail", **pick}
            else:
                pick, avoided = self._safe_meal(cuisine)
                if not pick:
                    return {"response": "Couldn't find a meal suggestion right now.", "data": {}, "confidence": 0.3}
                response = f"Try cooking: {pick['name']}"
                if pick.get("area"):
                    response += f" ({pick['area']} cuisine)"
                if avoided:
                    response += f". You're allergic to {listed(sorted(avoided))}: I left out dishes named after that, but check the ingredients of this one"
                data = {"type": "meal", **pick}
        except FreeAPIError:
            log.exception("_recommend_recipe: upstream recipe API failed.")
            return {"response": "Recipe service is unavailable right now — try again shortly.", "data": {}, "confidence": 0.2}

        self.db.log("recipe", pick.get("name", ""), response)
        return {"response": response, "data": data, "confidence": 0.85}

    # ── find_events ────────────────────────────────────────────

    def _find_events(self, entities: dict) -> dict:
        """Events in the user's city via web search (BookMyShow / Insider style
        listings). Results are search hits, not verified listings, and the reply
        says so. Each hit is logged as type "event" so it can be dismissed,
        marked seen, or given more/less-like-this feedback like anything else.

        Say, for example: "any live music events this weekend" or "what's happening in Bandra on
        Saturday".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if not self._browser:
            return {
                "response": "Browser agent not available for event search.",
                "data": {},
                "confidence": 0.0,
            }

        area = (entities.get("area") or entities.get("location") or "").strip()
        said = re.search(r"\bin (?!the\b|this\b|next\b|my\b)([a-z][a-z .]{2,30}?)(?: (?:this|next|on|tonight|today|tomorrow)\b.*)?[?.! ]*$", str(entities.get("raw_query") or ""), re.I)
        area = area or (said[1].strip().title() if said else "")
        area = self._resolve_area(area)
        when = (entities.get("date") or entities.get("time") or "").strip()
        category = (entities.get("category") or entities.get("genre")
                    or entities.get("topic") or "").strip()

        parts = [category, "events in", area]
        if area.lower() in _MUMBAI:                                            # the name of a quarter alone finds other cities' events
            parts.append("Mumbai")
        if when:
            parts.append(when)
        base = " ".join(p for p in parts if p)

        hidden = {t.strip().lower() for t in self._dismissed("event")}
        hidden |= {t.strip().lower() for t in self.db.seen_titles("event")}

        found: list[str] = []
        for query in (base, f"{base} BookMyShow Insider"):
            try:
                raw = self._browser.search_web(query)
            except Exception:
                log.warning("The search for events failed.", exc_info=True)
                return {"response": "I can't search the web right now, so I can't look for events.", "data": {"query": base, "events": []}, "confidence": 0.3}
            if not raw or str(raw).startswith("No results"):
                continue
            for item in str(raw).split(" | "):
                item = item.strip()[:200]
                if (item and item.lower() not in hidden
                        and item.lower() not in {f.lower() for f in found}):
                    found.append(item)

        if not found:
            return {
                "response": _not_found(f"Couldn't find new events for {category or 'anything'} in {area}."),
                "data": {"query": base, "events": []},
                "confidence": 0.3,
            }

        found = found[:5]
        for title in found:
            self.db.log("event", title, base)

        header = f"Events — {category or 'anything'} in {area}"
        if when:
            header += f" ({when})"
        lines = [header, ""]
        for i, title in enumerate(found, 1):
            lines.append(f"  {i}. {title}")
        lines += ["", "These are search results, not confirmed listings. Check each "
                      "page for dates, prices and availability."]
        return {
            "response": "\n".join(lines).strip(),
            "data": {"query": base, "events": found},
            "confidence": 0.8,
        }

    # ── surprise_me ────────────────────────────────────────────

    # ---- group outings ----

    @staticmethod
    def _group_name(entities: dict) -> str:
        """The group that a request means; "friends" without a name.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            str: The group that a request means; "friends" without a name.
        """
        return (str(entities.get("group") or "friends").strip() or "friends")[:40]

    def _set_outing_preferences(self, entities: dict) -> dict:
        """Remember what one person said: availability, likes, dislikes, budget.

        Say, for example: "Asha is free sat evening and sunday afternoon, she likes thai".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        grp = self._group_name(entities)
        person = str(entities.get("person") or entities.get("name") or "me").strip()[:40]
        if not person:
            person = "me"
        fields: dict = {}
        if entities.get("availability"):
            fields["availability"] = str(entities["availability"])[:group_mod.MAX_TEXT]
        for key in ("likes", "dislikes"):
            if entities.get(key):
                fields[key] = ", ".join(group_mod.parse_list(entities[key]))
        if entities.get("budget") not in (None, ""):
            info = _parse_budget(entities["budget"])
            amount = (info or {}).get("amount")
            if not amount:
                return {"response": "I couldn't read that budget. Try e.g. 'budget 800'.",
                        "data": {}, "confidence": 0.4}
            fields["budget"] = float(amount)
        if not fields:
            return {"response": f"What should I note for {person}? Their free times, likes, dislikes or budget.",
                    "data": {}, "confidence": 0.5}
        if (self.db.count_group_people(grp) >= group_mod.MAX_PEOPLE
                and not any(r["person"].lower() == person.lower() for r in self.db.get_group(grp))):
            return {"response": f"A group can hold {group_mod.MAX_PEOPLE} people at most.",
                    "data": {}, "confidence": 0.5}
        self.db.upsert_person(grp, person, fields)
        note = ""
        if "availability" in fields and not group_mod.parse_availability(fields["availability"]):
            note = " I couldn't read those times though; try e.g. 'sat evening, sun afternoon'."
        return {"response": f"Noted for {person} in '{grp}': {', '.join(sorted(fields))}.{note}",
                "data": {"group": grp, "person": person, "saved": sorted(fields)}, "confidence": 0.9}

    def _plan_group_outing(self, entities: dict) -> dict:
        """Answer requests such as "when is everyone free".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        grp = self._group_name(entities)
        rows = self.db.get_group(grp)
        if not rows:
            return {"response": f"I have nobody in '{grp}' yet. Tell me what a friend said, e.g. "
                                "'Asha is free sat evening and likes thai'.", "data": {}, "confidence": 0.5}
        people = {r["person"]: {"slots": group_mod.parse_availability(r["availability"]),
                                "likes": group_mod.parse_list(r["likes"]),
                                "dislikes": group_mod.parse_list(r["dislikes"]),
                                "budget": r["budget"]} for r in rows}
        result = group_mod.overlap(people)
        return {"response": group_mod.render_plan(grp, people, result),
                "data": {"group": grp, "everyone_free": [group_mod.format_slot(s) for s in result["everyone"]],
                         "unreadable": result["unreadable"], "likes": result["likes"],
                         "avoid": result["avoid"], "budget_cap": result["budget_cap"]},
                "confidence": 0.85 if result["known"] else 0.5}

    def _clear_group_outing(self, entities: dict) -> dict:
        """Forget a group's plan, or one person in it.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        grp = self._group_name(entities)
        person = str(entities.get("person") or "").strip()
        if person:
            ok = self.db.delete_person(grp, person)
            return {"response": f"Removed {person} from '{grp}'." if ok else f"{person} isn't in '{grp}'.",
                    "data": {}, "confidence": 0.9}
        n = self.db.delete_group(grp)
        return {"response": f"Cleared '{grp}' ({n} {'person' if n == 1 else 'people'})." if n
                else f"'{grp}' was already empty.", "data": {}, "confidence": 0.9}

    def _what_fits(self, entities: dict) -> dict:
        """What kind of thing fits right now, from your free time, fun budget, sleep and mood.

        Say, for example: "what can I do tonight that fits my day".

        Args:
            entities (dict): Unused.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from .fit import describe, gather, suggest_kind
        c = gather(self.queries.ask)
        kind = suggest_kind(c)
        idea = {"rest": "a quiet evening: an easy film or music, and an early night",
                "at_home": "something at home: a film from your list, a new recipe, or a game",
                "short_outing": "a short outing close by: a café, a walk, or a small event",
                "outing": "a proper outing: say \"plan an outing\" and I'll make a plan"}[kind]
        bits = describe(c)
        lead = ("Given " + "; ".join(bits) + ", ") if bits else "I don't know much about your day, so "
        return {"response": f"{lead}this would fit: {idea}.", "data": {"constraints": c, "suggest": kind},
                "confidence": 0.85 if bits else 0.6}

    def _surprise_me(self, entities: dict) -> dict:
        """Movies (default) or music picked on purpose from outside the user's
        recent taste, to counter recommendation staleness.

        Say, for example: "surprise me with a movie" or "surprise me with some music I wouldn't
        normally listen to".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Movies (default) or music picked on purpose from outside the user's recent taste,
                to counter recommendation staleness.
        """
        text = " ".join(
            str(entities.get(k) or "") for k in ("type", "category", "topic", "raw_query")
        ).lower()
        wants_music = bool(re.search(r"\b(music|songs?|tracks?|artists?|albums?|listen)\b", text))
        if wants_music:
            result = self._recommend_music(entities, surprise=True)
        else:
            result = self._recommend_movie(entities, surprise=True)
        result.setdefault("data", {})["surprise"] = True
        return result

    def _taste_block(self, type_: str, surprise: bool = False) -> str:
        """Extra prompt lines built from the user's own feedback and,
        for "surprise me", a request to step outside their recent picks.

        Args:
            type_ (str): Which kind it is.
            surprise (bool): Whether to choose something outside your usual taste. Defaults to
                ``False``.

        Returns:
            str: Extra prompt lines built from the user's own feedback and, for "surprise me", a
                request to step outside their recent picks.
        """
        liked = self.db.feedback_titles(type_, 1)
        disliked = self.db.feedback_titles(type_, -1)
        parts: list[str] = []
        if surprise:
            recent = self.db.recent_titles(type_, 10)
            line = ("SURPRISE REQUEST: deliberately choose outside the user's usual "
                    "taste. ")
            if recent:
                line += f"Their recent picks were: {', '.join(recent)}. "
            line += ("Pick a different genre, era or country from those, but still "
                     "something a curious person would enjoy.")
            parts.append(line)
        elif liked:
            parts.append(f"The user liked these (lean toward similar): {', '.join(liked)}.")
        if disliked:
            parts.append(f"The user did not like these (avoid similar): {', '.join(disliked)}.")
        return ("\n".join(parts) + "\n") if parts else ""

    # ── more_like_this / less_like_this ────────────────────────

    def _give_feedback(self, entities: dict, value: int) -> dict:
        """Answer requests such as "less like this".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            value (int): The value to work on.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        title = str(entities.get("title") or "").strip()
        type_ = _norm_type(entities.get("type") or entities.get("category"))
        if title.lower() in _DEICTIC:
            title = ""

        known = True
        if not title:
            row = self.db.latest(type_)
            if row is None:
                return {
                    "response": "Which recommendation do you mean?",
                    "data": {},
                    "confidence": 0.5,
                }
            title, type_ = row["title"], row["type"]
            self.db.set_feedback(title, value, type_)
        else:
            hit = self.db.set_feedback(title, value, type_)
            if hit:
                title, type_ = hit["title"], hit["type"]
            else:
                # Not something we recommended, but the opinion is still worth
                # keeping, so remember it as a taste signal.
                known = False
                type_ = type_ or "movie"
                self.db.log(type_, title, "")
                self.db.set_feedback(title, value, type_)

        data = {"title": title, "type": type_, "feedback": value, "known": known}
        steers = type_ in ("movie", "music")

        if value > 0:
            if not steers:
                return {
                    "response": (f"Noted, you liked '{title}'. I use this to shape "
                                 f"movie and music picks."),
                    "data": data,
                    "confidence": 0.85,
                }
            seed = {"mood": f"similar in feel to {title}", "raw_query": f"more like {title}"}
            result = (self._recommend_movie(seed) if type_ == "movie"
                      else self._recommend_music(seed))
            result["response"] = f"Noted, more like '{title}'.\n\n" + result["response"]
            result.setdefault("data", {}).update(data)
            return result

        # less like this: also dismiss, so it works for every type (and expires
        # with other dismissals if the user has that turned on).
        self.db.dismiss(title)
        tail = " and I'll steer away from similar picks" if steers else ""
        return {
            "response": f"Got it, less like '{title}'. I won't suggest it again{tail}.",
            "data": data,
            "confidence": 0.9,
        }

    # ── schedule_recharge ──────────────────────────────────────

    def _schedule_recharge(self, entities: dict) -> dict:
        """A repeating "recharge" downtime block, created as a Chronos reminder.

        Say, for example: "schedule a weekend recharge, every Saturday at 5pm for 2 hours".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw = str(entities.get("raw_query") or "")
        schedule = str(entities.get("schedule") or "").strip()
        if not schedule:
            m = re.search(r"\bevery\s+[^,.;]+", raw, re.I)
            if m:
                schedule = re.split(r"\s+for\s+\d", m.group(0), maxsplit=1)[0].strip()
        if not schedule and re.search(r"\bweekends?\b", raw, re.I):
            schedule = "every weekend at 4pm"
        if not schedule:
            schedule = _DEFAULT_RECHARGE_SCHEDULE

        duration = str(entities.get("duration") or "").strip()
        if not duration:
            m = re.search(r"\bfor\s+(\d+(?:\.\d+)?)\s*(hours?|hrs?|minutes?|mins?)\b", raw, re.I)
            duration = f"{m.group(1)} {m.group(2)}" if m else _DEFAULT_RECHARGE_DURATION

        for routine in self.db.list_routines():
            if routine["schedule"].strip().lower() == schedule.lower():
                return {
                    "response": f"You already have a recharge routine {schedule}.",
                    "data": {"schedule": schedule, "duplicate": True},
                    "confidence": 0.85,
                }

        task = f"take your recharge break ({duration}): switch off work and do something just for you"
        # Dionysus proposes the downtime; Chronos owns the time and books it (a plan step).
        res = self.actions.request("set_reminder", {"raw_query": f"remind me to {task} {schedule}", "task": task},
                                   label=f"book a recharge break {schedule}")
        if res is None:
            return {
                "response": "I couldn't set the recharge reminder: Chronos isn't available right now.",
                "data": {},
                "confidence": 0.2,
            }
        if res.get("proposed"):
            return {"response": res["response"], "data": {"plan_id": res["proposed"]}, "confidence": 0.6}

        data = (res or {}).get("data") or {}
        if not data.get("recurring"):
            # Chronos asked a question or refused; pass that on as it is.
            return {
                "response": (res or {}).get("response", "I couldn't set that up."),
                "data": data,
                "confidence": float((res or {}).get("confidence") or 0.3),
            }

        self.db.add_routine(task, schedule, data.get("id"))
        return {
            "response": (f"Recharge routine set: {duration} of downtime, {schedule}. "
                         f"{res.get('response', '')} To drop it, say 'cancel reminder recharge'.").strip(),
            "data": {**data, "schedule": schedule, "duration": duration},
            "confidence": 0.9,
        }

    @staticmethod
    def _format_outing(result: dict) -> str:
        """Write the plan for an outing as text.

        Args:
            result (dict): Result to inspect.

        Returns:
            str: The formatted outing.
        """
        lines = [f"Outing Plan: {result.get('title') or 'a day out'}", ""]

        for slot in result.get("slots", []):
            if slot.get("time"):
                lines.append(f"[{slot['time']}]")
            lines += [f"  {label}: {slot[key]}" for key, label in (("place", "Place    "), ("activity", "Activity "), ("duration", "Duration ")) if slot.get(key)]
            cost = _to_rupees(slot.get("cost_per_person"))
            if cost is not None:
                lines.append("  Cost     : " + ("free" if cost == 0 else f"~\u20b9{cost:,.0f} per person"))
            travel = slot.get("travel_to_next", "")
            if travel:
                lines.append(f"  Travel   : {travel}")
            lines.append("")

        total = result.get("estimated_cost_per_person")
        if total is not None:
            lines.append(f"Estimated total: ~\u20b9{total:,.0f} per person "
                         f"(a rough estimate, not live prices)")
            over = result.get("over_budget_by")
            if over:
                lines.append(f"That is about \u20b9{over:,.0f} over your budget of "
                             f"\u20b9{result.get('budget_per_person', 0):,.0f}. "
                             f"Ask me for a cheaper plan if you like.")
            lines.append("")

        tips = result.get("tips", [])
        if tips:
            lines.append("TIPS")
            for tip in tips:
                lines.append(f"  • {tip}")

        return "\n".join(lines).strip()


_GENERIC_WORDS = frozenset(
    """recommend suggest me a an some the movie movies film films song songs
    music tune tunes track tracks watch watching listen listening play
    something anything good nice great new tonight today now please what
    should i can you could give find want need like to for of on any
    something's whats what's""".split()
)


def _is_generic_request(raw_query) -> bool:
    """True when the query names nothing specific (no genre, title, artist or
    mood word), so a logged mood is a fair thing to go on.

    Args:
        raw_query: Your own words.

    Returns:
        bool: True if the query names nothing specific (no genre, title, artist or mood word), so a
            logged mood is a fair thing to go on, otherwise False.
    """
    tokens = [t for t in re.findall(r"[a-z']+", str(raw_query or "").lower())]
    return all(t in _GENERIC_WORDS for t in tokens)


# ── helpers (budget), feedback targets, events ─────────

_HERE_WORDS = frozenset({"near me", "nearby", "here", "around me", "around here", "close by"})

_DEICTIC = frozenset({
    "that", "this", "it", "them", "those", "these", "that one", "this one",
    "the last one", "last one", "the last", "the last recommendation",
})

_TYPE_WORDS = {
    "movie": "movie", "movies": "movie", "film": "movie", "films": "movie",
    "music": "music", "song": "music", "songs": "music", "track": "music",
    "artist": "music", "album": "music",
    "restaurant": "restaurant", "food": "restaurant", "place": "restaurant",
    "outing": "outing", "plan": "outing",
    "recipe": "recipe", "meal": "recipe", "cocktail": "recipe", "drink": "recipe",
    "event": "event", "events": "event",
}


_LIST_NAMES = {"watch": "watchlist", "read": "reading list", "play": "games list", "listen": "listening list"}
_LIST_REC_TYPE = {"watch": "movie", "read": "book", "play": "game", "listen": "music"}
_LIST_WORDS = [
    ("read", r"\b(read|reading|book|books|novel|novels)\b"),
    ("play", r"\b(play|playing|game|games|gaming)\b"),
    ("listen", r"\b(listen|listening|album|albums|podcast|podcasts)\b"),
    ("watch", r"\b(watch|watchlist|watching|movie|movies|film|films|show|shows|series|anime)\b"),
]


def _list_kind(value, raw: str = "", default: Optional[str] = "watch") -> Optional[str]:
    """watch / read / play / listen from an entity or the user's words.

    Args:
        value: The value to work on.
        raw (str): Your own words. Defaults to ``''``.
        default (Optional[str]): Value to fall back to. Defaults to ``'watch'``.

    Returns:
        Optional[str]: The text.
    """
    for text in (str(value or ""), str(raw or "")):
        for kind, rx in _LIST_WORDS:
            if re.search(rx, text, re.I):
                return kind
    return default


def _clean_title(value) -> str:
    """Tidy a title.

    Args:
        value: The value to work on.

    Returns:
        str: The cleaned title.
    """
    if isinstance(value, (list, tuple)):
        value = ", ".join(str(v) for v in value)
    title = " ".join(str(value or "").split()).strip(" \"'.")
    return title[:150]


def _scale(v: float, out_of: float = 5.0) -> Optional[float]:
    """A rating on a 1-5 scale, to the nearest half star.

    Args:
        v (float): The value.
        out_of (float): The highest possible rating. Defaults to ``5.0``.

    Returns:
        Optional[float]: A rating on a 1-5 scale, to the nearest half star. None if ``not 0 < v <=
            5``.
    """
    if out_of == 10 or (out_of == 5 and 5 < v <= 10):
        v = v / 2
    if not 0 < v <= 5:
        return None
    return round(v * 2) / 2


def _parse_rating(value, raw: str = "") -> Optional[float]:
    """A 1-5 rating from the rating entity ("4", "8/10") or the user's words ("4 stars", "8 out of 10", "loved it").
    A bare number in the sentence is not a rating ("finished season 2"); it needs stars or a scale.

    Args:
        value: The value to work on.
        raw (str): The rating as you said it. Defaults to ``''``.

    Returns:
        Optional[float]: The parsed rating.
    """
    texts = [str(value)] if value not in (None, "") else []
    texts.append(str(raw or ""))
    for i, text in enumerate(texts):
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:/|out of)\s*(5|10)\b", text)
        if m:
            return _scale(float(m.group(1)), float(m.group(2)))
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:stars?|\u2b50|\u2605)", text, re.I)
        if m:
            return _scale(float(m.group(1)))
        if i == 0 and value not in (None, "") and re.fullmatch(r"\s*\d+(?:\.\d+)?\s*", text):
            return _scale(float(text))
    low = str(raw or "").lower()
    if re.search(r"\b(loved|amazing|brilliant|fantastic|masterpiece)\b", low):
        return 5.0
    if re.search(r"\b(hated|awful|terrible|boring|waste of time)\b", low):
        return 1.0
    return None


def _stars(rating: Optional[float]) -> str:
    """Write a rating.

    Args:
        rating (Optional[float]): Your rating.

    Returns:
        str: A rating.
    """
    if rating is None:
        return ""
    return f"{rating:g}/5"


def _days_since(ts) -> int:
    """The days since a moment.

    Args:
        ts: The time.

    Returns:
        int: The days since a moment.
    """
    try:
        d = datetime.fromisoformat(str(ts).replace("Z", "")[:19])
        return max(0, (datetime.now() - d).days)
    except ValueError:
        return 0


def _norm_type(value) -> Optional[str]:
    """Read what kind of thing is meant: film, book, game or music.

    Args:
        value: The value to work on.

    Returns:
        Optional[str]: What kind of thing is meant.
    """
    return _TYPE_WORDS.get(str(value or "").strip().lower())


_NUM_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(k\b|thousand|lakhs?|lacs?)?", re.I)
_MULT = {"k": 1_000, "thousand": 1_000, "lakh": 100_000, "lakhs": 100_000,
         "lac": 100_000, "lacs": 100_000}


def _number(match) -> float:
    """Read an amount such as "2k".

    Args:
        match: What was found in the request.

    Returns:
        float: An amount such as "2k".
    """
    n = float(match.group(1).replace(",", ""))
    return n * _MULT.get((match.group(2) or "").lower(), 1)


def _to_rupees(value) -> Optional[float]:
    """A rupee amount from whatever the model wrote ("400", "₹300-500", "free").
    Ranges use the upper end so estimates err on the high side.

    Args:
        value: The value to work on.

    Returns:
        Optional[float]: A rupee amount from whatever the model wrote ("400", "₹300-500", "free").
            None if ``value is None or isinstance(value, bool)``.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value >= 0 else None
    text = str(value).strip().lower()
    if re.search(r"\bfree\b", text):
        return 0.0
    nums = [_number(m) for m in _NUM_RE.finditer(text)]
    return max(nums) if nums else None


def _outing_total(result: dict) -> Optional[float]:
    """Sum of the per-slot cost estimates, or None if no slot gave one.

    Args:
        result (dict): Result to inspect.

    Returns:
        Optional[float]: Sum of the per-slot cost estimates, or None if no slot gave one.
    """
    costs = [
        _to_rupees(slot.get("cost_per_person"))
        for slot in (result.get("slots") or []) if isinstance(slot, dict)
    ]
    costs = [c for c in costs if c is not None]
    return sum(costs) if costs else None


def _parse_budget(raw) -> Optional[dict]:
    """``{"amount": per-person rupees | None, "tier": cheap/mid/premium | None}``
    from text like "under 1500", "2k for two", or "cheap"; None if neither.

    Args:
        raw: The budget as you said it.

    Returns:
        Optional[dict]: The parsed budget.
    """
    text = str(raw or "").strip().lower()
    if not text or text in {"none", "null", "n/a"}:
        return None
    amount = None
    m = _NUM_RE.search(text)
    if m:
        amount = _number(m)
        if re.search(r"for\s+(?:two|2)\b|\bcouple\b", text):
            amount /= 2
    tier = next((_TIER_WORDS[w] for w in re.findall(r"[a-z-]+", text) if w in _TIER_WORDS), None)
    if amount is None and tier is None:
        return None
    return {"raw": text, "amount": amount, "tier": tier}


def _range_text(lo, hi) -> str:
    """Write a price range.

    Args:
        lo: The lower end.
        hi: The upper end.

    Returns:
        str: A price range.
    """
    if hi is None:
        return f"\u20b9{lo:,.0f}+"
    return f"\u20b9{lo:,.0f}\u2013{hi:,.0f}"


def _budget_note(info: Optional[dict]) -> str:
    """Say what a budget covers.

    Args:
        info (Optional[dict]): What is known about the budget.

    Returns:
        str: The finished text.
    """
    if not info:
        return ""
    if info["amount"] is not None:
        return (f"Budget: about \u20b9{info['amount']:,.0f} per person. Search results "
                f"rarely show prices, so check the menu before you go.")
    lo, hi = _BUDGET_TIERS[info["tier"]]
    return (f"Budget: {info['tier']}, which is typically {_range_text(lo, hi)} per "
            f"person in Mumbai (a rough range, not live prices).")


_PRICE_RE = re.compile(r"(?:\u20b9|rs\.?|inr)\s*(\d[\d,]*(?:\.\d+)?)\s*(k\b)?", re.I)
# "₹500-800", "Rs 500 to 800": the upper end is used so estimates err high.
_PRICE_RANGE_RE = re.compile(
    r"(?:\u20b9|rs\.?|inr)\s*(\d[\d,]*(?:\.\d+)?)\s*(k\b)?\s*(?:-|\u2013|\u2014|to)\s*"
    r"(?:\u20b9|rs\.?|inr)?\s*(\d[\d,]*(?:\.\d+)?)\s*(k\b)?", re.I)


def _price_in_text(text: str) -> Optional[float]:
    """A per-person price stated in a search-result title, if there is one.

    Args:
        text (str): The text to work on.

    Returns:
        Optional[float]: A per-person price stated in a search-result title, if there is one. None
            if ``not m``.
    """
    m = _PRICE_RANGE_RE.search(text or "")
    if m:
        k = 1000 if (m.group(4) or m.group(2)) else 1
        price = float(m.group(3).replace(",", "")) * k
    else:
        m = _PRICE_RE.search(text or "")
        if not m:
            return None
        price = float(m.group(1).replace(",", "")) * (1000 if m.group(2) else 1)
    if re.search(r"for\s+(?:two|2)\b", text, re.I):
        price /= 2
    return price


# Price bands a listing title can carry without stating a number.
_LEVEL_RE = re.compile(r"(?<![\u20b9$\u00a3\u20ac])(\u20b9{1,4}|\${1,4})(?![\u20b9$\d])")
_LEVEL_TIER = {1: "cheap", 2: "mid", 3: "premium", 4: "premium"}
_KEYWORD_TIERS = [
    (re.compile(r"\b(?:fine[- ]dining|luxury|upscale|premium|splurge)\b", re.I), "premium"),
    (re.compile(r"\b(?:cheap(?:\s+eats)?|budget(?:-friendly)?|affordable|"
                r"pocket[- ]friendly|street\s+food|inexpensive)\b", re.I), "cheap"),
]


def _restaurant_estimate(title: str) -> Optional[dict]:
    """A rough per-person band for one search-result title, or None.

    Only what the title itself says is used: a price band written as ₹/$
    symbols, or a word such as "fine dining". A title that states an amount
    returns None (the amount is already on the line), and a title that says
    nothing returns None rather than a guess. ``low``/``high`` are rupees per
    person; ``high`` is None for an open-ended premium band.

    Args:
        title (str): Title text.

    Returns:
        Optional[dict]: A dictionary with ``basis``, ``level``, ``tier``, ``low`` and ``high``.
    """
    text = title or ""
    if _price_in_text(text) is not None:
        return None
    m = _LEVEL_RE.search(text)
    if m:
        level = len(m.group(1))
        tier = _LEVEL_TIER[level]
        lo, hi = _BUDGET_TIERS[tier]
        return {"basis": "price level", "level": m.group(1), "tier": tier,
                "low": lo, "high": hi}
    for pattern, tier in _KEYWORD_TIERS:
        if pattern.search(text):
            lo, hi = _BUDGET_TIERS[tier]
            return {"basis": "keyword", "level": None, "tier": tier,
                    "low": lo, "high": hi}
    return None


def _estimate_text(est: dict) -> str:
    """Say what something will roughly cost and how sure that is.

    Args:
        est (dict): The estimate.

    Returns:
        str: The computed text.
    """
    band = _range_text(est["low"], est["high"])
    if est["basis"] == "price level":
        return f"price level {est['level']}, about {band} per person"
    return f"{est['tier']} by the listing's wording, about {band} per person"


def _estimate_verdict(est: dict, budget_info: Optional[dict]) -> str:
    """How an estimated band sits against the stated budget ('' if no budget).

    Args:
        est (dict): The estimate.
        budget_info (Optional[dict]): What the evening may cost.

    Returns:
        str: The computed verdict.
    """
    if not budget_info:
        return ""
    if budget_info["amount"] is not None:
        limit = budget_info["amount"]
    elif budget_info["tier"]:
        limit = _BUDGET_TIERS[budget_info["tier"]][1]
    else:
        return ""
    if limit is None:                      # "premium" budget: nothing is too dear
        return "fits your budget"
    if est["low"] >= limit:
        return "likely over your budget"
    if est["high"] is None or est["high"] > limit:
        return "may be over your budget"
    return "fits your budget"
