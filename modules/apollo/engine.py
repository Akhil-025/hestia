"""
modules/apollo/engine.py

ApolloEngine: personal health tracking module for workouts, sleep, mood,
weight, hydration, and health goals — plus AI-generated feedback and
health summaries.

Design notes
------------
- All LLM calls are isolated in a single helper that raises a typed
  exception on failure; handlers catch it and fall back to a static
  response so the user always gets an answer.
- DB calls are wrapped per-handler so a storage failure returns a clear
  error without crashing the orchestrator.
- Validation (duration, hours, mood, weight, water, goal targets) is
  handled by pure module-level helpers that are independently testable.
- Sleep quality thresholds and comment strings are module-level constants
  so they can be audited and adjusted without touching business logic.
- Weight is always persisted in kg (ApolloDB.log_weight expects kg); the
  engine converts lb -> kg on the way in and back to the user's stated
  unit on the way out, so unit handling lives in exactly one place.
- track_sleep/log_weight/log_water share one disambiguation pattern:
  the NLU maps both "I did X" (a log) and "how's my X?" (a query) to the
  same intent with no separate query intent, so each handler checks for a
  missing value + question-like phrasing before asking the user to
  repeat data they weren't offering in the first place.
- Every public method conforms to the BaseModule response contract:
  {response: str, data: dict, confidence: float}.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import re
import sqlite3
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, Optional

from core.ollama_client import generate
from core.free_apis import (
    FreeAPIError,
    food_lookup as _fa_food_lookup,
    exercise_lookup as _fa_exercise_lookup,
)
from modules.base import BaseModule
from .db import ApolloDB
from . import insights as _insights
from . import schedule as _schedule

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "apollo" / "apollo.db"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_MODEL = "mistral"
_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 11434

_DEFAULT_WORKOUT_TYPE = "general"
_DEFAULT_WORKOUT_DURATION = 30      # minutes
_MIN_WORKOUT_DURATION = 1
_MAX_WORKOUT_DURATION = 600

_MIN_SLEEP_HOURS = 0.5
_MAX_SLEEP_HOURS = 24.0
_LOW_SLEEP_THRESHOLD = 6.0
_GOOD_SLEEP_THRESHOLD = 8.0

_MOOD_HISTORY_WINDOW = 5
_MOOD_TREND_WINDOW = 3              # consecutive low moods → trend warning
_HEALTH_SUMMARY_DAYS = 7
_RECENT_MOOD_CONTEXT = 3

_SLEEP_COMMENTS: dict[str, str] = {
    "low":  "That's below the recommended 7-8 hours. Try to get to bed earlier tonight.",
    "ok":   "Decent sleep. Aim for 8 hours when you can.",
    "good": "Great sleep! Consistent rest like this makes a real difference.",
}

# The NLU maps both "I slept 7 hours" (a log) and "how did I sleep last
# night?" (a query) to the single `apollo_track_sleep` intent — there's no
# separate query intent. When no hours entity comes through, this pattern
# distinguishes the two so a genuine question gets an answer instead of
# being met with the same "how many hours?" prompt that ignores what was
# actually asked.
_SLEEP_QUERY_RE = re.compile(
    r"\bhow\b|\bwhat\b|\?|\bdid i\b", flags=re.IGNORECASE
)

# ---------------------------------------------------------------------------
# Weight tracking
# ---------------------------------------------------------------------------

_KG_PER_LB = 0.45359237
_DEFAULT_WEIGHT_UNIT = "kg"
_MIN_WEIGHT_KG = 20.0
_MAX_WEIGHT_KG = 300.0
_WEIGHT_TREND_DAYS = 30

_WEIGHT_UNIT_ALIASES: dict[str, str] = {
    "kg": "kg", "kgs": "kg", "kilogram": "kg", "kilograms": "kg", "k": "kg",
    "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb", "b": "lb",
}

# Same log-vs-query ambiguity as sleep (see _SLEEP_QUERY_RE above), applied
# to weight: "log my weight" logs, "what's my weight trend?" asks.
_WEIGHT_QUERY_RE = re.compile(
    r"\bhow\b|\bwhat\b|\?|\btrend\b|\bprogress\b", flags=re.IGNORECASE
)

# ---------------------------------------------------------------------------
# Hydration tracking
# ---------------------------------------------------------------------------

_ML_PER_GLASS = 250
_ML_PER_OZ = 29.5735
_MIN_WATER_ML = 10
_MAX_WATER_ML = 5000          # per single log entry
_DEFAULT_WATER_GOAL_ML = 2000

# "log my mood: tired but okay" -> "tired but okay"
_MOOD_LEAD_RE = re.compile(
    r"^\s*(?:please\s+)?(?:(?:log|record|track|note|save|add|update)\s+)?(?:(?:my|a|the)\s+)?"
    r"mood(?:\s+(?:today|now|right now))?\s*(?:as\b|is\b|was\b|entry\b)?\s*[:\-,]?\s*", re.I)
_WATER_AMOUNT_RE = re.compile(
    r"\b(\d+(?:\.\d+)?|half\s+an?|an?|one|two|three|four|five|six)\s*"
    r"(millilit(?:er|re)s?|mls?|lit(?:er|re)s?|ltrs?|l|ounces?|oz|glass(?:es)?|cups?)\b", re.I)
_SPOKEN_COUNTS = {"a": 1.0, "an": 1.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0, "six": 6.0}

_WATER_QUERY_RE = re.compile(
    r"\bhow\b|\bwhat\b|\?|\btoday\b", flags=re.IGNORECASE
)

# ---------------------------------------------------------------------------
# Health goals
# ---------------------------------------------------------------------------

# Canonical goal types. Each maps to a metric ApolloEngine already tracks,
# so "progress" is always computable from existing data — no goal type is
# accepted that the engine can't later report on.
_GOAL_TYPES: frozenset[str] = frozenset(
    {"workout_frequency", "sleep_hours", "weight_target", "water_ml",
     "calories_kcal"}
)

_GOAL_TYPE_ALIASES: dict[str, str] = {
    "workout": "workout_frequency", "workouts": "workout_frequency",
    "exercise": "workout_frequency", "workout_frequency": "workout_frequency",
    "sleep": "sleep_hours", "sleep_hours": "sleep_hours",
    "weight": "weight_target", "weight_target": "weight_target",
    "water": "water_ml", "hydration": "water_ml", "water_ml": "water_ml",
    "calorie": "calories_kcal", "calories": "calories_kcal",
    "kcal": "calories_kcal", "calories_kcal": "calories_kcal",
}

_GOAL_LABELS: dict[str, str] = {
    "workout_frequency": "workouts/week",
    "sleep_hours": "hours of sleep/night",
    "weight_target": "kg target weight",
    "water_ml": "ml of water/day",
    "calories_kcal": "kcal/day",
}

# Apollo never sets a calorie target for the user, and refuses one below this
# floor when the user asks for it themselves.
_MIN_CALORIE_GOAL = 1200
_MAX_MEAL_KCAL = 5000
_FAST_WEIGHT_CHANGE_KG_WEEK = 1.0
_DEFAULT_MIN_SAMPLE = 4
_DEFAULT_STREAK_MIN = 2
_DEFAULT_NUDGE_THRESHOLD_ML = 400
_MAX_IMPORT_BYTES = 5 * 1024 * 1024
# Larger caps for the export containers: a Health Connect database or a
# Takeout zip is far bigger than one CSV. Zip members are only ever read in
# memory or into a private temp file, never extracted by name.
_MAX_IMPORT_ARCHIVE_BYTES = 150 * 1024 * 1024
_MAX_IMPORT_DB_BYTES = 200 * 1024 * 1024
_MAX_ZIP_MEMBERS = 500
_IMPORT_SUFFIXES = (".csv", ".json", ".zip", ".db", ".sqlite", ".sqlite3")

_MIN_GOAL_TARGET = 0.1
_MAX_GOAL_TARGET = 10_000.0

# ---------------------------------------------------------------------------
# Streaks
# ---------------------------------------------------------------------------

_STREAK_LOOKBACK_DAYS = 60

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_WORKOUT_FEEDBACK_PROMPT = """\
You are Apollo, a health coach.
The user just logged a workout:
  Type    : {type_}
  Duration: {duration} minutes
  Notes   : {notes}
  Workouts this week: {count}
  Current daily streak: {streak} day(s)

Give a short (2-3 sentence) motivating response. Mention their weekly count
or streak, whichever is more impressive. Be warm and specific. No bullet
points."""

_MOOD_RESPONSE_PROMPT = """\
You are Apollo, a compassionate health assistant.
The user logged their mood as: {mood}
Recent mood history (newest first): {history}

Write a 2-3 sentence empathetic response.
If there is a negative trend (3+ low moods), gently acknowledge it and suggest one small action.
If positive, celebrate it briefly.
Be human and warm. No bullet points."""

_HEALTH_SUMMARY_PROMPT = """\
You are Apollo, a personal health coach.
Here is the user's health data for the last {days} days:

WORKOUTS ({workout_count} sessions, current streak: {streak} day(s)):
{workout_detail}

SLEEP (avg {avg_sleep} hours/night):
{sleep_detail}

MOOD LOG:
{mood_detail}

WEIGHT:
{weight_detail}

HYDRATION (today: {water_today} ml):
{water_detail}

ACTIVE GOALS:
{goal_detail}

Write a health summary with:
1. What's going well
2. What needs attention
3. One specific recommendation for next week

Under 200 words. Be direct and actionable."""

_GOAL_PROGRESS_PROMPT = """\
You are Apollo, a personal health coach.
The user asked for progress on their health goals:
{progress_detail}

Write a 2-3 sentence response. Call out the goal they're closest to missing
or furthest ahead on, and give one concrete nudge. Be warm and direct.
No bullet points."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OllamaConfig:
    """Ollama config record."""
    model: str = _DEFAULT_MODEL
    host: str = _DEFAULT_HOST
    port: int = _DEFAULT_PORT

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "OllamaConfig":
        """Build an instance from dict.

        Args:
            cfg (dict[str, Any]): Configuration mapping.

        Returns:
            'OllamaConfig': An instance from dict.
        """
        return cls(
            model=str(cfg.get("model", _DEFAULT_MODEL)),
            host=str(cfg.get("host", _DEFAULT_HOST)),
            port=int(cfg.get("port", _DEFAULT_PORT)),
        )


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ApolloError(Exception):
    """Base exception for ApolloEngine failures."""


class LLMError(ApolloError):
    """Raised when the LLM returns an empty or invalid response."""


class StorageError(ApolloError):
    """Raised when a database operation fails."""


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

# Target names for the health-target intents, mapped onto their handlers.
_TARGET_ALIASES: dict[str, str] = {
    "set_health_target": "set_health_goal",
    "get_target_progress": "get_goal_progress",
    "get_target_pace": "get_goal_pace",
}

class ApolloEngine(BaseModule):
    """
    Personal health tracking module.

    Tracks workouts, sleep, and mood; generates AI-powered summaries and
    feedback via a local Ollama LLM.

    Parameters
    ----------
    ollama_cfg:
        Dict with optional keys ``model``, ``host``, ``port``.
    db_path:
        Override the default SQLite database path (useful in tests).
    """
    SKILLS = "modules.apollo.skills"

    name = "apollo"
    QUERIES = {"recent_mood": "query_recent_mood", "mood_days": "query_mood_days",
               "health_signals": "query_health_signals", "daily_metrics": "query_daily_metrics", "allergies": "query_allergies",
               "food_check": "query_food_check"}
    # A meal Iris saw in a photo: offered as a log entry, never logged without your yes.
    EVENT_SUBSCRIPTIONS = {"food.detected": "on_food_detected"}

    _INTENTS: frozenset[str] = frozenset(
        {
            "log_workout",
            "track_sleep",
            "log_mood",
            "log_health",
            "get_health_summary",
            "log_weight",
            "log_water",
            "set_health_goal",
            "get_goal_progress",
            # Health targets (a weight or step target is a target; goals are Artemis's).
            "set_health_target",
            "get_target_progress",
            "get_target_pace",
            # What's normal for you, and a regimen you keep (modules/apollo/routine.py).
            "baselines", "regimen_add", "regimen_log", "regimen_status",
            "lookup_food",
            "suggest_exercise",
            "set_units",
            "get_sleep_quality",
            "get_correlations",
            "log_meal",
            "get_meal_summary",
            "hydration_status",
            "get_workout_streaks",
            "log_pain",
            "get_pain_trend",
            "get_weekly_summary",
            "import_steps",
            "get_goal_pace",
            "burnout_check",
        }
    )

    def __init__(
        self,
        ollama_cfg: Optional[dict[str, Any]] = None,
        db_path: Optional[Path] = None,
        llm: Optional[Any] = None,
        config: Optional[dict[str, Any]] = None,
    ) -> None:
        """Initialise the ``ApolloEngine``.

        Args:
            ollama_cfg (Optional[dict[str, Any]]): Dict with optional keys ``model``, ``host``, ``port``.
            db_path (Optional[Path]): Override the default SQLite database path (useful in tests).
            llm (Optional[Any]): Language-model client. Optional.
            config (Optional[dict[str, Any]]): Configuration mapping. Optional.
        """
        self._config: dict[str, Any] = dict(config or {})
        self._tz = _insights.resolve_tz(self._config.get("timezone"))
        self._food_lookup = _fa_food_lookup  # injectable for tests
        self._cfg = OllamaConfig.from_dict(ollama_cfg or {})
        self._llm_instance = llm  # HestiaLLM | None — preferred path
        resolved = (db_path or _DB_PATH).resolve()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self.db = ApolloDB(str(resolved))
        logger.info(
            "ApolloEngine ready (model=%s, db=%s).", self._cfg.model, resolved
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
        """Dispatch an intent to the appropriate handler.

        Never raises; all errors produce a graceful response dict.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            return self._dispatch(_TARGET_ALIASES.get(intent, intent), entities)
        except Exception:
            logger.exception(
                "ApolloEngine.handle() raised for intent=%s.", intent
            )
            return _err("Something went wrong in the health module.")

    def daily_score_parts(self) -> list[dict]:
        """Water so far today against the pace needed to reach the goal by bedtime (so the score is
        fair at 10am, not just at night). Nothing about weight or mood: those stay out of any score.

        Returns:
            list[dict]: Water so far today against the pace needed to reach the goal by bedtime (so
                the score is fair at 10am, not just at night).
        """
        try:
            st = self._hydration_snapshot()
        except Exception:
            logger.debug("daily score: hydration unavailable", exc_info=True)
            return []
        expected = float(st.get("expected_ml") or 0)
        total = float(st.get("total_ml") or 0)
        score = 100 if expected <= 0 else min(100, round(total / expected * 100))
        return [{"name": "water", "score": score, "weight": 1,
                 "detail": f"{total / 1000:.1f} of {float(st.get('goal_ml') or 0) / 1000:.1f} L"}]

    def get_context(self) -> dict:
        """Return a lightweight health context for NLU enrichment.

        Returns:
            dict: A dictionary with ``apollo_workouts_this_week``, ``apollo_avg_sleep``,
                ``apollo_recent_moods``, ``apollo_workout_streak``, ``apollo_latest_weight_kg``,
                ``apollo_water_today_ml`` and ``apollo_active_goals``.
        """
        try:
            latest_weight = self.db.latest_weight()
            return {
                "apollo_workouts_this_week": self.db.workout_count(_HEALTH_SUMMARY_DAYS),
                "apollo_avg_sleep": self.db.avg_sleep(_HEALTH_SUMMARY_DAYS),
                "apollo_recent_moods": self.db.recent_moods(_RECENT_MOOD_CONTEXT),
                "apollo_workout_streak": _compute_streak(
                    self.db.workout_dates(_STREAK_LOOKBACK_DAYS)
                ),
                "apollo_latest_weight_kg": (
                    latest_weight["weight_kg"] if latest_weight else None
                ),
                "apollo_water_today_ml": self._water_today(),
                "apollo_active_goals": [g["goal_type"] for g in self.db.get_all_goals()],
            }
        except Exception:
            logger.exception("get_context() failed.")
            return {}

    # ------------------------------------------------------------------
    # Private – dispatcher
    # ------------------------------------------------------------------

    def _dispatch(self, intent: str, entities: dict) -> dict:
        """Route *intent* to the handler that answers it.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if intent == "log_workout":
            return self._log_workout(entities)
        if intent in ("track_sleep", "log_health"):
            return self._track_sleep(entities)
        if intent == "log_mood":
            return self._log_mood(entities)
        if intent == "get_health_summary":
            return self._health_summary()
        if intent == "log_weight":
            return self._log_weight(entities)
        if intent == "log_water":
            return self._log_water(entities)
        if intent == "set_health_goal":
            return self._set_health_goal(entities)
        if intent == "get_goal_progress":
            return self._goal_progress()
        if intent == "lookup_food":
            return self._lookup_food(entities)
        if intent == "suggest_exercise":
            return self._suggest_exercise(entities)
        handler = {
            "set_units": self._set_units,
            "get_sleep_quality": self._get_sleep_quality,
            "get_correlations": self._get_correlations,
            "log_meal": self._log_meal,
            "get_meal_summary": self._get_meal_summary,
            "hydration_status": self._hydration_status,
            "get_workout_streaks": self._get_workout_streaks,
            "log_pain": self._log_pain,
            "get_pain_trend": self._get_pain_trend,
            "get_weekly_summary": self._get_weekly_summary,
            "import_steps": self._import_steps,
            "get_goal_pace": self._get_goal_pace,
            "burnout_check": self._burnout_check,
            "baselines": self._baselines,
            "regimen_add": self._regimen_add,
            "regimen_log": self._regimen_log,
            "regimen_status": self._regimen_status,
        }.get(intent)
        if handler is not None:
            return handler(entities)
        return _err(f"Unknown intent: {intent!r}")

    # ------------------------------------------------------------------
    # Wiring hooks (read-only views of sibling modules)
    # ------------------------------------------------------------------

    def attach_artemis(self, artemis: Any) -> None:
        """Kept so older wiring still runs; it does nothing.

        Insights that combine habits with health (habit vs mood, cross-domain
        burnout risk) belong to the Oracle, so Apollo keeps no reference to Artemis.

        Args:
            artemis (Any): Ignored.
        """

    def attach_pluto(self, pluto: Any) -> None:
        """Kept so older wiring still runs; it does nothing.

        Spending signals are combined with health by the Oracle (opt-in), so
        Apollo keeps no reference to Pluto.

        Args:
            pluto (Any): Ignored.
        """

    # ------------------------------------------------------------------
    # Config / time / units helpers
    # ------------------------------------------------------------------

    def _cfg_section(self, name: str) -> dict:
        """Read a section of Apollo's settings.

        Args:
            name (str): Name to use.

        Returns:
            dict: A section of Apollo's settings.
        """
        value = self._config.get(name)
        return value if isinstance(value, dict) else {}

    def _now(self, now: Optional[datetime] = None) -> datetime:
        """The present time in your time zone.

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            datetime: The present time in your time zone.
        """
        if now is None:
            return datetime.now(self._tz)
        if now.tzinfo is None:
            return now.replace(tzinfo=self._tz)
        return now.astimezone(self._tz)

    def _profile(self) -> dict:
        """Your health profile; empty when there is none.

        Returns:
            dict: Your health profile; empty when there is none.
        """
        try:
            return self.db.get_profile()
        except Exception:
            return {}

    def _weight_unit(self) -> str:
        """The unit in which you want weights.

        Returns:
            str: The unit in which you want weights.
        """
        value = (
            self._profile().get("weight_unit")
            or self._cfg_section("units").get("weight")
            or "kg"
        )
        return value if value in ("kg", "lb") else "kg"

    def _water_today(self) -> int:
        """Water logged since midnight where you are (the database stores UTC).

        Returns:
            int: Millilitres.
        """
        midnight = self._now().replace(hour=0, minute=0, second=0, microsecond=0)
        return self.db.water_today(midnight.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))

    def _water_unit(self) -> str:
        """The unit in which you want water.

        Returns:
            str: The unit in which you want water.
        """
        value = (
            self._profile().get("water_unit")
            or self._cfg_section("units").get("water")
            or "ml"
        )
        return value if value in ("ml", "oz") else "ml"

    def _min_sample(self, entities: Optional[dict] = None) -> int:
        """How many days are needed on each side before two kinds of days are compared.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            int: How many days are needed on each side before two kinds of days are compared.
        """
        raw = (entities or {}).get("min_sample") or self._config.get("min_sample")
        try:
            return max(2, int(raw))
        except (TypeError, ValueError):
            return _DEFAULT_MIN_SAMPLE

    def _days_of(self, rows: list[dict], start: date, end: date) -> list[tuple[date, dict]]:
        """Keep the records of a period, each with its local day.

        Args:
            rows (list[dict]): Database rows.
            start (date): Start of the range.
            end (date): End of the range.

        Returns:
            list[tuple[date, dict]]: The entries, each a ``tuple``.
        """
        out = []
        for row in rows:
            d = _insights.local_date(row.get("logged_at"), self._tz)
            if d is not None and start <= d <= end:
                out.append((d, row))
        return out

    def _water_by_day(self, days: int) -> dict[date, float]:
        """Add up the water of each day.

        Args:
            days (int): Number of days.

        Returns:
            dict[date, float]: The water of each day.
        """
        out: dict[date, float] = defaultdict(float)
        for row in self.db.get_water(days):
            d = _insights.local_date(row.get("logged_at"), self._tz)
            if d is not None:
                out[d] += float(row["amount_ml"])
        return out

    def _meals_on(self, day: date) -> list[dict]:
        """The meals of one day.

        Args:
            day (date): The day to use.

        Returns:
            list[dict]: The meals of one day.
        """
        return [
            r for d, r in self._days_of(self.db.get_meals(3), day, day)
        ]

    # ------------------------------------------------------------------
    # Units
    # ------------------------------------------------------------------

    def _set_units(self, entities: dict) -> dict:
        """Answer requests such as "switch me to pounds".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        blob = " ".join(
            str(entities.get(k) or "")
            for k in ("weight_unit", "water_unit", "unit", "system", "raw_query")
        ).lower()
        tokens = re.findall(r"[a-z]+", blob)
        weight = _explicit_weight_unit(entities.get("weight_unit"))
        water = _explicit_water_unit(entities.get("water_unit"))
        if "metric" in tokens:
            weight, water = weight or "kg", water or "ml"
        if "imperial" in tokens:
            weight, water = weight or "lb", water or "oz"
        weight = weight or _explicit_weight_unit(blob)
        water = water or _explicit_water_unit(blob)
        if not weight and not water:
            return _clarify(
                "Which units would you like — kg or lb for weight, and ml or oz for water?"
            )
        try:
            if weight:
                self.db.set_profile("weight_unit", weight)
            if water:
                self.db.set_profile("water_unit", water)
        except Exception:
            logger.exception("_set_units: DB operation failed.")
            return _err("I couldn't save your unit preference right now.")
        parts = []
        if weight:
            parts.append(f"weight in {weight}")
        if water:
            parts.append(f"water in {water}")
        return _ok(
            f"Units set — {' and '.join(parts)}. Everything is still stored as kg "
            "and ml underneath, so you can switch back without losing anything. "
            "If you type a unit in a message, that wins for that entry.",
            data={"weight_unit": self._weight_unit(), "water_unit": self._water_unit()},
            confidence=0.95,
        )

    # ------------------------------------------------------------------
    # Sleep quality
    # ------------------------------------------------------------------

    def _sleep_times(self, entities: dict, raw_query: str) -> tuple[Optional[str], Optional[str]]:
        """Read when you went to bed and got up.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw_query (str): Your own words.

        Returns:
            tuple[Optional[str], Optional[str]]: In this order: ``bed`` and ``wake``.
        """
        bed = _insights.parse_time_of_day(entities.get("bed_time"))
        wake = _insights.parse_time_of_day(entities.get("wake_time"))
        if not (bed and wake):
            window = _insights.parse_sleep_window(raw_query)
            if window:
                bed, wake = bed or window[0], wake or window[1]
        return bed, wake

    def _sleep_scores(self, rows_asc: list[dict]) -> list[dict[str, Any]]:
        """Score each night; consistency uses the night and up to 6 before it.

        Args:
            rows_asc (list[dict]): The nights, the oldest first.

        Returns:
            list[dict[str, Any]]: The entries, each a ``dict``.
        """
        out = []
        for i, row in enumerate(rows_asc):
            window = rows_asc[max(0, i - 6): i + 1]
            score = _insights.sleep_quality_score(
                row.get("hours"), row.get("rating"), row.get("quality"),
                [r["bed_time"] for r in window if r.get("bed_time")],
                [r["wake_time"] for r in window if r.get("wake_time")],
            )
            out.append({**score, "row": row})
        return out

    def _score_latest(self, rows_asc: list[dict]) -> Optional[dict[str, Any]]:
        """Rate the last night from 0 to 100.

        Args:
            rows_asc (list[dict]): The nights, the oldest first.

        Returns:
            Optional[dict[str, Any]]: The computed latest.
        """
        scored = self._sleep_scores(rows_asc)
        return scored[-1] if scored else None

    def _get_sleep_quality(self, entities: dict) -> dict:
        """Say how well you slept lately.

        Say, for example: "what's my sleep score".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            rows = list(reversed(self.db.get_sleep(14)))
        except Exception:
            logger.exception("_get_sleep_quality: DB read failed.")
            return _err("I couldn't check your sleep log right now.")
        if not rows:
            return _clarify(
                "I don't have any sleep logged yet. How many hours did you sleep last night?"
            )
        scored = self._sleep_scores(rows)
        last = scored[-1]
        recent = [s["score"] for s in scored[-7:] if s["score"] is not None]
        line = f"Last logged night: {last['row']['hours']:g} h"
        if last["score"] is not None:
            parts = ", ".join(f"{k} {v}" for k, v in last["components"].items())
            line += f", sleep quality score {last['score']}/100 ({parts})."
        else:
            line += "."
        if len(recent) >= 2:
            line += f" Average score over your last {len(recent)} nights: {sum(recent) / len(recent):.0f}/100."
        notes = []
        if "consistency" in last["missing"]:
            notes.append(
                "Consistency isn't counted yet — log bed and wake times (e.g. "
                "\"slept 11pm to 6:30am\") on at least 3 nights."
            )
        if "rating" in last["missing"]:
            notes.append("Add a 1-5 rating or quality word to include how it felt.")
        return _ok(
            " ".join([line] + notes),
            data={"score": last["score"], "components": last["components"],
                  "missing": last["missing"], "nights": len(rows)},
            confidence=0.9,
        )

    # ------------------------------------------------------------------
    # Correlations (no LLM)
    # ------------------------------------------------------------------

    def _get_correlations(self, entities: dict, now: Optional[datetime] = None) -> dict:
        """Say what goes together: mood with sleep, training and more.

        Say, for example: "does sleep affect my mood" or "do I feel better on workout days".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        days = 90
        n_min = self._min_sample(entities)
        try:
            moods = self.db.get_mood(days)
            sleep = self.db.get_sleep(days)
            workouts = self.db.get_workouts(days)
        except Exception:
            logger.exception("_get_correlations: DB read failed.")
            return _err("I couldn't read your logs right now.")

        mood_days = _insights.daily_mood(moods, self._tz)
        if len(mood_days) < 2 * n_min:
            return _ok(
                f"I can't say anything reliable yet. I need mood logged on at "
                f"least {2 * n_min} different days to compare anything, and I "
                f"have {len(mood_days)} scorable day(s) in the last {days} days. "
                "Keep logging mood alongside sleep and workouts and ask again.",
                data={"status": "insufficient", "mood_days": len(mood_days)},
                confidence=0.9,
            )

        sleep_days: dict[date, float] = {}
        for row in sleep:
            d = _insights.local_date(row.get("logged_at"), self._tz)
            if d is not None:
                sleep_days[d] = float(row["hours"])
        workout_days = {
            d for d in (
                _insights.local_date(w.get("logged_at"), self._tz) for w in workouts
            ) if d is not None
        }

        by_sleep = _insights.mood_by_sleep(sleep_days, mood_days, min_n=n_min)
        by_workout = _insights.mood_by_workout(workout_days, mood_days, min_n=n_min)

        lines = [
            f"Patterns in your own logs (mood scored -2 to +2, last {days} days):"
        ]
        lines.append(
            self._compare_line(
                by_sleep, "days with under 6h of sleep", "days with 7h or more",
                "sleep vs mood", n_min,
            )
        )
        lines.append(
            self._compare_line(
                by_workout, "workout days", "days without a workout",
                "workouts vs mood", n_min,
            )
        )
        lines.append(
            "These are patterns in what you logged, not proof that one thing "
            "causes another."
        )
        return _ok(
            "\n".join(lines),
            data={"sleep": by_sleep, "workout": by_workout,
                  "mood_days": len(mood_days)},
            confidence=0.9,
        )

    @staticmethod
    def _compare_line(res: dict, name_a: str, name_b: str, title: str, n_min: int) -> str:
        """Say in one line how two kinds of days compare, or that there are too few of them.

        Args:
            res (dict): What was worked out.
            name_a (str): The first one's name.
            name_b (str): The second one's name.
            title (str): Title text.
            n_min (int): Number of min.

        Returns:
            str: The finished text.
        """
        na, nb = res["n_a"], res["n_b"]
        if res["status"] == "insufficient":
            return (
                f"- {title.capitalize()}: not enough data yet — I need at least "
                f"{n_min} mood-logged days in each group ({na} {name_a}, {nb} {name_b})."
            )
        a, b = res["mean_a"], res["mean_b"]
        if res["status"] == "no_difference":
            return (
                f"- {title.capitalize()}: no clear difference in your logs "
                f"(mood {a:+.1f} on {name_a}, n={na}; {b:+.1f} on {name_b}, n={nb})."
            )
        word = "higher" if a > b else "lower"
        return (
            f"- {title.capitalize()}: in your logs, mood averaged {a:+.1f} on "
            f"{name_a} (n={na}) vs {b:+.1f} on {name_b} (n={nb}) — {word} on the first."
        )

    # ------------------------------------------------------------------
    # Workout streaks
    # ------------------------------------------------------------------

    def _get_workout_streaks(self, entities: dict, now: Optional[datetime] = None) -> dict:
        """Say how long you have kept up your training.

        Say, for example: "what are my workout streaks".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        today = self._now(now).date()
        raw_min = entities.get("min_sessions") or self._config.get("streak_min_sessions")
        try:
            min_sessions = max(1, int(raw_min)) if raw_min is not None else _DEFAULT_STREAK_MIN
        except (TypeError, ValueError):
            min_sessions = _DEFAULT_STREAK_MIN
        try:
            workouts = self.db.get_workouts(400)
        except Exception:
            logger.exception("_get_workout_streaks: DB read failed.")
            return _err("I couldn't read your workouts right now.")
        if not workouts:
            return _ok("No workouts logged yet — log one and I'll start tracking streaks.",
                       data={"streaks": {}}, confidence=0.9)

        streaks = _insights.type_streaks(workouts, self._tz, today, min_sessions)
        wanted = (entities.get("type") or entities.get("exercise") or "").strip().lower()
        if wanted:
            streaks = {k: v for k, v in streaks.items() if wanted in k}
            if not streaks:
                return _ok(f"I don't see any '{wanted}' workouts logged.",
                           data={"streaks": {}}, confidence=0.85)

        ordered = sorted(streaks.items(), key=lambda kv: (-kv[1]["weeks"], -kv[1]["days"], kv[0]))
        lines = [
            f"Workout streaks (a week counts with {min_sessions}+ sessions of that type):"
        ]
        for kind, s in ordered[:8]:
            lines.append(
                f"- {kind}: {s['days']} day(s) in a row, {s['weeks']} week(s) in a row "
                f"({s['sessions']} sessions logged)"
            )
        return _ok("\n".join(lines),
                   data={"streaks": streaks, "min_sessions": min_sessions},
                   confidence=0.9)

    # ------------------------------------------------------------------
    # Meals
    # ------------------------------------------------------------------

    def _log_meal(self, entities: dict, now: Optional[datetime] = None) -> dict:
        """Answer requests such as "log a meal: dal and rice 450 kcal".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw_query = (entities.get("raw_query") or "").strip()
        name = str(
            entities.get("food") or entities.get("meal") or entities.get("name")
            or entities.get("item") or ""
        ).strip()
        raw_kcal = entities.get("kcal") if entities.get("kcal") is not None else entities.get("calories")
        raw_grams = entities.get("grams") if entities.get("grams") is not None else entities.get("quantity")
        raw_protein = entities.get("protein")

        kcal = _extract_number(raw_kcal) if raw_kcal is not None else None
        protein = _extract_number(raw_protein) if raw_protein is not None else None
        grams = _extract_number(raw_grams) if raw_grams is not None else None

        if not name and kcal is not None and raw_query:
            name = raw_query[:60]
        if not name:
            return _clarify(
                "What did you eat? Add the calories if you know them, e.g. "
                "\"log a meal: dal and rice, 450 kcal\"."
            )
        if kcal is not None and not (0 <= kcal <= _MAX_MEAL_KCAL):
            return _clarify(
                f"{kcal:g} kcal doesn't look right for one entry. How many calories was it?"
            )

        estimated = False
        source = "manual"
        if kcal is None:
            per100 = self._lookup_per_100g(name)
            if per100 is None:
                return _clarify(
                    f"I couldn't find calories for '{name}'. Tell me the kcal "
                    "and I'll log it as you entered it."
                )
            assumed = grams is None
            grams = grams if grams is not None else 100.0
            kcal = per100["kcal"] * grams / 100.0
            if protein is None and per100.get("protein") is not None:
                protein = per100["protein"] * grams / 100.0
            estimated, source = True, per100.get("source") or "Open Food Facts"

        try:
            self.db.log_meal(
                name, kcal, protein_g=protein, grams=grams,
                estimated=estimated, source=source,
                notes=raw_query or None,
            )
            today_meals = self._meals_on(self._now(now).date())
            goal = self.db.get_goal("calories_kcal")
        except Exception:
            logger.exception("_log_meal: DB operation failed.")
            return _err("I couldn't save that meal right now.")

        if estimated:
            head = (
                f"Logged {name}: about {kcal:.0f} kcal — an estimate from "
                f"{'my own food table' if source == 'built-in table' else source} for {grams:g} g"
                + (" (I assumed 100 g)" if assumed else "")
                + ("; packaged-food data varies, so treat it as rough." if source != "built-in table" else "; treat it as rough.")
            )
        else:
            head = f"Logged {name}: {kcal:.0f} kcal (as you entered it)."
        total = sum(m.get("kcal") or 0 for m in today_meals)
        prot = sum(m.get("protein_g") or 0 for m in today_meals)
        tail = (
            f" Today so far: {total:.0f} kcal"
            + (f", {prot:.0f} g protein" if prot else "")
            + f" from {len(today_meals)} logged meal(s) — only what you've logged."
        )
        if goal:
            tail += f" Your goal is {goal['target_value']:g} kcal/day."
        return _ok(
            head + tail,
            data={"name": name, "kcal": round(kcal, 1), "protein_g": protein,
                  "estimated": estimated, "today_kcal": round(total, 1)},
            confidence=0.9,
        )

    def _lookup_per_100g(self, name: str) -> Optional[dict[str, Any]]:
        """Look up a food's calories and protein per 100 g.

        Args:
            name (str): Name to use.

        Returns:
            Optional[dict[str, Any]]: A dictionary with ``kcal`` and ``protein``. None when there is
                nothing to give.
        """
        from core import foods
        plain = foods.ingredient(f"100 g {re.sub(r'^[0-9.]+ ?(?:g|grams?|gm|kg)? ?(?:of )?', '', name.strip(), flags=re.I)}")
        if plain.get("food"):                                           # the table that knows its protein knows its calories, without the internet
            got = foods.nutrients([{**plain, "grams": 100.0}])
            if got.get("kcal"):
                return {"kcal": float(got["kcal"]), "protein": float(got.get("protein") or 0), "source": "built-in table"}
        try:
            results = self._food_lookup(name, limit=3)
        except Exception:
            logger.warning("_log_meal: food lookup failed for %r.", name)
            return None
        for item in results or []:
            kcal = item.get("calories_kcal_100g")
            try:
                if kcal is not None and float(kcal) >= 0:
                    prot = item.get("protein_g_100g")
                    return {
                        "kcal": float(kcal),
                        "protein": float(prot) if prot is not None else None,
                    }
            except (TypeError, ValueError):
                continue
        return None

    def _get_meal_summary(self, entities: dict, now: Optional[datetime] = None) -> dict:
        """Say what you ate today, with energy and protein.

        Say, for example: "how many calories have I had today".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        today = self._now(now).date()
        try:
            meals = self.db.get_meals(8)
            goal = self.db.get_goal("calories_kcal")
        except Exception:
            logger.exception("_get_meal_summary: DB read failed.")
            return _err("I couldn't read your meal log right now.")
        rows = self._days_of(meals, today - timedelta(days=6), today)
        if not rows:
            return _ok("No meals logged in the last week. Try \"log a meal: oats, 300 kcal\".",
                       data={"days": 0}, confidence=0.9)

        by_day: dict[date, list[dict]] = defaultdict(list)
        for d, r in rows:
            by_day[d].append(r)
        lines = []
        todays = by_day.get(today, [])
        if todays:
            total = sum(m.get("kcal") or 0 for m in todays)
            prot = sum(m.get("protein_g") or 0 for m in todays)
            lines.append(
                f"Today: {total:.0f} kcal" + (f", {prot:.0f} g protein" if prot else "")
                + f" across {len(todays)} meal(s):"
            )
            for m in reversed(todays):
                tag = " (estimate)" if m.get("estimated") else ""
                lines.append(f"  - {m['name']}: {(m.get('kcal') or 0):.0f} kcal{tag}")
        else:
            lines.append("Nothing logged today yet.")
        totals = [sum(m.get("kcal") or 0 for m in v) for v in by_day.values()]
        lines.append(
            f"Average on the {len(totals)} day(s) you logged this week: "
            f"{sum(totals) / len(totals):.0f} kcal."
        )
        if goal:
            lines.append(f"Your goal is {goal['target_value']:g} kcal/day.")
        lines.append(
            "These are estimates and only cover what you logged, so gaps in "
            "logging mean gaps in the numbers."
        )
        return _ok("\n".join(lines),
                   data={"days_logged": len(totals),
                         "today_kcal": round(sum(m.get('kcal') or 0 for m in todays), 1)},
                   confidence=0.9)

    # ------------------------------------------------------------------
    # Hydration pacing
    # ------------------------------------------------------------------

    def _hydration_snapshot(self, now: Optional[datetime] = None) -> dict[str, Any]:
        """Work out how today's drinking stands against the goal at this hour.

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            dict[str, Any]: How today's drinking stands against the goal at this hour.
        """
        n = self._now(now)
        hc = self._cfg_section("hydration")
        total = self._water_by_day(3).get(n.date(), 0.0)
        goal_row = self.db.get_goal("water_ml")
        goal = float(goal_row["target_value"]) if goal_row else _schedule.DEFAULT_WATER_GOAL_ML
        wake = _schedule.parse_hhmm(hc.get("wake_start"), 7 * 60)
        sleep = _schedule.parse_hhmm(hc.get("wake_end"), 22 * 60)
        status = _schedule.hydration_status(total, goal, n.hour * 60 + n.minute, wake, sleep)
        status["has_goal"] = goal_row is not None
        return status

    def _hydration_status(self, entities: dict, now: Optional[datetime] = None) -> dict:
        """Say how much you drank today and what is missing.

        Say, for example: "am I drinking enough water".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            st = self._hydration_snapshot(now)
        except Exception:
            logger.exception("_hydration_status failed.")
            return _err("I couldn't check your hydration right now.")
        unit = self._water_unit()
        threshold = float(self._cfg_section("hydration").get("threshold_ml", _DEFAULT_NUDGE_THRESHOLD_ML))
        text = (
            f"Hydration: {_fmt_water(st['total_ml'], unit)} of "
            f"{_fmt_water(st['goal_ml'], unit)} so far today."
        )
        if st["phase"] == "active":
            if st["behind_ml"] >= threshold:
                text += (
                    f" Pace for this time of day is about {_fmt_water(st['expected_ml'], unit)}, "
                    f"so you're roughly {_fmt_water(st['behind_ml'], unit)} behind — "
                    "a glass or two would catch you up."
                )
            elif st["ahead_ml"] > 0:
                text += " You're ahead of pace."
            else:
                text += " You're on pace."
        else:
            text += " (It's outside your waking-hours window, so no pacing applies.)"
        if not st["has_goal"]:
            text += (
                f" I'm using a default of {_fmt_water(st['goal_ml'], unit)}; "
                "set a water goal to change it."
            )
        return _ok(text, data={k: round(v, 1) if isinstance(v, float) else v
                               for k, v in st.items()}, confidence=0.9)

    def check_hydration_nudge(self, now: Optional[datetime] = None) -> Optional[str]:
        """Heartbeat hook: a nudge message if the user is behind pace, else None.

        Quiet hours, a per-day cap and a cooldown are enforced in
        ``schedule.nudge_decision``. Only fires for people who actually use
        water tracking (a water goal, or water logged in the past week).

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            Optional[str]: The text.
        """
        hc = self._cfg_section("hydration")
        if hc.get("enabled") is False:
            return None
        try:
            n = self._now(now)
            if not (self.db.get_goal("water_ml") or self.db.get_water(7)):
                return None
            st = self._hydration_snapshot(n)
            try:
                state = json.loads(self.db.get_state("hydration_nudge") or "{}")
            except ValueError:
                state = {}
            send, _reason, new_state = _schedule.nudge_decision(
                st, state, n,
                threshold_ml=float(hc.get("threshold_ml", _DEFAULT_NUDGE_THRESHOLD_ML)),
                cooldown_min=int(hc.get("cooldown_minutes", 90)),
                daily_cap=int(hc.get("daily_cap", 4)),
            )
            if not send:
                return None
            self.db.set_state("hydration_nudge", json.dumps(new_state))
            unit = self._water_unit()
            return (
                f"Hydration check: you're at {_fmt_water(st['total_ml'], unit)} and pacing "
                f"toward {_fmt_water(st['goal_ml'], unit)} suggests about "
                f"{_fmt_water(st['expected_ml'], unit)} by now. A glass of water would help."
            )
        except Exception:
            logger.exception("check_hydration_nudge failed.")
            return None

    # ------------------------------------------------------------------
    # Weekly summary
    # ------------------------------------------------------------------

    def _weekly_data(self, now: Optional[datetime] = None) -> dict[str, Any]:
        """Collect the figures of the last seven days for the summary.

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            dict[str, Any]: A dictionary with ``weight_unit``.
        """
        today = self._now(now).date()
        start = today - timedelta(days=6)
        unit = self._weight_unit()
        data: dict[str, Any] = {"weight_unit": unit}

        sleep_all = list(reversed(self.db.get_sleep(16)))
        scored = self._sleep_scores(sleep_all)
        in_win = [
            s for s in scored
            if (d := _insights.local_date(s["row"].get("logged_at"), self._tz)) is not None
            and start <= d <= today
        ]
        data["sleep_n"] = len(in_win)
        if in_win:
            data["sleep_avg"] = sum(s["row"]["hours"] for s in in_win) / len(in_win)
            vals = [s["score"] for s in in_win if s["score"] is not None]
            data["sleep_score_avg"] = sum(vals) / len(vals) if vals else None

        wk = self._days_of(self.db.get_workouts(9), start, today)
        data["workouts"] = len(wk)
        data["active_days"] = len({d for d, _ in wk})

        wt = sorted(self._days_of(self.db.get_weight(9), start, today), key=lambda x: x[1]["logged_at"])
        data["weight_n"] = len(wt)
        if wt:
            data["weight_first"] = wt[0][1]["weight_kg"]
            data["weight_last"] = wt[-1][1]["weight_kg"]

        goal_row = self.db.get_goal("water_ml")
        goal = float(goal_row["target_value"]) if goal_row else _schedule.DEFAULT_WATER_GOAL_ML
        by_day = {d: v for d, v in self._water_by_day(9).items() if start <= d <= today}
        data["water_goal_ml"] = goal
        data["water_days_logged"] = len(by_day)
        data["water_days_met"] = sum(1 for v in by_day.values() if v >= goal)

        steps = [
            r for r in self.db.get_steps(9)
            if start.isoformat() <= r["day"] <= today.isoformat()
        ]
        data["steps_days"] = len(steps)
        if steps:
            data["steps_avg"] = sum(r["steps"] for r in steps) / len(steps)

        moods = self._days_of(self.db.get_mood(9), start, today)
        data["mood_n"] = len(moods)
        if moods:
            common = Counter(str(r["mood"]).strip().lower() for _, r in moods).most_common(1)
            data["mood_label"] = common[0][0] if common else None
        return data

    def weekly_summary_text(self, now: Optional[datetime] = None) -> tuple[str, bool]:
        """(summary text, whether there was any data in the window).

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            tuple[str, bool]: (summary text, whether there was any data in the window).
        """
        data = self._weekly_data(now)
        has_data = any(
            data.get(k) for k in
            ("sleep_n", "workouts", "weight_n", "water_days_logged", "steps_days", "mood_n")
        )
        return _insights.build_weekly_summary(data), has_data

    def _get_weekly_summary(self, entities: dict, now: Optional[datetime] = None) -> dict:
        """Say how your week was.

        Say, for example: "give me my weekly health summary".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            text, has_data = self.weekly_summary_text(now)
        except Exception:
            logger.exception("_get_weekly_summary failed.")
            return _err("I couldn't build your weekly summary right now.")
        if not has_data:
            return _ok("Nothing logged in the last 7 days, so there's nothing to summarise yet.",
                       data={"has_data": False}, confidence=0.9)
        return _ok(text, data={"has_data": True}, confidence=0.9)

    def check_weekly_summary(self, now: Optional[datetime] = None) -> Optional[str]:
        """Heartbeat hook: the summary once per ISO week, else None.

        The sent-marker lives in the DB so it survives restarts (no double
        send after a reboot, no skipped week).

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            Optional[str]: The text.
        """
        wc = self._cfg_section("weekly_summary")
        if wc.get("enabled") is False:
            return None
        try:
            n = self._now(now)
            last = self.db.get_state("weekly_summary_sent")
            if not _schedule.weekly_due(
                n, last, weekday=int(wc.get("weekday", 6)), hour=int(wc.get("hour", 18))
            ):
                return None
            text, has_data = self.weekly_summary_text(n)
            if not has_data:
                return None
            self.db.set_state("weekly_summary_sent", _schedule.iso_week_key(n.date()))
            return text
        except Exception:
            logger.exception("check_weekly_summary failed.")
            return None

    # ------------------------------------------------------------------
    # Goal pace
    # ------------------------------------------------------------------

    def _parse_deadline(self, entities: dict) -> tuple[Optional[str], Optional[str]]:
        """Read a deadline; the second value is a question when it isn't clear.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            tuple[Optional[str], Optional[str]]: The parsed deadline.
        """
        today = self._now().date()
        raw = str(entities.get("deadline") or "").strip()
        query = str(entities.get("raw_query") or "")
        found: Optional[date] = None
        for text in (raw, query):
            m = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
            if m:
                try:
                    found = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                except ValueError:
                    return None, "That deadline isn't a valid date. Try YYYY-MM-DD."
                break
            m = re.search(r"\b(?:in|within)\s+(\d+)\s*(day|week|month)s?\b", text, re.I)
            if m:
                n, unit = int(m.group(1)), m.group(2).lower()
                found = today + timedelta(days=n * {"day": 1, "week": 7, "month": 30}[unit])
                break
        if found is None:
            return None, None
        if found <= today:
            return None, "That deadline is already in the past. What date should I use?"
        return found.isoformat(), None

    def _weight_pace(self, now: Optional[datetime] = None) -> Optional[dict[str, Any]]:
        """Work out whether your weight moves towards the goal in time.

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            Optional[dict[str, Any]]: What was collected, with ``str`` keys. None if ``not goal or
                not latest``.
        """
        goal = self.db.get_goal("weight_target")
        latest = self.db.latest_weight()
        if not goal or not latest:
            return None
        today = self._now(now).date()
        points = []
        for row in self.db.get_weight(28):
            d = _insights.local_date(row.get("logged_at"), self._tz)
            if d is not None:
                points.append(((d - today).days, float(row["weight_kg"])))
        slope = None
        if len(points) >= 2 and (max(p[0] for p in points) - min(p[0] for p in points)) >= 7:
            slope = _insights.linear_slope(points)
        days_left = None
        if goal.get("deadline"):
            try:
                days_left = (date.fromisoformat(goal["deadline"]) - today).days
            except ValueError:
                days_left = None
        pace = _insights.goal_pace(
            latest["weight_kg"], goal["target_value"], slope,
            start=goal.get("start_value"), days_left=days_left,
        )
        pace["deadline"] = goal.get("deadline")
        pace["today"] = today
        return pace

    def _pace_text(self, pace: dict[str, Any]) -> str:
        """Say how the weight goal is going, and warn when the pace isn't healthy.

        Args:
            pace (dict[str, Any]): How far you are and how far you should be.

        Returns:
            str: The finished text.
        """
        unit = self._weight_unit()
        conv = (lambda kg: kg / _KG_PER_LB) if unit == "lb" else (lambda kg: kg)
        cur, tgt = conv(pace["current"]), conv(pace["target"])
        status = pace["status"]
        if status == "reached":
            return f"Weight goal: you're at your target ({tgt:.1f} {unit}; now {cur:.1f} {unit})."
        direction = "to lose" if pace["remaining"] < 0 else "to gain"
        text = (
            f"Weight goal: {cur:.1f} {unit} now, target {tgt:.1f} {unit} — "
            f"{abs(cur - tgt):.1f} {unit} {direction}."
        )
        if pace["progress_pct"] is not None:
            text += f" About {pace['progress_pct']:.0f}% of the way from where you started."
        rate = pace["rate_per_day"]
        if rate is not None:
            text += f" Recent trend: {conv(rate) * 7:+.2f} {unit}/week."
        if status == "no_trend":
            text += (
                " I don't have a trend yet — weigh in on a few different days "
                "across at least a week."
            )
        elif status == "moving_away":
            text += " Your recent trend is heading away from the target rather than toward it."
        elif status == "steady_no_deadline":
            eta = pace["today"] + timedelta(days=pace["eta_days"])
            text += f" At that pace you'd arrive in about {pace['eta_days']} days (around {eta.isoformat()})."
        elif status in ("on_pace", "behind"):
            eta = pace["today"] + timedelta(days=pace["eta_days"] or 0)
            if status == "on_pace":
                text += (
                    f" At that pace you'd arrive in about {pace['eta_days']} days "
                    f"(around {eta.isoformat()}), before your {pace['deadline']} deadline."
                )
            else:
                text += (
                    f" At that pace you'd arrive around {eta.isoformat()}, after your "
                    f"{pace['deadline']} deadline."
                    if pace["eta_days"] else
                    f" You're behind pace for your {pace['deadline']} deadline."
                )
        # Wellbeing guardrails: never cheer fast change, and flag a deadline
        # that would require it.
        weekly_kg = abs(rate) * 7 if rate is not None else 0.0
        req_kg = abs(pace["required_per_day"]) * 7 if pace.get("required_per_day") else 0.0
        if weekly_kg > _FAST_WEIGHT_CHANGE_KG_WEEK:
            text += (
                " That's a faster rate of change than is usually advised, so rather than "
                "pushing further it's worth checking in with a doctor or dietitian."
            )
        elif req_kg > _FAST_WEIGHT_CHANGE_KG_WEEK:
            text += (
                " Your deadline would need more than about 1 kg a week, which is faster "
                "than is generally recommended — consider moving the date."
            )
        return text

    def _get_goal_pace(self, entities: dict, now: Optional[datetime] = None) -> dict:
        """Answer how your health goals are going.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            pace = self._weight_pace(now)
            goals = [g for g in self.db.get_all_goals() if g["goal_type"] != "weight_target"]
        except Exception:
            logger.exception("_get_goal_pace failed.")
            return _err("I couldn't work out your goal pace right now.")
        if pace is None:
            if self.db.get_goal("weight_target"):
                return _clarify("You have a weight goal but no weight logged yet. What do you weigh right now?")
            return _ok(
                "I can work out pace for a weight goal. Try \"set a weight goal of "
                "68 kg by 2026-12-31\".",
                data={"pace": None}, confidence=0.85,
            )
        lines = [self._pace_text(pace)]
        if goals:
            lines.append("Other goals:")
            lines += [f"  {self._format_goal_progress(g)[0]}" for g in goals]
        data = {k: v for k, v in pace.items() if k != "today"}
        return _ok("\n".join(lines), data=data, confidence=0.9)

    def check_goal_pace_reminder(self, now: Optional[datetime] = None) -> Optional[str]:
        """Heartbeat hook. Off unless ``goal_reminders.every_days`` > 0.

        Off by default on purpose: nudges about weight are sensitive, so the
        user opts in and chooses the cadence.

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            Optional[str]: The text. None when there is nothing to give.
        """
        gc = self._cfg_section("goal_reminders")
        try:
            every = int(gc.get("every_days", 0)) if gc.get("enabled", False) else 0
        except (TypeError, ValueError):
            every = 0
        if every <= 0:
            return None
        try:
            n = self._now(now)
            if not _schedule.every_n_days_due(
                n.date(), self.db.get_state("goal_pace_sent"), every
            ):
                return None
            pace = self._weight_pace(n)
            if pace is None or pace["status"] == "no_trend":
                return None
            self.db.set_state("goal_pace_sent", n.date().isoformat())
            return "Goal check-in: " + self._pace_text(pace)
        except Exception:
            logger.exception("check_goal_pace_reminder failed.")
            return None

    # ------------------------------------------------------------------
    # Pain / injury
    # ------------------------------------------------------------------

    def _log_pain(self, entities: dict, now: Optional[datetime] = None) -> dict:
        """Answer requests such as "my left knee hurts, 4 out of 10".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw_query = str(entities.get("raw_query") or "")
        notes = str(entities.get("notes") or raw_query).strip()
        area = str(
            entities.get("area") or entities.get("body_part")
            or entities.get("location") or _insights.guess_body_area(raw_query) or ""
        ).strip().lower()
        raw_sev = entities.get("severity")
        if raw_sev is None:
            raw_sev = entities.get("level") if entities.get("level") is not None else entities.get("intensity")
        if raw_sev is None:
            m = re.search(r"(\d{1,2})\s*(?:/|out of)\s*10", raw_query)
            raw_sev = m.group(1) if m else None

        if not area:
            return _clarify("Which part of your body is it, and how bad is it from 0 to 10?")
        sev = _extract_number(raw_sev, signed=True) if raw_sev is not None else None
        if sev is None:
            return _clarify(f"How bad is the {area} pain, from 0 (none) to 10 (worst)?")
        if not (0 <= sev <= 10):
            return _clarify("Please rate it from 0 (none) to 10 (worst).")
        sev_i = int(round(sev))

        flags = _insights.red_flags(f"{raw_query} {notes}")
        try:
            self.db.log_pain(area, sev_i, notes or None)
            rows = self.db.get_pain(60, area=area)
        except Exception:
            logger.exception("_log_pain: DB operation failed.")
            return _err("I couldn't save that right now.")

        today = self._now(now).date()
        summ = next(iter(_insights.pain_summary(rows, self._tz, today)), None)
        text = f"Logged {area} pain at {sev_i}/10."
        if summ and summ["trend"] != "not_enough_data":
            text += (
                f" Over the last week it averaged {summ['avg_recent']:g} vs "
                f"{summ['avg_prior']:g} the week before ({summ['trend']})."
            )
        else:
            text += " Keep logging for a week or two and I can show you a trend."
        advice = _insights.clinician_advice(summ) if summ else None
        if flags:
            text += (
                f" What you described ({', '.join(flags)}) can be a sign of something "
                "that needs prompt medical attention — please contact a doctor or "
                "urgent care, or emergency services if it's severe or getting worse fast."
            )
        elif advice:
            text += " " + advice
        text += " I can keep track of this, but I can't diagnose it."
        return _ok(text,
                   data={"area": area, "severity": sev_i, "red_flags": flags,
                         "clinician_advised": bool(flags or advice)},
                   confidence=0.9)

    def _get_pain_trend(self, entities: dict, now: Optional[datetime] = None) -> dict:
        """Say how your pain developed, by part of the body.

        Say, for example: "how is my knee pain trending".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            rows = self.db.get_pain(60)
        except Exception:
            logger.exception("_get_pain_trend: DB read failed.")
            return _err("I couldn't read your pain log right now.")
        if not rows:
            return _ok("No pain logged yet. Try \"my left knee hurts, 4 out of 10\".",
                       data={"areas": []}, confidence=0.9)
        area = str(entities.get("area") or entities.get("body_part")
                   or _insights.guess_body_area(entities.get("raw_query")) or "").lower()
        today = self._now(now).date()
        summaries = _insights.pain_summary(rows, self._tz, today)
        if area:
            summaries = [s for s in summaries if area in s["area"]] or summaries
        lines = ["Pain log (last 60 days):"]
        advice_lines = []
        for s in summaries[:6]:
            if s["trend"] == "not_enough_data":
                trend = f"not enough data for a weekly trend yet ({s['n']} entr{'y' if s['n'] == 1 else 'ies'})"
            else:
                trend = (
                    f"last 7 days averaged {s['avg_recent']:g}, previous 7 days "
                    f"{s['avg_prior']:g} — {s['trend']}"
                )
            lines.append(f"- {s['area']}: latest {s['latest']:g}/10 on {s['latest_date']}; {trend}.")
            adv = _insights.clinician_advice(s)
            if adv:
                advice_lines.append(adv)
        lines += advice_lines
        lines.append("I track what you log; I can't diagnose anything.")
        return _ok("\n".join(lines), data={"areas": summaries}, confidence=0.9)

    # ------------------------------------------------------------------
    # Step import (partial: layouts documented, real exports untested)
    # ------------------------------------------------------------------

    def _import_steps(self, entities: dict) -> dict:
        """Answer requests such as "import my steps".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        folder = self._config.get("import_dir")
        if not folder:
            return _ok(
                "Step import isn't set up. Point `apollo.import_dir` in your config at "
                "a folder holding your CSV/JSON step export, then ask again.",
                data={"configured": False}, confidence=0.9,
            )
        base = Path(str(folder)).expanduser().resolve()
        if not base.is_dir():
            return _ok(f"The import folder ({base}) doesn't exist.",
                       data={"configured": True, "found": False}, confidence=0.9)

        name = entities.get("file") or entities.get("filename") or entities.get("path")
        files: list[Path] = []
        if name:
            # Basename only, resolved inside the import folder: a path from a
            # chat message must never reach outside it.
            cand = (base / Path(str(name)).name).resolve()
            if cand.parent != base or not cand.is_file():
                return _ok(f"I can't find '{Path(str(name)).name}' in the import folder.",
                           data={"found": False}, confidence=0.9)
            files = [cand]
        else:
            for p in base.iterdir():
                try:
                    rp = p.resolve()
                    if rp.parent == base and rp.is_file() and rp.suffix.lower() in _IMPORT_SUFFIXES:
                        files.append(rp)
                except OSError:
                    continue
            files = sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)[:20]
        if not files:
            return _ok("No step exports in the import folder (I read .csv, .json, .zip "
                       "and Health Connect .db files).",
                       data={"files": 0}, confidence=0.9)

        totals = Counter()
        for path in files:
            try:
                if path.stat().st_size > _import_size_cap(path):
                    totals["skipped_files"] += 1
                    continue
                days, skipped = _parse_steps_file(path, self._tz)
            except Exception:
                logger.exception("_import_steps: failed to parse %s", path.name)
                totals["skipped_files"] += 1
                continue
            totals["skipped_rows"] += skipped
            for day, steps in days.items():
                totals[self.db.upsert_steps(day, steps, source=path.name)] += 1
        text = (
            f"Imported steps from {len(files)} file(s): {totals['inserted']} new day(s), "
            f"{totals['updated']} updated, {totals['unchanged']} unchanged."
        )
        if totals["skipped_rows"]:
            text += f" Skipped {totals['skipped_rows']} row(s) with no readable date or step count."
        if totals["skipped_files"]:
            text += f" Couldn't read {totals['skipped_files']} file(s) (too large or unrecognised layout)."
        if not (totals["inserted"] or totals["updated"] or totals["unchanged"]):
            text += (" Expected a date column and a steps column, a Google Fit (Takeout) export, "
                     "or a Health Connect export (docs/OPERATIONS.md lists the layouts).")
        return _ok(text, data=dict(totals), confidence=0.85)

    # ------------------------------------------------------------------
    # Habit vs mood (reads Artemis history)
    # ------------------------------------------------------------------



    # ------------------------------------------------------------------
    # Burnout signals
    # ------------------------------------------------------------------


    def burnout_assessment(self, now: Optional[datetime] = None) -> dict[str, Any]:
        """Combine this week's sleep and mood into health-only strain signals.

        Signals that need other modules' data (habit completions, spending,
        schedule load) are added by the Oracle's cross-domain burnout risk.

        Returns ``{"level": low|watch|elevated|None, "signals": [...],
        "sources": [...], "n_sources": int}``. ``level`` is None (not enough
        data) unless at least two sources had data. Signals are things worth
        a look, never a diagnosis.

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            dict[str, Any]: A dictionary with ``level``, ``signals``, ``sources``, ``n_sources``,
                ``sleep_days``, ``mood_days``, ``score`` and ``avg_sleep_hours``.
        """
        n = self._now(now)
        today = n.date()
        signals: list[dict[str, Any]] = []
        sources: list[str] = []
        avg_sleep: Optional[float] = None

        # Sleep (Apollo)
        sleep = self._days_of(self.db.get_sleep(9), today - timedelta(days=6), today)
        if len(sleep) >= 3:
            sources.append("sleep")
            avg = sum(r["hours"] for _, r in sleep) / len(sleep)
            avg_sleep = round(avg, 2)
            if avg < _LOW_SLEEP_THRESHOLD:
                signals.append({"source": "sleep", "weight": 1.0,
                                "text": f"sleep averaged {avg:.1f} h over {len(sleep)} nights this week"})
            scored = [s["score"] for s in self._sleep_scores(list(reversed(self.db.get_sleep(9))))
                      if s["score"] is not None]
            if len(scored) >= 3 and sum(scored[-7:]) / len(scored[-7:]) < 50 and avg >= _LOW_SLEEP_THRESHOLD:
                signals.append({"source": "sleep", "weight": 0.5,
                                "text": "sleep quality scores have been low even if duration looks okay"})

        # Mood (Apollo)
        mood_days = _insights.daily_mood(self.db.get_mood(9), self._tz)
        recent = [v for d, v in mood_days.items() if today - timedelta(days=6) <= d <= today]
        if len(recent) >= 3:
            sources.append("mood")
            m = sum(recent) / len(recent)
            if m <= -1.0:
                signals.append({"source": "mood", "weight": 1.5,
                                "text": f"logged mood has been low on most days (average {m:+.1f} on a -2 to +2 scale)"})
            elif m <= -0.5:
                signals.append({"source": "mood", "weight": 1.0,
                                "text": f"logged mood has leaned low this week (average {m:+.1f})"})


        level: Optional[str]
        total = sum(s["weight"] for s in signals)
        if len(sources) < 2:
            level = None
        elif total >= 2.5:
            level = "elevated"
        elif total >= 1.0:
            level = "watch"
        else:
            level = "low"
        return {"level": level, "signals": signals, "sources": sources,
                "n_sources": len(sources), "sleep_days": len(sleep), "mood_days": len(recent), "score": total, "avg_sleep_hours": avg_sleep}

    def _burnout_text(self, res: dict[str, Any], sustained: bool = False) -> str:
        """Say what the signs of overload are, and advise a professional when they last.

        Args:
            res (dict[str, Any]): What was worked out.
            sustained (bool): Whether it has been like that three weeks in a row. Defaults to
                ``False``.

        Returns:
            str: The finished text.
        """
        if res["level"] is None:
            return (
                "I can't say much yet — I need both sleep and mood logged, on at least 3 days each of the past week. "
                f"So far I have sleep for {res.get('sleep_days', 0)} and mood for {res.get('mood_days', 0)}. Keep logging and check again."
            )
        head = {
            "low": "Nothing stands out this week across "
                   + ", ".join(res["sources"]) + ".",
            "watch": "A couple of signals are worth a look this week:",
            "elevated": "Several signals are pointing the same way this week:",
        }[res["level"]]
        lines = [head]
        lines += [f"- {s['text']}" for s in res["signals"]]
        lines.append(
            "These are patterns in what you've logged, not a diagnosis, and they "
            "can have ordinary explanations."
        )
        if sustained:
            lines.append(
                "This has looked elevated for several weeks running. It could be worth "
                "talking it over with someone you trust or a health professional."
            )
        return "\n".join(lines)

    def _burnout_check(self, entities: dict, now: Optional[datetime] = None) -> dict:
        """Say whether you are doing too much.

        Say, for example: "am I burning out".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            res = self.burnout_assessment(now)
        except Exception:
            logger.exception("_burnout_check failed.")
            return _err("I couldn't put that together right now.")
        return _ok(self._burnout_text(res), data=res, confidence=0.85)

    def check_burnout(self, now: Optional[datetime] = None) -> Optional[str]:
        """Heartbeat hook: weekly; only speaks up for watch/elevated.

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            Optional[str]: The text. None when there is nothing to give.
        """
        bc = self._cfg_section("burnout")
        if bc.get("enabled") is False:
            return None
        try:
            n = self._now(now)
            if not _schedule.weekly_due(n, self.db.get_state("burnout_checked"),
                                        weekday=int(bc.get("weekday", 6)),
                                        hour=int(bc.get("hour", 19))):
                return None
            res = self.burnout_assessment(n)
            self.db.set_state("burnout_checked", _schedule.iso_week_key(n.date()))
            try:
                history = json.loads(self.db.get_state("burnout_history") or "[]")
            except ValueError:
                history = []
            history = (history + [res["level"]])[-4:]
            self.db.set_state("burnout_history", json.dumps(history))
            if res["level"] not in ("watch", "elevated"):
                return None
            sustained = len(history) >= 3 and all(h == "elevated" for h in history[-3:])
            return "Weekly check-in: " + self._burnout_text(res, sustained)
        except Exception:
            logger.exception("check_burnout failed.")
            return None

    # ------------------------------------------------------------------
    # hooks: read-only mood and rest signals for other modules
    # ------------------------------------------------------------------

    def query_mood_days(self, params: dict) -> dict[str, float]:
        """Mean logged mood per day (-2 to +2), for other modules through the Query Port (the Oracle).

        Days are local calendar days, matching Artemis's habit dates.

        Args:
            params (dict): What to ask for.

        Returns:
            dict[str, float]: ISO date to mean mood.
        """
        days = _insights.daily_mood(self.db.get_mood(int(params.get("rows") or 120)), self._tz)
        return {d.isoformat(): v for d, v in days.items()}

    def query_daily_metrics(self, params: dict) -> dict[str, dict[str, float]]:
        """Daily sleep, water, steps, workout minutes and mood, for other modules (the Oracle).

        Args:
            params (dict): What to ask for.

        Returns:
            dict[str, dict[str, float]]: Metric to ISO date to value.
        """
        from .routine import _day, daily_series
        days = max(1, min(730, int(params.get("days") or 120)))
        out = {k: {d.isoformat(): v for d, v in rows} for k, rows in daily_series(self.db, days).items() if k != "weight"}
        moved: dict[str, float] = {}
        for w in self.db.get_workouts(days):
            d = _day(w.get("logged_at"))
            if d:
                moved[d.isoformat()] = moved.get(d.isoformat(), 0.0) + float(w.get("duration") or 0)
        return {**out, "workout": moved, "mood": self.query_mood_days({"rows": days * 3})}

    def query_health_signals(self, params: dict) -> dict[str, Any]:
        """This week's health-only strain signals (sleep and mood), for other modules (the Oracle).

        Args:
            params (dict): Unused.

        Returns:
            dict[str, Any]: As :meth:`burnout_assessment`.
        """
        return self.burnout_assessment()

    @property
    def regimen(self):
        """Your regimen (modules/apollo/routine.py), stored in Apollo's database; created on first use.

        Returns:
            Your regimen (modules/apollo/routine.py), stored in Apollo's database; created on first
                use.
        """
        if getattr(self, "_regimen", None) is None:
            from .routine import Regimen
            self._regimen = Regimen(self.db)
        return self._regimen

    def _baselines(self, entities: dict) -> dict:
        """What's normal for you: each metric's usual range, and whether the latest value is outside it.

        Say, for example: "what is normal for me".

        Args:
            entities (dict): Unused.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from .routine import baselines_report
        text, data = baselines_report(self.db)
        return _ok(text, data=data, confidence=0.9 if data else 0.6)

    def _regimen_add(self, entities: dict) -> dict:
        """Add something to your regimen, and ask Chronos for a reminder on that schedule.

        Say, for example: "add knee stretches to my regimen every morning".

        Args:
            entities (dict): ``name`` and ``schedule`` ("every morning", "3 times a week").

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw = str(entities.get("raw_query") or "")
        name = str(entities.get("name") or entities.get("item") or "").strip()
        schedule = str(entities.get("schedule") or "").strip()
        if not name:
            m = re.search(r"(?:add|start|put)\s+(.+?)\s+(?:to|in|on)\s+my\s+(?:regimen|routine)", raw, re.I)
            name = m.group(1).strip() if m else ""
        if not schedule:
            m = re.search(r"\b(every\s+\w+(?:\s+at\s+[\w:]+)?|daily|twice a day|weekdays|\d+\s*(?:x|times)\s*a\s*week)\b",
                          raw, re.I)
            schedule = m.group(1) if m else "daily"
        if not name:
            return _clarify("What should I add to your regimen?")
        item = self.regimen.add(name, schedule)
        res = self.actions.request("set_reminder", {"task": name, "raw_query": f"remind me to {name} {schedule}"},
                                   label=f"remind you: {name}")
        note = " I've asked Chronos to remind you." if res else " Reminders aren't available, so I didn't set one."
        return _ok(f"Added {name} ({schedule}) to your regimen.{note}", data={"item": item})

    def _regimen_log(self, entities: dict) -> dict:
        """Record that you did a regimen item ("did my knee stretches").

        Say, for example: "did my knee stretches".

        Args:
            entities (dict): ``name``. Optional; matched from the words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        words = str(entities.get("name") or entities.get("raw_query") or "")
        item = self.regimen.match(words)
        if item is None:
            names = ", ".join(i["name"] for i in self.regimen.items()) or "nothing yet"
            return _clarify(f"Which one? Your regimen: {names}.")
        self.regimen.log(item["name_key"])
        return _ok(f"Logged {item['name']}.", data={"item": item["name"]})

    def _regimen_status(self, entities: dict) -> dict:
        """How consistently you've kept your regimen over the last two weeks.

        Say, for example: "how am I doing with my regimen".

        Args:
            entities (dict): Unused.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        rows = self.regimen.adherence(date.today())
        if not rows:
            return _ok("Your regimen is empty. Add something with \"add knee stretches to my regimen every morning\".",
                       data={"items": []}, confidence=0.8)
        lines = [f"- {r['name']} ({r['schedule']}): {r['done']} of {r['expected']} ({r['rate']:.0%})" for r in rows]
        return _ok("Your regimen, last two weeks:\n" + "\n".join(lines), data={"items": rows})

    def _artemis_history(self) -> Optional[dict[str, dict[str, Any]]]:
        """Return Artemis's habit history, asked through the Query Port (Artemis owns habits).

        Returns:
            Optional[dict[str, dict[str, Any]]]: Habit name to its history, or None when Artemis isn't available.
        """
        return self.queries.ask("artemis", "habit_history", {}, default=None)

    def _habit_mood_correlation(self, entities: dict, now: Optional[datetime] = None) -> dict:
        """Ask the Oracle, which now owns cross-module correlations, how habits and mood go together.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            now (Optional[datetime]): Unused; the Oracle uses its own clock.

        Returns:
            dict: The Oracle's response, or a short explanation when it isn't available.
        """
        res = self.actions.request("oracle_habit_mood_correlation", dict(entities or {}),
                                   label="habit and mood correlation")
        if res is None:
            return _ok("Habit and mood links are worked out by the Oracle, which isn't available right now.",
                       data={}, confidence=0.3)
        return res

    def _pluto_db(self) -> Optional[Any]:
        """Kept for older callers; Apollo no longer reaches into Pluto's database.

        Spending signals come from Pluto's ``spend_spike`` and ``month_spending`` queries instead.

        Returns:
            Optional[Any]: Always None.
        """
        return None

    def on_food_detected(self, envelope: dict) -> None:
        """Offer to log a meal Iris saw in a photo (``food.detected``). Nothing is logged until you approve.

        Args:
            envelope (dict): The event envelope.
        """
        p = envelope.get("payload") or {}
        food = str(p.get("food") or "").strip()
        if not food or float(p.get("confidence") or 0) < 0.4:
            return
        self.actions.propose(f"Log {food} as a meal", [{"intent": "apollo_log_meal", "args": {"food": food}}])

    def query_allergies(self, params: dict) -> list[str]:
        """The allergies in your medical file, for whoever suggests food.

        Args:
            params (dict): Unused.

        Returns:
            list[str]: One ``allergy: ...`` each.
        """
        from modules.apollo.care_skills import file_
        try:
            return [f"allergy: {r['name']}" for r in file_().all("record") if r.get("sort") == "allergy"]
        except Exception:
            logger.debug("the medical file can't be read", exc_info=True)
            return []

    def query_food_check(self, params: dict) -> dict:
        """What your health says about a dish: allergies, cautions, nutrients, and what is left of today's calorie goal.

        Args:
            params (dict): ``items``, ``serves`` and ``title``; see ``table_skills.judge``.

        Returns:
            dict: The findings.
        """
        from modules.apollo.table_skills import judge
        return judge(self, params)

    def query_recent_mood(self, params: dict) -> Optional[dict[str, Any]]:
        """The latest logged mood, for other modules through the Query Port (Dionysus's mood-aware picks).

        Args:
            params (dict): What to ask for.

        Returns:
            Optional[dict[str, Any]]: As :meth:`recent_mood_context`, or None when nothing was logged.
        """
        return self.recent_mood_context(hours=int(params.get("hours") or 48))

    def recent_mood_context(
        self, now: Optional[datetime] = None, hours: int = 48
    ) -> Optional[dict[str, Any]]:
        """Latest logged mood (within *hours*) and whether recent moods are low.

        Used by Dionysus so recommendations can reflect how the user has said
        they feel, only when they gave no mood of their own.

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.
            hours (int): How many hours. Defaults to ``48``.

        Returns:
            Optional[dict[str, Any]]: A dictionary with ``mood``, ``score`` and ``low_trend``. None
                when there is nothing to give.
        """
        try:
            rows = self.db.get_mood(7)
        except Exception:
            return None
        if not rows:
            return None
        n = self._now(now)
        latest = rows[0]
        ts = _insights.parse_ts(latest.get("logged_at"))
        if ts is None or (n - ts.astimezone(self._tz)) > timedelta(hours=hours):
            return None
        scores = [s for s in (_insights.mood_score(r["mood"]) for r in rows[:5]) if s is not None]
        low_trend = len(scores) >= 3 and sum(1 for s in scores if s < 0) >= 3
        return {
            "mood": str(latest["mood"]).strip(),
            "score": _insights.mood_score(latest["mood"]),
            "low_trend": low_trend,
        }

    def rest_signals(self, now: Optional[datetime] = None) -> list[dict[str, Any]]:
        """Signals that say 'rest' (weighted), for the consensus layer.

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            list[dict[str, Any]]: Signals that say 'rest' (weighted), for the consensus layer.
        """
        n = self._now(now)
        today = n.date()
        out: list[dict[str, Any]] = []
        try:
            sleep = self._days_of(self.db.get_sleep(5), today - timedelta(days=2), today)
            if sleep:
                avg = sum(r["hours"] for _, r in sleep) / len(sleep)
                if avg < _LOW_SLEEP_THRESHOLD:
                    out.append({"direction": "rest", "weight": 1.0, "source": "apollo",
                                "reason": f"you've averaged {avg:.1f}h of sleep over the last few nights"})
            ctx = self.recent_mood_context(n)
            if ctx and ctx["score"] is not None:
                if ctx["score"] <= -1:
                    out.append({"direction": "rest", "weight": 1.0, "source": "apollo",
                                "reason": f"your latest logged mood was '{ctx['mood']}'"})
                elif ctx["low_trend"]:
                    out.append({"direction": "rest", "weight": 0.5, "source": "apollo",
                                "reason": "your last few logged moods have leaned low"})
        except Exception:
            logger.exception("rest_signals failed.")
        return out

    # ------------------------------------------------------------------
    # Dashboard data + Moods tab rows
    # ------------------------------------------------------------------

    def mood_entries(self, days: int = 60) -> list[dict[str, Any]]:
        """Mood rows enriched with a score/valence and the field names the
        Moods tab reads (``timestamp``, ``valence``).

        Args:
            days (int): Number of days. Defaults to ``60``.

        Returns:
            list[dict[str, Any]]: Mood rows enriched with a score/valence and the field names the
                Moods tab reads (``timestamp``, ``valence``).
        """
        out = []
        for row in self.db.get_mood(days):
            score = _insights.mood_score(row.get("mood"))
            out.append({**row, "timestamp": row.get("logged_at"),
                        "score": score, "valence": _insights.mood_valence(score)})
        return out

    def dashboard_data(self, days: int = 30, now: Optional[datetime] = None) -> dict[str, Any]:
        """All the series the Health tab charts, keyed by section.

        Args:
            days (int): Number of days. Defaults to ``30``.
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            dict[str, Any]: A dictionary with ``days``, ``units``, ``sleep``, ``weight``, ``water``,
                ``mood``, ``streaks`` and ``steps``.
        """
        days = max(7, min(int(days), 180))
        today = self._now(now).date()
        start = today - timedelta(days=days - 1)
        unit = self._weight_unit()

        sleep_asc = list(reversed(self.db.get_sleep(days + 7)))
        sleep = []
        for s in self._sleep_scores(sleep_asc):
            d = _insights.local_date(s["row"].get("logged_at"), self._tz)
            if d is not None and start <= d <= today:
                sleep.append({"date": d.isoformat(), "hours": s["row"]["hours"],
                              "score": s["score"], "bed_time": s["row"].get("bed_time"),
                              "wake_time": s["row"].get("wake_time")})

        weight_by_day: dict[date, float] = {}
        for row in sorted(self.db.get_weight(days), key=lambda r: r["logged_at"]):
            d = _insights.local_date(row["logged_at"], self._tz)
            if d is not None:
                weight_by_day[d] = row["weight_kg"]
        weight = [{"date": d.isoformat(), "value": round(_kg_to_unit(v, unit), 2)}
                  for d, v in sorted(weight_by_day.items())]

        goal_row = self.db.get_goal("water_ml")
        goal = float(goal_row["target_value"]) if goal_row else _schedule.DEFAULT_WATER_GOAL_ML
        water = [{"date": d.isoformat(), "ml": round(v), "goal_ml": goal}
                 for d, v in sorted(self._water_by_day(days).items()) if start <= d <= today]

        mood_days = _insights.daily_mood(self.db.get_mood(days), self._tz)
        mood = [{"date": d.isoformat(), "score": round(v, 2)}
                for d, v in sorted(mood_days.items()) if start <= d <= today]

        streaks = _insights.type_streaks(
            self.db.get_workouts(400), self._tz, today, _DEFAULT_STREAK_MIN)
        steps = [{"date": r["day"], "steps": r["steps"]}
                 for r in reversed(self.db.get_steps(days))]
        return {
            "days": days, "units": {"weight": unit, "water": self._water_unit()},
            "sleep": sleep, "weight": weight, "water": water, "mood": mood,
            "streaks": streaks, "steps": steps,
        }

    # ------------------------------------------------------------------
    # Private – LLM helper
    # ------------------------------------------------------------------

    def _llm(self, prompt: str) -> str:
        """Call the LLM and return a non-empty stripped response.

        Args:
            prompt (str): Prompt sent to the language model.

        Returns:
            str: The text.

        Raises:
            LLMError: If the LLM returns an empty string.
        """
        from core.repair_shared import shared_llm
        return shared_llm(self, prompt, generate, LLMError)

    # ------------------------------------------------------------------
    # Private – intent handlers
    # ------------------------------------------------------------------

    def _log_workout(self, entities: dict) -> dict:
        """Validate, persist, and generate motivating feedback for a workout.

        Say, for example: "log my workout today".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        spoken_type, spoken_minutes = _parse_workout_text(entities.get("raw_query"))
        type_: str = str(
            entities.get("type")
            or entities.get("workout_type")
            or spoken_type
            or _DEFAULT_WORKOUT_TYPE
        ).strip()

        raw_duration = spoken_minutes or entities.get("duration") or entities.get("minutes")
        if raw_duration is None and entities.get("raw_query"):
            # Ask rather than write down a made-up 30 minutes.
            return _clarify("How many minutes was that? For example: \"log a workout: 5k run, 28 minutes\".")
        duration, err = _parse_duration(raw_duration)
        if err:
            return _clarify(err)

        notes: str = (
            entities.get("notes") or entities.get("raw_query") or ""
        ).strip()

        try:
            self.db.log_workout(type_, duration, notes)
            count = self.db.workout_count(_HEALTH_SUMMARY_DAYS)
            streak = _compute_streak(self.db.workout_dates(_STREAK_LOOKBACK_DAYS))
        except Exception:
            logger.exception("_log_workout: DB operation failed.")
            return _err("I couldn't save your workout right now.")
        # Other modules may react (Artemis ticks off a linked habit); they never call back into Apollo.
        self.events.publish("workout_logged", {"type": str(type_), "minutes": duration})

        try:
            feedback = self._llm(
                _WORKOUT_FEEDBACK_PROMPT.format(
                    type_=type_, duration=duration, notes=notes,
                    count=count, streak=streak,
                )
            )
        except LLMError:
            logger.warning("_log_workout: LLM unavailable; using static response.")
            streak_str = f" That's a {streak}-day streak!" if streak > 1 else ""
            feedback = (
                f"Workout logged — {duration} min of {type_}. "
                f"That's {count} session(s) this week!{streak_str}"
            )

        logger.info(
            "Workout logged: type=%s duration=%d count=%d streak=%d.",
            type_, duration, count, streak,
        )
        return _ok(
            feedback,
            data={
                "type": type_, "duration": duration,
                "weekly_count": count, "streak": streak,
            },
            confidence=0.95,
        )

    def _drop_last_night(self) -> Optional[float]:
        """Take out what was already logged for the same night, so that a correction isn't counted as a second night.

        Returns:
            Optional[float]: The hours that were there, or None.
        """
        today, had = self._now(None).date(), None
        for r in self.db.get_sleep(2):
            try:
                at = datetime.fromisoformat(str(r["logged_at"]).replace("Z", "+00:00"))
            except ValueError:
                continue
            at = at.replace(tzinfo=timezone.utc) if at.tzinfo is None else at
            if at.astimezone().date() == today and not re.search(r"\bnap", str(r.get("notes") or ""), re.I):
                had = float(r["hours"])
                self.db.delete_sleep(int(r["id"]))
        return had

    def _track_sleep(self, entities: dict) -> dict:
        """Validate and persist a sleep entry, or — when no hours were given
        and the phrasing reads as a question ("how did I sleep last
        night?") — report the most recently logged entry instead of
        demanding new data the user isn't offering.

        ``apollo_track_sleep`` is the intent the NLU maps *both* "log 7.5
        hours of sleep" and "how did I sleep last night" to (there's no
        separate query intent), so this handler has to disambiguate the
        two itself rather than always asking for hours to log.

        Optional bed/wake times ("slept 11pm to 6:30am") add a consistency
        component to the 0-100 sleep score. When they're missing the
        reply says so instead of quietly scoring on less.

        Say, for example: "mera 7 hours ka neend track karo" or "I slept 7.5 hours, pretty good
        quality".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw_query: str = entities.get("raw_query") or ""
        bed, wake = self._sleep_times(entities, raw_query)

        raw_hours = entities.get("hours") or entities.get("duration")
        if raw_hours is None and raw_query:
            # Alias-routed requests carry no entities: "track my sleep: 7 hours".
            mh = re.search(r"(?<![\d.])(-?\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hours?)\b", raw_query, re.I)
            if mh and not (bed and wake):
                raw_hours = mh.group(1)
        if raw_hours is None and bed and wake:
            raw_hours = _insights.window_hours(bed, wake)
        if raw_hours is None:
            if _SLEEP_QUERY_RE.search(raw_query):
                return self._report_last_sleep()
            return _clarify(
                "How many hours did you sleep, and how was the quality? "
                "(You can also say e.g. \"11pm to 6:30am\".)"
            )

        hours, err = _parse_hours(raw_hours)
        if err:
            return _clarify(err)

        quality: str = (entities.get("quality") or "").strip()
        notes: str = (entities.get("notes") or raw_query).strip()
        rating = _parse_rating(entities.get("rating"))

        replaced = None
        try:
            if not re.search(r"\bnap(?:ped)?\b|\b(?:also|another|more|again|afternoon|extra)\b", raw_query, re.I):         # one night, one entry
                replaced = self._drop_last_night()
            self.db.log_sleep(
                hours, quality, notes,
                bed_time=bed, wake_time=wake, rating=rating,
            )
            avg = self.db.avg_sleep(_HEALTH_SUMMARY_DAYS)
            recent_asc = list(reversed(self.db.get_sleep(_HEALTH_SUMMARY_DAYS)))
        except Exception:
            logger.exception("_track_sleep: DB operation failed.")
            return _err("I couldn't save your sleep data right now.")

        comment = _sleep_comment(hours)
        if replaced is not None and abs(replaced - hours) > 0.01:
            comment = f"That replaces the {replaced:g} hours I had for last night. {comment}"
        avg_str = f" Your {_HEALTH_SUMMARY_DAYS}-day average is {avg:.1f} hours." if avg else ""
        score = self._score_latest(recent_asc)

        score_str = ""
        if score and score["score"] is not None:
            parts = ", ".join(f"{k} {v}" for k, v in score["components"].items())
            score_str = f" Sleep quality score: {score['score']}/100 ({parts})."
            if not (bed and wake):
                score_str += (
                    " I didn't have bed and wake times for this one, so "
                    "consistency is only counted from nights where you gave them."
                )
            elif "consistency" in score["missing"]:
                score_str += (
                    " Consistency needs bed/wake times from at least 3 nights "
                    "in the past week."
                )

        logger.info("Sleep logged: hours=%.1f quality=%r.", hours, quality)
        return _ok(
            f"Sleep logged — {hours} hours.{avg_str} {comment}{score_str}",
            data={
                "hours": hours, "quality": quality, "avg_7d": avg,
                "bed_time": bed, "wake_time": wake, "rating": rating,
                "quality_score": score["score"] if score else None,
            },
            confidence=0.95,
        )

    def _report_last_sleep(self) -> dict:
        """Answer a "how did I sleep" query from the most recent log entry.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            recent = self.db.get_sleep(_HEALTH_SUMMARY_DAYS)
        except Exception:
            logger.exception("_report_last_sleep: DB read failed.")
            return _err("I couldn't check your sleep log right now.")

        if not recent:
            return _clarify(
                "I don't have any sleep logged yet. How many hours did you "
                "sleep, and how was the quality?"
            )

        latest = recent[0]
        hours = latest.get("hours")
        quality = (latest.get("quality") or "").strip()
        logged_at = (latest.get("logged_at") or "")[:10]

        quality_str = f", quality: {quality}" if quality else ""
        comment = _sleep_comment(hours) if isinstance(hours, (int, float)) else ""

        return _ok(
            f"Your last logged sleep was {hours} hours on {logged_at}{quality_str}. "
            f"{comment}".strip(),
            data={"hours": hours, "quality": quality, "logged_at": logged_at},
            confidence=0.85,
        )

    def _log_weight(self, entities: dict) -> dict:
        """Validate and persist a weight entry, or — when no weight was given
        and the phrasing reads as a question ("what's my weight trend?") —
        report the trend instead. Same log-vs-query pattern as sleep.

        Units: an explicit unit in the message wins; otherwise the
        profile's unit is used. Storage is always kg.

        Say, for example: "I weigh 72.5 kg today" or "log my weight as 154 lbs".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw_weight = entities.get("weight") or entities.get("value")
        if raw_weight is None:
            raw_query: str = entities.get("raw_query") or ""
            if _WEIGHT_QUERY_RE.search(raw_query):
                return self._report_weight_trend()
            return _clarify(
                f"What's your current weight? (I'll assume {self._weight_unit()} "
                "unless you say otherwise.)"
            )

        unit = (
            _explicit_weight_unit(entities.get("unit"))
            or _explicit_weight_unit(entities.get("raw_query"))
            or self._weight_unit()
        )
        weight_kg, err = _parse_weight(raw_weight, unit)
        if err:
            return _clarify(err)

        notes: str = (entities.get("notes") or entities.get("raw_query") or "").strip()

        try:
            self.db.log_weight(weight_kg, notes)
            previous = self.db.previous_weight()
        except Exception:
            logger.exception("_log_weight: DB operation failed.")
            return _err("I couldn't save your weight right now.")

        display_weight = _kg_to_unit(weight_kg, unit)
        delta_str = ""
        if previous:
            delta_kg = weight_kg - previous["weight_kg"]
            delta_str = _weight_delta_comment(delta_kg, unit)

        logger.info("Weight logged: %.2f kg (unit=%s).", weight_kg, unit)
        return _ok(
            f"Weight logged — {display_weight:.1f} {unit}.{delta_str}",
            data={"weight_kg": weight_kg, "unit": unit},
            confidence=0.95,
        )

    def _report_weight_trend(self) -> dict:
        """Answer a "what's my weight trend" query from recent logs.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            recent = self.db.get_weight(_WEIGHT_TREND_DAYS)
        except Exception:
            logger.exception("_report_weight_trend: DB read failed.")
            return _err("I couldn't check your weight log right now.")

        if not recent:
            return _clarify(
                "I don't have any weight logged yet. What's your current weight?"
            )

        unit = self._weight_unit()
        latest = recent[0]["weight_kg"]
        logged_at = (recent[0].get("logged_at") or "")[:10]
        show = lambda kg: f"{_kg_to_unit(kg, unit):.1f} {unit}"  # noqa: E731

        if len(recent) == 1:
            return _ok(
                f"Your last logged weight was {show(latest)} on {logged_at}. "
                "Log a few more entries and I can show you a trend.",
                data={"latest_kg": latest, "logged_at": logged_at},
                confidence=0.85,
            )

        oldest = recent[-1]["weight_kg"]
        delta = latest - oldest
        trend = _trend_word(delta)
        return _ok(
            f"Your weight is {trend} {_kg_to_unit(abs(delta), unit):.1f} {unit} over the last "
            f"{_WEIGHT_TREND_DAYS} days — {show(oldest)} to {show(latest)}. "
            f"Most recent log: {logged_at}.",
            data={
                "latest_kg": latest, "oldest_kg": oldest,
                "delta_kg": round(delta, 2), "logged_at": logged_at,
            },
            confidence=0.9,
        )

    def _log_water(self, entities: dict) -> dict:
        """Validate and persist a hydration entry, or — when no amount was
        given and the phrasing reads as a question ("how much water have I
        had today?") — report today's total instead.

        Units: an explicit unit wins, otherwise the profile's water
        unit applies. Storage stays in ml.

        Say, for example: "I drank 500ml of water" or "I had 2 glasses of water".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw_amount = entities.get("amount") or entities.get("ml")
        glasses = entities.get("glasses")
        said = _spoken_water(entities.get("raw_query"))
        if said is not None:
            # What you actually said beats the model's guess at the number and the unit.
            raw_amount, glasses = said[0], None
            entities = {**entities, "unit": said[1]}

        if raw_amount is None and glasses is None:
            raw_query: str = entities.get("raw_query") or ""
            if _WATER_QUERY_RE.search(raw_query):
                return self._report_water_today()
            return _clarify("How much water did you drink (ml, oz or glasses)?")

        if raw_amount is None and glasses is not None:
            raw_amount = glasses
            unit_hint = "glasses"
        else:
            unit_hint = (
                (entities.get("unit") or "").strip().lower()
                or _explicit_water_unit(entities.get("raw_query"))
                or self._water_unit()
            )

        amount_ml, err = _parse_water(raw_amount, unit_hint)
        if err:
            return _clarify(err)

        unit = self._water_unit()
        try:
            self.db.log_water(amount_ml)
            total_today = self._water_today()
        except Exception:
            logger.exception("_log_water: DB operation failed.")
            return _err("I couldn't save your water intake right now.")

        goal_str = ""
        try:
            goal = self.db.get_goal("water_ml")
        except Exception:
            goal = None
        if goal:
            pct = min(100, round(100 * total_today / goal["target_value"]))
            goal_str = (
                f" That's {pct}% of your "
                f"{_fmt_water(goal['target_value'], unit)} goal."
            )

        logger.info("Water logged: %d ml (today total=%d).", amount_ml, total_today)
        return _ok(
            f"Water logged — {_fmt_water(amount_ml, unit)}. "
            f"Today's total: {_fmt_water(total_today, unit)}.{goal_str}",
            data={"amount_ml": amount_ml, "total_today_ml": total_today},
            confidence=0.95,
        )

    def _report_water_today(self) -> dict:
        """Answer a "how much water have I had today" query.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            total_today = self._water_today()
            goal = self.db.get_goal("water_ml")
        except Exception:
            logger.exception("_report_water_today: DB read failed.")
            return _err("I couldn't check your water log right now.")

        unit = self._water_unit()
        if total_today == 0:
            return _ok(
                "No water logged yet today. Let me know when you have some!",
                data={"total_today_ml": 0},
                confidence=0.9,
            )

        goal_str = ""
        if goal:
            remaining = goal["target_value"] - total_today
            goal_str = (
                f" You're {_fmt_water(remaining, unit)} short of your "
                f"{_fmt_water(goal['target_value'], unit)} goal."
                if remaining > 0
                else " You've hit your daily goal!"
            )

        return _ok(
            f"You've had {_fmt_water(total_today, unit)} of water today.{goal_str}",
            data={"total_today_ml": total_today},
            confidence=0.9,
        )

    def _set_health_goal(self, entities: dict) -> dict:
        """Validate and persist a target for one of the tracked health metrics.

        Weight and water targets are read in the user's unit (explicit unit
        in the message, else the profile's) and stored in kg / ml. A weight
        goal remembers the weight at the time it was set (the baseline for
        goal-pace maths) and can carry an optional deadline. Calorie
        goals are only ever set by the user, and never below a safe floor.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw_query = entities.get("raw_query") or ""
        raw_type = (
            entities.get("goal_type") or entities.get("metric") or raw_query or ""
        )
        goal_type = _normalize_goal_type(raw_type)
        if goal_type is None:
            valid = ", ".join(sorted(_GOAL_TYPE_ALIASES))
            return _clarify(
                f"What kind of goal? I can track: {valid}."
            )

        raw_target = entities.get("target") or entities.get("value")
        target, err = _parse_goal_target(raw_target)
        if err:
            return _clarify(err)

        deadline, derr = self._parse_deadline(entities)
        if derr:
            return _clarify(derr)

        stored = target
        shown = f"{target:g} {_GOAL_LABELS[goal_type]}"
        start_value: Optional[float] = None

        if goal_type == "calories_kcal":
            if target < _MIN_CALORIE_GOAL:
                return _ok(
                    f"I won't set a daily target below {_MIN_CALORIE_GOAL:,} kcal — "
                    "that's too low to be a safe thing to aim for without "
                    "professional guidance. If you're planning to change how "
                    "you eat, a doctor or registered dietitian can set a "
                    "target that fits you.",
                    data={"goal_type": goal_type, "refused": True},
                    confidence=0.9,
                )
        elif goal_type == "weight_target":
            unit = (
                _explicit_weight_unit(entities.get("unit"))
                or _explicit_weight_unit(raw_query)
                or self._weight_unit()
            )
            stored = target * _KG_PER_LB if unit == "lb" else target
            if not (_MIN_WEIGHT_KG <= stored <= _MAX_WEIGHT_KG):
                return _clarify(
                    "That target doesn't look right for a body weight. "
                    "What weight are you aiming for?"
                )
            shown = f"{target:g} {unit} target weight"
            try:
                latest = self.db.latest_weight()
                start_value = latest["weight_kg"] if latest else None
            except Exception:
                start_value = None
        elif goal_type == "water_ml":
            unit = (
                _explicit_water_unit(entities.get("unit"))
                or _explicit_water_unit(raw_query)
                or self._water_unit()
            )
            if unit == "oz":
                stored = target * _ML_PER_OZ
                shown = f"{target:g} oz (about {stored:.0f} ml) of water/day"

        try:
            self.db.set_goal(goal_type, stored, start_value=start_value,
                             deadline=deadline)
        except Exception:
            logger.exception("_set_health_goal: DB operation failed.")
            return _err("I couldn't save that goal right now.")

        deadline_str = f" Deadline: {deadline}." if deadline else ""
        logger.info("Health goal set: type=%s target=%.2f.", goal_type, stored)
        return _ok(
            f"Goal set — {shown}.{deadline_str} I'll track your progress toward this.",
            data={"goal_type": goal_type, "target": stored, "deadline": deadline},
            confidence=0.95,
        )

    def _goal_progress(self) -> dict:
        """Compare current metrics against every active health goal.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            goals = self.db.get_all_goals()
        except Exception:
            logger.exception("_goal_progress: DB read failed.")
            return _err("I couldn't retrieve your goals right now.")

        if not goals:
            return _ok(
                "No health goals set yet. Try: \"set a goal of 4 workouts a "
                "week\" or \"set a sleep goal of 8 hours\".",
                data={"goals": []},
                confidence=0.9,
            )

        lines: list[str] = []
        progress_data: list[dict[str, Any]] = []
        for goal in goals:
            line, entry = self._format_goal_progress(goal)
            lines.append(line)
            progress_data.append(entry)

        progress_detail = "\n".join(f"  {ln}" for ln in lines)

        try:
            commentary = self._llm(
                _GOAL_PROGRESS_PROMPT.format(progress_detail=progress_detail)
            )
        except LLMError:
            logger.warning("_goal_progress: LLM unavailable; using static response.")
            commentary = "Keep going — consistency matters more than any single day."
        if re.search(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b", commentary, re.I):
            # A small model gets the sums wrong ("three more" when two are missing). The figures above are right.
            commentary = "Keep going — consistency matters more than any single day."

        response = f"Goal Progress\n\n{progress_detail}\n\n{commentary}"
        return _ok(
            response,
            data={"goals": progress_data},
            confidence=0.9,
        )

    def _format_goal_progress(self, goal: dict) -> tuple[str, dict[str, Any]]:
        """Render one goal's progress line and return its structured data.

        Args:
            goal (dict): The goal.

        Returns:
            tuple[str, dict[str, Any]]: The formatted goal progress.
        """
        goal_type = goal["goal_type"]
        target = goal["target_value"]
        label = _GOAL_LABELS.get(goal_type, goal_type)

        current: Optional[float] = None
        try:
            if goal_type == "workout_frequency":
                current = float(self.db.workout_count(_HEALTH_SUMMARY_DAYS))
            elif goal_type == "sleep_hours":
                current = self.db.avg_sleep(_HEALTH_SUMMARY_DAYS)
            elif goal_type == "weight_target":
                latest = self.db.latest_weight()
                current = latest["weight_kg"] if latest else None
            elif goal_type == "water_ml":
                current = float(self._water_today())
            elif goal_type == "calories_kcal":
                meals = self._meals_on(self._now().date())
                current = float(sum(m.get("kcal") or 0 for m in meals)) if meals else None
        except Exception:
            logger.exception("_format_goal_progress: metric lookup failed for %s.", goal_type)

        if goal_type == "weight_target":
            unit = self._weight_unit()
            label = f"{unit} target weight"
            t_show = _kg_to_unit(target, unit)
        else:
            unit, t_show = "kg", target

        if current is None:
            return f"{label}: target {t_show:g}, no data logged yet", {
                "goal_type": goal_type, "target": target, "current": None,
            }

        if goal_type == "weight_target":
            c_show = _kg_to_unit(current, unit)
            remaining = abs(c_show - t_show)
            direction = "to lose" if current > target else "to gain"
            line = f"{label}: currently {c_show:.1f} {unit}, {remaining:.1f} {unit} {direction}"
        elif goal_type == "calories_kcal":
            line = (
                f"{label}: {current:g} logged today of your {target:g} goal "
                "(only counts what you've logged)"
            )
        else:
            pct = min(100, round(100 * current / target)) if target else 0
            line = f"{label}: {current:g} / {target:g} ({pct}%)"

        return line, {"goal_type": goal_type, "target": target, "current": current}

    def _log_mood(self, entities: dict) -> dict:
        """Persist a mood entry and return an empathetic AI response.

        Say, for example: "log my mood as good" or "log my mood: feeling good today".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        mood: str = (
            entities.get("mood") or _MOOD_LEAD_RE.sub("", str(entities.get("raw_query") or "")) or "neutral"
        ).strip()
        notes: str = (entities.get("notes") or "").strip()

        try:
            self.db.log_mood(mood, notes)
            history = self.db.recent_moods(_MOOD_HISTORY_WINDOW)
        except Exception:
            logger.exception("_log_mood: DB operation failed.")
            return _err("I couldn't save your mood right now.")

        history_str = ", ".join(history) if history else "none"

        try:
            response = self._llm(
                _MOOD_RESPONSE_PROMPT.format(mood=mood, history=history_str)
            )
        except LLMError:
            logger.warning("_log_mood: LLM unavailable; using static response.")
            response = f"Mood logged as {mood!r}. Thanks for checking in."

        logger.info("Mood logged: mood=%r.", mood)
        return _ok(
            response,
            data={"mood": mood, "recent_history": history},
            confidence=0.95,
        )

    def _health_summary(self) -> dict:
        """Compile a 7-day health report and generate an AI analysis.

        Say, for example: "give me a health summary".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            workouts = self.db.get_workouts(_HEALTH_SUMMARY_DAYS)
            sleep = self.db.get_sleep(_HEALTH_SUMMARY_DAYS)
            moods = self.db.get_mood(_HEALTH_SUMMARY_DAYS)
            weight = self.db.get_weight(_HEALTH_SUMMARY_DAYS)
            water = self.db.get_water(_HEALTH_SUMMARY_DAYS)
            goals = self.db.get_all_goals()
            avg_sleep = self.db.avg_sleep(_HEALTH_SUMMARY_DAYS) or 0.0
            water_today = self._water_today()
            streak = _compute_streak(self.db.workout_dates(_STREAK_LOOKBACK_DAYS))
        except Exception:
            logger.exception("_health_summary: DB read failed.")
            return _err("I couldn't retrieve your health data right now.")

        if not workouts and not sleep and not moods and not weight and not water:
            return _ok(
                "No health data logged yet. "
                "Start by telling me about your workout, sleep, mood, weight, or water.",
                confidence=0.9,
            )

        workout_detail = _format_workouts(workouts)
        sleep_detail = _format_sleep(sleep)
        mood_detail = _format_moods(moods)
        weight_detail = _format_weight(weight)
        water_detail = _format_water(water)
        goal_detail = _format_goals(goals) if goals else "  None set"

        try:
            analysis = self._llm(
                _HEALTH_SUMMARY_PROMPT.format(
                    days=_HEALTH_SUMMARY_DAYS,
                    workout_count=len(workouts),
                    workout_detail=workout_detail,
                    streak=streak,
                    avg_sleep=f"{avg_sleep:.1f}",
                    sleep_detail=sleep_detail,
                    mood_detail=mood_detail,
                    weight_detail=weight_detail,
                    water_today=water_today,
                    water_detail=water_detail,
                    goal_detail=goal_detail,
                )
            )
        except LLMError:
            logger.warning("_health_summary: LLM unavailable; returning data-only summary.")
            analysis = "AI analysis unavailable — raw data shown above."

        response = (
            f"Health Summary — Last {_HEALTH_SUMMARY_DAYS} Days\n\n"
            f"WORKOUTS  : {len(workouts)} session(s), streak: {streak} day(s)\n"
            f"AVG SLEEP : {avg_sleep:.1f} h/night\n"
            f"MOOD LOGS : {len(moods)} entry/entries\n"
            f"WEIGHT    : {_weight_summary_line(weight)}\n"
            f"HYDRATION : {water_today} ml today\n\n"
            f"ANALYSIS\n{analysis}"
        )

        return _ok(
            response,
            data={
                "workout_count": len(workouts),
                "workout_streak": streak,
                "avg_sleep": avg_sleep,
                "mood_count": len(moods),
                "water_today_ml": water_today,
                "goal_count": len(goals),
            },
            confidence=0.95,
        )

    def _lookup_food(self, entities: dict) -> dict:
        """Look up a food item's nutrition facts via Open Food Facts (free,
        no key). New intent: `lookup_food`. Purely informational — does
        not write to the DB (use `log_health`/`log_water` etc. for that).

        Say, for example: "how many calories are in a banana" or "nutrition info for Nutella".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        query: str = (
            entities.get("food") or entities.get("item") or entities.get("raw_query") or ""
        ).strip()
        if not query:
            return _ok("What food would you like nutrition info for?", confidence=0.5)

        # Plain foods first: the packaged-goods database answers "banana" with banana-flavoured biscuits.
        from modules.apollo.care_skills import eaten
        rows, lost = eaten(query)
        if rows and not lost and len(query.split()) <= 6 and not re.search(r"calories|nutrition", query):
            t = {k: sum(r[k] for r in rows) for k in ("kcal", "protein", "carbs", "fat")}
            grams = sum(r["grams"] for r in rows)
            return _ok(f"{query[:1].upper() + query[1:]} ({grams:.0f} g): about {t['kcal']:.0f} kcal, {t['protein']:.0f} g protein, {t['carbs']:.0f} g carbohydrate and {t['fat']:.0f} g fat."
                       + ("" if all(r["sure"] for r in rows) else " I estimated the portion."), data={"items": rows}, confidence=0.93)

        try:
            results = _fa_food_lookup(query, limit=3)
        except FreeAPIError:
            logger.exception("_lookup_food: Open Food Facts request failed.")
            return _err("I couldn't reach the food database right now — try again shortly.")

        if not results:
            return _ok(f"No nutrition data found for {query!r}.", confidence=0.6)

        lines = [f"Nutrition info for {query!r} (per 100g):"]
        for r in results:
            cal = r.get("calories_kcal_100g")
            protein = r.get("protein_g_100g")
            sugar = r.get("sugar_g_100g")
            bits = [r["name"]]
            if r.get("brand"):
                bits.append(f"({r['brand']})")
            lines.append("  " + " ".join(bits))
            detail = []
            if cal is not None:
                detail.append(f"{cal:g} kcal")
            if protein is not None:
                detail.append(f"{protein:g}g protein")
            if sugar is not None:
                detail.append(f"{sugar:g}g sugar")
            if detail:
                lines.append("    " + ", ".join(detail))

        return _ok("\n".join(lines), data={"query": query, "results": results}, confidence=0.85)

    def _suggest_exercise(self, entities: dict) -> dict:
        """Suggest exercises matching a muscle group / keyword via wger's
        public exercise database (free, no key). New intent:
        `suggest_exercise`. Complements `_log_workout`, which records
        what was already done.

        Say, for example: "suggest some exercises for chest" or "find exercises for bench press".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        query: str = (
            entities.get("muscle_group") or entities.get("query")
            or entities.get("raw_query") or "full body"
        ).strip()

        try:
            results = _fa_exercise_lookup(query, limit=5)
        except FreeAPIError:
            logger.exception("_suggest_exercise: wger request failed.")
            return _err("I couldn't reach the exercise database right now — try again shortly.")

        if not results:
            return _ok(f"No exercises found for {query!r}. Try a broader term like 'legs' or 'back'.",
                        confidence=0.6)

        lines = [f"Exercises for {query!r}:"]
        lines.extend(f"  - {r['name']}" for r in results if r.get("name"))

        return _ok("\n".join(lines), data={"query": query, "results": results}, confidence=0.85)


# ---------------------------------------------------------------------------
# Module-level pure helpers
# ---------------------------------------------------------------------------

_LEADING_NUMBER_RE = re.compile(r"(\d+(?:\.\d+)?)")
# A minus sign that belongs to the number: at the start, or after whitespace
# or an opening bracket/colon. "7-8 hours" is a range, not "7, minus 8".
_NEGATIVE_PREFIX_RE = re.compile(r"(?:^|[\s(:=])[-\u2212]$")


def _extract_number(raw: Any, signed: bool = False) -> Optional[float]:
    """Pull the first number out of a string that may carry extra words the
    NLU left in (e.g. "30 min run", "7 hours"). ``float(str(raw))`` chokes
    on anything but a bare number, which is why these fields kept
    round-tripping back to the user as "I didn't catch that" even when the
    NLU had, in fact, caught it.

    By default the sign is ignored. Pass ``signed=True`` where a negative
    number must be seen as negative: without it "-30 min" was logged as a
    30-minute workout. Returns ``None`` for anything non-finite (a 400-digit
    string parses to ``inf``, which then crashed ``int()``).

    Args:
        raw (Any): The value as you said it.
        signed (bool): Whether a minus sign counts. Defaults to ``False``.

    Returns:
        Optional[float]: The parsed number.
    """
    if raw is None:
        return None
    text = str(raw)
    match = _LEADING_NUMBER_RE.search(text)
    if not match:
        return None
    try:
        value = float(match.group(1))
    except ValueError:
        return None
    if value in (float("inf"), float("-inf")) or value != value:
        return None
    if signed and _NEGATIVE_PREFIX_RE.search(text[: match.start()][-2:]):
        value = -value
    return value


_ACTIVITY_WORDS: tuple[tuple[str, str], ...] = (
    (r"runs?|running|ran|jogs?|jogging|jogged", "run"), (r"walks?|walking|walked", "walk"),
    (r"cycl(?:e|ed|ing)|bik(?:e|ed|ing)|bike ride|spin class", "cycling"), (r"swims?|swimming|swam", "swim"),
    (r"yoga", "yoga"), (r"pilates", "pilates"), (r"hik(?:e|ed|ing)|trek(?:king)?", "hike"),
    (r"weights?|weight ?lifting|lifting|strength(?: training)?|gym", "strength"), (r"hiit|circuit", "hiit"),
    (r"row(?:ing|ed)?", "rowing"), (r"stretch(?:es|ing)?", "stretching"), (r"skipping|jump ?rope", "skipping"),
    (r"boxing|kickboxing", "boxing"), (r"danc(?:e|ed|ing)|zumba", "dance"), (r"cardio", "cardio"),
    (r"cricket", "cricket"), (r"football|soccer", "football"), (r"badminton", "badminton"), (r"tennis", "tennis"),
    (r"basketball", "basketball"), (r"volleyball", "volleyball"), (r"climb(?:ing|ed)?", "climbing"),
)
_HOURS_RE = re.compile(r"\b(\d+(?:\.\d+)?|an?|one|two|three|half an)\s*(?:-\s*)?(?:hours?|hrs?|hr|h)\b(\s+and\s+a\s+half)?", re.I)
_MINUTES_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:-\s*)?(?:minutes?|mins?|min|m)\b", re.I)


def _parse_workout_text(raw: Any) -> tuple[Optional[str], Optional[float]]:
    """The activity and length in a sentence: "5k run, 28 minutes" -> ("run", 28.0).

    Args:
        raw (Any): The user's words.

    Returns:
        tuple[Optional[str], Optional[float]]: The activity and the minutes, None for whichever isn't stated.
    """
    text = str(raw or "")
    kind = next((name for pattern, name in _ACTIVITY_WORDS if re.search(rf"\b(?:{pattern})\b", text, re.I)), None)
    minutes = 0.0
    h = _HOURS_RE.search(text)
    if h:
        words = {"a": 1.0, "an": 1.0, "one": 1.0, "two": 2.0, "three": 3.0, "half an": 0.5}
        token = h.group(1).lower()
        minutes += 60 * (words[token] if token in words else float(token)) + (30 if h.group(2) else 0)
    m = _MINUTES_RE.search(text)
    if m:
        minutes += float(m.group(1))
    return kind, (minutes if h or m else None)


def _parse_duration(raw: Any) -> tuple[int, Optional[str]]:
    """Parse and validate a workout duration.

    Returns ``(duration_int, None)`` on success or ``(0, error_message)``
    on failure.

    Args:
        raw (Any): The value as you said it.

    Returns:
        tuple[int, Optional[str]]: The parsed duration.
    """
    if raw is None:
        return _DEFAULT_WORKOUT_DURATION, None
    value_f = _extract_number(raw, signed=True)
    if value_f is None:
        return 0, "I didn't catch the workout duration. How many minutes?"
    value = int(value_f)
    if not (_MIN_WORKOUT_DURATION <= value <= _MAX_WORKOUT_DURATION):
        return 0, (
            f"Duration should be between {_MIN_WORKOUT_DURATION} and "
            f"{_MAX_WORKOUT_DURATION} minutes."
        )
    return value, None


def _parse_hours(raw: Any) -> tuple[float, Optional[str]]:
    """Parse and validate sleep hours.

    Returns ``(hours_float, None)`` on success or ``(0.0, error_message)``
    on failure.

    Args:
        raw (Any): The value as you said it.

    Returns:
        tuple[float, Optional[str]]: The parsed hours.
    """
    value = _extract_number(raw, signed=True)
    if value is None:
        return 0.0, "I didn't catch the sleep duration. How many hours?"
    if not (_MIN_SLEEP_HOURS <= value <= _MAX_SLEEP_HOURS):
        return 0.0, (
            f"Sleep hours should be between {_MIN_SLEEP_HOURS} and "
            f"{_MAX_SLEEP_HOURS}."
        )
    return value, None


def _sleep_comment(hours: float) -> str:
    """Return a contextual comment based on sleep duration.

    Args:
        hours (float): Duration in hours.

    Returns:
        str: A contextual comment based on sleep duration.
    """
    if hours < _LOW_SLEEP_THRESHOLD:
        return _SLEEP_COMMENTS["low"]
    if hours >= _GOOD_SLEEP_THRESHOLD:
        return _SLEEP_COMMENTS["good"]
    return _SLEEP_COMMENTS["ok"]


def _normalize_weight_unit(raw: Any) -> str:
    """Map a free-form unit string onto 'kg' or 'lb', defaulting to kg.

    Args:
        raw (Any): The value as you said it.

    Returns:
        str: The cleaned weight unit.
    """
    if not raw:
        return _DEFAULT_WEIGHT_UNIT
    key = str(raw).strip().lower().rstrip(".")
    return _WEIGHT_UNIT_ALIASES.get(key, _DEFAULT_WEIGHT_UNIT)


def _parse_weight(raw: Any, unit: str) -> tuple[float, Optional[str]]:
    """Parse and validate a weight entry, converting to kg for storage.

    Returns ``(weight_kg, None)`` on success or ``(0.0, error_message)``
    on failure. Range validation is applied in kg regardless of the
    input unit, so the same physical limits apply no matter how the
    user phrases it.

    Args:
        raw (Any): The value as you said it.
        unit (str): The unit.

    Returns:
        tuple[float, Optional[str]]: The parsed weight.
    """
    try:
        value = float(str(raw))
    except (ValueError, TypeError):
        return 0.0, "I didn't catch the weight. What's the number?"
    weight_kg = value * _KG_PER_LB if unit == "lb" else value
    if not (_MIN_WEIGHT_KG <= weight_kg <= _MAX_WEIGHT_KG):
        lo = _MIN_WEIGHT_KG if unit == "kg" else round(_MIN_WEIGHT_KG / _KG_PER_LB)
        hi = _MAX_WEIGHT_KG if unit == "kg" else round(_MAX_WEIGHT_KG / _KG_PER_LB)
        return 0.0, f"That doesn't look right — weight should be between {lo} and {hi} {unit}."
    return weight_kg, None


def _kg_to_unit(weight_kg: float, unit: str) -> float:
    """Convert a stored kg weight back to the unit the user is using.

    Args:
        weight_kg (float): The weight in kilograms.
        unit (str): The unit.

    Returns:
        float: The converted value.
    """
    return weight_kg / _KG_PER_LB if unit == "lb" else weight_kg


def _weight_delta_comment(delta_kg: float, unit: str) -> str:
    """Short comment on the change since the previous weight log.

    Args:
        delta_kg (float): The change in kilograms.
        unit (str): The unit.

    Returns:
        str: Short comment on the change since the previous weight log.
    """
    if abs(delta_kg) < 0.05:
        return " That's steady since your last log."
    delta_display = abs(_kg_to_unit(delta_kg, unit))
    direction = "down" if delta_kg < 0 else "up"
    return f" That's {direction} {delta_display:.1f} {unit} from your last log."


def _trend_word(delta: float) -> str:
    """Describe a signed delta as a direction word.

    Args:
        delta (float): The change since the last time.

    Returns:
        str: A signed delta as a direction word.
    """
    if delta < 0:
        return "down"
    if delta > 0:
        return "up"
    return "unchanged"


def _spoken_water(raw: Any) -> Optional[tuple[float, str]]:
    """An amount of water with its unit, from a sentence: "log 2 litres of water" -> (2.0, "litres").

    Args:
        raw (Any): The user's words.

    Returns:
        Optional[tuple[float, str]]: The number and the unit word, or None when either is missing.
    """
    m = _WATER_AMOUNT_RE.search(str(raw or ""))
    if not m:
        return None
    token = re.sub(r"\s+", " ", m.group(1).lower())
    value = 0.5 if token.startswith("half") else _SPOKEN_COUNTS.get(token)
    return (float(token) if value is None else value), m.group(2).lower()


def _parse_water(raw: Any, unit_hint: str) -> tuple[int, Optional[str]]:
    """Parse and validate a hydration entry, converting to ml for storage.

    ``unit_hint`` may be "glasses", "oz", or "ml" (default). Returns
    ``(amount_ml, None)`` on success or ``(0, error_message)`` on failure.

    Args:
        raw (Any): The value as you said it.
        unit_hint (str): ``unit_hint`` may be "glasses", "oz", or "ml" (default).

    Returns:
        tuple[int, Optional[str]]: The parsed water.
    """
    spoken = _spoken_water(raw) if isinstance(raw, str) else None
    if spoken is not None:                                  # "2 litres" arrives as one string
        raw, unit_hint = spoken
    try:
        value = float(str(raw))
    except (ValueError, TypeError):
        return 0, "I didn't catch the amount. How much water (ml or glasses)?"

    unit_hint = (unit_hint or "ml").strip().lower()
    if unit_hint.startswith(("glass", "cup")):
        amount_ml = value * _ML_PER_GLASS
    elif unit_hint in ("oz", "ounce", "ounces"):
        amount_ml = value * _ML_PER_OZ
    elif unit_hint == "l" or unit_hint.startswith(("lit", "ltr")):
        amount_ml = value * 1000
    else:
        amount_ml = value

    if not (_MIN_WATER_ML <= amount_ml <= _MAX_WATER_ML):
        return 0, f"That should be between {_MIN_WATER_ML} and {_MAX_WATER_ML} ml per entry."
    return round(amount_ml), None


def _normalize_goal_type(raw: str) -> Optional[str]:
    """Map free-form goal phrasing onto a canonical goal type, or None.

    Args:
        raw (str): The value as you said it.

    Returns:
        Optional[str]: The cleaned goal type.
    """
    key = str(raw).strip().lower()
    if key in _GOAL_TYPES:
        return key
    for alias, canonical in _GOAL_TYPE_ALIASES.items():
        if alias in key:
            return canonical
    return None


def _parse_goal_target(raw: Any) -> tuple[float, Optional[str]]:
    """Parse and validate a goal target value.

    Returns ``(target, None)`` on success or ``(0.0, error_message)``
    on failure.

    Args:
        raw (Any): The value as you said it.

    Returns:
        tuple[float, Optional[str]]: The parsed goal target.
    """
    try:
        value = float(str(raw))
    except (ValueError, TypeError):
        return 0.0, "What target should I set for that goal?"
    if not (_MIN_GOAL_TARGET <= value <= _MAX_GOAL_TARGET):
        return 0.0, f"That target should be between {_MIN_GOAL_TARGET} and {_MAX_GOAL_TARGET:g}."
    return value, None


def _compute_streak(dates_desc: list[str]) -> int:
    """Count consecutive calendar days with an activity, working backward
    from today (or yesterday, so a streak isn't broken just because
    today hasn't been logged yet).

    ``dates_desc`` is a list of "YYYY-MM-DD" strings, newest first, as
    returned by ApolloDB.workout_dates(). Pure and independently
    testable — no DB or clock dependency beyond the date strings given.

    Args:
        dates_desc (list[str]): ``dates_desc`` is a list of "YYYY-MM-DD" strings, newest first, as returned by
            ApolloDB.workout_dates().

    Returns:
        int: The computed streak.
    """
    if not dates_desc:
        return 0

    dates = {date.fromisoformat(d) for d in dates_desc}
    today = date.today()

    cursor = today if today in dates else today - timedelta(days=1)
    if cursor not in dates:
        return 0

    streak = 0
    while cursor in dates:
        streak += 1
        cursor -= timedelta(days=1)
    return streak


def _format_workouts(workouts: list[dict]) -> str:
    """Write workouts as a list.

    Args:
        workouts (list[dict]): The workouts.

    Returns:
        str: The formatted workouts.
    """
    if not workouts:
        return "  None logged"
    return "\n".join(
        f"  {w.get('logged_at', '')[:10]} — "
        f"{w.get('type', 'unknown')} ({w.get('duration', '?')} min)"
        for w in workouts
    )


def _format_sleep(sleep: list[dict]) -> str:
    """Write nights as a list.

    Args:
        sleep (list[dict]): The nights.

    Returns:
        str: The formatted sleep.
    """
    if not sleep:
        return "  None logged"
    return "\n".join(
        f"  {s.get('logged_at', '')[:10]} — "
        f"{s.get('hours', '?')}h  {s.get('quality') or ''}".rstrip()
        for s in sleep
    )


def _format_moods(moods: list[dict]) -> str:
    """Write moods as a list.

    Args:
        moods (list[dict]): The noted moods.

    Returns:
        str: The formatted moods.
    """
    if not moods:
        return "  None logged"
    return "\n".join(
        f"  {m.get('logged_at', '')[:10]} — {m.get('mood', 'unknown')}"
        for m in moods
    )


def _format_weight(weight: list[dict]) -> str:
    """Write weights as a list.

    Args:
        weight (list[dict]): The noted weights.

    Returns:
        str: The formatted weight.
    """
    if not weight:
        return "  None logged"
    return "\n".join(
        f"  {w.get('logged_at', '')[:10]} — {w.get('weight_kg', '?'):.1f} kg"
        for w in weight
    )


def _weight_summary_line(weight: list[dict]) -> str:
    """One-line weight summary for the fixed-format header of the health summary.

    Args:
        weight (list[dict]): The noted weights.

    Returns:
        str: One-line weight summary for the fixed-format header of the health summary.
    """
    if not weight:
        return "no data logged"
    latest = weight[0]["weight_kg"]
    if len(weight) == 1:
        return f"{latest:.1f} kg"
    delta = latest - weight[-1]["weight_kg"]
    return f"{latest:.1f} kg ({_trend_word(delta)} {abs(delta):.1f} kg)"


def _format_water(water: list[dict]) -> str:
    """Write what you drank as a list.

    Args:
        water (list[dict]): What you drank.

    Returns:
        str: The formatted water.
    """
    if not water:
        return "  None logged"
    return "\n".join(
        f"  {w.get('logged_at', '')[:10]} — {w.get('amount_ml', '?')} ml"
        for w in water
    )


def _format_goals(goals: list[dict]) -> str:
    """Write goals as a list.

    Args:
        goals (list[dict]): The goals.

    Returns:
        str: The formatted goals.
    """
    if not goals:
        return "  None set"
    return "\n".join(
        f"  {_GOAL_LABELS.get(g['goal_type'], g['goal_type'])}: target {g['target_value']:g}"
        for g in goals
    )


def _ok(
    response: str,
    data: Optional[dict[str, Any]] = None,
    confidence: float = 0.9,
) -> dict[str, Any]:
    """Build a normal answer.

    Args:
        response (str): Response to inspect.
        data (Optional[dict[str, Any]]): Input data. Optional.
        confidence (float): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

    Returns:
        dict[str, Any]: Response dict with the reply text under ``response``.
    """
    return {"response": response, "data": data or {}, "confidence": confidence}


def _err(response: str) -> dict[str, Any]:
    """Build an answer for something that didn't work.

    Args:
        response (str): Response to inspect.

    Returns:
        dict[str, Any]: Response dict with the reply text under ``response``.
    """
    return {"response": response, "data": {}, "confidence": 0.0}


def _clarify(question: str) -> dict[str, Any]:
    """Build a question back to you.

    Args:
        question (str): The user's question.

    Returns:
        dict[str, Any]: Response dict with the reply text under ``response``.
    """
    return {
        "response": question,
        "data": {"needs_clarification": True},
        "confidence": 0.5,
    }


# ---------------------------------------------------------------------------
# Units, ratings and step-file parsing (module-level helpers)
# ---------------------------------------------------------------------------

_WEIGHT_TOKEN_UNITS: dict[str, str] = {
    "kg": "kg", "kgs": "kg", "kilo": "kg", "kilos": "kg",
    "kilogram": "kg", "kilograms": "kg",
    "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb",
}
_WATER_TOKEN_UNITS: dict[str, str] = {
    "ml": "ml", "milliliter": "ml", "milliliters": "ml",
    "millilitre": "ml", "millilitres": "ml",
    "oz": "oz", "ounce": "oz", "ounces": "oz",
}


def _explicit_unit(text: Any, table: dict[str, str]) -> Optional[str]:
    """The first recognised unit word in *text*, or None. Unlike the older
    ``_normalize_weight_unit`` this never defaults, so callers can tell an
    explicit unit (which wins) from silence (which falls back to the profile).

    Args:
        text (Any): The text.
        table (dict[str, str]): Words for units, and the unit that each stands for.

    Returns:
        Optional[str]: The first recognised unit word in *text*, or None.
    """
    for tok in re.findall(r"[a-z]+", str(text or "").lower()):
        if tok in table:
            return table[tok]
    return None


def _explicit_weight_unit(text: Any) -> Optional[str]:
    """Read the unit of weight that you said, if any.

    Args:
        text (Any): The text to work on.

    Returns:
        Optional[str]: The unit of weight that you said.
    """
    return _explicit_unit(text, _WEIGHT_TOKEN_UNITS)


def _explicit_water_unit(text: Any) -> Optional[str]:
    """Read the unit of volume that you said, if any.

    Args:
        text (Any): The text to work on.

    Returns:
        Optional[str]: The unit of volume that you said.
    """
    return _explicit_unit(text, _WATER_TOKEN_UNITS)


def _fmt_water(ml: float, unit: str) -> str:
    """Write an amount to drink in your unit.

    Args:
        ml (float): The amount in millilitres.
        unit (str): The unit.

    Returns:
        str: The formatted water.
    """
    if unit == "oz":
        return f"{ml / _ML_PER_OZ:.0f} oz"
    return f"{ml:.0f} ml"


def _parse_rating(raw: Any) -> Optional[int]:
    """Read a rating from 1 to 5; None for anything else.

    Args:
        raw (Any): The value as you said it.

    Returns:
        Optional[int]: The parsed rating.
    """
    num = _extract_number(raw, signed=True) if raw is not None else None
    if num is None or not (1 <= num <= 5):
        return None
    return int(round(num))


def _norm_key(key: Any) -> str:
    """Write a column name of an import file plainly, so that spellings can be compared.

    Args:
        key (Any): Lookup key.

    Returns:
        str: A column name of an import file plainly.
    """
    return re.sub(r"[^a-z0-9]+", " ", str(key).lower()).strip()


_STEP_DATE_KEYS = [_norm_key(k) for k in (
    "date", "day", "local date", "start_date", "startdate", "start time", "start_time",
    "starttime", "timestamp", "datetime", "time", "end_date", "enddate",
)]
_STEP_COUNT_KEYS = [_norm_key(k) for k in (
    "steps", "step_count", "step count", "stepcount", "total steps",
    "steps (count)", "count", "value",
)]
_MAX_DAILY_STEPS = 200_000
_FILENAME_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_FIT_STEP_TYPE = "com.google.step_count.delta"


def _import_size_cap(path: Path) -> int:
    """The largest file that is accepted; databases and archives may be bigger.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        int: The largest file that is accepted; databases and archives may be bigger.
    """
    suffix = path.suffix.lower()
    if suffix == ".zip":
        return _MAX_IMPORT_ARCHIVE_BYTES
    if suffix in (".db", ".sqlite", ".sqlite3"):
        return _MAX_IMPORT_DB_BYTES
    return _MAX_IMPORT_BYTES


def _pick_key(keys: list[str], candidates: list[str]) -> Optional[str]:
    """Find the first column that is there among several possible names.

    Args:
        keys (list[str]): The names of the details to try, in this order.
        candidates (list[str]): Possible names, the best first.

    Returns:
        Optional[str]: The first column that is there among several possible names. None when there
            is nothing to give.
    """
    for cand in candidates:
        if cand in keys:
            return cand
    return None


def _parse_day(value: Any, tz: Optional[tzinfo] = None) -> Optional[date]:
    """Calendar day for a date string or an epoch (seconds or milliseconds).
    Epoch values are placed in *tz* (UTC when not given) so steps near
    midnight land on the day the person actually walked them.

    Args:
        value (Any): The value to work on.
        tz (Optional[tzinfo]): Epoch values are placed in *tz* (UTC when not given) so steps near midnight
            land on the day the person actually walked them. Optional.

    Returns:
        Optional[date]: The parsed day.
    """
    if isinstance(value, (int, float)) or (isinstance(value, str) and value.strip().isdigit()
                                           and len(value.strip()) >= 10):
        try:
            v = float(value)
            v = v / 1000.0 if v > 1e11 else v
            return datetime.fromtimestamp(v, tz or timezone.utc).date()
        except (ValueError, OverflowError, OSError):
            return None
    text = str(value or "").strip()
    m = re.match(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", text)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    for fmt in ("%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _parse_step_value(value: Any) -> Optional[int]:
    """Read a number of steps; None when it can't be true.

    Args:
        value (Any): The value to work on.

    Returns:
        Optional[int]: The parsed step value.
    """
    try:
        num = float(str(value).replace(",", "").strip())
    except ValueError:
        return None
    if num != num or num < 0 or num > _MAX_DAILY_STEPS:
        return None
    return int(round(num))


def _fit_datapoint_records(obj: dict, tz: Optional[tzinfo]) -> Optional[list[dict]]:
    """Google Fit Takeout "All data" JSON: ``{"Data Points": [{"startTimeNanos":
    ..., "dataTypeName": "com.google.step_count.delta", "value": [{"intVal":
    n}]}]}``. Returns None when *obj* isn't that shape. Points of other data
    types are ignored.

    Args:
        obj (dict): Returns None when *obj* isn't that shape.
        tz (Optional[tzinfo]): Time zone to use.

    Returns:
        Optional[list[dict]]: Google Fit Takeout "All data" JSON: ``{"Data Points":
            [{"startTimeNanos": ..., "dataTypeName": "com.google.step_count.delta", "value":
            [{"intVal": n}]}]}``. None if ``not isinstance(points, list)``.
    """
    points = next((v for k, v in obj.items() if _norm_key(k) == "data points"), None)
    if not isinstance(points, list):
        return None
    records = []
    for p in points:
        if not isinstance(p, dict):
            continue
        kind = p.get("dataTypeName")
        if kind and kind != _FIT_STEP_TYPE:
            continue
        nanos = p.get("startTimeNanos")
        vals = p.get("value")
        if nanos is None or not isinstance(vals, list) or not vals or not isinstance(vals[0], dict):
            continue
        count = vals[0].get("intVal", vals[0].get("fpVal"))
        try:
            records.append({"date": float(nanos) / 1e9, "steps": count})
        except (TypeError, ValueError):
            continue
    return records


def _json_records(obj: Any, tz: Optional[tzinfo] = None) -> list[dict]:
    """Find the records in an exported JSON file, whichever way the app nests them.

    Args:
        obj (Any): The value to turn into something simple.
        tz (Optional[tzinfo]): Time zone to use. Optional.

    Returns:
        list[dict]: The records in an exported JSON file.
    """
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    if isinstance(obj, dict):
        fit = _fit_datapoint_records(obj, tz)
        if fit is not None:
            return fit
        for key in ("steps", "data", "records", "days", "values", "items"):
            val = obj.get(key)
            if isinstance(val, list) and val and isinstance(val[0], dict):
                return val
        if obj and all(
            _parse_day(k) is not None and isinstance(v, (int, float, str))
            for k, v in obj.items()
        ):
            return [{"date": k, "steps": v} for k, v in obj.items()]
    return []


def _parse_steps_text(name: str, text: str, tz: Optional[tzinfo]) -> tuple[dict[str, int], int]:
    """Parse one CSV/JSON export's text. *name* is the file name: a day in it
    (``2026-09-01.csv``) stands in for the date when the rows carry only a
    time of day, which is how Google Fit's per-day files are laid out.

    Args:
        name (str): Name to use.
        text (str): The text to work on.
        tz (Optional[tzinfo]): Time zone to use.

    Returns:
        tuple[dict[str, int], int]: The parsed steps text.
    """
    if name.lower().endswith(".json"):
        records = _json_records(json.loads(text), tz)
    else:
        try:
            dialect = csv.Sniffer().sniff(text[:2048], delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        records = list(csv.DictReader(text.splitlines(), dialect=dialect))

    m = _FILENAME_DATE.search(Path(name).name)
    try:
        name_day = date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
    except ValueError:
        name_day = None

    totals: dict[str, int] = defaultdict(int)
    skipped = 0
    for rec in records:
        norm = {_norm_key(k): v for k, v in rec.items() if k is not None}
        dk = _pick_key(list(norm), _STEP_DATE_KEYS)
        sk = _pick_key(list(norm), _STEP_COUNT_KEYS)
        raw_steps = norm.get(sk) if sk else None
        if sk and (raw_steps is None or str(raw_steps).strip() == ""):
            continue  # an interval with no step data (common in Fit exports) isn't an error
        day = _parse_day(norm.get(dk), tz) if dk else None
        if day is None and dk and name_day is not None:
            day = name_day
        steps = _parse_step_value(raw_steps) if sk else None
        if day is None or steps is None:
            skipped += 1
            continue
        totals[day.isoformat()] += steps
    return {d: min(v, _MAX_DAILY_STEPS) for d, v in totals.items()}, skipped


def _merge_days(into: dict[str, int], more: dict[str, int]) -> None:
    """Combine day totals from several files of one export. The same day
    appearing in two files (Takeout ships both an all-days CSV and per-day
    files) is the same walking counted twice, so the larger figure is kept
    rather than the sum.

    Args:
        into (dict[str, int]): The numbers to add to.
        more (dict[str, int]): The numbers to add.
    """
    for day, steps in more.items():
        into[day] = max(into.get(day, 0), steps)


def _parse_health_connect_db(path: Path, tz: Optional[tzinfo]) -> tuple[dict[str, int], int]:
    """Android Health Connect export database -> ({day: steps}, skipped_rows).

    Reads the table whose name contains ``steps_record`` (columns
    ``start_time`` in epoch milliseconds and ``count``). Where the table has
    ``start_zone_offset`` (seconds) each record is placed on the day in the
    zone it was recorded in; otherwise *tz* is used. Where it has
    ``app_info_id``, records are totalled per app per day and the day takes the
    largest app total, so a phone and a watch both counting the same walk
    aren't added together. An unrecognised database yields ({}, 0).

    Args:
        path (Path): Filesystem path to work on.
        tz (Optional[tzinfo]): Where the table has ``start_zone_offset`` (seconds) each record is placed on
            the day in the zone it was recorded in; otherwise *tz* is used.

    Returns:
        tuple[dict[str, int], int]: The parsed health connect db.
    """
    con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        table = next(
            (n for n in names if "steps_record" in n.lower() and "series" not in n.lower()
             and '"' not in n), None)
        if table is None:
            return {}, 0
        cols = {r[1].lower(): r[1] for r in con.execute(f'PRAGMA table_info("{table}")')}
        if "start_time" not in cols or "count" not in cols:
            return {}, 0
        zone_col, app_col = cols.get("start_zone_offset"), cols.get("app_info_id")
        select = [f'"{cols["start_time"]}"', f'"{cols["count"]}"',
                  f'"{zone_col}"' if zone_col else "NULL", f'"{app_col}"' if app_col else "NULL"]
        per_app: dict[tuple[str, Any], int] = defaultdict(int)
        skipped = 0
        for start, count, offset, app in con.execute(f'SELECT {", ".join(select)} FROM "{table}"'):
            steps = _parse_step_value(count)
            try:
                seconds = float(start) / 1000.0
                if offset is not None:
                    day = datetime.fromtimestamp(seconds + float(offset), timezone.utc).date()
                else:
                    day = datetime.fromtimestamp(seconds, tz or timezone.utc).date()
            except (TypeError, ValueError, OverflowError, OSError):
                day = None
            if day is None or steps is None:
                skipped += 1
                continue
            per_app[(day.isoformat(), app)] += steps
    finally:
        con.close()
    days: dict[str, int] = {}
    for (day, _app), steps in per_app.items():
        days[day] = max(days.get(day, 0), steps)
    return {d: min(v, _MAX_DAILY_STEPS) for d, v in days.items()}, skipped


def _parse_steps_zip(path: Path, tz: Optional[tzinfo]) -> tuple[dict[str, int], int]:
    """Read a Takeout or Health Connect ``.zip`` without extracting it: CSV and
    JSON members are read in memory, a database member into a private temp
    file. Member names are never used as paths. Oversized members and anything
    past the member cap are skipped; a corrupt archive raises.

    Args:
        path (Path): Filesystem path to work on.
        tz (Optional[tzinfo]): Time zone to use.

    Returns:
        tuple[dict[str, int], int]: The parsed steps zip.
    """
    days: dict[str, int] = {}
    skipped = 0
    budget = _MAX_IMPORT_ARCHIVE_BYTES
    with zipfile.ZipFile(path) as zf:
        members = [i for i in zf.infolist() if not i.is_dir()][:_MAX_ZIP_MEMBERS]
        for info in members:
            suffix = Path(info.filename).suffix.lower()
            if suffix not in (".csv", ".json", ".db", ".sqlite", ".sqlite3"):
                continue
            if info.file_size > _import_size_cap(Path(info.filename)) or info.file_size > budget:
                skipped += 1
                continue
            budget -= info.file_size
            try:
                data = zf.read(info)
                if suffix in (".csv", ".json"):
                    part, bad = _parse_steps_text(
                        Path(info.filename).name, data.decode("utf-8-sig", errors="replace"), tz)
                else:
                    with tempfile.TemporaryDirectory(prefix="hestia_steps_") as tmp:
                        db_path = Path(tmp) / "export.db"
                        db_path.write_bytes(data)
                        part, bad = _parse_health_connect_db(db_path, tz)
            except Exception:
                logger.exception("_import_steps: failed to parse %s inside %s", info.filename, path.name)
                skipped += 1
                continue
            skipped += bad
            _merge_days(days, part)
    return days, skipped


def _parse_steps_file(path: Path, tz: Optional[tzinfo] = None) -> tuple[dict[str, int], int]:
    """Read a step export -> ({YYYY-MM-DD: steps}, skipped_rows).

    Recognised layouts:

    * CSV/JSON with one record per row/object: a date column (date, day,
      start_date, timestamp, ...) and a steps column (steps, step_count,
      count, value, ...). Several records on one day are summed (per-record
      exports); a daily-total file has one per day so the sum is the total.
      Column names are matched case- and punctuation-insensitively.
    * Google Fit (Takeout): ``Daily activity metrics.csv`` (``Date`` and
      ``Step count``), the per-day ``YYYY-MM-DD.csv`` files whose rows carry
      only a time (the day comes from the file name), and the "All data" JSON
      of step_count.delta data points.
    * Android Health Connect: the exported ``.db`` (``steps_record_table``),
      alone or inside the ``.zip`` it is exported as.
    * A ``.zip`` of any of the above.

    *tz* places epoch timestamps on a local day (UTC when not given).

    Args:
        path (Path): Filesystem path to work on.
        tz (Optional[tzinfo]): *tz* places epoch timestamps on a local day (UTC when not given). Optional.

    Returns:
        tuple[dict[str, int], int]: The parsed steps file.
    """
    suffix = path.suffix.lower()
    if suffix == ".zip":
        return _parse_steps_zip(path, tz)
    if suffix in (".db", ".sqlite", ".sqlite3"):
        return _parse_health_connect_db(path, tz)
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    return _parse_steps_text(path.name, text, tz)
