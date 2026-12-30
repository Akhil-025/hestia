"""
modules/chronos/engine.py

ChronosEngine: time, date, weather, and reminder module.

Design notes
------------
- All datetime operations use timezone-aware objects (UTC internally,
  local-tz for display) to avoid DST ambiguity.
- Weather fetching is isolated in pure helpers; the engine delegates and
  handles failures without coupling to HTTP internals.
- Reminder parsing is decomposed into focused private methods: task
  extraction, datetime parsing, and validation are each independently
  testable.
- City coordinates live in a typed constant; callers can extend it by
  subclassing or by injecting a config dict.
- Every public method conforms to the BaseModule response contract:
  {response: str, data: dict, confidence: float}.

Extended reminders
------------------------------------
The engine is a thin intent router. The rules live in sibling modules so
they can be tested without HTTP, threads or a real clock:

  recurrence.py  recurring rules, natural-language parsing, time zones
  reminders.py   ReminderService: firing, snooze, holidays, location, ICS
  agenda.py      "what's on my plate" aggregation + weather concerns
  ics.py         iCalendar reading/writing

The extended behaviour needs the Mnemosyne database. Without it (no memory
object, or one that predates the extended schema) the engine keeps its
original one-shot behaviour.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import dateparser
from dateparser.search import search_dates
import requests

from modules.base import BaseModule
from core import when
from core.free_apis import FreeAPIError, is_public_holiday, public_holidays

from . import agenda as agenda_mod
from .planning import PLANNING_INTENTS, ChronosPlanningMixin
from .recurrence import (
    Recurrence,
    extract_recurrence,
    extract_timezone,
    parse_duration,
    parse_time_of_day,
    resolve_timezone_name,
    strip_duration,
    to_zoneinfo,
    unsupported_recurrence_reason,
)
from .reminders import (
    DEFAULT_RADIUS_M,
    ReminderService,
    describe_when,
    parse_iso,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_LOCATION = "Mumbai"
_DEFAULT_LAT = 19.0760
_DEFAULT_LON = 72.8777
_REQUEST_TIMEOUT = 10  # seconds
_MIN_TASK_LEN = 3
_TASK_FALLBACK = "your task"
#: Countries as one says them.
_COUNTRY_NAMES = {"IN": "India", "US": "the US", "GB": "the UK", "DE": "Germany", "FR": "France", "JP": "Japan", "CA": "Canada", "AU": "Australia", "SG": "Singapore", "AE": "the UAE"}
_DEFAULT_COUNTRY = "IN"  # ISO 3166-1 alpha-2, matches _DEFAULT_LOCATION (Mumbai)

# WMO weather interpretation codes → human-readable label
_WMO_CODES: dict[int, str] = {
    0: "clear sky",
    1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "icy fog",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain",
    71: "light snow", 73: "snow", 75: "heavy snow",
    80: "rain showers", 81: "showers", 82: "heavy showers",
    95: "thunderstorm",
}

# (latitude, longitude) for commonly requested cities
CityCoords = dict[str, tuple[float, float]]

_CITY_COORDS: CityCoords = {
    "mumbai":       (19.0760,   72.8777),
    "delhi":        (28.6139,   77.2090),
    "bangalore":    (12.9716,   77.5946),
    "bengaluru":    (12.9716,   77.5946),
    "chennai":      (13.0827,   80.2707),
    "kolkata":      (22.5726,   88.3639),
    "hyderabad":    (17.3850,   78.4867),
    "pune":         (18.5204,   73.8567),
    "london":       (51.5074,   -0.1278),
    "new york":     (40.7128,  -74.0060),
    "los angeles":  (34.0522, -118.2437),
    "tokyo":        (35.6762,  139.6503),
    "paris":        (48.8566,    2.3522),
    "sydney":       (-33.8688,  151.2093),
    "dubai":        (25.2048,   55.2708),
}

# Natural-language time-of-day → (hour, minute, delta_days)
_TIME_OF_DAY: dict[str, tuple[int, int, int]] = {
    "morning":   (9,  0, 1),
    "afternoon": (14, 0, 0),
    "evening":   (18, 0, 0),
    "night":     (21, 0, 0),
    "tonight":   (21, 0, 0),
    "midnight":  (0,  0, 1),
    "noon":      (12, 0, 0),
}

# Verbs / noise words stripped when extracting a task from raw text
_TASK_NOISE = re.compile(
    r"\b(remind me|set a reminder|reminder|please|can you|could you)\b",
    flags=re.IGNORECASE,
)
_TIME_SUFFIX = re.compile(
    r"\b(at|in|on|next|this coming|tomorrow|today|tonight|morning|afternoon"
    r"|evening|night|midnight|noon|monday|tuesday|wednesday|thursday|friday"
    r"|saturday|sunday|\d{1,2}[:\s]\d{2}|\d{1,2}\s?(?:am|pm))\b.*",
    flags=re.IGNORECASE,
)

# --- scheduling phrases pulled out of a reminder request -------------------

# Explicit "don't fire on holidays" wording. These phrases are *removed* from
# the text so they never leak into the task label.
_SKIP_HOLIDAYS_RE = re.compile(
    r"\b(?:but\s+)?(?:skip(?:ping)?|except(?:\s+on)?|excluding|not\s+on)\s+"
    r"(?:my\s+|the\s+|any\s+|all\s+)?(?:holidays?|days?\s+off|non[- ]?working\s+days?)\b"
    r"|\b(?:unless\s+(?:it|that|that day|the day)(?:'?s|\s+is)|if\s+(?:it|that|that day|the day)(?:'?s\s+not|\s+is\s*(?:not|n'?t)))\s+(?:on\s+)?(?:a\s+)?(?:public\s+|bank\s+)?holiday\b",
    flags=re.IGNORECASE,
)
#: A condition that nothing checks when the reminder is due.
_CONDITION_RE = re.compile(r"\b(?:unless|only\s+(?:if|when)|except\s+(?:if|when)|provided\s+that)\b.*", re.IGNORECASE)
# Wording that *implies* it ("every working day"). Left in place: the
# recurrence parser turns it into Monday-Friday.
_WORKING_DAY_RE = re.compile(
    r"\b(?:working|business|school|work)\s+days?\b", flags=re.IGNORECASE
)

# Places that can be named without a preposition ("when I get home").
_BARE_PLACES = r"home|work|office|school|college|campus|gym|the\s+office|the\s+gym"
_PLACE_END = r"(?=$|[,.;!?]|\s+(?:and|then|so|remind|please)\b)"
_PLACE_CLAUSE_RES = (
    # "when I get/reach/arrive/come/return/go (back) to|at|in <place>"
    re.compile(
        r"\b(?:when|once|as\s+soon\s+as|the\s+moment|whenever)\s+i\s+"
        r"(?:get|got|reach|reached|arrive|arrived|come|came|return|returned|go|went|walk\s+into)\s+"
        r"(?:back\s+)?(?:to|at|in|into)\s+(?:the\s+|my\s+)?(?P<p>[a-z][a-z' ]{1,28}?)" + _PLACE_END,
        flags=re.IGNORECASE,
    ),
    # "when I get home", "when I reach work"
    re.compile(
        r"\b(?:when|once|as\s+soon\s+as|the\s+moment|whenever)\s+i\s+"
        r"(?:get|got|reach|reached|arrive|arrived|come|came|return|returned|go|went)\s+"
        r"(?:back\s+)?(?P<p>" + _BARE_PLACES + r")\b",
        flags=re.IGNORECASE,
    ),
    # "when I'm at the gym", "when I am home"
    re.compile(
        r"\b(?:when|once|as\s+soon\s+as|whenever)\s+i(?:'m|\s+am)\s+"
        r"(?:(?:at|in)\s+(?:the\s+|my\s+)?(?P<p>[a-z][a-z' ]{1,28}?)" + _PLACE_END
        + r"|(?P<p2>" + _BARE_PLACES + r")\b)",
        flags=re.IGNORECASE,
    ),
)
# Words that make a captured "place" obviously not a place.
_NOT_A_PLACE_RE = re.compile(
    r"\b(?:the\s+mood|a\s+chance|time|trouble|ready|done|bored|free|hungry|tired|"
    r"back|there|here|late|early|sad|happy|able|going|stuck)\b|\d",
    re.IGNORECASE,
)
_PLACE_ALIASES: dict[str, str] = {"the office": "office", "the gym": "gym"}
# "work" and "office" are usually the same place to the user; look up either.
_PLACE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "work": ("work", "office"), "office": ("office", "work"),
    "college": ("college", "campus", "school"), "campus": ("campus", "college"),
    "school": ("school", "college"),
}

# Reminders whose task reads like something you'd not do on a day off skip
# user-marked holidays automatically - but only when they REPEAT (a one-off
# "remind me to study at 7pm" is something you asked for explicitly).
# Deliberately narrow: a false positive means a reminder the user wanted
# silently doesn't fire.
_HOLIDAY_SENSITIVE_RE = re.compile(
    r"\b(?:study|studying|homework|revision|revise|lecture|class|classes|"
    r"office|standup|stand-up)\b",
    flags=re.IGNORECASE,
)

_ICS_MAX_BYTES = 1_000_000
_ICS_PATH_RE = re.compile(
    r"(?P<path>(?:~|/|[A-Za-z]:\\|\.{1,2}/)?[^\s'\"]+\.ics)\b", re.IGNORECASE
)
_DEFAULT_EXPORTS_DIR = "data/exports"
_SCHEDULER_INTERVAL_S = 30.0
_MAX_HOLIDAY_RANGE_DAYS = 60
_SPOKEN_REMINDER_LIMIT = 8
_WEATHER_RETRY_MINUTES = 30
_WEATHER_MAX_ATTEMPTS = 3
_PROACTIVE_WEATHER_FROM_HOUR = 7

# Command words stripped from the *front* of a management request
# ("cancel the dentist reminder") and reminder words from its *end*.
_MGMT_NOISE = frozenset({
    "please", "can", "you", "could", "would", "hestia", "hey", "snooze", "postpone",
    "delay", "push", "back", "cancel", "delete", "remove", "clear", "stop", "forget",
    "drop", "the", "my", "that", "this", "it", "reminder", "reminders", "remind",
    "me", "again", "about", "for", "to", "of", "by", "another", "until", "in", "all",
    "everything", "every", "a", "an", "off", "out", "of", "on", "up", "with", "and",
    "number", "no", "next", "set", "existing", "scheduled", "pending", "still",
})
_MISSED_RE = re.compile(r"\b(?:missed|miss|overdue|slipped|forgot|skipped)\b", re.IGNORECASE)
_ALL_RE = re.compile(r"\b(?:all|everything|every)\b", re.IGNORECASE)
_INDEX_RE = re.compile(r"(?:\breminder\s+|#|\bnumber\s+|\bno\.?\s*)(\d{1,3})\b", re.IGNORECASE)

# A fragment returned by dateparser's `search_dates()` is only trusted as an
# actual date/time reference if it contains a digit or one of these
# unambiguous temporal keywords. Without this filter, `search_dates()`
# regularly misfires on ordinary words inside a reminder task — e.g. a task
# like "email May about the report" or "text August" gets a chunk of the
# task's own text ("May", "August", ...) parsed as a date, silently
# producing a *wrong* reminder time instead of no match at all.
_TEMPORAL_KEYWORD_RE = re.compile(
    r"\d|\b(today|tomorrow|tonight|yesterday|noon|midnight|morning|afternoon"
    r"|evening|night|next|this coming|monday|tuesday|wednesday|thursday"
    r"|friday|saturday|sunday|week|weekend|month|year|hour|hours|minute"
    r"|minutes|sec|second|seconds|am|pm|o'clock)\b",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ChronosError(Exception):
    """Base exception for ChronosEngine failures."""


class WeatherFetchError(ChronosError):
    """Raised when the weather API call fails."""


class ReminderParseError(ChronosError):
    """Raised when a reminder time cannot be parsed."""


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class ChronosEngine(ChronosPlanningMixin, BaseModule):
    """
    Time, date, weather, and reminder module.

    Parameters
    ----------
    memory:
        Optional Mnemosyne memory engine for persisting reminders and
        reading user preferences (location, timezone).
    city_coords:
        Optional mapping of ``{city_name_lower: (lat, lon)}`` that extends
        or overrides ``_CITY_COORDS``.
    local_tz:
        IANA timezone string for local-time display (e.g. ``"Asia/Kolkata"``).
        Defaults to UTC when omitted or invalid.
    hermes, artemis, dionysus:
        Optional sibling modules used by the "what's on my plate" aggregator
        and weather-triggered suggestions. They are
        usually attached after construction with ``attach_sources`` because
        Chronos is registered before they exist.
    notify:
        ``callable(text)`` used to announce fired reminders. Defaults to
        emitting ``speak`` on the event bus.
    clock:
        Zero-arg callable returning the current aware datetime (tests).
    skip_public_holidays:
        When True, reminders that skip holidays also skip *public* holidays
        (looked up via Nager.Date); user-marked days always count.
    holiday_country:
        ISO country code for public-holiday lookups (default ``IN``).
    exports_dir:
        Where ICS exports are written (default ``data/exports``).
    default_snooze_minutes:
        Length of a snooze when the user doesn't say.
    proactive_weather:
        When True the scheduler warns once each morning if rain threatens an
        outdoor plan in today's agenda.
    """
    SKILLS = "modules.chronos.skills"

    name = "chronos"

    _INTENTS: frozenset[str] = frozenset(
        {
            "get_time", "get_date", "get_weather", "set_reminder", "get_holiday",
            # Reminder management
            "list_reminders", "cancel_reminder", "snooze_reminder",
            "get_agenda", "mark_holiday", "unmark_holiday", "save_place",
            "export_calendar", "import_calendar", "weather_plan",
            # The few things that need attention this week
            "weekly_focus",
            # World clock and time zones, date maths, timers, stopwatch, countdowns, free time, air, sun
            "convert_time", "meeting_planner", "date_math", "timer", "stopwatch", "countdown",
            "find_free_time", "air_quality", "sun_times",
        }
    ) | PLANNING_INTENTS     # time blocks, backward planning, smart snooze (modules/chronos/planning.py)

    # Mnemosyne announces device-location changes; location reminders fire from them.
    EVENT_SUBSCRIPTIONS = {"location.changed": "on_location_event"}
    QUERIES = {"day_load": "query_day_load", "due_reminders": "query_due_reminders",
               "free_time_today": "query_free_time_today", "free_slots": "query_free_slots", "coming_reminders": "query_coming_reminders"}

    def __init__(
        self,
        memory: Any = None,
        city_coords: Optional[CityCoords] = None,
        local_tz: Optional[str] = None,
        *,
        store: Any = None,
        hermes: Any = None,
        artemis: Any = None,
        dionysus: Any = None,
        notify: Optional[Callable[[str], None]] = None,
        clock: Optional[Callable[[], datetime]] = None,
        skip_public_holidays: bool = False,
        holiday_country: Optional[str] = None,
        exports_dir: Optional[str] = None,
        default_snooze_minutes: float = 10,
        proactive_weather: bool = False,
        data_dir: Optional[str] = None,
        work_hours: tuple = (9, 18),
    ) -> None:
        """Initialise the ``ChronosEngine``.

        Args:
            memory (Any): Unused; kept so older callers still work. Chronos keeps its own database and reads
                preferences from Mnemosyne through the Query Port.
            city_coords (Optional[CityCoords]): Optional mapping of ``{city_name_lower: (lat, lon)}`` that
                extends or overrides ``_CITY_COORDS``.
            local_tz (Optional[str]): IANA timezone string for local-time display (e.g. ``"Asia/Kolkata"``).
                Defaults to UTC when omitted or invalid.
            store (Any): Chronos's reminder store (``modules/chronos/store.py``). When omitted, one is opened under
                *data_dir* if that is given; with neither, reminders are one-shot and not saved. Optional.
            hermes (Any): Unused; calendar events come from Hermes's ``upcoming_events`` query. Optional.
            artemis (Any): Unused; goals come from Artemis's ``active_goals`` query. Optional.
            dionysus (Any): Unused; indoor ideas are asked of Dionysus through a plan step. Optional.
            notify (Optional[Callable[[str], None]]): ``callable(text)`` used to announce fired reminders.
                Defaults to emitting ``speak`` on the event bus.
            clock (Optional[Callable[[], datetime]]): Zero-arg callable returning the current aware datetime
                (tests). Optional.
            skip_public_holidays (bool): When True, reminders that skip holidays also skip *public* holidays
                (looked up via Nager.Date); user-marked days always count. Defaults to ``False``.
            holiday_country (Optional[str]): ISO country code for public-holiday lookups (default ``IN``).
            exports_dir (Optional[str]): Where ICS exports are written (default ``data/exports``).
            default_snooze_minutes (float): Length of a snooze when the user doesn't say. Defaults to ``10``.
            proactive_weather (bool): When True the scheduler warns once each morning if rain threatens an
                outdoor plan in today's agenda. Defaults to ``False``.
            data_dir (Optional[str]): Path of the data folder. Optional.
            work_hours (tuple): Your working hours. Defaults to ``(9, 18)``.
        """
        self._coords: CityCoords = {**_CITY_COORDS, **(city_coords or {})}
        self._tz = _resolve_tz(local_tz)
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(timezone.utc))
        from modules.chronos.sources import CalendarSource, GoalsSource
        self._hermes = CalendarSource(self)
        self._artemis = GoalsSource(self)
        self._notify = notify or _default_notify
        self._country = (holiday_country or _DEFAULT_COUNTRY).upper()
        self._exports_dir = Path(exports_dir or _DEFAULT_EXPORTS_DIR)
        self._proactive_weather = proactive_weather
        self._weather_checked_on: Optional[date] = None
        self._weather_attempts = 0
        self._weather_next_try: Optional[datetime] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._data_dir = Path(data_dir or "data/chronos")
        self._work_hours = (int(work_hours[0]), int(work_hours[1]))
        self._timers = None             # built on first use (they're saved under data_dir)
        self._countdowns = None
        self._stopwatch = None

        # Reminders, holidays and places live in Chronos's own database. The check is made on the
        # *class* so that a MagicMock stand-in (which invents any attribute you ask it for) is not
        # mistaken for a real store; such a stand-in keeps the basic one-shot behaviour.
        self._svc: Optional[ReminderService] = None
        if store is None and data_dir:
            from modules.chronos.store import ChronosStore
            store = ChronosStore(str(self._data_dir / "chronos.db"))
        self._store = store
        # Time blocks live in Chronos's database (an in-memory one when there's no file).
        from .blocks import TimeBlocks
        try:
            self._blocks = TimeBlocks(getattr(store, "db_path", None) if isinstance(getattr(store, "db_path", None), str)
                                      else ":memory:")
        except Exception:
            logger.warning("Time blocks unavailable.", exc_info=True)
            self._blocks = None
        if store is not None and callable(getattr(type(store), "add_reminder_full", None)):
            lookup = None
            if skip_public_holidays:
                lookup = lambda iso: is_public_holiday(iso, self._country)  # noqa: E731
            self._svc = ReminderService(
                store,
                self._tz,
                clock=self._clock,
                public_holiday_lookup=lookup,
                default_snooze=timedelta(minutes=default_snooze_minutes or 10),
            )
        logger.info(
            "ChronosEngine ready (tz=%s, cities=%d, reminders=%s).",
            self._tz,
            len(self._coords),
            "full" if self._svc else "basic",
        )

    def attach_sources(
        self, hermes: Any = None, artemis: Any = None, dionysus: Any = None,
    ) -> None:
        """Kept so older wiring still runs; it does nothing.

        The agenda reads calendar events and goals through the Query Port, and
        indoor ideas are asked of Dionysus through a plan step, so Chronos keeps
        no reference to those modules.

        Args:
            hermes (Any): Ignored. Optional.
            artemis (Any): Ignored. Optional.
            dionysus (Any): Ignored. Optional.
        """

    def ask(self, module: str, name: str, params: Optional[dict] = None, default: Any = None) -> Any:
        """Ask another module a read-only question (used by the agenda's sources).

        Args:
            module (str): The module that owns the data.
            name (str): Query name.
            params (Optional[dict]): Query parameters. Optional.
            default (Any): Returned when the query is unavailable. Optional.

        Returns:
            Any: The answer, or *default*.
        """
        return self.queries.ask(module, name, params, default=default)

    def query_free_time_today(self, params: dict) -> dict:
        """Free time left today, from your reminders, calendar and time blocks, for other modules.

        Args:
            params (dict): ``window`` as ``[start_hour, end_hour]`` (default 8 to 23).

        Returns:
            dict: ``minutes`` free in total, ``longest`` free stretch in minutes, and ``next_free`` (ISO) or None.
        """
        from . import clock as clk
        now = self._now_in(self._tz)
        win = params.get("window") or (8, 23)
        try:
            slots = clk.free_slots(self._busy_for(now.date()), now.date(), self._tz, now,
                                   window=(int(win[0]), int(win[1])), min_minutes=15)
        except Exception:
            logger.debug("free_time_today failed", exc_info=True)
            return {"minutes": 0, "longest": 0, "next_free": None}
        return {"minutes": sum(s.minutes for s in slots), "longest": max((s.minutes for s in slots), default=0),
                "next_free": slots[0].start.isoformat() if slots else None}

    def query_free_slots(self, params: dict) -> list[dict]:
        """Your free stretches on the coming days, without saying what fills the rest.

        Args:
            params (dict): ``days`` to look at (1 to 31, default 7), ``first`` (ISO day, default today), ``window`` as
                ``[start_hour, end_hour]`` (default 8 to 22) and ``min_minutes`` (default 30).

        Returns:
            list[dict]: ``start``, ``end`` (ISO) and ``minutes``, in order.
        """
        from . import clock as clk
        now, win = self._now_in(self._tz), params.get("window") or (8, 22)
        first, out = max(now.date(), datetime.fromisoformat(params["first"]).date() if params.get("first") else now.date()), []
        for n in range(max(1, min(31, int(params.get("days") or 7)))):
            day = first + timedelta(days=n)
            out += [{"start": s.start.isoformat(), "end": s.end.isoformat(), "minutes": s.minutes}
                    for s in clk.free_slots(self._busy_for(day), day, self._tz, now, window=(int(win[0]), int(win[1])), min_minutes=int(params.get("min_minutes") or 30))]
        return out

    def query_coming_reminders(self, params: dict) -> list[dict]:
        """Open reminders with a time in the coming days, for a joint look at your deadlines.

        Args:
            params (dict): ``days`` ahead (1 to 60, default 7).

        Returns:
            list[dict]: ``text`` and ``due`` (ISO, your time zone), in order.
        """
        now, out = self._now_in(self._tz), []
        for r in self._store.list_reminders("pending"):
            try:
                due = datetime.fromisoformat(str(r.get("due_time")).replace("Z", "+00:00"))
            except ValueError:
                continue
            due = (due if due.tzinfo else due.replace(tzinfo=timezone.utc)).astimezone(self._tz)
            if now <= due <= now + timedelta(days=max(1, min(60, int(params.get("days") or 7)))):
                out.append({"text": str(r.get("text") or ""), "due": due.isoformat()})
        return out

    def query_due_reminders(self, params: dict) -> list[dict]:
        """Reminders that are due now and not yet done, for other modules through the Query Port.

        Args:
            params (dict): Unused; present for the Query Port's calling convention.

        Returns:
            list[dict]: The due reminder rows.
        """
        getter = getattr(self._store, "get_due_reminders_full", None)
        return [dict(r) for r in (getter() or [])] if callable(getter) else []

    def query_day_load(self, params: dict) -> dict[str, int]:
        """How many pending reminders fall on each coming day, for the Oracle's collision check.

        Args:
            params (dict): ``days`` ahead to look (default 14).

        Returns:
            dict[str, int]: ISO date (in your time zone) to number of reminders.
        """
        lister = getattr(self._store, "list_reminders", None)
        if not callable(lister):
            return {}
        days = max(1, min(60, int(params.get("days") or 14)))
        today = self._clock().astimezone(self._tz).date()
        out: dict[str, int] = {}
        for r in lister("pending"):
            try:
                due = datetime.fromisoformat(str(r.get("due_time")).replace("Z", "+00:00"))
            except (TypeError, ValueError):
                continue
            if due.tzinfo is None:
                due = due.replace(tzinfo=timezone.utc)
            d = due.astimezone(self._tz).date()
            if today <= d <= today + timedelta(days=days):
                out[d.isoformat()] = out.get(d.isoformat(), 0) + 1
        return out

    def export_reminders(self) -> list[dict]:
        """Every reminder in Chronos's database, for CSV/JSON export.

        Returns:
            list[dict]: One dict per reminder, any status; empty when reminders aren't saved.
        """
        lister = getattr(self._store, "list_reminders", None)
        return list(lister(status=None)) if callable(lister) else []

    def on_location_event(self, envelope: dict) -> None:
        """Handle Mnemosyne's ``location.changed`` event.

        Args:
            envelope (dict): The event envelope.
        """
        p = envelope.get("payload") or {}
        try:
            self.on_location(float(p["lat"]), float(p["lon"]), p.get("source"))
        except (KeyError, TypeError, ValueError):
            logger.debug("location event without usable coordinates: %r", p)

    @property
    def extended(self) -> bool:
        """True when the database-backed reminder features are available.

        Returns:
            bool: True if the database-backed reminder features are available, otherwise False.
        """
        return self._svc is not None

    def _now_in(self, tz: Any) -> datetime:
        """The present time in a zone.

        Args:
            tz (Any): Time zone to use.

        Returns:
            datetime: The present time in a zone.
        """
        return self._clock().astimezone(tz)

    def dashboard_data(self, horizon_days: int = 7) -> dict:
        """Today's agenda plus the reminders due over the next *horizon_days*.

        Read-only and structured, for the web dashboard. Today's list
        is the full agenda (reminders, calendar events, goals due). The look
        ahead is reminders only: asking the calendar for each future day would
        mean a Google round-trip per day every time the page refreshes.

        Args:
            horizon_days (int): How many days ahead. Defaults to ``7``.

        Returns:
            dict: A dictionary with ``date``, ``timezone``, ``holiday``, ``today``, ``notes`` and
                ``upcoming``.
        """
        from datetime import timedelta

        now = self._now_in(self._tz)
        today = now.date()
        agenda = agenda_mod.build_agenda(
            self._svc, today, self._tz, now, hermes=self._hermes, artemis=self._artemis, blocks=self._blocks,
        )
        upcoming: list[dict] = []
        if self._svc is not None:
            for offset in range(1, max(1, int(horizon_days)) + 1):
                day = today + timedelta(days=offset)
                items, _skipped = agenda_mod.reminder_items(self._svc, day, self._tz, now)
                for item in items:
                    d = item.to_dict()
                    d["day"] = day.isoformat()
                    upcoming.append(d)
        return {
            "date": today.isoformat(),
            "timezone": str(self._tz),
            "holiday": agenda.holiday,
            "today": [i.to_dict() for i in agenda.items],
            "notes": list(agenda.notes),
            "upcoming": upcoming,
        }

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
            return self._dispatch(intent, entities or {}, context or {})
        except Exception:
            logger.exception(
                "ChronosEngine.handle() raised for intent=%s.", intent
            )
            return _err("Something went wrong in the time module.")

    def inbox_items(self) -> list[dict]:
        """Reminders that are overdue (urgent) or due in the next 24 hours. Read-only.

        Returns:
            list[dict]: Reminders that are overdue (urgent) or due in the next 24 hours.
        """
        db = self._store
        if db is None or not hasattr(db, "list_reminders"):
            return []
        now = datetime.now(timezone.utc)
        out = []
        for r in db.list_reminders("pending"):
            due_raw = r.get("due_time")
            if not due_raw:
                continue
            try:
                due = datetime.fromisoformat(str(due_raw).replace("Z", "+00:00"))
            except ValueError:
                continue
            if due.tzinfo is None:
                due = due.replace(tzinfo=timezone.utc)
            hours = (due - now).total_seconds() / 3600
            if hours > 24:
                continue
            local = due.astimezone(self._tz)
            when = f"overdue since {local:%a %H:%M}" if hours < 0 else f"due {local:%a %H:%M}"
            out.append({"key": f"reminder:{r.get('id')}", "kind": "reminder", "title": str(r.get("text") or "reminder"),
                        "detail": when, "priority": 2 if hours < 0 else 1, "due": due.isoformat()})
        return out

    def get_context(self) -> dict:
        """Return a lightweight time context for NLU enrichment.

        Returns:
            dict: A dictionary with ``current_time``, ``current_date``, ``hour``, ``day_of_week``
                and ``timezone``.
        """
        try:
            now = self._now_in(self._tz)
            return {
                "current_time": now.strftime("%I:%M %p"),
                "current_date": now.strftime("%A, %B %d, %Y"),
                "hour": now.hour,
                "day_of_week": now.strftime("%A"),
                "timezone": str(self._tz),
            }
        except Exception:
            logger.exception("get_context() failed.")
            return {}

    # ------------------------------------------------------------------
    # Private – dispatcher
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
        if intent == "get_time":
            # The NLU has been observed to return "get_time" (high confidence)
            # for phrasings like "what is todays date" that are clearly
            # asking for the date, not the clock time — e.g. it fires on
            # "what is" / "todays" and never notices "date" is the actual
            # subject. A raw_query containing "date" but not "time"/"clock"
            # is unambiguous enough to safely redirect rather than answer
            # the wrong question with high confidence.
            raw = (entities.get("raw_query") or "").lower()
            if "date" in raw and "time" not in raw and "clock" not in raw:
                return self._get_date()
            world = self._world_time(entities)
            if world is not None:
                return world
            return self._get_time()
        if intent == "get_date":
            return self._get_date()
        if intent == "get_weather":
            return self._get_weather(entities, context)
        if intent == "set_reminder":
            return self._set_reminder(entities)
        if intent == "get_holiday":
            return self._get_holiday(entities)
        if intent == "list_reminders":
            return self._list_reminders(entities)
        if intent == "cancel_reminder":
            return self._cancel_reminder(entities)
        if intent == "snooze_reminder":
            return self._snooze_reminder(entities)
        if intent in PLANNING_INTENTS:
            return self._dispatch_planning(intent, entities)
        if intent == "get_agenda":
            return self._get_agenda(entities)
        if intent == "weekly_focus":
            return self._weekly_focus(entities)
        if intent == "mark_holiday":
            return self._mark_holiday(entities, add=True)
        if intent == "unmark_holiday":
            return self._mark_holiday(entities, add=False)
        if intent == "save_place":
            return self._save_place(entities)
        if intent == "export_calendar":
            return self._export_calendar(entities)
        if intent == "import_calendar":
            return self._import_calendar(entities)
        if intent == "weather_plan":
            return self._weather_plan(entities)
        handlers = {"convert_time": self._convert_time, "meeting_planner": self._meeting_planner,
               "date_math": self._date_math, "timer": self._timer, "stopwatch": self._stopwatch_intent,
               "countdown": self._countdown, "find_free_time": self._find_free_time,
               "air_quality": self._air_quality, "sun_times": self._sun_times}
        if intent in handlers:
            return handlers[intent](entities)
        return _err(f"Unknown intent: {intent!r}")

    # ------------------------------------------------------------------
    # World clock, date maths, timers, stopwatch, countdowns, free time, air, sun
    # ------------------------------------------------------------------

    @staticmethod
    def _raw(entities: dict) -> str:
        """Your words, as they were said.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            str: Your words, as they were said.
        """
        return str(entities.get("raw_query") or entities.get("query") or entities.get("text") or "")

    def _home_label(self) -> str:
        """What your place is called in answers.

        Returns:
            str: What your place is called in answers.
        """
        return "you"

    def _world_time(self, entities: dict) -> Optional[dict]:
        """Answer what time it is elsewhere.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            Optional[dict]: Response dict with the reply text under ``response``.
        """
        from . import clock as clk
        raw = self._raw(entities)
        loc = (entities.get("location") or "").strip()
        places = clk.find_places(f"{loc} {raw}" if loc and loc.lower() not in raw.lower() else raw)
        home = getattr(self._tz, "key", None)
        places = [p for p in places if p.zone != home] or ([] if not places else [])
        if not places:
            return None
        now = self._clock()
        text = clk.world_time(places, now, self._tz)
        return _ok(text, data={"places": [{"place": p.label, "zone": p.zone,
                                           "time": now.astimezone(ZoneInfo(p.zone)).isoformat()} for p in places]},
                   confidence=0.95)

    def _convert_time(self, entities: dict) -> dict:
        """Answer requests such as "what's 3 pm IST in London time".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from . import clock as clk
        raw = self._raw(entities)
        r = clk.convert(raw, self._clock(), self._tz)
        if r is None:
            world = self._world_time(entities)
            if world is not None:
                return world
            return _clarify("Which time and where? For example: \"what's 3 pm IST in London\" or "
                            "\"convert 9 am PST to IST\".")
        return _ok(r["text"], data=r, confidence=0.95)

    def _meeting_planner(self, entities: dict) -> dict:
        """Find a time for a meeting that suits people in several time zones.

        Say, for example: "best time for a call with London and New York".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from . import clock as clk
        raw = self._raw(entities)
        places = clk.find_places(raw)
        home = getattr(self._tz, "key", "UTC")
        zones = [("you", home)] + [(p.label, p.zone) for p in places if p.zone != home]
        seen, uniq = set(), []
        for label, z in zones:
            if z not in seen:
                seen.add(z)
                uniq.append((label, z))
        if len(uniq) < 2:
            return _clarify("With whom, or which cities? For example: \"best time for a call with London and "
                            "New York\".")
        today = self._now_in(self._tz).date()
        day = today + timedelta(days=1) if re.search(r"\btomorrow\b", raw, re.I) else today
        res = clk.meeting_slots(uniq, day, self._work_hours)
        others = ", ".join(l for l, _ in uniq[1:])
        lines = "\n".join(f"- {w}" for w in res["windows"])
        return _ok(f"For you and {others} on {day:%A %d %b}, the best time ({res['level']}):\n{lines}",
                   data={**res, "day": day.isoformat()}, confidence=0.9)

    def _countdown_board(self):
        """The countdowns, opened on first use.

        Returns:
            The countdowns, opened on first use.
        """
        if self._countdowns is None:
            from .timers import CountdownBoard
            self._countdowns = CountdownBoard(self._data_dir / "countdowns.json")
        return self._countdowns

    def _date_math(self, entities: dict) -> dict:
        """Answer questions about dates: how long until, how long since, which weekday.

        Say, for example: "how many days until 15 January".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from . import clock as clk
        raw = self._raw(entities)
        today = self._now_in(self._tz).date()
        board = self._countdown_board()
        holidays = []
        if self._svc is not None:
            try:
                for off in range(0, 400):
                    d = today + timedelta(days=off)
                    if self._svc.holiday_label(d):
                        holidays.append(d)
            except Exception:
                holidays = []
        r = clk.date_answer(raw, today, named=board.date_of, holidays=holidays)
        if r is None:
            return _clarify("Ask me things like \"how many days until 15 January\", \"what day is 15 August "
                            "2027\", \"what's the date 45 days from today\" or \"working days until month end\".")
        return _ok(r["text"], data=r, confidence=0.95)

    def _countdown(self, entities: dict) -> dict:
        """Count the days until something.

        Say, for example: "count down to my thesis defence on 20 January".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from . import clock as clk
        raw = self._raw(entities)
        low = raw.lower()
        board = self._countdown_board()
        today = self._now_in(self._tz).date()
        m = re.search(r"\b(?:delete|remove|cancel|stop|forget|clear)\s+(?:the\s+|my\s+)?(.+?)\s+count ?down\b", low) or \
            re.search(r"\b(?:delete|remove|cancel|stop|forget|clear)\b.*?\bcount ?down\b(?:\s+(?:to|for))?\s*(.*)$", low)
        if m:
            name = (m.group(1) or "").strip(" ?.!")
            k = board.remove(name)
            return _ok(f"Removed the countdown to {k}." if k else "I don't have a countdown like that.",
                       data={"removed": k}, confidence=0.9 if k else 0.5)
        m = re.search(r"\bcount ?down (?:to|for|until|till)\s+(.+?)\s+(?:on|is on|is|at|in)\s+(.+?)[.!?]*$", raw, re.I) or \
            re.search(r"\b(?:add|create|start|set(?: up)?) (?:a )?count ?down (?:to|for)\s+(.+?)\s+(?:on|is on|at)\s+(.+?)[.!?]*$", raw, re.I) or \
            re.search(r"\bmy\s+(.+?)\s+is on\s+(.+?)[.!?,]*\s*(?:count ?down|track it|remember)", raw, re.I)
        if m:
            when = clk.parse_day(m.group(2), today, "future")
            if when is None:
                return _clarify(f"When is {m.group(1)}?")
            k = board.add(m.group(1), when)
            n = (when - today).days
            return _ok(f"Counting down to {k}: {clk._span(n)} to go ({when:%A %d %b %Y}). Ask \"how many days "
                       f"until {k}\" any time.", data={"name": k, "date": when.isoformat(), "days": n})
        items = board.items()
        if not items:
            return _ok("No countdowns yet. Say \"count down to my thesis defence on 20 January\".",
                       data={"countdowns": []}, confidence=0.8)
        lines = []
        for k, d in items:
            n = (d - today).days
            lines.append(f"- {k}: " + ("today!" if n == 0 else f"{clk._span(n)} to go ({d:%a %d %b})" if n > 0
                                       else f"{clk._span(-n)} ago"))
        return _ok("Your countdowns:\n" + "\n".join(lines),
                   data={"countdowns": [{"name": k, "date": d.isoformat()} for k, d in items]})

    def _timer_board(self):
        """The timers, opened on first use.

        Returns:
            The timers, opened on first use.
        """
        if self._timers is None:
            from .timers import TimerBoard
            self._timers = TimerBoard(self._data_dir / "timers.json",
                                      lambda text: self._safe_notify(text, urgent=True),
                                      clock=lambda: self._clock().timestamp())
        return self._timers

    def _timer(self, entities: dict) -> dict:
        """Start, show, halt or stop timers.

        Say, for example: "set a timer for 10 minutes for the pasta" or "set a timer for 1 minute
        for the pasta".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from .recurrence import parse_duration
        from .timers import say_duration
        raw = self._raw(entities)
        low = raw.lower()
        board = self._timer_board()
        now = self._clock().timestamp()
        label_m = re.search(r"\b(?:for|called|named)\s+(?:the\s+|my\s+)?([a-z][\w ]{1,30}?)(?:\s+timer)?\s*$", low) or \
            re.search(r"\b(?:the\s+|my\s+|a\s+)([a-z][\w ]{1,20}?)\s+timer\b", low)
        hint = label_m.group(1).strip() if label_m else ""
        hint = "" if hint in ("a", "the", "my", "minute", "minutes", "second", "hour") or re.match(r"\d", hint) else hint
        if re.search(r"\b(cancel|stop|delete|remove|kill|clear)\b", low):
            targets = board.list() if re.search(r"\ball\b", low) else board.find(hint)
            if not targets:
                return _ok("No timer is running.", data={}, confidence=0.7)
            if len(targets) > 1 and not re.search(r"\ball\b", low):
                return _clarify("Which one? " + ", ".join(f"{t.label} ({say_duration(t.left(now))} left)" for t in targets))
            for t in targets:
                board.cancel(t)
            return _ok("Cancelled " + ", ".join(f"the {t.label} timer" for t in targets) + ".",
                       data={"cancelled": [t.label for t in targets]})
        if re.search(r"\b(pause|hold)\b", low) or re.search(r"\b(resume|continue|unpause|restart)\b", low):
            targets = board.find(hint)
            if len(targets) != 1:
                return _clarify("Which timer?" if targets else "No timer is running.")
            t = board.pause(targets[0]) if re.search(r"\b(pause|hold)\b", low) else board.resume(targets[0])
            state = "paused" if t.paused_left is not None else "running"
            return _ok(f"The {t.label} timer is {state}, {say_duration(t.left(now))} left.", data={"label": t.label})
        extra = re.search(r"\b(?:add|another|extra|extend(?: it| the [\w ]+ timer)? by)\b", low)
        dur = parse_duration(raw)
        if extra and dur and board.list():
            targets = board.find(hint)
            if len(targets) != 1:
                return _clarify("Add it to which timer? " + ", ".join(t.label for t in targets))
            t = board.extend(targets[0], dur.total_seconds())
            return _ok(f"Added {say_duration(dur.total_seconds())}: the {t.label} timer has {say_duration(t.left(now))} left.",
                       data={"label": t.label, "left_s": t.left(now)})
        if dur and not re.search(r"\bhow (?:long|much)\b|\bleft\b|\bremaining\b", low):
            label = hint
            if not label:
                m2 = re.search(r"\btimer\s+(?:for\s+)?[\w .]*?\b(?:for|to)\s+(?:the\s+)?(.+)$", low)
                label = m2.group(1).strip(" .!") if m2 and not parse_duration(m2.group(1)) else ""
            secs = dur.total_seconds()
            short = (f"{int(secs // 3600)} h " if secs >= 3600 else "") + (f"{int(secs % 3600 // 60)} min" if secs % 3600 >= 60 else "")
            t = board.start(secs, label or (short.strip() or f"{int(secs)} s") + " timer")
            ends = datetime.fromtimestamp(t.ends_at, tz=timezone.utc).astimezone(self._tz)
            what = f"{t.label}, {say_duration(t.seconds)}" if label else f"{say_duration(t.seconds)}"
            return _ok(f"Timer set: {what} (rings at {ends.strftime('%I:%M:%S %p').lstrip('0')}).",
                       data={"id": t.id, "label": t.label, "seconds": t.seconds, "ends_at": ends.isoformat()})
        timers = board.find(hint) if hint else board.list()
        if not timers:
            return _ok("No timers running. Say \"set a timer for 10 minutes for the pasta\".", data={"timers": []},
                       confidence=0.8)
        parts = [f"{t.label}: {say_duration(t.left(now))} left" + (" (paused)" if t.paused_left is not None else "")
                 for t in timers]
        return _ok("; ".join(parts) + ".", data={"timers": [{"label": t.label, "left_s": t.left(now)} for t in timers]})

    def _stopwatch_intent(self, entities: dict) -> dict:
        """Start, halt or read the stopwatch.

        Say, for example: "start a stopwatch".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from .timers import Stopwatch, say_clock
        low = self._raw(entities).lower()
        if self._stopwatch is None:
            self._stopwatch = Stopwatch()
        sw = self._stopwatch
        if re.search(r"\breset\b|\bclear\b", low):
            sw.reset()
            return _ok("Stopwatch reset.", data={})
        if re.search(r"\blap\b|\bsplit\b", low):
            if not sw.running:
                return _ok("The stopwatch isn't running. Say \"start a stopwatch\".", data={}, confidence=0.6)
            n, split, total = sw.lap()
            return _ok(f"Lap {n}: {say_clock(split)} (total {say_clock(total)}).",
                       data={"lap": n, "split_s": split, "total_s": total})
        if re.search(r"\b(stop|pause|end|halt)\b", low):
            total = sw.stop()
            laps = "" if not sw.laps else f" over {len(sw.laps)} lap(s)"
            return _ok(f"Stopwatch stopped at {say_clock(total)}{laps}.", data={"total_s": total, "laps": sw.laps})
        if re.search(r"\b(start|begin|go|resume)\b", low) and not sw.running:
            resumed = sw.elapsed_before > 0
            sw.start()
            return _ok("Stopwatch running" + (f" again from {say_clock(sw.elapsed_before)}." if resumed else "."),
                       data={"running": True})
        if not sw.running and sw.elapsed_before == 0:
            sw.start()
            return _ok("Stopwatch started.", data={"running": True})
        return _ok(f"Stopwatch: {say_clock(sw.elapsed())}" + ("" if sw.running else " (stopped)") + ".",
                   data={"total_s": sw.elapsed(), "running": sw.running})

    def _day_from(self, raw: str):
        """The day that a sentence speaks of; today without one.

        Args:
            raw (str): Your own words.

        Returns:
            The day that a sentence speaks of; today without one.
        """
        from . import clock as clk
        today = self._now_in(self._tz).date()
        m = re.search(r"\b(today|tonight|tomorrow|day after tomorrow|(?:on |this |next )?(?:mon|tues|wednes|thurs|fri|satur|sun)day|"
                      r"on \d{1,2}(?:st|nd|rd|th)? \w+|on \w+ \d{1,2})\b", raw, re.I)
        if not m:
            return today
        word = m.group(1).lower()
        if word in ("today", "tonight"):
            return today
        return clk.parse_day(re.sub(r"^on\s+", "", word), today, "future") or today

    def _find_free_time(self, entities: dict) -> dict:
        """Answer requests such as "when am I free tomorrow afternoon for 2 hours".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from . import clock as clk
        from .recurrence import parse_duration
        raw = self._raw(entities)
        low = raw.lower()
        now = self._clock()
        day = self._day_from(raw)
        part = next((p for p in clk.PARTS if p in low), None)
        window = clk.PARTS[part] if part else (8, 22)
        want = parse_duration(raw)
        need = int(want.total_seconds() // 60) if want else 30
        agenda = agenda_mod.build_agenda(self._svc, day, self._tz, now, hermes=self._hermes, artemis=self._artemis,
                                     blocks=self._blocks)
        slots = clk.free_slots(agenda.items, day, self._tz, now, window=window, min_minutes=need)
        when = "today" if day == now.astimezone(self._tz).date() else f"{day:%A %d %b}"
        span = f" {part}" if part else ""
        if not slots:
            busy = [i for i in agenda.items if i.when is not None]
            return _ok(f"No {need}-minute gap{span} {when}" + (f": {len(busy)} things booked." if busy else "."),
                       data={"slots": [], "day": day.isoformat()}, confidence=0.85)
        fmt = lambda d: d.strftime("%I:%M %p").lstrip("0")
        lines = [f"- {fmt(s.start)} to {fmt(s.end)} ({s.minutes // 60} h {s.minutes % 60} min)" if s.minutes >= 60
                 else f"- {fmt(s.start)} to {fmt(s.end)} ({s.minutes} min)" for s in slots]
        note = "" if agenda.items else " (nothing is booked, as far as your reminders and calendar know)"
        return _ok(f"Free{span} {when}{note}:\n" + "\n".join(lines),
                   data={"slots": [{"start": s.start.isoformat(), "end": s.end.isoformat(), "minutes": s.minutes}
                                   for s in slots], "day": day.isoformat()}, confidence=0.9)

    def _place_for(self, entities: dict) -> tuple[str, float, float]:
        """The place that a request means, with its coordinates.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            tuple[str, float, float]: The place that a request means, with its coordinates.
        """
        raw = self._raw(entities)
        if not (entities.get("location") or "").strip():
            low = raw.lower()
            for name in sorted(self._coords, key=len, reverse=True):
                if re.search(rf"\b{re.escape(name)}\b", low):
                    entities = {**entities, "location": name}
                    break
        if not (entities.get("location") or "").strip():
            live = self._device_location()
            if live is not None:
                return "your location", live[0], live[1]
        name, lat, lon = self._resolve_coords(entities)
        return name.title() if name else "your area", lat, lon

    def _air_quality(self, entities: dict) -> dict:
        """Say how clean the air is.

        Say, for example: "how's the air quality in Pune".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from . import sky
        place, lat, lon = self._place_for(entities)
        tz = getattr(self._tz, "key", None) or "UTC"
        try:
            data = sky.fetch_air(lat, lon, tz)
        except Exception:
            logger.info("air quality fetch failed", exc_info=True)
            return _err("I couldn't fetch air quality right now.")
        in_india = 6 <= lat <= 37 and 68 <= lon <= 98
        text, info = sky.describe_air(data, place, self._now_in(self._tz), in_india)
        return _ok(text, data={"place": place, **info}, confidence=0.9 if info else 0.4)

    def _sun_times(self, entities: dict) -> dict:
        """Say when the sun rises and sets.

        Say, for example: "when is sunset today".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from . import sky
        place, lat, lon = self._place_for(entities)
        tz = getattr(self._tz, "key", None) or "UTC"
        try:
            data = sky.fetch_sun(lat, lon, tz)
        except Exception:
            logger.info("sun times fetch failed", exc_info=True)
            return _err("I couldn't fetch sunrise and sunset right now.")
        text, info = sky.describe_sun(data, place, self._now_in(self._tz))
        return _ok(text, data={"place": place, **info}, confidence=0.9 if info else 0.4)

    # ------------------------------------------------------------------
    # Private – time / date
    # ------------------------------------------------------------------

    def _get_time(self) -> dict:
        """Say what time it is.

        Say, for example: "what time is it".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        now = self._now_in(self._tz)
        return _ok(
            f"It's {now.strftime('%I:%M %p')}.",
            data={"time": now.isoformat()},
            confidence=1.0,
        )

    def _get_date(self) -> dict:
        """Say what day it is.

        Say, for example: "what is todays date" or "what's the date today".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        now = self._now_in(self._tz)
        return _ok(
            f"Today is {now.strftime('%A, %B %d, %Y')}.",
            data={"date": now.date().isoformat()},
            confidence=1.0,
        )

    # ------------------------------------------------------------------
    # Private – weather
    # ------------------------------------------------------------------

    def _get_weather(self, entities: dict, context: dict) -> dict:
        """Answer requests such as "aaj Mumbai mein mausam kaisa hai".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        explicit = (entities.get("location") or "").strip()
        live = None if explicit else self._device_location()
        if live is not None:
            # No place named: use where the user actually is right now.
            location = self.queries.ask("mnemosyne", "location_label", {}, default=None) or "your location"
            coords = live
        else:
            location = (
                explicit
                or self.queries.ask("mnemosyne", "preference", {"key": "location"}, default=None)
                or _DEFAULT_LOCATION
            ).strip()
            coords = self._coords.get(location.lower())

        using_fallback_location = coords is None
        if using_fallback_location:
            logger.info("Weather: location %r not recognized, using default.", location)
            coords = (_DEFAULT_LAT, _DEFAULT_LON)
        lat, lon = coords

        try:
            weather = _fetch_weather(lat, lon)
        except WeatherFetchError:
            logger.exception("Weather fetch failed for location=%r.", location)
            return _err("I couldn't fetch the weather right now.")

        condition = _WMO_CODES.get(
            weather.get("weathercode", weather.get("weather_code", -1)), ""
        )
        condition_str = f", {condition}" if condition else ""
        temp = weather.get("temperature", "?")
        wind = weather.get("windspeed", "?")

        if using_fallback_location:
            return _ok(
                f"I don't have coordinates for {location!r}, so here's the weather "
                f"for {_DEFAULT_LOCATION} instead: {temp}°C{condition_str}, wind {wind} km/h.",
                data={"location": _DEFAULT_LOCATION, "weather": weather, "requested_location": location},
                confidence=0.5,
            )

        return _ok(
            f"Currently in {location}: {temp}°C{condition_str}, "
            f"wind {wind} km/h.",
            data={"location": location, "weather": weather},
            confidence=0.95,
        )

    # ------------------------------------------------------------------
    # Private – creating reminders
    # ------------------------------------------------------------------

    def _set_reminder(self, entities: dict) -> dict:
        """Answer requests such as "kal shaam 6 baje dentist appointment ka reminder set karo".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        exact = self._set_reminder_exact(entities)
        if exact is not None:
            return exact
        fixed = str(entities.get("corrected") or "")
        if fixed:                                                # as you typed it first, and only then with the spelling repaired
            rest = {k: v for k, v in entities.items() if k != "corrected"}
            first = self._set_reminder(rest)
            if not (first.get("data") or {}).get("needs_clarification"):
                return first
            return self._set_reminder({**rest, "raw_query": fixed})
        if self._svc is None:
            return self._set_reminder_basic(entities)

        raw: str = entities.get("raw_query") or ""
        never = _impossible_date(raw)
        if never:
            return _clarify(never)
        task_hint = entities.get("task")
        date_hint: str = entities.get("date") or ""
        time_hint: str = entities.get("time") or ""
        # The NLU sometimes gives structured fields but no raw text.
        probe = raw or " ".join(
            str(x) for x in (task_hint, date_hint, time_hint) if x and str(x).lower() != "none"
        )

        # -- per-reminder time zone --------------------------------
        tz_name = resolve_timezone_name(entities.get("timezone") or entities.get("tz"))
        found_tz, work = extract_timezone(probe)
        tz_name = tz_name or found_tz
        rtz = to_zoneinfo(tz_name, self._tz)
        now = self._now_in(rtz)

        # -- holiday wording ---------------------------------------
        skip_holidays = False
        if _SKIP_HOLIDAYS_RE.search(work):
            skip_holidays = True
            work = _squash(_SKIP_HOLIDAYS_RE.sub(" ", work))
        if _WORKING_DAY_RE.search(work):
            skip_holidays = True

        # -- "when I get home" -------------------------------------
        place_label, work_no_place = _extract_place(work)

        # -- recurrence ---------------------------------------
        unsupported = unsupported_recurrence_reason(work_no_place)
        if unsupported:
            return _err(unsupported)
        rule, work_rec = extract_recurrence(work_no_place, now, rtz)
        if rule is not None and time_hint and not _has_clock_time(work_no_place):
            # "every weekday" + a separate time entity ("7am")
            if parse_time_of_day(time_hint) is not None:
                rule2, work_rec2 = extract_recurrence(f"{work_no_place} at {time_hint}", now, rtz)
                if rule2 is not None:
                    rule, work_rec = rule2, work_rec2

        if place_label and rule is not None:
            return _clarify(
                "I can remind you either when you arrive somewhere or on a repeating "
                "schedule, but not both in one reminder yet. Which would you like?"
            )

        if place_label:
            task = _extract_task(_squash(work_no_place), _clean_task_hint(task_hint, now, rtz))
            return self._create_place_reminder(task, place_label)

        if rule is not None:
            return self._create_recurring(
                rule, work_rec, task_hint, now, rtz, tz_name, skip_holidays,
            )
        return self._create_one_shot(
            work_no_place, task_hint, date_hint, time_hint, now, rtz, tz_name, skip_holidays,
        )

    def _set_reminder_exact(self, entities: dict) -> Optional[dict]:
        """Store a reminder another module asked for with an exact time (``task`` plus ISO ``due``).

        Plan steps from other modules (Ares's review dates, Apollo's regimen) pass the time already
        worked out, so no wording needs parsing.

        Args:
            entities (dict): ``task`` and ``due`` (ISO 8601 date-time); anything else goes the normal way.

        Returns:
            Optional[dict]: The response, or None when the request isn't in this form.
        """
        task = str(entities.get("task") or "").strip()
        due_raw = str(entities.get("due") or "").strip()
        if not task or not due_raw or entities.get("raw_query"):
            return None
        try:
            due = datetime.fromisoformat(due_raw.replace("Z", "+00:00"))
        except ValueError:
            return None
        if due.tzinfo is None:
            due = due.replace(tzinfo=self._tz)
        due_iso = due.astimezone(timezone.utc).replace(microsecond=0).isoformat()
        store = self._svc.store if self._svc is not None else self._store
        try:
            if hasattr(store, "reminder_exists") and store.reminder_exists(task, due_iso):
                rid = None
            elif hasattr(store, "add_reminder_full"):
                rid = store.add_reminder_full(task, due_iso)
            else:
                rid = store.add_reminder(task, due_iso)
        except Exception:
            logger.exception("exact reminder could not be saved (task=%r).", task)
            return _err("I understood the reminder but couldn't save it.")
        when = due.astimezone(self._tz).strftime("%A, %B %d at %I:%M %p")
        return _ok(f"Reminder set for {when}: {task}.", data={"task": task, "due": due_iso, "id": rid}, confidence=0.95)

    def _set_reminder_basic(self, entities: dict) -> dict:
        """The original one-shot behaviour (no extended database).

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw: str = entities.get("raw_query") or ""
        task = _extract_task(raw=raw, task_hint=entities.get("task"))
        date_hint: str = entities.get("date") or ""
        time_hint: str = entities.get("time") or ""
        now = self._now_in(self._tz)

        if raw and unsupported_recurrence_reason(raw):
            return _err(unsupported_recurrence_reason(raw))
        if raw and extract_recurrence(raw, now, self._tz)[0] is not None:
            return _clarify(
                "I can't set repeating reminders without my memory module running."
            )

        try:
            due_dt = _parse_reminder_time(
                raw=raw, date_hint=date_hint, time_hint=time_hint, base=now,
            )
        except ReminderParseError as exc:
            logger.warning("_set_reminder: time parse failed: %s", exc)
            return _clarify(
                "I couldn't understand the reminder time. "
                "Try something like 'remind me to call John at 3 PM tomorrow'."
            )

        due_iso = due_dt.isoformat()
        adder = getattr(self._store, "add_reminder", None)
        if callable(adder):
            try:
                adder(task, due_iso)
            except Exception:
                logger.exception("_set_reminder: failed to persist reminder (task=%r).", task)
                return _err("I understood the reminder but couldn't save it.")

        readable = due_dt.strftime("%A, %B %d at %I:%M %p")
        logger.info("Reminder set: task=%r due=%s", task, due_iso)
        return _ok(
            f"Reminder set: {task!r} on {readable}.",
            data={"task": task, "due": due_iso},
            confidence=0.95,
        )

    def _create_one_shot(
        self, work: str, task_hint: Any, date_hint: str, time_hint: str,
        now: datetime, rtz: Any, tz_name: Optional[str], skip_holidays: bool,
    ) -> dict:
        """Build a one shot.

        Args:
            work (str): The work.
            task_hint (Any): What the reminder is about.
            date_hint (str): The day as you said it.
            time_hint (str): The time as you said it.
            now (datetime): Current time (injectable for tests).
            rtz (Any): The time zone of the reminder.
            tz_name (Optional[str]): The name of the time zone, such as ``Asia/Kolkata``.
            skip_holidays (bool): Whether to move on to the next day when it is a holiday.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        assert self._svc is not None
        odd = _CONDITION_RE.search(work)
        if odd:
            return _clarify(f"I can't check \"{odd[0].strip()}\" when a reminder is due, so I haven't set it. Say it without that, or with \"unless it is a holiday\".")
        hints = " ".join(h for h in (date_hint, time_hint) if h and str(h).lower() != "none")
        found = when.read(work, now)
        if hints and (found is None or not found.time_said):            # what the language model took out, only where your own words say nothing
            found = when.read(f"{work if found else ''} {_hint_time(time_hint) if found else hints}".strip(), now) or found
        if found is None:
            logger.info("No time could be read from %r.", work[:80])
            if when.passed(work, now):
                return _clarify("That time has already passed today, so I haven't set it. Did you mean tomorrow? Say it again with the day.")
            return _clarify(
                "I couldn't understand the reminder time. "
                "Try something like 'remind me to call John at 3 PM tomorrow'."
            )
        due = found.at.replace(tzinfo=now.tzinfo)
        task = _task_of(found.rest) if when.read(work, now) else ""
        task = _clean_task_hint(task_hint, now, rtz) or task or _extract_task(raw=work, task_hint=None)
        at_nine = f" {found.note}" if found.note else ""

        rolled_note = ""
        if skip_holidays:
            new_due, rolled = self._svc.next_non_holiday(due, rtz)
            if rolled:
                label = self._svc.holiday_label(due.astimezone(rtz).date()) or "a holiday"
                rolled_note = (
                    f" That day is {label}, so I moved it to "
                    f"{describe_when(new_due, rtz, now)}."
                )
                due = new_due

        if self._svc.store.reminder_exists(task, due.replace(microsecond=0).isoformat()):
            return _ok(
                f"You already have a reminder for {task!r} at that time.",
                data={"task": task, "due": due.isoformat(), "duplicate": True},
                confidence=0.9,
            )
        try:
            rid = self._svc.create(task, due, tz_name=tz_name, skip_holidays=skip_holidays)
        except Exception:
            logger.exception("_set_reminder: failed to persist reminder (task=%r).", task)
            return _err("I understood the reminder but couldn't save it.")

        readable = due.strftime("%A, %B %d %Y at %I:%M %p" if abs((due - now).days) > 200 else "%A, %B %d at %I:%M %p")
        tz_note = f" ({_zone_label(tz_name)})" if tz_name else ""
        holiday_note = " I'll skip it on holidays." if skip_holidays and not rolled_note else ""
        logger.info("Reminder set: task=%r due=%s", task, due.isoformat())
        return _ok(
            f"Reminder set: {task!r} on {readable}{tz_note}.{at_nine}{rolled_note}{holiday_note}",
            data={"id": rid, "task": task, "due": due.isoformat(), "timezone": tz_name,
                  "skip_holidays": skip_holidays},
            confidence=0.95,
        )

    def _create_recurring(
        self, rule: Recurrence, remaining: str, task_hint: Any, now: datetime,
        rtz: Any, tz_name: Optional[str], skip_holidays: bool,
    ) -> dict:
        """Build a recurring.

        Args:
            rule (Recurrence): The rule to apply.
            remaining (str): What is left of the request.
            task_hint (Any): What the reminder is about.
            now (datetime): Current time (injectable for tests).
            rtz (Any): The time zone of the reminder.
            tz_name (Optional[str]): The name of the time zone, such as ``Asia/Kolkata``.
            skip_holidays (bool): Whether to move on to the next day when it is a holiday.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        assert self._svc is not None
        task = _extract_task(raw=remaining, task_hint=_clean_task_hint(task_hint, now, rtz))
        first = parse_iso(rule.anchor)
        if first is None:
            return _clarify("I couldn't work out when that should repeat first.")
        first = first.astimezone(rtz)

        # Study-like repeating reminders skip user-marked days off by default.
        auto_skip = False
        if not skip_holidays and _HOLIDAY_SENSITIVE_RE.search(task):
            skip_holidays = auto_skip = True

        if self._svc.store.reminder_exists(task, first.replace(microsecond=0).isoformat()):
            return _ok(
                f"You already have a repeating reminder for {task!r}.",
                data={"task": task, "duplicate": True}, confidence=0.9,
            )
        try:
            rid = self._svc.create(
                task, first, tz_name=tz_name, rule=rule, skip_holidays=skip_holidays,
            )
        except Exception:
            logger.exception("_set_reminder: failed to persist recurring reminder (task=%r).", task)
            return _err("I understood the reminder but couldn't save it.")

        when = describe_when(first, rtz, now)
        tz_note = f" ({_zone_label(tz_name)})" if tz_name else ""
        extra = ""
        if skip_holidays:
            extra = (
                " I'll skip days you've marked as holidays."
                if not auto_skip
                else " I'll skip days you've marked as holidays, since it sounds like a work or study day."
            )
        logger.info("Recurring reminder set: task=%r rule=%s first=%s", task, rule.to_json(), first.isoformat())
        return _ok(
            f"Okay, I'll remind you to {task} {rule.describe(rtz)}{tz_note}. "
            f"The first one is {when}.{extra}",
            data={
                "id": rid, "task": task, "due": first.isoformat(), "recurring": True,
                "recurrence": rule.describe(rtz), "timezone": tz_name,
                "skip_holidays": skip_holidays,
            },
            confidence=0.95,
        )

    def _create_place_reminder(self, task: str, label: str) -> dict:
        """Build a place reminder.

        Args:
            task (str): The task.
            label (str): Label text.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        assert self._svc is not None
        place = self._lookup_place(label)
        if place is None:
            return _clarify(
                f"I don't know where {label!r} is yet. When you're there, say "
                f"'this is {label}' and I'll remember it, then ask me again."
            )
        matched_label, lat, lon = place
        try:
            rid = self._svc.create(
                task, None,
                place={"label": matched_label, "lat": lat, "lon": lon,
                       "radius_m": DEFAULT_RADIUS_M, "armed": False},
            )
        except Exception:
            logger.exception("_set_reminder: failed to persist location reminder (task=%r).", task)
            return _err("I understood the reminder but couldn't save it.")

        armed = False
        loc = self._device_location()
        if loc is not None:
            armed = self._svc.arm_if_outside(rid, loc[0], loc[1])
        if armed:
            note = ""
        elif loc is None:
            note = (
                " I don't know where you are right now, so it will start watching once "
                f"I see you away from {matched_label}."
            )
        else:
            note = f" You're at {matched_label} now, so I'll wait until you've left and come back."
        return _ok(
            f"Okay, I'll remind you to {task} when you {_arrival_phrase(matched_label)}.{note}",
            data={"id": rid, "task": task, "place": matched_label, "armed": armed},
            confidence=0.9,
        )

    def _lookup_place(self, label: str) -> Optional[tuple[str, float, float]]:
        """The coordinates of a place you saved, also under a similar name.

        Args:
            label (str): Label text.

        Returns:
            Optional[tuple[str, float, float]]: The coordinates of a place you saved, also under a
                similar name. None when there is nothing to give.
        """
        assert self._svc is not None
        for cand in _PLACE_SYNONYMS.get(label, (label,)):
            try:
                row = self._svc.store.get_place(cand)
            except Exception:
                logger.exception("place lookup failed for %r", cand)
                row = None
            if row:
                return row["label"], float(row["lat"]), float(row["lon"])
        return None

    def _device_location(self) -> Optional[tuple[float, float]]:
        """Where your phone is, if it told.

        Returns:
            Optional[tuple[float, float]]: Where your phone is, if it told. None if ``not
                isinstance(loc, dict)`` or ``(KeyError, TypeError, ValueError)`` is caught.
        """
        loc = self.queries.ask("mnemosyne", "device_location", {}, default=None)
        if not isinstance(loc, dict):
            return None
        try:
            return float(loc["lat"]), float(loc["lon"])
        except (KeyError, TypeError, ValueError):
            return None

    # ------------------------------------------------------------------
    # Private – listing / cancelling / snoozing
    # ------------------------------------------------------------------

    def _need_extended(self, what: str) -> dict:
        """Say that reminders don't work without the memory module.

        Args:
            what (str): What is missing.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        return _err(
            f"I can't {what} because my memory module isn't running, so I have "
            "no stored reminders to work with."
        )

    def _list_reminders(self, entities: dict) -> dict:
        """Answer requests such as "what reminders do I have".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._svc is None:
            return self._need_extended("list your reminders")
        raw = entities.get("raw_query") or ""
        now = self._now_in(self._tz)

        if _MISSED_RE.search(raw):
            rows = self._svc.recently_missed(now=now)
            if not rows:
                return _ok("You haven't missed any reminders in the past week.",
                           data={"missed": []}, confidence=0.9)
            lines = [f"{r['text']} ({describe_when(parse_iso(r.get('due_time') or r.get('fired_at')), self._svc.zone_for(r), now)})"
                     for r in rows[:_SPOKEN_REMINDER_LIMIT]]
            n = len(rows)
            return _ok(
                f"You missed {n} reminder{'s' if n != 1 else ''} recently: " + "; ".join(lines) + ".",
                data={"missed": [_row_summary(r) for r in rows]}, confidence=0.9,
            )

        rows = self._svc.list_pending()
        hint = _command_hint(raw, entities.get("task"), extra_noise=_LIST_NOISE)
        if hint:
            rows = [r for r in rows if hint.lower() in (r.get("text") or "").lower()]
        if not rows:
            msg = f"You have no reminders about {hint!r}." if hint else "You have no reminders set."
            return _ok(msg, data={"reminders": []}, confidence=0.9)
        n = len(rows)
        parts = [f"{i}. {self._svc.describe_row(r, now)}"
                 for i, r in enumerate(rows[:_SPOKEN_REMINDER_LIMIT], start=1)]
        more = f" And {n - _SPOKEN_REMINDER_LIMIT} more." if n > _SPOKEN_REMINDER_LIMIT else ""
        return _ok(
            f"You have {n} reminder{'s' if n != 1 else ''}. " + " ".join(p + "." for p in parts) + more,
            data={"reminders": [_row_summary(r) for r in rows]}, confidence=0.95,
        )

    def _cancel_reminder(self, entities: dict) -> dict:
        """Answer requests such as "cancel the gym reminder".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._svc is None:
            return self._need_extended("cancel reminders")
        raw = entities.get("raw_query") or ""
        now = self._now_in(self._tz)
        pending = self._svc.list_pending()
        if not pending:
            return _ok("You have no reminders to cancel.", data={"cancelled": []}, confidence=0.9)

        # "cancel reminder 2" refers to the numbering `list_reminders` speaks.
        m = _INDEX_RE.search(raw)
        if m:
            idx = int(m.group(1))
            if 1 <= idx <= len(pending):
                return self._cancel_rows([pending[idx - 1]], now)
            return _clarify(f"You only have {len(pending)} reminder{'s' if len(pending) != 1 else ''}.")

        hint = _command_hint(raw, entities.get("task"))
        wants_all = bool(_ALL_RE.search(raw)) and not entities.get("task")
        if not hint:
            if wants_all:
                if len(pending) > 1 and not entities.get("sure"):
                    return {"response": f"That cancels all {len(pending)} reminders. Say yes to confirm.", "data": {"status": "confirm", "count": len(pending)}, "confidence": 0.95, "needs_confirmation": True,
                            "confirm_intent": "cancel_reminder", "confirm_entities": {"raw_query": raw, "sure": True}, "confirm_label": f"cancel all {len(pending)} reminders"}
                return self._cancel_rows(pending, now)
            if len(pending) == 1:
                return self._cancel_rows(pending, now)
            return self._ask_which(pending, "cancel", now)

        matches = self._svc.find_pending(hint)
        if not matches:
            # Fall back to the longest single word ("cancel my dentist appointment reminder").
            for word in sorted(set(hint.split()), key=len, reverse=True):
                if len(word) >= 4:
                    matches = self._svc.find_pending(word)
                    if matches:
                        break
        if not matches:
            return _ok(f"I couldn't find a reminder matching {hint!r}.",
                       data={"cancelled": []}, confidence=0.6)
        if len(matches) > 1 and not wants_all:
            return self._ask_which(matches, "cancel", now)
        return self._cancel_rows(matches, now)

    def _cancel_rows(self, rows: list[dict[str, Any]], now: datetime) -> dict:
        """Cancel some reminders and say which.

        Args:
            rows (list[dict[str, Any]]): Database rows.
            now (datetime): Current time (injectable for tests).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        assert self._svc is not None
        done = [r for r in rows if self._svc.cancel(r["id"])]
        if not done:
            return _err("I couldn't cancel that reminder.")
        if len(done) == 1:
            r = done[0]
            rule = ReminderService._rule_of(r)
            kind = "repeating reminder" if rule is not None else "reminder"
            return _ok(f"Cancelled the {kind} {r['text']!r}.",
                       data={"cancelled": [r["id"]]}, confidence=0.95)
        names = ", ".join(repr(r["text"]) for r in done[:5])
        more = f" and {len(done) - 5} more" if len(done) > 5 else ""
        return _ok(f"Cancelled {len(done)} reminders: {names}{more}.",
                   data={"cancelled": [r["id"] for r in done]}, confidence=0.95)

    def _ask_which(self, rows: list[dict[str, Any]], verb: str, now: datetime) -> dict:
        """Ask which of several reminders is meant.

        Args:
            rows (list[dict[str, Any]]): Database rows.
            verb (str): What you want to do, such as "delete".
            now (datetime): Current time (injectable for tests).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        assert self._svc is not None
        lines = [f"{r['text']} ({describe_when(self._svc._due_of(r), self._svc.zone_for(r), now)})"
                 for r in rows[:5]]
        return _clarify(
            f"Which one do you want to {verb}? " + "; ".join(lines) + ". "
            "You can say part of its name."
        )

    def _snooze_reminder(self, entities: dict) -> dict:
        """Answer requests such as "snooze that for 10 minutes".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._svc is None:
            return self._need_extended("snooze reminders")
        raw = entities.get("raw_query") or ""
        now = self._now_in(self._tz)
        duration = parse_duration(str(entities.get("duration") or "")) or parse_duration(raw)
        hint = _command_hint(strip_duration(raw), entities.get("task"))
        result = self._svc.snooze(text_hint=hint or None, duration=duration, now=now)
        if not result.get("ok"):
            reason = result.get("reason")
            if reason == "location":
                msg = "That's a place-based reminder, so there's no time to snooze."
            elif reason == "cancelled":
                msg = "That reminder was cancelled, so there's nothing to snooze."
            elif hint:
                msg = f"I couldn't find a reminder matching {hint!r} to snooze."
            else:
                msg = "There's nothing to snooze. No reminder has gone off recently."
            return _ok(msg, data={"snoozed": False, "reason": reason}, confidence=0.6)
        tz = result["tz"]
        when = describe_when(result["due"], tz, now)
        span = _fmt_duration(result["duration"])
        if result["mode"] == "postponed":
            msg = f"Pushed {result['text']!r} back by {span}. It's now due {when}."
        else:
            msg = f"Snoozed {result['text']!r} for {span}. I'll remind you again {when}."
        return _ok(
            msg,
            data={"snoozed": True, "id": result["id"], "text": result["text"],
                  "due": result["due"].isoformat(), "mode": result["mode"],
                  "snooze_count": result["snooze_count"]},
            confidence=0.95,
        )

    # ------------------------------------------------------------------
    # Private – "what's on my plate"
    # ------------------------------------------------------------------

    def _get_agenda(self, entities: dict) -> dict:
        """Say what is planned for a day.

        Say, for example: "what's on my plate today" or "what does my day look like tomorrow".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        now = self._now_in(self._tz)
        day = _resolve_day(entities.get("raw_query") or "", entities.get("date") or "", now)
        agenda = agenda_mod.build_agenda(
            self._svc, day, self._tz, now, hermes=self._hermes, artemis=self._artemis, blocks=self._blocks,
        )
        text = agenda_mod.format_agenda(agenda, now.date(), self._tz)
        return _ok(
            text,
            data={
                "date": day.isoformat(),
                "holiday": agenda.holiday,
                "items": [i.to_dict() for i in agenda.items],
                "notes": agenda.notes,
            },
            confidence=0.95,
        )

    # ------------------------------------------------------------------
    # Private – what needs attention this week
    # ------------------------------------------------------------------

    def _weekly_focus(self, entities: dict) -> dict:
        """Rank the next seven days' goals, deadlines, reminders and streaks
        into the few that need attention. Read-only; works with whichever
        sources are attached.

        Say, for example: "what actually needs my attention this week" or "based on my notes and my
        mood, what should I focus on today".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        now = self._now_in(self._tz)
        focus = agenda_mod.build_week_focus(
            self._svc, self._tz, now, hermes=self._hermes, artemis=self._artemis,
        )
        return _ok(
            agenda_mod.format_week_focus(focus),
            data={
                "start": focus.start.isoformat(),
                "days": focus.days,
                "considered": focus.considered,
                "items": [i.to_dict() for i in focus.items],
                "notes": focus.notes,
            },
            confidence=0.9,
        )

    # ------------------------------------------------------------------
    # Private – holidays the user marks
    # ------------------------------------------------------------------

    def _mark_holiday(self, entities: dict, *, add: bool) -> dict:
        """Answer requests such as "mark tomorrow as a holiday".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            add (bool): Whether to add the day (True) or to take it away.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._svc is None:
            return self._need_extended("track holidays")
        raw = entities.get("raw_query") or ""
        now = self._now_in(self._tz)
        days = _extract_day_range(raw, entities.get("date") or "", now)
        if days is None:
            upcoming = self._svc.store.list_holidays(now.date().isoformat())
            if upcoming and not add:
                pass
            if not add or not upcoming:
                return _clarify("Which day should I " + ("mark as a holiday?" if add else "unmark?"))
            names = ", ".join(_day_phrase(date.fromisoformat(h["day"]), now.date()) for h in upcoming[:5])
            return _ok(f"Your upcoming marked holidays: {names}.",
                       data={"holidays": upcoming}, confidence=0.7)
        if len(days) > _MAX_HOLIDAY_RANGE_DAYS:
            return _clarify(f"That's more than {_MAX_HOLIDAY_RANGE_DAYS} days. Give me a shorter range.")

        label = _holiday_label(raw, entities.get("label"))
        today = now.date()
        span = (_day_phrase(days[0], today) if len(days) == 1
                else f"{_day_phrase(days[0], today)} through {_day_phrase(days[-1], today)}")
        if add:
            new = [d for d in days if self._svc.store.add_holiday(d.isoformat(), label)]
            tag = f" ({label})" if label else ""
            if not new:
                return _ok(f"{span.capitalize()} {'was' if len(days) == 1 else 'were'} already marked as a holiday.",
                           data={"marked": [], "days": [d.isoformat() for d in days]}, confidence=0.9)
            what = "as a holiday" if len(days) == 1 else f"as holidays ({len(days)} days)"
            return _ok(
                f"Marked {span} {what}{tag}. Repeating study or work reminders, and any set to skip "
                "holidays, won't fire then.",
                data={"marked": [d.isoformat() for d in new], "label": label}, confidence=0.95,
            )
        removed = [d for d in days if self._svc.store.remove_holiday(d.isoformat())]
        if not removed:
            return _ok(f"{span.capitalize()} wasn't marked as a holiday.",
                       data={"unmarked": []}, confidence=0.8)
        return _ok(f"Unmarked {span}. Reminders will fire normally again.",
                   data={"unmarked": [d.isoformat() for d in removed]}, confidence=0.95)

    # ------------------------------------------------------------------
    # Private – named places
    # ------------------------------------------------------------------

    def _save_place(self, entities: dict) -> dict:
        """Answer requests such as "save my location as home".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._svc is None:
            return self._need_extended("remember places")
        raw = entities.get("raw_query") or ""
        label = _place_label_from_text(
            str(entities.get("place") or entities.get("label") or entities.get("name") or ""), raw,
        )
        if not label:
            return _clarify("What should I call this place? For example, 'this is home'.")

        coords: Optional[tuple[float, float]] = None
        try:
            if entities.get("lat") is not None and entities.get("lon") is not None:
                coords = (float(entities["lat"]), float(entities["lon"]))
        except (TypeError, ValueError):
            coords = None
        if coords is None:
            coords = self._device_location()
        if coords is None:
            return _err(
                "I don't know where you are right now. Share your location from the web app "
                "or Telegram, then tell me again."
            )
        try:
            self._svc.store.set_place(label, coords[0], coords[1])
        except Exception:
            logger.exception("save_place failed for %r", label)
            return _err("I couldn't save that place.")
        return _ok(
            f"Got it. I'll remember this spot as {label}. Now you can say "
            f"'remind me to ... when I get {label}'.",
            data={"place": label, "lat": coords[0], "lon": coords[1]}, confidence=0.95,
        )

    # ------------------------------------------------------------------
    # Private – ICS export / import
    # ------------------------------------------------------------------

    def _export_calendar(self, entities: dict) -> dict:
        """Answer requests such as "export my reminders to a calendar file".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._svc is None:
            return self._need_extended("export reminders")
        text, count, notes = self._svc.export_ics()
        if count == 0:
            extra = " " + " ".join(notes) if notes else ""
            return _ok("You have no exportable reminders." + extra,
                       data={"count": 0, "notes": notes}, confidence=0.8)
        stamp = self._now_in(self._tz).strftime("%Y%m%d_%H%M%S")
        path = self._exports_dir / f"hestia_reminders_{stamp}.ics"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
        except OSError:
            logger.exception("export_calendar: could not write %s", path)
            return _err("I couldn't write the calendar file.")
        msg = (
            f"Exported {count} reminder{'s' if count != 1 else ''} to {path}. "
            "You can import that file into any calendar app."
        )
        if notes:
            msg += " Note: " + " ".join(notes[:3])
        return _ok(msg, data={"path": str(path), "count": count, "notes": notes}, confidence=0.95)

    def _import_calendar(self, entities: dict) -> dict:
        """Answer requests such as "import reminders from my calendar file".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._svc is None:
            return self._need_extended("import a calendar")
        text = entities.get("ics_text")
        source = "the calendar data"
        if not text:
            raw = entities.get("raw_query") or ""
            candidate = entities.get("path") or entities.get("file")
            if not candidate:
                m = _ICS_PATH_RE.search(raw)
                candidate = m.group("path") if m else None
            if not candidate:
                return _clarify("Which calendar file? Give me the path to a .ics file.")
            path = Path(os.path.expanduser(str(candidate).strip().strip("'\"")))
            if path.suffix.lower() != ".ics":
                return _err("I can only import .ics calendar files.")
            try:
                if not path.is_file():
                    return _err(f"I couldn't find a file at {path}.")
                if path.stat().st_size > _ICS_MAX_BYTES:
                    return _err("That calendar file is too large to import (over 1 MB).")
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                logger.exception("import_calendar: could not read %s", path)
                return _err("I couldn't read that calendar file.")
            source = path.name
        elif len(str(text).encode("utf-8", errors="ignore")) > _ICS_MAX_BYTES:
            return _err("That calendar data is too large to import (over 1 MB).")

        result = self._svc.import_ics(str(text))
        n, skipped = len(result.created), len(result.skipped)
        if n == 0 and skipped == 0:
            return _ok(f"I didn't find any reminders I could import from {source}.",
                       data={"created": [], "skipped": [], "warnings": result.warnings}, confidence=0.7)
        parts = [f"Imported {n} reminder{'s' if n != 1 else ''} from {source}."]
        if skipped:
            parts.append(f"Skipped {skipped}: " + " ".join(result.skipped[:3]))
        if result.warnings:
            parts.append("Note: " + " ".join(result.warnings[:3]))
        return _ok(" ".join(parts),
                   data={"created": result.created, "skipped": result.skipped,
                         "warnings": result.warnings}, confidence=0.95)

    # ------------------------------------------------------------------
    # Private – weather-triggered suggestions
    # ------------------------------------------------------------------

    def _weather_plan(self, entities: dict) -> dict:
        """Say whether the weather spoils your plans, and what to do instead.

        Say, for example: "will the rain ruin my plans today" or "is it going to rain during my run
        tomorrow".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw = entities.get("raw_query") or ""
        now = self._now_in(self._tz)
        day = _resolve_day(raw, entities.get("date") or "", now)
        activity = str(entities.get("activity") or entities.get("task") or "").strip()

        items = agenda_mod.build_agenda(
            self._svc, day, self._tz, now, hermes=self._hermes, artemis=self._artemis, blocks=self._blocks,
        ).items
        adhoc = None
        if activity or agenda_mod.is_outdoor(raw):
            text = activity or _activity_from_text(raw)
            adhoc = agenda_mod.AgendaItem(None, "plan", text or "your plan")
            items = [*items, adhoc]

        try:
            forecast = self._forecast_for(entities)
        except WeatherFetchError:
            logger.exception("weather_plan: forecast fetch failed.")
            return _err("I couldn't fetch the forecast right now.")

        concerns = agenda_mod.assess_agenda(items, forecast, self._tz)
        when_label = agenda_mod.day_label(day, now.date())
        outlook = agenda_mod.rain_outlook(forecast, day, self._tz)
        data: dict[str, Any] = {
            "date": day.isoformat(),
            "concerns": [c.to_dict() for c in concerns],
            "rain_outlook": {"probability": outlook[0], "peak": outlook[1]} if outlook else None,
        }
        if outlook is None:
            return _ok(f"The forecast doesn't cover {when_label} yet.", data=data, confidence=0.6)

        if not concerns:
            outdoor = [i for i in items if agenda_mod.is_outdoor(i.text)]
            if outdoor:
                msg = (f"No rain worries for {when_label}. The peak chance is {outlook[0]}% "
                       f"around {outlook[1]}, so {outdoor[0].text!r} looks fine.")
            else:
                msg = (f"You've no outdoor plans {when_label}. For what it's worth, the peak rain "
                       f"chance is {outlook[0]}% around {outlook[1]}.")
            return _ok(msg, data=data, confidence=0.9)

        msg = agenda_mod.format_concerns(concerns, self._tz)
        wants_alt = bool(re.search(r"\b(?:indoor|indoors|instead|alternative|else|rain\s*plan)\b", raw, re.I))
        alt = self._indoor_alternative(concerns[0]) if wants_alt else None
        if alt:
            msg += f" Here's an indoor idea: {alt}"
            data["alternative"] = alt
        else:
            msg += " Want me to suggest something indoors instead, or would you rather move it?"
        return _ok(msg, data=data, confidence=0.9)

    def _indoor_alternative(self, concern: "agenda_mod.WeatherConcern") -> Optional[str]:
        """Ask Dionysus's outing planner for an indoor alternative.

        Args:
            concern ('agenda_mod.WeatherConcern'): What the weather would spoil.

        Returns:
            Optional[str]: The finished text. None when there is nothing to give.
        """
        topic = f"an indoor alternative to {concern.item.text}, because of {concern.condition}"
        result = self.actions.request("plan_outing", {"topic": topic, "raw_query": topic},
                                      label="suggest an indoor alternative")
        if not isinstance(result, dict) or result.get("proposed") or float(result.get("confidence") or 0) < 0.5:
            return None
        return (result.get("response") or "").strip() or None

    def _forecast_for(self, entities: dict) -> dict[str, Any]:
        """Fetch the forecast for the place of a request.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict[str, Any]: The forecast for the place of a request.
        """
        _, lat, lon = self._resolve_coords(entities)
        tz_key = getattr(self._tz, "key", None) or "UTC"
        return _fetch_forecast(lat, lon, tz_key)

    def _resolve_coords(self, entities: dict) -> tuple[str, float, float]:
        """Find the coordinates for a request: the named place, your saved one, or the usual.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            tuple[str, float, float]: In this order: ``_DEFAULT_LOCATION``, ``_DEFAULT_LAT`` and
                ``_DEFAULT_LON``.
        """
        loc = (entities.get("location") or "").strip()
        if not loc:
            loc = str(self.queries.ask("mnemosyne", "preference", {"key": "location"}, default="") or "").strip()
        coords = self._coords.get(loc.lower()) if loc else None
        if coords is not None:
            return loc, coords[0], coords[1]
        dev = self._device_location()
        if dev is not None:
            return "your location", dev[0], dev[1]
        return _DEFAULT_LOCATION, _DEFAULT_LAT, _DEFAULT_LON

    def _maybe_proactive_weather(self, now: Optional[datetime] = None) -> Optional[str]:
        """Once each morning, warn if rain threatens an outdoor plan today.

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            Optional[str]: Once each morning, warn if rain threatens an outdoor plan today. None
                when there is nothing to give.
        """
        if not self._proactive_weather:
            return None
        now = now or self._now_in(self._tz)
        today = now.date()
        if self._weather_checked_on == today or now.hour < _PROACTIVE_WEATHER_FROM_HOUR:
            return None
        if self._weather_next_try is not None and now < self._weather_next_try:
            return None
        try:
            forecast = self._forecast_for({})
        except WeatherFetchError:
            self._weather_attempts += 1
            if self._weather_attempts >= _WEATHER_MAX_ATTEMPTS:
                self._weather_checked_on, self._weather_attempts = today, 0
                self._weather_next_try = None
            else:
                self._weather_next_try = now + timedelta(minutes=_WEATHER_RETRY_MINUTES)
            return None
        self._weather_checked_on, self._weather_attempts, self._weather_next_try = today, 0, None
        try:
            agenda = agenda_mod.build_agenda(
                self._svc, today, self._tz, now, hermes=self._hermes, artemis=self._artemis, blocks=self._blocks,
            )
            concerns = agenda_mod.assess_agenda(agenda.items, forecast, self._tz)
        except Exception:
            logger.exception("proactive weather check failed.")
            return None
        if not concerns:
            return None
        msg = "Heads up: " + agenda_mod.format_concerns(concerns, self._tz)
        msg += " Ask me for an indoor alternative if you like."
        self._safe_notify(msg)
        return msg

    # ------------------------------------------------------------------
    # Scheduler, announcements, location feed
    # ------------------------------------------------------------------

    def poll_once(self) -> list:
        """Fire everything that is due right now and announce it. Anything
        overdue by more than the grace period (Hestia was off) is announced
        once, flagged as missed, rather than dropped.

        Returns:
            list: The entries, as a list.
        """
        if self._svc is None:
            return []
        fired = self._svc.tick()
        self._announce(fired)
        try:
            self._maybe_proactive_weather()
        except Exception:
            logger.exception("proactive weather raised.")
        return fired

    def on_location(self, lat: float, lon: float, *_ignored: Any) -> list:
        """Feed a device position in (registered as a Mnemosyne location
        listener). Fires location reminders whose place was just reached.

        Args:
            lat (float): Latitude in degrees.
            lon (float): Longitude in degrees.
            *_ignored (Any): Anything else; not used.

        Returns:
            list: The entries, as a list.
        """
        if self._svc is None:
            return []
        try:
            fired = self._svc.on_location(float(lat), float(lon))
        except Exception:
            logger.exception("on_location failed.")
            return []
        self._announce(fired)
        return fired

    def _announce(self, fired: list) -> None:
        """Say the reminders that are due.

        Args:
            fired (list): The reminders that are due now.
        """
        if not fired or self._svc is None:
            return
        for line in self._svc.format_fired(fired):
            self._safe_notify(line, urgent=True)
        for f in fired:
            try:
                rid = int(getattr(f, "id", 0) or 0)
                self.events.publish("reminder_fired",
                                    {"reminder_id": rid, "text": str(f.text), "late": bool(getattr(f, "missed", False))},
                                    subject_ref={"noun": "reminder", "id": rid})
            except Exception:
                logger.debug("could not publish reminder_fired", exc_info=True)
        for f in fired:
            if getattr(f, "series_ended", False):
                self._safe_notify(f"That was the last repeat of {f.text!r}.")

    def _safe_notify(self, text: str, urgent: bool = False) -> None:
        """Announce something, at once when it is urgent.

        Args:
            text (str): The text to work on.
            urgent (bool): Whether it must be said at once. Defaults to ``False``.
        """
        try:
            if urgent and self._notify is _default_notify:
                self._notify(text, urgent=True)
            else:
                self._notify(text)
        except Exception:
            logger.exception("notify callback failed for %r", text)

    def start_scheduler(self, interval: Optional[float] = None) -> bool:
        """Start the background reminder loop. Returns False when there's
        nothing to schedule (no database) or it's already running. The first
        pass runs immediately, which is the startup catch-up.

        Args:
            interval (Optional[float]): How many seconds between two looks. Optional.

        Returns:
            bool: True if that was done, otherwise False.
        """
        if (self._data_dir / "timers.json").is_file():
            try:
                self._timer_board()     # timers set before a restart ring again (or say they ran out meanwhile)
            except Exception:
                logger.exception("could not restore timers")
        if self._svc is None or (self._thread is not None and self._thread.is_alive()):
            return False
        step = float(interval or _SCHEDULER_INTERVAL_S)
        self._stop.clear()

        def _loop() -> None:
            """Look for due reminders again and again until told to stop."""
            while True:
                try:
                    self.poll_once()
                except Exception:
                    logger.exception("scheduler pass failed.")
                if self._stop.wait(step):
                    return

        self._thread = threading.Thread(target=_loop, name="chronos-scheduler", daemon=True)
        self._thread.start()
        logger.info("Chronos scheduler started (every %.0fs).", step)
        return True

    def stop_scheduler(self, timeout: float = 2.0) -> None:
        """Stop looking for due reminders.

        Args:
            timeout (float): Timeout in seconds. Defaults to ``2.0``.
        """
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout)
        self._thread = None

    @property
    def scheduler_running(self) -> bool:
        """Whether due reminders are being looked for.

        Returns:
            bool: True if due reminders are being looked for, otherwise False.
        """
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------
    # Private – holidays (backed by core.free_apis / Nager.Date, no key)
    # ------------------------------------------------------------------

    def _get_holiday(self, entities: dict) -> dict:
        """Answer "is <date> a public holiday" or "what holidays are there
        in <country>". Defaults to today's local date and
        ``_DEFAULT_COUNTRY`` when not specified in entities.

        Say, for example: "is tomorrow a public holiday" or "is 2026-01-26 a holiday in India".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw: str = entities.get("raw_query") or ""
        country = (entities.get("country") or _DEFAULT_COUNTRY).strip().upper()

        date_hint = entities.get("date")
        settings = {"RELATIVE_BASE": self._now_in(self._tz).replace(tzinfo=None)}
        iso_date: Optional[str] = None
        if date_hint:
            try:
                parsed = dateparser.parse(date_hint, settings=settings)
            except Exception:
                parsed = None
            if parsed:
                iso_date = parsed.date().isoformat()
        elif raw and not re.search(r"\b(?:what|which|list|show|all)\b.*\bholidays\b", raw, re.I):       # "this year" is no day
            try:
                found = search_dates(raw, settings=settings)
            except Exception:
                found = None
            if found:
                iso_date = found[0][1].date().isoformat()

        # Broad request ("what holidays are there in France this year")
        # with no specific date resolved -> list the whole year.
        if not iso_date:
            year = self._now_in(self._tz).year
            try:
                holidays = public_holidays(year, country)
            except FreeAPIError:
                logger.warning("_get_holiday: public_holidays(%s, %s) failed.", year, country)
                return _err(
                    f"I couldn't reach the holiday calendar for {country} right now."
                )
            if not holidays:
                return _ok(
                    f"I couldn't find any public holidays for {country} in {year}.",
                    data={"country": country, "year": year, "holidays": []},
                    confidence=0.7,
                )
            names = ", ".join(h.get("localName") or h.get("name", "") for h in holidays[:5])
            more = f" and {len(holidays) - 5} more" if len(holidays) > 5 else ""
            return _ok(
                f"{_COUNTRY_NAMES.get(country, country)} has {len(holidays)} public holidays in {year}, including {names}{more}.",
                data={"country": country, "year": year, "holidays": holidays},
                confidence=0.9,
            )

        try:
            name = is_public_holiday(iso_date, country)
        except FreeAPIError:
            logger.warning("_get_holiday: is_public_holiday(%s, %s) failed.", iso_date, country)
            return _err(
                f"I couldn't reach the holiday calendar for {country} right now."
            )

        if name:
            return _ok(
                f"Yes — {iso_date} is {name} in {_COUNTRY_NAMES.get(country, country)}.",
                data={"date": iso_date, "country": country, "is_holiday": True, "name": name},
                confidence=0.95,
            )
        return _ok(
            f"No, {iso_date} is not a public holiday in {_COUNTRY_NAMES.get(country, country)}.",
            data={"date": iso_date, "country": country, "is_holiday": False},
            confidence=0.9,
        )


# ---------------------------------------------------------------------------
# Module-level pure helpers
# ---------------------------------------------------------------------------

_LIST_NOISE = frozenset({
    "what", "whats", "what's", "which", "show", "list", "tell", "give", "do", "i", "have",
    "are", "is", "there", "any", "set", "got", "upcoming", "pending", "current", "active",
    "coming", "reminder", "reminders", "my", "the", "me", "please", "about", "for", "on",
    "regarding", "concerning", "with", "all", "of", "a", "an", "to", "and", "hestia",
    "scheduled", "next", "how", "many", "you", "can", "could", "see",
})


def _now(tz: Any) -> datetime:
    """Return the current moment as a timezone-aware datetime.

    Args:
        tz (Any): Time zone to use.

    Returns:
        datetime: The current moment as a timezone-aware datetime.
    """
    return datetime.now(tz)


def _default_notify(text: str, urgent: bool = False) -> None:
    """Announce *text* through the event bus (the assistant speaks it). Reminders are marked urgent, so they get
    through focus mode / do-not-disturb; other announcements are held.

    Args:
        text (str): The text.
        urgent (bool): Whether it must be said at once. Defaults to ``False``.
    """
    try:
        from core.event_bus import bus
        bus.emit("speak", {"text": text, "priority": "urgent"} if urgent else {"text": text})
    except Exception:
        logger.exception("Could not announce %r on the event bus.", text)


def _resolve_tz(tz_str: Optional[str]) -> Any:
    """Return a ZoneInfo object for *tz_str*, falling back to UTC on failure.

    Args:
        tz_str (Optional[str]): The time zone as you said it.

    Returns:
        Any: A ZoneInfo object for *tz_str*, falling back to UTC on failure.
    """
    if not tz_str:
        return timezone.utc
    try:
        return ZoneInfo(tz_str)
    except (ZoneInfoNotFoundError, KeyError):
        logger.warning("Unknown timezone %r; defaulting to UTC.", tz_str)
        return timezone.utc


def _squash(text: str) -> str:
    """Remove needless spaces.

    Args:
        text (str): The text to work on.

    Returns:
        str: The finished text.
    """
    return re.sub(r"\s{2,}", " ", text).strip()


def _zone_label(tz_name: Optional[str]) -> str:
    """'Europe/London' -> 'London time' for speech.

    Args:
        tz_name (Optional[str]): The name of the time zone, such as ``Asia/Kolkata``.

    Returns:
        str: The text.
    """
    if not tz_name:
        return ""
    city = tz_name.split("/")[-1].replace("_", " ")
    return "UTC" if tz_name.upper() == "UTC" else f"{city} time"


def _has_clock_time(text: str) -> bool:
    """Return whether there is clock time.

    Args:
        text (str): The text to work on.

    Returns:
        bool: True if there is clock time, otherwise False.
    """
    if parse_time_of_day(text) is not None:
        return True
    return bool(re.search(r"\bat\s+\d{1,2}(?::\d{2})?\b", text, re.IGNORECASE))


def _fmt_duration(td: timedelta) -> str:
    """Write a length of time in words.

    Args:
        td (timedelta): The length of time.

    Returns:
        str: The formatted duration.
    """
    total = int(td.total_seconds())
    if total >= 86400 and total % 86400 == 0:
        d = total // 86400
        return f"{d} day{'s' if d != 1 else ''}"
    hours, rem = divmod(total, 3600)
    minutes = rem // 60
    parts = []
    if hours:
        parts.append(f"{hours} hour{'s' if hours != 1 else ''}")
    if minutes or not hours:
        parts.append(f"{minutes} minute{'s' if minutes != 1 else ''}")
    return " ".join(parts)


def _row_summary(row: dict[str, Any]) -> dict[str, Any]:
    """Keep the fields of a reminder that matter outside.

    Args:
        row (dict[str, Any]): Database row.

    Returns:
        dict[str, Any]: What was collected, with ``str`` keys.
    """
    keys = ("id", "text", "due_time", "status", "tz", "recurrence", "skip_holidays",
            "place_label", "fired_at", "missed", "snooze_count")
    return {k: row.get(k) for k in keys}


def _clean_task_hint(hint: Any, now: datetime, tz: Any) -> Optional[str]:
    """An NLU task hint may still carry scheduling words ("study every
    weekday"); strip them so they don't end up in the label.

    Args:
        hint (Any): What the reminder is about, as you said it.
        now (datetime): Current time (injectable for tests).
        tz (Any): Time zone to use.

    Returns:
        Optional[str]: The cleaned task hint.
    """
    if not hint or str(hint).strip().lower() in {"", "none", "null"}:
        return None
    text = str(hint).strip()
    _, text = extract_timezone(text)
    _, text = extract_recurrence(text, now, tz)
    _, text = _extract_place(text)
    text = _squash(_SKIP_HOLIDAYS_RE.sub(" ", text))
    return text or None


def _arrival_phrase(label: str) -> str:
    """"home" -> "get home", "office" -> "get to the office", else "get to X".

    Args:
        label (str): Label text.

    Returns:
        str: The text.
    """
    label = (label or "").strip()
    if label == "home":
        return "get home"
    if label in ("office", "gym", "station", "airport", "library"):
        return f"get to the {label}"
    return f"get to {label}"


def _normalise_place(label: str) -> str:
    """Write a place's name so that spellings can be compared.

    Args:
        label (str): Label text.

    Returns:
        str: The cleaned place.
    """
    cleaned = re.sub(r"^(?:the|my)\s+", "", label.strip().lower())
    cleaned = _PLACE_ALIASES.get(cleaned, cleaned)
    return re.sub(r"\s+", " ", cleaned).strip(" '")


def _extract_place(text: str) -> tuple[Optional[str], str]:
    """Find a "when I get <place>" clause. Returns ``(label, text_without_it)``.

    Args:
        text (str): The text to work on.

    Returns:
        tuple[Optional[str], str]: The parsed place.
    """
    for pattern in _PLACE_CLAUSE_RES:
        m = pattern.search(text)
        if not m:
            continue
        raw_label = m.groupdict().get("p") or m.groupdict().get("p2") or ""
        label = _normalise_place(raw_label)
        if not label or _NOT_A_PLACE_RE.search(label):
            continue
        return label, _squash(text[: m.start()] + " " + text[m.end():])
    return None, text


def _place_label_from_text(entity: str, raw: str) -> Optional[str]:
    """Name for a place being saved: an explicit entity, else phrasing like
    'this is home', 'save this location as the gym', 'I'm at the office'.

    Args:
        entity (str): What was read out of the request.
        raw (str): Your own words.

    Returns:
        Optional[str]: Name for a place being saved: an explicit entity, else phrasing like 'this is
            home', 'save this location as the gym', 'I'm at the office'. None when there is nothing
            to give.
    """
    if entity.strip():
        label = _normalise_place(entity)
        return label or None
    patterns = (
        r"\b(?:save|remember|store|set|mark)\b.*?\b(?:as|to be)\s+(?:the\s+|my\s+)?(?P<p>[a-z][a-z' ]{1,24}?)\s*[.!?]?$",
        r"\bthis\s+is\s+(?:the\s+|my\s+)?(?P<p>[a-z][a-z' ]{1,24}?)\s*[.!?]?$",
        r"\bi(?:'m|\s+am)\s+(?:at|in)\s+(?:the\s+|my\s+)?(?P<p>[a-z][a-z' ]{1,24}?)\s*[.!?]?$",
        r"\bi(?:'m|\s+am)\s+(?P<p>home|at\s+home)\s*[.!?]?$",
        r"\bset\s+(?:my\s+)?(?P<p>[a-z][a-z' ]{1,24}?)\s+(?:location|address|place)\b",
        r"\bmy\s+(?P<p>[a-z][a-z' ]{1,24}?)\s+(?:location|address)\b",
    )
    for pat in patterns:
        m = re.search(pat, raw.strip(), re.IGNORECASE)
        if m:
            label = _normalise_place(re.sub(r"^at\s+", "", m.group("p")))
            if label and not _NOT_A_PLACE_RE.search(label) and label not in {"location", "place", "spot", "here"}:
                return label
    return None


def _command_hint(
    raw: str, task_entity: Any = None, extra_noise: frozenset[str] = frozenset(),
) -> str:
    """Isolate which reminder a management command refers to: the NLU's task
    entity if usable, else *raw* with command/filler words trimmed off both ends.

    Args:
        raw (str): Your own words.
        task_entity (Any): What the reminder is about. Optional.
        extra_noise (frozenset[str]): Words to leave out as well. Defaults to ``frozenset()``.

    Returns:
        str: The text.
    """
    if task_entity and str(task_entity).strip().lower() not in {"", "none", "null"}:
        return str(task_entity).strip()
    noise = _MGMT_NOISE | extra_noise
    tokens = re.findall(r"[\w'’\-]+", raw or "")
    while tokens and tokens[0].lower() in noise:
        tokens.pop(0)
    while tokens and tokens[-1].lower() in noise:
        tokens.pop()
    return " ".join(tokens)


# -- dates ---------------------------------------------------------------

_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def _day_phrase(d: date, today: date) -> str:
    """Name a day the way people say it.

    Args:
        d (date): The day.
        today (date): Today's date (injectable for tests).

    Returns:
        str: A day the way people say it.
    """
    return agenda_mod.day_label(d, today)


def _resolve_day(raw: str, date_hint: str, now: datetime) -> date:
    """Which calendar day a request is about; today when nothing is said.

    Args:
        raw (str): Your own words.
        date_hint (str): The day as you said it.
        now (datetime): Current time (injectable for tests).

    Returns:
        date: Which calendar day a request is about; today when nothing is said.
    """
    today = now.date()
    text = f"{raw} {date_hint}".lower()
    if re.search(r"\bday after tomorrow\b", text):
        return today + timedelta(days=2)
    if re.search(r"\btomorrow\b", text):
        return today + timedelta(days=1)
    if re.search(r"\byesterday\b", text):
        return today - timedelta(days=1)
    if re.search(r"\b(?:today|tonight|this\s+(?:morning|afternoon|evening))\b", text):
        return today
    settings = {
        "PREFER_DATES_FROM": "future",
        "RELATIVE_BASE": now.replace(tzinfo=None),
        "RETURN_AS_TIMEZONE_AWARE": False,
    }
    if date_hint.strip():
        try:
            parsed = dateparser.parse(date_hint, languages=["en"], settings=settings)
        except Exception:
            parsed = None
        if parsed:
            return parsed.date()
    for fragment in re.findall(r"\b(?:next\s+)?(?:%s)\b" % "|".join(_WEEKDAYS), text):
        try:
            parsed = dateparser.parse(fragment, languages=["en"], settings=settings)
        except Exception:
            parsed = None
        if parsed:
            return parsed.date()
    if raw:
        try:
            found = search_dates(raw, languages=["en"], settings=settings)
        except Exception:
            found = None
        for fragment, when in found or []:
            if _TEMPORAL_KEYWORD_RE.search(fragment) and not re.fullmatch(r"\W*\d{1,2}\s*(?:am|pm)?\W*", fragment):
                return when.date()
    return today


_RANGE_WORD_RE = re.compile(r"\b(?:to|through|thru|until|till)\b|\s-\s|\d-\d", re.IGNORECASE)


def _extract_day_range(raw: str, date_hint: str, now: datetime) -> Optional[list[date]]:
    """Every calendar day a holiday request covers, or ``None`` if no date
    could be found. Handles a single day, "from X to Y", "next week" and
    "this weekend".

    Args:
        raw (str): Your own words.
        date_hint (str): The day as you said it.
        now (datetime): Current time (injectable for tests).

    Returns:
        Optional[list[date]]: The parsed day range.
    """
    today = now.date()
    text = f"{raw} {date_hint}".strip()
    low = text.lower()

    m = re.search(r"\b(this|next)\s+week\b", low)
    if m:
        monday = today - timedelta(days=today.weekday())
        if m.group(1) == "next":
            start = monday + timedelta(days=7)
        else:
            start = today
        end = monday + timedelta(days=(13 if m.group(1) == "next" else 6))
        return [start + timedelta(days=i) for i in range((end - start).days + 1)]
    if re.search(r"\b(?:this\s+|the\s+)?weekend\b", low):
        sat = today + timedelta(days=(5 - today.weekday()) % 7)
        if today.weekday() == 6:
            sat = today - timedelta(days=1)
        return [sat, sat + timedelta(days=1)]

    settings = {
        "PREFER_DATES_FROM": "future",
        "RELATIVE_BASE": now.replace(tzinfo=None),
        "RETURN_AS_TIMEZONE_AWARE": False,
    }
    dates: list[date] = []
    try:
        found = search_dates(text, languages=["en"], settings=settings) if text else None
    except Exception:
        found = None
    for fragment, _ in found or []:
        if not _TEMPORAL_KEYWORD_RE.search(fragment):
            continue
        if re.fullmatch(r"\W*(?:am|pm|now|year|month|week)\W*", fragment.strip(), re.IGNORECASE):
            continue
        try:
            parsed = dateparser.parse(fragment, languages=["en"], settings=settings)
        except Exception:
            parsed = None
        if parsed and parsed.date() not in dates:
            dates.append(parsed.date())
    if not dates:
        d = _resolve_day(raw, date_hint, now) if re.search(r"\b(?:today|tomorrow|tonight)\b", low) else None
        return [d] if d else None
    if len(dates) >= 2 and _RANGE_WORD_RE.search(text):
        lo, hi = dates[0], dates[1]
        while hi < lo:                                       # said on a Tuesday, "monday to wednesday" ends after it begins
            hi += timedelta(days=7 if re.search("|".join(_WEEKDAYS), low) else 365)
        return [lo + timedelta(days=i) for i in range((hi - lo).days + 1)]
    return sorted(set(dates))[:1] if len(dates) == 1 else sorted(set(dates))


def _holiday_label(raw: str, entity: Any = None) -> Optional[str]:
    """Read the name of a holiday; None when none was given.

    Args:
        raw (str): Your own words.
        entity (Any): What was read out of the request. Optional.

    Returns:
        Optional[str]: The name of a holiday.
    """
    if entity and str(entity).strip().lower() not in {"", "none", "null"}:
        return str(entity).strip()[:60]
    m = re.search(
        r"\b(?:for|because\s+of|due\s+to|it'?s)\s+(?P<l>[A-Za-z][A-Za-z' ]{2,30}?)\s*[.!?]?$", raw or "",
    )
    if not m:
        return None
    label = m.group("l").strip()
    if _TEMPORAL_KEYWORD_RE.search(label) or label.lower() in {"a holiday", "holiday", "me", "my"}:
        return None
    return label


def _activity_from_text(raw: str) -> str:
    """Find an outdoor activity in a sentence.

    Args:
        raw (str): Your own words.

    Returns:
        str: An outdoor activity in a sentence.
    """
    m = agenda_mod._OUTDOOR_RE.search(raw or "")
    return m.group(0).lower() if m else ""


# -- weather ---------------------------------------------------------------

def _fetch_weather(lat: float, lon: float) -> dict[str, Any]:
    """Call the Open-Meteo API and return current conditions as the legacy ``current_weather`` dict
    (``temperature``, ``windspeed``, ``weathercode``, ...).

    Asks for both the legacy ``current_weather=true`` block and the newer ``current=`` variables Open-Meteo now
    documents, in one request, and accepts whichever comes back, so weather keeps working if the legacy flag is
    ever retired.

    Args:
        lat (float): Latitude in degrees.
        lon (float): Longitude in degrees.

    Returns:
        dict[str, Any]: What was collected, with ``str`` keys.

    Raises:
        WeatherFetchError: On any network, HTTP, or JSON-parse error, or when neither block is present.
    """
    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "current_weather": "true",
                "current": "temperature_2m,wind_speed_10m,weather_code",
                "wind_speed_unit": "kmh",
            },
            timeout=_REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data: dict = resp.json()
    except requests.RequestException as exc:
        raise WeatherFetchError(f"HTTP request failed: {exc}") from exc
    except ValueError as exc:
        raise WeatherFetchError(f"Response is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise WeatherFetchError("Unexpected response shape.")

    weather = data.get("current_weather")
    if isinstance(weather, dict) and weather.get("temperature") is not None:
        return weather
    current = data.get("current")
    if isinstance(current, dict) and current.get("temperature_2m") is not None:
        return {
            "temperature": current.get("temperature_2m"),
            "windspeed": current.get("wind_speed_10m"),
            "weathercode": current.get("weather_code"),
            "time": current.get("time"),
        }
    raise WeatherFetchError("Neither 'current_weather' nor 'current' is in the API response.")


def _fetch_forecast(lat: float, lon: float, tz_name: str = "UTC", days: int = 3) -> dict[str, Any]:
    """Hourly rain probability + weather code from Open-Meteo, with timestamps
    expressed in *tz_name* (the shape ``agenda.assess_agenda`` reads).

    Args:
        lat (float): Latitude in degrees.
        lon (float): Longitude in degrees.
        tz_name (str): The name of the time zone, such as ``Asia/Kolkata``. Defaults to ``'UTC'``.
        days (int): Number of days. Defaults to ``3``.

    Returns:
        dict[str, Any]: Hourly rain probability + weather code from Open-Meteo, with timestamps
            expressed in *tz_name* (the shape ``agenda.assess_agenda`` reads).

    Raises:
        WeatherFetchError: On any network, HTTP, or JSON-parse error, or an unusable response.
    """
    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "hourly": "precipitation_probability,weathercode",
                "timezone": tz_name, "forecast_days": max(1, min(days, 7)),
            },
            timeout=_REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data: dict = resp.json()
    except requests.RequestException as exc:
        raise WeatherFetchError(f"HTTP request failed: {exc}") from exc
    except ValueError as exc:
        raise WeatherFetchError(f"Response is not valid JSON: {exc}") from exc
    hourly = data.get("hourly")
    if not isinstance(hourly, dict) or not hourly.get("time"):
        raise WeatherFetchError("'hourly' forecast missing from API response.")
    return hourly


# -- one-shot reminder parsing ---------------------------------------------

def _extract_task(raw: str, task_hint: Optional[str]) -> str:
    """Derive a human-readable task label from the raw query or NLU entity.

    Strategy
    --------
    1. Use *task_hint* if it is a valid, non-trivial string.
    2. Extract the phrase after the word "to" in *raw* (``"remind me to X"``).
    3. Strip noise words and time suffixes from *raw*.
    4. Fall back to ``_TASK_FALLBACK``.

    Args:
        raw (str): Extract the phrase after the word "to" in *raw* (``"remind me to X"``).
        task_hint (Optional[str]): Use *task_hint* if it is a valid, non-trivial string.

    Returns:
        str: The parsed task.
    """
    # 1 – NLU-provided hint
    if task_hint and str(task_hint).strip().lower() not in {"", "none", "null"}:
        cleaned = str(task_hint).strip()
        if len(cleaned) >= _MIN_TASK_LEN:
            return cleaned

    # 2 – "to <task>" pattern
    match = re.search(r"\bto\s+(.+)", raw, flags=re.IGNORECASE)
    if match:
        candidate = _TIME_SUFFIX.sub("", match.group(1)).strip()
        if len(candidate) >= _MIN_TASK_LEN:
            return candidate

    # 3 – Strip noise and time suffix from full raw query
    stripped = _TASK_NOISE.sub("", raw)
    stripped = _TIME_SUFFIX.sub("", stripped).strip()
    if len(stripped) >= _MIN_TASK_LEN:
        return stripped

    return _TASK_FALLBACK


_MONTH_DAYS = {"feb": 29, "apr": 30, "jun": 30, "sep": 30, "nov": 30, "jan": 31, "mar": 31, "may": 31, "jul": 31, "aug": 31, "oct": 31, "dec": 31}
_DAY_MONTH_RE = re.compile(r"\b(?:(\d{1,2})(?:st|nd|rd|th)?(?: of)? (jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*|(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]* (\d{1,2})(?:st|nd|rd|th)?)\b(?!:)", re.I)


def _impossible_date(text: str) -> str:
    """A sentence about a day that doesn't exist, such as 31 February. The date parser would quietly move it.

    Args:
        text (str): The request.

    Returns:
        str: The sentence, or "" when every day named exists.
    """
    for m in _DAY_MONTH_RE.finditer(text or ""):
        day, month = int(m[1] or m[4]), (m[2] or m[3]).lower()
        if not 1 <= day <= _MONTH_DAYS[month]:
            name = datetime(2000, list("jan feb mar apr may jun jul aug sep oct nov dec".split()).index(month) + 1, 1).strftime("%B")
            return f"{name} has no day {day}. Which day do you mean?"
    return ""


def _hint_time(hint: Any) -> str:
    """A time the language model took out, in words that can be read.

    Args:
        hint (Any): Such as ``5pm`` or ``17:00``.

    Returns:
        str: The same with "at", or "".
    """
    h = str(hint or "").strip()
    return "" if h.lower() in ("", "none", "null") else h if re.match(r"(?:at|in|by)\b", h, re.I) else f"at {h}"


def _task_of(rest: str) -> str:
    """What a reminder is about, once its day and time are taken out.

    Args:
        rest (str): The rest of the request.

    Returns:
        str: The task, or "".
    """
    t = re.sub(r"^\s*(?:(?:hey\s+)?hestia[, ]+)?(?:please\s+|kindly\s+)?(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?"
               r"(?:remind\s+me(?:\s+again)?|(?:set|create|add|make)\s+(?:me\s+)?(?:a\s+|an\s+)?(?:new\s+)?(?:reminder|alert)|reminder|don'?t\s+let\s+me\s+forget|mujhe)\b", "", rest, flags=re.I)
    t = re.sub(r"\b(?:ko\s+)?(?:yaad\s+(?:dila(?:na|o|\s*do|\s*dena)|kara(?:na|o)))\b|\bka\s+reminder\s+(?:set\s+)?(?:karo|kar\s+do|laga\s*(?:o|do))\b", " ", t, flags=re.I)
    t = re.sub(r"^[\s,:-]*(?:(?:to|that|about|for|of)\s+)*", "", t, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip(" ,.;:!?-")
    return t if len(t) >= _MIN_TASK_LEN else ""


def _parse_reminder_time(raw: str, date_hint: str, time_hint: str, base: datetime) -> datetime:
    """When a reminder is due: from your own words (``core/when.py``), else from what the language model took out.

    Args:
        raw (str): Your own words.
        date_hint (str): The day as the language model gave it.
        time_hint (str): The time as the language model gave it.
        base (datetime): Now, with a time zone.

    Returns:
        datetime: The moment, in the time zone of *base*.

    Raises:
        ReminderParseError: When no moment in the future can be read.
    """
    found = when.read(raw, base) or when.read(f"{date_hint or ''} {_hint_time(time_hint)}".strip(), base)
    if found is None:
        raise ReminderParseError(f"Could not parse a reminder time from raw={raw!r} date_hint={date_hint!r} time_hint={time_hint!r}.")
    return found.at.replace(tzinfo=base.tzinfo or timezone.utc)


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