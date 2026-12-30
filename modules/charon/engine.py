"""
modules/charon/engine.py

Charon looks after your trips from the first idea to the last refund: where and when, who comes, what is booked, what
to do each day, which papers you need, what it costs, and what to do when something is cancelled.

* It never books, pays or cancels with a company. It opens the right site with your journey filled in, and keeps track
  of what you booked there.
* Facts about places come from public sources (``info.py``), are named with their source, and are kept for offline use.
  Entry rules change, so it says when it looked and to check with the embassy.
* In the background it looks ahead: papers that run out, check-in that opens, refunds that are late, flights that are
  delayed, travel advice that changed.
"""
from __future__ import annotations

from core.answers import OK, UNAVAILABLE, UNKNOWN, answer, inside_data
import logging
import re
from datetime import date, datetime, timedelta
from typing import Any, Callable, Optional

from core.request_origin import as_typed
from modules.base import BaseModule
from modules.charon import links
from modules.charon.base import ok
from modules.charon.bookings import Bookings
from modules.charon.info import Info, LookupFailed, short
from modules.charon.papers import Papers
from modules.charon.planning import Planning
from modules.charon.route import understand
from modules.charon.store import TripStore
from modules.charon.words import nice, smarten

logger = logging.getLogger(__name__)


class CharonEngine(Papers, Planning, Bookings, BaseModule):
    """The travel module."""
    SKILLS = "modules.charon.skills"

    name = "charon"
    QUERIES = {"itinerary_constraints": "query_itinerary_constraints"}
    _INTENTS = frozenset({"trip", "trips", "booking", "bookings", "search", "itinerary", "visa", "document", "trip_money", "destination", "companion", "disruption", "loyalty", "travel_prefs", "travel_stats"})

    def __init__(self, store: Optional[TripStore] = None, info: Optional[Info] = None, config: Optional[dict] = None, clock: Callable[[], datetime] = datetime.now,
                 convert: Optional[Callable[[float, str, str], float]] = None, drive: Any = None) -> None:
        """Create the module.

        Args:
            store (Optional[TripStore]): Your trips; in memory when omitted. Optional.
            info (Optional[Info]): Looks up facts about places. Optional.
            config (Optional[dict]): The ``charon`` settings. Optional.
            clock (Callable[[], datetime]): The time now; for tests. Defaults to ``datetime.now``.
            convert (Optional[Callable[[float, str, str], float]]): Converts money; the shared rate service when omitted. Optional.
            drive (Any): Estimates driving time (``core.travel_time``). Optional.
        """
        self.config = dict(config or {})
        self.store = store or TripStore()
        self.info = info or Info(self.store)
        self.info.home_code = str((config or {}).get("passport_country", "IN")).upper()
        self._clock, self._drive = clock, drive
        if convert is None:
            from core.free_apis import convert_currency as convert
        self._convert = convert
        self._current: Optional[int] = None                 # the trip last talked about
        self._looked: dict[int, datetime] = {}

    def can_handle(self, intent: str) -> bool:
        """Whether this module has the intent.

        Args:
            intent (str): Intent name, with or without the ``charon_`` prefix.

        Returns:
            bool: True if so.
        """
        return intent.removeprefix("charon_") in self._INTENTS

    def query_itinerary_constraints(self, params: dict) -> dict:
        """Times when you are travelling, without booking or document numbers.

        Args:
            params (dict): What to ask about.

        Returns:
            dict: A state, the time and the values.
        """
        busy = [{"starts": b["starts"], "ends": b["ends"] or b["starts"], "kind": b["kind"]}
                for b in self.store.rows("trip_bookings") if b["status"] == "booked" and b["starts"]]
        return answer(unavailable=sorted(busy, key=lambda b: b["starts"]), timezone="as entered with each booking")

    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Answer a request.

        Args:
            intent (str): Intent name.
            entities (dict): ``raw_query``, or a half-finished request and the ``answer`` to the question it raised.
            context (dict): Conversation context, unused.

        Returns:
            dict: The response envelope.
        """
        e = entities or {}
        text = smarten(as_typed(str(e.get("raw_query") or e.get("text") or "")))
        if e.get("charon_slot"):
            text = str(e["charon_slot"]).replace("{}", smarten(as_typed(str(e.get("answer") or "").strip())))
        req = understand(text)
        if req is None:
            return ok("I didn't understand that as something about a trip. Try \"plan a trip to Goa from 3 to 8 January\", \"find flights from Chennai to Goa on 3 January\", "
                      "\"I booked train 12621 to Delhi on 5 January, PNR 4512345678\" or \"do I need a visa for Thailand\".", status="unknown")
        try:
            return getattr(self, f"_do_{req.intent}")(req)
        except LookupFailed as exc:
            return ok(str(exc), status="offline")
        except ValueError as exc:
            return ok(f"{exc}.", status="cannot")

    # ------------------------------------------------------------------ looking ahead
    def _tell(self, key: str, text: str, urgency: str = "normal") -> int:
        """Alert you once about something.

        Args:
            key (str): What it is; the same key is told only once, also after a restart.
            text (str): The message.
            urgency (str): ``normal`` or ``high``. Defaults to ``'normal'``.

        Returns:
            int: 1 if you were told, 0 if you had been before.
        """
        if self.store.cached(f"told:{key}"):
            return 0
        self.store.cache(f"told:{key}", True)
        self.events.publish("alert.raised", {"text": text, "urgency": urgency, "kind": "travel"})
        return 1

    def run_background_jobs(self) -> int:
        """Look ahead. One part failing doesn't stop the others.

        Returns:
            int: How many alerts were raised.
        """
        n = 0
        for job in (self._watch_papers, self._watch_trips, self._watch_bookings, self._watch_points):
            try:
                n += job()
            except Exception:
                logger.exception("Charon: %s failed.", job.__name__)
        return n

    def _watch_papers(self) -> int:
        """Papers that run out soon: a passport nine months ahead, because many countries want six months left.

        Returns:
            int: Alerts raised.
        """
        n, today = 0, self._today()
        for d in self.store.rows("travel_documents"):
            if not d["expires"] or d["status"] in ("rejected", "applied"):
                continue
            left = (date.fromisoformat(d["expires"]) - today).days
            mark = next((m for m in ((30, 90, 270) if d["kind"] == "passport" else (7, 30)) if 0 <= left <= m), None)
            if mark:
                who = "Your" if d["owner"] == "me" else f"{d['owner']}'s"
                n += self._tell(f"doc:{d['id']}:{d['expires']}:{mark}", f"{who} {d['kind']}{' for ' + d['country'] if d['country'] else ''} runs out on {nice(d['expires'], True)}, in {left} days.", "high" if mark <= 30 else "normal")
        return n

    def _watch_trips(self) -> int:
        """Trips about to start, papers that won't do for them, and changed travel advice.

        Returns:
            int: Alerts raised.
        """
        n, today, lands = 0, self._today(), {c for c in self.store.preference("watch_advice").split("|") if c}
        for t in self._trips():
            if t["status"] not in ("planned", "booked", "ongoing") or not t["starts"]:
                continue
            left = (date.fromisoformat(t["starts"]) - today).days
            for w in self._paper_problems(t):
                n += self._tell(f"paper:{t['id']}:{w}", w, "high")
            if left == 7:
                todo = self._checklist(t)["data"]["todo"]
                n += self._tell(f"week:{t['id']}:{t['starts']}", f"{t['name']} starts in a week." + (f" Still to do: {'; '.join(short(x, 120) for x in todo[:4])}." if todo else " Everything is ready."))
            if left == 1:
                first = next(iter(self._bookings(trip=t["id"], status="booked")), None)
                n += self._tell(f"day:{t['id']}:{t['starts']}", f"{t['name']} starts tomorrow." + (f" First: {self._short(first)}." if first else "") + f" Say \"export the {t['name']} itinerary\" to have it offline.")
            if left <= 60:
                lands |= set(self._abroad(t))
        for c in sorted(lands):
            d = self._quiet_advice(c)
            if not d or not d["updated"]:
                continue
            old, mark = self.store.cached(f"advice-seen:{c}"), [d["updated"], d["change"], d["alert"]]
            if old is None or old[1] != mark:
                self.store.cache(f"advice-seen:{c}", mark)
                if old:                                     # the first look only sets what to compare with
                    n += self._tell(f"advice:{c}:{d['updated']}:{d['change'][:80]}", f"The travel advice for {c} changed: {short(d['change'], 250) or 'see the page.'} {d['url']}", "high" if d["alert"] else "normal")
        return n

    def _watch_bookings(self) -> int:
        """Late refunds, open check-ins and today's flights.

        Returns:
            int: Alerts raised.
        """
        n, now = 0, self._clock()
        for b in self._bookings():
            if b["refund"] == "expected" and 14 <= self._waited(b) < 90:
                n += self._tell(f"refund:{b['id']}", f"The refund for the {self._short(b)} hasn't come in {self._waited(b)} days. Ask {b['provider'] or 'the company'} about it.")
            if b["status"] != "booked" or b["kind"] != "flight" or "T" not in b["starts"]:
                continue
            until = datetime.fromisoformat(b["starts"]) - now
            if timedelta(hours=1) < until <= timedelta(hours=48):
                n += self._tell(f"checkin:{b['id']}:{b['starts'][:10]}", f"Web check-in should be open soon or now for the {self._short(b)}{', reference ' + b['ref'] if b['ref'] else ''}: {links.checkin(b['provider'], b['number'])}")
            if timedelta(0) < until <= timedelta(hours=24) and b["number"] and self.config.get("watch_flights", True):
                n += self._watch_flight(b, now)
        return n

    def _watch_flight(self, b: dict, now: datetime) -> int:
        """Look a flight up at most once an hour, and alert when it seems late or cancelled.

        Args:
            b (dict): The booking.
            now (datetime): The time.

        Returns:
            int: 1 if you were told.
        """
        if now - self._looked.get(b["id"], datetime.min) < timedelta(minutes=55):
            return 0
        self._looked[b["id"]] = now
        text = str(self.queries.ask("prometheus", "flight_status", {"number": b["number"]}) or "")
        # The page is a web search, so only a result that names this flight counts.
        if re.sub(r"\W", "", b["number"]).lower() not in re.sub(r"[^a-z0-9]", "", text.lower()):
            return 0
        m = re.search(r"\b(cancell?ed|delayed)\b", text, re.I)
        if not m:
            return 0
        word = m.group(1).lower()
        return self._tell(f"flight:{b['id']}:{b['starts'][:10]}:{word}", f"A web search says the {self._short(b)} is {word}: \"{short(text, 160)}\". Check with the airline. If it's true, tell me \"my flight is {word}\" and I'll work out the rest.", "high")

    def _watch_points(self) -> int:
        """Loyalty points that run out within two months.

        Returns:
            int: Alerts raised.
        """
        n, today = 0, self._today()
        for r in self.store.rows("loyalty_accounts"):
            if r["points"] and r["points_expire"] and 0 <= (date.fromisoformat(r["points_expire"]) - today).days <= 60:
                n += self._tell(f"points:{r['id']}:{r['points_expire']}", f"Your {r['points']:,.0f} {r['programme']} points run out on {nice(r['points_expire'], True)}.")
        return n
