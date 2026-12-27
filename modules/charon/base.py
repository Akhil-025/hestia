"""
modules/charon/base.py

What every part of Charon shares: finding the trip or booking you mean, places, money and wording.
"""
from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta
from typing import Any, Callable, Optional

from modules.charon import links, words
from modules.charon.info import Info, LookupFailed
from modules.charon.store import TripStore
from modules.charon.words import MOVES, STAYS, nice

logger = logging.getLogger("modules.charon")

# Minutes to leave between arriving and the next departure.
GAP = {"flight": 120, "train": 45, "bus": 30, "ferry": 60, "cruise": 180}
COUNTRY = {"uk": "United Kingdom", "us": "United States", "usa": "United States", "america": "United States", "uae": "United Arab Emirates", "england": "United Kingdom",
           "britain": "United Kingdom", "korea": "South Korea", "holland": "Netherlands"}


def ok(text: str, **data: Any) -> dict:
    """A reply.

    Args:
        text (str): What to say.
        **data (Any): Structured details.

    Returns:
        dict: The response envelope.
    """
    return {"response": text, "data": data, "confidence": 0.95}


def join(names: list[str]) -> str:
    """Names in a sentence.

    Args:
        names (list[str]): The names.

    Returns:
        str: Such as ``A, B and C``.
    """
    return " and ".join([", ".join(names[:-1]), names[-1]]) if len(names) > 1 else "".join(names)


def span(minutes: float) -> str:
    """A duration in words.

    Args:
        minutes (float): How many minutes.

    Returns:
        str: Such as ``2 h 15 min``.
    """
    m = int(round(minutes / 5) * 5) if minutes > 60 else int(minutes)
    if m < 60:
        return f"{m} min"
    return f"{m // 60} h" + (f" {m % 60} min" if m % 60 else "")


def need(question: str, sentence: str) -> dict:
    """Ask for one missing thing; the next message fills it in.

    Args:
        question (str): What to ask.
        sentence (str): The request to run then, with ``{}`` for the answer.

    Returns:
        dict: The question.
    """
    return {"response": question, "confidence": 0.95,
            "data": {"needs_clarification": True, "missing_slot": "answer", "slot_entities": {"charon_slot": sentence}, "status": "asking"}}


class Shared:
    """Lookups used by all of Charon's parts."""

    store: TripStore
    info: Info
    config: dict
    queries: Any
    actions: Any
    events: Any
    _clock: Callable[[], datetime]
    _convert: Callable[[float, str, str], float]
    _drive: Any
    _current: Optional[int]

    # -- settings ----------------------------------------------------------------
    @property
    def currency(self) -> str:
        """Your own currency.

        Returns:
            str: Its code.
        """
        return str(self.config.get("currency", "INR")).upper()

    @property
    def home_country(self) -> str:
        """The country you live in.

        Returns:
            str: Its name.
        """
        return str(self.config.get("home_country", "India"))

    @property
    def home_city(self) -> str:
        """Where your trips start.

        Returns:
            str: The city, or empty.
        """
        return str(self.config.get("home_city", ""))

    def _today(self) -> date:
        """Today's date.

        Returns:
            date: The day.
        """
        return self._clock().date()

    # -- trips --------------------------------------------------------------------
    def _trips(self) -> list[dict]:
        """Every trip, with its state worked out from the dates.

        Returns:
            list[dict]: The trips, earliest first; trips without dates last.
        """
        today, out = self._today().isoformat(), []
        for t in self.store.rows("trips"):
            if t["status"] != "cancelled" and t["starts"]:
                booked = any(b["status"] == "booked" for b in self.store.rows("trip_bookings", trip=t["id"]))
                t["status"] = "completed" if (t["ends"] or t["starts"]) < today else "ongoing" if t["starts"] <= today else "booked" if booked else "planned"
            t["stops"] = self.store.rows("trip_stops", "seq", trip=t["id"])
            out.append(t)
        return sorted(out, key=lambda t: (not t["starts"], t["starts"]))

    def _maybe_trip(self) -> Optional[dict]:
        """The trip under way, the one last talked about, or the next one.

        Returns:
            Optional[dict]: The trip, or None.
        """
        rows = self._trips()
        live = [t for t in rows if t["status"] not in ("cancelled", "completed")]
        pick = next((t for t in rows if t["id"] == self._current), None) or next((t for t in rows if t["status"] == "ongoing"), None) or next(iter(live), None)
        if pick:
            self._current = pick["id"]
        return pick

    def _trip(self, name: str = "") -> dict:
        """The trip some words mean; without a name, the one meant by the context.

        Args:
            name (str): Words from its name or a stop. Defaults to ``''``.

        Returns:
            dict: The trip some words mean; without a name, the one meant by the context.

        Raises:
            ValueError: If there is none.
        """
        n = " ".join(re.sub(r"\b(?:the|my|our|this|next|current|upcoming|new|a|an)\b", " ", name.lower()).split())
        if not n:
            pick = self._maybe_trip()
            if pick is None:
                raise ValueError("You have no trip planned. Say \"plan a trip to ... from ... to ...\"")
            return pick
        rows = self._trips()
        live = [t for t in rows if t["status"] not in ("cancelled", "completed")]
        hit = [t for t in rows if n == t["name"].lower()] or [t for t in rows if n in t["name"].lower() or any(n in s["place"].lower() for s in t["stops"])]
        hit = [t for t in hit if t in live] or hit[-1:]
        if not hit:
            raise ValueError(f"I know no trip called \"{name}\"" + (f". You have {join([t['name'] for t in live])}" if live else ""))
        pick = next((t for t in hit if t["id"] == self._current), hit[0])
        self._current = pick["id"]
        return pick

    # -- places ---------------------------------------------------------------------
    def _place(self, name: str) -> dict:
        """Where a place is.

        Args:
            name (str): The place.

        Returns:
            dict: Where a place is.

        Raises:
            ValueError: If there is no such place.
        """
        p = self.info.place(COUNTRY.get(name.lower().strip(), name.strip()))
        if p is None:
            raise ValueError(f"I can't find a place called {name}")
        return p

    def _country(self, name: str) -> str:
        """A country, from its name or a place in it.

        Args:
            name (str): The words.

        Returns:
            str: The country's name.
        """
        return COUNTRY.get(name.lower().strip()) or self._place(name)["country"] or name.title()

    def _quiet_country(self, name: str) -> str:
        """A place's country, or nothing when offline.

        Args:
            name (str): The place.

        Returns:
            str: A place's country, or nothing when offline.
        """
        try:
            p = self.info.place(COUNTRY.get(name.lower().strip(), name))
            return p["country"] if p else ""
        except LookupFailed:
            return ""

    def _quiet_advice(self, country: str) -> Optional[dict]:
        """Travel advice, or nothing when offline.

        Args:
            country (str): The name of the country.

        Returns:
            Optional[dict]: Travel advice, or nothing when offline. None if ``LookupFailed`` is
                caught.
        """
        try:
            return self.info.advice(country)
        except LookupFailed:
            return None

    def _abroad(self, t: dict) -> list[str]:
        """The foreign countries on a trip.

        Args:
            t (dict): The trip.

        Returns:
            list[str]: Their names, in order.
        """
        return list(dict.fromkeys(s["country"] for s in t["stops"] if s["country"] and s["country"] != self.home_country))

    # -- money ------------------------------------------------------------------------
    def _money(self, amount: float, currency: str = "") -> str:
        """An amount to show.

        Args:
            amount (float): How much.
            currency (str): Its code; your own when empty. Defaults to ``''``.

        Returns:
            str: Such as ``₹5,400``.
        """
        c = currency or self.currency
        sign = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}.get(c)
        return f"{sign}{amount:,.0f}" if sign else f"{amount:,.0f} {c}"

    def _home(self, amount: float, currency: str) -> Optional[float]:
        """An amount in your own currency.

        Args:
            amount (float): How much.
            currency (str): Its code.

        Returns:
            Optional[float]: The amount, or None when no rate is available.
        """
        if not currency or currency == self.currency:
            return amount
        try:
            return float(self._convert(amount, currency, self.currency))
        except Exception:
            logger.info("Charon: no rate for %s.", currency, exc_info=True)
            return None

    # -- bookings -----------------------------------------------------------------------
    def _bookings(self, **where: Any) -> list[dict]:
        """Bookings, earliest first.

        Args:
            **where (Any): Columns that must have these values.

        Returns:
            list[dict]: The entries, each a ``dict``.
        """
        return self.store.rows("trip_bookings", "starts", **where)

    @staticmethod
    def _short(b: dict) -> str:
        """A booking in a few words.

        Args:
            b (dict): The booking.

        Returns:
            str: Such as ``flight AI 542 to Goa on Sun 3 Jan, 06:40``.
        """
        s = b["kind"] + (f" {b['number']}" if b["number"] else f" {b['provider']}" if b["provider"] else "")
        if b["dest"]:
            s += f" {'in' if b['kind'] in (*STAYS, 'activity', 'car') else 'to'} {b['dest']}"
        return s + (f" on {nice(b['starts'])}" if b["starts"] else "")

    def _long(self, b: dict) -> str:
        """A booking with everything known about it.

        Args:
            b (dict): The booking.

        Returns:
            str: One line.
        """
        parts = [f"{b['id']}. " + " ".join(x for x in (b["kind"].capitalize(), b["provider"], b["number"]) if x)]
        parts.append(f"{b['origin']} to {b['dest']}" if b["origin"] and b["dest"] else b["dest"])
        parts.append(nice(b["starts"]) + (f" to {nice(b['ends'])}" if b["ends"] else "") if b["starts"] else "")
        parts.append(f"delayed by {span(b['delay_minutes'])}" if b["delay_minutes"] else "")
        parts += [f"seat {b['seat']}" if b["seat"] else "", f"ref {b['ref']}" if b["ref"] else "", self._money(b["price"], b["currency"]) if b["price"] else ""]
        parts += ["" if b["status"] == "booked" else b["status"], f"refund {b['refund']}" if b["refund"] else ""]
        return ", ".join(p for p in parts if p)

    def _find(self, a: dict, live: bool = True, first: bool = False) -> dict:
        """The booking some words mean.

        Args:
            a (dict): ``id``, ``n`` (number), ``k`` (kind) and ``to``.
            live (bool): Prefer bookings that still stand. Defaults to ``True``.
            first (bool): Take the next one when several fit, instead of asking. Defaults to ``False``.

        Returns:
            dict: The booking.

        Raises:
            ValueError: If there is none, or several fit.
        """
        rows, today = self._bookings(), self._today().isoformat()
        kind = words.kind_of(a.get("k") or "")
        if a.get("id"):
            fit = [b for b in rows if b["id"] == int(a["id"])]
        else:
            n, to = re.sub(r"\W", "", a.get("n") or "").lower(), (a.get("to") or "").lower().strip()
            fit = [b for b in rows if (not kind or b["kind"] == kind or kind in STAYS and b["kind"] in STAYS) and (not n or re.sub(r"\W", "", b["number"]).lower() == n)
                   and (not to or to in f"{b['dest']} {b['provider']}".lower())]
            if live:
                fit = [b for b in fit if b["status"] == "booked"] or fit
            ahead = [b for b in fit if (b["ends"] or b["starts"])[:10] >= today]
            if len(ahead) > 1 and not (n or to or first):
                raise ValueError("Which one: " + "; ".join(f"{self._short(b)} (booking {b['id']})" for b in ahead[:5]) + "? Say its number or where it goes")
            fit = ahead[:1] or fit[-1:]
        if not fit:
            raise ValueError(f"I have no such {kind or 'booking'} saved. Say \"show my bookings\"")
        return fit[0]

    def _note(self, b: dict, what: str, **fields: Any) -> dict:
        """Change a booking and keep a line about it in its history.

        Args:
            b (dict): The booking.
            what (str): What happened.
            **fields (Any): New values.

        Returns:
            dict: The booking as it is now.
        """
        log = [*b["log"], f"{self._clock():%Y-%m-%d %H:%M} {what}"]
        self.store.set("trip_bookings", b["id"], log=log, **fields)
        return {**b, **fields, "log": log}

    def _next_leg(self, b: dict) -> Optional[tuple[dict, float]]:
        """The next journey after a booking, when it follows within sixteen hours.

        Args:
            b (dict): The booking.

        Returns:
            Optional[tuple[dict, float]]: The next booking and the minutes between them, delays included; None when
                there is none or a time is missing.
        """
        if b["kind"] not in MOVES or "T" not in (b["ends"] or ""):
            return None
        planned = datetime.fromisoformat(b["ends"])
        later = [x for x in self._bookings(status="booked") if x["id"] != b["id"] and x["kind"] in MOVES and "T" in x["starts"] and datetime.fromisoformat(x["starts"]) >= planned]
        if not later:
            return None
        n = later[0]
        gap = (datetime.fromisoformat(n["starts"]) + timedelta(minutes=n["delay_minutes"]) - planned - timedelta(minutes=b["delay_minutes"])).total_seconds() / 60
        return (n, gap) if gap < 16 * 60 else None

    def _tight(self, b: dict) -> str:
        """A warning when the connection before or after a booking is too short.

        Args:
            b (dict): The booking.

        Returns:
            str: The warning, or empty.
        """
        before = [x for x in self._bookings(status="booked") if x["starts"] < b["starts"]][-1:]
        for x in [b, *before]:
            nxt = self._next_leg(x)
            if nxt and b["id"] in (x["id"], nxt[0]["id"]):
                least = GAP.get(nxt[0]["kind"], 30)
                if nxt[1] < least:
                    return (f"\nCareful: {'only ' + span(nxt[1]) if nxt[1] > 0 else 'no time'} between the {x['kind']} arriving and the {self._short(nxt[0])}. "
                            f"Leave at least {span(least)}.")
        return ""

    def _alternatives(self, b: dict) -> str:
        """Other ways to make a journey, on its day or today.

        Args:
            b (dict): The booking.

        Returns:
            str: One link for each kind of transport.
        """
        day = max(b["starts"][:10], self._today().isoformat())
        kinds = [b["kind"]] if b["kind"] not in ("flight", "train", "bus") else [b["kind"], *[k for k in ("flight", "train", "bus") if k != b["kind"]]]
        return "\n".join(f"- {k.capitalize()}: {links.options(k, b['origin'], b['dest'], day, b['ends'][:10] if k in STAYS else '', india=self.home_country == 'India')[0][1]}" for k in kinds)
