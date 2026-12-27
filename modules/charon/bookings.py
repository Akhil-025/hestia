"""
modules/charon/bookings.py

Bookings from the search to the refund, and help when something is late, cancelled, missed or lost.
"""
from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta
from typing import Any, Optional

from modules.charon import links, words
from modules.charon.base import GAP, Shared, join, need, ok, span
from modules.charon.info import LookupFailed, days_between, km, plain, short
from modules.charon.route import Request
from modules.charon.words import MOVES, STAYS, nice

logger = logging.getLogger(__name__)

_PLURAL = {"bus": "buses", "ferry": "ferries", "activity": "activities"}


class Bookings(Shared):
    """Searching, booking records and disruptions."""

    # ------------------------------------------------------------------ records
    def _trip_for(self, day: str, place: str) -> Optional[dict]:
        """The trip a booking belongs to: one that goes there around that day, else one that covers the day.

        Args:
            day (str): ISO day.
            place (str): The destination.

        Returns:
            Optional[dict]: The trip a booking belongs to: one that goes there around that day, else
                one that covers the day.
        """
        near = []
        for t in self._trips():
            if t["status"] != "cancelled" and t["starts"]:
                a, b = date.fromisoformat(t["starts"]) - timedelta(days=2), date.fromisoformat(t["ends"] or t["starts"]) + timedelta(days=2)
                if a <= date.fromisoformat(day) <= b:
                    near.append(t)
        goes = [t for t in near if place and any(place.lower() in s["place"].lower() or s["place"].lower() in place.lower() for s in t["stops"])]
        return next(iter(goes or near), None)

    def _do_booking(self, req: Request) -> dict:
        """Save or change a booking.

        Args:
            req (Request): The request.

        Returns:
            dict: The reply.

        Raises:
            ValueError: If a change has no new detail in it.
        """
        a, act = req.args, req.action
        if act == "add":
            return self._add_booking(a)
        if act == "delete":
            if not self.store.drop("trip_bookings", int(a["id"])):
                return ok(f"There is no booking {a['id']}.")
            return ok(f"Removed booking {a['id']} from my list. That doesn't cancel it with the company.")
        if act == "refund":
            m = words.money(f"for {a['x']}") if a.get("x") else None
            b = self._find({"k": a.get("y") or ""}, live=False, first=True) if not a.get("y") else self._cancelled(a["y"])
            if re.search(r"\bexpect", req.said, re.I):
                amount = m[0] if m else b["price"]
                self._note(b, f"refund of {amount} expected", refund="expected", refund_amount=amount)
                return ok(f"I'll watch for a refund of {self._money(amount or 0, b['currency'])} for the {self._short(b)}.")
            got = m[0] if m else b["refund_amount"] or b["price"] or 0
            self._note(b, f"refund received: {got}", refund="received", refund_amount=got)
            less = (b["price"] or 0) - got
            return ok(f"Noted: {self._money(got, b['currency'])} back for the {self._short(b)}." + (f" That is {self._money(less, b['currency'])} less than you paid." if less > 1 else ""))
        b = self._find(a)
        if act == "cancel":
            b = self._note(b, "cancelled by you", status="cancelled", refund="expected" if b["price"] else "", refund_amount=b["price"])
            how = {"flight": "on the airline's site under Manage booking", "train": "on IRCTC under Booked ticket history"}.get(b["kind"], f"with {b['provider']}" if b["provider"] else "on the site where you booked")
            return ok(f"I marked the {self._short(b)} as cancelled. I can't cancel it with the company: if you haven't yet, do that {how}" + (f", reference {b['ref']}" if b["ref"] else "") + "."
                      + (f" I'll watch the refund. You paid {self._money(b['price'], b['currency'])}; the rules of your fare decide how much comes back." if b["price"] else ""), booking=b["id"])
        new = words.booking(a["x"], self._today()) if re.search(r"\d|tomorrow|day\b", a["x"], re.I) else {}
        fields: dict[str, Any] = {k: new[k] for k in ("number", "seat", "ref") if new.get(k)}
        starts, times = new.get("start", ""), words.times(a["x"])
        if not starts and times and b["starts"]:
            starts = f"{b['starts'][:10]}T{times[0]}"
        if starts:
            if "T" not in starts and "T" in b["starts"]:
                starts += b["starts"][10:]
            fields["starts"] = starts
            if new.get("end"):
                fields["ends"] = new["end"]
            elif b["ends"] and b["starts"]:
                e = datetime.fromisoformat(b["ends"]) + (datetime.fromisoformat(starts) - datetime.fromisoformat(b["starts"]))
                fields["ends"] = e.isoformat()[:16] if "T" in b["ends"] else e.date().isoformat()
        if not fields:
            raise ValueError("I didn't find a new date, time, seat or number in that")
        b = self._note(b, "changed: " + ", ".join(f"{k} {v}" for k, v in fields.items()), **fields, delay_minutes=0)
        return ok(f"Updated: {self._long(b)}. This changes my notes only; change it with the company too." + self._tight(b), booking=b["id"])

    def _cancelled(self, text: str) -> dict:
        """The booking a refund is about: a cancelled one first.

        Args:
            text (str): The words.

        Returns:
            dict: The booking.
        """
        kind, low = words.kind_of(text), text.lower()
        rows = [b for b in self._bookings() if b["refund"] == "expected" and (b["kind"] == kind or kind in STAYS and b["kind"] in STAYS or b["dest"] and b["dest"].lower() in low or b["provider"] and b["provider"].lower() in low)]
        return rows[0] if rows else self._find({"k": text}, live=False, first=True)

    def _add_booking(self, a: dict) -> dict:
        """Save a booking from your words or a pasted confirmation.

        Args:
            a (dict): What was said.

        Returns:
            dict: What was understood.
        """
        f = words.booking(a["x"], self._today())
        if not f.get("kind"):
            return need("Is it a flight, train, bus, hotel, or something else?", f"save this booking: {{}} {a['x']}")
        if not f.get("start"):
            return need(f"When does the {f['kind']} start?", f"save this booking: {a['x']} on {{}}")
        t = self._trip(a["trip"]) if a.get("trip") else self._trip_for(f["start"][:10], f.get("dest", ""))
        for b in self._bookings(kind=f["kind"], status="booked"):
            if b["starts"][:10] == f["start"][:10] and (f.get("ref") and b["ref"] == f["ref"] or f.get("number") and b["number"] == f["number"]):
                return ok(f"I already have that one: {self._long(b)}.", booking=b["id"])
        i = self.store.add("trip_bookings", trip=t["id"] if t else None, kind=f["kind"], provider=f.get("provider", ""), number=f.get("number", ""), ref=f.get("ref", ""), origin=f.get("origin", ""),
                           dest=f.get("dest", ""), starts=f["start"], ends=f.get("end", ""), price=f.get("price"), currency=(f.get("currency") or self.currency) if f.get("price") else "",
                           seat=f.get("seat", ""), log=[f"{self._clock():%Y-%m-%d %H:%M} saved"])
        b = self._bookings(id=i)[0]
        if t:
            self._current = t["id"]
        s = f"Saved {self._long(b)}" + (f", for your trip {t['name']}." if t else ". It belongs to no trip yet.")
        missing = [w for w, k in (("reference", "ref"), ("price", "price")) if not f.get(k)]
        if missing:
            s += f" I found no {join(missing)} in that."
        if b["kind"] == "flight" and "T" in b["starts"]:
            s += " Web check-in usually opens 24 to 48 hours before; I'll remind you."
        return ok(s + self._tight(b), booking=i, trip=t["id"] if t else None)

    def _waited(self, b: dict) -> int:
        """How long a refund has been awaited.

        Args:
            b (dict): The booking.

        Returns:
            int: Days since it was cancelled.
        """
        line = next((x for x in reversed(b["log"]) if "cancelled" in x or "expected" in x), "")
        return (self._today() - date.fromisoformat(line[:10])).days if line else 0

    def _do_bookings(self, req: Request) -> dict:
        """List bookings, refunds or check-in times.

        Args:
            req (Request): The request.

        Returns:
            dict: The list.
        """
        a, act, now = req.args, req.action, self._clock()
        rows, today = self._bookings(), now.date().isoformat()
        if act == "refunds":
            due, got = [b for b in rows if b["refund"] == "expected"], [b for b in rows if b["refund"] == "received"]
            s = "Refunds you're waiting for:\n" + "\n".join(f"- {self._short(b)}: {self._money(b['refund_amount'] or 0, b['currency'])}, waiting {self._waited(b)} days" for b in due) if due else "You aren't waiting for any refund."
            if got:
                s += "\nReceived: " + join([f"{self._money(b['refund_amount'] or 0, b['currency'])} for the {self._short(b)}" for b in got[-5:]]) + "."
            return ok(s, waiting=[b["id"] for b in due])
        if act == "checkin":
            return self._checkin(req, now)
        want, y, past = (a.get("x") or "").lower(), (a.get("y") or "").lower(), bool(re.search(r"past|history", req.said, re.I))
        if want == "cancelled":
            rows = [b for b in rows if b["status"] == "cancelled"]
        elif not past:
            rows = [b for b in rows if (b["ends"] or b["starts"])[:10] >= today and b["status"] == "booked"]
        kind = words.kind_of(want)
        if kind:
            rows = [b for b in rows if b["kind"] == kind or kind in STAYS and b["kind"] in STAYS]
        if y:
            name = re.sub(r"\s*trip$", "", y)
            ids = {t["id"] for t in self._trips() if name in t["name"].lower()}
            rows = [b for b in rows if b["trip"] in ids or name in f"{b['dest']} {b['provider']}".lower()]
        if re.match(r"when", req.said, re.I) and rows:
            b = rows[0]
            left = datetime.fromisoformat(b["starts"]) - now
            return ok(f"Your {self._short(b)}, in {f'{left.days} days' if left.days > 1 else span(max(left.total_seconds() / 60, 0))}." + (f" Reference {b['ref']}." if b["ref"] else ""), booking=b["id"])
        return ok("\n".join(self._long(b) for b in rows) or "You have no such bookings.", bookings=[b["id"] for b in rows])

    def _checkin(self, req: Request, now: datetime) -> dict:
        """When and where to check in.

        Args:
            req (Request): The request.
            now (datetime): The time.

        Returns:
            dict: The times.
        """
        b = self._find({"k": req.args.get("x") or ("hotel" if re.search(r"check[- ]?out", req.said, re.I) else "")}, first=True)
        ref = f" Reference {b['ref']}." if b["ref"] else ""
        if b["kind"] in STAYS:
            return ok(f"{b['provider'] or b['kind'].capitalize()}: check in on {nice(b['starts'])}{'' if 'T' in b['starts'] else ' (most hotels from 14:00)'}"
                      + (f", check out on {nice(b['ends'])}{'' if 'T' in b['ends'] else ' (usually by 11:00)'}" if b["ends"] else "") + f".{ref}")
        if b["kind"] != "flight":
            return ok(f"The {self._short(b)} needs no check-in that I know of.")
        if "T" not in b["starts"]:
            return ok(f"Tell me what time the {self._short(b)} leaves, and I can say.")
        at = datetime.fromisoformat(b["starts"])
        opens = at - timedelta(hours=48)
        return ok(f"Your {self._short(b)}: web check-in usually opens {nice(opens.isoformat()[:16])}, or a day later with some airlines, and closes about an hour before departure."
                  + (" It should be open now:" if opens <= now < at else "") + f" {links.checkin(b['provider'], b['number'])}{ref}")

    # ------------------------------------------------------------------ searching
    def _do_search(self, req: Request) -> dict:
        """Find ways to travel or places to stay, or compare what you saved.

        Args:
            req (Request): The request.

        Returns:
            dict: Links and estimates.
        """
        a, act = req.args, req.action
        if act == "travel":
            return self._ways(a.get("a") or self.home_city, a["b"], a.get("by", ""))
        kind = words.kind_of(a["k"])
        if act == "compare_add":
            t, parts = self._trip(), [x.strip() for x in a["x"].split(",") if x.strip()]
            p = words.money(a["x"]) or next((m for x in parts[1:] or parts if (m := words.money(f"for {x}"))), None)
            self.store.add("trip_options", trip=t["id"], kind=kind, name=parts[0], price=p[0] if p else None, currency=(p[1] if p else "") or self.currency,
                           per="night" if re.search(r"night", a["x"], re.I) else "", notes=", ".join(x for x in parts[1:] if not re.search(r"\d{3,}", x)))
            return ok(f"Saved {parts[0]} as a {kind} option for {t['name']}. Say \"compare {_PLURAL.get(kind, kind + 's')}\" when you have more.")
        if act == "compare":
            return self._compare(kind, self._trip(re.sub(r"\s*trip$", "", a.get("x", ""))))
        cabin = re.search(r"\b(premium economy|economy|business|first)(?: class)?\b", req.said, re.I)
        return self._look_for(kind, a["x"], cabin.group(1).lower() if cabin and kind == "flight" else "")

    def _compare(self, kind: str, t: dict) -> dict:
        """The options you saved, cheapest first.

        Args:
            kind (str): Which kind.
            t (dict): The trip.

        Returns:
            dict: The comparison.
        """
        rows = [o for o in self.store.rows("trip_options", trip=t["id"]) if o["kind"] == kind or kind in STAYS and o["kind"] in STAYS]
        if not rows:
            return ok(f"You haven't saved any {kind} options for {t['name']}. Say \"add a {kind} option: Taj, 5000 a night\".")
        nights = max(len(days_between(t["starts"], t["ends"])) - 1, 1) if t["starts"] else 1
        cost = lambda o: (self._home(o["price"], o["currency"]) or o["price"]) * (nights if o["per"] else 1)             # noqa: E731
        priced = sorted((o for o in rows if o["price"]), key=cost)
        lines = []
        for o in [*priced, *[o for o in rows if not o["price"]]]:
            price = "no price" if not o["price"] else self._money(o["price"], o["currency"]) + (f" a night, {self._money(o['price'] * nights, o['currency'])} for {nights} nights" if o["per"] else "")
            lines.append(f"- {o['name']}: {price}" + (f" ({o['notes']})" if o["notes"] else ""))
        s = "\n".join(lines)
        if len(priced) > 1:
            s += f"\n{priced[0]['name']} is the cheapest, {self._money(cost(priced[1]) - cost(priced[0]))} less in all than {priced[1]['name']}."
        return ok(s, options=len(rows))

    def _look_for(self, kind: str, x: str, cabin: str = "") -> dict:
        """Links to look for something, with your journey and preferences filled in.

        Args:
            kind (str): What.
            x (str): The rest of the request.
            cabin (str): The cabin you asked for; your usual one when empty. Defaults to ``''``.

        Returns:
            dict: The links.
        """
        ds, n, t, many = words.dates(x, self._today()), words.people(x), self._maybe_trip(), _PLURAL.get(kind, kind + "s")
        m = re.search(r"\b(?:for|during) (?:my |the |our )?([\w ]+?) trip\b", x, re.I)
        if m:
            t = self._trip(m.group(1))
        stay = kind in (*STAYS, "activity", "car")
        o, d = ("", words.where(x)) if stay else words.route(x)
        if not d and (m or stay) and t and t["stops"]:
            d = t["stops"][0]["place"]
        if not d:
            g = re.search(r"\b(?:to|in|near|at) (?:the )?([\w ]+?)(?= on\b| at\b| by\b| for\b| from\b| tomorrow| today|[?.]|$)", x, re.I)
            d = words._place(g.group(1)) if g else ""
        if not d:
            return need("In which place?" if stay else "Where to?", f"find {many} {'in' if stay else 'to'} {{}} {x}")
        if not o and kind in ("flight", "train", "bus", "ferry"):
            o = (t or {}).get("origin") or self.home_city
            if not o:
                when = f" on {ds[0].isoformat()}" if ds else ""
                return need("From where?", f"find {many} from {{}} to {d}{when}")
        goes = t if t and t["starts"] and any(s["place"].lower() == d.lower() for s in t["stops"]) else None
        from_trip = bool(goes and not ds)
        if goes and from_trip:
            ds = [date.fromisoformat(goes["starts"]), date.fromisoformat(goes["ends"])]
        start, end = ds[0].isoformat() if ds else "", ds[1].isoformat() if len(ds) > 1 else ""
        if kind in ("flight", "train", "bus") and not from_trip and not re.search(r"\breturn|round[- ]trip|\bback\b", x, re.I):
            end = ""
        n = n or (goes["people"] if goes else 1)
        prefs = self.store.preferences()
        rows = links.options(kind, o, d, start, end, n, cabin or prefs.get("cabin", ""), self.home_country == "India")
        head = f"{many.capitalize()} " + (f"from {o} to {d}" if o else f"in {d}" if stay else f"to {d}")
        head += (f", {nice(start)}" if start else "") + (f" to {nice(end)}" if end else "") + (f", {n} people" if n > 1 else "")
        s = head + ":\n" + "\n".join(f"- {name}: {url}" for name, url in rows)
        extra = []
        if kind == "flight":
            extra = [f"you prefer {prefs[k]}{' seats' if k == 'seat' else ''}" for k in ("airline", "cabin", "seat") if prefs.get(k)]
        if kind in STAYS:
            extra = [f"you {w} {prefs[k]}" for k, w in (("stay", "prefer"), ("accessibility", "need")) if prefs.get(k)]
            try:
                near = sorted(self.info.nearby(self._place(d), "hostel" if kind == "hostel" else "hotel"), key=lambda h: str(h["stars"]), reverse=True)[:8]
                if near:
                    s += "\nOn the map there: " + ", ".join(h["name"] + (f" ({h['stars']} stars)" if h["stars"] else "") for h in near) + " (OpenStreetMap; no prices)."
            except (LookupFailed, ValueError):
                logger.debug("Charon: no map places.", exc_info=True)
        if extra:
            s += f"\nRemember, {join(extra)}."
        return ok(s + f"\nI can't book or pay. When you have booked, tell me: \"I booked a {kind} ...\".", links=rows)

    def _ways(self, a: str, b: str, by: str) -> dict:
        """Ways to get from one place to another, with rough times.

        Args:
            a (str): From.
            b (str): The place you are going to.
            by (str): Only this way, or empty.

        Returns:
            dict: Ways to get from one place to another, with rough times.
        """
        if not a:
            return need("From where?", f"how do I get from {{}} to {b}")
        a, b = words._place(a), words._place(b)
        p, q = self._place(a), self._place(b)
        d, same = km((p["lat"], p["lon"]), (q["lat"], q["lon"])), p["code"] == q["code"]
        road = d * 1.3
        drive = self._drive.estimate(f"{a}, {p['country']}", f"{b}, {q['country']}") if self._drive is not None and getattr(self._drive, "enabled", False) and d < 1500 else None
        rows = [("road", drive.minutes if drive else road / 55 * 60, d < 1200 and (same or d < 600)), ("train", d * 1.25 + 20, same and d > 50), ("bus", road / 45 * 60, same and 20 < d < 900), ("flight", d / 750 * 60 + 150, d > 300)]
        want = {"car": "road", "cab": "road", "taxi": "road", "air": "flight", "plane": "flight"}.get(by.lower(), by.lower())
        rows = sorted([r for r in rows if (r[0] == want if want else r[2])] or rows[:1], key=lambda r: r[1])
        name = {"road": "By car", "train": "By train", "bus": "By bus", "flight": "By air, with 2.5 hours for the airports"}
        return ok(f"{a} to {b} is {d:,.0f} km in a straight line.\n" + "\n".join(f"- {name[w]}: about {span(m)}" for w, m, _ in rows)
                  + ("\nThe road time is from a route planner; other times" if drive else "\nThese times") + " are estimates from the distance, not a timetable."
                  f" Say \"find {'trains' if same else 'flights'} from {a} to {b} on 3 January\" for real ones.", km=round(d), minutes={w: round(m) for w, m, _ in rows})

    # ------------------------------------------------------------------ when things go wrong
    @staticmethod
    def _rights(b: dict) -> str:
        """Where to ask for a refund or complain.

        Args:
            b (dict): The booking.

        Returns:
            str: The advice.
        """
        if b["kind"] == "flight":
            return ("Ask the airline first for a free seat on another flight or a full refund, in writing. If the airline cancelled, don't cancel the ticket yourself, or you may lose the refund. "
                    "In India you can complain at airsewa.gov.in.")
        if b["kind"] == "train":
            return "For a refund on a train that is cancelled or very late, look in your IRCTC booking: an e-ticket is refunded there, and other cases need a TDR filed before the deadline it states."
        return f"Ask {b['provider'] or 'the company'} for a replacement or a refund, in writing."

    def _do_disruption(self, req: Request) -> dict:
        """Help when something is late, cancelled, missed or lost.

        Args:
            req (Request): The request.

        Returns:
            dict: What to do.
        """
        a, act = req.args, req.action
        if act == "emergency":
            return self._emergency(a, "passport" in req.said.lower())
        if act == "history":
            rows = [(x[:16], b, x[17:]) for b in self._bookings() for x in b["log"] if re.search(r"delay|cancel|missed", x)]
            return ok("\n".join(f"- {w}: {self._short(b)}, {x}" for w, b, x in sorted(rows, key=lambda r: r[0], reverse=True)[:15]) or "None of your journeys has gone wrong so far.")
        if act == "watch":
            return self._check_now(a)
        if act == "missed" and not re.search(r"missed", req.said, re.I):
            return self._connections()
        b = self._find(a, first=True)
        if act == "late":
            if not a.get("h"):
                return need("By how long?", f"my {b['kind']} {b['number']} is delayed by {{}}".replace("  ", " "))
            h = a["h"].lower()
            n = 1.0 if h in ("a", "an") else 0.5 if h.startswith("half") else float(h)
            return self._late(b, int(n * (60 if a["u"].lower().startswith("h") else 1)))
        off = act == "off"
        b = self._note(b, "cancelled by the company" if off else "missed", status="cancelled" if off else "missed", **({"refund": "expected", "refund_amount": b["price"]} if off and b["price"] else {}))
        s = f"I marked the {self._short(b)} as {'cancelled' if off else 'missed'}.\n"
        if not off:
            s += "Go to the desk at the airport or station now. If one ticket covers both parts, ask to be rebooked on it; with separate tickets you usually pay for the new one.\n"
        s += self._rights(b) + (f" Reference {b['ref']}." if b["ref"] else "") + f"\nOther ways:\n{self._alternatives(b)}"
        hit = [x for x in self._bookings(trip=b["trip"], status="booked") if x["starts"] >= b["starts"][:10]] if b["trip"] and b["kind"] in MOVES else []
        if hit:
            s += "\nThis may also affect: " + "; ".join(self._short(x) for x in hit[:4]) + ". Tell the hotel if you arrive late, so it keeps the room."
        return ok(s, booking=b["id"], affected=[x["id"] for x in hit])

    def _connections(self) -> dict:
        """Whether there is enough time between your coming journeys.

        Returns:
            dict: One line per connection.
        """
        rows = [(x, n) for x in self._bookings(status="booked") if x["starts"][:10] >= self._today().isoformat() and (n := self._next_leg(x))]
        lines = []
        for x, (nxt, gap) in rows:
            least = GAP.get(nxt["kind"], 30)
            lines.append(f"- {self._short(x)}, then {self._short(nxt)}: {span(gap) if gap > 0 else 'no time'} between them, " + ("enough." if gap >= least else f"too little; leave {span(least)}."))
        return ok("\n".join(lines) or "I see no connection, or I don't know when your journeys arrive.", tight=[x["id"] for x, (nxt, gap) in rows if gap < GAP.get(nxt["kind"], 30)])

    def _late(self, b: dict, minutes: int) -> dict:
        """Record a delay and see what it does to the rest of the journey.

        Args:
            b (dict): The booking.
            minutes (int): The delay.

        Returns:
            dict: What it means.
        """
        b = self._note(b, f"delayed by {span(minutes)}", delay_minutes=minutes)
        by = timedelta(minutes=minutes)
        when = [f"{w} about {datetime.fromisoformat(b[k]) + by:%H:%M}" for w, k in (("leaves", "starts"), ("arrives", "ends")) if "T" in b[k]]
        s = f"Noted: the {self._short(b)} is {span(minutes)} late" + (f", so it {join(when)}" if when else "") + "."
        nxt = self._next_leg(b)
        if nxt:
            leg, gap = nxt
            if gap >= GAP.get(leg["kind"], 30):
                s += f" You still have {span(gap)} before the {self._short(leg)}, which is enough."
            else:
                s += (f"\nYou {'will' if gap <= 0 else 'may'} miss the {self._short(leg)}: {'it leaves before you arrive' if gap <= 0 else 'only ' + span(gap) + ' between them'}. Call now to move it."
                      + (f" Reference {leg['ref']}." if leg["ref"] else "") + f"\nOther ways for that part:\n{self._alternatives(leg)}")
        if "T" in b["ends"]:
            arrive = datetime.fromisoformat(b["ends"]) + by
            stay = next((x for x in self._bookings(status="booked") if x["kind"] in STAYS and x["starts"][:10] == b["ends"][:10]), None)
            if stay and (arrive.hour >= 21 or arrive.date().isoformat() > b["ends"][:10]):
                s += f"\nTell {stay['provider'] or 'the hotel'} that you arrive late, so it keeps the room."
        if minutes >= 180:
            s += "\n" + self._rights(b)
        return ok(s, booking=b["id"], next=nxt[0]["id"] if nxt else None)

    def _check_now(self, a: dict) -> dict:
        """Look up the journeys of the next two days.

        Args:
            a (dict): ``k`` for one kind.

        Returns:
            dict: What was found.
        """
        kind, today = words.kind_of(a.get("k") or ""), self._today()
        rows = [b for b in self._bookings(status="booked") if b["kind"] in MOVES and today.isoformat() <= b["starts"][:10] <= (today + timedelta(days=2)).isoformat() and (not kind or b["kind"] == kind)]
        out = []
        for b in rows:
            if b["kind"] == "flight" and b["number"]:
                got = self.queries.ask("prometheus", "flight_status", {"number": b["number"]}) or ""
                out.append(f"- {self._short(b)}: {short(str(got), 220) if got else 'I could not look it up; ask the airline.'}")
            elif b["kind"] == "train":
                out.append(f"- {self._short(b)}: see its running status at https://enquiry.indianrail.gov.in/mntes/; I can't read that site.")
            else:
                out.append(f"- {self._short(b)}: I can't look this up; ask {b['provider'] or 'the company'}.")
        return ok("\n".join(out) or "You have no journeys in the next two days. I look up your flights by myself from a day before they leave.", bookings=[b["id"] for b in rows])

    def _emergency(self, a: dict, passport: bool) -> dict:
        """Emergency numbers, the embassy, your contacts, and the fastest way out.

        Args:
            a (dict): ``x`` for where you are, ``to`` for where to go.
            passport (bool): Whether a passport is lost.

        Returns:
            dict: The help.
        """
        t = self._maybe_trip()
        here = a.get("x") or (t["stops"][0]["place"] if t and t["status"] == "ongoing" and t["stops"] else "")
        try:
            country = self._country(here) if here else self.home_country
        except (LookupFailed, ValueError):
            country = words._place(here)
        parts = []
        if passport:
            d = next(iter(self.store.rows("travel_documents", owner="me", kind="passport")), None)
            copy = f" (yours is number {d['number']}{', with a copy at ' + d['file'] if d['file'] else ''})" if d and d["number"] else ""
            parts.append(f"Lost passport: report it to the local police and keep the report. Then go to your embassy for an emergency certificate or a new passport, with photos, another ID and the old number{copy}.")
        if country == "India":
            parts.append("In India: 112 for any emergency, 108 for an ambulance in most states, 1363 for the tourist helpline.")
        else:
            text = " ".join(((self._quiet_advice(country) or {}).get("parts") or {}).values())
            nums = list(dict.fromkeys(f"{plain(w)}: {re.sub(r'(?i)^(?:dial|call) ', '', plain(v)).rstrip('.')}" for w, v in re.findall(r"<h[234][^>]*>\s*((?:Ambulance|Police|Fire|Emergency)[^<]*)</h[234]>\s*<p>([^<]*\d[^<]*)</p>", text)))
            parts.append(f"In {country}: " + ("; ".join(nums[:4]) + " (UK government travel advice)." if nums else "I couldn't look up the numbers. 112 works from a mobile phone in many countries."))
            parts.append("Indian embassies and their emergency phones: https://www.mea.gov.in/indian-missions-abroad-new.htm" if self.home_country == "India" else "Call your own country's embassy there.")
        mates = self.store.travellers(t["id"]) if t else []
        parts += [f"{p['name']}'s contact: {p['emergency']}" for p in self.store.companions() if p["emergency"] and p["name"] in mates][:4]
        ins = next(iter(self.store.rows("travel_documents", kind="travel insurance")), None)
        if ins:
            parts.append(f"Travel insurance: {ins['number'] or 'saved'}{', ' + ins['file'] if ins['file'] else ''}. Call them before you pay for anything large.")
        if a.get("to"):
            parts.append("Fastest ways out:\n" + "\n".join(f"- {k.capitalize()}: {links.options(k, words._place(here), words._place(a['to']), self._today().isoformat())[0][1]}" for k in ("flight", "train", "bus")))
        return ok("\n".join(parts), country=country)
