"""
modules/charon/planning.py

Trips, the plan for each day, facts about places, and who comes along.
"""
from __future__ import annotations

import html
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

from core.skills import plural
from modules.charon import words
from modules.charon.base import Shared, join, need, ok
from modules.charon.info import MONTHS, LookupFailed, days_between, km, plain, short, shortest, spread
from modules.charon.route import Request
from modules.charon.words import STAYS, nice

IDEAS = ["Goa", "Munnar", "Manali", "Jaipur", "Leh", "Udaipur", "Shillong", "Puducherry", "Srinagar", "Port Blair"]


class Planning(Shared):
    """Trips, itineraries, destinations and companions."""

    # ------------------------------------------------------------------ trips
    def _do_trip(self, req: Request) -> dict:
        """Create or change a trip.

        Args:
            req (Request): The request.

        Returns:
            dict: The reply.

        Raises:
            ValueError: If a date or stop isn't there.
        """
        a, act = req.args, req.action
        if act == "create":
            return self._create(a)
        if act == "optimise" and a.get("x"):
            names = [words._place(p) for p in re.split(r"\s*,\s*(?:and )?| and ", a["x"]) if p.strip()]
            pts = [(n, (p["lat"], p["lon"])) for n in names for p in [self._place(n)]]
            o = shortest(pts)
            total = sum(km(pts[i][1], pts[j][1]) for i, j in zip(o, o[1:]))
            return ok(f"Shortest order, starting in {names[0]}: {' → '.join(names[i] for i in o)}, about {total:,.0f} km in a straight line.", order=[names[i] for i in o])
        t = self._trip(a.get("trip", ""))
        if act == "delete":
            self.store.drop_trip(t["id"])
            self._current = None
            return ok(f"Deleted the trip {t['name']} with its plan and bookings. Your documents are kept.")
        if act == "cancel":
            self.store.set("trips", t["id"], status="cancelled")
            live = self._bookings(trip=t["id"], status="booked")
            return ok(f"I marked the trip {t['name']} as cancelled." + (f" These bookings still stand, and only you can cancel them with the company: {join([self._short(b) for b in live])}. "
                                                                        "Tell me when you have, so I can follow the refunds." if live else ""), open=[b["id"] for b in live])
        if act == "purpose":
            self.store.set("trips", t["id"], purpose=a["x"].lower())
            return ok(f"{t['name']} is a {a['x'].lower()} trip.")
        if act == "move":
            ds = words.dates(a["x"], self._today())
            if not ds:
                raise ValueError("I didn't find a date in that")
            return self._move(t, ds)
        if act == "optimise":
            return self._optimise(t)
        name = words._place(re.split(r"\s+(?:from|on|for)\s+", a["x"])[0])
        if act == "unstop":
            hit = next((s for s in t["stops"] if s["place"].lower() == name.lower()), None)
            if hit is None:
                raise ValueError(f"{name} isn't a stop on {t['name']}")
            self.store.drop("trip_stops", hit["id"])
            return ok(f"{name} is off the trip {t['name']}.")
        if name in {p["name"] for p in self.store.companions()}:
            return self._join(t, [name])
        ds = words.dates(a.get("x9") or a["x"], self._today())
        self.store.add("trip_stops", trip=t["id"], seq=len(t["stops"]) + 1, place=name, country=self._quiet_country(name), arrive=ds[0].isoformat() if ds else "", leave=ds[1].isoformat() if len(ds) > 1 else "")
        return ok(f"Added {name} to {t['name']}" + (f", {nice(ds[0].isoformat())}" if ds else "") + f". The route is {' → '.join([*[s['place'] for s in t['stops']], name])}. "
                  f"Say \"optimise the route for my {t['name']} trip\" for the shortest order.")

    def _create(self, a: dict) -> dict:
        """Start a trip.

        Args:
            a (dict): What was said.

        Returns:
            dict: The reply.
        """
        x, what = a.get("x", ""), (a.get("what") or a.get("what2") or "").lower()
        if not x:
            return need("Where to, and when?", f"plan a {what or 'trip'} to {{}}")
        ds, n = words.dates(x, self._today()), words.people(x)
        m = re.search(r"\bwith (.+?)(?= from\b| on\b| for\b| in\b|$)", x)
        mates = [w for w in re.findall(r"\b[A-Z][a-z]+\b", m.group(1)) if w.lower() not in words._MONTHS] if m else []
        body = re.sub(r"\bwith .+?(?= from\b| on\b| for\b|$)", "", x)
        g = re.search(rf"\bfrom (?:the )?(?!\d|{words._MON}\b|tomorrow|today|next|this|\w+day\b)([A-Za-z][A-Za-z .]*?)(?= from\b| on\b| for\b| to\b| next\b| \d|,|$)", body, re.I)
        origin = words._place(g.group(1)) if g else ""
        if g:
            body = body.replace(g.group(0), " ")
        body = re.split(rf"\s+(?:from|on|for|next|this|tomorrow|starting|between|during|in (?:{words._MON}))\b|\s+\d|,\s*(?=\d)", body, maxsplit=1, flags=re.I)[0]
        places = [words._place(p) for p in re.split(r"\s*,\s*(?:and |then )?|\s+and (?:then )?|\s+then\s+", body) if p.strip()]
        if not places:
            return need("Where to?", f"plan a trip to {{}} {x}")
        name = " and ".join(places) if len(places) < 3 else f"{places[0]} to {places[-1]}"
        if len(ds) > 1 and ds[-1] < ds[0]:
            return need(f"That ends before it begins: {nice(ds[0].isoformat())} to {nice(ds[-1].isoformat())}. From when to when?", f"plan a {what or 'trip'} to {join([words._place(p) for p in places])} from {{}}")
        start, end = (ds[0].isoformat(), ds[-1].isoformat()) if ds else ("", "")
        same = next((t for t in self._trips() if t["name"].lower() == name.lower() and t["status"] not in ("cancelled", "completed") and (not start or t["starts"] == start)), None)
        if same:
            self._current = same["id"]
            return ok(f"You already have a trip {name}" + (f" from {nice(same['starts'])}" if same["starts"] else "") + ".", trip=same["id"])
        purpose = next((p for p in ("business", "family", "group", "solo") if p in what), "leisure")
        i = self.store.add("trips", name=name, purpose=purpose, starts=start, ends=end, origin=origin or self.home_city, people=max(n, len(mates) + 1), currency=self.currency)
        for k, p in enumerate(places, 1):
            self.store.add("trip_stops", trip=i, seq=k, place=p, country=self._quiet_country(p))
        for w in mates:
            self.store.add_traveller(i, w)
        self._current = i
        t = self._trip()
        abroad = self._abroad(t)
        kind = "international " if abroad else "domestic " if all(s["country"] for s in t["stops"]) else ""
        s = f"Your {kind}trip to {join(places)}" + (f" with {join(mates)}" if mates else "")
        s += f" is planned from {nice(start)} to {nice(end)}, {len(days_between(start, end))} days." if start else f" is saved, without dates yet. Say \"move my {name} trip to 3 to 8 January\" when you know them."
        s += "".join(f"\n{v}" for v in (self._visa_line(c) for c in abroad) if v)
        s += "".join(f"\n{w}" for w in self._paper_problems(t))
        s += f"\nNext: \"find flights to {places[0]}\", \"find hotels in {places[0]}\", \"make an itinerary for my {name} trip\" or \"set the budget for my {name} trip to 40000\"."
        return ok(s, trip=i, places=places)

    def _move(self, t: dict, ds: list[date]) -> dict:
        """Give a trip new dates and shift its day plan along.

        Args:
            t (dict): The trip.
            ds (list[date]): New first day, and last day when given.

        Returns:
            dict: The reply.
        """
        old = date.fromisoformat(t["starts"]) if t["starts"] else None
        end = ds[-1] if len(ds) > 1 or not old else ds[0] + (date.fromisoformat(t["ends"]) - old)
        a, b = ds[0].isoformat(), end.isoformat()
        self.store.set("trips", t["id"], starts=a, ends=b)
        plans = self.store.rows("trip_activities", trip=t["id"])
        if old:
            by = ds[0] - old
            for x in plans:
                self.store.set("trip_activities", x["id"], day=(date.fromisoformat(x["day"]) + by).isoformat())
            for s in t["stops"]:
                moved = {k: (date.fromisoformat(s[k]) + by).isoformat() for k in ("arrive", "leave") if s[k]}
                if moved:
                    self.store.set("trip_stops", s["id"], **moved)
        off = [x for x in self._bookings(trip=t["id"], status="booked") if not a <= x["starts"][:10] <= b]
        return ok(f"{t['name']} is now from {nice(a)} to {nice(b)}." + (f" I moved {len(plans)} planned activities along." if plans and old else "")
                  + (f" These bookings no longer fit and need changing with the company: {join([self._short(x) for x in off])}." if off else ""), misfits=[x["id"] for x in off])

    def _optimise(self, t: dict) -> dict:
        """Put a trip's stops in the shortest order, starting from where you live when that is known.

        Args:
            t (dict): The trip.

        Returns:
            dict: The new route.
        """
        if len(t["stops"]) < 3:
            return ok(f"{t['name']} has {len(t['stops'])} stop{'s' if len(t['stops']) != 1 else ''}, so there is no order to improve.")
        spot = lambda n: (lambda p: (p["lat"], p["lon"]))(self._place(n))                                                  # noqa: E731
        pts = [(s["place"], spot(s["place"])) for s in t["stops"]]
        lead = [(t["origin"], spot(t["origin"]))] if t["origin"] else []
        order = [i - len(lead) for i in shortest(lead + pts) if i >= len(lead)]

        def length(o: list[int]) -> float:
            """The distance of an order.

            Args:
                o (list[int]): The order.

            Returns:
                float: Kilometres.
            """
            path = [p for _, p in lead] + [pts[i][1] for i in o]
            return sum(km(x, y) for x, y in zip(path, path[1:]))
        was, now = length(list(range(len(pts)))), length(order)
        if now >= was - 1:
            return ok(f"The order is already the shortest: {' → '.join(n for n, _ in pts)}, about {was:,.0f} km in a straight line.")
        for k, i in enumerate(order, 1):
            self.store.set("trip_stops", t["stops"][i]["id"], seq=k)
        return ok(f"New route{' from ' + t['origin'] if lead else ''}: {' → '.join(pts[i][0] for i in order)}, about {now:,.0f} km in a straight line instead of {was:,.0f}."
                  + (" Check the dates you gave the stops." if any(s["arrive"] for s in t["stops"]) else ""), order=[pts[i][0] for i in order])

    def _do_trips(self, req: Request) -> dict:
        """List trips.

        Args:
            req (Request): The request.

        Returns:
            dict: The list.
        """
        want, rows = req.args.get("x", "").lower(), self._trips()
        if re.search(r"\bnext\b", req.said, re.I):
            t = next((t for t in rows if t["status"] in ("ongoing", "planned", "booked") and t["starts"]), None)
            if t is None:
                return ok("You have no trip planned.")
            self._current, left = t["id"], (date.fromisoformat(t["starts"]) - self._today()).days
            return ok(f"{t['name']}, from {nice(t['starts'])} to {nice(t['ends'])}, {f'in {left} days' if left > 1 else 'tomorrow' if left == 1 else 'now'}.", trip=t["id"])
        states = {"upcoming": ("planned", "booked", "ongoing"), "past": ("completed",), "completed": ("completed",), "planned": ("planned", "booked"), "cancelled": ("cancelled",)}
        if want in states:
            rows = [t for t in rows if t["status"] in states[want]]
        elif want == "business":
            rows = [t for t in rows if t["purpose"] == "business"]
        elif want in ("international", "domestic"):
            rows = [t for t in rows if bool(self._abroad(t)) == (want == "international")]
        lines = []
        for t in rows:
            m = self.store.travellers(t["id"])
            lines.append(f"- {t['name']}: " + (f"{nice(t['starts'])} to {nice(t['ends'])}" if t["starts"] else "no dates") + f", {t['status']}, {t['purpose']}" + (f", with {join(m)}" if m else ""))
        return ok("\n".join(lines) or f"You have no {want + ' ' if want else ''}trips.", trips=[t["id"] for t in rows])

    # ------------------------------------------------------------------ day by day
    def _do_itinerary(self, req: Request) -> dict:
        """Plan, change, show or export the days of a trip.

        Args:
            req (Request): The request.

        Returns:
            dict: The reply.

        Raises:
            ValueError: If the day or the activity isn't in the trip.
        """
        a, act = req.args, req.action
        if act == "auto":
            name = a.get("trip") or a.get("x") or ""
            try:
                t = self._trip(name)
            except ValueError:
                place = words._place(name)
                return need(f"I have no trip to {place} yet. From when to when would it be?", f"plan a trip to {place} from {{}}") if place else need("Where to, and when?", "plan a trip to {}")
            return self._auto(t)
        t = self._trip(a.get("trip", ""))
        if act == "show":
            return self._show_days(t, a)
        if act == "export":
            return self._export(t)
        if not t["starts"]:
            raise ValueError(f"{t['name']} has no dates yet. Say \"move my {t['name']} trip to 3 to 8 January\"")
        rows, days = self.store.rows("trip_activities", "day, at", trip=t["id"]), days_between(t["starts"], t["ends"])
        n = int(a["day"]) if a.get("day") else 0
        if n and not 1 <= n <= len(days):
            raise ValueError(f"{t['name']} has {len(days)} days")
        when = f"{a.get('y', '')} {a.get('at', '')}"
        ds, ts = words.dates(when, self._today()), words.times(when)
        if act == "add":
            day = days[n - 1] if n else ds[0].isoformat() if ds else min(days, key=lambda d: sum(r["day"] == d for r in rows))
            if day not in days:
                raise ValueError(f"{nice(day)} isn't in the trip, which goes from {nice(t['starts'])} to {nice(t['ends'])}")
            m = re.match(r"(.+?) (?:at|in) ([A-Z].+)$", a["x"])
            clash = next((r for r in rows if ts and r["day"] == day and r["at"] == ts[0]), None)
            self.store.add("trip_activities", trip=t["id"], day=day, at=ts[0] if ts else "", what=m.group(1) if m else a["x"], place=m.group(2) if m else "")
            return ok(f"Added {a['x']} on {nice(day)}, day {days.index(day) + 1}{f', at {ts[0]}' if ts else ''}." + (f" You also have {clash['what']} then." if clash else ""))
        hit = next((r for r in rows if a["x"].lower() in f"{r['what']} {r['place']}".lower()), None)
        if hit is None:
            raise ValueError(f"{a['x']} isn't in the itinerary of {t['name']}")
        if act == "remove":
            self.store.drop("trip_activities", hit["id"])
            return ok(f"Took {hit['what']} out of the itinerary.")
        self.store.set("trip_activities", hit["id"], day=days[n - 1], **({"at": ts[0]} if ts else {}))
        return ok(f"Moved {hit['what']} to day {n}, {nice(days[n - 1])}{f', at {ts[0]}' if ts else ''}.")

    def _auto(self, t: dict) -> dict:
        """Fill the free days of a trip with sights, area by area.

        Args:
            t (dict): The trip.

        Returns:
            dict: The plan.
        """
        if not t["starts"]:
            return need(f"From when to when is {t['name']}?", f"move my {t['name']} trip to {{}}")
        days, stops = days_between(t["starts"], t["ends"]), t["stops"]
        if not stops:
            return ok(f"{t['name']} has no stops. Say \"add Hampi to my {t['name']} trip\".")
        plan: dict[str, list[str]] = defaultdict(list)
        for i, d in enumerate(days):
            s = next((s for s in stops if s["arrive"] and s["leave"] and s["arrive"] <= d <= s["leave"]), None) or stops[min(i * len(stops) // len(days), len(stops) - 1)]
            plan[s["place"]].append(d)
        mine = []
        for r in self.store.rows("trip_activities", trip=t["id"]):
            if r["planned_by"] == "hestia":
                self.store.drop("trip_activities", r["id"])
            else:
                mine.append(r)
        missing, total = [], 0
        for place, ds in plan.items():
            sights = self.info.sights(place)
            if not sights:
                missing.append(place)
                continue
            # The first and last day are for travelling, and days you filled yourself stay as they are.
            room = [max(0, (1 if d in (days[0], days[-1]) and len(days) > 2 else 3) - sum(r["day"] == d for r in mine)) for d in ds]
            for d, group in zip(ds, spread(sights, room)):
                for at, s in zip(("10:00", "14:00", "17:00") if len(group) > 1 else ("15:00",), group):
                    self.store.add("trip_activities", trip=t["id"], day=d, at=at, what=s["name"], place=place, lat=s["lat"], lon=s["lon"], planned_by="hestia")
                    total += 1
        out = self._show_days(t, {})
        if total:
            out["response"] = f"I planned {plural(total, 'sight')}, near each other on each day. The times are suggestions; check opening hours. (Sights from Wikivoyage, CC BY-SA.)\n" + out["response"]
        if missing:
            out["response"] += f"\nI found no list of sights for {join(missing)}. Add them yourself: \"add Fort Aguada on day 2 at 10 am\"."
        return out

    def _days(self, t: dict) -> list[tuple[str, list[str]]]:
        """Everything on each day of a trip, in order: bookings and plans.

        Args:
            t (dict): The trip.

        Returns:
            list[tuple[str, list[str]]]: ISO day and its lines.
        """
        lines: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for b in self._bookings(trip=t["id"], status="booked"):
            at, end = b["starts"][11:], b["ends"][11:]
            ref, name = f" (ref {b['ref']})" if b["ref"] else "", b["provider"] or b["kind"]
            if b["kind"] in STAYS:
                lines[b["starts"][:10]].append((at or "14:00", f"{at} Check in: {name}{', ' + b['dest'] if b['dest'] else ''}{ref}".strip()))
                if b["ends"]:
                    lines[b["ends"][:10]].append((end or "10:59", f"{end} Check out: {name}".strip()))
                continue
            way = f": {b['origin']} to {b['dest']}" if b["origin"] and b["dest"] else f" to {b['dest']}" if b["dest"] else ""
            s = " ".join(x for x in (at, b["kind"].capitalize(), b["provider"], b["number"]) if x) + way
            s += (f", arrives {end}{' the next day' if b['ends'][:10] > b['starts'][:10] else ''}" if end else "") + (f", seat {b['seat']}" if b["seat"] else "") + ref
            lines[b["starts"][:10]].append((at, s))
        for r in self.store.rows("trip_activities", "day, at", trip=t["id"]):
            lines[r["day"]].append((r["at"] or "12:30", f"{r['at']} {r['what']}".strip() + (f", {r['place']}" if r["place"] else "")))
        days = sorted(set(lines) | set(days_between(t["starts"], t["ends"]) if t["starts"] else []))
        return [(d, [x for _, x in sorted(lines.get(d, []))]) for d in days]

    def _show_days(self, t: dict, a: dict) -> dict:
        """The plan of a trip, or of one day.

        Args:
            t (dict): The trip.
            a (dict): ``day`` or ``y`` for one day.

        Returns:
            dict: The plan.
        """
        days = self._days(t)
        ds, inside = words.dates(a.get("y") or "", self._today()), days_between(t["starts"], t["ends"]) if t["starts"] else []
        want = ds[0].isoformat() if ds else inside[int(a["day"]) - 1] if a.get("day") and 0 < int(a["day"]) <= len(inside) else ""
        if want:
            days = [d for d in days if d[0] == want]
        mates = self.store.travellers(t["id"])
        head = t["name"] + (f", {nice(t['starts'])} to {nice(t['ends'])}" if t["starts"] else "") + (f", with {join(mates)}" if mates else "")
        return ok(f"{head}:\n" + ("\n".join(f"{nice(d)}\n" + ("\n".join(f"- {x}" for x in xs) or "- nothing planned") for d, xs in days) or "No days yet."), trip=t["id"], days=dict(days))

    def _export(self, t: dict) -> dict:
        """Save a trip as a page and a calendar file that work without internet.

        Args:
            t (dict): The trip.

        Returns:
            dict: Where the files are.
        """
        folder = Path(self.config.get("data_dir", "data/charon")) / "exports"
        folder.mkdir(parents=True, exist_ok=True)
        base = folder / (re.sub(r"[^a-z0-9]+", "-", t["name"].lower()).strip("-") or f"trip-{t['id']}")
        e, days, mates = html.escape, self._days(t), self.store.travellers(t["id"])

        def items(xs: list[str]) -> str:
            """A list as HTML.

            Args:
                xs (list[str]): The lines.

            Returns:
                str: The markup.
            """
            return "<ul>" + ("".join(f"<li>{e(x)}</li>" for x in xs) or "<li>nothing planned</li>") + "</ul>"
        contacts = [f"{p['name']}: {p['emergency']}" for p in self.store.companions() if p["emergency"] and p["name"] in mates]
        page = (f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>{e(t['name'])}</title>"
                "<style>body{font:16px/1.5 system-ui,sans-serif;max-width:42rem;margin:2rem auto;padding:0 1rem;color:#1d2433;background:#fff}h1{font-size:1.6rem;margin:0}"
                "h2{font-size:1.05rem;margin:1.6rem 0 .3rem;border-bottom:1px solid #d8dee9}ul{margin:0;padding-left:1.2rem}p{color:#5a6478;margin:.2rem 0}</style></head><body>"
                f"<h1>{e(t['name'])}</h1><p>{e(nice(t['starts'], True))} to {e(nice(t['ends'], True))}. Saved {self._clock():%d %b %Y, %H:%M}.</p>"
                + "".join(f"<h2>{e(nice(d))}</h2>{items(xs)}" for d, xs in days) + (f"<h2>Emergency contacts</h2>{items(contacts)}" if contacts else "") + "</body></html>")
        base.with_suffix(".html").write_text(page, encoding="utf-8")
        ics = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Hestia//Charon//EN"]
        for d, xs in days:
            for k, x in enumerate(xs):
                m, day = re.match(r"(\d{2}):(\d{2}) (.+)", x, re.S), d.replace("-", "")
                text = (m.group(3) if m else x).replace("\\", "\\\\").replace(",", "\\,").replace(";", "\\;").replace("\n", "\\n")
                ics += ["BEGIN:VEVENT", f"UID:charon-{t['id']}-{day}-{k}@hestia", f"DTSTAMP:{self._clock():%Y%m%dT%H%M%S}Z",
                        f"DTSTART:{day}T{m.group(1)}{m.group(2)}00" if m else f"DTSTART;VALUE=DATE:{day}", f"SUMMARY:{text}", "END:VEVENT"]
        base.with_suffix(".ics").write_text("\r\n".join([*ics, "END:VCALENDAR", ""]), encoding="utf-8", newline="")
        return ok(f"Saved for offline use and for sharing:\n- {base.with_suffix('.html').resolve()} (open it in any browser, or send it to your companions)\n"
                  f"- {base.with_suffix('.ics').resolve()} (import it into a calendar)\nBoth contain your booking references.", files=[str(base.with_suffix(".html")), str(base.with_suffix(".ics"))])

    # ------------------------------------------------------------------ about a place
    def _do_destination(self, req: Request) -> dict:
        """Answer about a place, from public sources.

        Args:
            req (Request): The request.

        Returns:
            dict: The answer.
        """
        a, act = req.args, req.action
        if act == "season":
            return self._season(a)
        if act == "weather":
            return self._weather(a)
        x = words._place(a.get("x") or a.get("stop") or "")
        if act == "watch":
            country, watched = self._country(x), [w for w in self.store.preference("watch_advice").split("|") if w]
            if a.get("stop"):
                self.store.preference("watch_advice", "|".join(w for w in watched if w != country))
                return ok(f"I stopped watching the travel advice for {country}.")
            self.info.advice(country)
            self.store.preference("watch_advice", "|".join(dict.fromkeys([*watched, country])))
            return ok(f"I'll check the UK government's travel advice for {country} every day and tell you when it changes. For your upcoming trips abroad I do that by myself.")
        if act == "safety":
            return self._safety(x)
        if act == "access":
            rows, g = self.info.nearby(self._place(x), "accessible"), self.info.section([x], ("disabled travellers", "disabled travelers", "accessibility"))
            return ok((f"Places in {x} marked as wheelchair accessible: {', '.join(r['name'] for r in rows[:12])}{f' and {len(rows) - 12} more' if len(rows) > 12 else ''} (OpenStreetMap)." if rows
                       else f"OpenStreetMap marks no sight or hotel in {x} as wheelchair accessible, which may only mean that nobody recorded it.")
                      + (f"\n{short(g[1], 400)} (Wikivoyage)" if g else "") + "\nCall ahead to be sure.", places=[r["name"] for r in rows])
        if act in ("customs", "transport"):
            country = self._quiet_country(x)
            got = self.info.section([x, country], ("respect", "stay safe") if act == "customs" else ("get around",))
            s = f"{got[0]}: {short(got[1], 900)}\n(Wikivoyage, CC BY-SA)" if got else ""
            if act == "customs" and country:
                law = " ".join(((self._quiet_advice(country) or {}).get("parts") or {}).values())
                m = re.search(r"<h2[^>]*>\s*Laws and cultural differences\s*</h2>(.*?)(?=<h2|$)", law, re.S | re.I)
                heads = [plain(h).lower() for h in re.findall(r"<h3[^>]*>(.*?)</h3>", m.group(1))][:8] if m else []
                if heads:
                    s += f"\nLocal laws to know about: {join(heads)}. Details: {(self._quiet_advice(country) or {}).get('url')}/safety-and-security"
            return ok(s.strip() or f"I found nothing about that for {x}.")
        guide = self.info.guide(x)
        if not guide:
            return ok(f"Wikivoyage has no page on {x}. Check the spelling, or ask about a larger town nearby.")
        sights = self.info.sights(x)
        see = "\nWorth seeing:\n" + "\n".join(f"- {s['name']}" + (f": {s['about']}" if s["about"] else "") for s in sights[:8]) if sights else ""
        return ok(f"{x}: {short(plain(guide['']), 500)}{see}\n(Wikivoyage, CC BY-SA)\nSay \"when is the best time to visit {x}\" or \"plan a trip to {x}\".", sights=[s["name"] for s in sights])

    def _safety(self, x: str) -> dict:
        """What the UK government says about safety in a country.

        Args:
            x (str): The country or a place in it.

        Returns:
            dict: The advice.
        """
        country = self._country(x)
        d = self.info.advice(country)
        if not d or not d["parts"]:
            return ok(f"The UK government has no travel advice page for {country}.")
        body = next((v for k, v in d["parts"].items() if "safety" in k.lower()), "") or next(iter(d["parts"].values()))
        heads = [plain(h).lower() for h in re.findall(r"<h[23][^>]*>(.*?)</h[23]>", body)][:9]
        s = f"{country}, from the UK government's travel advice" + (f" of {nice(d['updated'], True)}" if d["updated"] else "") + ": "
        s += f"it warns: {join([w.replace('_', ' ') for w in d['alert']])}." if d["alert"] else "it doesn't warn against travelling there."
        s += (f" Last change: {short(d['change'], 300)}" if d["change"] else "") + (f"\nIt covers {join(heads)}." if heads else "")
        return ok(s + f"\nRead it in full: {d['url']}/safety-and-security. India's own notices are on mea.gov.in.", alert=d["alert"], updated=d["updated"])

    def _season(self, a: dict) -> dict:
        """The best months for a place, or good places for a month.

        Args:
            a (dict): ``x`` for a place, or ``month``.

        Returns:
            dict: The answer.

        Raises:
            ValueError: If the month doesn't exist.
        """
        if a.get("month"):
            m = words._MONTHS.get(a["month"].lower())
            if not m:
                raise ValueError(f"{a['month']} isn't a month")
            rows = []
            for n in dict.fromkeys([s["place"] for t in self._trips() for s in t["stops"]] + list(self.config.get("ideas") or IDEAS)):
                p = self.info.place(n)
                c = self.info.climate(p).get(str(m)) if p else None
                if c:
                    rows.append((self.info.comfort(c), n, c))
            rows.sort(key=lambda r: -r[0])
            return ok(f"For {MONTHS[m - 1]}, by the weather of the last three years:\n" + "\n".join(f"- {n}: {c['high']:.0f}° by day, {c['low']:.0f}° at night, {c['wet']} rainy days" for _, n, c in rows[:5])
                      + "\n(Open-Meteo. I compared your own places and a short list; set charon.ideas to change it.)", best=[n for _, n, _ in rows[:5]])
        p = self._place(words._place(a["x"]))
        c = self.info.climate(p)
        rank = sorted((m for m in range(1, 13) if str(m) in c), key=lambda m: -self.info.comfort(c[str(m)]))
        best = sorted(rank[:4])
        line = lambda m: f"{MONTHS[m - 1]}: {c[str(m)]['high']:.0f}° by day, {c[str(m)]['low']:.0f}° at night, {c[str(m)]['wet']} rainy days"          # noqa: E731
        return ok(f"The most pleasant months in {p['name']}, {p['country']} are {join([MONTHS[m - 1] for m in best])}.\n" + "\n".join(f"- {line(m)}" for m in best)
                  + f"\nThe least pleasant is {line(rank[-1])}.\n(Average of the last three years, Open-Meteo. Crowds, prices and festivals aren't in this.)", best=[MONTHS[m - 1] for m in best])

    def _weather(self, a: dict) -> dict:
        """The weather on a trip or in a month: a forecast when near, else what is usual.

        Args:
            a (dict): ``x`` and ``month``, or ``trip``.

        Returns:
            dict: The weather, and what to pack.

        Raises:
            ValueError: If the trip has no dates.
        """
        if a.get("month") and a.get("x"):
            p, m = self._place(a["x"]), words._MONTHS[a["month"].lower()]
            c = self.info.climate(p)[str(m)]
            return ok(f"{p['name']} in {MONTHS[m - 1]}: usually {c['high']:.0f}° by day and {c['low']:.0f}° at night, {c['wet']} rainy days and {c['rain']} mm of rain (average of the last three years, Open-Meteo).", climate=c)
        t = self._trip(a.get("trip", "") or a.get("trip3", ""))
        if not t["starts"]:
            raise ValueError(f"{t['name']} has no dates yet")
        days, out, highs, lows, wet = days_between(t["starts"], t["ends"]), [], [], [], False
        for s in t["stops"]:
            p = self._place(s["place"])
            fc = self.info.forecast(p) if (date.fromisoformat(t["starts"]) - self._today()).days < 15 else {}
            near = [d for d in days if d in fc and fc[d]["high"] is not None]
            if near:
                out.append(f"{s['place']}, forecast:\n" + "\n".join(f"- {nice(d)}: {fc[d]['low']:.0f}° to {fc[d]['high']:.0f}°" + (f", {fc[d]['chance']}% chance of rain" if (fc[d]["chance"] or 0) >= 20 else ", dry") for d in near))
                highs += [fc[d]["high"] for d in near]
                lows += [fc[d]["low"] for d in near]
                wet |= any((fc[d]["chance"] or 0) >= 40 for d in near)
            else:
                m = int(t["starts"][5:7])
                c = self.info.climate(p)[str(m)]
                out.append(f"{s['place']}: usually {c['high']:.0f}° by day and {c['low']:.0f}° at night in {MONTHS[m - 1]}, with {c['wet']} rainy days. A forecast comes two weeks before you go.")
                highs.append(c["high"])
                lows.append(c["low"])
                wet |= c["wet"] >= 6
        pack = ["sunscreen and a hat"] if highs and max(highs) >= 28 else []
        cold = min(lows, default=20)
        pack += ["a warm jacket, gloves and a cap"] if cold < 5 else ["a warm jacket"] if cold < 13 else ["something with long sleeves"] if cold < 19 else []
        pack += ["a rain jacket or umbrella"] if wet else []
        return ok("\n".join(out) + (f"\nPack {join(pack)}." if pack else "") + "\n(Open-Meteo)", pack=pack)

    # ------------------------------------------------------------------ people
    def _join(self, t: dict, names: list[str]) -> dict:
        """Add people to a trip.

        Args:
            t (dict): The trip.
            names (list[str]): The people.

        Returns:
            dict: The reply.
        """
        for n in names:
            self.store.add_traveller(t["id"], n)
        self.store.set("trips", t["id"], people=max(t["people"], len(self.store.travellers(t["id"])) + 1))
        return ok(f"{join(names)} {'is' if len(names) == 1 else 'are'} coming on {t['name']}. To share the plan, say \"export the {t['name']} itinerary\" and send them the file.")

    def _do_companion(self, req: Request) -> dict:
        """Look after the people you travel with.

        Args:
            req (Request): The request.

        Returns:
            dict: The reply.
        """
        a, act = req.args, req.action
        if act == "profile":
            k = (a.get("k") or "").lower()
            field, label = ("emergency", "emergency contact") if "emergency" in k else ("relation", "relation") if "relation" in k else ("diet", "diet") if "diet" in k else ("needs", "needs")
            self.store.companion(a["x"], **{field: a["v"]})
            return ok(f"Noted for {a['x']}: {label}, {a['v']}.")
        if act == "contacts":
            who = [a["x"]] if a.get("x") else self.store.travellers(self._trip(a["trip"])["id"]) if a.get("trip") else None
            rows = [p for p in self.store.companions() if p["emergency"] and (who is None or p["name"] in who)]
            return ok("\n".join(f"- {p['name']}: {p['emergency']}" for p in rows) or "I have no emergency contacts. Say \"Riya's emergency contact is Anil, 98400 12345\".")
        if act == "list":
            if a.get("trip") or re.search(r"\btrip\b|^who", req.said, re.I):
                t = self._trip(a.get("trip", ""))
                names = self.store.travellers(t["id"])
                return ok(f"{join(['You', *names])} are going on {t['name']}.", people=names)
            docs, out = self.store.rows("travel_documents"), []
            for p in self.store.companions():
                have = [d["kind"] for d in docs if d["owner"] == p["name"]]
                out.append(f"- {p['name']}" + "".join(f", {k} {p[k]}" for k in ("relation", "diet", "needs") if p[k]) + (", emergency contact saved" if p["emergency"] else "") + (f", {join(have)} saved" if have else ""))
            return ok("\n".join(out) or "I know no travel companions yet. Say \"add Riya to my Goa trip\".")
        t = self._trip(a.get("trip", ""))
        if act == "leave":
            left = [n for n in self.store.travellers(t["id"]) if n != a["x"]]
            self.store.drop("trip_people", t["id"], "trip")
            for n in left:
                self.store.add_traveller(t["id"], n)
            self.store.set("trips", t["id"], people=len(left) + 1)
            return ok(f"{a['x']} is off {t['name']}. Change shared bookings with the company if needed.")
        return self._join(t, [n.strip() for n in re.split(r",\s*(?:and )?| and ", a["x"]) if n.strip()])

    def _visa_line(self, country: str) -> str:
        """The visa rule for a country; ``papers.py`` has the real one.

        Args:
            country (str): The name of the country.

        Returns:
            str: The sentence.
        """
        raise NotImplementedError

    def _paper_problems(self, t: dict) -> list[str]:
        """Papers that won't do for a trip; ``papers.py`` has the real one.

        Args:
            t (dict): The trip.

        Returns:
            list[str]: One warning per problem.
        """
        raise NotImplementedError
