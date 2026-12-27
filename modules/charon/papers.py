"""
modules/charon/papers.py

Passports, visas and other papers; what a trip costs and who owes whom; loyalty points and preferences; and figures
about past trips.
"""
from __future__ import annotations

import re
import statistics
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

from core.crypto_store import is_enabled
from modules.charon import words
from modules.charon.base import COUNTRY, Shared, join, need, ok
from modules.charon.info import LookupFailed, days_between, km, plain
from modules.charon.route import Request
from modules.charon.words import MOVES, STAYS, nice

_CATS = {"transport": "transport", "travel": "transport", "stay": "stay", "hotel": "stay", "accommodation": "stay", "food": "food", "activity": "activities", "activities": "activities", "shopping": "shopping", "other": "other"}
_GUESS = {"food": r"dinner|lunch|breakfast|food|snacks?|coffee|tea|restaurant|drinks?|meals?|cafe|groceries|water|beer",
          "transport": r"cabs?|taxi|auto|bus|train|flight|scooter|bike|fuel|petrol|parking|toll|ferry|metro|uber|ola|car",
          "stay": r"hotel|hostel|room|resort|stay|airbnb|homestay", "activities": r"tours?|tickets?|museum|entry|guide|div(?:e|ing)|scuba|safari|show|massage|park|trek",
          "shopping": r"souvenirs?|gifts?|shopping|clothes|shirt|bag"}
# Rough prices in rupees, only for an estimate before anything is booked. Change them under charon.rates.
RATES = {"flight_base": 2500, "flight_km": 3.2, "train_km": 1.4, "hotel_night": 3000, "food_day": 1000, "activities_day": 700, "abroad": 2.2}
_VISA_TEXT = {"visa free": "you need no visa", "visa on arrival": "you get a visa on arrival", "eta": "you need an electronic travel authorisation (ETA) before you leave", "e-visa": "you need an e-visa, applied for online before you leave",
              "visa required": "you need a visa before you leave", "no admission": "entry isn't permitted on this passport"}
_PREFS = {"seat": "seat", "airline": "airline", "mode": "way to travel", "stay": "kind of place to stay", "cabin": "cabin", "accessibility": "accessibility needs", "meal": "meals"}


def _whose(owner: str) -> str:
    """The owner of a document as the start of a sentence.

    Args:
        owner (str): ``me`` or a name.

    Returns:
        str: Such as ``Your`` or ``Riya's``.
    """
    return "Your" if owner == "me" else f"{owner}'s"


class Papers(Shared):
    """Documents, money, loyalty, preferences and statistics."""

    # ------------------------------------------------------------------ visas
    @property
    def _passport(self) -> str:
        """The country of your passport.

        Returns:
            str: Its two-letter code.
        """
        return str(self.config.get("passport_country", "IN")).upper()

    def _visa_line(self, country: str) -> str:
        """The visa rule for a country in one sentence.

        Args:
            country (str): The name of the country.

        Returns:
            str: The sentence, or empty when unknown.
        """
        try:
            p = self.info.place(country)
            got = self.info.visa(self._passport, p["code"]) if p and p["code"] else None
        except LookupFailed:
            return ""
        if not got:
            return ""
        rule, day = got
        text = f"you need no visa for up to {rule} days" if rule.isdigit() else _VISA_TEXT.get(rule, rule)
        return f"{country}: {text}, as a tourist with a passport from {self._passport} (Passport Index data, fetched {day}). Check with the embassy before you book; rules change."

    def _land(self, name: str) -> str:
        """A country's name from words like "UK" or "tourist Schengen", without the internet.

        Args:
            name (str): The words.

        Returns:
            str: The name.
        """
        n = " ".join(re.sub(r"\b(?:tourist|business|student|visitor|transit|the|a|an)\b", " ", name, flags=re.I).split())
        return COUNTRY.get(n.lower(), n if n != n.lower() else n.title())

    def _do_visa(self, req: Request) -> dict:
        """Answer about visas and follow applications.

        Args:
            req (Request): The request.

        Returns:
            dict: The reply.
        """
        a, act, today = req.args, req.action, self._today()
        if act == "need":
            return self._visa_need(a)
        rows = self.store.rows("travel_documents", owner="me", kind="visa")
        if act == "status":
            want = self._land(a["x"]).lower() if a.get("x") else ""
            rows = [r for r in rows if not want or r["country"].lower() == want]
            return ok("\n".join(f"- {r['country']}: {r['status'] or 'held'}" + (f" since {nice(r['log'][-1][:10])}" if r["log"] else "") + (f", valid until {nice(r['expires'], True)}" if r["expires"] else "") for r in rows)
                      or "I'm not following any visa application.", visas={r["country"]: r["status"] for r in rows})
        country = self._land(a["x"])
        old = next((r for r in rows if r["country"].lower() == country.lower() and r["status"] != "rejected"), None)
        if act == "apply":
            if old:
                return ok(f"I'm already following your visa for {country}: {old['status'] or 'held'}.")
            ds = words.dates(a.get("y") or "", today)
            day = ds[0] if ds and ds[0] <= today else today
            self.store.add("travel_documents", kind="visa", country=country, status="applied", log=[f"{day.isoformat()} applied"])
            return ok(f"I'm following your visa for {country}, applied on {nice(day.isoformat())}. Tell me when it moves, such as \"my {country} visa was approved\".")
        s = a["s"].lower()
        status = {"granted": "approved", "issued": "approved", "refused": "rejected", "denied": "rejected"}.get(s, s)
        exp = words.dates(req.said, today) if status == "approved" else []
        fields = {"status": status, "log": [*(old["log"] if old else []), f"{today.isoformat()} {status}"], **({"expires": exp[-1].isoformat()} if exp else {})}
        if old:
            self.store.set("travel_documents", old["id"], **fields)
        else:
            self.store.add("travel_documents", kind="visa", country=country, **fields)
        return ok(f"Noted: your visa for {country} is {status}." + (f" Until when? Say \"save my visa for {country}, valid until ...\" and I'll watch it." if status == "approved" and not exp else ""))

    def _visa_need(self, a: dict) -> dict:
        """Whether you need a visa.

        Args:
            a (dict): ``x`` for a country, or ``free`` for the list.

        Returns:
            dict: The rule and where it comes from.
        """
        if a.get("free"):
            self.info.visa(self._passport, "FR")
            rows = (self.store.cached(f"visa:{self._passport}") or (0, {}))[1]
            free, arrive = sorted(c for c, r in rows.items() if r.isdigit() or r == "visa free"), sorted(c for c, r in rows.items() if r == "visa on arrival")
            return ok(f"With a passport from {self._passport}, as country codes: {len(free)} without a visa ({', '.join(free)}) and {len(arrive)} with a visa on arrival ({', '.join(arrive)}). "
                      "(Passport Index data. Ask about one country for details, and check with its embassy.)", free=free, on_arrival=arrive)
        country = self._country(a["x"])
        if country == self.home_country:
            return ok(f"You need no visa in {country}." + (" Some areas ask Indians for a permit, such as Arunachal Pradesh, Nagaland, Mizoram and parts of Ladakh; look up the state's rules." if country == "India" else ""))
        s = self._visa_line(country) or f"I have no visa rule for {country}. Ask its embassy."
        pp = next((d for d in self.store.rows("travel_documents", owner="me", kind="passport") if d["expires"]), None)
        s += "\nMany countries also want six months left on the passport and empty pages." + (f" Yours runs out on {nice(pp['expires'], True)}." if pp else " Tell me when yours runs out: \"my passport expires on ...\".")
        d = self._quiet_advice(country) or {}
        entry = next((v for k, v in (d.get("parts") or {}).items() if "entry" in k.lower()), "")
        heads = [plain(h).lower() for h in re.findall(r"<h2[^>]*>(.*?)</h2>", entry) if re.search(r"vaccin|customs|health|goods", h, re.I)][:4]
        if heads:
            s += f"\nThe UK's advice also covers {join(heads)}; those parts mostly apply to everyone: {d['url']}/entry-requirements"
        return ok(s, country=country)

    # ------------------------------------------------------------------ documents
    def _do_document(self, req: Request) -> dict:
        """Keep travel papers and say what is missing.

        Args:
            req (Request): The request.

        Returns:
            dict: The reply.
        """
        a, act, today = req.args, req.action, self._today()
        who = re.sub(r"'s$", "", a.get("who") or "me")
        who = "me" if who.lower() in ("my", "our", "me") else who.capitalize()
        k = (a.get("k") or "").lower()
        kind = {"boarding passes": "boarding pass", "driving license": "driving licence"}.get(k, re.sub(r"(?<!s)s$", "", k))
        if act == "checklist":
            return self._checklist(self._trip(a.get("trip", "")))
        if act == "add":
            return self._add_document(a, who, kind)
        if act == "expiring":
            rows = [d for d in self.store.rows("travel_documents", "expires") if d["expires"]]
            if kind:
                rows = [d for d in rows if d["owner"] == who and d["kind"] == kind]
                if not rows:
                    return ok(f"I don't know when {_whose(who).lower() if who == 'me' else _whose(who)} {kind} runs out. Tell me: \"{'my' if who == 'me' else _whose(who)} {kind} expires on ...\".")
            else:
                rows = [d for d in rows if d["expires"] <= (today + timedelta(days=270)).isoformat()]
            lines = []
            for d in rows:
                left = (date.fromisoformat(d["expires"]) - today).days
                lines.append(f"- {_whose(d['owner'])} {d['kind']}{' for ' + d['country'] if d['country'] else ''}: {nice(d['expires'], True)}, {f'in {left} days' if left >= 0 else 'already run out'}")
            return ok("\n".join(lines) or "None of the documents I know runs out in the next nine months.", documents=[d["id"] for d in rows])
        rows = self.store.rows("travel_documents", "owner, kind")
        if kind and kind != "travel document":
            rows = [d for d in rows if d["kind"] == kind or kind == "permit" and "permit" in d["kind"]]
        if a.get("who") or act == "remove":
            rows = [d for d in rows if d["owner"] == who]
        if a.get("x"):
            t = self._trip(re.sub(r"\s*trip$", "", a["x"]))
            rows = [d for d in rows if d["trip"] == t["id"]]
        if act == "remove":
            for d in rows:
                self.store.drop("travel_documents", d["id"])
            return ok(f"Removed {'your' if who == 'me' else _whose(who)} {kind} from my records." if rows else f"I have no {kind} to remove.")
        # A number is shown short, enough to recognise it, unless you ask for the full one.
        full, lines = bool(re.search(r"\bfull|complete|entire", req.said, re.I)), []
        for d in rows:
            num = d["number"] if full or len(d["number"]) < 6 else "…" + d["number"][-4:]
            lines.append(f"- {_whose(d['owner'])} {d['kind']}{' for ' + d['country'] if d['country'] else ''}" + (f", number {num}" if d["number"] else "") + (f", valid until {nice(d['expires'], True)}" if d["expires"] else "")
                         + (f", {d['status']}" if d["status"] else "") + (f", {d['file']}" if d["file"] else ""))
        return ok("\n".join(lines) or f"I have no {kind or 'travel document'} saved.", documents=[d["id"] for d in rows])

    def _add_document(self, a: dict, who: str, kind: str) -> dict:
        """Save a document, or add to one already saved.

        Args:
            a (dict): What was said.
            who (str): Its owner.
            kind (str): What it is.

        Returns:
            dict: The reply, with anything wrong for the next trip.

        Raises:
            ValueError: If a file you named isn't there.
        """
        x, mine = a.get("x", ""), "my" if who == "me" else _whose(who)
        ds = words.dates(x, self._today())
        m = re.search(r"\"[^\"]+\.\w{2,5}\"|(?:[A-Za-z]:\\|/|~/)[^\n\"]+?\.\w{2,5}\b", x)
        path = str(Path(m.group(0).strip().strip('"')).expanduser()) if m else ""
        if path and not Path(path).exists():
            raise ValueError(f"There is no file {path}")
        rest = x.replace(m.group(0), " ") if m else x
        m = re.search(r"\b(?:number |no\.? )?((?=[A-Z0-9]*\d)[A-Z0-9]{6,15})\b", rest, re.I)
        num = (a.get("num") or (m.group(1) if m else "")).upper()
        m = re.search(r"\b(?:for|from) ([A-Z][\w ]+?)(?=,| expir| valid| until|$)", rest)
        country = self._land(m.group(1)) if m and kind in ("visa", "passport", "permit") else ""
        t = self._trip(a["trip"]) if a.get("trip") else self._maybe_trip() if kind in ("boarding pass", "ticket", "travel insurance") else None
        if not (ds or num or path):
            return need(f"When does {'your' if who == 'me' else mine} {kind} run out? You can also give its number or the file it is in.", f"save {mine} {kind}: {{}}")
        fields = {k: v for k, v in (("number", num), ("expires", ds[-1].isoformat() if ds else ""), ("file", path), ("country", country)) if v}
        many = kind in ("ticket", "boarding pass") or "permit" in kind
        old = None if many else next((d for d in self.store.rows("travel_documents", owner=who, kind=kind) if kind != "visa" or d["country"] == country), None)
        if old:
            self.store.set("travel_documents", old["id"], **fields)
        else:
            self.store.add("travel_documents", owner=who, kind=kind, trip=t["id"] if t else None, **fields)
        s = f"Saved {'your' if who == 'me' else mine} {kind}" + (f", which runs out on {nice(ds[-1].isoformat(), True)}" if ds else "") + (f", for {t['name']}" if t else "") + "."
        if num:
            s += " The number is encrypted." if is_enabled() else " The number is stored unencrypted, because encryption at rest is off (security.encrypt_at_rest)."
        nxt = self._maybe_trip()
        return ok(s + "".join(f"\n{w}" for w in (self._paper_problems(nxt) if nxt else [])))

    def _paper_problems(self, t: dict) -> list[str]:
        """Papers that won't do for a trip.

        Args:
            t (dict): The trip.

        Returns:
            list[str]: One warning per problem.
        """
        if not t["ends"] or t["status"] in ("cancelled", "completed"):
            return []
        out, docs = [], self.store.rows("travel_documents")
        later = (date.fromisoformat(t["ends"]) + timedelta(days=183)).isoformat()
        for who in ["me", *self.store.travellers(t["id"])] if self._abroad(t) else []:
            pp = next((d for d in docs if d["owner"] == who and d["kind"] == "passport" and d["expires"]), None)
            if pp and pp["expires"] <= t["ends"]:
                out.append(f"{_whose(who)} passport runs out on {nice(pp['expires'], True)}, before {t['name']} ends. Renew it now.")
            elif pp and pp["expires"] < later:
                out.append(f"{_whose(who)} passport runs out less than six months after {t['name']}. Many countries refuse that; renew it first.")
        abroad = self._abroad(t)
        out += [f"Your {d['kind']}{' for ' + d['country'] if d['country'] else ''} runs out on {nice(d['expires'], True)}, before {t['name']} ends." for d in docs
                if d["expires"] and d["expires"] < t["ends"] and (d["trip"] == t["id"] and d["kind"] == "travel insurance" or d["kind"] == "visa" and d["owner"] == "me" and d["country"] in abroad)]
        return out

    def _checklist(self, t: dict) -> dict:
        """What a trip still needs.

        Args:
            t (dict): The trip.

        Returns:
            dict: The list.
        """
        docs, abroad = self.store.rows("travel_documents"), self._abroad(t)
        have: list[str] = []
        todo: list[str] = list(self._paper_problems(t))
        for who in ["me", *self.store.travellers(t["id"])] if abroad else []:
            pp = next((d for d in docs if d["owner"] == who and d["kind"] == "passport"), None)
            (have if pp else todo).append(f"passport{'' if who == 'me' else ' of ' + who}" + (f", until {nice(pp['expires'], True)}" if pp and pp["expires"] else ""))
        for c in abroad:
            line, v = self._visa_line(c), next((d for d in docs if d["kind"] == "visa" and d["country"] == c), None)
            if v and v["status"] in ("approved", ""):
                have.append(f"visa for {c}")
            elif line and "you need no visa" in line:
                have.append(f"no visa needed for {c}")
            elif line or v:
                todo.append((line or f"visa for {c}") + (f" Your application is {v['status']}." if v else ""))
        if abroad:
            insured = any(d["kind"] == "travel insurance" and (d["trip"] == t["id"] or t["ends"] and d["expires"] >= t["ends"]) for d in docs)
            (have if insured else todo).append("travel insurance")
        else:
            have.append("no passport needed, only a photo ID")
        books = self._bookings(trip=t["id"], status="booked")
        moves = [b for b in books if b["kind"] in MOVES]
        (have if moves else todo).append(f"transport: {join([self._short(b) for b in moves])}" if moves else "book transport")
        nights = set(days_between(t["starts"], t["ends"])[:-1]) if t["starts"] else set()
        if nights:
            for b in books:
                if b["kind"] in STAYS:
                    nights -= set(days_between(b["starts"], b["ends"])[:-1] if b["ends"] else [b["starts"][:10]])
                elif b["ends"][:10] > b["starts"][:10]:     # a night on the train
                    nights.discard(b["starts"][:10])
            (todo if nights else have).append(f"a place to stay for {len(nights)} night{'s' if len(nights) != 1 else ''}: {join([nice(n) for n in sorted(nights)[:6]])}" if nights else "a place to stay for every night")
        return ok(f"{t['name']}\nStill to do:\n" + ("\n".join(f"- {x}" for x in todo) or "- nothing") + "\nReady:\n" + ("\n".join(f"- {x}" for x in have) or "- nothing yet"), todo=todo, ready=have)

    # ------------------------------------------------------------------ money
    def _spent(self, t: dict) -> tuple[dict[str, float], list[str]]:
        """What a trip cost so far, bookings included, in your own currency.

        Args:
            t (dict): The trip.

        Returns:
            tuple[dict[str, float], list[str]]: Category -> amount, and currencies without a rate.
        """
        out: dict[str, float] = defaultdict(float)
        odd = set()
        rows = []
        for b in self._bookings(trip=t["id"]):
            back = b["refund_amount"] or 0 if b["refund"] == "received" else b["price"] or 0 if b["refund"] == "expected" else 0
            if b["price"] and b["price"] - back > 0:
                rows.append(("stay" if b["kind"] in STAYS else "activities" if b["kind"] == "activity" else "transport", b["price"] - back, b["currency"], None))
        rows += [(x["category"], x["amount"], x["currency"], x["home_amount"]) for x in self.store.rows("trip_expenses", trip=t["id"])]
        for cat, amount, cur, known in rows:
            v = known if known is not None else self._home(amount, cur)
            if v is None:
                odd.add(cur)
            else:
                out[cat] += v
        return dict(out), sorted(odd)

    def _do_trip_money(self, req: Request) -> dict:
        """Set, estimate, record, show or split a trip's money.

        Args:
            req (Request): The request.

        Returns:
            dict: The reply.

        Raises:
            ValueError: If there is no usable amount.
        """
        a, act = req.args, req.action
        if act == "estimate":
            return self._estimate(a)
        t = self._trip(a.get("trip", "") or a.get("trip3", ""))
        if act == "spent":
            return self._spend(t, a)
        if act == "split":
            return self._settle(t)
        if act == "set":
            p = words.money(f"for {a['x']}")
            amount = self._home(*p) if p else None
            if amount is None:
                raise ValueError(f"I can't convert {p[1]} now. Give the amount in {self.currency}" if p else "I didn't find an amount in that")
            cat = _CATS.get(a.get("cat", "").lower(), "total")
            self.store.set("trips", t["id"], budget={**t["budget"], cat: amount})
            return ok(f"The {'budget' if cat == 'total' else cat + ' budget'} for {t['name']} is {self._money(amount)}.")
        spent, odd = self._spent(t)
        total, plan = sum(spent.values()), t["budget"]
        s = f"{t['name']}: {self._money(total)} spent"
        if "total" in plan:
            left = plan["total"] - total
            s += f" of {self._money(plan['total'])}, {self._money(abs(left))} {'left' if left >= 0 else 'over'}"
        s += "."
        for c in sorted(set(spent) | set(plan) - {"total"}, key=lambda c: -spent.get(c, 0)):
            v = spent.get(c, 0)
            s += f"\n- {c.capitalize()}: {self._money(v)}" + (f" of {self._money(plan[c])}" + (f", {self._money(v - plan[c])} over" if v > plan[c] else "") if c in plan else "")
        return ok(s + (f"\nNot counted, because I have no rate: {join(odd)}." if odd else ""), spent=spent, total=total, budget=plan)

    def _spend(self, t: dict, a: dict) -> dict:
        """Record an expense on a trip, and in Pluto when you paid.

        Args:
            t (dict): The trip.
            a (dict): What was said.

        Returns:
            dict: The reply.

        Raises:
            ValueError: If there is no amount.
        """
        p = words.money(f"for {a['x']}")
        if not p:
            raise ValueError("I didn't find an amount in that")
        what = re.sub(r"^(?:the|a|an) ", "", a.get("y") or re.sub(r"[₹$€£]?\s*\d[\d,.]*\s*(?:on|for)?\s*", "", a["x"])).strip() or "something"
        cat = next((c for c, rx in _GUESS.items() if re.search(rf"\b(?:{rx})\b", what, re.I)), "other")
        payer = "me" if (a.get("who") or "i").lower() in ("i", "we") else a["who"].capitalize()
        names, z, shared = self.store.travellers(t["id"]), a.get("z", ""), []
        if re.search(r"\bsplit|shared|everyone|equally", z, re.I):
            said = re.findall(r"\b(?:me|I|[A-Z][a-z]+)\b", re.sub(r"(?i)\b(?:split|shared|equally|between|among|with|everyone|all)\b", " ", z))
            shared = list(dict.fromkeys("me" if n.lower() in ("me", "i") else n for n in said)) or ["me", *names]
            if re.search(r"\bwith\b", z, re.I) and payer not in shared:
                shared = [payer, *shared]
        elif payer != "me":
            shared = ["me", *names] if payer in names else ["me", payer]
        cur, today = p[1] or self.currency, self._today().isoformat()
        value = self._home(p[0], cur)
        self.store.add("trip_expenses", trip=t["id"], day=today, category=cat, amount=p[0], currency=cur, home_amount=value, what=what, paid_by=payer, shared=shared)
        for n in sorted({payer, *shared} - {"me", *names}):
            self.store.add_traveller(t["id"], n)
        s = f"Noted: {'you' if payer == 'me' else payer} paid {self._money(p[0], cur)}" + (f", about {self._money(value)}," if value and cur != self.currency else "") + f" for {what} on {t['name']} ({cat})"
        s += (f", split between {join(['you' if n == 'me' else n for n in shared])}" if shared else "") + "."
        if payer == "me" and value and self.config.get("log_to_pluto", True):
            r = self.actions.request("pluto_log_expense", {"amount": round(value, 2), "category": {"food": "Food", "transport": "Transport", "shopping": "Shopping"}.get(cat, "Travel"), "description": f"{what} ({t['name']} trip)"},
                                     f"log {self._money(value)} for {what}")
            s += " It's in your expenses too." if r and "proposed" not in r else ""
        limit = t["budget"].get("total")
        if limit:
            left = limit - sum(self._spent(t)[0].values())
            s += f" {self._money(left)} of the budget left." if left >= 0 else f" That is {self._money(-left)} over the budget."
        return ok(s)

    def _settle(self, t: dict) -> dict:
        """Work out who owes whom, with few payments.

        Args:
            t (dict): The trip.

        Returns:
            dict: The payments.
        """
        rows = [x for x in self.store.rows("trip_expenses", trip=t["id"]) if x["shared"]]
        net: dict[str, float] = defaultdict(float)
        for x in rows:
            if x["home_amount"] is not None:
                net[x["paid_by"]] += x["home_amount"]
                for who in x["shared"]:
                    net[who] -= x["home_amount"] / len(x["shared"])
        if not rows:
            return ok(f"Nothing on {t['name']} is shared yet. Say \"I paid 3000 for dinner on the {t['name']} trip, split with everyone\".")
        pay = []
        while True:
            top, low = max(net, key=lambda k: net[k]), min(net, key=lambda k: net[k])
            v = min(net[top], -net[low])
            if v < 0.5:
                break
            pay.append((low, top, round(v, 2)))
            net[top] -= v
            net[low] += v
        odd = sum(x["home_amount"] is None for x in rows)
        return ok(("\n".join(f"- {'You pay' if a == 'me' else a + ' pays'} {'you' if b == 'me' else b} {self._money(v)}" for a, b, v in pay) or "Everyone is even.")
                  + (f"\n{odd} expense{'s' if odd > 1 else ''} in a foreign currency couldn't be converted and aren't in this." if odd else ""), payments=pay, shared=len(rows))

    def _estimate(self, a: dict) -> dict:
        """What a trip may cost before anything is booked.

        Args:
            a (dict): ``x`` for a place and ``days``, or ``trip``.

        Returns:
            dict: The estimate and what it assumes.
        """
        if a.get("x"):
            ds = words.dates(a["x"], self._today())
            stops, t = [words._place(re.split(r"\s+(?:from|for|on|in)\s+", a["x"])[0])], None
            days = int(a.get("days") or 0) or ((ds[1] - ds[0]).days + 1 if len(ds) > 1 else 5)
            people, origin = words.people(a["x"]) or 1, ""
        else:
            t = self._trip(a.get("trip", ""))
            days, stops, people, origin = len(days_between(t["starts"], t["ends"])) if t["starts"] else 5, [s["place"] for s in t["stops"]], t["people"], t["origin"]
        origin = origin or self.home_city
        r = {**RATES, **(self.config.get("rates") or {})}
        pts = [self._place(p) for p in ([origin] if origin else []) + stops]
        abroad = any(p["country"] != self.home_country for p in pts)
        k, path = r["abroad"] if abroad else 1.0, [*pts, *(pts[:1] if origin else [])]
        legs = [km((x["lat"], x["lon"]), (y["lat"], y["lon"])) for x, y in zip(path, path[1:])]
        fly = [d > 700 or abroad and d > 300 for d in legs]
        move = sum(r["flight_base"] + d * r["flight_km"] if f else d * 1.25 * r["train_km"] for d, f in zip(legs, fly)) * people
        mine = [o["price"] for o in self.store.rows("trip_options", trip=t["id"]) if o["kind"] in STAYS and o["price"] and o["currency"] == self.currency] if t else []
        past = [b["price"] / max(len(days_between(b["starts"], b["ends"])) - 1, 1) for b in self._bookings() if b["kind"] in STAYS and b["price"] and b["ends"] and b["currency"] == self.currency]
        night, src = (min(mine), "your cheapest saved option") if mine else (statistics.median(past), "what you paid before") if len(past) > 1 else (r["hotel_night"] * k, "a mid-range guess")
        rooms = (people + 1) // 2
        parts = {"transport": move, "stay": night * (days - 1) * rooms, "food": r["food_day"] * k * days * people, "activities": r["activities_day"] * k * days * people}
        way = f"{'flying' if any(fly) else 'going by train'} from {origin}" if origin else "without the way there, because I don't know where you start (charon.home_city)"
        return ok(f"About {self._money(round(sum(parts.values()), -3))} for {join(stops)}, {days} days, {people} {'person' if people == 1 else 'people'}:\n" + "\n".join(f"- {c.capitalize()}: {self._money(round(v, -2))}" for c, v in parts.items())
                  + f"\nThis is a rough sum, not real prices, and can easily be a third off: {way}, {rooms} room{'s' if rooms > 1 else ''} at {self._money(night)} a night ({src}). Change the assumptions under charon.rates.", estimate=parts, total=sum(parts.values()))

    # ------------------------------------------------------------------ points and preferences
    def _account(self, name: str) -> dict:
        """The loyalty account some words mean.

        Args:
            name (str): The words.

        Returns:
            dict: The loyalty account some words mean.

        Raises:
            ValueError: If there is none, or it isn't clear which.
        """
        n = " ".join(re.sub(r"\b(?:my|the|reward|account|card|membership)\b", " ", name.lower()).split())
        rows = self.store.rows("loyalty_accounts")
        hit = [r for r in rows if n in r["programme"].lower() or r["programme"].lower() in n]
        if len(hit) != 1:
            raise ValueError(f"Which one: {join([r['programme'] for r in hit])}" if hit else f"I have no loyalty account called \"{name}\". Say \"add my {name or 'IndiGo BluChip'} membership 123456789\"")
        return hit[0]

    def _do_loyalty(self, req: Request) -> dict:
        """Keep loyalty accounts, points and benefits.

        Args:
            req (Request): The request.

        Returns:
            dict: The reply.

        Raises:
            ValueError: If there aren't enough points, or a benefit isn't known.
        """
        a, act = req.args, req.action
        if act == "add":
            pts, name = float(a.get("pts", "0").replace(",", "")), a["x"]
            kind = ("hotel" if re.search(r"marriott|hilton|taj|ihg|accor|hyatt|lemon|radisson|itc|hotel|bonvoy|neucoins", name, re.I)
                    else "airline" if re.search(r"air|indigo|maharaja|miles|skywards|krisflyer|avios|blu ?chip|flyer|akasa", f"{name} {req.said}", re.I) else "other")
            old = next((r for r in self.store.rows("loyalty_accounts") if r["programme"].lower() == name.lower()), None)
            fields = {k: v for k, v in (("number", a.get("num", "").strip()), ("tier", a.get("tier", "").lower()), ("points", pts)) if v}
            if old:
                self.store.set("loyalty_accounts", old["id"], kind=kind, **fields)
            else:
                self.store.add("loyalty_accounts", programme=name, kind=kind, **fields)
            return ok(f"{'Updated' if old else 'Saved'} your {name} membership" + (f", {fields['tier']}" if "tier" in fields else "") + (f", {pts:,.0f} points" if pts else "") + ".")
        if act == "points":
            r, n = self._account(a.get("x", "")), float(a["n"].replace(",", ""))
            delta = -n if re.search(r"\b(?:redeemed|used|spent)\b", req.said, re.I) else n if re.search(r"\b(?:earned|got|add)\b", req.said, re.I) else n - r["points"]
            if r["points"] + delta < 0:
                raise ValueError(f"{r['programme']} has only {r['points']:,.0f} points")
            exp = words.dates(a.get("exp") or "", self._today())
            self.store.set("loyalty_accounts", r["id"], points=r["points"] + delta, **({"points_expire": exp[0].isoformat()} if exp else {}))
            self.store.add("loyalty_moves", account=r["id"], at=self._clock().timestamp(), points=delta, why=a.get("why") or ("redeemed" if delta < 0 else "earned"))
            return ok(f"{r['programme']}: {r['points'] + delta:,.0f} points" + (f", which run out on {nice(exp[0].isoformat(), True)}" if exp else "") + ".")
        if act == "benefit":
            r = self._account(a["x"])
            have = [dict(x) for x in r["benefits"]]
            if a.get("v2"):
                hit = next((x for x in have if a["v2"].lower() in x["what"].lower()), None)
                if hit is None:
                    raise ValueError(f"{r['programme']} has no benefit \"{a['v2']}\" in my notes")
                hit["used"] += 1
                self.store.set("loyalty_accounts", r["id"], benefits=have)
                return ok(f"Noted: you used {hit['what']} from {r['programme']}, {hit['used']} time{'s' if hit['used'] > 1 else ''} so far.")
            new = [x.strip() for x in re.split(r",\s*(?:and )?| and ", a["v"]) if x.strip()]
            known = {x["what"].lower() for x in have}
            self.store.set("loyalty_accounts", r["id"], benefits=have + [{"what": x, "used": 0} for x in new if x.lower() not in known])
            return ok(f"Noted: {r['programme']} gives you {join(new)}.")
        rows, out = self.store.rows("loyalty_accounts"), []
        if not rows:
            return ok("You have no loyalty accounts saved. Say \"add my IndiGo BluChip membership 123456789\".")
        for r in rows:
            unused = [x["what"] for x in r["benefits"] if not x["used"]]
            out.append(f"- {r['programme']}" + (f", {r['tier']}" if r["tier"] else "") + f": {r['points']:,.0f} points" + (f", number …{r['number'][-4:]}" if len(r["number"]) > 4 else "")
                       + (f", run out on {nice(r['points_expire'], True)}" if r["points_expire"] else "") + (f". Benefits: {join([x['what'] for x in r['benefits']])}" if r["benefits"] else "") + (f". Not used yet: {join(unused)}" if unused else ""))
        if a.get("redeem"):
            out += self._redeem(rows)
        return ok("\n".join(out), points={r["programme"]: r["points"] for r in rows})

    def _redeem(self, rows: list[dict]) -> list[str]:
        """Where points could be used.

        Args:
            rows (list[dict]): The accounts.

        Returns:
            list[str]: The ideas.
        """
        soon = (self._today() + timedelta(days=180)).isoformat()
        tips = [f"{r['programme']} points run out on {nice(r['points_expire'], True)}: use them first." for r in rows if r["points"] and r["points_expire"] and r["points_expire"] < soon]
        for t in self._trips():
            if t["status"] in ("planned", "booked"):
                kinds = {b["kind"] for b in self._bookings(trip=t["id"], status="booked")}
                tips += [f"{t['name']} has no {'flight' if r['kind'] == 'airline' else 'hotel'} yet: look for a {'reward seat' if r['kind'] == 'airline' else 'free night'} with {r['programme']}."
                         for r in rows if r["points"] and (r["kind"] == "airline" and "flight" not in kinds or r["kind"] == "hotel" and not kinds & set(STAYS))]
        return tips[:5] or ["I see no upcoming trip where they fit. I can't see award prices; the programme's own site has them."]

    def _do_travel_prefs(self, req: Request) -> dict:
        """Keep how you like to travel.

        Args:
            req (Request): The request.

        Returns:
            dict: The reply.
        """
        a = req.args
        if req.action == "show":
            p = {k: v for k, v in self.store.preferences().items() if k in _PREFS}
            seen: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
            for b in self._bookings():
                if b["status"] == "booked" and b["provider"]:
                    seen["stay" if b["kind"] in STAYS else b["kind"]][b["provider"]] += 1
            habit = [f"{max(v, key=lambda k: v[k])} ({max(v.values())} times)" for v in seen.values() if max(v.values()) > 1]
            return ok(("\n".join(f"- {_PREFS[k].capitalize()}: {v}" for k, v in p.items()) or "You haven't told me any. Say \"I prefer a window seat\" or \"my preferred airline is IndiGo\".")
                      + (f"\nYou most often book {join(habit)}." if habit else ""), preferences=p)
        key = next((x for x in ("seat", "airline", "mode", "stay", "cabin") if a.get(x)), "")
        value = a[key] if key else a.get("v", "")
        if not key:
            k = (a.get("k") or "").lower()
            key = next((v for w, v in (("airline", "airline"), ("hotel", "stay"), ("accom", "stay"), ("cabin", "cabin"), ("class", "cabin"), ("seat", "seat"), ("transport", "mode"), ("access", "accessibility")) if w in k), "meal")
        self.store.preference(key, value)
        return ok(f"Noted: {_PREFS[key]}, {value}. I'll bring it up when you look for something.")

    # ------------------------------------------------------------------ looking back
    def _do_travel_stats(self, req: Request) -> dict:
        """Figures about all your trips.

        Args:
            req (Request): The request.

        Returns:
            dict: The figures.
        """
        rows = self._trips()
        done = [t for t in rows if t["status"] in ("completed", "ongoing")]
        if not done:
            return ok("You have no completed trips yet. You can add old ones: \"plan a trip to Hampi from 2026-10-02 to 2026-10-05\".")
        places: dict[str, int] = defaultdict(int)
        years: dict[str, int] = defaultdict(int)
        kinds: dict[str, int] = defaultdict(int)
        for t in done:
            years[t["starts"][:4]] += 1
            for s in t["stops"]:
                places[s["place"]] += 1
        for b in self._bookings(status="booked"):
            if b["kind"] in MOVES and b["starts"][:10] <= self._today().isoformat():
                kinds[b["kind"]] += 1
        lands = sorted({s["country"] for t in done for s in t["stops"] if s["country"]})
        paid = [v for t in done if (v := sum(self._spent(t)[0].values()))]
        days = sum(len(days_between(t["starts"], t["ends"])) for t in done)
        span = max((self._today() - date.fromisoformat(done[0]["starts"])).days / 365, 1)
        ben = [x["used"] for r in self.store.rows("loyalty_accounts") for x in r["benefits"]]
        s = [f"{len(done)} trip{'s' if len(done) != 1 else ''}, {days} days away, {len(done) / span:.1f} trips a year.", "By year: " + ", ".join(f"{y} {n}" for y, n in sorted(years.items())) + ".",
             "Places: " + ", ".join(p + (f" ({n} times)" if n > 1 else "") for p, n in sorted(places.items(), key=lambda x: -x[1])[:15]) + ".", f"Countries: {', '.join(lands)}." if lands else "",
             f"Abroad: {sum(bool(self._abroad(t)) for t in done)}, business: {sum(t['purpose'] == 'business' for t in done)}.",
             "Journeys: " + ", ".join(f"{n} by {k}" for k, n in sorted(kinds.items(), key=lambda x: -x[1])) + "." if kinds else "",
             f"Spent {self._money(sum(paid))} in all, {self._money(sum(paid) / len(paid))} for an average trip." if paid else "I know no costs yet.",
             f"Loyalty benefits used: {sum(u > 0 for u in ben)} of {len(ben)}." if ben else ""]
        return ok("\n".join(x for x in s if x), trips=len(done), days=days, places=dict(places), countries=lands, spent=sum(paid))
