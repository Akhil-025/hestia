"""
modules/dionysus/party_skills.py

The party planner: when, who, how much of everything, what is left to do, the invitation, and who owes whom afterwards.
"""
from __future__ import annotations

import html
import math
import random
import re
from datetime import date, datetime, timedelta
from typing import Any, Optional

from core.book import book
from core.dates import future_day
from core.local_files import new
from core.skills import Skills, listed, plural
from modules.dionysus import bank
from modules.dionysus.play_skills import names

SKILLS = Skills("dionysus")
_RND = random.SystemRandom()
_NAME = r"[A-Z][\w'-]*(?: [A-Z][\w'-]*)?"
#: days before | what
_TASKS = ((21, "fix the guest list and the place"), (18, "send the invitations"), (14, "choose the theme and the food"), (10, "order or book what needs time: cake, catering, speaker"), (7, "ask who hasn't answered, and about allergies"), (5, "tell the neighbours"), (4, "make the playlist and pick the games"), (3, "buy drinks and everything that keeps"), (2, "decorations, plates, cups, bin bags"), (1, "buy the fresh things, cook ahead, freeze ice"), (1, "charge the speaker and the phones"), (0, "chill the drinks, clear the room, lay out first aid and water"), (-1, "pack leftovers, thank everybody, settle the costs"))


def _party(must: bool = True) -> Optional[dict]:
    """The party being planned: the next one, or the last if none is ahead.

    Args:
        must (bool): Whether to complain when there is none. Defaults to ``True``.

    Returns:
        Optional[dict]: Its record.

    Raises:
        ValueError: When there is none.
    """
    rows = book("dionysus").all("party")
    today = date.today().isoformat()
    ahead = sorted((r for r in rows if not r["day"] or r["day"] >= today), key=lambda r: (r["day"] or "9999", -r["id"]))
    if ahead:
        return ahead[0]
    if rows:
        return max(rows, key=lambda r: r["day"])
    if must:
        raise ValueError("No party is planned. Say \"plan a birthday party on 10 January for 20 people with 8000 rupees\"")
    return None


def _day(text: str) -> Optional[date]:
    """The day a sentence names.

    Args:
        text (str): The sentence.

    Returns:
        Optional[date]: The day a sentence names.
    """
    t = date.today()
    if re.search(r"\btonight\b|\btoday\b", text, re.I):
        return t
    if re.search(r"\btomorrow\b", text, re.I):
        return t + timedelta(days=1)
    if re.search(r"new year'?s eve", text, re.I):
        return date(t.year, 12, 31)
    return future_day(re.sub(r"(?:₹|\brs\.?|\bbudget(?: of)?|\bunder|\bwithin|\bwith) ?(?:₹|rs\.? ?)?\d[\d,]*k?\b|\b\d[\d,]* ?(?:rupees|rs|people|guests|friends|persons|kids)\b", " ", text, flags=re.I))      # money isn't a year


def _clock(text: str) -> str:
    """The time a sentence names.

    Args:
        text (str): The sentence.

    Returns:
        str: ``HH:MM``, or "".
    """
    m = re.search(r"\b(?:at|from) (\d{1,2})(?:[:.](\d\d))? ?(am|pm)?\b", text, re.I)
    if not m or int(m[1]) > 23 or int(m[2] or 0) > 59:
        return ""
    h = int(m[1]) % 12 + 12 if (m[3] or "").lower() == "pm" else int(m[1]) % 12 if m[3] else int(m[1]) + (12 if 1 <= int(m[1]) <= 11 else 0)
    return f"{h:02d}:{int(m[2] or 0):02d}"


def nice(day: str) -> str:
    """A day in words.

    Args:
        day (str): ISO.

    Returns:
        str: Such as "Sunday, 10 January".
    """
    if not day:
        return "a day still open"
    d = date.fromisoformat(day)
    return f"{d:%A}, {d.day} {d:%B}" + (f" {d.year}" if d.year != date.today().year else "")


def _guests(p: dict) -> list[dict]:
    """The guests of a party.

    Args:
        p (dict): The party.

    Returns:
        list[dict]: Their records.
    """
    return book("dionysus").all("guest", party=p["id"])


def _heads(p: dict) -> int:
    """For how many to plan.

    Args:
        p (dict): The party.

    Returns:
        int: The number you gave, or the guests who haven't said no, and you.
    """
    n = sum(1 for g in _guests(p) if g["answer"] != "no")
    return max(int(p.get("people") or 0), n + 1 if n else 0) or 10


@SKILLS.add("dionysus_party_plan", r"(?:help me )?(?:plan|organi[sz]e|throw|host|arrange) (?:a |an |my |our |the )?(?P<n>(?:[\w'’-]+ ){0,4}?(?:party|get[- ]together|house ?warming|baby shower|sangeet|farewell))(?P<rest>(?: (?:on|for|with|at|in|this|next|tomorrow|tonight|under|within)\b.*)?)", r"(?:change|move|set|update) the party (?:to|for) (?P<new>.+)")
def party_plan(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Begin to plan a party, or change its day, size or budget.

    Say, for example: "plan a birthday party on 10 January for 20 people".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``n`` what kind, ``rest`` the details; ``new`` for a change.

    Returns:
        tuple[str, dict]: The plan and what comes next.

    Raises:
        ValueError: When a change says nothing I understand.
    """
    b = book("dionysus")
    said = m.get("new") or m.get("rest") or ("" if m.get("n") else text)
    day, at = _day(said), _clock(said)
    who = re.search(r"\b(\d{1,3}) (?:people|guests|friends|persons|kids|children|of us|adults)", said, re.I) or re.search(r"\bfor (\d{1,3})\b(?! ?(?:rupees|rs|₹|hours?|am|pm|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec))", said, re.I)
    money = re.search(r"(?:budget(?: of)?|under|within|with|₹|rs\.?|to) ?(?:₹|rs\.? ?)?(\d[\d,]{2,8})(k)?\b(?! (?:people|guests|friends))|\b(\d[\d,]{2,8}) ?(?:rupees|rs)\b|\b(\d{1,3})k\b", said, re.I)
    budget = 0
    if money:
        budget = int(money[4]) * 1000 if money[4] else int((money[1] or money[3]).replace(",", "")) * (1000 if money[2] else 1)
        if re.search(rf"\b{re.escape((money[1] or money[3] or money[4]))} (?:january|february|march|april|may|june|july|august|september|october|november|december)", said, re.I) or 2000 <= budget <= 2099 and re.search(r"(?:january|february|march|april|may|june|july|august|september|october|november|december) " + str(budget), said, re.I):
            budget = 0
    new_ = {k: v for k, v in (("day", day.isoformat() if day else ""), ("at", at), ("people", int(who[1]) if who else 0), ("budget", budget)) if v}
    if m.get("new"):
        p = _party()
        if not new_ or p is None:
            raise ValueError("Change it to what? Such as \"move the party to 17 January\" or \"set the party for 25 people\"")
        b.change(p["id"], **new_)
        return "Changed. " + party_show(di, "", {})[0], {"party": p["id"]}
    title = re.sub(r"\s+", " ", m.get("n") or "party").strip()
    pid = b.add("party", title, **{"day": "", "at": "", "people": 0, "budget": 0, "tasks": [], **new_})
    d = date.fromisoformat(new_["day"]) if day else None
    b.change(pid, tasks=[{"what": w, "day": (d - timedelta(days=k)).isoformat() if d else "", "done": False} for k, w in _TASKS])
    fits = [t for t in bank.THEMES if any(w in title.lower() for w in t[1].split())] or [t for t in bank.THEMES if "any" in t[1].split()]
    open_ = [w for w, k in (("the day", "day"), ("how many people", "people"), ("a budget", "budget")) if not new_.get(k)]
    said_ = party_show(di, "", {})[0] if (_party() or {}).get("id") == pid else f"The {title} is planned for {nice(new_.get('day', ''))}."
    return said_ + f"\nA theme that fits: {_RND.choice(fits)[0]}." + (f" Still open: {listed(open_)}; say for example \"set the party for 25 people\"." if open_ else "") + "\nNext: \"add Riya and Arjun to the party\", \"what do we need for the party\", \"write the party invitation\".", {"party": pid, **new_}


@SKILLS.add("dionysus_party_show", r"(?:show|how is|how's|what about|open)(?: me)? (?:the |my |our )?party(?: plan(?:ning)?| going)?|(?:the |my )?party plan", r"(?P<drop>cancel|delete|call off) the party")
def party_show(di: Any, text: str, m: dict) -> Any:
    """The party at a glance, or call it off.

    Say, for example: "show the party plan".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``drop`` calls it off.

    Returns:
        Any: The state, or a question.
    """
    from core.skills import confirm
    b, p = book("dionysus"), _party()
    assert p is not None
    gs = _guests(p)
    if m.get("drop"):
        if not m.get("sure"):
            return confirm("dionysus_party_show", {"drop": "yes"}, f"Delete the plan of the {p['name']} on {nice(p['day'])}, with {plural(len(gs), 'guest')} and all notes?", "delete the party plan")
        for r in [*gs, *b.all("cost", party=p["id"])]:
            b.drop(r["id"])
        b.drop(p["id"])
        return f"The {p['name']} is off. I told nobody; that is yours to do.", {}
    yes, no = sum(g["answer"] == "yes" for g in gs), sum(g["answer"] == "no" for g in gs)
    today = date.today()
    out = [f"{p['name'][0].upper()}{p['name'][1:]}: {nice(p['day'])}" + (f" at {p['at']}" if p["at"] else "")]
    if p["day"]:
        n = (date.fromisoformat(p["day"]) - today).days
        out[0] += f", {'today!' if n == 0 else 'tomorrow' if n == 1 else f'in {n} days' if n > 0 else 'already over'}"
    out.append(f"- Planned for {plural(_heads(p), 'person', 'people')}" + (f"; {len(gs)} on the list: {yes} coming, {no} not, {len(gs) - yes - no} open" if gs else ""))
    spent = sum(c["amount"] for c in b.all("cost", party=p["id"]))
    if p["budget"] or spent:
        out.append(f"- Spent ₹{spent:,.0f}" + (f" of ₹{p['budget']:,} (₹{p['budget'] / _heads(p):,.0f} a head)" if p["budget"] else ""))
    care = [f"{g['name']}: {g['diet']}" for g in gs if g.get("diet") and g["answer"] != "no"]
    if care:
        out.append(f"- Food: {'; '.join(care)}")
    late = [t["what"] for t in p["tasks"] if not t["done"] and t["day"] and t["day"] <= today.isoformat()]
    left = sum(not t["done"] for t in p["tasks"])
    out.append(f"- {plural(left, 'thing')} to do" + (f", due now: {listed(late[:3])}" if late else ""))
    return "\n".join(out), {"party": p["id"], "guests": len(gs), "coming": yes, "todo": left, "spent": spent}


@SKILLS.add("dionysus_party_guests", r"(?:add|invite) (?P<add>.+?) to (?:the |my |our )?party", r"(?P<yes>.+?) (?:is|are) (?:coming|in) (?:to|for) (?:the |my |our )?party", r"(?P<no>.+?) (?:is ?n'?t|is not|are ?n'?t|are not|can'?t|cannot|won'?t)(?: be)? (?:coming|come|make it)(?: to| for)? (?:the |my |our )?party", r"(?P<who>who(?: all)?(?: is|'s|s| are)? (?:coming|invited|on the list)) (?:to|for) (?:the |my |our )?party|(?:show )?(?:the )?party guests?(?: list)?", r"(?P<d>" + _NAME.replace("[A-Z]", "[a-z]") + r") (?:is|has|eats?|doesn'?t eat|can'?t eat) (?P<diet>.+?) (?:at|for) (?:the |my |our )?party", r"remove (?P<out>.+?) from (?:the |my |our )?party",
            check=lambda m: not re.match(r"(?:who|what|which|how|when|where|that|this|it|music|songs?)\b", next((m[k] for k in ("yes", "no", "d", "add") if m.get(k)), ""), re.I))
def party_guests(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """The guest list: who is asked, who comes, and what they can't eat.

    Say, for example: "add Riya and Arjun to the party".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``add``, ``yes``, ``no``, ``out`` hold names; ``d`` and ``diet`` what somebody needs.

    Returns:
        tuple[str, dict]: The list, or what changed.

    Raises:
        ValueError: When a name isn't on the list.
    """
    b, p = book("dionysus"), _party()
    assert p is not None
    gs = {g["name"].lower(): g for g in _guests(p)}

    def one(name: str) -> dict:
        """A guest by name.

        Args:
            name (str): The name.

        Returns:
            dict: The record.

        Raises:
            ValueError: When it isn't there.
        """
        g = gs.get(name.lower()) or next((g for k, g in gs.items() if k.split()[0] == name.lower()), None)
        if g is None:
            raise ValueError(f"{name} isn't on the list. Say \"add {name} to the party\"")
        return g
    if m.get("add"):
        fresh_ = [n for n in names(m["add"]) if n.lower() not in gs]
        for n in fresh_:
            b.add("guest", n[0].upper() + n[1:], party=p["id"], answer="", diet="")
        return (f"{listed(fresh_)} {'is' if len(fresh_) == 1 else 'are'} on the list, {len(gs) + len(fresh_)} in all. I have told nobody yet; \"write the party invitation\" makes the text." if fresh_ else "They are all on the list already."), {"guests": len(gs) + len(fresh_)}
    if m.get("diet"):
        g = one(m["d"])
        what = m["diet"] if re.search(r" (?:is|has|eats?) ", f" {text} ", re.I) and not re.search(r"n'?t eat", text, re.I) else f"no {m['diet']}"
        b.change(g["id"], diet=what)
        return f"Noted for {g['name']}: {what}." + (" With an allergy keep the dish, the spoon and the oil apart, and tell the others which dish it is." if "allerg" in what.lower() else ""), {"guest": g["name"]}
    if m.get("yes") or m.get("no"):
        got = [one(n) for n in names(m.get("yes") or m.get("no") or "")]
        for g in got:
            b.change(g["id"], answer="yes" if m.get("yes") else "no")
        now = _guests(p)
        return f"{listed([g['name'] for g in got])}: {'coming' if m.get('yes') else 'not coming'}. That makes {sum(g['answer'] == 'yes' for g in now)} coming, {sum(not g['answer'] for g in now)} open.", {}
    if m.get("out"):
        got = [one(n) for n in names(m["out"])]
        for g in got:
            b.drop(g["id"])
        return f"{listed([g['name'] for g in got])} removed from the list.", {}
    if not gs:
        raise ValueError("Nobody is on the list yet. Say \"add Riya and Arjun to the party\"")
    by = {a: [g["name"] + (f" ({g['diet']})" if g["diet"] else "") for g in gs.values() if g["answer"] == a] for a in ("yes", "", "no")}
    return "\n".join(f"- {t}: {', '.join(by[a])}" for a, t in (("yes", "Coming"), ("", "No answer yet"), ("no", "Not coming")) if by[a]), {"coming": len(by["yes"]), "open": len(by[""])}


@SKILLS.add("dionysus_party_checklist", r"what (?:is|do i have|do we have|still needs?)(?: left)?(?: to (?:do|be done))? (?:for|before) (?:the |my |our )?party", r"(?:show )?(?:the )?party (?:check ?list|to-?dos?|tasks)", r"(?:tick off|done with|i did|we did|i have done) (?P<d>.+?) for (?:the |my |our )?party", r"(?:add|put) (?P<a>.+?) (?:to|on) (?:the )?party (?:check ?list|to-?dos?|tasks)")
def party_tasks(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """What is left to do, with days.

    Say, for example: "what is left to do for the party".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``d`` done, ``a`` to add.

    Returns:
        tuple[str, dict]: The list.

    Raises:
        ValueError: When a task isn't there.
    """
    b, p = book("dionysus"), _party()
    assert p is not None
    rows = p["tasks"]
    if m.get("a"):
        rows.append({"what": m["a"], "day": p["day"], "done": False})
        b.change(p["id"], tasks=rows)
        return f"Added: {m['a']}.", {}
    if m.get("d"):
        w = set(re.findall(r"\w{3,}", m["d"].lower())) - {"the", "and"}
        t = max((t for t in rows if not t["done"]), key=lambda t: len(w & set(re.findall(r"\w{3,}", t["what"].lower()))), default=None)
        if t is None or not w & set(re.findall(r"\w{3,}", t["what"].lower())):
            raise ValueError(f"I find no open task like \"{m['d']}\"")
        t["done"] = True
        b.change(p["id"], tasks=rows)
        return f"Done: {t['what']}. {plural(sum(not x['done'] for x in rows), 'thing')} left.", {"done": t["what"]}
    left = sorted((t for t in rows if not t["done"]), key=lambda t: t["day"] or "9999")
    if not left:
        return "Everything is done. Put your feet up until the bell rings.", {"left": 0}
    now = date.today().isoformat()
    return "\n".join(f"- {'now: ' if t['day'] and t['day'] <= now else ''}{t['what']}" + (f" (by {date.fromisoformat(t['day']).day} {date.fromisoformat(t['day']):%b})" if t["day"] > now else "") for t in left), {"left": len(left)}


def amounts(n: int, hours: float = 4, kids: int = 0, alcohol: bool = False, meal: bool = True) -> list[tuple[str, str]]:
    """How much of everything.

    Args:
        n (int): People in all.
        hours (float): How long. Defaults to ``4``.
        kids (int): How many of them are children. Defaults to ``0``.
        alcohol (bool): Whether there is any. Defaults to ``False``.
        meal (bool): A full meal, or snacks only. Defaults to ``True``.

    Returns:
        list[tuple[str, str]]: What, and how much.
    """
    e = n - kids * 0.5                                            # a child eats about half
    up = lambda x, step: f"{math.ceil(x / step - 1e-9) * step:g}"     # noqa: E731
    out = [("snacks before", f"{up(e * (5 if meal else 11), 5)} pieces of 3 or 4 kinds")]
    if meal:
        out += [("rice, raw", f"{up(e * 0.075, 0.25)} kg"), ("rotis or naan", up(e * 2, 1)), ("a gravy with paneer, chicken or vegetables", f"{up(e * 0.2, 0.5)} kg cooked"), ("dal", f"{up(e * 0.04, 0.25)} kg raw"), ("salad and raita", f"{up(e * 0.12, 0.5)} kg")]
    out += [("cake or dessert", f"{up(e * 0.1, 0.5)} kg"), ("water", f"{up(n * (0.5 + 0.15 * hours), 1)} l"), ("soft drinks and juice", f"{up(n * 0.2 * hours * (0.6 if alcohol else 1), 1)} l"), ("ice", f"{up(n * 0.5, 1)} kg")]
    if alcohol:
        a = (n - kids) * 0.7                                      # about a third don't drink
        out.append(("alcohol, if you serve it", f"about {math.ceil(a * min(hours, 4) * 0.75)} drinks for the adults who want one, and as much without"))
    return out + [("plates and cups", f"{up(n * 1.25, 1)} plates, {up(n * 2, 1)} cups"), ("napkins", up(n * 3, 10)), ("seats", f"for {math.ceil(n * 0.7)}")]


@SKILLS.add("dionysus_party_quantities", r"(?:how much|what)(?: (?:food|drinks?|food and drinks?))? do (?:i|we) need for (?:the |my |our |a )?(?P<p>party)(?P<rest>.*)", r"how much (?:food|drinks?|food and drinks?|ice|cake|rice) (?:do (?:i|we) need |should i (?:buy|order|make) )?for (?P<n>\d{1,3}) (?:people|guests|friends|persons)(?P<rest2>.*)")
def party_quantities(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Food, drinks, ice and plates for a number of people.

    Say, for example: "how much food do we need for the party".

    Args:
        di (Any): Dionysus.
        text (str): The request; "with 5 kids", "for 6 hours", "only snacks" and "with beer" count.
        m (dict): ``n`` how many people.

    Returns:
        tuple[str, dict]: The list.
    """
    p = _party(False)
    said = re.search(r"(\d{1,3}) (?:people|guests|friends|persons)", text)
    n = int(m.get("n") or (said[1] if said else 0)) or (_heads(p) if p else 10)
    kids = re.search(r"(\d{1,3}) (?:kids|children)", text, re.I)
    hours = re.search(r"(\d{1,2}(?:\.\d)?) ?(?:hours|h)\b", text, re.I)
    rows = amounts(max(1, n), float(hours[1]) if hours else 4, min(n, int(kids[1])) if kids else 0, bool(re.search(r"alcohol|beer|wine|cocktail|whisk|drinks? with", text, re.I)), not re.search(r"snacks? only|only snacks?|just snacks?|no meal", text, re.I))
    care = [f"{g['name']}: {g['diet']}" for g in _guests(p) if g["diet"] and g["answer"] != "no"] if p else []
    return f"For {plural(n, 'person', 'people')}, {f'{float(hours[1]):g}' if hours else 4} hours:\n" + "\n".join(f"- {a}: {q}" for a, q in rows) + (f"\nThink of {'; '.join(care)}." if care else "") + "\nThese are rules of thumb; big eaters and hot days need a fifth more. Cooked food shouldn't stand warm for more than two hours.", {"people": n, "amounts": dict(rows)}


@SKILLS.add("dionysus_party_timeline", r"(?:make |write |show |give me |plan )?(?:a |the |me )*(?:timeline|run ?sheet|schedule|programme|program) (?:for|of) (?:the |my |our )?party(?: (?:day|evening|night))?")
def party_timeline(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """The evening hour by hour.

    Say, for example: "make a timeline for the party".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The times.
    """
    p = _party()
    assert p is not None
    at = datetime.strptime(p["at"] or "19:00", "%H:%M")
    rows = ((-240, "cook, chill the drinks"), (-120, "decorate, test speaker and screen"), (-45, "shower, change, first song on"), (0, "doors open, a drink without alcohol in every hand"), (30, "an icebreaker, so that nobody stands alone"), (75, "food"), (135, "a game for all: open the party room"), (180, "cake, speech, photo with everybody"), (200, "music up, dancing"), (285, "music down, water, who gets home how"), (330, "last guests; leave the dishes until tomorrow"))
    out = [(f"{at + timedelta(minutes=k):%H:%M}", w) for k, w in rows]
    return f"{p['name'][0].upper()}{p['name'][1:]}, {nice(p['day'])}:\n" + "\n".join(f"- {t} {w}" for t, w in out) + ("" if p["at"] else "\nI assumed 7 pm; say \"set the party for Saturday at 8 pm\" to move it."), {"times": out}


@SKILLS.add("dionysus_party_invite", r"(?:write|make|create|draft|design)(?: me)? (?:a |an |the |my |our )?(?:(?P<tone>funny|formal|short|elegant|cute) )?(?P<party>party )?(?:invitation|invite)s?(?: card)?(?: (?:for|to) (?:the |my |our )?(?P<party2>party|birthday party))?(?: at (?P<place>.+))?", check=lambda m: bool(m.get("party") or m.get("party2") or _party(False)))
def party_invite(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """The words to send, a card to open or print, and a calendar entry. I send nothing.

    Say, for example: "write the party invitation".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``tone``, and ``place``.

    Returns:
        tuple[str, dict]: The text and the files.
    """
    b, p = book("dionysus"), _party()
    assert p is not None
    place = (m.get("place") or p.get("place") or "").strip()
    if m.get("place"):
        b.change(p["id"], place=place)
    when = nice(p["day"]) + (f" at {p['at']}" if p["at"] else "")
    where = place or "our place (address follows)"
    tone = (m.get("tone") or "").lower()
    words = {"formal": f"We have the pleasure of inviting you to our {p['name']} on {when}, at {where}. We would be glad to hear from you by return whether you can come, and whether there is anything you don't eat.",
             "elegant": f"An evening among friends: {p['name']}, {when}, {where}. Kindly tell us whether we may expect you, and of any food you avoid.",
             "short": f"{p['name'][0].upper()}{p['name'][1:]}! {when}, {where}. In? And anything you can't eat?",
             "funny": f"You are hereby sentenced to a {p['name']}. Date of the offence: {when}. Scene of the crime: {where}. Evidence such as good mood and dancing shoes is to be brought along. Appeals won't be heard, but do confess your allergies."}.get(tone, f"Hi! We're having a {p['name']} and it wouldn't be the same without you. {when}, {where}. Tell me if you can come, and if there is anything you can't eat. Phones charged: there will be games.")
    files = []
    e = html.escape
    card = new("dionysus", f"invitation {p['name']}.html")
    card.write_text("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>" + e(p["name"]) + "</title><style>body{margin:0;min-height:100vh;display:grid;place-items:center;background:#1f3b3d;font:19px/1.55 Georgia,serif;color:#1f3b3d}main{background:#f7eedd;max-width:30rem;margin:1rem;padding:3rem 2.2rem;text-align:center;border-radius:6px;outline:1px solid #b9935a;outline-offset:-14px}h1{font-weight:400;font-size:2.3rem;line-height:1.15;margin:0 0 1rem}b{display:block;margin:1.2rem 0;font-weight:400;font-size:1.25rem}@media print{body{background:#fff}}</style></head><body><main><h1>"
                    + e(p["name"][0].upper() + p["name"][1:]) + f"</h1><b>{e(when)}<br>{e(where)}</b><p>{e(words)}</p></main></body></html>", encoding="utf-8")
    files.append(str(card))
    if p["day"]:
        esc = lambda s: s.replace("\\", "\\\\").replace(",", "\\,").replace(";", "\\;").replace("\n", "\\n")     # noqa: E731
        s = datetime.fromisoformat(f"{p['day']}T{p['at'] or '19:00'}")
        end = s + timedelta(hours=5)
        ics = card.with_suffix(".ics")
        ics.write_text("\r\n".join(["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Hestia//Dionysus//EN", "BEGIN:VEVENT", f"UID:dionysus-{p['id']}@hestia", f"DTSTAMP:{datetime.now():%Y%m%dT%H%M%S}", f"DTSTART:{s:%Y%m%dT%H%M%S}", f"DTEND:{end:%Y%m%dT%H%M%S}", f"SUMMARY:{esc(p['name'])}", *([f"LOCATION:{esc(place)}"] if place else []), "END:VEVENT", "END:VCALENDAR", ""]), encoding="utf-8", newline="")
        files.append(str(ics))
    return f"{words}\n\nThat is the text to send. A card to open or print, and a calendar entry for your guests: {listed(files)}." + ("" if place else " Add \"at\" and the place to have it in there."), {"text": words, "files": files}


def settle(paid: dict[str, float], people: list[str]) -> list[tuple[str, str, float]]:
    """Who gives whom how much so that all have paid the same.

    Args:
        paid (dict[str, float]): What each has paid.
        people (list[str]): All who share.

    Returns:
        list[tuple[str, str, float]]: From, to and rupees; whole rupees, as few payments as this simple way finds.
    """
    share = sum(paid.values()) / len(people)
    bal = {p: paid.get(p, 0.0) - share for p in people}
    out = []
    while True:
        lo, hi = min(bal, key=lambda k: bal[k]), max(bal, key=lambda k: bal[k])
        x = min(-bal[lo], bal[hi])
        if x < 1:
            return out
        out.append((lo, hi, round(x)))
        bal[lo] += x
        bal[hi] -= x


@SKILLS.add("dionysus_party_costs", r"(?P<who>[\w' -]{1,30}?) (?:paid|spent) (?:₹|rs\.? ?)?(?P<n>\d[\d,]*(?:\.\d+)?)(?: ?(?:rupees|rs|₹))?(?: (?:for|on) (?P<what>.+?))? (?:for|at) (?:the |my |our )?party", r"who owes (?:whom?|what)(?: money)? (?:for|from|after) (?:the |my |our )?party|(?:settle|split) (?:up )?(?:the )?party (?:costs?|bill|expenses)|(?:show )?(?:the )?party (?:costs?|expenses|budget)")
def party_costs(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """What the party costs, and who owes whom.

    Say, for example: "who owes whom for the party".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``who`` paid ``n`` for ``what``.

    Returns:
        tuple[str, dict]: The sum, or the payments that settle it.

    Raises:
        ValueError: When nothing was paid yet.
    """
    b, p = book("dionysus"), _party()
    assert p is not None
    me = lambda s: "you" if s.strip().lower() in ("i", "me", "we") else s.strip()[0].upper() + s.strip()[1:]     # noqa: E731
    if m.get("n"):
        n = float(m["n"].replace(",", ""))
        b.add("cost", m.get("what") or "", party=p["id"], who=me(m["who"]), amount=n)
        total = sum(c["amount"] for c in b.all("cost", party=p["id"]))
        over = p["budget"] and total > p["budget"]
        return f"Noted: {me(m['who'])} paid ₹{n:,.0f}" + (f" for {m['what']}" if m.get("what") else "") + f". Together ₹{total:,.0f}" + (f" of ₹{p['budget']:,}" + (", which is over the budget" if over else "") if p["budget"] else "") + ".", {"total": total}
    rows = b.all("cost", party=p["id"])
    if not rows:
        raise ValueError("Nobody has paid anything yet. Say \"Riya paid 1200 for the cake for the party\"")
    paid: dict[str, float] = {}
    for c in rows:
        paid[c["who"]] = paid.get(c["who"], 0) + c["amount"]
    total = sum(paid.values())
    out = [f"₹{total:,.0f} in all" + (f" of ₹{p['budget']:,}" if p["budget"] else "") + ": " + "; ".join(f"{c['who']} ₹{c['amount']:,.0f}" + (f" for {c['name']}" if c["name"] else "") for c in rows)]
    todo: list = []
    if re.search(r"owe|settle|split", text, re.I):
        people = list(dict.fromkeys(["you", *paid, *(g["name"] for g in _guests(p) if g["answer"] == "yes")]))
        todo = settle(paid, people)
        out.append(f"Shared by {len(people)} (you and all who said yes), ₹{total / len(people):,.0f} each:")
        out += [f"- {a} {'give' if a == 'you' else 'gives'} {t} ₹{x:,}" for a, t, x in todo] or ["- all square"]
    return "\n".join(out), {"total": total, "payments": todo}


@SKILLS.add("dionysus_party_theme", r"(?:suggest |give me |find |what are (?:some |good )?)?(?:a |some |good )*(?P<o>[\w' ]{0,25}?) ?party (?:themes?|ideas?)(?: for (?P<f>.+))?", r"what (?:can|could|should) we do (?:for|on|at) (?P<h>holi|diwali|halloween|christmas|new year'?s?(?: eve)?)(?: at home)?")
def party_theme(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Themes with the look, the music, the food and a game.

    Say, for example: "halloween party themes".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``o`` or ``f`` the occasion, ``h`` a festival.

    Returns:
        tuple[str, dict]: Up to three.
    """
    w = f"{m.get('o') or ''} {m.get('f') or ''} {m.get('h') or ''}".lower().replace("new year", "newyear").replace("children", "kids")
    rows = [t for t in bank.THEMES if any(x in w for x in t[1].split() if x != "any")] or [t for t in bank.THEMES if "any" in t[1].split()]
    rows = _RND.sample(rows, min(3, len(rows)))
    return "\n\n".join(f"{n}\n- look: {look}\n- music: {music}\n- food: {food}\n- game: {game}" for n, _, look, music, food, game in rows), {"themes": [t[0] for t in rows]}


@SKILLS.add("dionysus_gift_ideas", r"(?:suggest |give me |find |what are (?:some )?)?(?:a |some )?(?:birthday |good )?(?:gift|present) ideas?(?: for (?P<w>.+?))?(?: who (?:likes?|loves?|enjoys?|is into) (?P<l>.+?))?(?: (?:under|below|within|for up to) (?:₹|rs\.? ?)?(?P<b>\d[\d,]*)(?: rupees)?)?", r"what (?:should|can|could) i (?:gift|give|get)(?: to)? (?P<w2>.+?)(?: who (?:likes?|loves?|enjoys?|is into) (?P<l2>.+?))?(?: for (?:(?:his|her|their) )?(?P<o>birthday|wedding|anniversary|christmas|diwali|farewell))(?: (?:under|below|within) (?:₹|rs\.? ?)?(?P<b2>\d[\d,]*)(?: rupees)?)?")
def gift_ideas(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Presents for somebody, by what they like and what you want to spend.

    Say, for example: "gift ideas for Riya who likes cooking".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``w`` for whom, ``l`` what they like, ``b`` the limit.

    Returns:
        tuple[str, dict]: Five ideas.

    Raises:
        ValueError: When nothing is that cheap.
    """
    likes = (m.get("l") or m.get("l2") or "").lower()
    top = int((m.get("b") or m.get("b2") or "0").replace(",", "")) or 10 ** 9
    alike = {"cook": r"cook|bak|food|kitchen", "read": r"read|book", "travel": r"travel|hik|trek", "music": r"music|sing|guitar|danc", "sport": r"sport|gym|run|football|fitness|badminton", "cricket": r"cricket", "plant": r"plant|garden", "tech": r"tech|gadget|cod|comput|engineer", "art": r"art|paint|draw|craft", "game": r"gam|chess|puzzle", "film": r"film|movie|cinema|series", "coffee": r"coffee"}
    piles = [k for k, rx in alike.items() if re.search(rx, likes)]
    rows = [x for k in piles for x in bank.GIFTS[k] if x[1] <= top]
    general = [x for x in bank.GIFTS[""] if x[1] <= top]
    got = _RND.sample(rows, min(4, len(rows)))
    got += _RND.sample(general, min(5 - len(got), len(general)))
    if not got:
        raise ValueError("For that little I would write a letter. It is the present people keep")
    who = m.get("w") or m.get("w2") or "them"
    return f"For {who}:\n" + "\n".join(f"- {n}, about ₹{c:,}" for n, c in got) + "\nThe prices are rough. " + ("" if piles else "Say what they like (\"who likes cooking\") and I can do better."), {"ideas": [x[0] for x in got]}


@SKILLS.add("dionysus_date_night", r"(?:suggest |plan |give me )?(?:a |an |some )?(?:romantic |cheap |cute |fun )*date (?:night |evening )?(?:ideas?|night|evening)(?: (?P<where>at home|outside|out))?(?: (?:for|with) .+)?")
def date_night(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Two or three ideas for two.

    Say, for example: "date night ideas".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``where``.

    Returns:
        tuple[str, dict]: The ideas.
    """
    w = "at home" if "home" in (m.get("where") or "") else "out" if m.get("where") else ""
    rows = _RND.sample([d for d in bank.DATES if not w or d[2] == w], 3)
    return "\n".join(f"- {n} ({x}): {how}" for n, how, x in rows), {"ideas": [r[0] for r in rows]}
