"""
modules/pluto/skills.py

Pluto's deeper planning: a day-by-day cash flow with the chance of running short, and dividing a monthly amount over
debts, a safety cushion and goals. Both only calculate; nothing is paid or moved, and neither is financial advice.
"""
from __future__ import annotations

import calendar
import re
from datetime import date, timedelta
from typing import Any

import numpy as np

from core.skills import Skills, listed, number, plural

SKILLS = Skills("pluto")


def simulate(start: float, days: int, today: date, fixed: list[tuple[int, float]], daily: np.ndarray, runs: int = 3000, seed: int = 5) -> np.ndarray:
    """Many possible courses of a balance.

    Args:
        start (float): Money now.
        days (int): How far ahead.
        today (date): The day that counts as today.
        fixed (list[tuple[int, float]]): Day of the month and amount; income is positive, bills are negative.
        daily (np.ndarray): Everyday spending on past days, including days with none.
        runs (int): How many courses. Defaults to ``3000``.
        seed (int): Random seed. Defaults to ``5``.

    Returns:
        np.ndarray: Balances, runs by days.
    """
    rng = np.random.default_rng(seed)
    known = np.zeros(days)
    for i in range(days):
        d = today + timedelta(days=i + 1)
        last = calendar.monthrange(d.year, d.month)[1]
        known[i] = sum(a for day, a in fixed if min(day, last) == d.day)
    spent = np.zeros((runs, days))
    if daily.size:
        # Whole weeks of past days are drawn, so weekends stay weekends and an expensive week stays one.
        weeks = max(1, daily.size - 6)
        for k in range(0, days, 7):
            at = rng.integers(0, weeks, runs)
            for j in range(min(7, days - k)):
                spent[:, k + j] = daily[np.minimum(at + j, daily.size - 1)]
    return start + np.cumsum(known - spent, axis=1)


@SKILLS.add("pluto_cash_flow", r"(?:show |forecast |project |what(?:'s| is) )?(?:me )?my cash ?flow(?: (?:for|over) (?:the )?(?:next )?(?P<n>\d+) (?P<unit>days?|weeks?|months?))?(?:,? (?:starting|start|with|from) (?P<bal>.+))?", r"will i run out of money(?: (?:this|before the end of the|by the end of the) month| before (?:pay ?day|my salary))?(?:,? i have (?P<bal2>.+))?")
def cash_flow(pl: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your likely balance day by day, from income, bills, loan instalments and how you really spend.

    Say, for example: "show my cash flow for 60 days".

    Args:
        pl (Any): Pluto.
        text (str): The request.
        m (dict): ``n`` and ``unit`` for the period, ``bal`` for the balance now.

    Returns:
        tuple[str, dict]: The forecast.
    """
    ev = pl.everyday
    db, today = ev.db, ev._today()
    said = m.get("bal") or m.get("bal2") or ""
    start = number(said) if said else ev._setting("liquid_savings")
    if start is None:
        raise ValueError("How much money do you have now? Say \"show my cash flow with 42000\", or save it with \"my savings are 42000\"")
    n = int(m.get("n") or 0)
    days = min(180, max(7, n * {"d": 1, "w": 7, "m": 30}[(m.get("unit") or "d")[0].lower()])) if n else 45
    income, emi = ev._setting("monthly_income") or 0.0, ev._emis()
    pay = re.search(r"(?:pay ?day|salary|paid) (?:is |comes |arrives |on )*(?:on )?(?:the )?(\d{1,2})", text, re.I)
    pay_day = int(pay[1]) if pay else int(ev._setting("pay_day") or 1)
    fixed, names = ([(pay_day, income)] if income else []) + ([(5, -emi)] if emi else []), {}
    open_: list[str] = []
    for b in db.get_bills():
        fixed.append((int(b["due_day"]), -float(b["amount"])))
        names[int(b["due_day"])] = b["name"]
        # A bill due days ago and not marked as paid probably still has to go out; one due weeks ago was probably paid.
        if b["paid_month"] != today.strftime("%Y-%m") and 0 <= today.day - int(b["due_day"]) <= 7:
            start -= float(b["amount"])
            open_.append(b["name"])
    billed = {b["name"].lower() for b in db.get_bills()}
    rows = [r for r in db.get_expenses_between((today - timedelta(days=90)).isoformat(), (today + timedelta(days=1)).isoformat())
            if r["category"].lower() not in ("bills", "rent", "emi", "loan", "investment", "investments") and not any(b in r["description"].lower() for b in billed)]
    first = min((r["logged_at"][:10] for r in rows), default=today.isoformat())
    span = max(1, (today - date.fromisoformat(first)).days + 1)
    daily = np.zeros(span)
    for r in rows:
        i = (date.fromisoformat(r["logged_at"][:10]) - date.fromisoformat(first)).days
        if 0 <= i < span:
            daily[i] += float(r["amount"])
    if not income and not fixed and not rows:
        raise ValueError("I know no income, bills or spending yet, so there is nothing to forecast. Start with \"my monthly income is 85000\"")
    if daily.size > 13:                                    # one very large purchase shouldn't repeat every few weeks
        top = np.percentile(daily[daily > 0], 97) if (daily > 0).any() else 0
        daily = np.minimum(daily, max(top, 1.0))
    paths = simulate(start, days, today, fixed, daily if span >= 7 else np.full(7, daily.mean()))
    low = paths.min(axis=1)
    short, mid = float((low < 0).mean()), np.median(paths, axis=0)
    at = int(np.argmin(mid))
    when = today + timedelta(days=at + 1)
    fall = [int(np.argmax(p < 0)) for p in paths if (p < 0).any()]
    end = np.percentile(paths[:, -1], [10, 50, 90])
    M = ev._m
    lines = [f"From {M(start)} now, you will probably have about {M(end[1])} in {plural(days, 'day')} (8 times out of 10 between {M(end[0])} and {M(end[2])}).",
             f"Lowest point: about {M(float(mid[at]))} around {when.day} {when:%B}{', when ' + names[when.day] + ' is due' if when.day in names else ''}."]
    if short >= 0.02:
        d = today + timedelta(days=int(np.median(fall)) + 1)
        gap = -float(np.percentile(low, 10))
        lines.append(f"Chance of running short: {short:.0%}, most likely around {d.day} {d:%B}." + (f" About {M(gap)} more, or that much less spending, would cover 9 cases out of 10." if gap > 0 else ""))
    else:
        lines.append("Running short is unlikely (under 2%).")
    use = [f"income {M(income)} on day {pay_day}" if income else "no income (tell me with \"my monthly income is ...\")", plural(len(names), "bill"), *([f"loan instalments {M(emi)}"] if emi else []), f"everyday spending of about {M(float(daily.mean()))} a day over the last {plural(span, 'day')}"]
    lines.append("Based on " + listed(use) + "." + ("" if pay or ev._setting("pay_day") else " If your salary comes on another day, say \"my payday is the 28th\"."))
    if open_:
        lines.append(f"I took off {listed(open_)}, due this week and not marked as paid. If it is paid, say \"paid the {open_[0].lower()}\".")
    if span < 21:
        lines.append("That is little spending history, so the range is rough.")
    return "\n".join(lines), {"end": [round(float(x), 2) for x in end], "short": short, "low_day": when.isoformat(), "low": round(float(mid[at]), 2), "days": days, "median": [round(float(x), 2) for x in mid]}


@SKILLS.add("pluto_set_pay_day", r"(?:my )?(?:pay ?day|salary(?: day)?) (?:is|comes|arrives)(?: on)?(?: the)? (?P<d>\d{1,2})(?:st|nd|rd|th)?(?: (?:of )?(?:each|every) month)?")
def set_pay_day(pl: Any, text: str, m: dict) -> tuple[str, dict]:
    """Remember on which day of the month your salary comes.

    Say, for example: "my payday is the 28th".

    Args:
        pl (Any): Pluto.
        text (str): The request.
        m (dict): ``d``, the day.

    Returns:
        tuple[str, dict]: The confirmation.
    """
    d = int(number(m.get("d") or text, 0) or 0)
    if not 1 <= d <= 31:
        raise ValueError("Which day of the month, 1 to 31?")
    pl.everyday.db.set_setting("pay_day", str(d))
    return f"Noted: your salary comes on day {d}. \"Show my cash flow\" uses it from now on.", {"day": d}


def allocate(amount: float, cushion_gap: float, loans: list[dict], goals: list[dict], best_return: float) -> tuple[list[dict], float]:
    """Divide a monthly amount.

    Order: a one-month safety cushion, debts that cost more than investing is likely to earn, the rest of the cushion,
    then goals. When the goals together need more than is left, each gets the same share of what it needs, so that no
    goal is given up without telling you.

    Args:
        amount (float): Money a month.
        cushion_gap (float): What is missing from the safety cushion.
        loans (list[dict]): ``name``, ``balance`` and ``annual_rate``.
        goals (list[dict]): ``name``, ``sip`` (needed a month) and ``left_years``.
        best_return (float): Yearly return, in percent, that investing might bring.

    Returns:
        tuple[list[dict], float]: ``name``, ``amount`` and ``why`` of each part, and what is left over.
    """
    out, left = [], amount

    def give(name: str, x: float, why: str) -> None:
        """Set aside a part.

        Args:
            name (str): What for.
            x (float): How much at most.
            why (str): The reason.
        """
        nonlocal left
        x = min(left, x)
        if x >= 1:
            out.append({"name": name, "amount": x, "why": why})
            left -= x
    if cushion_gap > 0:
        give("safety cushion", min(cushion_gap / 6, 0.4 * amount), "so that a surprise doesn't become a debt")
    dear = sorted((x for x in loans if x["annual_rate"] > best_return and x["balance"] > 0), key=lambda x: -x["annual_rate"])
    if dear:
        give(f"extra on {dear[0]['name']}", min(dear[0]["balance"], 0.6 * left if goals else left), f"it costs {dear[0]['annual_rate']:g}% a year, more than investing is likely to earn")
    need = sum(g["sip"] for g in goals)
    share = min(1.0, left / need) if need else 0.0
    for g in sorted(goals, key=lambda g: g["left_years"]):
        give(g["name"], g["sip"] * share, "what it needs to be ready in time" if share >= 0.999 else f"{share:.0%} of what it needs")
    return out, left


@SKILLS.add("pluto_split_savings", r"(?:how (?:should|do|would) i|help me|plan how to) (?:split|divide|allocate|distribute) (?P<x>.*?\d.*?) (?:a month |per month |monthly |each month )?(?:between|across|over|among|towards?|for) (?:all )?(?:my |the )?(?:savings )?(?:goals|targets|debts|loans|goals and (?:debts|loans)|debts and goals)(?: (?:a|per|each) month)?")
def split_savings(pl: Any, text: str, m: dict) -> tuple[str, dict]:
    """Divide what you can save a month over a cushion, debts and goals.

    Say, for example: "how should I split 40000 a month between my goals".

    Args:
        pl (Any): Pluto.
        text (str): The request.
        m (dict): ``x``, the amount.

    Returns:
        tuple[str, dict]: The division.
    """
    from modules.pluto.wealth import goal_requirement
    amount = number(m.get("x") or text)
    if not amount or amount <= 0:
        raise ValueError("How much a month? For example \"how should I split 40000 a month between my goals\"")
    ev, today = pl.everyday, pl.everyday._today()
    goals = []
    for g in ev.db.get_goals():
        r = goal_requirement(g, today)
        if r["left_years"] > 0 and r["progress"] < 1 and r["sip"] > 0:
            goals.append({"name": g["name"], "sip": r["sip"], "left_years": r["left_years"], "due": r["due"]})
    loans = ev.db.get_loans()
    if not goals and not loans:
        raise ValueError("You have no savings goals or loans saved. Add one: \"add savings goal Car 10 lakh in 4 years\"")
    spend, saved = ev._avg_spend(), ev._setting("liquid_savings")
    gap = max(0.0, 3 * (spend + ev._emis()) - saved) if spend and saved is not None else 0.0
    parts, left = allocate(amount, gap, loans, goals, 11.0)
    M = ev._m
    lines = [f"{M(amount)} a month could go like this:"] + [f"- {M(p['amount'])} to {p['name']}: {p['why']}" for p in parts]
    if left >= 1:
        lines.append(f"- {M(left)} is left over; everything above is covered.")
    need = sum(g["sip"] for g in goals)
    got = sum(p["amount"] for p in parts if any(p["name"] == g["name"] for g in goals))
    if need > got + 1:
        lines.append(f"Your goals need {M(need)} a month together, so {M(need - got)} is missing. Moving {max(goals, key=lambda g: g['sip'])['name']} later would help most.")
    if gap:
        lines.append(f"Your savings cover less than three months of spending; {M(gap)} is missing from that cushion.")
    lines.append("It assumes the returns you set for each goal. It is arithmetic, not financial advice.")
    return "\n".join(lines), {"parts": parts, "left": round(left, 2), "need": round(need, 2)}


from modules.pluto import money_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(money_skills.SKILLS.items)

from modules.pluto import api_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(api_skills.SKILLS.items)

from modules.pluto import treasury_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(treasury_skills.SKILLS.items)

from modules.pluto import quote_skills, statement_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(quote_skills.SKILLS.items)
SKILLS.items.update(statement_skills.SKILLS.items)
