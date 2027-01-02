"""
modules/pluto/treasury_skills.py

Thirteen weeks of money in and out, once as expected and once with your largest customer a month late, and the unpaid invoices it
needs for that. It only reads and calculates: nothing is paid, moved or cancelled, and it doesn't replace an accountant.
"""
from __future__ import annotations

import re
import statistics
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

from core.book import book
from core.local_files import need
from core.skills import Skills, listed, number, plural
from core.skills import day as coming

SKILLS = Skills("pluto")
WEEKS = 13


@SKILLS.add("pluto_receivable", r"(?:add|log|save|note) (?:an? |the )?(?:unpaid |open )?(?:invoice|receivable) (?:to|for) (?P<who>[^:]{2,60}?)\s*:\s*(?P<q>.+)", r"(?P<paid>[\w .&'-]{2,60}?) (?:has )?paid (?:the |their |my )?invoice(?: (?P<no>[\w/-]*\d[\w/-]*))?(?: (?P<on>on .+|today|yesterday))?")
def receivable(pl: Any, text: str, m: dict) -> tuple[str, dict]:
    """Note an invoice somebody still has to pay, or that it was paid.

    Say, for example: "add an unpaid invoice to Asha Engineering: 45000 due 20 January", then "Asha Engineering paid the invoice".

    Args:
        pl (Any): Pluto.
        text (str): The request.
        m (dict): ``who`` with ``q``, or ``paid`` with ``no`` and ``on``.

    Returns:
        tuple[str, dict]: A confirmation.

    Raises:
        ValueError: Without an amount, or when no such invoice is open.
    """
    b, today, M = book("pluto"), pl.everyday._today(), pl.everyday._m
    if m.get("paid"):
        rows = [r for r in b.all("receivable") if r["state"] == "open" and m["paid"].strip().lower() in r["name"].lower() and (not m.get("no") or m["no"].lower() == str(r.get("no") or "").lower())]
        if not rows:
            raise ValueError(f"I have no open invoice to {m['paid'].strip()}")
        r = min(rows, key=lambda r: r["due"])
        on = today - timedelta(days=1) if (m.get("on") or "").lower() == "yesterday" else _past(m.get("on") or "", today)
        late = (on - date.fromisoformat(r["due"])).days
        b.change(r["id"], state="paid", paid=on.isoformat(), late=late)
        return f"{r['name']} paid {M(r['amount'])}, " + (f"{plural(late, 'day')} late" if late > 0 else "on time") + ".", {"id": r["id"], "late": late}
    q = m["q"]
    when = re.search(r"\b(?:due|by|on|in)\b.*", q, re.I)
    amount = number(q[:when.start()] if when and number(q[:when.start()]) else q)
    if not amount or amount <= 0:
        raise ValueError("How much is it, and when is it due? Like \"add an unpaid invoice to Asha Engineering: 45000 due 20 January\"")
    due = coming(when[0], today) if when else None
    no = re.search(r"\b(?:no\.?|number|#)\s*([\w/-]*\d[\w/-]*)", q, re.I)
    n = b.add("receivable", m["who"].strip(), amount=float(amount), due=(due or today + timedelta(days=30)).isoformat(), no=no[1] if no else "", state="open")
    d = due or today + timedelta(days=30)
    return f"{m['who'].strip()} owes you {M(amount)}, due {d.day} {d:%B}" + ("" if due else " (I took 30 days, because you gave no day)") + ".", {"id": n, "due": d.isoformat()}


def _past(words: str, today: date) -> date:
    """A day that has been.

    Args:
        words (str): Such as "on 3 January"; today when empty.
        today (date): The day that counts as today.

    Returns:
        date: The day, never later than today.
    """
    from core.dates import resolve_day
    d = resolve_day(re.sub(r"^on ", "", words.strip(), flags=re.I), today) if words.strip() else None
    return min(d, today) if d else today


def lateness(rows: list[dict]) -> dict[str, int]:
    """How many days late each customer usually pays.

    Args:
        rows (list[dict]): Paid invoices with ``name`` and ``late``.

    Returns:
        dict[str, int]: The median by name, for those who are usually late.
    """
    by: dict[str, list[int]] = {}
    for r in rows:
        if r.get("late") is not None:
            by.setdefault(r["name"].lower(), []).append(int(r["late"]))
    return {k: round(statistics.median(v)) for k, v in by.items() if statistics.median(v) > 0}


def closing(path: Path) -> Optional[float]:
    """The last balance in a bank export.

    Args:
        path (Path): The .csv or .xlsx file.

    Returns:
        Optional[float]: The balance of the latest day; None when the file has no such column.
    """
    import csv

    from modules.pluto.money_skills import when
    if path.suffix.lower() == ".csv":
        rows: list = list(csv.reader(path.read_text(encoding="utf-8-sig", errors="replace").splitlines()))
    else:
        import openpyxl
        rows = [list(r) for r in openpyxl.load_workbook(path, data_only=True, read_only=True).worksheets[0].iter_rows(values_only=True)]
    head = next((i for i, r in enumerate(rows[:60]) if any(re.search(r"balance", str(c or ""), re.I) for c in r) and any(re.search(r"date", str(c or ""), re.I) for c in r)), None)
    if head is None:
        return None
    names = [str(c or "").lower() for c in rows[head]]
    at, day = next(i for i, n in enumerate(names) if "balance" in n), next(i for i, n in enumerate(names) if "date" in n)
    got = []
    for r in rows[head + 1:]:
        d = when(r[day]) if len(r) > max(at, day) else None
        cell = str(r[at]) if d else ""
        v = re.sub(r"[^\d.]", "", cell)
        if d and re.search(r"\d", v):
            got.append((d, -float(v) if cell.strip().startswith(("-", "(")) or re.search(r"\bdr\b", cell, re.I) else float(v)))
    if not got:
        return None
    if got[0][0] > got[-1][0]:                                     # some banks list the newest first
        got.reverse()
    return got[-1][1]


def weeks_of(start: float, first: date, flows: list[tuple[date, float]], spend: float) -> list[dict]:
    """Money in, money out and the balance of each week.

    Args:
        start (float): The balance before the first day.
        first (date): The first day.
        flows (list[tuple[date, float]]): Day and amount; money out is negative.
        spend (float): Everyday spending in a week.

    Returns:
        list[dict]: ``from`` (ISO), ``in``, ``out`` and ``end`` of thirteen weeks.
    """
    out, at = [], start
    for k in range(WEEKS):
        a, b = first + timedelta(days=7 * k), first + timedelta(days=7 * k + 7)
        inn = sum(v for d, v in flows if a <= d < b and v > 0)
        gone = -sum(v for d, v in flows if a <= d < b and v < 0) + spend
        at += inn - gone
        out.append({"from": a.isoformat(), "in": round(inn, 2), "out": round(gone, 2), "end": round(at, 2)})
    return out


def monthly(day: int, amount: float, first: date) -> list[tuple[date, float]]:
    """A payment that comes every month, over the thirteen weeks.

    Args:
        day (int): Day of the month; the last day in shorter months.
        amount (float): Negative for money out.
        first (date): The first day.

    Returns:
        list[tuple[date, float]]: Each time it falls due.
    """
    import calendar
    out, end = [], first + timedelta(days=7 * WEEKS)
    y, mo = first.year, first.month
    for _ in range(5):
        d = date(y, mo, min(day, calendar.monthrange(y, mo)[1]))
        if first <= d < end:
            out.append((d, amount))
        y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
    return out


@SKILLS.add("pluto_cash_forecast", r"(?:show|make|build|give)?(?: me)?\s*(?:a |my |the )?(?:13|thirteen)[- ]week (?:cash )?(?:flow )?(?:forecast|plan|outlook)(?P<rest>.*)", r"when (?:does|will|do) (?:my )?cash get tight(?P<rest2>.*)")
def cash_forecast(pl: Any, text: str, m: dict) -> tuple[str, dict]:
    """Thirteen weeks of cash, as expected and with your largest customer a month late, with the lowest week and three ways to raise it.

    Say, for example: "13 week cash forecast from statement.csv" or "when does my cash get tight with 42000".

    Args:
        pl (Any): Pluto.
        text (str): The request; it may name a bank export or the balance now.
        m (dict): ``rest`` of the request.

    Returns:
        tuple[str, dict]: Both forecasts, what to do, and every assumption.

    Raises:
        ValueError: When there is no balance to start from, or nothing to forecast.
    """
    from modules.pluto.money_skills import logged, shop, statement, subscriptions
    ev, b = pl.everyday, book("pluto")
    db, today, M = ev.db, ev._today(), ev._m
    rest = (m.get("rest") or m.get("rest2") or "").strip()
    file = need(rest, (".csv", ".xlsx"), "bank export") if re.search(r"\.(?:csv|xlsx)\b", rest, re.I) else None
    took: list[str] = []                                           # every assumption, for the accountant
    bank = statement(file) if file else []
    said = re.search(r"(?:with|from|starting (?:at|with)|i have)\s+(?:₹|rs\.?|inr)?\s*(\d.*)", rest, re.I) if not file else None
    start = number(said[1]) if said else closing(file) if file else None
    if start is not None:
        took.append(f"Balance now {M(start)}, " + ("as you said." if said else f"the last one in {file.name} ({bank[-1]['day']:%d %b})."))         # type: ignore[union-attr]
    else:
        start = ev._setting("liquid_savings")
        if start is None:
            raise ValueError("How much money is there now? Say \"13 week cash forecast with 42000\", or name a bank export that has a balance column")
        took.append(f"Balance now {M(start)}, your saved figure" + (f"; {file.name} has no balance column." if file else "."))
    flows: list[tuple[date, float, str]] = []
    income = ev._setting("monthly_income") or 0.0
    if income:
        d = int(ev._setting("pay_day") or 1)
        flows += [(x, v, "income") for x, v in monthly(d, income, today)]
        took.append(f"Income of {M(income)} on day {d} of each month.")
    bills = db.get_bills()
    for bill in bills:
        day = int(bill["due_day"])
        dates = monthly(day, -float(bill["amount"]), today)
        if bill["paid_month"] == today.strftime("%Y-%m") and dates and dates[0][0].month == today.month:
            dates = dates[1:]
        elif bill["paid_month"] != today.strftime("%Y-%m") and 0 < today.day - day <= 7:
            dates = [(today, -float(bill["amount"])), *dates]
        flows += [(x, v, str(bill["name"])) for x, v in dates]
    if bills:
        took.append(f"{plural(len(bills), 'monthly bill')} of {M(sum(float(x['amount']) for x in bills))} in all, on their due days; those due this week and not marked as paid go out today.")
    if emi := ev._emis():
        flows += [(x, v, "loan instalments") for x, v in monthly(5, -emi, today)]
        took.append(f"Loan instalments of {M(emi)} on day 5.")
    open_, habit = [r for r in b.all("receivable") if r["state"] == "open"], lateness(b.all("receivable"))
    comes: dict[int, date] = {}
    for r in open_:
        due = date.fromisoformat(r["due"]) + timedelta(days=habit.get(r["name"].lower(), 0))
        comes[r["id"]] = due if due >= today else today + timedelta(days=14)
        flows.append((comes[r["id"]], float(r["amount"]), f"invoice {r['id']}"))
    if open_:
        took.append(f"{plural(len(open_), 'unpaid invoice')} of {M(sum(r['amount'] for r in open_))}: paid when due, plus the days each customer is usually late; what is already past that comes in 14 days.")
    known = {str(x["name"]).lower() for x in bills}
    past = [r for r in bank if r["out"]] or logged(pl, today - timedelta(days=90), today)
    every = [r for r in past if str(r.get("category") or "").lower() not in ("bills", "rent", "emi", "loan", "investment", "investments") and not any(k in r["what"].lower() for k in known)]
    span = max(7, (max(r["day"] for r in past) - min(r["day"] for r in past)).days + 1) if past else 7
    spend = sum(r["amount"] for r in every) / span * 7
    if every:
        took.append(f"Everyday spending of {M(spend)} a week, the average of {plural(span, 'day')} in {'the export' if bank else 'your entries'}, without the bills above.")
        if span < 28:
            took.append("That is under four weeks of history, so the average is rough.")
    else:
        took.append("No everyday spending: I know of none in the last 90 days, so the real balances will be lower. Log your expenses or name a bank export.")
    if not flows and not every:
        raise ValueError("I know no income, bills, invoices or spending yet. Start with \"my monthly income is 85000\", or name a bank export")
    plain = [(d, v) for d, v, _ in flows]
    base = weeks_of(start, today, plain, spend)
    names: dict[str, float] = {}
    for r in open_:
        names[r["name"]] = names.get(r["name"], 0) + r["amount"]
    big = max(names, key=lambda k: names[k], default="")
    slow = weeks_of(start, today, [(d + timedelta(days=30) if any(w == f"invoice {r['id']}" and r["name"] == big for r in open_) else d, v) for d, v, w in flows], spend) if big else None
    took.append(f"The second case moves every open invoice to {big} by 30 days." if big else "There is no second case, because I know of no unpaid invoices.")
    lines = [f"{'Week from':<10}{'In':>12}{'Out':>12}{'Balance':>13}" + (f"{'If late':>13}" if slow else "")]
    for i, w in enumerate(base):
        d = date.fromisoformat(w["from"])
        lines.append(f"{d:%d %b}    {w['in']:>12,.0f}{w['out']:>12,.0f}{w['end']:>13,.0f}" + (f"{slow[i]['end']:>13,.0f}" if slow else ""))
    lows = [min(range(WEEKS), key=lambda i, c=c: c[i]["end"]) for c in (base, slow) if c]
    say = [f"Lowest week as expected: the one from {date.fromisoformat(base[lows[0]]['from']):%d %B}, ending at {M(base[lows[0]]['end'])}."]
    if slow:
        say.append(f"If {big} pays a month late: from {date.fromisoformat(slow[lows[1]]['from']):%d %B}, at {M(slow[lows[1]]['end'])}.")
    worst, at = (slow, lows[1]) if slow else (base, lows[0])
    ways = _ways(worst, at, today, open_, comes, flows, spend, M)
    if ways:
        say += ["Ways to raise that week:"] + [f"{i}. {w}" for i, w in enumerate(ways, 1)]
    if habit:
        say.append("Usually late: " + listed([f"{k.title()} by {plural(v, 'day')}" for k, v in sorted(habit.items(), key=lambda x: -x[1])[:5]]) + ".")
    subs = [s for s in subscriptions(past if bank else logged(pl, today - timedelta(days=400), today), today) if not s["ended"]]
    dear = [s for s in subs if s["before"]]
    idle = [s for s in subs if any(r["name"].lower() == s["name"] and r.get("used") is False for r in b.all("subscription"))]
    if dear:
        say.append("Dearer than before: " + listed([f"{s['name']} ({M(s['before'])} to {M(s['amount'])})" for s in dear[:5]]) + ".")
    if idle:
        say.append("You said you don't use: " + listed([f"{s['name']} ({M(s['year'])} a year)" for s in idle[:5]]) + ".")
    elif subs:
        say.append("I can't see which subscriptions you use; \"I don't use ...\" tells me.")
    return "\n".join(lines + say + ["What I assumed:"] + [f"- {t}" for t in took] + ["This is arithmetic for you and your accountant, not financial advice. I moved nothing."]), {
        "expected": base, "late": slow, "largest": big, "low": [base[lows[0]]["end"]] + ([slow[lows[1]]["end"]] if slow else []), "assumptions": took, "ways": ways, "file": Path(file).name if file else ""}


def _ways(case: list[dict], at: int, today: date, open_: list[dict], comes: dict[int, date], flows: list, spend: float, M: Any) -> list[str]:
    """Up to three ways to have more in the lowest week, each with what it brings there.

    Args:
        case (list[dict]): The weeks.
        at (int): Which is the lowest.
        today (date): The day that counts as today.
        open_ (list[dict]): Unpaid invoices.
        comes (dict[int, date]): When each is expected.
        flows (list): Day, amount and name of everything else.
        spend (float): Everyday spending in a week.
        M (Any): Writes an amount.

    Returns:
        list[str]: The ways, the most effective first.
    """
    a = date.fromisoformat(case[at]["from"])
    end = a + timedelta(days=7)
    out: list[tuple[float, str]] = []
    later = sorted((r for r in open_ if comes[r["id"]] >= end - timedelta(days=30)), key=lambda r: -r["amount"])
    if later:
        r = later[0]
        out.append((r["amount"], f"Get {r['name']} to pay {M(r['amount'])} before {end:%d %B}: ask now, or offer 2% off for paying early (that costs {M(r['amount'] * 0.02)})."))
    bills = sorted(((-v, w, d) for d, v, w in flows if v < 0 and w != "loan instalments" and a - timedelta(days=14) <= d < end), reverse=True)
    if bills:
        v, w, d = bills[0]
        out.append((v, f"Ask to pay {w} ({M(v)}, due {d:%d %B}) after {end:%d %B}."))
    if spend >= 1:
        cut = 0.15 * spend * (at + 1)
        out.append((cut, f"Spend 15% less every week until then: {M(cut)}."))
    return [t for _, t in sorted(out, key=lambda x: -x[0])[:3]]
