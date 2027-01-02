"""
modules/pluto/money_skills.py

Compares your bank statement with what you logged, shows everything about your money at a glance, and keeps an eye on
subscriptions: what they cost a year, which became dearer and which came twice.
"""
from __future__ import annotations

import csv
import io
import re
import statistics
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Optional

from core.book import book
from core.crypto_store import decrypt_text
from core.local_files import need
from core.skills import Skills, confirm, listed, plural

SKILLS = Skills("pluto")
_DATE = ("%d/%m/%Y", "%d-%m-%Y", "%d/%m/%y", "%d-%m-%y", "%Y-%m-%d", "%d %b %Y", "%d-%b-%Y", "%d-%b-%y", "%d %b %y", "%d.%m.%Y", "%d %B %Y")


def when(s: Any) -> Optional[date]:
    """A date as Indian banks write it.

    Args:
        s (Any): The cell.

    Returns:
        Optional[date]: The date, or None.
    """
    if isinstance(s, datetime):
        return s.date()
    t = re.split(r"\s+\d{1,2}:|T\d", str(s or "").strip())[0]
    for f in _DATE:
        try:
            return datetime.strptime(t, f).date()
        except ValueError:
            continue
    return None


def money(s: Any) -> Optional[float]:
    """An amount.

    Args:
        s (Any): The cell, such as "1,234.50 Dr".

    Returns:
        Optional[float]: The amount without its sign, or None.
    """
    t = re.sub(r"[₹,\s]|rs\.?|inr|\(?(?:dr|cr)\.?\)?", "", str(s if s is not None else ""), flags=re.I)
    try:
        return abs(float(t)) if t else None
    except ValueError:
        return None


def statement(path: Path) -> list[dict]:
    """The payments in a bank or card statement.

    Args:
        path (Path): A .csv or .xlsx file as downloaded from the bank.

    Returns:
        list[dict]: ``day``, ``what``, ``amount`` and ``out`` (True for money that left).

    Raises:
        ValueError: When the columns can't be recognised.
    """
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        import openpyxl
        rows = [list(r) for r in openpyxl.load_workbook(path, data_only=True, read_only=True).worksheets[0].iter_rows(values_only=True)]
    else:
        raw = path.read_text(encoding="utf-8-sig", errors="replace")
        try:
            how: Any = csv.Sniffer().sniff("\n".join(raw.splitlines()[-30:]), ",;\t|")
        except csv.Error:
            how = csv.excel
        rows = list(csv.reader(io.StringIO(raw), how))
    head = next((i for i, r in enumerate(rows[:60]) if sum(bool(re.search(r"date|narration|description|particular|debit|withdraw|credit|deposit|amount|balance", str(c or ""), re.I)) for c in r) >= 3), None)
    if head is None:
        raise ValueError(f"I don't recognise the columns in {path.name}. I need a date, a description and an amount")
    names = [str(c or "").strip().lower() for c in rows[head]]

    def at(rx: str) -> Optional[int]:
        """The column with a heading.

        Args:
            rx (str): What the heading looks like.

        Returns:
            Optional[int]: Its place.
        """
        return next((i for i, n in enumerate(names) if re.search(rx, n)), None)
    d, w = at(r"^(?:txn|transaction|tran|posting)?\.? ?date|date"), at(r"narration|description|particular|details|remarks|merchant")
    dr, cr, am, kind = at(r"debit|withdraw|paid out"), at(r"credit(?! card)|deposit|paid in"), at(r"amount|amt"), at(r"dr ?/ ?cr|cr ?/ ?dr|^type$|transaction type")
    if d is None or w is None or dr is None and am is None:
        raise ValueError(f"I need a date, a description and an amount in {path.name}; I see {listed([n for n in names if n][:10])}")
    out = []
    for r in rows[head + 1:]:
        r = list(r) + [None] * (len(names) - len(r))
        day = when(r[d])
        if day is None:
            continue
        if dr is not None and dr != cr:
            a, b = money(r[dr]), money(r[cr]) if cr is not None else None
            v, gone = (a, True) if a else (b, False)
        else:
            v = money(r[am])                                                       # type: ignore[index]
            s = f"{r[am]} {r[kind] if kind is not None else ''}".lower()           # type: ignore[index]
            gone = not re.search(r"\bcr\b|cr\.?\)?\s*$|credit", s) if re.search(r"\bdr\b|\bcr\b|dr\.?\s*$|cr\.?\s*$|debit|credit", s) else str(r[am]).strip().startswith(("-", "(")) or not any(str(x[am] or "").strip().startswith(("-", "(")) for x in rows[head + 1:] if len(x) > am)           # type: ignore[index, operator]
        if v:
            out.append({"day": day, "what": " ".join(str(r[w] or "").split()), "amount": round(v, 2), "out": gone})
    if not out:
        raise ValueError(f"There are no payments in {path.name}")
    return sorted(out, key=lambda x: x["day"])


def shop(what: str) -> str:
    """The name of who was paid, out of a bank's description.

    Args:
        what (str): Such as "UPI-SWIGGY-swiggy@icici-4123 PAYMENT".

    Returns:
        str: Such as "swiggy".
    """
    t = re.sub(r"\S+@\S+|\b(?=\w*\d)\w+\b|[^\w\s&]", " ", what.lower())
    words = [w for w in t.split() if w not in {"upi", "pos", "neft", "imps", "rtgs", "ach", "nach", "ecom", "ecs", "si", "payment", "to", "from", "by", "txn", "ref", "no", "dr", "cr", "transfer", "purchase", "debit", "card", "mumbai", "bangalore", "bengaluru", "pune", "delhi", "in", "ind", "india", "ltd", "pvt", "limited", "private", "com", "www", "for", "the", "of", "autopay", "mandate"} and len(w) > 1]
    return " ".join(words[:2])


def match(bank: list[dict], mine: list[dict]) -> tuple[list[tuple[dict, dict]], list[dict], list[dict]]:
    """Pair what the bank saw with what you logged: same amount, at most four days apart, nearest and best named first.

    Args:
        bank (list[dict]): Money that left, from ``statement``.
        mine (list[dict]): Your entries, in the same form.

    Returns:
        tuple[list[tuple[dict, dict]], list[dict], list[dict]]: Pairs, only at the bank, only in your entries.
    """
    by: dict[float, list[int]] = defaultdict(list)
    for j, x in enumerate(mine):
        by[round(x["amount"], 2)].append(j)
    ties = []
    for i, b in enumerate(bank):
        for j in by.get(round(b["amount"], 2), []) + ([k for k in by.get(float(round(b["amount"])), [])] if b["amount"] != round(b["amount"]) else []):
            gap = abs((b["day"] - mine[j]["day"]).days)
            if gap <= 4:
                same = bool(set(re.findall(r"[a-z]{3,}", b["what"].lower())) & set(re.findall(r"[a-z]{3,}", mine[j]["what"].lower())))
                ties.append((gap - 3 * same, i, j))
    got_b: dict[int, int] = {}
    got_m: set[int] = set()
    for _, i, j in sorted(ties):
        if i not in got_b and j not in got_m:
            got_b[i] = j
            got_m.add(j)
    return [(bank[i], mine[j]) for i, j in got_b.items()], [b for i, b in enumerate(bank) if i not in got_b], [x for j, x in enumerate(mine) if j not in got_m]


def logged(pl: Any, a: date, b: date) -> list[dict]:
    """Your entries between two days.

    Args:
        pl (Any): Pluto.
        a (date): From.
        b (date): To, included.

    Returns:
        list[dict]: ``day``, ``what``, ``amount`` and ``category``.
    """
    return [{"day": date.fromisoformat(r["logged_at"][:10]), "what": decrypt_text(r["description"]) or "", "amount": float(r["amount"]), "category": r["category"]} for r in pl.everyday.db.get_expenses_between(a.isoformat(), (b + timedelta(days=1)).isoformat())]


@SKILLS.add("pluto_reconcile", r"(?:reconcile|compare|match|check|import) (?:my |the )?(?:expenses|spending|entries|log|bank statement|card statement|credit card statement|statement|transactions)\b(?P<rest>.*\.(?:csv|xlsx?)\b.*)")
def reconcile(pl: Any, text: str, m: dict) -> Any:
    """Compare a bank statement with your entries, and add what you forgot after a yes.

    Say, for example: "reconcile my expenses with statement.csv".

    Args:
        pl (Any): Pluto.
        text (str): The request with the file's name.
        m (dict): Unused.

    Returns:
        Any: The differences with a question, or what was added.
    """
    p = need(text if not m.get("file") else f'"{m["file"]}"', (".csv", ".xlsx"), "statement")
    rows = statement(p)
    gone = [r for r in rows if r["out"]]
    a, b, M = rows[0]["day"], rows[-1]["day"], pl.everyday._m
    pairs, new, only = match(gone, [r for r in logged(pl, a - timedelta(days=4), b + timedelta(days=4))])
    only = [r for r in only if a <= r["day"] <= b and r["category"].lower() != "cash"]
    if m.get("sure"):
        for r in new:
            words = shop(r["what"]) or r["what"][:40]
            cat = guess(words + " " + r["what"])
            pl.everyday.db.log_expense(r["amount"], words, cat, f"{r['day'].isoformat()} 06:30:00")
        book("pluto").put("statement", p.name, first=a.isoformat(), last=b.isoformat(), added=len(new))
        return f"I added {plural(len(new), 'payment')}, {M(sum(r['amount'] for r in new))} in total. Tell me if a category is wrong.", {"added": len(new)}
    twice = [(x, y) for i, x in enumerate(gone) for y in gone[i + 1:i + 6] if x["amount"] == y["amount"] and shop(x["what"]) and shop(x["what"]) == shop(y["what"]) and (y["day"] - x["day"]).days <= 1 and x["amount"] >= 100]
    said = [f"{p.name}, {a:%d %b} to {b:%d %b}: {plural(len(gone), 'payment')} of {M(sum(r['amount'] for r in gone))}, and {M(sum(r['amount'] for r in rows if not r['out']))} came in.", f"{len(pairs)} match what you logged."]
    if new:
        said.append(f"{plural(len(new), 'payment')} of {M(sum(r['amount'] for r in new))} you haven't logged: " + "; ".join(f"{r['day']:%d %b} {M(r['amount'])} {(shop(r['what']) or r['what'][:30])}" for r in sorted(new, key=lambda r: -r["amount"])[:8]) + ("; ..." if len(new) > 8 else "") + ".")
    if only:
        said.append(f"{plural(len(only), 'entry', 'entries')} of yours {'is' if len(only) == 1 else 'are'} not in the statement (cash, another account, or a wrong amount): " + "; ".join(f"{r['day']:%d %b} {M(r['amount'])} {r['what'][:30]}" for r in only[:6]) + ".")
    if twice:
        said.append("Possibly paid twice: " + "; ".join(f"{M(x['amount'])} to {shop(x['what'])} on {x['day']:%d %b}" for x, _ in twice[:4]) + ".")
    data = {"matched": len(pairs), "missing": [{**r, "day": r["day"].isoformat()} for r in new], "extra": len(only), "twice": len(twice)}
    if not new:
        return "\n".join(said), data
    return {**confirm("pluto_reconcile", {"file": str(p)}, "\n".join(said) + f"\nShall I log the {len(new)} missing?", f"log {len(new)} missing payments"), "data": {**data, "status": "confirm"}}


def guess(words: str) -> str:
    """A category from the name of a shop.

    Args:
        words (str): The name.

    Returns:
        str: The category; "Other" when nothing fits.
    """
    for k, rx in {"Food": r"swiggy|zomato|restaurant|cafe|hotel|food|domino|pizza|kfc|mcdonald|burger|bakery|chai|starbucks", "Groceries": r"blinkit|zepto|bigbasket|dmart|grocer|kirana|supermarket|instamart|milk|reliance fresh", "Transport": r"uber|ola|rapido|metro|irctc|petrol|fuel|hpcl|bpcl|iocl|parking|fastag|redbus|indian ?oil",
                  "Bills": r"electric|msedcl|mahadiscom|jio|airtel|vodafone|bsnl|broadband|gas|water|recharge|insurance|lic\b", "Entertainment": r"netflix|spotify|prime|hotstar|youtube|bookmyshow|pvr|inox|steam", "Shopping": r"amazon|flipkart|myntra|ajio|meesho|decathlon|croma|nykaa", "Health": r"pharma|medic|apollo|hospital|clinic|1mg|pharmeasy|lab\b", "Education": r"college|university|course|udemy|coursera|book|exam|fee"}.items():
        if re.search(rf"\b(?:{rx})", words.lower()):
            return k
    return "Other"


def subscriptions(rows: list[dict], today: date) -> list[dict]:
    """Payments that come back in the same rhythm.

    Args:
        rows (list[dict]): ``day``, ``what`` and ``amount``.
        today (date): The day that counts as today.

    Returns:
        list[dict]: ``name``, ``every`` (days), ``amount``, ``year`` (a year's cost), ``before`` (the earlier price if it rose), ``next`` and ``ended``.
    """
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if k := shop(r["what"]) or r["what"].lower().strip():
            by[k].append(r)
    out = []
    for k, v in by.items():
        v.sort(key=lambda r: r["day"])
        days = sorted({r["day"] for r in v})
        gaps = [(b - a).days for a, b in zip(days, days[1:])]
        if len(days) < (2 if gaps and gaps[0] > 300 else 3):
            continue
        g = statistics.median(gaps)
        rhythm = next((n for n, lo, hi in ((7, 6, 8), (30, 26, 33), (91, 85, 97), (365, 350, 380)) if lo <= g <= hi), None)
        near = sum(abs(x - g) <= max(3, 0.12 * g) for x in gaps) / len(gaps)
        last = v[-1]["amount"]
        same = sum(abs(r["amount"] - statistics.median(x["amount"] for x in v[max(0, i - 2):i + 3])) <= 0.03 * r["amount"] for i, r in enumerate(v)) / len(v)
        if rhythm is None or near < 0.7 or same < 0.6:
            continue
        old = next((r["amount"] for r in reversed(v[:-1]) if r["amount"] < last * 0.98), None)
        out.append({"name": k, "every": rhythm, "amount": last, "year": round(last * 365 / rhythm, 2), "before": old if old and all(r["amount"] >= old * 0.98 for r in v) else None, "next": (days[-1] + timedelta(days=rhythm)).isoformat(), "ended": (today - days[-1]).days > 1.5 * rhythm})
    return sorted(out, key=lambda r: (r["ended"], -r["year"]))


@SKILLS.add("pluto_subscriptions", r"(?:show|list|check|what are|find|review)(?: me)? (?:all )?my subscriptions", r"(?:which|what) subscriptions (?:got (?:dearer|more expensive)|can i cancel|am i not using)", r"i (?:still use|don't use|never use|stopped using) (?P<n>.+)")
def subscription_review(pl: Any, text: str, m: dict) -> tuple[str, dict]:
    """What you pay regularly, what became dearer, and what you said you don't use.

    Say, for example: "review my subscriptions".

    Args:
        pl (Any): Pluto.
        text (str): The request.
        m (dict): ``n``, a subscription you do or don't use.

    Returns:
        tuple[str, dict]: The list.

    Raises:
        ValueError: When there is none.
    """
    today, M = pl.everyday._today(), pl.everyday._m
    subs = subscriptions(logged(pl, today - timedelta(days=800), today), today)
    use = {r["name"].lower(): r["used"] for r in book("pluto").all("subscription")}
    if m.get("n"):
        hit = next((s for s in subs if m["n"].lower() in s["name"] or s["name"] in m["n"].lower()), None)
        if hit is None:
            raise ValueError(f"I see no regular payment to {m['n']}")
        yes = bool(re.search(r"still use", text, re.I))
        book("pluto").put("subscription", hit["name"], used=yes)
        return ("Noted; I'll leave it out of the suggestions." if yes else f"{hit['name'].capitalize()} costs {M(hit['year'])} a year. Cancel it in its own app or website before {date.fromisoformat(hit['next']):%d %B}, when it renews. I can't cancel it for you."), hit
    live = [s for s in subs if not s["ended"]]
    if not live:
        raise ValueError("I see no regular payments in your entries yet. With a few months logged, or a bank statement imported, I can find them")
    word = {7: "week", 30: "month", 91: "quarter", 365: "year"}
    lines = [f"- {s['name'].capitalize()}: {M(s['amount'])} a {word[s['every']]}, {M(s['year'])} a year, next around {date.fromisoformat(s['next']):%d %b}" + (f". It was {M(s['before'])} before" if s["before"] else "") + ("; you said you don't use it" if use.get(s["name"]) is False else "") for s in live]
    return f"{plural(len(live), 'regular payment')}, together {M(sum(s['year'] for s in live))} a year:\n" + "\n".join(lines) + "\nI can't see whether you use something; tell me \"I don't use ...\" and I'll keep reminding you what it costs.", {"subscriptions": live}


@SKILLS.add("pluto_dashboard", r"(?:show|open|give)(?: me)? (?:my |the )?(?:money|finance|financial|finances) (?:dashboard|overview|picture|at a glance)", r"(?:how (?:am i|are my finances) doing (?:financially|with money)|how are my finances)")
def dashboard(pl: Any, text: str, m: dict) -> tuple[str, dict]:
    """Income, spending, budgets, bills, debts and wealth in one answer.

    Say, for example: "show my money dashboard".

    Args:
        pl (Any): Pluto.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The overview.

    Raises:
        ValueError: When nothing is known yet.
    """
    ev = pl.everyday
    db, today, M = ev.db, ev._today(), ev._m
    first = today.replace(day=1)
    now = logged(pl, first, today)
    prev = (first - timedelta(days=1)).replace(day=1)
    before = [r for r in logged(pl, prev, first - timedelta(days=1)) if r["day"].day <= today.day]
    income, saved, loans, bills = ev._setting("monthly_income"), ev._setting("liquid_savings"), db.get_loans(), db.get_bills()
    if not now and not income and not loans and not bills and saved is None and not logged(pl, today - timedelta(days=400), today):      # on the 1st this month is still empty
        raise ValueError("I know nothing about your money yet. Start with \"my monthly income is 85000\" or \"spent 250 on lunch\"")
    spent, past = sum(r["amount"] for r in now), sum(r["amount"] for r in before)
    by: dict[str, float] = defaultdict(float)
    for r in now:
        by[r["category"]] += r["amount"]
    lines = [f"- This month: {M(spent)} spent" + (f" of {M(income)} income" if income else "") + (f"; {'more' if spent > past else 'less'} than the {M(past)} by this day last month" if past else "") + "."]
    if by:
        lines.append("- Most on " + listed([f"{k} {M(v)}" for k, v in sorted(by.items(), key=lambda x: -x[1])[:3]]) + ".")
    over = [(k, by.get(k, 0), v) for k, v in db.get_budgets().items() if by.get(k, 0) > v * min(1, today.day / 30 + 0.15)]
    if over:
        lines.append("- Ahead of budget: " + listed([f"{k} ({M(a)} of {M(b)})" for k, a, b in over[:4]]) + ".")
    due = [b for b in bills if b["paid_month"] != today.strftime("%Y-%m")]
    if due:
        lines.append(f"- Still to pay this month: {listed([b['name'] + ' ' + M(float(b['amount'])) for b in due[:5]])}.")
    if loans:
        lines.append(f"- Debts: {M(sum(float(x['balance']) for x in loans))}, instalments {M(db.total_loan_emi())} a month.")
    put = sum(float(i["quantity"] or 0) * float(i["buy_price"] or 0) for i in db.get_investments())
    if saved is not None or put:
        lines.append("- You have " + listed(([f"{M(saved)} in savings"] if saved is not None else []) + ([f"{M(put)} put into investments (at the price you paid)"] if put else [])) + ".")
    subs = [s for s in subscriptions(logged(pl, today - timedelta(days=400), today), today) if not s["ended"]]
    if subs:
        lines.append(f"- {plural(len(subs), 'regular payment')} cost{'s' if len(subs) == 1 else ''} {M(sum(s['year'] for s in subs))} a year.")
    return "Your money today:\n" + "\n".join(lines), {"spent": spent, "before": past, "categories": dict(by), "due": len(due)}
