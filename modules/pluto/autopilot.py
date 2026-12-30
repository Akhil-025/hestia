"""
modules/pluto/autopilot.py

Autopilot proposals. Pluto looks at your money once a day and *proposes*
plans you can approve or ignore; it never moves money or changes anything
by itself, and a proposal only ever contains steps that the autonomy policy
would still ask about when they run.

What it proposes:

* **Sweep the surplus.** In the first days of a month, when last month's
  budgets ended with money unspent and a savings target is behind, record
  that amount against the target that needs it most (you move the money
  yourself; this keeps the target honest).
* **Bill reminders.** A bill due within five days with no reminder yet gets
  a proposed reminder the day before.
* **Price rises.** A subscription whose latest charge went up gets a
  proposed reminder to review it.

Each proposal is made once (remembered in Pluto's alert log).
"""
from __future__ import annotations

from core.money import money as _money

from datetime import date, timedelta
from typing import Any


def _last_month(today: date) -> tuple[str, str]:
    """First day of last month and of this month, as ISO dates.

    Args:
        today (date): The day that counts as today.

    Returns:
        tuple[str, str]: ``(start, end)`` of last month (end exclusive).
    """
    first = today.replace(day=1)
    prev = (first - timedelta(days=1)).replace(day=1)
    return prev.isoformat(), first.isoformat()


def proposals(engine: Any, today: date) -> list[dict]:
    """Work out what to propose today.

    Args:
        engine (Any): PlutoEngine.
        today (date): The day that counts as today.

    Returns:
        list[dict]: Proposals with ``key`` (for once-only), ``title``, ``why`` and ``steps``.
    """
    out: list[dict] = []
    # 1. Sweep last month's unspent budget into the target that is furthest behind.
    if today.day <= 5:
        try:
            budgets = engine.pf_manager.db.get_budgets()
            start, end = _last_month(today)
            rows = engine.pf_manager.db.get_expenses_between(start, end)
        except Exception:
            budgets, rows = {}, []
        if budgets:
            spent: dict[str, float] = {}
            for r in rows:
                c = (r.get("category") or "other").lower()
                spent[c] = spent.get(c, 0.0) + float(r.get("amount") or 0.0)
            surplus = sum(max(0.0, float(lim) - spent.get(cat.lower(), 0.0)) for cat, lim in budgets.items())
            if surplus >= 500:
                from .wealth import goal_requirement
                behind = []
                for g in engine.wealth.db.get_goals():
                    try:
                        q = goal_requirement(g, today)
                    except Exception:
                        continue
                    if q["progress"] < 1.0:
                        behind.append((q["progress"], g["name"]))
                if behind:
                    name = sorted(behind)[0][1]
                    amount = round(surplus / 100) * 100
                    out.append({"key": f"autopilot:sweep:{start[:7]}",
                                "title": f"Put last month's unspent {_money(amount)} towards {name}",
                                "why": f"Your budgets ended {start[:7]} with about {_money(amount)} unspent.",
                                "steps": [{"intent": "pluto_target_contribute",
                                           "args": {"name": name, "amount": amount}}]})
    # 2. A reminder the day before each bill due soon.
    try:
        bills = engine.query_bills_due({"days": 5})
    except Exception:
        bills = []
    for b in bills:
        due = date.fromisoformat(b["due"])
        when = max(today, due - timedelta(days=1))
        out.append({"key": f"autopilot:bill:{b['name'].lower()}:{b['due']}",
                    "title": f"Remind me to pay {b['name']}",
                    "why": f"{b['name']} is due on {due:%d %b}.",
                    "steps": [{"intent": "set_reminder",
                               "args": {"task": f"pay {b['name']}", "due": f"{when.isoformat()}T18:00:00"}}]})
    # 3. Review a subscription whose price went up.
    try:
        recurring = engine.planner._recurring(today)
    except Exception:
        recurring = []
    for r in recurring:
        if r.get("active") and r.get("price_changed") and float(r.get("latest_amount") or 0) > float(r.get("typical_amount") or 0):
            when = today + timedelta(days=1)
            out.append({"key": f"autopilot:price:{str(r.get('description')).lower()}:{r.get('latest_amount')}",
                        "title": f"Review the {r['description']} subscription",
                        "why": f"It went up to {_money(r['latest_amount'])} from about {_money(r['typical_amount'])}.",
                        "steps": [{"intent": "set_reminder",
                                   "args": {"task": f"review the {r['description']} subscription (price went up)",
                                            "due": f"{when.isoformat()}T18:00:00"}}]})
    return out


def run(engine: Any, today: date) -> int:
    """Make today's new proposals (each only once).

    Args:
        engine (Any): PlutoEngine.
        today (date): The day that counts as today.

    Returns:
        int: How many proposals were made.
    """
    db = engine.wealth.db
    made = 0
    for p in proposals(engine, today):
        if db.alert_already_sent(p["key"]):
            continue
        if engine.actions.propose(p["title"], p["steps"]):
            db.mark_alert_sent(p["key"])
            made += 1
    return made
