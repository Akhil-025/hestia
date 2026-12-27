"""
modules/oracle/skills.py

The Oracle's deeper foresight: what goes with your good days once weekends and trends are taken out, what has changed
in your life lately, and self-experiments that can tell cause from coincidence.

All three test against chance by shuffling your own data, and correct for looking at many things at once. Health and
spending are used only as far as the Oracle's settings allow.
"""
from __future__ import annotations

import random
import re
from datetime import date, timedelta
from typing import Any, Optional

import numpy as np

from core.skills import Skills, listed, plural

SKILLS = Skills("oracle")
_NAMES = {"sleep": ("sleep", "h"), "water": ("water", "ml"), "steps": ("steps", ""), "workout": ("exercise", "min"), "mood": ("mood", ""), "focus": ("focus time", "min"), "spending": ("spending", "")}
_WORDS = {"mood": "mood|happ|feel", "sleep": "sleep|slept", "focus": "focus|concentrat|productiv|deep work", "spending": "spend|money", "steps": "step|walk", "workout": "workout|exercise|training", "water": "water|hydrat|drink"}
_ZERO = {"workout", "focus", "spending"}                    # a day without an entry is a day with none


def _series(orc: Any, days: int = 150) -> dict[str, dict[date, float]]:
    """Every daily measure the other modules share.

    Args:
        orc (Any): The Oracle.
        days (int): How far back. Defaults to ``150``.

    Returns:
        dict[str, dict[date, float]]: Name -> day -> value. Habits are named ``habit:...`` and are 0 or 1.
    """
    today, out = orc._today(), {}
    if orc._flag("use_health", True):
        for k, v in (orc.queries.ask("apollo", "daily_metrics", {"days": days}, default=None) or {}).items():
            out[k] = {date.fromisoformat(d): float(x) for d, x in v.items()}
    focus: dict[date, float] = {}
    for s in orc.queries.ask("artemis", "focus_sessions", {"days": days}, default=None) or []:
        d = date.fromisoformat(s["day"])
        focus[d] = focus.get(d, 0.0) + s["minutes"]
    out["focus"] = focus
    if orc._flag("use_spending", False):
        out["spending"] = {date.fromisoformat(d): float(x) for d, x in (orc.queries.ask("pluto", "daily_spending", {"days": days}, default=None) or {}).items()}
    for k in _ZERO & set(out):
        if out[k]:
            d = min(out[k])
            while d < today:                               # today isn't over, so it isn't a zero yet
                out[k].setdefault(d, 0.0)
                d += timedelta(days=1)
    for name, h in (orc.queries.ask("artemis", "habit_history", {}, default=None) or {}).items():
        if h.get("dates") and h.get("since"):
            done, d = set(h["dates"]), max(date.fromisoformat(h["since"]), today - timedelta(days=days))
            row = {}
            while d < today:
                row[d] = float(d.isoformat() in done)
                d += timedelta(days=1)
            if 0.08 < sum(row.values()) / max(1, len(row)) < 0.95:
                out[f"habit:{name}"] = row
    return {k: v for k, v in out.items() if len(v) >= 10}


def _call(name: str) -> str:
    """A measure's name in words.

    Args:
        name (str): The internal name.

    Returns:
        str: The name.
    """
    return name[6:] if name.startswith("habit:") else _NAMES.get(name, (name, ""))[0]


def _say(name: str, x: float) -> str:
    """A value in words.

    Args:
        name (str): The measure.
        x (float): The value.

    Returns:
        str: Such as "7.2 h".
    """
    unit = _NAMES.get(name, ("", ""))[1]
    return (f"{x:.1f}" if name in ("sleep", "mood") else f"{x:,.0f}") + (f" {unit}" if unit else "")


def _ranks(x: np.ndarray) -> np.ndarray:
    """Ranks with ties shared.

    Args:
        x (np.ndarray): Values.

    Returns:
        np.ndarray: Their ranks.
    """
    _, inv, n = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) / 2)[inv]


def real(ps: list[float], rate: float = 0.05) -> list[bool]:
    """Which findings survive when many things are tested at once (Benjamini and Hochberg).

    Args:
        ps (list[float]): P-values.
        rate (float): Share of false alarms to accept. Defaults to ``0.05``.

    Returns:
        list[bool]: One answer for each.
    """
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    last = max((k for k, i in enumerate(order, 1) if ps[i] <= rate * k / len(ps)), default=0)
    ok = set(order[:last])
    return [i in ok for i in range(len(ps))]


def associate(x: dict[date, float], y: dict[date, float], lag: int, rounds: int = 1500, seed: int = 3) -> Optional[dict]:
    """How one measure goes with another once weekends and slow trends are taken out.

    Args:
        x (dict[date, float]): The possible influence.
        y (dict[date, float]): The outcome.
        lag (int): Days from influence to outcome.
        rounds (int): Shuffles. Defaults to ``1500``.
        seed (int): Random seed. Defaults to ``3``.

    Returns:
        Optional[dict]: ``r``, ``p``, ``n`` and the outcome's mean on ``high`` and ``low`` days; None with fewer than 20 days or no variation.
    """
    days = sorted(d for d in y if d - timedelta(days=lag) in x)
    if len(days) < 20:
        return None
    a, b = np.array([x[d - timedelta(days=lag)] for d in days]), np.array([y[d] for d in days])
    if np.unique(a).size < 2 or np.unique(b).size < 2:
        return None
    t = np.array([(d - days[0]).days for d in days], float)
    base = np.column_stack([np.ones(len(days)), t, t ** 2, [d.weekday() >= 5 for d in days]]).astype(float)
    ra, rb = (v - base @ np.linalg.lstsq(base, v, rcond=None)[0] for v in (_ranks(a), _ranks(b)))
    if ra.std() < 1e-9 or rb.std() < 1e-9:
        return None
    r = float(np.corrcoef(ra, rb)[0, 1])
    # Neighbouring days resemble each other, so whole weeks are shifted round instead of single days being shuffled.
    rng, n = np.random.default_rng(seed), len(days)
    hits = 0
    for _ in range(rounds):
        cut = rng.permutation(np.arange(0, n, 5))
        mixed = np.concatenate([ra[c:c + 5] for c in cut])
        hits += abs(np.corrcoef(np.roll(mixed, int(rng.integers(n))), rb)[0, 1]) >= abs(r) - 1e-12
    mid = np.median(a)
    top = a > mid if (a > mid).any() else a >= mid
    return {"r": r, "p": (hits + 1) / (rounds + 1), "n": n, "high": float(b[top].mean()), "low": float(b[~top].mean()) if (~top).any() else float(b.mean()), "split": float(mid)}


def _metric(text: str) -> str:
    """The measure some words mean.

    Args:
        text (str): The words.

    Returns:
        str: The name, or empty.
    """
    return next((k for k, w in _WORDS.items() if re.search(rf"\b(?:{w})", text, re.I)), "")


@SKILLS.add("oracle_drivers", r"what (?:drives|influences|predicts|improves|hurts) my (?P<y>mood|sleep|focus|spending|steps|productivity|concentration)", r"(?:why is|what(?:'s| is) behind) my (?P<y2>mood|sleep|focus|productivity|concentration)(?: (?:so )?(?:low|bad|poor|good|high))?(?: lately)?")
def drivers(orc: Any, text: str, m: dict) -> tuple[str, dict]:
    """What goes with a measure, the same day and the day after.

    Say, for example: "what drives my mood".

    Args:
        orc (Any): The Oracle.
        text (str): The request.
        m (dict): ``y``, the measure.

    Returns:
        tuple[str, dict]: The findings, strongest first.
    """
    want = _metric(m.get("y") or m.get("y2") or text) or "mood"
    if want == "spending" and not orc._flag("use_spending", False):
        raise ValueError("Using your spending is switched off (oracle.use_spending), so I can't look at it")
    data = _series(orc)
    y = data.pop(want, None)
    if not y or len(y) < 20:
        raise ValueError(f"I need at least 20 days of {_call(want)} to look for a pattern; I have {len(y or {})}")
    tested = []
    for k, x in data.items():
        # Sleep is logged in the morning, so last night's sleep already comes before the day; nothing else does.
        for lag in ((0,) if k == "sleep" else (1,) if want == "sleep" else (0, 1)):
            a = associate(x, y, lag)
            if a:
                tested.append({"what": k, "lag": lag, **a})
    if not tested:
        raise ValueError(f"I have {plural(len(y), 'day')} of {_call(want)}, but nothing else logged on the same days to compare it with")
    keep = [t for t, ok in zip(tested, real([t["p"] for t in tested])) if ok]
    best: dict[str, dict] = {}
    for t in sorted(keep, key=lambda t: -abs(t["r"])):
        best.setdefault(t["what"], t)
    lines = []
    if best:
        lines.append(f"What goes with your {_call(want)}, over {plural(len(y), 'day')} and with weekends and trends taken out{' (mood runs from -2 to 2)' if want == 'mood' else ''}:")
        for t in list(best.values())[:5]:
            more = f"on days you do {_call(t['what'])}" if t["what"].startswith("habit:") else f"after more {_call(t['what'])}" if t["lag"] else f"with more {_call(t['what'])}"
            lines.append(f"- {_call(t['what']).capitalize()}: {_call(want)} averages {_say(want, t['high'])} {more}{' the day before' if t['lag'] else ''}, {_say(want, t['low'])} otherwise ({plural(t['n'], 'day')}).")
        lines.append(f"This is a pattern, not proof. To test one: \"start an experiment: {'' if next(iter(best)).startswith('habit:') else 'more '}{_call(next(iter(best)))}, measure {_call(want)}, for 20 days\".")
    else:
        lines.append(f"I compared your {_call(want)} with {listed(sorted({_call(t['what']) for t in tested}))} over {plural(len(y), 'day')}. Nothing stands out clearly from chance, so I won't name a cause.")
    return "\n".join(lines), {"tested": len(tested), "found": list(best.values())}


# ------------------------------------------------------------------ changes
def split(values: np.ndarray, rounds: int = 1000, seed: int = 3) -> Optional[tuple[int, float]]:
    """Where a series changes level, if it does.

    Args:
        values (np.ndarray): The series.
        rounds (int): Shuffles. Defaults to ``1000``.
        seed (int): Random seed. Defaults to ``3``.

    Returns:
        Optional[tuple[int, float]]: The first index of the new level, and the p-value.
    """
    n, edge = len(values), 7
    if n < 2 * edge + 2:
        return None
    v = _ranks(values)
    k = np.arange(edge, n - edge + 1)

    def peak(x: np.ndarray) -> tuple[float, int]:
        """The strongest split.

        Args:
            x (np.ndarray): The series.

        Returns:
            tuple[float, int]: Its strength and place.
        """
        c = np.cumsum(x - x.mean())
        s = np.abs(c[k - 1]) / np.sqrt(k * (n - k) / n)
        i = int(np.argmax(s))
        return float(s[i]), int(k[i])
    top, at = peak(v)
    rng, hits = np.random.default_rng(seed), 0
    blocks = np.arange(0, n, 3)
    for _ in range(rounds):
        hits += peak(np.concatenate([v[b:b + 3] for b in rng.permutation(blocks)]))[0] >= top
    return at, (hits + 1) / (rounds + 1)


@SKILLS.add("oracle_changes", r"what(?:'s| has| is) (?:changed|changing|different)(?: in my (?:life|routine|numbers|habits))? (?:lately|recently|this month|in the last (?:month|weeks))", r"(?:find|spot|show me) (?:any )?(?:shifts|changes|anomalies|breaks) in my (?:life|routine|data|numbers)")
def changes(orc: Any, text: str, m: dict) -> tuple[str, dict]:
    """Measures that moved to a new level in the last months, and since when.

    Say, for example: "what has changed in my life lately".

    Args:
        orc (Any): The Oracle.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The changes, most recent first.
    """
    rows, today = [], orc._today()
    for k, s in _series(orc, 100).items():
        days = sorted(s)
        got = split(np.array([s[d] for d in days]))
        if got:
            i, p = got
            a, b = (np.mean([s[d] for d in part]) for part in (days[:i], days[i:]))
            rows.append({"what": k, "since": days[i], "p": p, "before": float(a), "after": float(b)})
    if not rows:
        raise ValueError("I need about three weeks of something logged daily (sleep, mood, habits, focus) before I can see a change")
    found = [r for r, ok in zip(rows, real([r["p"] for r in rows])) if ok and abs(r["after"] - r["before"]) > 0.08 * max(abs(r["before"]), abs(r["after"]), 0.2)]
    found.sort(key=lambda r: r["since"], reverse=True)
    if not found:
        return f"No clear change in {listed([_call(r['what']) for r in rows])} over the last {plural(100, 'day')}. The ups and downs look like your normal ones.", {"changes": []}
    lines = ["These moved to a new level:"]
    for r in found[:8]:
        a, b = (f"{x:.0%} of days" if r["what"].startswith("habit:") else _say(r["what"], x) for x in (r["before"], r["after"]))
        lines.append(f"- {_call(r['what']).capitalize()}: from {a} to {b} since about {r['since'].day} {r['since']:%B}.")
    near = [r for r in found if abs((r["since"] - found[0]["since"]).days) <= 5]
    if len(near) > 1:
        lines.append(f"{listed([_call(r['what']) for r in near]).capitalize()} changed at about the same time, so one event may be behind them.")
    return "\n".join(lines), {"changes": [{**r, "since": r["since"].isoformat()} for r in found], "as_of": today.isoformat()}


# ------------------------------------------------------------------ experiments
def schedule(start: date, days: int, seed: int) -> dict[str, int]:
    """Random on and off days, one of each in every pair, so that weekends and trends can't favour either.

    Args:
        start (date): The first day.
        days (int): How long; made even.
        seed (int): Random seed.

    Returns:
        dict[str, int]: ISO day -> 1 or 0.
    """
    rng, out = random.Random(seed), {}
    for i in range(0, days - days % 2, 2):
        first = rng.randint(0, 1)
        out[(start + timedelta(days=i)).isoformat()] = first
        out[(start + timedelta(days=i + 1)).isoformat()] = 1 - first
    return out


def outcome(plan: dict[str, int], skipped: list[str], y: dict[date, float], lag: int) -> Optional[dict]:
    """The effect in a finished or running experiment.

    Args:
        plan (dict[str, int]): The schedule.
        skipped (list[str]): Days that didn't go to plan.
        y (dict[date, float]): The measure.
        lag (int): Days until the measure shows the day's effect.

    Returns:
        Optional[dict]: ``effect`` (on minus off), ``p``, ``pairs``, ``on``, ``off`` and a 90% range ``low`` to ``high``; None with fewer than four complete pairs.
    """
    days = sorted(plan)
    diffs, on, off = [], [], []
    for a, b in zip(days[::2], days[1::2]):
        v = [y.get(date.fromisoformat(d) + timedelta(days=lag)) for d in (a, b)]
        if a in skipped or b in skipped or None in v:
            continue
        x, z = (v[0], v[1]) if plan[a] else (v[1], v[0])
        diffs.append(x - z)
        on.append(x)
        off.append(z)
    if len(diffs) < 4:
        return None
    d, rng = np.array(diffs), np.random.default_rng(1)
    signs = np.array([[1 if i >> j & 1 else -1 for j in range(len(d))] for i in range(2 ** len(d))]) if len(d) <= 12 else rng.choice([-1, 1], (8000, len(d)))
    p = float((np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12).mean())
    boot = rng.choice(d, (4000, len(d))).mean(axis=1)
    return {"effect": float(d.mean()), "p": p, "pairs": len(d), "on": float(np.mean(on)), "off": float(np.mean(off)), "low": float(np.percentile(boot, 5)), "high": float(np.percentile(boot, 95))}


def _running(orc: Any) -> Optional[dict]:
    """The experiment under way, or the latest.

    Args:
        orc (Any): The Oracle.

    Returns:
        Optional[dict]: The experiment.
    """
    rows = orc.store.experiments()
    return next((r for r in rows if r["state"] == "running"), rows[0] if rows else None)


@SKILLS.add("oracle_experiment", r"(?:start|run|set up|begin) (?:an? )?(?:self[- ])?experiment\s*[:,]\s*(?P<what>.+?)\s*,?\s*(?:and )?(?:measur\w*|track\w*|watch\w*|to see (?:if it (?:helps|affects|changes)|the effect on))\s+(?:my )?(?P<y>\w+(?: \w+)?)(?:\s*,?\s*(?:for|over) (?P<n>\d+) (?P<u>days?|weeks?))?",
            r"(?:what (?:should|do) i do today (?:for|in)|what(?:'s| is) today in) my (?:self[- ])?(?P<today>experiment)", r"(?P<skip>(?:i )?(?:didn't (?:follow|stick to|do)|skipped|missed) (?:the|my) experiment)(?: (?P<which>today|yesterday))?", r"(?P<stop>stop|end|cancel) (?:the|my) experiment")
def experiment(orc: Any, text: str, m: dict) -> tuple[str, dict]:
    """Start a self-experiment, ask what today is, record a day that failed, or stop.

    Say, for example: "start an experiment: no coffee after 2 pm, measure sleep, for 20 days".

    Args:
        orc (Any): The Oracle.
        text (str): The request.
        m (dict): ``what``, ``y``, ``n`` and ``u`` to start one.

    Returns:
        tuple[str, dict]: The reply.
    """
    today, now = orc._today(), _running(orc)
    live = now if now and now["state"] == "running" else None
    if m.get("what"):
        if live:
            raise ValueError(f"You already have one running ({live['what']}). Two at once would blur each other. \"Stop my experiment\" ends it")
        if re.search(r"\b(?:medicin|medicat|insulin|pill|tablet|dose|antidepress|fast(?:ing)?|not eating|no food)", m["what"], re.I):
            raise ValueError("I won't set up an experiment with medicine or with not eating. That belongs with your doctor")
        y = _metric(m["y"])
        if not y or y == "spending" and not orc._flag("use_spending", False):
            raise ValueError("I can measure sleep, mood, focus, steps, water or exercise, because those are logged every day")
        if not orc._flag("use_health", True) and y != "focus":
            raise ValueError("Using your health logs is switched off (oracle.use_health), so I can only measure focus")
        n = int(m.get("n") or 20) * (7 if (m.get("u") or "d")[0].lower() == "w" else 1)
        if not 10 <= n <= 120:
            raise ValueError("Choose 10 to 120 days. About 20 is a good start; small effects need more")
        plan = schedule(today + timedelta(days=1), n, today.toordinal())
        num = orc.store.add_experiment(m["what"].strip(), y, plan)
        first = plan[(today + timedelta(days=1)).isoformat()]
        return (f"Experiment {num}: \"{m['what'].strip()}\", measured by your {_call(y)}, for {plural(len(plan), 'day')} from tomorrow. I drew half of the days at random to do it, and the rest are for comparison. Tomorrow is {'a day to do it' if first else 'a comparison day: leave it out'}.\n"
                f"Each day ask \"what should I do today in my experiment\", and log your {_call(y)} daily. If a day goes wrong, say \"I didn't follow my experiment today\"."), {"id": num, "schedule": plan}
    if live is None:
        raise ValueError("No experiment is running. Start one: \"start an experiment: no coffee after 2 pm, measure sleep, for 20 days\"")
    if m.get("stop"):
        orc.store.update_experiment(live["id"], state="stopped")
        return f"Stopped \"{live['what']}\". \"How is my experiment going\" still shows what it found.", {"id": live["id"]}
    if m.get("skip"):
        d = (today - timedelta(days=(m.get("which") or "").lower() == "yesterday")).isoformat()
        orc.store.update_experiment(live["id"], skipped=[*live["skipped"], d])
        return "Noted. I'll leave that pair of days out; honest gaps are better than wrong data.", {"id": live["id"]}
    t = live["schedule"].get(today.isoformat())
    left = sum(d >= today.isoformat() for d in live["schedule"])
    if t is None:
        return (f"\"{live['what']}\" starts tomorrow." if left else f"\"{live['what']}\" is over. Ask \"how did my experiment go\"."), {"id": live["id"]}
    return f"Today: {'do it' if t else 'leave it out, for comparison'} (\"{live['what']}\"). {plural(left - 1, 'day')} to go after today.", {"today": t, "id": live["id"]}


@SKILLS.add("oracle_experiment_result", r"how (?:is|did|was) my (?:self[- ])?experiment(?: (?:going|go|doing|turn out))?", r"(?:show |what are )?(?:the |my )?(?:results? of (?:my |the )?experiment|experiment results?)")
def experiment_result(orc: Any, text: str, m: dict) -> tuple[str, dict]:
    """What a self-experiment shows.

    Say, for example: "how is my experiment going".

    Args:
        orc (Any): The Oracle.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The result, with how sure it is.
    """
    e = _running(orc)
    if e is None:
        raise ValueError("You haven't run an experiment yet. Start one: \"start an experiment: no coffee after 2 pm, measure sleep, for 20 days\"")
    y = _series(orc, 200).get(e["metric"], {})
    r = outcome(e["schedule"], e["skipped"], y, 1 if e["metric"] == "sleep" else 0)
    today = orc._today().isoformat()
    left, name = sum(d > today for d in e["schedule"]), _call(e["metric"])
    if r is None:
        raise ValueError(f"\"{e['what']}\" has too few complete pairs of days with your {name} logged so far. I need at least four" + (f"; {plural(left, 'day')} to go" if left else ""))
    if not left and e["state"] == "running":
        orc.store.update_experiment(e["id"], state="done")
    sure = "That is unlikely to be chance" if r["p"] < 0.05 else "That could still be chance" if r["p"] < 0.2 else "That is well within chance, so I see no effect"
    lines = [f"\"{e['what']}\": {name} averaged {_say(e['metric'], r['on'])} on the days you did it and {_say(e['metric'], r['off'])} on the others, a difference of {r['effect']:+.2g} (probably between {r['low']:+.2g} and {r['high']:+.2g}).",
             f"{sure} (it would happen {r['p']:.0%} of the time without any effect, over {plural(r['pairs'], 'pair')} of days)."]
    if left:
        lines.append(f"{plural(left, 'day')} to go. Finish before you decide: early results swing a lot.")
    else:
        lines.append("Because the days were drawn at random, this can speak for cause, for you and in this period. You knew which day was which, which can colour a feeling like mood.")
    return "\n".join(lines), r
