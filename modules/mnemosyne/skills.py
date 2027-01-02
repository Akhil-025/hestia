"""
modules/mnemosyne/skills.py

Mnemosyne's deeper abilities: a study plan that aims at an exam day with a model of forgetting, and a map of what you
know with its centres, clusters and bridges.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import date
from typing import Any

from core.skills import Skills, listed, plural
from core.skills import day as coming

SKILLS = Skills("mnemosyne")
_PASS = 0.85


def recall(stability: float, days: float) -> float:
    """The chance of still knowing something.

    Args:
        stability (float): Days after which it is 90%.
        days (float): Days since the last review.

    Returns:
        float: From 0 to 1, on the power curve that fits human forgetting better than an exponential.
    """
    return (1 + 19 / 81 * max(0.0, days) / max(0.1, stability)) ** -0.5


def strengthen(stability: float, days: float, ease: float) -> float:
    """How long a memory lasts after another successful review.

    Args:
        stability (float): Before the review.
        days (float): Days since the last one.
        ease (float): The card's ease, 1.3 to about 3.

    Returns:
        float: The new stability. Reviewing something still fresh adds little; waiting until it fades adds most.
    """
    return stability * (1 + (ease - 0.7) * 1.9 * (1 - recall(stability, days)) * 10 * stability ** -0.12)


def exam_plan(cards: list[dict], days: int, per_day: int) -> dict:
    """Choose which cards to review on which day so that most are known on the exam day.

    Args:
        cards (list[dict]): ``key``, ``stability``, ``age`` (days since the last review) and ``ease``.
        days (int): Days until the exam.
        per_day (int): Most reviews a day.

    Returns:
        dict: ``days`` (lists of keys), ``before`` and ``after`` (mean recall on the day) and ``weak`` (keys still under 80%).
    """
    state = {c["key"]: [c["stability"], -c["age"], c["ease"]] for c in cards}

    def at_exam(s: list) -> float:
        """Recall on the exam day.

        Args:
            s (list): Stability, day of the last review and ease.

        Returns:
            float: The chance.
        """
        return recall(s[0], days - s[1])
    before = sum(at_exam(s) for s in state.values()) / len(state)
    plan: list[list[str]] = []
    for day in range(days):
        gains = []
        for k, s in state.items():
            if s[1] == day:
                continue
            new = [strengthen(s[0], day - s[1], s[2]), day, s[2]]
            # What the review adds on the exam day, against waiting for a better moment: a memory that is still fresh waits.
            fresh = recall(s[0], day - s[1])
            if fresh > 0.93 and day < days - 1:
                continue
            gains.append((at_exam(new) - at_exam(s), k, new))
        gains.sort(key=lambda g: -g[0])
        today = [(k, new) for g, k, new in gains[:per_day] if g > 0.004]
        for k, new in today:
            state[k] = new
        plan.append([k for k, _ in today])
    return {"days": plan, "before": before, "after": sum(at_exam(s) for s in state.values()) / len(state), "weak": sorted((k for k, s in state.items() if at_exam(s) < 0.8), key=lambda k: at_exam(state[k]))}


@SKILLS.add("mnemosyne_exam_plan", r"(?:prepare|get) me (?:ready )?for (?:my |the |an? )?(?P<subject>.*?)\s*(?:exam|test|viva)(?: (?:on|in|about) (?P<subject2>(?!\d)(?!the \d)[a-z][\w ]*?))?(?: (?:(?:on|in|by) (?P<when>.+)|(?P<when2>tomorrow|(?:next|this) .+)))?",
            r"(?:make|give me) (?:a |an )?(?:study|revision|exam) plan for (?P<subject>.+?)(?: (?:on|by) (?P<when>.+))?")
def plan_exam(mn: Any, text: str, m: dict) -> tuple[str, dict]:
    """A day-by-day review plan towards an exam.

    Say, for example: "prepare me for my thermodynamics exam on 20 January".

    Args:
        mn (Any): Mnemosyne.
        text (str): The request.
        m (dict): ``subject`` and ``when``.

    Returns:
        tuple[str, dict]: A day-by-day review plan towards an exam.
    """
    store = getattr(mn, "study_store", None)
    if store is None:
        raise ValueError("The study cards aren't available right now")
    today = date.today()
    when = coming(m.get("when") or m.get("when2") or text, today)
    if when is None:
        raise ValueError("When is the exam? Say it like \"prepare me for my thermodynamics exam on 20 January\"")
    days = (when - today).days
    if days < 1:
        raise ValueError("That day has passed or is today. \"Review my study cards\" goes through what is due now")
    subject = (m.get("subject2") or m.get("subject") or "").strip().lower()
    rows = store.list_cards(limit=2000)
    mine = [r for r in rows if not subject or subject in f"{r.get('subject') or ''} {r['fact_key']}".lower().replace("_", " ")]
    if not mine:
        have = sorted({r["subject"] for r in rows if r.get("subject")})
        raise ValueError(f"You have no study cards about {subject or 'anything'}. " + (f"You have cards on {listed(have[:6])}" if have else "Add some first: \"add to my study material: entropy is a measure of disorder\"") + f". For study hours in your calendar, say \"plan my study week{' for ' + subject if subject else ''} with 10 hours\"")
    cards = []
    for r in mine:
        last = date.fromisoformat(r["last_reviewed"][:10]) if r.get("last_reviewed") else None
        cards.append({"key": r["fact_key"], "stability": max(0.6, float(r.get("stability") or r.get("interval_days") or 0)) if last else 0.4, "age": (today - last).days if last else 6, "ease": min(3.0, max(1.3, float(r.get("ease") or 2.5)))})
    per_day = max(5, math.ceil(len(cards) * 4 / days)) if days < 12 else max(5, math.ceil(len(cards) * 5 / days))
    p = exam_plan(cards, days, per_day)
    name = f"{subject} " if subject else ""
    lines = [f"Your {name}exam is in {plural(days, 'day')}, and you have {plural(len(cards), 'card')} on it. If you stop now, you would know about {p['before']:.0%} of them that day; with this plan about {p['after']:.0%}."]
    shown = [(i, d) for i, d in enumerate(p["days"]) if d]
    for i, d in shown[:10]:
        day = date.fromordinal(today.toordinal() + i)
        lines.append(f"- {'Today' if i == 0 else f'{day:%a} {day.day} {day:%b}'}: {plural(len(d), 'card')} ({listed([k.replace('_', ' ') for k in d[:3]])}{', ...' if len(d) > 3 else ''})")
    if len(shown) > 10:
        lines.append(f"- and {plural(len(shown) - 10, 'more day')} with about {round(sum(len(d) for _, d in shown[10:]) / len(shown[10:]))} cards each")
    if p["weak"]:
        lines.append(f"Hardest to hold: {listed([k.replace('_', ' ') for k in p['weak'][:5]])}. Give those extra time.")
    lines.append("This is an estimate from a general model of forgetting and your card history. \"Review my study cards\" starts today's.")
    return "\n".join(lines), {"days": p["days"], "before": round(p["before"], 3), "after": round(p["after"], 3), "exam": when.isoformat()}


def pagerank(nodes: list, links: list[tuple], rounds: int = 60) -> dict:
    """How central each node is.

    Args:
        nodes (list): The notes.
        links (list[tuple]): Pairs with a weight; direction is ignored.
        rounds (int): Iterations. Defaults to ``60``.

    Returns:
        dict: Node -> score; the scores add up to 1.
    """
    near: dict = defaultdict(dict)
    for a, b, w in links:
        near[a][b] = near[a].get(b, 0) + w
        near[b][a] = near[b].get(a, 0) + w
    n = len(nodes)
    r = {x: 1 / n for x in nodes}
    for _ in range(rounds):
        lost = sum(r[x] for x in nodes if not near[x])
        r = {x: 0.15 / n + 0.85 * (lost / n + sum(r[y] * near[y][x] / sum(near[y].values()) for y in near[x])) for x in nodes}
    return r


def clusters(nodes: list, links: list[tuple]) -> list[list]:
    """Groups of nodes that belong together: greedy modularity, merging the pair of groups that gains most.

    Args:
        nodes (list): The notes.
        links (list[tuple]): Pairs with a weight.

    Returns:
        list[list]: The groups, largest first.
    """
    total = sum(w for *_, w in links)
    if not total:
        return [[x] for x in nodes]
    group = {x: {x} for x in nodes}
    e: dict = defaultdict(float)
    deg: Counter = Counter()
    for a, b, w in links:
        deg[a] += w
        deg[b] += w
        if a != b:
            e[frozenset((a, b))] += w
    while True:
        best = max(((w / total - deg[a] * deg[b] / (2 * total * total), a, b) for (a, b), w in ((tuple(k), w) for k, w in e.items())), default=(0, None, None), key=lambda x: x[0])
        if best[0] <= 1e-12:
            break
        _, a, b = best
        group[a] |= group.pop(b)
        deg[a] += deg.pop(b)
        for k in [k for k in e if b in k]:
            w = e.pop(k)
            o = next(iter(k - {b}))
            if o != a:
                e[frozenset((a, o))] += w
    return sorted((sorted(g) for g in group.values()), key=len, reverse=True)


def bridges(nodes: list, links: list[tuple]) -> set:
    """Nodes whose loss would cut the map apart.

    Args:
        nodes (list): The notes.
        links (list[tuple]): Pairs with a weight.

    Returns:
        set: The cut nodes.
    """
    near: dict = defaultdict(set)
    for a, b, _ in links:
        if a != b:
            near[a].add(b)
            near[b].add(a)
    seen: dict = {}
    low: dict = {}
    out: set = set()
    for root in nodes:
        if root in seen:
            continue
        seen[root] = low[root] = len(seen)
        kids, stack = 0, [(root, None, iter(near[root]))]
        while stack:
            x, up, it = stack[-1]
            y = next(it, None)
            if y is None:
                stack.pop()
                if stack:
                    p = stack[-1][0]
                    low[p] = min(low[p], low[x])
                    if p != root and low[x] >= seen[p]:
                        out.add(p)
            elif y not in seen:
                seen[y] = low[y] = len(seen)
                kids += x == root
                stack.append((y, x, iter(near[y])))
            elif y != up:
                low[x] = min(low[x], seen[y])
        if kids > 1:
            out.add(root)
    return out


@SKILLS.add("mnemosyne_knowledge_map", r"(?:show|give) me (?:a |the )?(?:map|overview) of (?:what (?:i|you) know|my knowledge)(?: about me)?", r"what are the main (?:themes|topics|threads) in my (?:memory|notes|knowledge)", r"analy[sz]e my (?:knowledge|memory) graph")
def knowledge_map(mn: Any, text: str, m: dict) -> tuple[str, dict]:
    """The themes, centres and bridges of what Hestia knows.

    Say, for example: "show me a map of what you know about me".

    Args:
        mn (Any): Mnemosyne.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The overview.
    """
    g = mn.get_graph_data(400)
    name = {n["id"]: n["name"] for n in g["nodes"]}
    links = [(k["source"], k["target"], float(k["weight"] or 1)) for k in g["links"]]
    if len(links) < 5:
        raise ValueError("I know too few connected things for a map yet. It grows as you tell me facts and take notes")
    linked = sorted({x for a, b, _ in links for x in (a, b)})
    rank, groups, cut = pagerank(linked, links), clusters(linked, links), bridges(linked, links)
    lines = [f"I know {plural(len(name), 'thing')} with {plural(len(links), 'connection')}, in {plural(sum(len(x) > 2 for x in groups), 'theme')}:"]
    rows = []
    for x in [x for x in groups if len(x) > 2][:6]:
        top = sorted(x, key=lambda i: -rank[i])
        rows.append([name[i] for i in top])
        lines.append(f"- {name[top[0]]}: {listed([name[i] for i in top[1:6]])}{f' and {len(top) - 6} more' if len(top) > 6 else ''}")
    lines.append("Most central: " + listed([name[i] for i in sorted(rank, key=lambda i: -rank[i])[:5]]) + ".")
    between = [name[i] for i in sorted(cut, key=lambda i: -rank[i])[:4]]
    if between:
        lines.append(f"Holding the themes together: {listed(between)}.")
    alone = [name[i] for i in name if i not in rank]
    if alone:
        lines.append(f"Not connected to anything yet: {listed(alone[:5])}{f' and {len(alone) - 5} more' if len(alone) > 5 else ''}.")
    return "\n".join(lines), {"themes": rows, "bridges": between}


from modules.mnemosyne import memory_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(memory_skills.SKILLS.items)

from modules.mnemosyne import tutor_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(tutor_skills.SKILLS.items)
