"""
core/diagrams.py

Diagrams from a plan of their parts: flowcharts, mind maps, family and organisation trees, timelines, sequence diagrams, circles and
Gantt charts; also as Mermaid and draw.io files that can be edited.
"""
from __future__ import annotations

import html
import math
import re
from typing import Any

from core.sheet import COLOURS, INK, RULE, SOFT, Sheet, lines_of, tint, width

KINDS = {"flow": "flowchart", "mindmap": "mind map", "tree": "tree", "timeline": "timeline", "sequence": "sequence diagram", "cycle": "cycle", "gantt": "Gantt chart"}
_SIZE = 12.0
#: What each kind is asked for.
FORMS = {
    "flow": '{"title": "...", "nodes": [{"id": "a", "text": "at most 8 words", "shape": "start|step|decision|data|end"}], "links": [{"from": "a", "to": "b", "text": "yes"}]}\nBetween 5 and 16 nodes. Every node is linked. A decision has two or more links with a text.',
    "mindmap": '{"title": "the topic in at most 4 words", "parts": [{"text": "...", "parts": [{"text": "...", "parts": []}]}]}\n4 to 7 main branches with 2 to 5 parts each; at most 5 words in each text.',
    "tree": '{"title": "...", "text": "the top", "parts": [{"text": "...", "parts": [{"text": "...", "parts": []}]}]}\nAt most 4 levels and 24 boxes; at most 6 words in each.',
    "timeline": '{"title": "...", "rows": [{"when": "1969", "what": "at most 14 words"}]}\n5 to 12 rows in order.',
    "sequence": '{"title": "...", "who": ["Phone", "Hub"], "steps": [{"from": "Phone", "to": "Hub", "text": "at most 7 words"}]}\n2 to 6 parties, 4 to 16 steps.',
    "cycle": '{"title": "...", "steps": [{"text": "at most 7 words", "arrow": "what happens on the way to the next, at most 4 words"}]}\n3 to 8 steps in order; the last leads back to the first.',
    "gantt": '{"title": "...", "unit": "days", "tasks": [{"name": "...", "start": 0, "length": 3, "group": "..."}]}\n"start" counts from 0. 4 to 20 tasks.'}


def kind_of(words: str) -> str:
    """The kind of diagram that some words ask for.

    Args:
        words (str): The wish.

    Returns:
        str: The kind of diagram that some words ask for.
    """
    w = words.lower()
    return next((k for k, rx in (("mindmap", r"mind ?-?map|concept map|brainstorm"), ("gantt", r"gantt|project schedule"), ("timeline", r"time ?-?line"), ("sequence", r"sequence diagram|swim ?lane"), ("tree", r"org(?:ani[sz]ation(?:al)?)? ?chart|family tree|tree diagram|hierarchy|decision tree"), ("cycle", r"cycle|loop diagram|circular")) if re.search(rx, w)), "flow")


def good(kind: str, d: Any) -> bool:
    """Whether a plan can be drawn.

    Args:
        kind (str): Of ``KINDS``.
        d (Any): The plan.

    Returns:
        bool: True if so.
    """
    if kind == "flow":
        ids = {str(n["id"]) for n in d["nodes"] if str(n["text"]).strip()}
        return len(ids) >= 2 and sum(str(x["from"]) in ids and str(x["to"]) in ids for x in d["links"]) >= 1
    if kind in ("mindmap", "tree"):
        return len([p for p in d["parts"] if p["text"]]) >= 1
    return len({"timeline": lambda: [r["what"] for r in d["rows"]], "sequence": lambda: [s["text"] for s in d["steps"] if s["from"] in d["who"] and s["to"] in d["who"]], "cycle": lambda: [s["text"] for s in d["steps"]], "gantt": lambda: [float(t["start"]) + float(t["length"]) for t in d["tasks"]]}[kind]()) >= 2


def written(text: str) -> dict:
    """A flowchart that is written out: "start -> check -> yes: go; check -> no: stop".

    Args:
        text (str): Arrows between steps; ";" or a new line begins another chain, "word:" before a step labels its arrow.

    Returns:
        dict: The plan; empty when there are no arrows.
    """
    ids: dict[str, str] = {}
    links = []
    for chain in re.split(r"[;\n]", text):
        steps = [s.strip(" .\"'") for s in re.split(r"\s*(?:-+>|=+>|→)\s*", chain) if s.strip(" .\"'")]
        if len(steps) < 2:
            continue
        last = ""
        for s in steps:
            label, _, name = s.partition(":") if last and re.match(r"[\w ]{1,16}:\s*\S", s) else ("", "", s)
            name = name.strip()
            now = ids.setdefault(name.lower(), f"n{len(ids) + 1}")
            if last:
                links.append({"from": last, "to": now, "text": label.strip()})
            last = now
    names = {v: k for k, v in ids.items()}
    first = {x.strip(" .\"'").lower(): x.strip(" .\"'") for x in re.split(r"[;\n]|-+>|=+>|→", text)} | {x.partition(":")[2].strip(" .\"'").lower(): x.partition(":")[2].strip(" .\"'") for x in re.split(r"[;\n]|-+>|=+>|→", text) if ":" in x}
    out = lambda i: sum(x["from"] == i for x in links)                                           # noqa: E731
    return {"title": "", "nodes": [{"id": i, "text": first.get(n, n), "shape": "decision" if out(i) > 1 else "end" if not out(i) else "start" if not any(x["to"] == i for x in links) else "step"} for i, n in names.items()], "links": links} if links else {}


def _layers(ids: list[str], links: list[tuple[str, str]]) -> tuple[dict[str, int], set[tuple[str, str]]]:
    """Which row each step stands in, and which links lead back up.

    Args:
        ids (list[str]): The steps.
        links (list[tuple[str, str]]): From and to.

    Returns:
        tuple[dict[str, int], set[tuple[str, str]]]: Both.
    """
    back, state = set(), {}
    into = {b for _, b in links}
    for root in [i for i in ids if i not in into] + ids:
        stack = [(root, iter([b for a, b in links if a == root]))] if root not in state else []
        if stack:
            state[root] = 1
        while stack:
            at, rest = stack[-1]
            n = next(rest, None)
            if n is None:
                state[at] = 2
                stack.pop()
            elif state.get(n) == 1:
                back.add((at, n))
            elif n not in state:
                state[n] = 1
                stack.append((n, iter([b for a, b in links if a == n])))
    row = dict.fromkeys(ids, 0)
    for _ in ids:
        for a, b in links:
            if (a, b) not in back:
                row[b] = max(row[b], row[a] + 1)
    return row, back


def _flow(d: dict) -> Sheet:
    """Draw a flowchart from top to bottom.

    Args:
        d (dict): The plan.

    Returns:
        Sheet: The drawing.
    """
    nodes = {str(n["id"]): n for n in d["nodes"][:60] if str(n.get("text") or "").strip()}
    links = list({(str(x["from"]), str(x["to"])): str(x.get("text") or "") for x in d["links"] if str(x["from"]) in nodes and str(x["to"]) in nodes and x["from"] != x["to"]}.items())
    row, back = _layers(list(nodes), [k for k, _ in links])
    size: dict[str, tuple[float, float]] = {}
    for i, n in nodes.items():
        most = 130 if n.get("shape") == "decision" else 170
        rows = lines_of(str(n["text"]), _SIZE, most - 24)
        w, h = max(width(r, _SIZE) for r in rows) + 28, len(rows) * _SIZE * 1.25 + 18
        size[i] = (max(120.0, w * 1.45), h * 1.75) if n.get("shape") == "decision" else (max(90.0, w), max(36.0, h))
    grid: list[list[str]] = [[] for _ in range(max(row.values()) + 1)]
    for i in nodes:
        grid[row[i]].append(i)
    pieces, paths = [], {}
    for (a, b), _ in links:                                       # a long link gets a free place in each row that it passes
        if (a, b) in back:
            continue
        way = [a]
        for r in range(row[a] + 1, row[b]):
            t = f"·{a}·{b}·{r}"
            size[t] = (16, 0)
            grid[r].append(t)
            way.append(t)
        way.append(b)
        paths[(a, b)] = way
        pieces += list(zip(way, way[1:]))
    place = {i: k for g in grid for k, i in enumerate(g)}
    for turn in range(8):
        for g in grid if turn % 2 == 0 else grid[::-1]:
            near = {i: [place[a] if b == i else place[b] for a, b in pieces if (b == i if turn % 2 == 0 else a == i)] for i in g}
            g.sort(key=lambda i: sum(near[i]) / len(near[i]) if near[i] else place[i])
            place.update({i: k for k, i in enumerate(g)})
    gap = 34.0
    x: dict[str, float] = {}
    for g in grid:
        at = -sum(size[i][0] + gap for i in g) / 2
        for i in g:
            x[i] = at + (size[i][0] + gap) / 2
            at += size[i][0] + gap
    for turn in range(12):                                        # move every step towards those it is linked to, without overlaps
        for g in grid if turn % 2 == 0 else grid[::-1]:
            want = {i: [x[a] if b == i else x[b] for a, b in pieces if i in (a, b)] for i in g}
            goal = [sum(want[i]) / len(want[i]) if want[i] else x[i] for i in g]
            for k in range(1, len(g)):
                goal[k] = max(goal[k], goal[k - 1] + (size[g[k]][0] + size[g[k - 1]][0]) / 2 + gap)
            shift = sum((sum(want[i]) / len(want[i]) if want[i] else x[i]) - v for i, v in zip(g, goal)) / max(1, len(g))
            x.update({i: v + shift for i, v in zip(g, goal)})
    y, tall = {}, 0.0
    for r, g in enumerate(grid):
        h = max((size[i][1] for i in g), default=0)
        for i in g:
            y[i] = tall + h / 2
        said = any(t and (a, b) not in back and row[a] == r for (a, b), t in links)
        tall += h + (52 if said else 40)
    left, right = min(x[i] - size[i][0] / 2 for i in x), max(x[i] + size[i][0] / 2 for i in x)
    top, side = (58 if d.get("title") else 26), 30 + 22 * len(back)
    s = Sheet(right - left + 60 + (side if back else 0), tall + top - 14, title=str(d.get("title") or "Flowchart"))
    s.words(20, 14, s.w - 40, 30, str(d.get("title") or ""), 18, bold=True)
    X, Y = (lambda i: x[i] - left + 30), (lambda i: y[i] + top)
    labels = []
    for (a, b), said in links:
        if (a, b) in back:
            continue
        way = paths[(a, b)]
        pts = [(X(a), Y(a) + size[a][1] / 2)]
        for p, q in zip(way, way[1:]):
            y0, y1 = Y(p) + size[p][1] / 2, Y(q) - size[q][1] / 2
            pts += [(X(p), (y0 + y1) / 2), (X(q), (y0 + y1) / 2)] if abs(X(p) - X(q)) > 3 else []
            pts.append((X(q), y1))
        pts = [p for i, p in enumerate(pts) if not i or p != pts[i - 1]]
        s.line(pts, SOFT, 1.4, arrow=True)
        if said:
            labels.append(((pts[2][0] if len(pts) > 3 else pts[0][0]), pts[-1][1] - 22 if len(pts) < 4 else pts[2][1] + 9, said))
    for n, (a, b) in enumerate(back):
        far = right - left + 48 + 22 * n
        s.line([(X(a) + size[a][0] / 2, Y(a)), (far, Y(a)), (far, Y(b)), (X(b) + size[b][0] / 2, Y(b))], SOFT, 1.4, arrow=True, dash=True)
        said = next(t for k, t in links if k == (a, b))
        if said:
            labels.append((X(a) + size[a][0] / 2 + 22, Y(a) - 9, said))
    for i, n in nodes.items():
        w, h = size[i]
        sort = str(n.get("shape") or "step")
        c = {"start": COLOURS[2], "end": COLOURS[2], "decision": COLOURS[3], "data": COLOURS[6]}.get(sort, COLOURS[0])
        l, t = X(i) - w / 2, Y(i) - h / 2
        if sort == "decision":
            s.shape([(X(i), t), (l + w, Y(i)), (X(i), t + h), (l, Y(i))], tint(c), c, 1.5)
        elif sort == "data":
            s.shape([(l + 10, t), (l + w + 4, t), (l + w - 10, t + h), (l - 4, t + h)], tint(c), c, 1.5)
        else:
            s.box(l, t, w, h, tint(c), c, 1.5, h / 2 if sort in ("start", "end") else 7)
        k = 0.66 if sort == "decision" else 1
        s.words(X(i) - w * k / 2 + 6, t + (h * 0.2 if sort == "decision" else 0), w * k - 12, h * (0.6 if sort == "decision" else 1), n["text"], _SIZE)
    for at, h, said in labels:
        w = min(110.0, width(said, 10) + 8)
        s.box(at - w / 2, h - 7, w, 14, "#ffffff")
        s.words(at - w / 2, h - 7, w, 14, said, 10, SOFT)
    return s


def _nested(parts: Any, deep: int = 0) -> list[dict]:
    """The parts of a tree, cleaned.

    Args:
        parts (Any): As written by the model: objects with parts, or plain words.
        deep (int): The level. Defaults to ``0``.

    Returns:
        list[dict]: Them, each with ``text`` and ``parts``.
    """
    out = []
    for p in parts if isinstance(parts, list) and deep < 5 else []:
        t = p if isinstance(p, str) else str(p.get("text") or "") if isinstance(p, dict) else ""
        if t.strip():
            out.append({"text": t.strip(), "parts": _nested(p.get("parts") if isinstance(p, dict) else [], deep + 1)})
    return out[:14]


def _mindmap(d: dict) -> Sheet:
    """Draw a mind map: branches to both sides of the topic.

    Args:
        d (dict): The plan.

    Returns:
        Sheet: The drawing.
    """
    parts, step = _nested(d["parts"]), 25.0
    leaves = lambda p: max(1, sum(leaves(q) for q in p["parts"]))                                  # noqa: E731
    left, half, total = [], 0, sum(leaves(p) for p in parts)
    for p in reversed(parts):
        if len(parts) > 2 and half + leaves(p) <= total / 2:
            left.insert(0, p)
            half += leaves(p)
    right = [p for p in parts if p not in left]
    tall = max(sum(leaves(p) for p in g) * step + 14 * len(g) for g in (left, right)) + 50
    deep = lambda p, k=0: max([k] + [deep(q, k + 1) for q in p["parts"]])                          # noqa: E731
    cols = {side: [max([width(q["text"], 13 if k == 0 else 11, k == 0) for q in _level(g, k)] + [0]) + (34 if k == 0 else 20) for k in range(max([deep(p) for p in g] + [-1]) + 1)] for side, g in (("l", left), ("r", right))}
    title = str(d.get("title") or "Topic")
    mid = min(190.0, width(title, 17, True) + 44)
    wide = {k: sum(v) + 34 * len(v) for k, v in cols.items()}
    s = Sheet(wide["l"] + wide["r"] + mid + 60, max(tall, 150), title=title)
    cx, cy = 30 + wide["l"] + mid / 2, s.h / 2

    def branch(p: dict, side: str, k: int, x0: float, y0: float, top: float, colour: str) -> None:
        """Draw a branch and what hangs on it.

        Args:
            p (dict): The branch.
            side (str): "l" or "r".
            k (int): Its level.
            x0 (float): Where its line begins.
            y0 (float): Where its line begins.
            top (float): The top of its strip.
            colour (str): Its colour.
        """
        way, w, y = 1 if side == "r" else -1, cols[side][k], top + leaves(p) * step / 2
        x1 = x0 + way * 34
        pts = [(x0 + (x1 - x0) * t, y0 + (y - y0) * (3 * t * t - 2 * t ** 3)) for t in (i / 14 for i in range(15))]
        own = min(w, width(p["text"], 13 if k == 0 else 11, k == 0) + (28 if k == 0 else 12))
        s.line(pts, colour, 2.6 if k == 0 else 1.6)
        x = x1 if way > 0 else x1 - own
        if k == 0:
            s.box(x, y - 13, own, 26, tint(colour, 0.2), colour, 1.4, 13)
            s.words(x + 8, y - 13, own - 16, 26, p["text"], 13, bold=True)
        else:
            s.line([(x1, y), (x1 + way * own, y)], colour, 1.6) if p["parts"] else None
            s.words(x + 4, y - (19 if p["parts"] else 10), own - 4, 18 if p["parts"] else 20, p["text"], 11, at="start")
        at = top
        for q in p["parts"]:
            branch(q, side, k + 1, x1 + way * own, y, at, colour)
            at += leaves(q) * step
    for side, g in (("r", right), ("l", left)):
        top = cy - (sum(leaves(p) for p in g) * step + 14 * (len(g) - 1)) / 2
        for p in g:
            branch(p, side, 0, cx + (mid / 2 - 6) * (1 if side == "r" else -1), cy, top, COLOURS[parts.index(p) % 8])
            top += leaves(p) * step + 14
    s.oval(cx, cy, mid / 2, 34, INK)
    s.words(cx - mid / 2 + 16, cy - 24, mid - 32, 48, title, 17, "#ffffff", True)
    return s


def _level(parts: list[dict], k: int) -> list[dict]:
    """All parts of one level.

    Args:
        parts (list[dict]): The tree.
        k (int): The level.

    Returns:
        list[dict]: Them.
    """
    return parts if k == 0 else _level([q for p in parts for q in p["parts"]], k - 1)


def _tree(d: dict) -> Sheet:
    """Draw a tree from top to bottom.

    Args:
        d (dict): The plan.

    Returns:
        Sheet: The drawing.
    """
    root = {"text": str(d.get("text") or d.get("title") or "Top"), "parts": _nested(d["parts"])}
    w, h, gap, drop = 118.0, 46.0, 14.0, 38.0
    leaves = lambda p: max(1, sum(leaves(q) for q in p["parts"]))                                  # noqa: E731
    deep = lambda p: 1 + max([deep(q) for q in p["parts"]] + [0])                                  # noqa: E731
    top = 58 if d.get("title") and d.get("title") != root["text"] else 26
    s = Sheet(max(320.0, leaves(root) * (w + gap) + 40), top + deep(root) * (h + drop), title=str(d.get("title") or root["text"]))
    if top > 30:
        s.words(20, 14, s.w - 40, 30, str(d["title"]), 18, bold=True)

    def put(p: dict, x: float, k: int, colour: str) -> float:
        """Draw a box and those under it.

        Args:
            p (dict): The box.
            x (float): The left side of its strip.
            k (int): Its level.
            colour (str): Its colour.

        Returns:
            float: Its middle.
        """
        y, at, below = top + k * (h + drop), x, []
        for i, q in enumerate(p["parts"]):
            below.append(put(q, at, k + 1, COLOURS[i % 8] if k == 0 else colour))
            at += leaves(q) * (w + gap)
        m = (below[0] + below[-1]) / 2 if below else x + (w + gap) / 2
        for b in below:
            s.line([(m, y + h), (m, y + h + drop / 2), (b, y + h + drop / 2), (b, y + h + drop)], RULE, 1.6)
        s.box(m - w / 2, y, w, h, INK if k == 0 else tint(colour), "" if k == 0 else colour, 1.4, 7)
        s.words(m - w / 2 + 6, y + 3, w - 12, h - 6, p["text"], 12, "#ffffff" if k == 0 else INK, k == 0)
        return m
    put(root, (s.w - leaves(root) * (w + gap)) / 2, 0, COLOURS[0])
    return s


def _timeline(d: dict) -> Sheet:
    """Draw a timeline from top to bottom.

    Args:
        d (dict): The plan.

    Returns:
        Sheet: The drawing.
    """
    rows = [(str(r.get("when") or ""), str(r["what"])) for r in d["rows"][:40]]
    left = 40 + min(150.0, max(width(w, 13, True) for w, _ in rows)) + 24
    high = [max(38.0, len(lines_of(t, 12.5, 380)) * 15.6 + 20) for _, t in rows]
    s = Sheet(left + 440, 70 + sum(high) + 14, title=str(d.get("title") or "Timeline"))
    s.words(30, 18, s.w - 60, 32, s.title, 20, bold=True, at="start")
    y = 70.0
    s.line([(left, y + high[0] / 2), (left, y + sum(high) - high[-1] / 2)], RULE, 3)
    for (when, what), h in zip(rows, high):
        s.oval(left, y + h / 2, 6.5, 6.5, "#ffffff", COLOURS[0], 3)
        s.words(30, y, left - 54, h, when, 13, COLOURS[0], True, at="end")
        s.words(left + 24, y, 386, h, what, 12.5, at="start")
        y += h
    return s


def _sequence(d: dict) -> Sheet:
    """Draw who says what to whom, from top to bottom.

    Args:
        d (dict): The plan.

    Returns:
        Sheet: The drawing.
    """
    who = [str(w) for w in d["who"]][:9]
    steps = [x for x in d["steps"][:50] if x["from"] in who and x["to"] in who]
    col, top = max(130.0, min(230.0, max(width(str(x["text"]), 11) / max(1, abs(who.index(x["from"]) - who.index(x["to"]))) for x in steps) + 24)), 58 if d.get("title") else 24
    s = Sheet(col * len(who) + 30, top + 60 + 40 * len(steps), title=str(d.get("title") or "Sequence"))
    s.words(20, 14, s.w - 40, 30, str(d.get("title") or ""), 18, bold=True)
    at = lambda n: 15 + col * (who.index(n) + 0.5)                                                  # noqa: E731
    for i, n in enumerate(who):
        s.line([(at(n), top + 34), (at(n), s.h - 14)], RULE, 1.4, dash=True)
        s.box(at(n) - min(col - 16, 130) / 2, top, min(col - 16, 130), 34, tint(COLOURS[i % 8]), COLOURS[i % 8], 1.5, 7)
        s.words(at(n) - min(col - 16, 130) / 2 + 5, top, min(col - 16, 130) - 10, 34, n, 12, bold=True)
    for i, x in enumerate(steps):
        a, b, y = at(x["from"]), at(x["to"]), top + 70 + 40 * i
        if a == b:
            s.line([(a, y - 8), (a + 26, y - 8), (a + 26, y + 8), (a + 2, y + 8)], INK, 1.4, arrow=True)
            s.words(a + 32, y - 10, col / 2 - 20, 20, str(x["text"]), 11, at="start")
        else:
            s.line([(a, y), (b, y)], INK, 1.4, arrow=True)
            s.words(min(a, b) + 6, y - 19, abs(a - b) - 12, 17, str(x["text"]), 11)
    return s


def _cycle(d: dict) -> Sheet:
    """Draw steps in a circle.

    Args:
        d (dict): The plan.

    Returns:
        Sheet: The drawing.
    """
    steps = [x if isinstance(x, dict) else {"text": str(x)} for x in d["steps"][:10]]
    n, r, w, h, top = len(steps), max(135.0, 38.0 * len(steps)), 132.0, 54.0, 60
    s = Sheet(2 * r + w + 190, 2 * r + h + top + 40, title=str(d.get("title") or "Cycle"))
    s.words(20, 16, s.w - 40, 30, s.title, 19, bold=True)
    cx, cy = s.w / 2, top + r + h / 2 + 10
    turn = lambda k: -math.pi / 2 + 2 * math.pi * k / n                                             # noqa: E731

    def free(t: float, k: int) -> bool:
        """Whether a point of the circle lies outside a box.

        Args:
            t (float): The angle.
            k (int): The box.

        Returns:
            bool: True if so.
        """
        return abs(math.cos(t) - math.cos(turn(k))) * r > w / 2 + 5 or abs(math.sin(t) - math.sin(turn(k))) * r > h / 2 + 5
    for k, x in enumerate(steps):
        ts = [t for t in (turn(k) + 2 * math.pi / n * i / 60 for i in range(61)) if free(t, k) and free(t, k + 1)]
        c = COLOURS[k % 8]
        if len(ts) > 2:
            s.line([(cx + r * math.cos(t), cy + r * math.sin(t)) for t in ts], SOFT, 2.2, arrow=True)
            m = ts[len(ts) // 2]
            px, py = cx + (r + 14) * math.cos(m), cy + (r + 14) * math.sin(m)
            side = "start" if math.cos(m) > 0.25 else "end" if math.cos(m) < -0.25 else "middle"
            s.words(px - {"start": 0, "middle": 45, "end": 90}[side], py - 15, 90, 30, str(x.get("arrow") or ""), 10, SOFT, at=side)
        bx, by = cx + r * math.cos(turn(k)), cy + r * math.sin(turn(k))
        s.box(bx - w / 2, by - h / 2, w, h, tint(c), c, 1.6, 10)
        s.words(bx - w / 2 + 7, by - h / 2 + 3, w - 14, h - 6, str(x["text"]), 12.5)
    return s


def _gantt(d: dict) -> Sheet:
    """Draw tasks as bars over the time.

    Args:
        d (dict): The plan.

    Returns:
        Sheet: The drawing.
    """
    rows = [(str(t["name"]), max(0.0, float(t["start"])), max(0.0, float(t["length"])), str(t.get("group") or "")) for t in d["tasks"][:40]]
    end, groups = max(a + n for _, a, n, _ in rows) or 1, list(dict.fromkeys(g for *_, g in rows))
    left, wide = 40 + min(210.0, max(width(n, 12) for n, *_ in rows)), 560.0
    s = Sheet(left + wide + 40, 96 + 28 * len(rows) + (34 if len(groups) > 1 else 14), title=str(d.get("title") or "Plan"))
    s.words(24, 14, s.w - 48, 32, s.title, 19, bold=True, at="start")
    step = next(v for v in (1, 2, 5, 7, 10, 14, 20, 30, 50, 60, 90, 100, 200, 365, 1e9) if end / v <= 14)
    for i in range(int(end / step) + 1):
        x = left + wide * i * step / end
        s.line([(x, 82), (x, 88 + 28 * len(rows))], RULE, 0.8)
        s.words(x - 25, 62, 50, 16, f"{i * step:g}", 10, SOFT)
    s.words(24, 62, left - 60, 16, str(d.get("unit") or "days").capitalize(), 10, SOFT, at="start")
    for i, (name, a, n, g) in enumerate(rows):
        y, c = 90 + 28 * i, COLOURS[groups.index(g) % 8]
        s.words(24, y, left - 36, 20, name, 12, at="start")
        if n:
            s.box(left + wide * a / end, y + 2, max(3.0, wide * n / end), 16, c, round_=4)
        else:
            x = left + wide * a / end
            s.shape([(x, y + 2), (x + 8, y + 10), (x, y + 18), (x - 8, y + 10)], INK)
    if len(groups) > 1:
        x = 24.0
        for g in groups:
            s.box(x, s.h - 24, 11, 11, COLOURS[groups.index(g) % 8], round_=3)
            s.words(x + 16, s.h - 28, 150, 19, g or "Other", 11, at="start")
            x += width(g or "Other", 11) + 40
    return s


def draw(kind: str, d: dict) -> Sheet:
    """Draw a plan.

    Args:
        kind (str): Of ``KINDS``.
        d (dict): The plan.

    Returns:
        Sheet: The drawing.
    """
    return {"flow": _flow, "mindmap": _mindmap, "tree": _tree, "timeline": _timeline, "sequence": _sequence, "cycle": _cycle, "gantt": _gantt}[kind](d)


def mermaid(kind: str, d: dict) -> str:
    """The plan for Mermaid, as GitHub, Notion and Obsidian show it.

    Args:
        kind (str): Of ``KINDS``.
        d (dict): The plan.

    Returns:
        str: The source.
    """
    q = lambda s: re.sub(r"[\"\[\]{}()|<>]", " ", " ".join(str(s).split())).strip() or "-"         # noqa: E731
    if kind == "flow":
        ids = {str(n["id"]): f"n{i}" for i, n in enumerate(d["nodes"])}
        plain = '["{}"]'
        form = {"decision": '{{"{}"}}', "start": '(["{}"])', "end": '(["{}"])', "data": '[/"{}"/]'}
        return "\n".join(["flowchart TD", *(f"  {ids[str(n['id'])]}{form.get(n.get('shape'), plain).format(q(n['text']))}" for n in d["nodes"]), *(f"  {ids[str(x['from'])]} -->{'|' + q(x['text']) + '|' if x.get('text') else ''} {ids[str(x['to'])]}" for x in d["links"] if str(x["from"]) in ids and str(x["to"]) in ids)]) + "\n"
    if kind in ("mindmap", "tree"):
        def rows(parts: list[dict], k: int) -> list[str]:
            """The lines of a level and those under it.

            Args:
                parts (list[dict]): The parts.
                k (int): The level.

            Returns:
                list[str]: They.
            """
            return [x for p in parts for x in ("  " * k + q(p["text"]), *rows(p["parts"], k + 1))]
        return "\n".join(["mindmap", f"  root(({q(d.get('text') or d.get('title') or 'Topic')}))", *rows(_nested(d["parts"]), 2)]) + "\n"
    if kind == "timeline":
        return "\n".join(["timeline", f"  title {q(d.get('title') or 'Timeline')}", *(f"  {q(r.get('when')).replace(':', '.')} : {q(r['what']).replace(':', ',')}" for r in d["rows"])]) + "\n"
    if kind == "sequence":
        ids = {str(w): f"P{i}" for i, w in enumerate(d["who"])}
        return "\n".join(["sequenceDiagram", *(f"  participant {v} as {q(k)}" for k, v in ids.items()), *(f"  {ids[x['from']]}->>{ids[x['to']]}: {q(x['text'])}" for x in d["steps"] if x["from"] in ids and x["to"] in ids)]) + "\n"
    if kind == "gantt":
        return "\n".join(["gantt", f"  title {q(d.get('title') or 'Plan')}", "  dateFormat X", "  axisFormat %s", *(f"  {q(t['name']).replace(':', ',')} : {float(t['start']):.0f}, {float(t['start']) + float(t['length']):.0f}" for t in d["tasks"])]) + "\n"
    steps = [x if isinstance(x, dict) else {"text": x} for x in d["steps"]]
    return "\n".join(["flowchart LR", *(f"  n{i}[\"{q(x['text'])}\"] -->{'|' + q(x['arrow']) + '|' if x.get('arrow') else ''} n{(i + 1) % len(steps)}" for i, x in enumerate(steps))]) + "\n"


def drawio(s: Sheet) -> str:
    """The drawing for draw.io (diagrams.net): boxes, lines and words that can be moved.

    Args:
        s (Sheet): The drawing.

    Returns:
        str: The source.
    """
    cells, e = [], lambda t: html.escape(str(t), quote=True)                                        # noqa: E731
    things, used = s.things, set()

    def inside(x: float, y: float, w: float, h: float, after: int) -> str:
        """The words that stand in a box.

        Args:
            x (float): Its left side.
            y (float): Its top.
            w (float): Its width.
            h (float): Its height.
            after (int): Where in the list the box is.

        Returns:
            str: Them; they aren't drawn on their own any more.
        """
        got = [i for i, t in enumerate(things) if i > after and i not in used and t[0] == "words" and t[7] == "middle" and x <= t[1] <= x + w and y <= t[2] - t[4] * 0.4 <= y + h]
        used.update(got)
        return " ".join(things[i][3] for i in got)
    for i, (k, *a) in enumerate(things):
        if k in ("box", "oval", "shape"):
            if k == "box":
                x, y, w, h, fill, line = a[:6]
                look = "rounded=1;" if a[7] else "rounded=0;"
            elif k == "oval":
                x, y, w, h, fill, line, look = a[0] - a[2], a[1] - a[3], 2 * a[2], 2 * a[3], a[4], a[5], "ellipse;"
            else:
                xs, ys = [p for p, _ in a[0]], [q for _, q in a[0]]
                x, y, w, h, fill, line = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys), a[1], a[2]
                if len(a[0]) == 3:
                    continue                                                        # the head of an arrow; the line brings its own
                look = "rhombus;" if xs[0] == xs[2] else "shape=parallelogram;"
            text = inside(x, y, w, h, i)
            dark = fill in (INK, *COLOURS)
            cells.append(f'<mxCell id="c{i}" value="{e(text)}" style="{look}whiteSpace=wrap;html=1;fillColor={fill or "none"};strokeColor={line or "none"};fontColor={"#ffffff" if dark else INK};" vertex="1" parent="1"><mxGeometry x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}" as="geometry"/></mxCell>')
        elif k == "line":
            pts = a[0]
            head = i + 1 < len(things) and things[i + 1][0] == "shape" and len(things[i + 1][1]) == 3
            end = things[i + 1][1][0] if head else pts[-1]
            cells.append(f'<mxCell id="c{i}" style="endArrow={"block" if head else "none"};html=1;strokeColor={a[1]};strokeWidth={a[2]:g};{"dashed=1;" if a[3] else ""}" edge="1" parent="1"><mxGeometry relative="1" as="geometry"><mxPoint x="{pts[0][0]:.0f}" y="{pts[0][1]:.0f}" as="sourcePoint"/><mxPoint x="{end[0]:.0f}" y="{end[1]:.0f}" as="targetPoint"/><Array as="points">' + "".join(f'<mxPoint x="{p:.0f}" y="{q:.0f}"/>' for p, q in pts[1:-1]) + "</Array></mxGeometry></mxCell>")
    for i, (k, *a) in enumerate(things):
        if k == "words" and i not in used:
            x, y, text, size, colour, bold, at = a
            w = width(text, size, bold) + 12
            cells.append(f'<mxCell id="c{i}" value="{e(text)}" style="text;html=1;fontSize={size:.0f};fontColor={colour};fontStyle={int(bold)};align={ {"start": "left", "middle": "center", "end": "right"}[at]};" vertex="1" parent="1"><mxGeometry x="{x - {"start": 0, "middle": w / 2, "end": w}[at]:.0f}" y="{y - size * 1.1:.0f}" width="{w:.0f}" height="{size * 1.4:.0f}" as="geometry"/></mxCell>')
    return f'<mxfile host="Hestia"><diagram name="{e(s.title)}"><mxGraphModel dx="800" dy="600" grid="1" page="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>{"".join(cells)}</root></mxGraphModel></diagram></mxfile>\n'
