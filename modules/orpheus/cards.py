"""
modules/orpheus/cards.py

Printed matter with real words on it: certificates, business cards, invitations, flyers, posters, menus, banners, infographics, name
tags, bar codes, calendars, charts; and puzzles on paper: sudoku, crossword, word search and maze.
"""
from __future__ import annotations

import calendar
import random
import re
from datetime import date
from pathlib import Path
from typing import Any, Optional

from core.sheet import COLOURS, INK, RULE, SOFT, Sheet, tint

MM = 72 / 25.4
A4 = (595.0, 842.0)
#: Sizes of banners in pixels.
BANNERS = {"linkedin": (1584, 396), "twitter": (1500, 500), "youtube": (2560, 1440), "facebook": (1640, 624), "instagram": (1080, 1080), "thumbnail": (1280, 720)}
_THEMES = (("#12343b", "#e1b382", "#fbf6ee"), ("#2b2d6e", "#ef5da8", "#f7f5ff"), ("#1e5631", "#f4a259", "#f5faf3"), ("#7a1f2b", "#e9b44c", "#fff8f0"), ("#0b4f6c", "#f2a600", "#f2f9fc"), ("#3a2e39", "#f15152", "#fdf7f5"))


def theme(words: str) -> tuple[str, str, str]:
    """Colours for a piece: a dark one, a bright one and the paper.

    Args:
        words (str): What it is about; the same words give the same colours.

    Returns:
        tuple[str, str, str]: They.
    """
    for rx, i in ((r"green|nature|garden|farm|eco", 2), (r"wedding|diwali|festival|food|menu|restaurant", 3), (r"tech|sea|water|science|engineer", 4), (r"party|birthday|music|dance", 1)):
        if re.search(rx, words, re.I):
            return _THEMES[i]
    return _THEMES[sum(map(ord, words)) % len(_THEMES)]


def certificate(d: dict) -> Sheet:
    """A certificate on A4.

    Args:
        d (dict): ``title``, ``name``, ``text``, ``by`` and ``date``.

    Returns:
        Sheet: It.
    """
    s = Sheet(A4[1], A4[0], "#fdfaf3", f"{d.get('title') or 'Certificate'}: {d.get('name') or ''}")
    dark, bright, _ = theme(str(d.get("text") or ""))
    s.box(22, 22, s.w - 44, s.h - 44, line=dark, thick=3)
    s.box(31, 31, s.w - 62, s.h - 62, line=bright, thick=1)
    for x, y, a, b in ((31, 31, 1, 1), (s.w - 31, 31, -1, 1), (31, s.h - 31, 1, -1), (s.w - 31, s.h - 31, -1, -1)):
        s.shape([(x, y), (x + 62 * a, y), (x, y + 62 * b)], dark)
    s.words(90, 74, s.w - 180, 50, str(d.get("title") or "Certificate of participation").upper(), 34, dark, True)
    s.words(150, 150, s.w - 300, 24, "This is to certify that", 14, SOFT)
    s.words(110, 182, s.w - 220, 58, str(d.get("name") or "[Name]"), 44, INK, True)
    s.line([(s.w / 2 - 190, 250), (s.w / 2 + 190, 250)], bright, 1.5)
    s.words(130, 268, s.w - 260, 84, str(d.get("text") or ""), 16.5)
    s.words(100, 428, 200, 22, str(d.get("date") or f"{date.today():%d %B %Y}").lstrip("0"), 13)
    s.words(s.w - 300, 428, 200, 22, str(d.get("by") or ""), 13)
    for x, t in ((100, "Date"), (s.w - 300, "Signature")):
        s.line([(x, 454), (x + 200, 454)], INK, 0.8)
        s.words(x, 458, 200, 18, t, 10.5, SOFT)
    x, y = s.w / 2, 440
    s.shape([(x - 20, y + 20), (x - 28, y + 66), (x - 12, y + 56), (x, y + 68), (x, y + 20)], dark)
    s.shape([(x + 20, y + 20), (x + 28, y + 66), (x + 12, y + 56), (x, y + 68), (x, y + 20)], dark)
    s.oval(x, y, 34, 34, bright, dark, 2)
    s.oval(x, y, 25, 25, line="#ffffff", thick=1.2)
    return s


def person(text: str) -> dict:
    """Name, title and ways to reach somebody, from a line of words.

    Args:
        text (str): Such as "Asha Rao, design engineer, Voltix, asha@voltix.in, 98765 43210, voltix.in, Pune".

    Returns:
        dict: ``name``, ``role``, ``firm``, ``mail``, ``phone``, ``web`` and ``place``; those that were found.
    """
    out: dict[str, str] = {}

    def take(key: str, rx: str, t: str) -> str:
        """Take a part out of the words.

        Args:
            key (str): What it is.
            rx (str): How it looks.
            t (str): The words.

        Returns:
            str: What is left.
        """
        m = re.search(rx, t, re.I)
        if m:
            out[key] = m[0].strip(" ,;.")
            return t.replace(m[0], ",", 1)
        return t
    t = take("mail", r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    t = take("web", r"(?:https?://)?(?:www\.)?[\w-]+(?:\.[\w-]+)*\.(?:com|in|org|net|io|dev|ai|co|me|edu)\b(?:/\S*)?", t)
    t = take("phone", r"\+?\d[\d ()-]{7,}\d", t)
    for m in re.finditer(r"\b(name|title|role|job|company|firm|college|address|place|city)\s*(?::|=|is)\s*([^,;\n]+)", t, re.I):
        out[{"title": "role", "job": "role", "company": "firm", "college": "firm", "address": "place", "city": "place"}.get(m[1].lower(), m[1].lower())] = m[2].strip()
        t = t.replace(m[0], "")
    t = re.sub(r"\b(?:phone|mobile|e?-?mail|web(?:site)?|tel)\s*:?", "", t, flags=re.I)
    rest = [x.strip(" .:-") for x in re.split(r"[,;\n]| at (?=[A-Z])", t) if x.strip(" .:-")]
    for k in ("name", "role", "firm", "place"):
        if k not in out and rest:
            out[k] = rest.pop(0)
    if rest:
        out["place"] = ", ".join([out["place"], *rest])
    return out


def business_card(d: dict) -> list[Sheet]:
    """A business card of 90 by 54 mm, front and back.

    Args:
        d (dict): As from ``person``.

    Returns:
        list[Sheet]: Both sides.
    """
    dark, bright, paper = theme(f"{d.get('firm') or ''}{d.get('role') or ''}")
    f, w, h = Sheet(90 * MM, 54 * MM, paper, f"Business card: {d.get('name') or ''}"), 90 * MM, 54 * MM
    f.box(0, 0, 9, h, dark)
    f.words(26, 20, w - 46, 26, d.get("name") or "[Name]", 18, dark, True, "start")
    f.words(26, 45, w - 46, 16, d.get("role") or "", 9.5, INK, at="start")
    f.words(26, 59, w - 46, 14, d.get("firm") or "", 9.5, SOFT, at="start")
    rows = [d[k] for k in ("phone", "mail", "web", "place") if d.get(k)]
    for i, r in enumerate(rows):
        f.words(26, h - 20 - 13 * (len(rows) - i), w - 46, 12, r, 8.5, INK, at="start")
    b = Sheet(w, h, dark, "Back")
    b.words(24, h / 2 - 22, w - 48, 34, d.get("firm") or d.get("name") or "", 21, paper, True)
    b.box(w / 2 - 16, h / 2 + 20, 32, 3, bright)
    return [f, b]


def flyer(d: dict, picture: Optional[Path] = None, size: tuple[float, float] = A4) -> Sheet:
    """A flyer or poster: a picture above, the words below.

    Args:
        d (dict): ``title``, ``sub``, ``facts`` (when, where, price ...), ``lines`` and ``foot``.
        picture (Optional[Path]): What stands above. Optional.
        size (tuple[float, float]): Width and height. Defaults to A4.

    Returns:
        Sheet: It.
    """
    w, h = size
    dark, bright, paper = theme(f"{d.get('title') or ''} {d.get('sub') or ''}")
    s, m = Sheet(w, h, dark, str(d.get("title") or "Flyer")), w * 0.08
    lines, facts = [str(x) for x in d.get("lines") or []][:6], [str(x) for x in d.get("facts") or []][:4]
    cut = h * (0.42 if picture else 0.06)
    if picture:
        s.picture(0, 0, w, cut, picture)
        s.box(0, cut, w, 7, bright)
    y = cut + h * 0.035
    y = s.words(m, y, w - 2 * m, h * (0.15 if picture else 0.24), d.get("title") or "", w * 0.105, "#ffffff", True, "start", True) + 6
    y = s.words(m, y, w - 2 * m, h * 0.06, d.get("sub") or "", w * 0.036, bright, False, "start", True) + h * 0.02
    foot = h * 0.075 if d.get("foot") else h * 0.02
    band = h * 0.1 if facts else 0
    room = h - foot - band - h * 0.02 - y
    if lines:
        step = min(h * 0.05, room / len(lines))
        for x in lines:
            s.oval(m + 4, y + step / 2, 3.2, 3.2, bright)
            s.words(m + 18, y, w - 2 * m - 18, step, x, w * 0.029, "#ffffff", at="start")
            y += step
    if facts:
        each = (w - 2 * m + 10) / len(facts)
        for i, x in enumerate(facts):
            s.box(m + i * each, h - foot - band, each - 10, band - 6, bright, round_=8)
            s.words(m + i * each + 8, h - foot - band + 4, each - 26, band - 14, x, w * 0.032, dark, True)
    s.words(m, h - foot, w - 2 * m, foot, d.get("foot") or "", w * 0.024, paper)
    return s


def invitation(d: dict) -> Sheet:
    """An invitation card of 5 by 7 inches.

    Args:
        d (dict): As for a flyer.

    Returns:
        Sheet: It.
    """
    dark, bright, paper = theme(f"{d.get('title') or ''} {d.get('sub') or ''}")
    s = Sheet(360, 504, paper, str(d.get("title") or "Invitation"))
    s.box(14, 14, 332, 476, line=dark, thick=2, round_=12)
    s.box(20, 20, 320, 464, line=bright, thick=0.9, round_=8)
    for x in (120, 150, 180, 210, 240):
        s.oval(x, 48, 5 if x != 180 else 8, 5 if x != 180 else 8, bright if x % 60 else dark)
    s.words(44, 70, 272, 24, d.get("sub") or "You are invited", 13, SOFT)
    y = s.words(40, 100, 280, 100, d.get("title") or "", 34, dark, True, top=True)
    s.box(160, y + 12, 40, 2.5, bright)
    y = s.words(48, y + 28, 264, 90, "\n".join(str(x) for x in d.get("lines") or []), 13, top=True) + 16
    facts = [str(x) for x in d.get("facts") or []]
    each = min(30.0, (452 - y) / max(1, len(facts)))
    for x in facts:
        s.words(40, y, 280, each, x, 14.5, dark, True)
        y += each
    s.words(48, 456, 264, 20, d.get("foot") or "", 10.5, SOFT)
    return s


def menu(d: dict) -> Sheet:
    """A menu or price list.

    Args:
        d (dict): ``title``, ``sub`` and ``parts``: each a ``name`` and ``rows`` of ``what``, ``price`` and ``note``.

    Returns:
        Sheet: It.
    """
    dark, bright, paper = theme(f"menu {d.get('title') or ''}")
    parts = [p for p in d["parts"] if p.get("rows")][:8]
    rows = sum(len(p["rows"]) for p in parts)
    k = min(1.0, 640 / (rows * 34 + 52 * len(parts)))
    s = Sheet(*A4, paper, str(d.get("title") or "Menu"))
    s.box(20, 20, s.w - 40, s.h - 40, line=dark, thick=1.6)
    s.words(60, 44, s.w - 120, 46, s.title, 36, dark, True)
    s.words(60, 92, s.w - 120, 20, d.get("sub") or "", 13, SOFT)
    y = 128.0
    for p in parts:
        s.words(60, y, s.w - 120, 30 * k, str(p.get("name") or "").upper(), 15 * k + 1, bright if bright not in ("#e1b382", "#f2a600", "#e9b44c", "#f4a259") else dark, True)
        s.line([(s.w / 2 - 30, y + 33 * k), (s.w / 2 + 30, y + 33 * k)], bright, 1.6)
        y += 42 * k
        for r in p["rows"]:
            what, price = str(r.get("what") or ""), str(r.get("price") or "")
            s.words(64, y, s.w - 210, 18 * k, what, 13 * k, INK, True, "start")
            s.words(s.w - 164, y, 100, 18 * k, price, 13 * k, INK, True, "end")
            s.words(64, y + 17 * k, s.w - 210, 14 * k, str(r.get("note") or ""), 9.5 * k + 0.5, SOFT, at="start")
            y += 34 * k
        y += 10 * k
    return s


def banner(d: dict, size: tuple[int, int], picture: Optional[Path] = None) -> Sheet:
    """A banner for a profile, or a thumbnail.

    Args:
        d (dict): ``title`` and ``sub``.
        size (tuple[int, int]): Width and height in pixels.
        picture (Optional[Path]): What stands at the right. Optional.

    Returns:
        Sheet: It.
    """
    w, h = size
    dark, bright, _ = theme(str(d.get("title") or ""))
    s = Sheet(w, h, dark, str(d.get("title") or "Banner"))
    left = w * 0.07 if w / h < 3 or picture else w * 0.3                      # LinkedIn puts your photo over the lower left
    right = w * (0.55 if picture else 0.93)
    if picture:
        s.picture(w * 0.58, 0, w * 0.42, h, picture)
        s.box(w * 0.58 - 5, 0, 10, h, bright)
    else:
        for i in range(5):
            s.oval(w * (0.8 + 0.05 * i), h * (0.95 - 0.14 * i), h * 0.3, h * 0.3, line=bright, thick=max(1.5, h / 180))
    s.words(left, h * 0.2, right - left, h * 0.36, d.get("title") or "", h * 0.2, "#ffffff", True, "start")
    s.box(left, h * 0.6, h * 0.22, max(3, h * 0.014), bright)
    s.words(left, h * 0.65, right - left, h * 0.2, d.get("sub") or "", h * 0.085, "#ffffff", at="start", top=True)
    return s


def infographic(d: dict) -> Sheet:
    """An infographic: large figures and short points under each other.

    Args:
        d (dict): ``title``, ``sub``, ``parts`` (each ``figure``, ``head`` and ``text``) and ``foot``.

    Returns:
        Sheet: It.
    """
    parts = d["parts"][:9]
    dark, _, paper = theme(str(d.get("title") or ""))
    s = Sheet(600, 190 + 122 * len(parts) + 44, paper, str(d.get("title") or "Infographic"))
    s.box(0, 0, s.w, 160, dark)
    s.words(40, 28, 520, 72, s.title, 34, "#ffffff", True, "start")
    s.words(40, 106, 520, 36, d.get("sub") or "", 14, "#ffffff", at="start")
    for i, p in enumerate(parts):
        y, c = 184 + 122 * i, COLOURS[i % 8]
        s.box(40, y, 520, 108, "#ffffff", round_=12)
        s.box(40, y, 150, 108, tint(c, 0.2), round_=12)
        s.words(48, y + 10, 134, 88, str(p.get("figure") or i + 1), 32, INK, True)
        s.words(208, y + 12, 336, 24, str(p.get("head") or ""), 16, INK, True, "start")
        s.words(208, y + 38, 336, 60, str(p.get("text") or ""), 12.5, INK, at="start", top=True)
    s.words(40, s.h - 38, 520, 24, str(d.get("foot") or ""), 10, SOFT)
    return s


def tags(names: list[str], head: str = "") -> list[Sheet]:
    """Name tags or labels, ten to a page, with lines for cutting.

    Args:
        names (list[str]): What stands on them; a line break makes the second line smaller.
        head (str): What stands above each name. Defaults to ``''``.

    Returns:
        list[Sheet]: The pages.
    """
    out, w, h = [], 90 * MM, 54 * MM
    dark, _, _ = theme(head)
    for start in range(0, len(names), 10):
        s = Sheet(*A4, title="Name tags")
        for i, n in enumerate(names[start:start + 10]):
            x, y = (A4[0] - 2 * w) / 2 + (i % 2) * w, (A4[1] - 5 * h) / 2 + (i // 2) * h
            s.box(x, y, w, h, line=RULE, thick=0.5)
            if head:
                s.box(x, y, w, 34, dark)
                s.words(x + 10, y + 4, w - 20, 26, head, 13, "#ffffff", True)
            a, _, b = n.partition("\n")
            s.words(x + 12, y + 44, w - 24, 52, a, 27, bold=True)
            s.words(x + 12, y + 98, w - 24, 30, b, 13, SOFT)
        out.append(s)
    return out


def month_pages(first: date, months: int, marks: Optional[dict[str, str]] = None) -> list[Sheet]:
    """A calendar with a page for each month.

    Args:
        first (date): A day in the first month.
        months (int): How many.
        marks (Optional[dict[str, str]]): Days (ISO) and what is on them. Optional.

    Returns:
        list[Sheet]: A calendar with a page for each month.
    """
    out = []
    for k in range(months):
        y, m = first.year + (first.month - 1 + k) // 12, (first.month - 1 + k) % 12 + 1
        s = Sheet(A4[1], A4[0], title=f"{calendar.month_name[m]} {y}")
        s.words(40, 26, s.w - 80, 42, s.title, 30, bold=True, at="start")
        weeks = calendar.Calendar(0).monthdatescalendar(y, m)
        w, h = (s.w - 80) / 7, (s.h - 128) / len(weeks)
        for i, n in enumerate(calendar.day_name):
            s.words(40 + i * w, 74, w - 6, 20, n, 11, SOFT, True, "start")
        for r, week in enumerate(weeks):
            for c, d in enumerate(week):
                x, t = 40 + c * w, 98 + r * h
                s.box(x, t, w, h, tint(COLOURS[0], 0.06) if c > 4 else "", RULE, 0.8)
                s.words(x + 6, t + 4, 30, 20, str(d.day), 14, INK if d.month == m else RULE, d.month == m, "start")
                s.words(x + 6, t + 25, w - 12, h - 29, (marks or {}).get(d.isoformat(), "") if d.month == m else "", 10, at="start", top=True)
        out.append(s)
    return out


# -- charts ------------------------------------------------------------------------------------------------------------------

def figures(text: str) -> list[tuple[str, list[tuple[str, float]]]]:
    """Names and numbers of a chart, from words.

    Args:
        text (str): "jan 10, feb 20" or "sales: jan 10, feb 20; costs: jan 4, feb 6".

    Returns:
        list[tuple[str, list[tuple[str, float]]]]: Each series with its points.
    """
    out = []
    for part in re.split(r"[;\n]", text):
        m = re.match(r"\s*([^:,\d]{1,40}):\s*(.+)", part)
        rows = []
        for x in re.split(r",(?!\d{2,3}\b)|\band\b", (m[2] if m else part)):
            p = re.fullmatch(r"\s*(.+?)\s*(?:=|:|-|\bis\b)?\s*(?:rs\.?|₹|\$)?\s*(-?\d[\d,]*(?:\.\d+)?)\s*(%|k|lakhs?|crores?)?\s*", x, re.I)
            if p and p[1].strip(" :="):
                rows.append((p[1].strip(" :="), float(p[2].replace(",", "")) * {"k": 1e3, "l": 1e5, "c": 1e7}.get((p[3] or " ")[0].lower(), 1)))
        if rows:
            out.append((m[1].strip() if m else "", rows))
    return out


def chart(kind: str, title: str, data: list[tuple[str, list[tuple[str, float]]]], path: Path, unit: str = "") -> None:
    """Draw a chart.

    Args:
        kind (str): "bar", "line", "pie", "scatter" or "area".
        title (str): Its title.
        data (list[tuple[str, list[tuple[str, float]]]]): From ``figures``.
        path (Path): A PNG, SVG or PDF.
        unit (str): What the numbers are. Defaults to ``''``.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    names = list(dict.fromkeys(n for _, rows in data for n, _ in rows))
    flat = kind == "bar" and (len(names) > 9 or max(map(len, names)) > 12)
    fig = Figure(figsize=(9, max(5, 0.36 * len(names) * max(1, len(data) * 0.7) + 1.4) if flat else 5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    say = lambda v: f"{v:,.0f}" if float(v).is_integer() or abs(v) >= 1000 else f"{v:,.2f}".rstrip("0")        # noqa: E731
    if kind == "pie":
        rows = sorted((r for r in data[0][1] if r[1] > 0), key=lambda r: -r[1])
        if len(rows) > 7:
            rows = [*rows[:6], ("Other", sum(v for _, v in rows[6:]))]
        total = sum(v for _, v in rows)
        ax.pie([v for _, v in rows], colors=COLOURS, startangle=90, counterclock=False, labels=[f"{n}\n{say(v)} ({v / total:.0%})" for n, v in rows], wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2}, textprops={"color": INK, "fontsize": 10.5})
    else:
        at = {n: i for i, n in enumerate(names)}
        for j, (name, rows) in enumerate(data[:8]):
            c, xs, ys = COLOURS[j], [at[n] for n, _ in rows], [v for _, v in rows]
            if kind == "scatter" or kind in ("line", "area") and all(re.fullmatch(r"-?\d+(?:\.\d+)?", n) for n in names):
                xs = [float(re.sub(r"[^\d.-]", "", n) or i) for i, (n, _) in enumerate(rows)]
            if kind == "bar":
                b = 0.74 / len(data)
                place = [x + (j - (len(data) - 1) / 2) * b for x in xs]
                bars = (ax.barh if flat else ax.bar)(place, ys, b * 0.92, color=c, label=name)
                if len(names) * len(data) <= 24:
                    ax.bar_label(bars, labels=[say(v) for v in ys], padding=3, fontsize=9.5, color=INK)
            elif kind == "scatter":
                ax.scatter(xs, ys, s=46, color=c, edgecolors="white", label=name)
            else:
                ax.plot(xs, ys, color=c, linewidth=2, marker="o" if len(xs) < 25 else "", label=name)
                if kind == "area":
                    ax.fill_between(xs, ys, color=c, alpha=0.15)
        if kind == "bar" or kind in ("line", "area") and not all(re.fullmatch(r"-?\d+(?:\.\d+)?", n) for n in names):
            step = max(1, len(names) // 14) if not flat else 1
            (ax.set_yticks if flat else ax.set_xticks)(range(0, len(names), step), names[::step])
        if flat:
            ax.invert_yaxis()
        ax.grid(axis="x" if flat else "y", color="#e3e7ea", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(RULE)
        ax.tick_params(length=0, colors=SOFT)
        (ax.set_xlabel if flat else ax.set_ylabel)(unit, color=SOFT)
        if len(data) > 1:
            ax.legend(frameon=False, ncols=min(4, len(data)), loc="upper left", bbox_to_anchor=(0, 1.1))
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", color=INK, pad=28 if len(data) > 1 and kind != "pie" else 14)
    fig.savefig(path, dpi=200)


# -- puzzles -----------------------------------------------------------------------------------------------------------------

def _solve(g: list[int], most: int = 2) -> int:
    """How many solutions a sudoku has; the grid holds one afterwards when the search stops at it.

    Args:
        g (list[int]): 81 numbers, 0 for empty.
        most (int): Where to stop. Defaults to ``2``.

    Returns:
        int: The count.
    """
    best: Optional[tuple[int, list[int]]] = None
    for i in range(81):
        if not g[i]:
            r, c = divmod(i, 9)
            used = {g[r * 9 + k] for k in range(9)} | {g[k * 9 + c] for k in range(9)} | {g[(r // 3 * 3 + k // 3) * 9 + c // 3 * 3 + k % 3] for k in range(9)}
            free = [n for n in range(1, 10) if n not in used]
            if best is None or len(free) < len(best[1]):
                best = (i, free)
                if len(free) < 2:
                    break
    if best is None:
        return 1
    n = 0
    for v in best[1]:
        g[best[0]] = v
        n += _solve(g, most - n)
        if n >= most:
            return n
    g[best[0]] = 0
    return n


def sudoku(level: str, rnd: random.Random) -> tuple[list[int], list[int]]:
    """A sudoku with exactly one solution.

    Args:
        level (str): "easy", "medium" or "hard".
        rnd (random.Random): Chance.

    Returns:
        tuple[list[int], list[int]]: The puzzle and its solution, 81 numbers each.
    """
    order = [list(range(3)) for _ in range(6)]
    for o in order:
        rnd.shuffle(o)
    rows = [3 * b + r for i, b in enumerate(order[0]) for r in order[1 + i]]
    cols = [3 * b + c for b in order[4] for c in order[5]]
    names = rnd.sample(range(1, 10), 9)
    done = [names[(r * 3 + r // 3 + c) % 9] for r in rows for c in cols]
    puzzle, left = list(done), {"easy": 40, "hard": 26}.get(level, 32)
    for i in rnd.sample(range(81), 81):
        if sum(map(bool, puzzle)) <= left:
            break
        was, puzzle[i] = puzzle[i], 0
        if _solve(list(puzzle)) != 1:
            puzzle[i] = was
    return puzzle, done


def sudoku_page(puzzle: list[int], title: str, given: Optional[list[int]] = None) -> Sheet:
    """A sudoku on paper.

    Args:
        puzzle (list[int]): 81 numbers.
        title (str): The title.
        given (Optional[list[int]]): For a solution: the numbers that were there from the start. Optional.

    Returns:
        Sheet: A sudoku on paper.
    """
    s, c = Sheet(*A4, title=title), 52.0
    x0, y0 = (A4[0] - 9 * c) / 2, 150.0
    s.words(40, 60, A4[0] - 80, 40, title, 26, bold=True)
    for i, n in enumerate(puzzle):
        r, k = divmod(i, 9)
        if n:
            own = given is not None and not given[i]
            s.words(x0 + k * c, y0 + r * c, c, c, str(n), 25, COLOURS[0] if own else INK, not own)
    for i in range(10):
        t = 2.4 if i % 3 == 0 else 0.7
        s.line([(x0 + i * c, y0 - 1), (x0 + i * c, y0 + 9 * c + 1)], INK, t)
        s.line([(x0 - 1, y0 + i * c), (x0 + 9 * c + 1, y0 + i * c)], INK, t)
    return s


def maze(cols: int, rows: int, rnd: random.Random, title: str = "Maze") -> list[Sheet]:
    """A maze with one way through, and its solution.

    Args:
        cols (int): Its width in cells.
        rows (int): Its height in cells.
        rnd (random.Random): Chance.
        title (str): The title. Defaults to ``'Maze'``.

    Returns:
        list[Sheet]: Two pages.
    """
    open_, seen, stack, came = set(), {(0, 0)}, [(0, 0)], {}
    while stack:
        x, y = stack[-1]
        ways = [(x + a, y + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)) if 0 <= x + a < cols and 0 <= y + b < rows and (x + a, y + b) not in seen]
        if not ways:
            stack.pop()
            continue
        n = rnd.choice(ways)
        seen.add(n)
        came[n] = (x, y)
        open_ |= {((x, y), n), (n, (x, y))}
        stack.append(n)
    way = [(cols - 1, rows - 1)]
    while way[-1] in came:
        way.append(came[way[-1]])
    c, out = min(500 / cols, 660 / rows), []
    x0, y0 = (A4[0] - c * cols) / 2, 110.0
    for shown in (False, True):
        s = Sheet(*A4, title=title + (", solution" if shown else ""))
        s.words(40, 40, A4[0] - 80, 36, s.title, 24, bold=True)
        if shown:
            s.line([(x0 + (x + 0.5) * c, y0 + (y + 0.5) * c) for x, y in way], COLOURS[7], c * 0.22)
        for y in range(rows):
            for x in range(cols):
                if ((x, y), (x + 1, y)) not in open_ and (x, y) != (cols - 1, rows - 1):
                    s.line([(x0 + (x + 1) * c, y0 + y * c), (x0 + (x + 1) * c, y0 + (y + 1) * c)], INK, 1.5)
                if ((x, y), (x, y + 1)) not in open_:
                    s.line([(x0 + x * c, y0 + (y + 1) * c), (x0 + (x + 1) * c, y0 + (y + 1) * c)], INK, 1.5)
        s.line([(x0, y0), (x0 + cols * c, y0)], INK, 1.5)
        s.line([(x0, y0 + c), (x0, y0 + rows * c)], INK, 1.5)
        s.words(x0 - 60, y0, 54, c, "Start", 12, at="end")
        s.words(x0 + cols * c + 6, y0 + (rows - 1) * c, 54, c, "End", 12, at="start")
        out.append(s)
    return out


def word_search(words: list[str], rnd: random.Random, title: str) -> list[Sheet]:
    """A square of letters with words hidden in it, and its solution.

    Args:
        words (list[str]): The words.
        rnd (random.Random): Chance.
        title (str): The title.

    Returns:
        list[Sheet]: Two pages.
    """
    names = {re.sub(r"[^A-Z]", "", w.upper()): w for w in words}
    todo = sorted((w for w in names if 3 <= len(w) <= 16), key=len, reverse=True)[:18]
    n = max(12, len(todo[0]) + 1 if todo else 12, round((sum(map(len, todo)) * 1.9) ** 0.5))
    grid: dict[tuple[int, int], str] = {}
    marks = []
    for w in todo:
        for _ in range(400):
            a, b = rnd.choice(((1, 0), (0, 1), (1, 1), (1, -1), (-1, 0), (0, -1)))
            x, y = rnd.randrange(n), rnd.randrange(n)
            cells = [(x + a * i, y + b * i) for i in range(len(w))]
            if all(0 <= p < n and 0 <= q < n and grid.get((p, q), ch) == ch for (p, q), ch in zip(cells, w)):
                grid.update(zip(cells, w))
                marks.append((w, cells))
                break
    fill = {(x, y): grid.get((x, y)) or rnd.choice("ABCDEFGHIKLMNOPRSTUVW") for x in range(n) for y in range(n)}
    out, c = [], min(32.0, 500 / n)
    for shown in (False, True):
        s = Sheet(*A4, title=title + (", solution" if shown else ""))
        s.words(40, 40, A4[0] - 80, 40, s.title, 25, bold=True)
        x0, y0 = (A4[0] - n * c) / 2, 100.0
        s.box(x0 - 6, y0 - 6, n * c + 12, n * c + 12, line=INK, thick=1.4, round_=6)
        if shown:
            for _, cells in marks:
                s.line([(x0 + (p + 0.5) * c, y0 + (q + 0.5) * c) for p, q in (cells[0], cells[-1])], tint(COLOURS[3], 0.6), c * 0.7)
        for (x, y), ch in fill.items():
            s.words(x0 + x * c, y0 + y * c, c, c, ch, c * 0.58)
        for i, (w, _) in enumerate(sorted(marks)):
            s.words(60 + (i % 3) * 160, y0 + n * c + 24 + (i // 3) * 22, 155, 20, names[w], 13, at="start")
        out.append(s)
    return out


def crossword(rows: list[tuple[str, str]], rnd: random.Random, title: str) -> tuple[list[Sheet], int]:
    """A crossword and its solution.

    Args:
        rows (list[tuple[str, str]]): Answers and clues.
        rnd (random.Random): Chance.
        title (str): The title.

    Returns:
        tuple[list[Sheet], int]: The pages, and how many words found a place.

    Raises:
        ValueError: When the words don't cross.
    """
    clue = {re.sub(r"[^A-Z]", "", a.upper()): c for a, c in rows}
    names = [w for w in clue if 3 <= len(w) <= 14]
    best: list[tuple[str, int, int, int]] = []
    for _ in range(60):
        order = sorted(names, key=lambda w: -len(w) + rnd.random() * 4)
        put, grid = [], {}
        for w in order:
            spots = []
            if not grid:
                spots = [(0, 0, 0, 0)]
            for (gx, gy), ch in grid.items():
                for i, wc in enumerate(w):
                    if wc != ch:
                        continue
                    for down in (0, 1):
                        x, y = (gx, gy - i) if down else (gx - i, gy)
                        cells = [(x, y + k) if down else (x + k, y) for k in range(len(w))]
                        ends = [(x, y - 1), (x, y + len(w))] if down else [(x - 1, y), (x + len(w), y)]
                        if any(e in grid for e in ends):
                            continue
                        cross, fits = 0, True
                        for (p, q), c in zip(cells, w):
                            if (p, q) in grid:
                                cross += 1
                                fits &= grid[(p, q)] == c
                            else:
                                fits &= not any(z in grid for z in ([(p - 1, q), (p + 1, q)] if down else [(p, q - 1), (p, q + 1)]))
                        xs, ys = [p for p, _ in [*grid, *cells]], [q for _, q in [*grid, *cells]]
                        if fits and cross < len(w) and max(max(xs) - min(xs), max(ys) - min(ys)) < 17:
                            spots.append((cross * 10 - (max(xs) - min(xs)) - (max(ys) - min(ys)), x, y, down))
            if spots:
                _, x, y, down = max(spots, key=lambda t: (t[0], rnd.random()))
                put.append((w, x, y, down))
                grid.update({((x, y + k) if down else (x + k, y)): c for k, c in enumerate(w)})
        if len(put) > len(best):
            best = put
        if len(best) == len(names):
            break
    if len(best) < 3:
        raise ValueError("Too few of the words cross each other for a crossword. Give me more words, or a wider topic")
    left, top = min(x for _, x, _, _ in best), min(y for _, _, y, _ in best)
    best = [(w, x - left, y - top, d) for w, x, y, d in best]
    grid = {((x, y + k) if d else (x + k, y)): c for w, x, y, d in best for k, c in enumerate(w)}
    starts = sorted({(y, x) for _, x, y, _ in best})
    no = {(x, y): i for i, (y, x) in enumerate(starts, 1)}
    wide, high = max(x for x, _ in grid) + 1, max(y for _, y in grid) + 1
    c, out = min(30.0, 500 / wide, 420 / high), []
    for shown in (False, True):
        s = Sheet(*A4, title=title + (", solution" if shown else ""))
        s.words(40, 34, A4[0] - 80, 36, s.title, 24, bold=True)
        x0, y0 = (A4[0] - wide * c) / 2, 84.0
        for (x, y), ch in grid.items():
            s.box(x0 + x * c, y0 + y * c, c, c, "#ffffff", INK, 1)
            if (x, y) in no:
                s.words(x0 + x * c + 2, y0 + y * c + 1, c * 0.6, c * 0.36, str(no[(x, y)]), c * 0.27, at="start")
            if shown:
                s.words(x0 + x * c, y0 + y * c + c * 0.16, c, c * 0.8, ch, c * 0.56, bold=True)
        y1 = y0 + high * c + 22
        if not shown:
            for k, head in enumerate(("Across", "Down")):
                x, y = 44 + k * 260, y1
                mine = sorted((no[(p, q)], w) for w, p, q, d in best if d == k)
                y = s.words(x, y, 244, 20, head, 14, bold=True, at="start", top=True) + 4
                each = min(30.0, (A4[1] - 34 - y) / max(1, len(mine)))
                for i, w in mine:
                    s.words(x, y, 20, each, str(i), min(10.5, each * 0.7), bold=True, at="start", top=True)
                    s.words(x + 20, y, 226, each, f"{clue[w]} ({len(w)})", min(10.5, each * 0.7), at="start", top=True)
                    y += each
        out.append(s)
    return out, len(best)


_CODE128 = "212222222122222221121223121322131222122213122312132212221213221312231212112232122132122231113222123122123221223211221132221231213212223112312131311222321122321221312212322112322211212123212321232121111323131123131321112313132113132311211313231113231311112133112331132131113123113321133121313121211331231131213113213311213131311123311321331121312113312311332111314111221411431111111224111422121124121421141122141221112214112412122114122411142112142211241211221114413111241112134111111242121142121241114212124112124211411212421112421211212141214121412121111143111341131141114113114311411113411311113141114131311141411131211412211214211232"


def barcode(text: str) -> Sheet:
    """A bar code of the kind Code 128, which holds any English letters and digits.

    Args:
        text (str): What it says.

    Returns:
        Sheet: It.

    Raises:
        ValueError: For other letters, or too many.
    """
    if not text or len(text) > 48 or not all(32 <= ord(c) < 127 for c in text):
        raise ValueError("A bar code holds up to 48 English letters and digits. For anything else say \"make a QR code for …\"")
    codes = [104, *(ord(c) - 32 for c in text)]
    codes.append((codes[0] + sum(i * c for i, c in enumerate(codes[1:], 1))) % 103)
    bars = "".join(_CODE128[c * 6:c * 6 + 6] for c in codes) + "2331112"
    k, x = 1.6, 16.0
    s = Sheet(sum(map(int, bars)) * k + 32, 104, title=f"Bar code: {text}")
    for i, b in enumerate(bars):
        if i % 2 == 0:
            s.box(x, 12, int(b) * k, 66, "#000000")
        x += int(b) * k
    s.words(10, 82, s.w - 20, 16, text, 12, "#000000")
    return s


def good_flyer(d: Any) -> bool:
    """Whether the words of a flyer can be used.

    Args:
        d (Any): They.

    Returns:
        bool: True if so.
    """
    return bool(str(d["title"]).strip()) and all(isinstance(d.get(k, []), list) for k in ("lines", "facts"))
