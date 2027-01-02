"""
modules/dionysus/skills.py

Dionysus's deeper sense of your taste: a profile learned from your ratings, used to put your own lists in order, and
marathons that fit the time you have.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Optional

from core.skills import Skills, listed, plural

SKILLS = Skills("dionysus")
_KIND = {"watch": "watchlist", "read": "reading list", "play": "games", "listen": "music"}


def _facts(di: Any, title: str) -> Optional[dict]:
    """What the film database says about a title, asked once per run.

    Args:
        di (Any): Dionysus.
        title (str): The title.

    Returns:
        Optional[dict]: Its record, or None without a key or a match.
    """
    cache = di.__dict__.setdefault("_title_facts", {})
    key = title.lower()
    if key not in cache:
        cache[key] = di._fetch_omdb(title, "")
    return cache[key]


def _features(rec: Optional[dict]) -> list[str]:
    """What a film can be liked for.

    Args:
        rec (Optional[dict]): Its record.

    Returns:
        list[str]: Genres, director, lead actors and decade.
    """
    if not rec:
        return []
    split = lambda k, n: [x.strip() for x in str(rec.get(k) or "").split(",")[:n] if x.strip() not in ("", "N/A")]     # noqa: E731
    year = re.search(r"(?:19|20)\d\d", str(rec.get("Year") or ""))
    return [f"genre:{g}" for g in split("Genre", 4)] + [f"director:{d}" for d in split("Director", 2)] + [f"actor:{a}" for a in split("Actors", 3)] + ([f"decade:{year[0][:3]}0s"] if year else [])


def learn(rated: list[tuple[float, list[str]]]) -> tuple[float, dict[str, tuple[float, int]]]:
    """How much each feature adds to your rating.

    Args:
        rated (list[tuple[float, list[str]]]): Rating and features of each title.

    Returns:
        tuple[float, dict[str, tuple[float, int]]]: Your mean rating, and feature -> effect and count. Rare features are pulled towards zero,
        and effects are worked out together, so an actor isn't praised for a genre you like anyway.
    """
    mean = sum(r for r, _ in rated) / len(rated)
    count: dict[str, int] = defaultdict(int)
    for _, fs in rated:
        for f in fs:
            count[f] += 1
    eff = {f: 0.0 for f, n in count.items() if n >= 2 or f.startswith("director")}
    for _ in range(25):
        for f in eff:
            left = sum(r - mean - sum(eff.get(g, 0.0) for g in fs if g != f) for r, fs in rated if f in fs)
            eff[f] = left / (count[f] + 3.0)
    return mean, {f: (v, count[f]) for f, v in eff.items()}


@SKILLS.add("dionysus_taste_profile", r"(?:what is|what's|show|describe) my taste(?: in (?:films?|movies?|shows?|books?))?(?: like)?", r"what kind of (?:films?|movies?|shows?|books?) do i like", r"(?:rank|sort|order) my (?:watchlist|watch list) by my taste", r"what (?:on|from) my (?:watchlist|watch list) (?:would|will|should) i (?:like|enjoy|love|watch)(?: (?:most|next|first))?")
def taste(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """What your ratings say you like, and which of your own watchlist fits best.

    Say, for example: "what on my watchlist would I like most".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The profile.
    """
    done = [r for r in di.db.list_finished() if r.get("rating") is not None]
    if len(done) < 3:
        raise ValueError("I need a few ratings first. Say \"I finished Dune, 4 stars\" for things you've watched, read or played")
    lines: list[str] = []
    by: dict[str, list[float]] = defaultdict(list)
    for r in done:
        by[r["kind"]].append(float(r["rating"]))
    lines.append(f"From {plural(len(done), 'rating')}: " + listed([f"{_KIND.get(k, k)} {sum(v) / len(v):.1f} on average ({len(v)})" for k, v in sorted(by.items(), key=lambda x: -len(x[1]))]) + ".")
    films = [(float(r["rating"]), _features(_facts(di, r["title"])), r["title"]) for r in done if r["kind"] == "watch"][:40]
    known = [(r, f) for r, f, _ in films if f]
    data: dict = {"ratings": len(done)}
    if len(known) >= 4:
        mean, eff = learn(known)
        ranked = sorted(eff.items(), key=lambda x: -x[1][0])
        name = lambda f: f.split(":", 1)[1]                 # noqa: E731
        up, down = [name(f) for f, (v, _) in ranked if v > 0.12][:5], [name(f) for f, (v, _) in ranked[::-1] if v < -0.12][:3]
        if up:
            lines.append(f"You rate these higher than usual: {listed(up)}.")
        if down:
            lines.append(f"And these lower: {listed(down)}.")
        picks = []
        for r in di.db.list_open("watch")[:25]:
            fs = _features(_facts(di, r["title"]))
            if fs:
                parts = sorted(((eff[f][0], name(f)) for f in fs if f in eff), reverse=True)
                picks.append((mean + sum(v for v, _ in parts), r["title"], [n for v, n in parts if v > 0.05][:2]))
        picks.sort(reverse=True)
        if picks:
            lines.append("From your watchlist, best fit first:")
            lines += [f"- {t}: about {min(5.0, max(1.0, s)):.1f}{f' ({listed(w)})' if w else ''}" for s, t, w in picks[:5]]
        data.update(likes=up, dislikes=down, picks=[[t, round(s, 2)] for s, t, _ in picks])
    else:
        best = sorted(done, key=lambda r: -float(r["rating"]))[:3]
        lines.append(f"Your favourites so far: {listed([r['title'] for r in best])}.")
        if len(films) >= 4:
            lines.append("To learn genres, directors and actors I need a free key from omdbapi.com as OMDB_API_KEY in .env.")
    return "\n".join(lines), data


def choose(items: list[dict], minutes: int, pause: int) -> list[dict]:
    """The titles that give the most liking in the time.

    Args:
        items (list[dict]): ``title``, ``minutes`` and ``worth``.
        minutes (int): Time available.
        pause (int): Break between two titles.

    Returns:
        list[dict]: The chosen ones.
    """
    best: dict[int, tuple[float, list[int]]] = {0: (0.0, [])}
    for i, x in enumerate(items):
        need = x["minutes"] + pause
        for t, (w, got) in sorted(best.items(), reverse=True):
            if t + need <= minutes + pause and best.get(t + need, (-1.0, []))[0] < w + x["worth"]:
                best[t + need] = (w + x["worth"], got + [i])
    return [items[i] for i in max(best.values(), key=lambda b: b[0])[1]]


@SKILLS.add("dionysus_marathon", r"plan (?:me )?(?:a |an )?(?:movie|film|tv|binge|watch)?\s*(?:marathon|movie night|film night)(?: (?:from|between) (?P<a>[\d:. ]+(?:am|pm)?) (?:to|until|and|till) (?P<b>[\d:. ]+(?:am|pm)?|midnight))?(?: (?:in|for|with) (?P<h>\d+(?:\.\d+)?) hours?)?(?:\s*[:,]\s*(?P<titles>.+))?")
def marathon(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Films that fit an evening, from what you name or your watchlist, with breaks.

    Say, for example: "plan a movie marathon from 6 pm to midnight".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``a`` and ``b`` or ``h`` for the time, ``titles`` for the choice.

    Returns:
        tuple[str, dict]: The running order.
    """
    def clock(x: str, late: bool = False) -> int:
        """A time as minutes.

        Args:
            x (str): The time.
            late (bool): Whether a bare hour means the evening. Defaults to ``False``.

        Returns:
            int: Minutes after midnight.
        """
        if "midnight" in x.lower():
            return 1440
        k = re.search(r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?", x, re.I)
        h = int(k[1]) % 24
        if (k[3] or "").lower() == "pm" and h < 12 or not k[3] and late and h < 12:
            h += 12
        elif (k[3] or "").lower() == "am" and h == 12:
            h = 0
        return h * 60 + int(k[2] or 0)
    if m.get("a") and m.get("b"):
        start = clock(m["a"], late=not re.search(r"am|pm", m["a"], re.I))
        end = clock(m["b"], late=not re.search(r"am|pm", m["b"], re.I) and "midnight" not in m["b"].lower())
        total = (end - start) % 1440 or 1440
    else:
        start, total = 18 * 60, int(float(m.get("h") or 6) * 60)
    items, guessed = [], []
    named = [t for t in re.split(r"\s*(?:,|;|\n| and (?=[A-Z\d]))\s*", m.get("titles") or "") if t]
    pool = [(t, None) for t in named] or [(r["title"], r) for r in di.db.list_open("watch")]
    if not pool:
        raise ValueError("Your watchlist is empty. Name the films, or add some: \"add Dune to my watchlist\"")
    for t, _ in pool[:40]:
        k = re.search(r"\(?\b(\d{2,3})\s*(?:min(?:utes)?|m)?\)?$", t)
        name = t[:k.start()].strip(" (,-") if k and len(t[:k.start()].strip()) > 1 else t
        rec = _facts(di, name)
        run = re.search(r"\d+", str((rec or {}).get("Runtime") or ""))
        mins = int(k[1]) if k and name != t else int(run[0]) if run else 120
        if not (k and name != t) and not run:
            guessed.append(name)
        try:
            worth = float((rec or {}).get("imdbRating") or 7)
        except ValueError:
            worth = 7.0
        items.append({"title": name, "minutes": mins, "worth": worth})
    got = choose(items, total, 15)
    if not got:
        raise ValueError(f"Nothing there fits into {total // 60} h {total % 60} min")
    got.sort(key=lambda x: -x["minutes"])                   # the long one while everyone is awake
    lines, t = [], start
    for i, x in enumerate(got):
        lines.append(f"- {t // 60 % 24:02d}:{t % 60:02d} {x['title']} ({x['minutes']} min)")
        t += x["minutes"] + (15 if i < len(got) - 1 else 0)
    lines.insert(0, f"{plural(len(got), 'title')}, done by {t // 60 % 24:02d}:{t % 60:02d} with 15-minute breaks:")
    out = [x["title"] for x in items if x not in got]
    if out and named:
        lines.append(f"No room for {listed(out[:4])}.")
    off = [x["title"] for x in got if x["title"] in guessed]
    if off:
        lines.append(f"I assumed 120 minutes for {listed(off)}. Give the length, such as \"{off[0]} 140 min\", to be exact.")
    return "\n".join(lines), {"order": got, "end": t % 1440}

from modules.dionysus import api_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(api_skills.SKILLS.items)

from modules.dionysus import night_skills, party_skills, play_skills  # noqa: E402

# A move in an open game comes first; the room's games come before the ones in the chat.
_NEW = {k: v for x in (night_skills, party_skills, play_skills) for k, v in x.SKILLS.items.items()}
_ORDER = ("dionysus_game_move", "dionysus_party_game", "dionysus_party_room", "dionysus_party_checklist", "dionysus_party_quantities")
_OLD = dict(SKILLS.items)
SKILLS.items.clear()
SKILLS.items.update({**{k: _NEW[k] for k in _ORDER}, **_OLD, **_NEW})

from modules.dionysus import listen_skills  # noqa: E402  (last: "play ..." is the widest phrase)

SKILLS.items.update(listen_skills.SKILLS.items)
