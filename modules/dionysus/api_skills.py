"""
modules/dionysus/api_skills.py

Leisure, from free public services: where a film can be streamed, the next episode, books, podcasts, radio, games, anime, similar
artists, sport, and a joke or a fact in between.
"""
from __future__ import annotations

import html
import random
import re
from datetime import date, datetime, timezone
from typing import Any, Callable, Optional

from core import api_hub as hub
from core.free_apis import FreeAPIError, fx_rate
from core.skills import Skills, listed, plural

SKILLS = Skills("dionysus")
_TMDB = "https://api.themoviedb.org/3/"


def _plain(t: Any, sentences: int = 2) -> str:
    """The first sentences of a text, without tags.

    Args:
        t (Any): Perhaps HTML.
        sentences (int): How many. Defaults to ``2``.

    Returns:
        str: Plain text.
    """
    words = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", str(t or ""))).split())
    return " ".join(re.split(r"(?<=[.!?]) ", words)[:sentences])


def _one(m: dict, *names: str) -> str:
    """The first named part that is filled.

    Args:
        m (dict): The parts of the request.
        *names (str): Their names.

    Returns:
        str: The value, or "".
    """
    return next((m[n].strip().strip("\"'“”") for n in names if m.get(n)), "")


def _near(ch: Any) -> str:
    """The country whose streaming services count.

    Args:
        ch (Any): Dionysus.

    Returns:
        str: Two letters.
    """
    return str((getattr(ch, "config", None) or {}).get("country", "IN")).upper()[:2]


@SKILLS.add("dionysus_where_to_watch", r"where (?:can|could|do|to) (?:i |we |you )?(?:watch|stream|see) (?P<t>.+?)(?: (?:online|in india|legally))?", r"(?:which|what) (?:streaming )?(?:service|app|platform|ott) (?:has|is) (?P<t2>.+?)(?: on)?", r"is (?P<t3>.+?) (?:on|streaming on) (?P<s>netflix|prime(?: video)?|amazon prime|hotstar|jiohotstar|sony ?liv|zee5|apple tv)")
def where_to_watch(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """The streaming services that have a film or series in your country.

    Say, for example: "where can I watch Interstellar".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``t`` is the title, ``s`` a service.

    Returns:
        tuple[str, dict]: Where it is.

    Raises:
        ValueError: When the title isn't known.
    """
    want = _one(m, "t", "t2", "t3")
    if not want:
        raise ValueError("Which film or series?")
    land = _near(di)
    rows = [r for r in (hub.get("tmdb", _TMDB + "search/multi", {"query": want, "region": land}, ttl=86400) or {}).get("results") or [] if r.get("media_type") in ("movie", "tv")]
    if not rows:
        raise ValueError(f"I find no film or series called {want}")
    exact = [r for r in rows if (r.get("title") or r.get("name") or "").lower() == want.lower()]
    r = max(exact or rows[:3], key=lambda x: x.get("popularity") or 0)
    title, year = r.get("title") or r.get("name"), (r.get("release_date") or r.get("first_air_date") or "")[:4]
    d = ((hub.get("tmdb", f"{_TMDB}{r['media_type']}/{r['id']}/watch/providers", ttl=43200) or {}).get("results") or {}).get(land) or {}
    got = {k: list(dict.fromkeys(p["provider_name"] for p in d.get(k) or [])) for k in ("flatrate", "free", "ads", "rent", "buy")}
    sub, free = got["flatrate"], got["free"] + got["ads"]
    data = {"title": title, "year": year, **got}
    asked = m.get("s", "").lower()
    if asked:
        key = {"prime": "prime", "prime video": "prime", "amazon prime": "prime", "jiohotstar": "hotstar", "sony liv": "sony", "sonyliv": "sony"}.get(asked, asked.split()[0])
        yes = [p for p in sub + free if key in p.lower().replace(" ", "") or key in p.lower()]
        if yes:
            return f"Yes, {title} ({year}) is on {listed(yes)}.", data
        return f"No, {title} ({year}) isn't on {asked.title()} in {land}." + (f" It is on {listed(sub + free)}." if sub + free else ""), data
    parts = ([f"with a subscription on {listed(sub)}"] if sub else []) + ([f"free on {listed(free)}"] if free else []) + ([f"to rent on {listed(got['rent'][:4])}"] if got["rent"] else [])
    if not parts:
        return f"{title} ({year}) isn't streamed in {land} right now, as far as JustWatch knows.", data
    return f"{title} ({year}): {'; '.join(parts)}. From JustWatch by way of TMDB.", data


@SKILLS.add("dionysus_trending", r"(?:what(?:'s| is| are) )?(?:the )?(?:trending|popular|hot)(?: (?P<k>movies?|films?|shows?|series|tv))?(?: (?:right now|now|today|this week))?", r"what (?:is everyone|are people) watching(?: (?:right now|now|this week))?")
def trending(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """The films and series most people look at this week.

    Say, for example: "what's trending this week".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``k`` is films or series.

    Returns:
        tuple[str, dict]: The list.
    """
    kind = "movie" if re.search(r"movie|film", m.get("k", ""), re.I) else "tv" if m.get("k") else "all"
    rows = [{"title": r.get("title") or r.get("name"), "year": (r.get("release_date") or r.get("first_air_date") or "")[:4], "kind": "film" if r.get("media_type", kind) == "movie" else "series", "rating": round(r.get("vote_average") or 0, 1)} for r in (hub.get("tmdb", f"{_TMDB}trending/{kind}/week", ttl=21600) or {}).get("results") or [] if r.get("media_type", kind) != "person"][:10]
    return "Popular this week:\n" + "\n".join(f"- {r['title']} ({r['kind']}, {r['year']}), {r['rating']} of 10" for r in rows) + "\nSay \"add ... to my watchlist\" for one you like.", {"titles": rows}


@SKILLS.add("dionysus_tv_schedule", r"when (?:is|does|will) (?:the )?next (?:episode|season) of (?P<t>.+?)(?: (?:come out|air|out|release|on))?", r"(?:is there|will there be) (?:a |another )?(?:new|next) (?:episode|season) of (?P<t2>.+)", r"has (?P<t3>.+?) (?:ended|been cancelled|been canceled|been renewed)")
def next_episode(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """When a series goes on.

    Say, for example: "when is the next episode of Severance".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``t`` is the series.

    Returns:
        tuple[str, dict]: The next and the last episode.

    Raises:
        ValueError: When the series isn't known.
    """
    want = _one(m, "t", "t2", "t3")
    d = hub.get("tvmaze", "https://api.tvmaze.com/singlesearch/shows", {"q": want, "embed[]": "nextepisode"}, ttl=21600) if want else None
    if not d:
        raise ValueError(f"I find no series called {want}" if want else "Which series?")
    nxt = ((d.get("_embedded") or {}).get("nextepisode"))
    at = (d.get("webChannel") or d.get("network") or {}).get("name")
    where = f" on {at}" if at else ""
    data = {"show": d["name"], "state": d.get("status"), "next": nxt and nxt.get("airdate")}
    if nxt:
        day = date.fromisoformat(nxt["airdate"])
        left = (day - date.today()).days
        return f"{d['name']}, season {nxt['season']} episode {nxt.get('number') or '?'} (\"{nxt['name']}\") comes on {day:%A, %d %B %Y}{where}, {'today' if left == 0 else 'tomorrow' if left == 1 else f'in {left} days'}.", data
    if d.get("status") == "Ended":
        return f"{d['name']} has ended" + (f"; the last episode was on {d['ended']}" if d.get("ended") else "") + ".", data
    return f"No date is known for the next episode of {d['name']}{where}. The series is listed as {str(d.get('status') or 'unknown').lower()}.", data


@SKILLS.add("dionysus_podcast", r"(?:find|search(?: for)?|recommend|suggest)(?: me)? (?:a |some |good )*podcasts? (?:about|on|for) (?P<q>.+)", r"(?:find|look up) the podcast (?P<q2>.+)")
def podcast(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Podcasts about a subject.

    Say, for example: "find a podcast about engineering".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``q`` is the subject.

    Returns:
        tuple[str, dict]: Podcasts about a subject.

    Raises:
        ValueError: When there is none.
    """
    q = _one(m, "q", "q2")
    d = (hub.get("itunes", "https://itunes.apple.com/search", {"term": q, "entity": "podcast", "limit": 6, "country": _near(di)}, ttl=86400) or {}) if q else {}
    rows = [{"title": r["collectionName"], "by": r.get("artistName"), "episodes": r.get("trackCount"), "last": (r.get("releaseDate") or "")[:10], "url": r.get("collectionViewUrl", "").split("?")[0]} for r in d.get("results") or []]
    if not rows:
        raise ValueError(f"I find no podcast about {q}" if q else "About what?")
    return f"Podcasts about {q}:\n" + "\n".join(f"- {r['title']} by {r['by']}, last episode {r['last']} {r['url']}" for r in rows), {"podcasts": rows}


@SKILLS.add("dionysus_radio", r"(?:find|search(?: for)?|look for)(?: me)? (?:the |a )?(?:(?:online|internet|live) )?radio (?:station )?(?P<q>.+)", r"(?:find|list|show)(?: me)? (?P<q2>[\w ]+?) radio stations?")
def radio(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Radio stations you can listen to in the browser.

    Say, for example: "find the radio station mirchi".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``q`` is a name, language or style.

    Returns:
        tuple[str, dict]: The stations.

    Raises:
        ValueError: When there is none.
    """
    q = _one(m, "q", "q2")
    if not q:
        raise ValueError("Which station, language or style of music?")
    rows: list = []
    for by in ("name", "language", "tag"):
        rows = [r for r in hub.get("radiobrowser", "https://de1.api.radio-browser.info/json/stations/search", {by: q.lower(), "limit": 8, "hidebroken": "true", "order": "clickcount", "reverse": "true"}, ttl=3600) or [] if str(r.get("url_resolved")).startswith(("https://", "http://"))]
        if rows:
            break
    if not rows:
        raise ValueError(f"I find no radio station for {q}")
    rows = list({r["name"].strip().lower(): r for r in reversed(rows)}.values())[::-1]
    return "\n".join(f"- {' '.join(r['name'].split())} ({r.get('country') or 'unknown'}{', ' + r['language'] if r.get('language') else ''}) {r['url_resolved']}" for r in rows[:6]) + "\nOpen an address in the browser or VLC to listen.", {"stations": [{"name": r["name"], "url": r["url_resolved"]} for r in rows]}


@SKILLS.add("dionysus_book", r"(?:look up|tell me about|find) the (?:book|novel) (?P<t>.+)", r"(?:who wrote|how long is|how many pages (?:has|does|is)) (?:the )?(?:book|novel) (?P<t2>.+?)(?: have)?", r"is the (?:book|novel) (?P<t3>.+?) (?:good|worth reading)")
def book_facts(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Author, year, length, rating and subject of a book.

    Say, for example: "look up the book Project Hail Mary".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``t`` is the title.

    Returns:
        tuple[str, dict]: The text to say, and the data behind it.

    Raises:
        ValueError: When the book isn't known.
    """
    want = _one(m, "t", "t2", "t3")
    if not want:
        raise ValueError("Which book?")

    def library() -> Optional[dict]:
        """Open Library.

        Returns:
            Optional[dict]: The book.
        """
        rows = (hub.get("openlibrary", "https://openlibrary.org/search.json", {"q": want, "limit": 1, "fields": "title,author_name,first_publish_year,number_of_pages_median,ratings_average,ratings_count,key"}, ttl=86400) or {}).get("docs") or []
        b = rows[0] if rows else None
        return {"title": b["title"], "by": b.get("author_name") or [], "year": b.get("first_publish_year"), "pages": b.get("number_of_pages_median"), "rating": b.get("ratings_average"), "about": "", "url": "https://openlibrary.org" + b["key"] if b.get("key") else ""} if b else None

    def google() -> Optional[dict]:
        """Google Books.

        Returns:
            Optional[dict]: The book.
        """
        rows = (hub.get("googlebooks", "https://www.googleapis.com/books/v1/volumes", {"q": want, "maxResults": 1}, ttl=86400) or {}).get("items") or []
        v = rows[0]["volumeInfo"] if rows else None
        return {"title": v["title"], "by": v.get("authors") or [], "year": str(v.get("publishedDate") or "")[:4], "pages": v.get("pageCount"), "rating": v.get("averageRating"), "about": _plain(v.get("description")), "url": v.get("canonicalVolumeLink") or ""} if v else None
    source, b = hub.first(("openlibrary", library), ("googlebooks", google))
    if not b["about"]:
        try:
            b["about"] = (google() or {}).get("about", "")
        except (ValueError, KeyError):
            b["about"] = ""
    return f"{b['title']} by {listed(b['by'][:3]) or 'an unknown author'}" + (f", {b['year']}" if b["year"] else "") + (f", about {b['pages']} pages ({b['pages'] / 40:.0f} hours of reading)" if b["pages"] else "") + (f", {b['rating']:.1f} of 5 from readers" if b["rating"] else "") + f".{' ' + b['about'] if b['about'] else ''} {b['url']}".rstrip(), {**b, "source": source}


@SKILLS.add("dionysus_anime", r"(?:look up|tell me about|find) the (?:anime|manga) (?P<t>.+)", r"(?:is the )?anime (?P<t2>.+?) (?:any )?(?:good|worth watching)")
def anime(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Score, length and story of an anime.

    Say, for example: "look up the anime Frieren".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``t`` is the title.

    Returns:
        tuple[str, dict]: The facts.

    Raises:
        ValueError: When it isn't known.
    """
    want = _one(m, "t", "t2")
    rows = ((hub.get("jikan", "https://api.jikan.moe/v4/anime", {"q": want, "limit": 1}, ttl=86400) or {}).get("data") or []) if want else []
    if not rows:
        raise ValueError(f"MyAnimeList has no anime called {want}" if want else "Which anime?")
    a = rows[0]
    return f"{a.get('title_english') or a['title']} ({a.get('year') or str((a.get('aired') or {}).get('from') or '')[:4]}): {plural(a['episodes'], 'episode') if a.get('episodes') else 'still running'}, {a.get('score') or 'no score'} of 10, {listed([g['name'] for g in a.get('genres') or []][:3])}. {_plain(a.get('synopsis'))} {a['url']}", {"title": a["title"], "score": a.get("score")}


@SKILLS.add("dionysus_game_lookup", r"(?:look up|tell me about) the (?:video |computer )?game (?P<t>.+)", r"(?:cheapest|best|lowest) (?:price|deal) (?:for|on) the game (?P<c>.+)", r"how much (?:is|does) the game (?P<c2>.+?)(?: cost)?", r"(?:is the game )(?P<t2>.+?) (?:any )?(?:good|worth (?:it|playing|buying))")
def game(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Facts about a game and where it is cheapest.

    Say, for example: "tell me about the game Hades" or "let's play hangman".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``t`` or ``c`` is the title.

    Returns:
        tuple[str, dict]: Facts and prices.

    Raises:
        ValueError: When it isn't known.
    """
    want = _one(m, "t", "t2", "c", "c2")
    if not want:
        raise ValueError("Which game?")
    lines, data = [], {}
    if hub.ready("rawg") and not _one(m, "c", "c2"):
        rows = (hub.get("rawg", "https://api.rawg.io/api/games", {"search": want, "page_size": 1}, ttl=86400) or {}).get("results") or []
        if rows:
            g = rows[0]
            data = {"title": g["name"], "released": g.get("released"), "metacritic": g.get("metacritic")}
            lines.append(f"{g['name']}, {g.get('released') or 'not out yet'}" + (f", {g['metacritic']} of 100 from critics" if g.get("metacritic") else "") + (f", {g['rating']} of 5 from players" if g.get("rating") else "") + (f", about {g['playtime']} hours" if g.get("playtime") else "") + f". {listed([x['name'] for x in g.get('genres') or []][:3])}. On {listed([p['platform']['name'] for p in g.get('platforms') or []][:5])}.")
    deals = hub.get("cheapshark", "https://www.cheapshark.com/api/1.0/deals", {"title": want, "pageSize": 20, "sortBy": "Price"}, ttl=3600) or []
    same = [d for d in deals if d["title"].lower() == want.lower()] or deals[:4]
    if same:
        shops = {s["storeID"]: s["storeName"] for s in hub.get("cheapshark", "https://www.cheapshark.com/api/1.0/stores", ttl=86400 * 7) or []}
        try:
            rate = fx_rate("USD", "INR")
        except FreeAPIError:
            rate = 0.0
        show = lambda p: f"${float(p):.2f}" + (f" (₹{float(p) * rate:,.0f})" if rate else "")        # noqa: E731
        best = min(same, key=lambda d: float(d["salePrice"]))
        if not lines:
            lines.append(f"{best['title']}" + (f", {best['steamRatingPercent']}% of {int(best['steamRatingCount']):,} players on Steam like it" if best.get("steamRatingPercent") not in (None, "0") else "") + ".")
        lines.append(f"Cheapest now: {show(best['salePrice'])} at {shops.get(best['storeID'], 'a shop')}" + (f" instead of {show(best['normalPrice'])}" if float(best["savings"]) > 1 else ", its normal price") + ". Steam's own Indian price can be lower than these American ones.")
        data.update(best={"title": best["title"], "usd": float(best["salePrice"]), "shop": shops.get(best["storeID"])})
    if not lines:
        raise ValueError(f"I find no game called {want}")
    return " ".join(lines), data


@SKILLS.add("dionysus_free_games", r"(?:any |what |which |are there any )?(?:free|giveaway) (?:pc |steam |epic )?games?(?: (?:to keep|are there|right now|now|today|this week))*", r"what games are free(?: (?:to keep|right now|now|today|this week))*")
def free_games(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Games you can keep for nothing if you take them now.

    Say, for example: "free games this week".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: Games you can keep for nothing if you take them now.

    Raises:
        ValueError: When there is none.
    """
    d = hub.get("gamerpower", "https://www.gamerpower.com/api/giveaways", {"platform": "pc", "type": "game", "sort-by": "popularity"}, ttl=3600)
    rows = [{"title": re.sub(r"\s*\((?:PC|Steam|Epic Games|GOG|Itch\.io)\).*|\s*Giveaway$", "", g["title"]), "worth": g.get("worth"), "until": str(g.get("end_date") or "")[:10], "where": g.get("platforms"), "url": g.get("open_giveaway_url") or g.get("gamerpower_url")} for g in (d if isinstance(d, list) else []) if g.get("status", "Active") == "Active"][:8]
    if not rows:
        raise ValueError("There is no giveaway right now")
    return "Free to keep:\n" + "\n".join(f"- {r['title']}" + (f", normally {r['worth']}" if r["worth"] not in (None, "N/A") else "") + (f", until {r['until']}" if r["until"][:2] == "20" else "") + f" ({r['where']}) {r['url']}" for r in rows), {"games": rows}


def _same(a: str, b: str) -> bool:
    """Whether two names are meant to be the same.

    Args:
        a (str): One name.
        b (str): The other.

    Returns:
        bool: True when one holds the other, without punctuation.
    """
    x, y = (re.sub(r"[^\w]", "", t.lower()) for t in (a, b))
    return bool(x and y) and (x in y or y in x)


def find_song(artist: str, track: str) -> Optional[dict]:
    """A song at Deezer.

    Args:
        artist (str): The artist's name.
        track (str): The song.

    Returns:
        Optional[dict]: ``title``, ``artist``, ``album``, ``link``, ``preview`` and ``popularity``; None when Deezer has another song only.
    """
    rows = (hub.get("deezer", "https://api.deezer.com/search", {"q": f"{artist} {track}".strip(), "limit": 5}, ttl=86400) or {}).get("data") or []
    fits = [x for x in rows if _same(x["title"], track)]
    # A film song is often filed under its composer. The singer was part of the question, so a song with the right title is the right one.
    r = next((x for x in fits if not artist or _same(x["artist"]["name"], artist)), fits[0] if fits else None)
    return _song(r) if r else None


def _song(r: dict) -> dict:
    """A record of Deezer in our own form.

    Args:
        r (dict): The record.

    Returns:
        dict: As ``find_song``.
    """
    return {"id": int(r.get("id") or 0), "title": r["title"], "artist": r["artist"]["name"], "album": (r.get("album") or {}).get("title", ""), "link": r["link"], "preview": r.get("preview") or None, "popularity": min(100, round(int(r.get("rank") or 0) / 10_000))}


def _artist(name: str) -> dict:
    """An artist at Deezer.

    Args:
        name (str): The name.

    Returns:
        dict: The record.

    Raises:
        ValueError: When there is none.
    """
    rows = (hub.get("deezer", "https://api.deezer.com/search/artist", {"q": name, "limit": 5}, ttl=86400) or {}).get("data") or []
    found = next((r for r in rows if _same(r["name"], name)), None)
    if not found:
        raise ValueError(f"Deezer knows no artist called {name}")
    return found


@SKILLS.add("dionysus_songs", r"(?:what are |play |show me )?(?:the )?(?:top|best|most popular|popular|biggest) songs? (?:of|by|from) (?P<a>.+)", r"who (?:sings|sang) (?P<s>.+)", r"(?:look up|find) the song (?P<s2>.+)", r"(?:what|which) (?:songs|music) (?:are|is) (?P<c>popular|trending|in the charts)(?: (?:right now|now|today|this week))?", r"(?:show me |what's in )?(?:the )?(?:music|song) (?P<c2>charts?)",
            r"(?:find|play|give me|get)(?: me)? (?:some )?(?:free|full) (?P<f>[\w &-]+?) (?:music|songs|tracks)", r"(?:find|play|give me|get)(?: me)? (?:some )?free (?P<any>music|songs)")
def songs(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Songs of an artist, who sings one, the charts, and whole tracks that are free to hear.

    Say, for example: "top songs of Arijit Singh".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``a`` is an artist, ``s`` a song, ``c`` the charts, ``f`` a kind of free music.

    Returns:
        tuple[str, dict]: Songs of an artist, who sings one, the charts, and whole tracks that are
            free to hear.

    Raises:
        ValueError: When there is none.
    """
    if m.get("f") or m.get("any"):
        kind = m.get("f", "")
        url = "https://api.audius.co/v1/tracks/" + ("search" if kind else "trending")
        rows = [r for r in (hub.get("audius", url, {"query": kind or None, "limit": 8, "app_name": "Hestia"}, ttl=3600) or {}).get("data") or [] if r.get("is_streamable") and not r.get("is_stream_gated")]
        if not rows:
            raise ValueError(f"Audius has no {kind} music" if kind else "Audius has nothing right now")
        return "Whole tracks, free to hear on Audius, mostly from independent artists:\n" + "\n".join(f"- {r['title']} by {r['user']['name']}, {round(r['duration'] / 60)} min https://audius.co{r['permalink']}" for r in rows[:6]), {"tracks": [{"title": r["title"], "url": "https://audius.co" + r["permalink"]} for r in rows]}
    if m.get("a"):
        who = _artist(m["a"].strip())
        rows = [_song(r) for r in (hub.get("deezer", f"https://api.deezer.com/artist/{int(who['id'])}/top", {"limit": 8}, ttl=86400) or {}).get("data") or []]
        head = f"Most played of {who['name']}"
    elif m.get("s") or m.get("s2"):
        want = _one(m, "s", "s2")
        got = [_song(r) for r in (hub.get("deezer", "https://api.deezer.com/search", {"q": want, "limit": 5}, ttl=86400) or {}).get("data") or []]
        if not got:
            raise ValueError(f"Deezer has no song called {want}")
        r = next((x for x in got if _same(x["title"], want)), got[0])
        full = hub.get("deezer", f"https://api.deezer.com/track/{r['id']}", ttl=86400) or {}
        r["artist"] = listed(list(dict.fromkeys(c["name"] for c in full.get("contributors") or [])) or [r["artist"]])
        others = [x for x in dict.fromkeys(x["artist"] for x in got) if x not in r["artist"]]
        return f"{r['title']} is by {r['artist']}" + (f", from {r['album']}" if r["album"] else "") + f". 30 seconds: {r['link']}" + (f" Others with that title: {listed(others[:3])}." if others else ""), {"song": r}
    else:
        rows = [_song(r) for r in (hub.get("deezer", "https://api.deezer.com/chart/0/tracks", {"limit": 10}, ttl=21600) or {}).get("data") or []]
        head = "In the charts of Deezer"
    if not rows:
        raise ValueError("Deezer has nothing for that right now")
    return f"{head}:\n" + "\n".join(f"- {r['title']}" + ("" if m.get("a") else f" by {r['artist']}") + f" {r['link']}" for r in rows) + "\nThe links play 30 seconds without an account.", {"songs": rows}


@SKILLS.add("dionysus_similar_artists", r"(?:find |suggest |recommend )?(?:artists|bands|singers|musicians|music) (?:like|similar to) (?P<a>.+)", r"who (?:sounds|else sounds) like (?P<a2>.+)")
def similar_artists(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Artists that the same people listen to.

    Say, for example: "artists like Prateek Kuhad".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``a`` is the artist.

    Returns:
        tuple[str, dict]: Artists that the same people listen to.

    Raises:
        ValueError: When the artist isn't known.
    """
    a = _one(m, "a", "a2")
    if not a:
        raise ValueError("Like whom?")
    _, rows = hub.first(
        ("lastfm", lambda: [x["name"] for x in ((hub.get("lastfm", "https://ws.audioscrobbler.com/2.0/", {"method": "artist.getsimilar", "artist": a, "autocorrect": 1, "limit": 8, "format": "json"}, ttl=86400) or {}).get("similarartists") or {}).get("artist") or []]),
        ("deezer", lambda: [x["name"] for x in (hub.get("deezer", f"https://api.deezer.com/artist/{int(_artist(a)['id'])}/related", {"limit": 8}, ttl=86400) or {}).get("data") or []]))
    return f"People who listen to {a} also listen to {listed(rows)}.", {"artists": rows}


_LEAGUES = {"premier league": "PL", "epl": "PL", "la liga": "PD", "laliga": "PD", "bundesliga": "BL1", "serie a": "SA", "ligue 1": "FL1", "champions league": "CL", "eredivisie": "DED"}


def _cricket() -> tuple[str, dict]:
    """Matches of today, those that are on first.

    Returns:
        tuple[str, dict]: The scores.

    Raises:
        ValueError: When there is none.
    """
    d = hub.get("cricketdata", "https://api.cricapi.com/v1/currentMatches", {"offset": 0}, ttl=240) or {}
    if d.get("status") not in (None, "success"):
        raise ValueError(f"CricketData says: {d.get('reason') or 'something is wrong'}")
    rows = sorted(d.get("data") or [], key=lambda x: (bool(x.get("matchEnded")), not x.get("matchStarted"), "India" not in str(x.get("teams"))))
    if not rows:
        raise ValueError("No match is on")
    lines = []
    for x in rows[:5]:
        score = "; ".join(f"{re.sub(r' Inning.*', '', s['inning'])} {s['r']}/{s['w']} ({s['o']})" for s in x.get("score") or [])
        lines.append(f"- {x['name'].split(',')[0]}: {score + '. ' if score else ''}{x['status']}")
    return "Cricket:\n" + "\n".join(lines), {"matches": rows[:5]}


def _f1(text: str) -> tuple[str, dict]:
    """Formula 1: the points, the last result or the next race.

    Args:
        text (str): The request.

    Returns:
        tuple[str, dict]: The answer.
    """
    def latest(what: str, limit: int) -> dict:
        """From this season, or from the one before while nobody has raced yet.

        Args:
            what (str): The end of the address.
            limit (int): How many rows.

        Returns:
            dict: The list with its first entry, or an empty one.
        """
        for season in ("current", str(datetime.now().year - 1)):
            d = (hub.get("jolpica", f"https://api.jolpi.ca/ergast/f1/{season}/{what}.json", {"limit": limit}, ttl=3600) or {}).get("MRData") or {}
            rows = (d.get("StandingsTable") or {}).get("StandingsLists") or (d.get("RaceTable") or {}).get("Races") or []
            if rows:
                return rows[0]
        return {}
    if re.search(r"standing|table|points|championship|leading", text, re.I):
        if table := latest("driverstandings", 10):
            rows = [(s.get("position") or s.get("positionText"), f"{s['Driver']['givenName']} {s['Driver']['familyName']}", s["points"]) for s in table["DriverStandings"]]
            return f"Formula 1 {table['season']} after {table['round']} races:\n" + "\n".join(f"{p}. {n}, {pts} points" for p, n, pts in rows), {"standings": rows}
    if not re.search(r"last|result|won|winner", text, re.I):
        for season in ("current", str(datetime.now().year + 1)):
            races = (hub.get("jolpica", f"https://api.jolpi.ca/ergast/f1/{season}/races.json", {"limit": 40}, ttl=21600) or {"MRData": {"RaceTable": {"Races": []}}})["MRData"]["RaceTable"]["Races"]
            now = datetime.now(timezone.utc)
            for r in races:
                at = datetime.fromisoformat(f"{r['date']}T{r.get('time', '12:00:00Z')}".replace("Z", "+00:00"))
                if at > now:
                    return f"The next Formula 1 race is the {r['raceName']} at {r['Circuit']['circuitName']}, {at.astimezone():%a %d %b %Y, %H:%M} your time.", {"race": r["raceName"], "at": at.isoformat()}
        words = "The calendar of the next season isn't there yet. "
    else:
        words = ""
    r = latest("last/results", 5)
    if not r:
        raise ValueError(f"{words}I can't find a race result just now")
    rows = [(x["position"], f"{x['Driver']['givenName']} {x['Driver']['familyName']}", x["Constructor"]["name"]) for x in r["Results"]]
    return f"{words}Last race, the {r['raceName']} on {r['date']}:\n" + "\n".join(f"{p}. {n} ({c})" for p, n, c in rows), {"race": r["raceName"], "results": rows}


@SKILLS.add("dionysus_sport", r"(?:what(?:'s| is) )?(?:the )?(?:live |latest |current )*(?P<cr>cricket) (?:scores?|matches|match|news)(?: (?:today|now|right now))?", r"(?:what(?:'s| is) )?(?:the )?(?P<l>premier league|epl|la ?liga|bundesliga|serie a|ligue 1|champions league|eredivisie) (?P<w>table|standings|results|matches|scores|fixtures)(?: (?:today|now))?",
            r"(?:what(?:'s| is| are) )?(?:the )?(?:current |latest )?(?P<f>f1|formula (?:1|one)) (?:standings|table|points|results?|calendar|race|championship)", r"when is the next (?P<f2>f1|formula (?:1|one)|grand prix)(?: race)?", r"who (?:won|is leading) (?:the )?(?:last )?(?P<f3>f1|formula (?:1|one)|grand prix)(?: race| championship)?")
def sport(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Cricket, football and Formula 1.

    Say, for example: "live cricket score".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): Which sport.

    Returns:
        tuple[str, dict]: Scores or a table.

    Raises:
        ValueError: When the sport isn't one of these.
    """
    low = text.lower()
    if m.get("cr") or "cricket" in low:
        return _cricket()
    if m.get("f") or m.get("f2") or m.get("f3") or re.search(r"\bf1\b|formula|grand prix", low):
        return _f1(text)
    league = next((k for k in _LEAGUES if k in low), "premier league" if "football" in low else "")
    if not league:
        raise ValueError("I follow cricket, Formula 1 and the big football leagues, such as \"premier league table\"")
    base = f"https://api.football-data.org/v4/competitions/{_LEAGUES[league]}/"
    if re.search(r"result|match|score|fixture", low):
        rows = (hub.get("footballdata", base + "matches", {"status": "FINISHED,IN_PLAY,PAUSED,TIMED,SCHEDULED"}, ttl=300) or {}).get("matches") or []
        now = datetime.now(timezone.utc)
        near = sorted(rows, key=lambda x: abs((datetime.fromisoformat(x["utcDate"].replace("Z", "+00:00")) - now).total_seconds()))[:8]
        near.sort(key=lambda x: x["utcDate"])
        lines = [f"- {x['homeTeam']['shortName']} {x['score']['fullTime']['home']}:{x['score']['fullTime']['away']} {x['awayTeam']['shortName']}" if x["score"]["fullTime"]["home"] is not None else f"- {x['homeTeam']['shortName']} against {x['awayTeam']['shortName']}, {datetime.fromisoformat(x['utcDate'].replace('Z', '+00:00')).astimezone():%a %d %b %H:%M}" for x in near]
        if not lines:
            raise ValueError("There is no match in the list")
        return f"{league.title()}:\n" + "\n".join(lines), {"matches": len(near)}
    table = (hub.get("footballdata", base + "standings", ttl=1800) or {}).get("standings") or []
    if not table:
        raise ValueError("There is no table right now")
    rows = [(t["position"], t["team"]["shortName"], t["points"], t["playedGames"], t["goalDifference"]) for t in table[0]["table"][:10]]
    return f"{league.title()}:\n" + "\n".join(f"{p}. {n}, {pts} points from {g} games ({gd:+d})" for p, n, pts, g, gd in rows), {"table": rows}


_LAST: dict[str, str] = {}


@SKILLS.add("dionysus_fun", r"(?:tell me |give me |say )?(?:a |another |some |an |one more )?(?:random |fun |interesting |dad |good |useless )*(?P<k>joke|fact|advice|quote)(?: (?:please|of the day|for today))?", r"(?P<k2>make me laugh|inspire me)")
def fun(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """A joke, a fact, a piece of advice or a quote.

    Say, for example: "tell me a fun fact".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``k`` is which.

    Returns:
        tuple[str, dict]: One of them.
    """
    said = (m.get("k") or m.get("k2") or "").lower()
    kind = "joke" if "laugh" in said or "joke" in text.lower() else "quote" if "inspire" in said else said or random.choice(["joke", "fact"])

    def quote() -> str:
        """A quote with who said it.

        Returns:
            str: A quote with who said it.
        """
        q = hub.get("fun", "https://zenquotes.io/api/random", ttl=0)[0]
        return f"\"{q['q'].strip()}\" ({q['a']})"
    ways: dict[str, Callable[[], str]] = {
        "joke": lambda: hub.get("fun", "https://icanhazdadjoke.com/", ttl=0)["joke"],
        "fact": lambda: hub.get("fun", "https://uselessfacts.jsph.pl/api/v2/facts/random", {"language": "en"}, ttl=0)["text"].replace("`", "'") + " (From a list of curiosities; I haven't checked it.)",
        "advice": lambda: hub.get("fun", "https://api.adviceslip.com/advice", ttl=0)["slip"]["advice"], "quote": quote}
    out = ways[kind]()
    if out == _LAST.get(kind):
        out = ways[kind]()
    _LAST[kind] = out
    return out, {"kind": kind}

