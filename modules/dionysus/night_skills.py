"""
modules/dionysus/night_skills.py

The evening itself: the party room for everybody's phones and the TV, a tune quiz with real songs, a playlist with a rise and
a landing, karaoke, and drinks with a look at what you can't have.
"""
from __future__ import annotations

import html
import random
import re
from typing import Any
from urllib.parse import quote_plus

from core import api_hub as hub
from core.free_apis import FreeAPIError
from core.local_files import new
from core.skills import Skills, confirm, listed, plural
from modules.dionysus import arcade, bank
from modules.dionysus.api_skills import _song
from modules.dionysus.play_skills import trivia

SKILLS = Skills("dionysus")
_RND = random.SystemRandom()
_COCKTAILS = "https://www.thecocktaildb.com/api/json/v1/1/"
_NAMES = (("tune", r"name that tune|guess the (?:song|tune)|tune quiz|music quiz|song quiz"), ("quiz", r"quiz|trivia"), ("likely", r"most likely to"), ("rather", r"would you rather"), ("impostor", r"impost[eo]r|spy ?fall|secret word|undercover"), ("bluff", r"bluff|dictionary game|balderdash"), ("draw", r"draw(?:ing)?(?: and guess| game)?|pictionary"), ("buzzer", r"buzzers?"), ("tambola", r"tambola|housie|bingo"), ("mafia", r"mafia|werewol(?:f|ves)"), ("charades", r"(?:dumb )?charades"), ("match", r"(?:movie|film) match|what (?:do|shall|should) we watch"))


# -- the party room ----------------------------------------------------------------------------------------------------------

def tunes(kind: str, n: int = 8) -> list[dict]:
    """Questions for "name that tune": half a minute of a song and four titles.

    Args:
        kind (str): An artist or a kind of music; the charts when empty.
        n (int): How many. Defaults to ``8``.

    Returns:
        list[dict]: ``q``, ``options``, ``right``, ``sound`` and ``note``; empty when Deezer has too little.
    """
    url, p = ("https://api.deezer.com/search", {"q": kind, "limit": 60}) if kind else ("https://api.deezer.com/chart/0/tracks", {"limit": 60})
    rows, seen = [], set()
    for r in (hub.get("deezer", url, p, ttl=300) or {}).get("data") or []:        # the samples' addresses are good for a few minutes only
        s = _song(r)
        s["title"] = re.sub(r"\s*[(\[](?:from|feat|with|official|lofi|remaster|live|full|the )[^)\]]*[)\]]", "", s["title"], flags=re.I).strip()
        if s["preview"] and str(s["preview"]).startswith("https://") and s["title"].lower() not in seen:
            seen.add(s["title"].lower())
            rows.append(s)
    if len(rows) < 6:
        return []
    out = []
    for s in _RND.sample(rows, min(n, len(rows))):
        others = _RND.sample([r["title"] for r in rows if r is not s], 3)
        options = [s["title"], *others]
        _RND.shuffle(options)
        out.append({"q": "Which song is this?", "options": options, "right": options.index(s["title"]), "sound": s["preview"], "note": f"{s['title']} by {s['artist']}"})
    return out


def begin(di: Any, key: str, about: str = "") -> str:
    """Start a game in the room, with questions from the internet where it needs them.

    Args:
        di (Any): Dionysus.
        key (str): Of ``arcade.GAMES``.
        about (str): The subject, artist or kind. Defaults to ``''``.

    Returns:
        str: The game's title.

    Raises:
        ValueError: When no room is open, or the game can't be played now.
    """
    room = di.room
    if room is None or room.over:
        raise ValueError("The party room is closed. Say \"open the party room\" first")
    about, options = about.strip()[:60], {}
    if key == "quiz":
        options = {"rows": trivia(about, 10)}
    elif key == "tune":
        try:
            options = {"rows": tunes(about)}
        except FreeAPIError as exc:
            raise ValueError(f"The songs come from Deezer, and it doesn't answer: {exc}") from exc
    elif key in ("charades", "match"):
        options = {"kind": next((k for k in bank.CHARADES if k[:4] in about.lower()), "") if key == "charades" else about}
    room.play(key, options)
    return arcade.GAMES[key].title


def _link(di: Any) -> str:
    """Where phones find the room.

    Args:
        di (Any): Dionysus.

    Returns:
        str: The address, or "" when only this computer can reach me.
    """
    return str(getattr(di.devices, "address", "") or "")


@SKILLS.add("dionysus_party_room", r"(?:open|start|make|create) (?:a |the |our )?(?:party|game) room", r"(?P<close>close|end|shut) (?:the |our )?(?:party|game) room", r"(?P<tv>(?:show|put|open) (?:the )?(?:party|game)(?: room| games?)?(?: screen)? on (?:the |my )?(?:tv|television|bravia|big screen))", r"(?P<who>who is in (?:the )?(?:party|game) room|(?:party|game) room (?:scores?|points|code|status)|who is winning(?: the party)?)")
def party_room(di: Any, text: str, m: dict) -> Any:
    """The room that guests enter with a code on their phones. Opening it lets people without a key reach the party, and only that, so I ask first.

    Say, for example: "open the party room".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``close``, ``tv`` or ``who``.

    Returns:
        Any: The code and the address, or a question.

    Raises:
        ValueError: When the room is closed, or no TV is on.
    """
    r = di.room if di.room is not None and not di.room.over else None
    if m.get("close"):
        if r is None:
            return "The party room is closed already.", {}
        top = [p for p in r.table() if p["points"]][:3]
        di.room = None
        return "The party room is closed; nobody can enter any more." + (f" On top: {listed([f'''{p['name']} ({p['points']})''' for p in top])}." if top else ""), {"closed": True}
    if m.get("tv") or m.get("who"):
        if r is None:
            raise ValueError("The party room is closed. Say \"open the party room\" first")
        if m.get("tv"):
            di.show_party()
            return "The party is on the TV. Press OK on the remote to open it.", {}
        t = r.table()
        return f"Code {r.code}, {plural(len(t), 'player')}" + (": " + ", ".join(f"{p['name']} {p['points']}" for p in t[:10]) if t else " so far") + (f". Playing: {r.game.title}." if r.game else "."), {"code": r.code, "players": len(t)}
    if r is None:
        if not m.get("sure"):
            return confirm("dionysus_party_room", {}, "Open the party room? Until you close it, or for eight hours, anybody in reach of Hestia who has the code can enter with a name and play. They see the games and nothing else of yours.", "open the party room to guests")
        r = di.open_room()
    at = _link(di)
    if not at:
        return f"The room is open; the code is {r.code}. Only this computer can reach me, though: open /party here, and for the phones set webui.host to 0.0.0.0 in config/config.yaml (docs/OPERATIONS.md, \"The party room\").", {"code": r.code, "reachable": False}
    return f"The room is open. Guests go to {at}/play and enter {r.code}; they have to be in your Wi-Fi. You run the evening on {at}/party, where the QR code is too. \"Show the party on the TV\" brings the big screen.\nThen say, for example, \"start tambola in the party room\".", {"code": r.code, "address": f"{at}/play", "reachable": True}


@SKILLS.add("dionysus_party_game", r"(?:start|play|let'?s play) (?:a |the |some )?(?P<g>.+?)(?: (?:about|with|on|from) (?P<a>.+?))? (?:in|on|with) (?:the |our )?(?:party room|game room|phones|everybody'?s phones|everyone'?s phones)", r"(?P<stop>stop|end) the (?:party |room )game", r"(?P<next>next (?:round|number|one) in the party room|go on with the party game)")
def party_game(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Start a game on everybody's phones.

    Say, for example: "start tambola in the party room".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``g`` the game, ``a`` what about; ``stop`` or ``next``.

    Returns:
        tuple[str, dict]: What was started.

    Raises:
        ValueError: When the game or the room is missing.
    """
    if m.get("stop") or m.get("next"):
        r = di.room
        if r is None or r.game is None:
            raise ValueError("No game is running in the party room")
        if m.get("stop"):
            r.stop()
            return "The game is over; the points stay.", {}
        with r.lock:
            r.game.next()
            r.touch()
        return "On we go.", {}
    key = next((k for k, rx in _NAMES if re.fullmatch(rf"(?:{rx})", m.get("g") or "", re.I)), "")
    if not key:
        raise ValueError(f"In the party room we can play {listed([c.title.lower() for c in arcade.GAMES.values()])}")
    title = begin(di, key, m.get("a") or "")
    return f"{title} has started. {arcade.GAMES[key].how}", {"game": key}


# -- music -----------------------------------------------------------------------------------------------------------------------

@SKILLS.add("dionysus_party_playlist", r"(?:make|create|build|give me)(?: me)? (?:a |the )?party (?:playlist|mix)(?: (?:with|of|from) (?P<k>.+?))?(?: (?:for|of) (?P<h>\d{1,2}(?:\.\d)?) hours?)?", r"(?:make|create|build)(?: me)? (?:a |the )?(?P<h2>\d{1,2})[- ]hours? party (?:playlist|mix)(?: (?:with|of|from) (?P<k2>.+))?")
def party_playlist(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """A playlist that begins calm, peaks in the third quarter and lands softly.

    Say, for example: "make a party playlist with bollywood for 3 hours".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``k`` artists or kinds of music, ``h`` hours.

    Returns:
        tuple[str, dict]: The songs, and a page with links.

    Raises:
        ValueError: When Deezer finds too little.
    """
    hours = max(1.0, min(8.0, float(m.get("h") or m.get("h2") or 3)))
    kinds = [k for k in re.split(r",| and | & ", m.get("k") or m.get("k2") or "") if k.strip()] or ["bollywood party", "dance hits", "punjabi party"]
    songs: dict[str, dict] = {}
    for k in kinds[:4]:
        for r in (hub.get("deezer", "https://api.deezer.com/search", {"q": k.strip(), "limit": 80}, ttl=3600) or {}).get("data") or []:
            s = _song(r)
            songs.setdefault(f"{re.sub(r'[^a-z0-9]', '', s['title'].lower())}", {**s, "seconds": int(r.get("duration") or 210)})
    want, rows, t = hours * 3600, [], 0
    by: dict[str, int] = {}
    for s in sorted(songs.values(), key=lambda s: -s["popularity"]):
        if t < want and by.get(s["artist"], 0) < max(3, 24 // max(1, len(kinds) * 2)) and 100 < s["seconds"] < 480:
            rows.append(s)
            t += s["seconds"]
            by[s["artist"]] = by.get(s["artist"], 0) + 1
    if len(rows) < 8:
        raise ValueError(f"Deezer found only {plural(len(rows), 'song')} for {listed(kinds)}. Name an artist or another kind of music")
    # The best known songs belong where the floor is full: a rise to 70 % of the evening, then down.
    n = len(rows)
    places = sorted(range(n), key=lambda i: abs(i / (n - 1) - 0.7) if i / (n - 1) > 0.4 else 1 + (0.4 - i / (n - 1)))
    order: list = [None] * n
    for s, i in zip(rows, places):
        order[i] = s
    for i in range(1, n - 1):                                     # no artist twice in a row
        if order[i]["artist"] == order[i - 1]["artist"]:
            j = next((j for j in range(i + 1, min(n, i + 8)) if order[j]["artist"] != order[i - 1]["artist"]), None)
            if j:
                order[i], order[j] = order[j], order[i]
    e = html.escape
    page = new("dionysus", f"party playlist {listed([k.strip() for k in kinds])}.html")
    lines = "".join(f"<li><a href=\"https://music.youtube.com/search?q={quote_plus(s['artist'] + ' ' + s['title'])}\">{e(s['title'])}</a> {e(s['artist'])}</li>" for s in order)
    page.write_text("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>Party playlist</title><style>body{font:17px/1.7 system-ui,sans-serif;max-width:40rem;margin:2rem auto;padding:0 1rem;color:#1f3b3d;background:#fffaf0}a{color:#2f5f66}</style></head><body><h1>Party playlist</h1><ol>" + lines + "</ol></body></html>", encoding="utf-8")
    show = [("To arrive", order[:3]), ("The peak", order[int(n * 0.66):int(n * 0.66) + 4]), ("To land", order[-3:])]
    return f"{plural(n, 'song')}, {t / 3600:.1f} hours:\n" + "\n".join(f"- {h}: " + "; ".join(f"{s['title']} ({s['artist']})" for s in ss) for h, ss in show) + f"\nThe whole order, each with a link to YouTube Music: {page}\nThe order follows how well known a song is, not its speed; I can't hear the songs.", {"songs": [{k: s[k] for k in ("title", "artist", "seconds")} for s in order], "file": str(page), "hours": round(t / 3600, 2)}


@SKILLS.add("dionysus_karaoke", r"(?:find |play |open |start |let'?s (?:do |sing )?)?(?:the )?karaoke(?: (?:version|track))?(?: (?:for|of|with|to))? (?P<s>.+)", r"(?:let'?s (?:do |sing )|start |i want to do )?karaoke(?: night| time)?|suggest karaoke songs")
def karaoke(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """A link to the karaoke version of a song, or songs that everybody can join in.

    Say, for example: "karaoke for Tum Hi Ho".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``s`` the song.

    Returns:
        tuple[str, dict]: The link.
    """
    link = lambda s: f"https://www.youtube.com/results?search_query={quote_plus(s + ' karaoke')}"     # noqa: E731
    s = (m.get("s") or "").strip()
    if s:
        return f"Karaoke for {s}, with the words on the screen: {link(s)}", {"link": link(s)}
    easy = _RND.sample(["Dancing Queen, ABBA", "Tum Hi Ho, Arijit Singh", "Livin' on a Prayer, Bon Jovi", "Papa Kehte Hain, Udit Narayan", "I Want It That Way, Backstreet Boys", "Chaiyya Chaiyya, Sukhwinder Singh", "Don't Stop Believin', Journey", "Kal Ho Naa Ho, Sonu Nigam", "Sweet Caroline, Neil Diamond", "Pehla Nasha, Udit Narayan", "Wonderwall, Oasis", "Senorita, Zindagi Na Milegi Dobara"], 5)
    return "Songs that everybody can join in:\n" + "\n".join(f"- {x}: {link(x)}" for x in easy), {"songs": easy}


# -- drinks -----------------------------------------------------------------------------------------------------------------------

def _parts(d: dict) -> list[tuple[str, str]]:
    """What goes into a drink.

    Args:
        d (dict): A record of TheCocktailDB.

    Returns:
        list[tuple[str, str]]: What and how much, in millilitres where it was in ounces.
    """
    def ml(q: str) -> str:
        """Ounces as millilitres.

        Args:
            q (str): Such as "1 1/2 oz ".

        Returns:
            str: Such as "45 ml".
        """
        r = re.fullmatch(r"(\d)-(\d) oz\b(.*)", q.strip(), re.I)
        if r:
            return f"{int(r[1]) * 30}-{int(r[2]) * 30} ml{r[3].rstrip()}"
        x = re.fullmatch(r"(?:(\d+(?:\.\d+)?)(?!/))?\s*(?:(\d)/(\d))? ?(oz|cl)\b(.*)", q.strip(), re.I)
        if not x or not (x[1] or x[2]):
            return q.strip()
        v = float(x[1] or 0) + (int(x[2]) / int(x[3]) if x[2] and int(x[3]) else 0)
        return f"{round(v * (30 if x[4].lower() == 'oz' else 10) / 5) * 5} ml{x[5].rstrip()}"
    return [(str(d[f"strIngredient{i}"]).strip(), ml(str(d.get(f"strMeasure{i}") or ""))) for i in range(1, 16) if d.get(f"strIngredient{i}")]


def _apollo(di: Any, d: dict) -> tuple[bool, str]:
    """What Apollo says about a drink.

    Args:
        di (Any): Dionysus.
        d (dict): The drink.

    Returns:
        tuple[bool, str]: Whether an allergy rules it out, and his words.
    """
    items = [{"name": n.lower(), "food": "", "grams": 30.0} for n, _ in _parts(d)]
    if str(d.get("strAlcoholic") or "").lower() == "alcoholic":
        items.append({"name": "alcohol", "food": "wine", "grams": 60.0})
    got = di.queries.ask("apollo", "food_check", {"items": items, "serves": 1, "title": d["strDrink"]}, default=None)
    if not isinstance(got, dict) or "blocked" not in got:
        return False, ""
    if got["blocked"]:
        return True, f"Apollo says no: it holds {got['blocked']}, and you are allergic to {listed(got.get('allergies') or ['it'])}."
    notes = [n if isinstance(n, str) else str(n.get("text") or n.get("say") or "") for n in got.get("cautions") or got.get("notes") or []]
    return False, " ".join(n for n in notes if n)


@SKILLS.add("dionysus_drink", r"how (?:do i|do you|to|can i) (?:make|mix) (?:a |an |the )?(?P<d>mojito|margarita|martini|daiquiri|negroni|cosmopolitan|pi[nñ]a colada|old fashioned|mai tai|sangria|spritz|mimosa|bellini|bloody mary|moscow mule|[\w' ]*(?:cocktail|mocktail|punch|martini|mojito|spritz|sour|fizz|colada))", r"(?:cocktail|mocktail|drink) recipe (?:for|of) (?:a |an )?(?P<d2>.+)|(?P<d3>.+?) (?:cocktail|mocktail) recipe", r"(?:suggest |give me |find |show me |make me )?(?:some |a |an )?(?P<soft>mocktails?|(?:non[- ]?alcoholic|alcohol[- ]free) (?:drinks?|cocktails?))(?: (?:with|from) (?P<w>.+)| ideas| recipes)?", r"(?:suggest |give me |find |show me |make me )?(?:some |a |an )?(?P<hard>cocktails?)(?: (?:with|from) (?P<w2>.+)| ideas| recipes)?", r"what (?:drinks?|cocktails?) can i (?:make|mix) (?:with|from) (?P<w3>.+)")
def drink(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """A drink by name, or drinks from what is there, with and without alcohol. Apollo looks at allergies and medicines first.

    Say, for example: "suggest a cocktail" or "how do I make a mojito".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``d`` a name; ``w`` what is there; ``soft`` for no alcohol.

    Returns:
        tuple[str, dict]: The recipe, or a list.

    Raises:
        ValueError: When nothing is found.
    """
    name = next((m[k] for k in ("d", "d2", "d3") if m.get(k)), "").strip()
    have = next((m[k] for k in ("w", "w2", "w3") if m.get(k)), "").strip()
    soft = bool(m.get("soft"))
    if have or not name:
        sets, used = [], []
        for x in [w.strip() for w in re.split(r",| and |&", have) if w.strip()][:4]:
            got = (hub.get("mealdb", _COCKTAILS + "filter.php", {"i": x.replace(" ", "_")}, ttl=604800) or {}).get("drinks")
            if isinstance(got, list):
                sets.append({r["idDrink"]: r["strDrink"] for r in got})
                used.append(x)
        if have and not sets:
            raise ValueError(f"I know no drink with {have}. Try one ingredient in English, such as \"mocktails with mango\"")
        rows: dict[str, str] = {}
        if soft or not have:
            free = {r["idDrink"]: r["strDrink"] for r in (hub.get("mealdb", _COCKTAILS + "filter.php", {"a": "Non_Alcoholic" if soft else "Alcoholic"}, ttl=604800) or {}).get("drinks") or []}
            sets = [{k: v for k, v in s.items() if k in free} for s in sets] if sets else [free]
        count: dict[str, int] = {}
        for s in sets:
            for k, v in s.items():
                rows[k], count[k] = v, count.get(k, 0) + 1
        if not rows:
            raise ValueError(f"I know no {'mocktail' if soft else 'cocktail'} with {have}")
        ids = list(rows)
        _RND.shuffle(ids)
        ids.sort(key=lambda k: -count[k])
        out, no = [], 0
        for k in ids[:8]:
            d = ((hub.get("mealdb", _COCKTAILS + "lookup.php", {"i": k}, ttl=604800) or {}).get("drinks") or [None])[0]
            if d:
                bad, _ = _apollo(di, d)
                no += bad
                if not bad:
                    out.append(d)
            if len(out) == 4:
                break
        if not out:
            raise ValueError("Everything I found holds something you are allergic to")
        return "\n".join(f"- {d['strDrink']}{'' if d.get('strAlcoholic') != 'Alcoholic' else ' (with alcohol)'}: {', '.join(n for n, _ in _parts(d))}" for d in out) + (f"\nI left out {plural(no, 'drink')} because of an allergy." if no else "") + f"\nSay \"cocktail recipe for {out[0]['strDrink']}\" for the steps.", {"drinks": [d["strDrink"] for d in out]}
    name = re.sub(r"\s+(?:cocktail|mocktail)$", "", name, flags=re.I)
    got = (hub.get("mealdb", _COCKTAILS + "search.php", {"s": name}, ttl=604800) or {}).get("drinks")
    if not isinstance(got, list) or not got:
        raise ValueError(f"TheCocktailDB doesn't know \"{name}\"")
    d = next((r for r in got if r["strDrink"].lower() == name.lower()), got[0])
    bad, word = _apollo(di, d)
    if bad:
        return f"{d['strDrink']}: {word}", {"drink": d["strDrink"], "blocked": True}
    strong = d.get("strAlcoholic") == "Alcoholic"
    return (f"{d['strDrink']}, in a {str(d.get('strGlass') or 'glass').lower()}:\n" + "\n".join(f"- {q + ' ' if q else ''}{n}" for n, q in _parts(d)) + f"\n{str(d.get('strInstructions') or '').strip()}"
            + (f"\n{word}" if word else "") + ("\nIt has alcohol: water beside it, and nobody drives afterwards." if strong else "")), {"drink": d["strDrink"], "alcohol": strong}


_STRONG = {"beer": (330, 5.0), "pint": (500, 5.0), "strong beer": (330, 8.0), "wine": (150, 12.5), "whisky": (30, 42.8), "whiskey": (30, 42.8), "rum": (30, 42.8), "vodka": (30, 42.8), "gin": (30, 42.8), "tequila": (30, 40.0), "shot": (30, 42.8), "peg": (30, 42.8), "large peg": (60, 42.8), "cocktail": (180, 12.0), "champagne": (120, 12.0)}


@SKILLS.add("dionysus_drink_count", r"how much alcohol (?:is|are|was)(?: there)? in (?P<w>.+)", r"i(?:'ve| have)? (?:had|drunk|drank) (?P<w2>(?:\d{1,2}|an?|one|two|three|four|five|six|seven|eight) (?:glass(?:es)? of |bottles? of |cans? of |shots? of |pegs? of )?(?:strong beers?|beers?|pints?|wine|glass(?:es)? of wine|whiske?y|whiskies|rum|vodkas?|gin|tequilas?|shots?|(?:large )?pegs?|cocktails?|champagne).*?)(?:[,.]? (?:can|may|am) i .*|[,.]? when (?:am|will|can) i .*)", r"can i drive after (?P<w3>.+)")
def drink_count(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """How much alcohol some drinks hold, and how long the body needs. It never says that somebody may drive.

    Say, for example: "how much alcohol is in 3 beers".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``w`` the drinks.

    Returns:
        tuple[str, dict]: Grams and hours.

    Raises:
        ValueError: When I don't know the drink.
    """
    said = (m.get("w") or m.get("w2") or m.get("w3") or "").lower()
    num = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
    total, parts = 0.0, []
    for x in re.finditer(r"(?:(\d{1,2}|an?|one|two|three|four|five|six|seven|eight) )?(?:(?:glass(?:es)?|bottles?|cans?|shots?|pegs?) of )?(strong beer|large peg|beer|pint|wine|whiske?y|rum|vodka|gin|tequila|shot|peg|cocktail|champagne)s?\b(?: \(?(\d{2,4}) ?ml\)?)?", said):
        n, k = num.get(x[1] or "a") or int(x[1]), x[2]
        ml, vol = _STRONG[k]
        ml = int(x[3]) if x[3] else ml
        g = n * ml * vol / 100 * 0.789
        total += g
        parts.append(f"{n} x {k} ({ml} ml, {vol:g} %): {g:.0f} g")
    if not parts:
        raise ValueError("Which drinks, and how many? Such as \"how much alcohol is in 2 beers and a whisky\"")
    hours = total / 7                                             # slower than the average, so that the figure errs on the safe side
    out = f"{'; '.join(parts)}. Together {total:.0f} g of pure alcohol. A body breaks down roughly 5 to 10 g an hour, so it needs about {total / 10:.0f} to {total / 5:.0f} hours; coffee, a shower or food don't make it faster."
    out += "\nDon't drive or ride tonight, and perhaps not early tomorrow: how you feel says nothing about it. Take a cab, or ask me to message somebody."
    if total >= 60:
        out += "\nThat is a lot in one evening. Water now, eat something, and don't stay alone. If somebody can't be woken, breathes slowly or is cold and pale: 112, and lay them on their side."
    return out, {"grams": round(total), "hours": round(hours, 1)}
