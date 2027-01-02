"""
modules/orpheus/studio_skills.py

What you say to the studio: make a song, a music video, a film, an audiobook, a comic, a picture; speak in any character; play rain.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from core import api_hub as hub
from core import creative
from core.local_files import new, pick
from core.skills import Skills, confirm, listed, plural
from modules.orpheus import compose, forge, pictures, studio, voices

SKILLS = Skills("orpheus")
_MAKE = r"(?:make|create|prepare|compose|produce|generate|record|write and sing|sing|give me|do)(?: me| us)? "
#: Things that are drawn from shapes and real words instead of being painted.
_SHAPES = ("diagram", "chart", "icon", "drawing", "colouring page", "sticker", "meme", "map", "3D model", "infographic")
_OF = r"(?: (?:about|on|of|for|from|to|with|in|that|explaining|showing|where|called|based on|using|,)\b ?(?P<w>.+))?"


def _studio(orp: Any) -> studio.Studio:
    """The studio of Orpheus.

    Args:
        orp (Any): Orpheus.

    Returns:
        studio.Studio: It.
    """
    return orp.studio


def _drawn_otherwise(m: dict) -> bool:
    """Whether a request for a picture means something with exact lines or words, which ``forge`` draws.

    Args:
        m (dict): The parts of the request.

    Returns:
        bool: True if so.
    """
    whole = " ".join(x for x in (m.get("a"), m.get("w"), m.get("w2")) if x)
    return forge.kind_of(m.get("w") or "") in _SHAPES or bool(re.search(r"\b(?:svg|vector|pdf|dxf|colou?ring|stickers?|memes?|flow ?charts?|mind ?maps?)\b", whole, re.I))


def _about(text: str) -> str:
    """What a request asks for, with the words before the kind of work kept: "a sad hindi lofi song about rain".

    Args:
        text (str): The request.

    Returns:
        str: The wish.
    """
    t = re.sub(r"^(?:hey |ok )?(?:hestia,? )?(?:please )?(?:can|could|would|will)? ?(?:you )?(?:please )?" + _MAKE + r"(?:an? |the |some )?", "", text.strip().rstrip("?.!"), flags=re.I)
    return re.sub(r"\b(?:short|animated|ai|music|video|clip|song|film|movie|reel)\b(?= (?:about|on|of|where|that)\b)", "", t, flags=re.I).strip() or text.strip()


def _style(text: str) -> str:
    """The kind of music that is named.

    Args:
        text (str): The request.

    Returns:
        str: Its name; "" when none is.
    """
    s = compose.style_of(text, "")
    return {"lofi": "lo-fi hip hop", "raga": "Indian classical, sitar and tabla", "bollywood": "Bollywood film song", "bhangra": "bhangra, dhol", "8bit": "8-bit chiptune", "hiphop": "hip hop", "devotional": "bhajan, harmonium and tabla"}.get(s, s)


def _wish(text: str, seconds: float, most: float) -> dict:
    """The details that a request names.

    Args:
        text (str): The request.
        seconds (float): The usual length.
        most (float): The longest.

    Returns:
        dict: ``lang``, ``seconds``, ``shape``, ``look`` and ``singer``.
    """
    return {"lang": voices.language(text), "seconds": studio.seconds_of(text, seconds, most), "shape": pictures.shape_of(text), "look": pictures.look_of(text), "singer": studio.singer_of(text)}


def _said(orp: Any, w: dict) -> tuple[str, dict]:
    """Say that a work has begun, and who will do it.

    Args:
        orp (Any): Orpheus.
        w (dict): Its record.

    Returns:
        tuple[str, dict]: The words.
    """
    kind, tail = w["what"], ""
    if kind in ("song", "clip", "music") and not hub.ready("hfspaces") and not w.get("song"):
        tail = " Without a free Hugging Face token no singer is there" + (": my own band plays." if kind == "music" else ", so the words will be spoken over my own band.") + " \"How do I get a key for Hugging Face Spaces\" shows the steps."
    ahead = sum(x["state"] in ("waiting", "making") for x in _studio(orp).works()) - 1
    return f"I'm making the {studio.KINDS[kind]} \"{w['name']}\"; it takes {studio.after(kind)}." + (f" {plural(ahead, 'work')} before it." if ahead > 0 else "") + f"{tail} I'll tell you when it is ready; /studio shows how far it is.", {"work": w["id"], "kind": kind}


def last(orp: Any, words: str, kinds: tuple[str, ...]) -> Optional[dict]:
    """The finished work that some words mean.

    Args:
        orp (Any): Orpheus.
        words (str): Its name, or "my last song".
        kinds (tuple[str, ...]): Which kinds.

    Returns:
        Optional[dict]: Its record.
    """
    rows = [w for w in _studio(orp).works() if w["what"] in kinds and w["state"] == "ready"]
    low = re.sub(r"[\"'“”]", "", (words or "").lower())
    named = next((w for w in reversed(rows) if len(w["name"]) > 2 and w["name"].lower() in low), None)
    return named or (rows[-1] if rows and re.search(r"\b(?:last|latest|that|this|it|my) ?(?:song|one|music|track)?\b", low) else None)


@SKILLS.add("orpheus_make_clip", _MAKE + r"(?:an? |the )?(?P<a>(?:[\w-]+ ){0,6}?)music video" + _OF, r"(?:turn|make) (?P<t>my last song|that song|this song|the song .+?|my song .+?) into a (?:[\w-]+ ){0,3}(?:music )?video")
def make_clip(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """A music video: to a song that is there, or with a new one.

    Say, for example: "make a music video about a lonely satellite".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): ``w`` what about, ``t`` which song.

    Returns:
        tuple[str, dict]: That it has begun.

    Raises:
        ValueError: When the song isn't there.
    """
    words = m.get("t") or m.get("w") or ""
    old = last(orp, words, ("song", "music")) if re.search(r"\b(?:my|last|that|this|the) (?:last |latest )?(?:song|track|music)\b", words, re.I) or any(w["name"].lower() in words.lower() for w in _studio(orp).works() if w["what"] == "song" and len(w["name"]) > 3) else None
    if m.get("t") and old is None:
        raise ValueError("I haven't made a song yet that this could mean. Say \"make a song about …\", or \"make a music video about …\"")
    d = _wish(text, 75, 180)
    if old:
        return _said(orp, _studio(orp).begin("clip", f"{old['wish']} {words}", song=old["id"], title=old["name"], shape=d["shape"], look=d["look"], seconds=old.get("seconds") or 60, lang=old.get("lang") or ""))
    return _said(orp, _studio(orp).begin("clip", _about(text), style=_style(text), **d))


@SKILLS.add("orpheus_make_song", _MAKE + r"(?:an? |the |another )?(?P<a>(?:[\w-]+ ){0,7}?)(?P<k>song|rap|lullaby|jingle|anthem|bhajan|ghazal|qawwali|duet|track with (?:vocals|lyrics))" + _OF, r"(?:sing|record) (?P<mine>my (?:last )?(?:lyrics|poem|words))(?: as (?P<how>.+))?")
def make_song(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """A song with words and a singer, in any of some fifty languages, from soprano to bass, choir and rap.

    Say, for example: "make a sad hindi lofi song about the first rain for a deep female voice".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): ``mine`` to sing lyrics of yours that Orpheus keeps.

    Returns:
        tuple[str, dict]: That it has begun.

    Raises:
        ValueError: When there are no lyrics.
    """
    d = _wish(text, 90, 240)
    more: dict = {}
    if m.get("mine"):
        rows = orp.db.get_recent("poem" if "poem" in m["mine"] else "lyrics", 1)
        if not rows:
            raise ValueError("I have no words of yours yet. Say \"write lyrics about …\" first, or \"make a song about …\"")
        lines = [x for x in str(rows[0]["content"]).strip().splitlines()]
        more = {"lyrics": "\n".join(lines if any(x.startswith("[") for x in lines) else ["[Verse]", *lines]), "title": str(rows[0].get("title") or "My song")}
    if not d["singer"] and m.get("k") in ("rap", "duet"):
        d["singer"] = m["k"]
    return _said(orp, _studio(orp).begin("song", more.get("title") or _about(text), style=_style(f"{m.get('how') or ''} {text}") or {"lullaby": "lullaby, soft", "bhajan": "bhajan, harmonium and tabla", "rap": "hip hop", "ghazal": "ghazal, harmonium, slow", "qawwali": "qawwali, clapping choir"}.get(m.get("k") or "", ""), **d, **more))


@SKILLS.add("orpheus_make_music", _MAKE + r"(?:an? |the |some )?(?P<a>(?:[\w-]+ ){0,7}?)(?P<k>instrumental(?: music| track)?|beat|background music|soundtrack|theme tune|melody|music)" + _OF, check=lambda m: not re.search(r"playlist|midi?|sheet|notation|xml|recommend|\bplans?\b|\blists?\b|\bnotes?\b|video|louder|quieter|\bplay\b", f"{m.get('a') or ''} {m.get('w') or ''}", re.I))
def make_music(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """Music without words.

    Say, for example: "compose calm piano background music".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: That it has begun.
    """
    d = _wish(text, 60, 240)
    return _said(orp, _studio(orp).begin("music", _about(text), style=_style(text), seconds=d["seconds"]))


@SKILLS.add("orpheus_make_film", _MAKE + r"(?:an? |the )?(?P<a>(?:[\w-]+ ){0,7}?)(?P<k>film|movie|cartoon|reel|trailer|video story|story video|video)" + _OF, r"(?:turn|make) (?P<s>my (?:last |latest )?(?:script|screenplay|story)|the script .+?) into a (?:[\w-]+ ){0,3}(?:film|movie|video|cartoon)(?P<rest>.*)", r"film (?P<s2>my (?:last |latest )?(?:script|screenplay)|the script .+)",
            check=lambda m: not re.search(r"\b(?:recommend\w*|suggest\w*|call|list|note|reminder|playlist|louder|resume|from my (?:photos|videos)|to (?:mp4|mp3|gif|text))\b", f"{m.get('a') or ''} {m.get('w') or ''}", re.I))
def make_film(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """A short film: story, voices, pictures, a few moving shots, music and subtitles.

    Say, for example: "make a short film about a robot who learns to make chai".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): ``s`` to film a script of Metis, or your last story.

    Returns:
        tuple[str, dict]: That it has begun.

    Raises:
        ValueError: When the script or story isn't there.
    """
    d = _wish(text, 60, 300)
    if re.search(r"\b(?:reel|short video|status)\b", text, re.I):
        d["shape"] = "tall"
    if re.search(r"cartoon", text, re.I) and d["look"] == "cinematic":
        d["look"] = "3d"
    s = m.get("s") or m.get("s2") or (m.get("w") if re.search(r"\bmy (?:last |latest )?(?:script|screenplay|story)\b", m.get("w") or "", re.I) else "")
    if s and "story" in s.lower():
        rows = orp.db.get_recent("story", 1)
        if not rows:
            raise ValueError("I have no story of yours yet. Say \"write a story about …\" first, or \"make a film about …\"")
        return _said(orp, _studio(orp).begin("film", f"Film this story closely: {str(rows[0]['content'])[:1700]}", title=str(rows[0].get("title") or "My story"), **{k: d[k] for k in ("lang", "seconds", "shape", "look")}))
    if s:
        name = re.sub(r"^(?:my (?:last |latest )?|the )(?:script|screenplay)s?\b ?(?:called )?", "", s, flags=re.I).strip(" \"'")
        got = _studio(orp).script(name)
        if not got:
            raise ValueError("Metis has no such script. Say \"write a screenplay about …\" first")
        return _said(orp, _studio(orp).begin("film", got.get("wish") or got["title"], title=got["title"], script=got["title"], **{**{k: d[k] for k in ("seconds", "shape", "look")}, "lang": d["lang"] or got.get("lang") or ""}))
    return _said(orp, _studio(orp).begin("film", _about(text), **{k: d[k] for k in ("lang", "seconds", "shape", "look")}))


@SKILLS.add("orpheus_make_audiobook", _MAKE + r"(?:an? |the )?(?P<a>(?:[\w-]+ ){0,6}?)(?P<k>audio ?book|podcast|radio play|audio story|audio drama|bedtime story audio)" + _OF, r"(?:turn|make) (?P<s>my (?:last |latest )?(?:story|poem)|.+?\.(?:txt|md|docx|pdf)) into an? (?:audio ?book|audio|podcast)(?P<rest>.*)", r"read (?P<s2>.+?\.(?:txt|md|docx|pdf)) (?:aloud )?as an? audio ?book(?P<rest2>.*)")
def make_audiobook(orp: Any, text: str, m: dict) -> Any:
    """An audiobook, a radio play with several voices, or a podcast; or a text of yours, read aloud.

    Say, for example: "make a podcast about black holes".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): ``s`` a text that is there.

    Returns:
        Any: That it has begun, or a question before a file of yours is read by voices on the internet.

    Raises:
        ValueError: When the text isn't there.
    """
    d = _wish(text, 150, 600)
    s = m.get("s") or m.get("s2") or (m.get("w") if re.search(r"\bmy (?:last )?(?:story|poem)\b", m.get("w") or "", re.I) else "")
    how = (m.get("rest") or m.get("rest2") or "")
    if s and re.search(r"\.(?:txt|md|docx|pdf)\b", s, re.I):
        p = pick(s, (".txt", ".md", ".docx", ".pdf"))
        if p is None:
            raise ValueError(f"I can't find {s}")
        if not m.get("sure"):
            return confirm("orpheus_make_audiobook", {"s": str(p), "rest": how}, f"Read {p.name} aloud into an audiobook? Its text goes to the voices of Microsoft Edge on the internet; nothing else of yours does.", f"make an audiobook of {p.name}")
        body = _text_of(p)
        return _said(orp, _studio(orp).begin("book", p.stem, title=p.stem, text=body, voice=voices.actor(how), lang=voices.language(how) or voices.language(body[:400], "english"), seconds=0))
    if s:
        rows = orp.db.get_recent("poem" if "poem" in s.lower() else "story", 1)
        if not rows:
            raise ValueError("I have nothing of yours yet that I could read. Say \"write a story about …\" first")
        return _said(orp, _studio(orp).begin("book", str(rows[0].get("title") or "story"), title=str(rows[0].get("title") or "My story"), text=str(rows[0]["content"]), voice=voices.actor(how), lang=voices.language(str(rows[0]["content"])[:400], "english"), seconds=0))
    return _said(orp, _studio(orp).begin("book", _about(text), talk=bool(re.search("podcast", text, re.I)), lang=d["lang"], seconds=d["seconds"]))


def _text_of(p: Path) -> str:
    """The text of a file.

    Args:
        p (Path): The file.

    Returns:
        str: Its text, at most 60,000 letters.

    Raises:
        ValueError: When it has none.
    """
    if p.suffix.lower() == ".docx":
        import docx
        t = "\n".join(x.text for x in docx.Document(str(p)).paragraphs)
    elif p.suffix.lower() == ".pdf":
        import fitz
        with fitz.open(p) as d:
            t = "\n".join(page.get_text() for page in d)
    else:
        t = p.read_text(encoding="utf-8", errors="replace")
    if len(t.split()) < 3:
        raise ValueError(f"{p.name} has no text that I can read")
    return t[:60000]


@SKILLS.add("orpheus_make_comic", _MAKE + r"(?:an? |the )?(?P<a>(?:[\w-]+ ){0,5}?)(?P<k>comic(?: strip| page)?|manga(?: page)?)" + _OF)
def make_comic(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """A comic page with three to six panels.

    Say, for example: "make a comic about a cat that runs an office".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: That it has begun.
    """
    n = re.search(r"\b([3-6]|three|four|five|six)[- ]panels?", text, re.I)
    many = ({"three": 3, "four": 4, "five": 5, "six": 6}.get(n[1].lower()) or int(n[1])) if n else 4
    return _said(orp, _studio(orp).begin("comic", _about(text), many=many, look=pictures.look_of(text, "comic"), lang=voices.language(text)))


@SKILLS.add("orpheus_make_picture", r"(?:paint|draw|illustrate)(?: me| us)? (?P<w>(?!attention|a line|up|conclusions?|cards?|\d+ cards?|a card|secret|the curtain|lots|water|blood).{4,})", r"(?:make|create|generate|design)(?: me| us)? (?:an? |the |some |(?P<n>two|three|four|[2-4]) )?(?P<a>(?:[\w-]+ ){0,5}?)(?:picture|image|painting|drawing|illustration|poster(?! for\b| saying\b| with the (?:words|text)\b| as (?:an? )?(?:pdf|svg))|wallpaper|artwork|album cover|book cover|logo)s?(?: (?:of|about|for|with|showing|that shows) (?P<w2>.+))?",
            check=lambda m: not re.search(r"\b(?:cad|charts?|graphs?|plots?|diagrams?|spending|expenses|reports?|slides?|pdf|technical|engineering|my (?:screen|data|money|week|day))\b", " ".join(m.get(k) or "" for k in ("a", "w", "w2")), re.I) and not _drawn_otherwise(m))
def make_picture(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """A picture from words, in one of eighteen looks.

    Say, for example: "paint a lighthouse in a storm as a watercolour".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): ``w`` what it shows, ``n`` how many.

    Returns:
        tuple[str, dict]: That it has begun.

    Raises:
        ValueError: When nothing is described.
    """
    w = m.get("w") or m.get("w2") or ""
    if not w:
        raise ValueError("A picture of what? Such as \"paint a lighthouse in a storm, as a watercolour\"")
    many = {"two": 2, "three": 3, "four": 4}.get((m.get("n") or "").lower()) or int(m.get("n") or 1)
    what = f"{m.get('a') or ''}{'poster art, ' if 'poster' in text.lower() else ''}{w}"
    return _said(orp, _studio(orp).begin("picture", what.strip(), title=w, look=pictures.look_of(text), shape=pictures.shape_of(text, "square" if re.search(r"cover|logo", text, re.I) else "wide"), many=many))


@SKILLS.add("orpheus_speak_as", r"(?:say|speak|read|announce) (?P<t>[\"“'].+[\"”']|.+?) (?:in|with|like|as) (?:an? |the |my )?(?P<v>(?:[\w'’-]+ ){0,4}(?:voice|accent|tone)|(?:creepy |wise |very )?(?:old (?:man|woman)|giant|robot|ghost|witch|wizard|villain|monster|goblin|alien|chipmunk|news ?reader|stadium announcer|little (?:girl|boy)|whisper))", r"(?:let|have) (?:an? |the )?(?P<v2>[\w -]{3,30}?) say:? (?P<t2>.+)",
            check=lambda m: bool(m.get("v2") is None or voices.actor(m["v2"], "") or re.search("voice", m["v2"])))
def speak_as(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """Speak a sentence as one of some thirty characters, in more than twenty languages.

    Say, for example: "say welcome home in a wizard's voice".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): ``t`` the words, ``v`` the voice.

    Returns:
        tuple[str, dict]: The file.
    """
    who, words = m.get("v") or m.get("v2") or "", (m.get("t") or m.get("t2") or "").strip("\"“”' ")
    creative.decent(f"{words} in the voice of {who}")
    a = voices.actor(who)
    p = new("orpheus", f"{a} {words[:30]}.mp3")
    by = voices.speak(words[:5000], p, a, voices.language(who) or voices.language(words, "english"), play=bool(re.search(r"act|play|dramatic|emotion|angry|sad|excited|cry", who, re.I)))
    return f"Spoken as {a.replace('_', ' ')} ({voices.ACTORS[a].says}), by {by}: {p}", {"file": str(p), "actor": a, "by": by}


@SKILLS.add("orpheus_narrate", r"(?:narrate|read aloud|record a narration of|make a recording of)(?: this| the following)?\s*:\s*(?P<words>.+)")
def narrate(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """Read a longer text aloud into a sound file.

    Say, for example: "narrate: the sun rose slowly over the lake".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): ``words``; ``title`` for the file's name, and ``near`` when the text must not leave this computer.

    Returns:
        tuple[str, dict]: The file.

    Raises:
        ValueError: Without a text, or without a voice.
    """
    words = (m.get("words") or "").strip()
    if not words:
        raise ValueError("What should I read? Put the text after a colon: \"narrate: ...\"")
    creative.decent(words)
    p = new("orpheus", f"{(m.get('title') or words)[:40]}.mp3").resolve()
    by = voices.speak(words[:9000], p, "narrator", voices.language(m.get("title") or "", "english"), near=bool(m.get("near")))
    return f"Read aloud by {by}: {p}", {"file": str(p), "by": by}


@SKILLS.add("orpheus_voices", r"(?:which|what|show me the|list the|show) (?:voices|characters|singers|actors)(?: (?:do you have|can you do|are there|can you use|in the studio))?", r"(?:which|what) (?:languages|styles|looks) can (?:you|the studio) (?:sing|speak|paint|make)(?: in)?")
def voices_there(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """The characters, singers, languages, kinds of music and looks.

    Say, for example: "which voices do you have".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The lists.
    """
    return (f"Speakers: {listed(list(voices.ACTORS))}.\nSingers: {listed(list(studio.SINGERS))}.\nSpoken languages: {listed(list(voices.LANGUAGES))}. Songs can be sung in about fifty.\nMusic: {listed(list(compose.STYLES))}, or describe your own.\nLooks: {listed(list(pictures.LOOKS))}.\n"
            "Say for example \"make a sad Hindi lo-fi song for a deep female voice\", or \"say welcome home in a wizard's voice\"."), {"actors": list(voices.ACTORS), "singers": list(studio.SINGERS)}


@SKILLS.add("orpheus_my_works", r"(?:show|list|open)(?: me)? (?:all )?my (?:works|songs|films|movies|music videos|comics|audiobooks|pictures|creations in the studio)", r"(?:how far|how long|is|what about) (?:is |are )?(?:my |the )(?P<k>song|film|movie|music video|video|comic|audiobook|picture|music)(?: (?:ready|done|finished|coming along))?(?: yet)?", r"(?P<stop>(?:stop|cancel) (?:making|generating) (?:the |my )?(?:song|film|movie|music video|video|comic|audiobook|picture|music)s?|stop the studio)", r"(?:delete|remove) (?:my |the )(?P<k2>song|film|music video|comic|audiobook|picture) (?P<del>.+)")
def my_works(orp: Any, text: str, m: dict) -> Any:
    """What was made and how far the rest is; stop or delete a work.

    Say, for example: "show my works".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): ``stop``, or ``del`` a name.

    Returns:
        Any: The list, or a question.

    Raises:
        ValueError: When there is nothing.
    """
    s = _studio(orp)
    rows = s.works()
    if m.get("stop"):
        on = [w for w in rows if w["state"] in ("waiting", "making")]
        for w in on:
            s.stop(w["id"])
        return (f"Stopped: {listed([w['name'] for w in on])}." if on else "Nothing is being made."), {"stopped": len(on)}
    if m.get("del"):
        w = next((w for w in reversed(rows) if m["del"].strip("\"' ").lower() in w["name"].lower()), None)
        if w is None:
            raise ValueError(f"I have no work called {m['del']}")
        if not m.get("sure"):
            return confirm("orpheus_my_works", {"del": w["name"]}, f"Delete {studio.told(w)} and its files?", f"delete {w['name']}")
        s.remove(w["id"])
        return f"\"{w['name']}\" is deleted.", {}
    if not rows:
        raise ValueError("Nothing was made yet. Say \"make a song about the monsoon\", or \"make a film about a robot who learns to cook\"")
    want = {"movie": "film", "movies": "film", "video": "clip", "music video": "clip", "music videos": "clip", "audiobook": "book"}
    k = m.get("k") or next((x for x in ("music video", "song", "film", "movie", "comic", "audiobook", "picture") if x in text.lower()), "")
    some = [w for w in rows if not k or w["what"] == want.get(k, k)] or rows
    return "\n".join(f"- {studio.told(w)}; {studio.since(w['changed'])}" for w in reversed(some[-12:])) + "\nListen, watch and download on /studio.", {"works": [{x: w.get(x) for x in ("id", "name", "what", "state", "done")} for w in some[-12:]]}


@SKILLS.add("orpheus_make_again", r"(?:make|do|try) (?:that|the|my last|the last) (?P<k>song|film|movie|music video|video|comic|picture|music|audiobook|one)?(?: .{2,40}?)? ?again(?:,? (?:but )?(?P<how>.+))?", r"(?:make|give me) another version(?: of (?:it|that|the last one))?(?:,? (?:but )?(?P<how2>.+))?")
def make_again(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """Another version of the last work, with what should be different.

    Say, for example: "make that song again but slower".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): ``how`` it should differ: "slower", "in Hindi", "as anime".

    Returns:
        tuple[str, dict]: That it has begun.

    Raises:
        ValueError: When nothing was made yet.
    """
    kind = {"movie": "film", "video": "clip", "music video": "clip", "audiobook": "book", "one": ""}.get(m.get("k") or "", m.get("k") or "")
    rows = [w for w in _studio(orp).works() if not kind or w["what"] == kind]
    if not rows:
        raise ValueError("I haven't made one yet")
    w, how = rows[-1], m.get("how") or m.get("how2") or ""
    keep = {k: w[k] for k in ("lang", "seconds", "shape", "look", "singer", "style", "many", "talk", "song", "script", "sort", "picture", "own") if w.get(k)}
    if w["what"] == "file" and (_studio(orp).folder(w["id"]) / "text.txt").is_file():
        keep["text"] = (_studio(orp).folder(w["id"]) / "text.txt").read_text(encoding="utf-8")
    d = _wish(how, keep.get("seconds", 60), 300)
    keep |= {k: v for k, v in (("lang", d["lang"]), ("singer", d["singer"]), ("style", _style(how))) if v}
    if re.search(r"\d+ ?(?:sec|min)|minute", how):
        keep["seconds"] = d["seconds"]
    if pictures.look_of(how, "") and how:
        keep["look"] = pictures.look_of(how)
    if how:
        keep.pop("script", None)
    return _said(orp, _studio(orp).begin(w["what"], f"{w['wish']}{'. This time: ' + how if how else ''}", **keep, **({"lyrics": w["lyrics"], "title": w["name"]} if w["what"] == "song" and w.get("lyrics") and not re.search(r"words|lyrics|about|in \w+$", how) else {})))


@SKILLS.add("orpheus_soundscape", _MAKE + r"(?:an? |the |some )?(?:(?P<h>[\d.]+|an|one|two) (?:minutes?|hours?) of )?(?P<k>rain|thunder(?:storm)?|storm|ocean|sea|waves?|beach|wind|forest|fire|campfire|river|stream|waterfall|fan|train|white noise|brown noise|pink noise)(?: (?:sounds?|noises?|ambience))?(?: for (?P<w>.+))?")
def soundscape(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """Rain, waves, wind, a fire or noise as a file, made here without the internet.

    Say, for example: "make 30 minutes of rain sounds".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): ``k`` what.

    Returns:
        tuple[str, dict]: The file.
    """
    k = next(v for x, v in compose.SOUNDS.items() if x in m["k"].lower())
    s = studio.seconds_of(text, 600, 3600)
    p = new("orpheus", f"{m['k']}.mp3")
    raw = p.with_suffix(".wav")
    compose.ambience(k, min(s, 600), raw)                         # ten minutes are made; a longer file repeats them
    voices.run(["-stream_loop", "-1", "-i", str(raw), "-t", f"{s:.0f}", "-b:a", "128k", str(p)])
    raw.unlink(missing_ok=True)
    return f"{m['k'].capitalize()}, {plural(round(s / 60), 'minute')}: {p}", {"file": str(p), "seconds": s}


@SKILLS.add("orpheus_studio_check", r"(?:what can the studio do(?: right now| today)?|(?:is|check) the studio(?: ready)?|studio (?:check|status))")
def studio_check(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """Which services the studio can use now, and what is missing.

    Say, for example: "what can the studio do".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The state of each part.
    """
    import importlib.util
    import shutil

    from core import free_models
    on = bool(creative.setting("cloud", True))
    have = [hub.service(n).name for n in ("cloudflare", "pollinations", "aihorde") if on and hub.ready(n)]
    write = [hub.service(n).name for n in free_models.available()] if on else []
    rows = [("Writing", listed(write + (["Pollinations"] if on else []) + ["the model on this computer"])), ("Singing", "ACE-Step on Hugging Face" if on and hub.ready("hfspaces") else "nobody: a free Hugging Face token is missing, so words are spoken over my own band"),
            ("Pictures", listed(have) or "my own simple landscapes"), ("Moving pictures", f"LTX-Video and Wan on Hugging Face, {int(creative.setting('clips', 2))} for each film" if on and hub.ready("hfspaces") else "a slow camera over still pictures"),
            ("Voices", "Microsoft Edge voices" if importlib.util.find_spec("edge_tts") else "missing: run pip install edge-tts; until then the voice of this computer"), ("Acting voices", listed([hub.service(n).name for n in ("gemini", "groq") if on and hub.ready(n)]) or "none; a free Gemini or Groq key brings them"),
            ("Cutting", "ffmpeg is there" if shutil.which("ffmpeg") else "ffmpeg is missing: winget install Gyan.FFmpeg")]
    return "\n".join(f"- {a}: {b}" for a, b in rows) + ("" if on else "\nThe internet is switched off for the studio (creative.cloud in the config).") + "\n\"How do I get a key for Hugging Face Spaces\" shows the steps for a key.", {"parts": dict(rows)}
