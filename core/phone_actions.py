"""
core/phone_actions.py

What a phone can do for you when you ask it by voice: call, text, open an app, find the way, play something, set an alarm.

The hub works out what you mean; the phone carries it out. Each action holds the details for Hestia's Android app and, where
one exists, a link that any phone can open (``tel:``, ``sms:``, a map), which is what the web page and an iPhone shortcut use.
"""
from __future__ import annotations

import re
from typing import Callable, Optional
from urllib.parse import quote

#: Apps and pages by name: a web address that the app itself catches when it is installed.
APPS = {
    "youtube": "https://www.youtube.com/", "youtube music": "https://music.youtube.com/", "spotify": "https://open.spotify.com/", "whatsapp": "https://wa.me/", "instagram": "https://www.instagram.com/",
    "facebook": "https://www.facebook.com/", "twitter": "https://x.com/", "x": "https://x.com/", "linkedin": "https://www.linkedin.com/", "reddit": "https://www.reddit.com/", "telegram": "https://t.me/",
    "gmail": "https://mail.google.com/", "google": "https://www.google.com/", "google maps": "https://maps.google.com/", "maps": "https://maps.google.com/", "google drive": "https://drive.google.com/",
    "drive": "https://drive.google.com/", "google photos": "https://photos.google.com/", "google calendar": "https://calendar.google.com/", "netflix": "https://www.netflix.com/",
    "prime video": "https://www.primevideo.com/", "hotstar": "https://www.hotstar.com/", "amazon": "https://www.amazon.in/", "flipkart": "https://www.flipkart.com/", "swiggy": "https://www.swiggy.com/",
    "zomato": "https://www.zomato.com/", "uber": "https://m.uber.com/", "ola": "https://book.olacabs.com/", "github": "https://github.com/", "chatgpt": "https://chatgpt.com/", "claude": "https://claude.ai/",
}
_PLAYERS = {"spotify": "https://open.spotify.com/search/{q}", "youtube": "https://www.youtube.com/results?search_query={q}", "youtube music": "https://music.youtube.com/search?q={q}"}
#: "Open the gate" is for the house, "open report.pdf" for the laptop.
_NOT_APPS = re.compile(r"\b(?:gate|garage|doors?|blinds?|curtains?|windows?|valve|shutters?|lock|file|folder|document|report|thesis|pdf|tab|page|website|link|project|cad|drawing|section|chapter)\b|\.\w{2,5}\b", re.I)
_ELSEWHERE = re.compile(r"\b(?:on|in|from) (?:my |the )?(?:laptop|desktop|computer|pc|tv|television|ipad|tablet)\b", re.I)
_WHO = r"(?P<who>\+?[\d ()-]{5,18}|[^\W\d][\w.'’-]*(?: [\w.'’-]+){0,3}?)"


def _call(m: re.Match) -> Optional[dict]:
    """Read whom to call, unless the words mean something else.

    Args:
        m (re.Match): The match.

    Returns:
        Optional[dict]: The action.
    """
    who = m["who"].strip()
    if re.match(r"(?:me|it|this|that|them|a|an|the|everyone|off|back)\b", who, re.I):
        return None
    return {"do": "call", "who": who}


def _text(m: re.Match) -> Optional[dict]:
    """A text or WhatsApp message.

    Args:
        m (re.Match): The match.

    Returns:
        Optional[dict]: The action.
    """
    who = m["who"].strip()
    if re.match(r"(?:me|it|this|that|a|an|the)\b", who, re.I):
        return None
    return {"do": "whatsapp" if "whatsapp" in m[0].lower().replace(m["msg"].lower(), "") else "text", "who": who, "text": m["msg"].strip(" \"“”")}


def _go(m: re.Match) -> Optional[dict]:
    """Directions.

    Args:
        m (re.Match): The match.

    Returns:
        Optional[dict]: The action.
    """
    to = m["to"].strip()
    return {"do": "navigate", "to": to, "url": f"https://www.google.com/maps/dir/?api=1&destination={quote(to)}"}


def _open(m: re.Match) -> Optional[dict]:
    """An app.

    Args:
        m (re.Match): The match.

    Returns:
        Optional[dict]: The action.
    """
    if re.match(r"my\b", m["app"], re.I):
        return None                                     # "open my memory web" is Hestia's
    app = re.sub(r"^the\s+|\s+app$", "", m["app"].strip(), flags=re.I)
    if app.lower() in ("camera", "the camera"):
        return {"do": "camera"}
    if app.lower() not in APPS and re.match(r"(?:start|go to)\b", m[0], re.I) and not re.search(r" app$", m["app"], re.I):
        return None                                     # "start my day", "go to sleep"
    if _NOT_APPS.search(app) or len(app.split()) > 3 or re.match(r"(?:up|it|this|that|a|an|new|all|notes?|chat|settings of)\b", app, re.I):
        return None
    out = {"do": "open", "app": app}
    if app.lower() in APPS:
        out["url"] = APPS[app.lower()]
    return out


def _play(m: re.Match) -> Optional[dict]:
    """Music or a video.

    Args:
        m (re.Match): The match.

    Returns:
        Optional[dict]: The action.
    """
    what, on = m["what"].strip(), (m["on"] or "").lower()
    if re.search(r"\b(?:game|quiz|chess|devil'?s advocate|role|part)\b", what, re.I) or re.fullmatch(r"(?:it|that|this|music|again)", what, re.I) and not on:
        return None
    return {"do": "play", "what": what, "on": on, "url": _PLAYERS.get(on, _PLAYERS["youtube"]).format(q=quote(what))}


def _alarm(m: re.Match) -> Optional[dict]:
    """Read the time and label of an alarm.

    Args:
        m (re.Match): The match.

    Returns:
        Optional[dict]: The action.
    """
    h, mi, half = int(m["h"]), int(m["m"] or 0), (m["ap"] or "").replace(".", "").replace(" ", "").lower()
    if h > 23 or mi > 59 or (half and not 1 <= h <= 12):
        return None
    if half:
        h = h % 12 + (12 if half.startswith("p") or half == "evening" else 0)
    elif 1 <= h <= 4:                                    # "wake me at 3" is rarely said for the afternoon, "alarm for 3" is unclear
        return None
    return {"do": "alarm", "hour": h, "minute": mi, "label": (m["label"] or "").strip()}


def _timer(m: re.Match) -> Optional[dict]:
    """Read the length of a timer; None when it is zero or over a day.

    Args:
        m (re.Match): The match.

    Returns:
        Optional[dict]: The action.
    """
    s = 0
    for n, unit in re.findall(r"(\d+|an?|one|two|three|five|ten|half an)[ -]?(hour|minute|min|second|sec)", m[0], re.I):
        v = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "five": 5, "ten": 10, "half an": 0.5}.get(n.lower()) or float(n)
        s += int(v * {"h": 3600, "m": 60, "s": 1}[unit[0].lower()])
    return {"do": "timer", "seconds": s} if 0 < s <= 86400 else None


_WORDS: tuple[tuple[str, str, Callable[[re.Match], Optional[dict]]], ...] = (
    ("text", rf"(?:text|sms|message|whatsapp|send (?:a |an )?(?:text|sms|message|whatsapp)(?: message)?(?: on whatsapp)? to) (?:to )?{_WHO}(?: on (?:whatsapp|sms))?(?:,|:| saying| that says| that| to say) (?P<msg>.+)", _text),
    ("call", rf"(?:call|dial|phone|ring up|make a call to|give a call to)(?: up)? {_WHO}(?: (?:on|from) (?:my |the )?(?:phone|mobile|speaker))?(?: (?:now|please))?", _call),
    ("navigate", r"(?:navigate|directions|get directions|show me the way|take me|start navigation|drive)(?: me)? to (?P<to>.{2,80})", _go),
    ("torch", r"(?:turn|switch) (?P<a>on|off)(?: the| my)? (?:flash ?light|torch|phone light)|(?:turn|switch)(?: the| my)? (?:flash ?light|torch|phone light) (?P<b>on|off)|(?:flash ?light|torch) (?P<c>on|off)", lambda m: {"do": "torch", "on": (m["a"] or m["b"] or m["c"]).lower() == "on"}),
    ("camera", r"(?:take|click|shoot) (?:a |an? )?(?:photo|picture|pic|selfie)|open (?:the |my )?camera", lambda m: {"do": "camera", "front": "selfie" in m[0].lower()}),
    ("alarm", r"(?:(?:set|put|make|create)(?: an?| the| my)? alarm (?:for|at)|wake me(?: up)? at|alarm (?:for|at)) (?P<h>\d{1,2})(?:[:.](?P<m>\d\d))?\s*(?P<ap>a\.? ?m\.?|p\.? ?m\.?)?(?: (?:for|called|named) (?P<label>.{1,40}))?(?: please)?", _alarm),
    ("timer", r"(?:(?:set|start|put)(?: an?| the)?(?: phone)? timer (?:for|of) .{3,40}|(?:set|start)(?: an?)? (?:\d+|one|two|three|five|ten)[ -](?:hour|minute|min|second|sec)s? timer|timer (?:for|of) .{3,40})", _timer),
    ("volume", r"(?:set |turn |change )?(?:the |my )?(?:phone(?:'s)? )?volume (?:to |at )?(?P<n>\d{1,3})\s*(?:%|percent)?|(?:turn (?:the )?volume (?P<d>up|down)|volume (?P<d2>up|down)|(?P<q>louder|quieter))", lambda m: {"do": "volume", **({"level": min(100, int(m["n"]))} if m["n"] else {"step": 1 if (m["d"] or m["d2"] or m["q"]).lower() in ("up", "louder") else -1})}),
    ("play", r"play (?P<what>.{2,80}?)(?: on (?P<on>spotify|youtube music|youtube))?(?: (?:on my phone|here))?", _play),
    ("open", r"(?:open|launch|start|go to) (?P<app>[\w .+&'-]{1,40}?)(?: (?:on my phone|here))?", _open),
)
#: What a phone without the Android app can do: open links.
LINKS = frozenset({"text", "call", "navigate", "play", "open"})
EVERYTHING = frozenset(w for w, _, _ in _WORDS)
_RX = tuple((w, re.compile(rf"(?:{p})\s*[.!?]*", re.I | re.S), fn) for w, p, fn in _WORDS)


def read(text: str, can: frozenset) -> Optional[dict]:
    """What a sentence asks the phone to do.

    Args:
        text (str): The request.
        can (frozenset): What this phone can do.

    Returns:
        Optional[dict]: The action, or None when it isn't for the phone.
    """
    t = " ".join((text or "").split())
    if _ELSEWHERE.search(t):
        return None
    for name, rx, fn in _RX:
        if name not in can:
            continue
        m = rx.fullmatch(t)
        a = fn(m) if m else None
        if a and (can is EVERYTHING or can == EVERYTHING or name in ("call", "text") or a.get("url")):
            return a
    return None


def read_all(text: str, can: frozenset) -> list[dict]:
    """What a sentence asks the phone to do, also when it asks for several things.

    Args:
        text (str): Such as "open youtube and turn on the torch".
        can (frozenset): What this phone can do.

    Returns:
        list[dict]: The actions; empty unless every part is one for the phone.
    """
    one = read(text, can)
    if one:
        return [one]
    parts = [p for p in re.split(r"\s*(?:,\s*(?:and\s+)?(?:then\s+)?|\s+and\s+(?:then\s+)?|\s+then\s+)", text or "") if p.strip()]
    acts = [read(p, can) for p in parts[:5]] if 1 < len(parts) <= 5 else []
    return [a for a in acts if a] if acts and all(a and a["do"] not in ("text", "whatsapp") for a in acts) else []


def digits(number: str) -> str:
    """A number for a link.

    Args:
        number (str): As written.

    Returns:
        str: Digits, with the plus sign in front if there was one.
    """
    n = re.sub(r"[^\d+]", "", number or "")
    return ("+" if n.startswith("+") else "") + n.replace("+", "")


def with_number(a: dict, number: str) -> dict:
    """Add the number of whoever is called or texted, and the link for it.

    Args:
        a (dict): The action.
        number (str): The phone number.

    Returns:
        dict: The completed action.
    """
    n = digits(number)
    if a["do"] == "call":
        url = f"tel:{n}"
    elif a["do"] == "whatsapp":
        wa = n.lstrip("+")
        url = f"https://wa.me/{'91' + wa if len(wa) == 10 else wa}?text={quote(a['text'])}"
    else:
        url = f"sms:{n}?&body={quote(a['text'])}"                # this spelling works on both iPhone and Android
    return {**a, "number": n, "url": url}
