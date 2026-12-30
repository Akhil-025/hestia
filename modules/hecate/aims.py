"""
modules/hecate/aims.py

What you are after: Hecate reads a request that needs more than one module and works out the kind of outcome, the subject, the limits,
what it silently requires (a decision needs the money and the time it takes, also when you mention neither) and what has to be made.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from core.query_splitter import _VERBY_STARTS
from modules.hecate.strengths import STRENGTHS, called_for

#: Words that make a subject yours; it is then never sent to a service on the internet.
PRIVATE = re.compile(r"\b(?:my|mine|me|our|us|i|i'm|i've|salary|bank|account|password|diagnos\w+|medicines?|doctor|wife|husband|girlfriend|boyfriend|mother|father|mom|mum|dad|son|daughter|sister|brother)\b|\b\d{10,}\b|[\w.]+@[\w.]+", re.I)
_MAKE = r"(?:make|write|create|prepare|build|design|produce|draft|give me|put together|turn (?:it|that|this|them|the results?) into)"
_THING = r"(?:odt|ods|odp|odg|presentation|slides?|deck|report|document|pdf|summary|poster|quiz|flash ?cards?|table|spreadsheet|mind ?map|diagram|infographic|podcast|video|film|song|comic|web ?site|web ?page|hand ?out|brochure|leaflet|one[- ]pager|essay|article|blog post|timeline|chart|audio ?book)"
_BUSINESS = r"(?:business|start-?up|company|shop|store|stall|caf[eé]|restaurant|channel|blog|newsletter|podcast|club|brand|agency|community|workshop|service|bakery|studio|gym|tuition|coaching|canteen|food truck|farm)"


@dataclass
class Aim:
    """What a request is after."""

    kind: str
    goal: str
    topic: str = ""
    place: str = ""
    needs: list[str] = field(default_factory=list)            # must be covered
    nice: list[str] = field(default_factory=list)             # helps, and may fail
    makes: str = ""                                           # what is to be made from it, in your words
    limits: str = ""
    parts: list[str] = field(default_factory=list)            # requests that stand on their own
    amount: float = 0.0                                       # what it may cost

    @property
    def open_to_web(self) -> bool:
        """Whether the subject may be sent to a search engine.

        Returns:
            bool: False when it sounds like yours.
        """
        return bool(self.topic) and not PRIVATE.search(self.topic)


#: kind -> (phrases with t the subject and m what to make, what it needs, what helps)
KINDS: dict[str, tuple[tuple, tuple, tuple]] = {
    "deliver": ((rf"(?:research|look into|investigate|read up on|study|collect (?:the )?(?:facts|information|material) (?:on|about)|find out (?:everything |more )?about|gather (?:facts|information) (?:on|about)|learn about)\s+(?P<t>.+?)\s*(?:,|;|\band\b|\bthen\b|\bto\b)+\s*(?P<m>{_MAKE}\s.*\b{_THING}\b.*)",
                 rf"{_MAKE}(?: me)? (?P<m2>(?:an? |the |some )?(?:[\w-]+ ){{0,4}}?{_THING}) (?:about|on) (?P<t2>.+?),? (?:using|with|from|based on) (?:everything|all|facts|real facts|the web|web sources|my (?:notes|papers|documents))\b.*"),
                ("overview",), ("web", "documents", "papers", "known")),
    "trip": ((r"(?:help me )?(?:plan|organi[sz]e|work out|prepare) (?:a |my |our |the )?(?:[\w-]+ ){0,3}?(?:trip|holiday|vacation|visit|getaway) to (?P<t>[\w .'-]+?)(?P<r>(?:,| and| but| with| under| within| for| in| from| on| next| this)\b.*\b(?:afford|budget|can i|check|fits?|free|calendar|weather|deadline|thesis|exam|money|under \d|within \d).*)",
              r"(?:can|could|should) i (?:really )?(?:go|travel|fly) to (?P<t2>[\w .'-]+?)(?P<r2>(?: in| and| next| this| without| while| before| on| for)\b.*)"),
             ("place", "money", "time"), ("weather", "load", "goals", "known")),
    "decide": ((r"(?:help me (?:to )?(?:decide|choose|think)|think (?:it )?through|work out|weigh up|help me weigh)(?: (?:whether|if|between|about whether))(?: (?:i|we) should| to)? (?P<t>.+)", r"what speaks for and against (?P<t2>.+)"),
               ("risks", "track"), ("money", "load", "goals", "web", "known")),
    "start": ((rf"(?:i(?:'d like| would like| want)(?: to)?|help me(?: to)?|i(?:'m| am) (?:going|planning) to|how (?:do|can|could) i) (?:start|launch|open|set up|build up|found) (?P<t>(?:an? |my |my own )?(?:[\w-]+ ){{0,5}}?{_BUSINESS}\b.*)",),
              ("ideas", "risks"), ("web", "money", "time", "load", "names")),
    "prepare": ((r"(?:help me (?:to )?(?:prepare|get ready)|prepare me|get me ready|make me ready) for (?P<t>.+)",),
                ("web", "time"), ("known", "documents", "load", "mail", "body")),
    "about": ((r"(?:tell me|find(?: out)?|show me|give me|collect|get me|i want to know) everything (?:(?:you|there is|we) (?:can|know|have|to know) )?(?:to know )?(?:about|on|of) (?P<t>.+)", r"what do we (?:all )?know about (?P<t2>.+)"),
              ("overview",), ("known", "documents", "web", "papers", "news", "opinions")),
}
_KINDS = {k: tuple(re.compile(p, re.I) for p in v[0]) for k, v in KINDS.items()}
#: You ask for the team by name.
_CALL = re.compile(r"(?:(?:hecate|team|everyone|all hands)\s*[:,]\s*|use (?:all|everything|everyone|every module|all (?:the |your )?(?:modules|gods))(?: you (?:have|know))? (?:to|for|on)\s+|(?:let |get |have )?(?:everyone|the (?:whole )?team|all (?:the |your )?(?:modules|gods)|the (?:modules|gods))(?: should)?(?: to)?(?: please)? (?:work|working)(?: together)? (?:on|to)\s+|(?:work together|put your heads together|team up)(?: (?:on|to|and|about|over))?\s+)(?P<g>\S+(?:\s+\S+){1,}.*)", re.I | re.S)
_NOT_THIS = re.compile(r"^(?:it|this|that|them|something|anything|everything|what|which)\b", re.I)
_SMALL = re.compile(r"\b(?:movies?|films?|songs?|games?|dress(?:es)?|outfits?|shirts?|colou?rs?|restaurants?|dish(?:es)?|recipes?|names?|gifts?|presents?|book to read|wear|eat|cook|watch|play)\b", re.I)
_LEAD = re.compile(r"^(?:(?:hey |ok |okay )?hestia[, ]+)?(?:please |kindly )?(?:(?:can|could|would|will) you (?:please )?)?", re.I)
#: The words of a request that points back to the one before it.
BACK = re.compile(r"\b(?:it|that|this|them|those|these|the results?|the answers?|both|all of (?:it|that|them))\b", re.I)


def clean(text: str) -> str:
    """A request without greeting and closing marks.

    Args:
        text (str): The request.

    Returns:
        str: The rest.
    """
    return _LEAD.sub("", " ".join((text or "").split()), count=1).strip().rstrip("?.! ")


def split(text: str) -> list[str]:
    """Three or more requests in one sentence.

    Args:
        text (str): Such as "check the weather, read my agenda and tell me what to pack".

    Returns:
        list[str]: The requests; empty when it isn't so.
    """
    t = clean(text)
    if len(t) > 600:
        return []
    rows = [p.strip(" ,;.") for p in re.split(r"\s*(?:;|,\s*(?:and\s+)?(?:then\s+|also\s+|after that\s+)?|\band then\b|\bthen\b|\band also\b|\band\b(?=\s+(?:" + _VERBY_STARTS.pattern[2:-1] + r")\w*\s))\s*", t, flags=re.I) if p and p.strip(" ,;.")]
    if len(rows) < 3 or len(rows) > 7 or any(len(r.split()) < 2 for r in rows):
        return []
    return rows if all(_VERBY_STARTS.match(r) or re.match(r"(?:is|are|do|does|can|will|turn|make|open|book|log|call|draw|plan|how|compare|translate|summar|email|text|put|take|note|warn|wake|clean|sort|draft|explain|quiz|switch|close|pause|give)\b", r, re.I) for r in rows) else []


def _tidy(topic: str) -> str:
    """A subject without what surrounds it.

    Args:
        topic (str): As found.

    Returns:
        str: The subject.
    """
    t = re.sub(r"\s+", " ", topic).strip(" ,;.?!\"'")
    t = re.sub(r"\s*(?:,|\band\b)?\s*(?:tell me (?:what|if)|let me know|give me (?:the|an) answer).*$", "", t, flags=re.I)
    return re.sub(r"^(?:the (?:topic|subject) (?:of )?|about |on |my (?:own )?|our )", "", t, flags=re.I)[:160]


def find(text: str) -> tuple[str, re.Match] | None:
    """The kind of joint outcome that a request names.

    Args:
        text (str): The request, cleaned.

    Returns:
        tuple[str, re.Match] | None: The kind and the match.
    """
    for kind, rxs in _KINDS.items():
        for rx in rxs:
            m = rx.fullmatch(text)
            if m is None:
                continue
            d = m.groupdict()
            topic = d.get("t") or d.get("t2") or ""
            if kind == "prepare" and re.fullmatch(r"(?:the |my )?(?:day|night|bed|today|tomorrow|work|school|week|morning)", topic.strip(), re.I):
                continue                                                    # that is the morning briefing
            if _NOT_THIS.match(topic.strip()) and kind != "decide" or kind in ("decide", "prepare") and _SMALL.search(topic) and len(topic.split()) < 9:
                continue
            return kind, m
    return None


def named(text: str) -> str:
    """The goal, when you ask for the whole team.

    Args:
        text (str): The request.

    Returns:
        str: The goal, or empty.
    """
    m = _CALL.fullmatch(clean(text))
    return m["g"].strip() if m else ""


def understand(text: str) -> Aim:
    """Work out what a request is after.

    Args:
        text (str): The request.

    Returns:
        Aim: The outcome with everything it needs.
    """
    from core.platform import constraints
    goal = named(text) or clean(text)
    if named(text) and (ask := re.fullmatch(r"(?:should|shall) (?:i|we) (.+)", goal, re.I)):
        goal = f"help me decide whether to {ask[1]}"
    found, hit, parts = constraints(goal), find(goal), split(goal)
    limits, amount = found["text"], float(found["budget"] or 0)
    if hit:
        kind, m = hit
        d = m.groupdict()
        topic, make = _tidy(d.get("t") or d.get("t2") or ""), (d.get("m") or "").strip()
        if not make and d.get("m2"):
            make = f"make {d['m2']}"
        needs, nice = list(KINDS[kind][1]), list(KINDS[kind][2])
        extra = [s for s in called_for(goal if kind != "deliver" else topic) if s not in needs and s not in ("file", "drawing", "voice")]
        needs += [s for s in extra if s in nice or kind in ("trip", "prepare", "decide", "start")][:3]      # what you name yourself is no longer just nice to have
        place = topic if kind == "trip" else ""
        return Aim(kind, goal, topic, place, needs, [s for s in nice if s not in needs], make, limits, amount=amount)
    if parts:
        return Aim("several", goal, limits=limits, parts=parts)
    needs = [s for s in called_for(goal) if s != "file"]
    return Aim("open", goal, _tidy(goal), "", needs[:7], [], "", limits, amount=amount)


def menu() -> str:
    """The strengths, for a language model that plans.

    Returns:
        str: One line each.
    """
    return "\n".join(f"- {s.id}: {s.what}" for s in STRENGTHS.values())
