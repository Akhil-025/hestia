"""
modules/metis/muse_skills.py

Metis as the mind behind the works: ideas by real techniques instead of a plain list, concepts, characters, series, scripts and
storyboards that Orpheus can film, and names, hooks and slogans. Finished scripts are kept and can be filmed or exported.
"""
from __future__ import annotations

import json
import random
import re
from typing import Any

from core import creative
from core.book import book
from core.local_files import new
from core.skills import Skills, listed, plural

SKILLS = Skills("metis")
_RND = random.SystemRandom()
TECHNIQUES = {
    "opposite": "turn the usual assumption about it into its opposite and make that work", "far world": "borrow how a completely different field (a beehive, an airport, a theatre, a monastery) solves the same problem", "take away": "remove the part everybody thinks is essential, and find what replaces it",
    "extreme user": "design it for the most extreme person: a child of five, an astronaut, somebody who has ten seconds", "smallest": "make it work with no money, no electricity and one hour", "future back": "imagine it is loved in twenty years and tell what the first step was", "mash": "join it with something it has never been joined with", "worst idea": "begin with the worst possible idea and keep the one good thing in it",
}
BLOCKS = ("Write the last sentence first, then ask what had to happen before it.", "Give the main figure the one job they are worst at.", "Work for eight minutes with a clock, badly on purpose. Then keep one line.", "Tell it from the view of an object in the room.", "Take the most boring word out of every sentence and see what is left.", "Swap the weather, the age of the hero and the place. One of the three was the problem.", "Ask \"what would nobody dare to do here?\" and do a tenth of it.", "Explain it aloud to somebody who isn't there. Write down what you said, not what you meant.",
          "Set a silly limit: no letter e, one room, three colours, ninety words.", "Steal the structure of something you love, and none of its content.", "Make two of it: the version for your mother and the version for your rival.", "Stop in the middle of a sentence tonight. Tomorrow begins by itself.")


def _kept(kind: str, name: str = "") -> Any:
    """A saved script, concept or series.

    Args:
        kind (str): Which kind it is.
        name (str): Its name; the newest when empty. Defaults to ``''``.

    Returns:
        Any: Its record, or None.
    """
    b = book("metis")
    rows = b.all(kind)
    return b.one(kind, name) if name else rows[-1] if rows else None


def script_for_film(params: dict) -> Any:
    """A script in the form that Orpheus films, for other modules through the Query Port.

    Args:
        params (dict): ``name``; the newest when empty.

    Returns:
        Any: ``title``, ``music``, ``cast``, ``scenes``, ``lang`` and ``wish``; None when there is none.
    """
    s = _kept("script", str(params.get("name") or ""))
    return {"title": s["name"], **{k: s.get(k) for k in ("music", "cast", "scenes", "lang", "wish", "by")}} if s else None


@SKILLS.add("metis_ideas", r"(?:give me|find|think of|come up with|i need|suggest) (?:me )?(?:(?P<n>\d{1,2}|some|a few|ten|five) )?(?:(?:new|good|fresh|wild|crazy|creative|original|unusual|bold) )*ideas (?:for|about|on|to) (?P<t>.+)", r"(?:be creative|think wildly|think outside the box) about (?P<t2>.+)",
            check=lambda m: not re.search(r"\b(?:gifts?|presents?|dates?|dinner|lunch|breakfast|party|recipe)\b", m.get("t") or "", re.I))
def ideas(met: Any, text: str, m: dict) -> tuple[str, dict]:
    """Ideas, each found by another thinking technique, with the first step and the catch.

    Say, for example: "give me 5 ideas for a college tech fest".

    Args:
        met (Any): Metis.
        text (str): The request.
        m (dict): ``t`` what for, ``n`` how many.

    Returns:
        tuple[str, dict]: The text to say, and the data behind it.
    """
    topic = m.get("t") or m.get("t2") or ""
    n = max(3, min(10, {"five": 5, "ten": 10}.get((m.get("n") or "").lower()) or (int(m["n"]) if (m.get("n") or "").isdigit() else 5)))
    how = _RND.sample(list(TECHNIQUES), min(n, len(TECHNIQUES)))
    d, by = creative.write_json(f"Task: ideas for {topic}. Give {n} ideas that differ from each other in kind, not only in detail. Nothing that a hundred others would say first.\nUse these ways of thinking, one for each idea, in this order: " + "; ".join(f"{k}: {TECHNIQUES[k]}" for k in how)
                                + '\nForm: {"ideas": [{"name": "...", "idea": "two plain sentences", "first_step": "something to do today", "catch": "what could go wrong"}], "best": 1, "why": "one sentence"}', lambda x: len(x["ideas"]) >= 3 and all(i["idea"] for i in x["ideas"]))
    rows = d["ideas"][:n]
    out = [f"{i}. {r.get('name') or 'Idea'} ({how[(i - 1) % len(how)]}): {r['idea']}\n   Today: {r.get('first_step') or '-'} Catch: {r.get('catch') or '-'}" for i, r in enumerate(rows, 1)]
    best = d.get("best")
    return "\n".join(out) + (f"\nI would begin with number {best}: {d.get('why') or ''}" if isinstance(best, int) and 1 <= best <= len(rows) else "") + f"\nWritten by {by}.", {"ideas": [r.get("name") for r in rows], "by": by}


@SKILLS.add("metis_combine", r"(?:combine|mash up|cross|fuse) (?P<a>.+?) (?:and|with|&) (?P<b>.+?)(?: into (?P<c>.+))?", check=lambda m: not re.search(r"\.\w{2,4}\b|\b(?:these|those|files?|folders?|cells?|sheets?|pdfs?|columns?|rows?|notes?|calendars?|lists?|images?|photos?|videos?)\b", f"{m.get('a')} {m.get('b')}", re.I))
def combine(met: Any, text: str, m: dict) -> tuple[str, dict]:
    """Join two things that have nothing to do with each other.

    Say, for example: "combine a chess board and a coffee table".

    Args:
        met (Any): Metis.
        text (str): The request.
        m (dict): ``a``, ``b``, and ``c`` what it should become.

    Returns:
        tuple[str, dict]: Three crossings.
    """
    out, by = creative.write(f"Cross {m['a']} with {m['b']}{' into ' + m['c'] if m.get('c') else ''}. Three results that take something essential from each, not only the looks. For each: a name, two sentences, and the moment somebody would say \"oh!\". Plain text, no headings.")
    return f"{out}\n({by})", {"by": by}


@SKILLS.add("metis_unblock", r"i(?:'m| am) (?:creatively )?(?:stuck|blocked)(?: with| on)?(?: (?P<w>my .+|the .+|this .+))?", r"(?:i have |help with )?(?:writer'?s|creative|artist'?s) block", r"(?:give me a )?creative (?:push|nudge|kick)", check=lambda m: not re.search(r"traffic|lift|elevator|train|road|jam|bed|error|bug|code", m.get("w") or "", re.I))
def unblock(met: Any, text: str, m: dict) -> tuple[str, dict]:
    """Three pushes out of a block; no model and no internet needed.

    Say, for example: "i am creatively stuck".

    Args:
        met (Any): Metis.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The pushes.
    """
    got = _RND.sample(BLOCKS, 3)
    return "Try one, not all:\n" + "\n".join(f"- {x}" for x in got) + "\nTell me what you are working on and I give ideas for it: \"give me ideas for …\".", {"pushes": got}


@SKILLS.add("metis_concept", r"(?:develop|write|make|work out|create)(?: me)? (?:an? |the )?(?:(?P<a>[\w -]{0,30}?) )?(?:concept|pitch|treatment|logline)(?: (?:for|about|of) (?P<t>.+))", check=lambda m: not re.search(r"sales|investor|elevator|business", m.get("a") or "", re.I))
def concept(met: Any, text: str, m: dict) -> tuple[str, dict]:
    """Turn a thought into a concept: the line that sells it, the question under it, figures, look, sound and ending.

    Say, for example: "develop a concept for a film about a sleepless city".

    Args:
        met (Any): Metis.
        text (str): The request.
        m (dict): ``t`` the thought.

    Returns:
        tuple[str, dict]: The text to say, and the data behind it.
    """
    d, by = creative.write_json(f"Develop a concept for: {m['t']} ({m.get('a') or 'any form'}).\n" 'Form: {"title": "...", "logline": "one sentence with who, wants what, and what stands in the way", "question": "the question under the story", "world": "...", "figures": ["name: want, fear, contradiction"], "look": "...", "sound": "...", "turn": "...", "ending": "...", "unlike": "what makes it unlike others"}', lambda x: bool(x["title"] and x["logline"]))
    book("metis").add("concept", str(d["title"]), **{k: v for k, v in d.items() if k != "title"}, wish=m["t"])
    lines = [f"{k.capitalize()}: {listed([str(x) for x in v]) if isinstance(v, list) else v}" for k, v in d.items() if v and k != "title"]
    return f"{d['title']}\n" + "\n".join(lines) + f"\nWritten by {by}. \"Write a screenplay about {d['title']}\" goes on from here.", {"title": d["title"], "by": by}


@SKILLS.add("metis_character", r"(?:create|invent|design|make up|develop)(?: me)? (?:an? |the )?(?P<a>(?:[\w-]+ ){0,5}?)(?:character|villain|hero|heroine|protagonist|antagonist)(?: (?:for|who|with|named|called|that) (?P<t>.+))?")
def character(met: Any, text: str, m: dict) -> tuple[str, dict]:
    """A figure with a contradiction, a way of speaking, a look for pictures and a voice for films.

    Say, for example: "create a villain who collects apologies".

    Args:
        met (Any): Metis.
        text (str): The request.
        m (dict): ``a`` and ``t`` describe it.

    Returns:
        tuple[str, dict]: The figure.
    """
    creative.decent(text)
    d, by = creative.write_json(f"Invent an original figure. Wish: {text}\n" 'Form: {"name": "...", "in_a_line": "...", "wants": "...", "needs": "...", "fears": "...", "contradiction": "...", "secret": "...", "habit": "...", "speaks": "how, with one sample line", "look": "for a painter: age, build, hair, clothes, one odd thing", "voice": "for an actor"}', lambda x: bool(x["name"] and x["look"]))
    book("metis").put("figure", str(d["name"]), **{k: v for k, v in d.items() if k != "name"})
    return f"{d['name']}\n" + "\n".join(f"- {k.replace('_', ' ')}: {v}" for k, v in d.items() if k != "name" and v) + f"\nKept; name {d['name']} in a screenplay and I use this. Written by {by}.", {"name": d["name"], "by": by}


@SKILLS.add("metis_screenplay", r"(?:write|draft|create)(?: me)? (?:an? |the )?(?P<a>(?:[\w-]+ ){0,5}?)(?:screenplay|film script|movie script|video script|youtube script|reel script|short film script|storyboard|shot list)(?: (?:about|for|on|of|from) (?P<t>.+))?", r"(?:show|open|export)(?: me)? (?P<show>my (?:last )?(?:screenplay|script|storyboard)s?)(?: (?P<name>.+))?")
def screenplay(met: Any, text: str, m: dict) -> tuple[str, dict]:
    """A script with scenes, spoken lines and what the camera sees; Orpheus can film it as it is.

    Say, for example: "write a screenplay about a clockmaker who sells time".

    Args:
        met (Any): Metis.
        text (str): The request.
        m (dict): ``t`` what about; ``show`` for the saved ones.

    Returns:
        tuple[str, dict]: The script and its file.

    Raises:
        ValueError: When there is nothing to write about, or to show.
    """
    if m.get("show"):
        if m["show"].endswith("s") and not m.get("name"):
            rows = book("metis").all("script")
            if not rows:
                raise ValueError("No script is saved yet. Say \"write a screenplay about …\"")
            return "\n".join(f"- {r['name']}: {plural(len(r['scenes']), 'scene')}" for r in rows[-15:]), {"scripts": [r["name"] for r in rows]}
        s = _kept("script", m.get("name") or "")
        if not s:
            raise ValueError("I have no such script. Say \"write a screenplay about …\"")
        return _shown(s), {"title": s["name"]}
    topic = m.get("t") or ""
    if not topic:
        raise ValueError("What should the script be about? Such as \"write a screenplay about a clockmaker who sells time\"")
    creative.decent(topic)
    b = book("metis")
    known = [f for f in b.all("figure") if re.search(rf"\b{re.escape(f['name'].split()[0])}\b", topic, re.I)]
    idea = next((c for c in reversed(b.all("concept")) if c["name"].lower() in topic.lower()), None)
    n = re.search(r"(\d{1,2}) ?(?:scenes|shots)", text, re.I)
    mins = re.search(r"(\d{1,2}) ?min", text, re.I)
    many = max(4, min(14, int(n[1]) if n else round(int(mins[1]) * 6.5) if mins else 8))
    lang = next((x for x in ("hindi", "marathi", "tamil", "telugu", "bengali", "gujarati", "kannada", "malayalam", "spanish", "french", "german", "japanese") if x in text.lower()), "english")
    quick = bool(re.search(r"youtube|reel|video script", text, re.I))
    d, by = creative.write_json(
        f"Write a script of {many} scenes. Wish: {topic}\nSpoken language: {lang}. Each scene is about 9 seconds, with at most 22 spoken words.\n" + ("It is for a video on the internet: the first line must catch within three seconds, then one thought for each scene, and a clear end.\n" if quick else "A beginning that makes curious, rising trouble, a turn, and an ending that surprises and still follows from what was seen. Subtext instead of explanations.\n")
        + (f"The concept: {json.dumps({k: idea[k] for k in ('logline', 'turn', 'ending', 'look') if idea.get(k)}, ensure_ascii=False)}\n" if idea else "") + ("".join(f"Figure: {json.dumps({k: f.get(k) for k in ('name', 'in_a_line', 'speaks', 'look', 'voice')}, ensure_ascii=False)}\n" for f in known))
        + "\"show\" is in English and describes one picture completely: place, light, figures and how they look, what they do. \"shot\" is the camera: wide, close, over the shoulder and so on. \"who\" is \"narrator\" or a name from the cast. Original figures only.\n"
        'Form: {"title": "...", "music": "...", "cast": {"Mira": {"look": "...", "voice": "old woman"}}, "scenes": [{"place": "INT. WORKSHOP - NIGHT", "shot": "...", "show": "...", "say": [{"who": "Mira", "words": "..."}]}]}\n'
        "\"voice\" is a few words such as: narrator, deep, girl, boy, old man, old woman, soft, hero, villain, robot, giant, ghost.", _good)
    b.add("script", str(d["title"])[:80], music=d.get("music") or "", cast=d.get("cast") or {}, scenes=d["scenes"], lang=lang, wish=topic, by=by)
    s = _kept("script")
    p = new("metis", f"{s['name']}.txt")
    p.write_text(_shown(s) + "\n", encoding="utf-8")
    return f"{_shown(s)}\n\nSaved: {p}. Written by {by}. Say \"turn my last script into a film\" and Orpheus films it.", {"title": s["name"], "scenes": len(s["scenes"]), "file": str(p), "by": by}


def _good(d: Any) -> bool:
    """Whether a script can be used.

    Args:
        d (Any): The model's answer.

    Returns:
        bool: True if so.
    """
    return bool(d["title"]) and len(d["scenes"]) >= 3 and all(isinstance(s["show"], str) and s["show"].strip() for s in d["scenes"])


def _shown(s: dict) -> str:
    """A script as people read it.

    Args:
        s (dict): Its record.

    Returns:
        str: The text.
    """
    out = [str(s["name"]).upper(), *(f"{k}: {v.get('look', '')}" for k, v in (s.get("cast") or {}).items() if isinstance(v, dict))]
    for i, c in enumerate(s["scenes"], 1):
        out += ["", f"{i}. {c.get('place') or ''}{' [' + str(c['shot']) + ']' if c.get('shot') else ''}".strip(), str(c["show"])]
        say = c.get("say") or []
        out += [f"    {str(r.get('who') or 'narrator').upper()}: {r.get('words') or ''}" if isinstance(r, dict) else f"    NARRATOR: {r}" for r in ([say] if isinstance(say, str) else say)]
    return "\n".join(out)


@SKILLS.add("metis_series", r"(?:plan|outline|develop)(?: me)? (?:an? |the )?(?P<a>(?:[\w-]+ ){0,4}?)(?:web ?series|tv series|series|saga|trilogy|podcast series|book series)(?: (?:with|of) (?P<n>\d{1,2}) (?:episodes|parts))?(?: (?:about|on|of|for) (?P<t>.+?))(?: (?:with|in) (?P<n2>\d{1,2}) (?:episodes|parts))?")
def series(met: Any, text: str, m: dict) -> tuple[str, dict]:
    """A series: what carries it over the whole length, and each episode with its own question and hook.

    Say, for example: "plan a web series about a haunted hostel with 6 episodes".

    Args:
        met (Any): Metis.
        text (str): The request.
        m (dict): ``t`` what about, ``n`` how many episodes.

    Returns:
        tuple[str, dict]: The plan.
    """
    n = max(3, min(12, int(m.get("n") or m.get("n2") or (3 if "trilogy" in text.lower() else 6))))
    d, by = creative.write_json(f"Plan an original series with {n} parts about {m['t']}.\n" 'Form: {"title": "...", "line": "what it is about, in one sentence", "arc": "what changes from the first to the last part", "episodes": [{"title": "...", "story": "two sentences", "hook": "the last moment, which makes one go on"}]}', lambda x: bool(x["title"]) and len(x["episodes"]) >= 3)
    book("metis").add("series", str(d["title"]), **{k: v for k, v in d.items() if k != "title"})
    return f"{d['title']}: {d.get('line') or ''}\nArc: {d.get('arc') or ''}\n" + "\n".join(f"{i}. {e['title']}: {e.get('story') or ''} Hook: {e.get('hook') or ''}" for i, e in enumerate(d["episodes"][:n], 1)) + f"\nWritten by {by}.", {"title": d["title"], "episodes": len(d["episodes"][:n]), "by": by}


@SKILLS.add("metis_slogans", r"(?:give me|write|find|suggest|come up with)(?: me)? (?:(?:\d{1,2}|some|a few|an?|the) )?(?:(?:good|catchy|short|funny|bold) )*(?P<k>slogans?|taglines?|hooks?|headlines?|brand names?|channel names?|captions?|titles?) (?:for|about) (?P<t>.+)")
def slogans(met: Any, text: str, m: dict) -> tuple[str, dict]:
    """Slogans, names, hooks, titles and captions in several manners, with a favourite.

    Say, for example: "give me slogans for a chai stall".

    Args:
        met (Any): Metis.
        text (str): The request.
        m (dict): ``k`` which, ``t`` what for.

    Returns:
        tuple[str, dict]: Eight of them.
    """
    d, by = creative.write_json(f"Eight {m['k']} for {m['t']}. Two each of: plain and exact, funny, poetic, daring. Short. No puns that hurt, nothing that belongs to an existing brand.\n" 'Form: {"lines": ["..."], "best": 1, "why": "one sentence"}', lambda x: len(x["lines"]) >= 4 and all(isinstance(r, str) for r in x["lines"]))
    rows, best = d["lines"][:8], d.get("best")
    return "\n".join(f"{i}. {r}" for i, r in enumerate(rows, 1)) + (f"\nMy favourite: {best}. {d.get('why') or ''}" if isinstance(best, int) and 1 <= best <= len(rows) else "") + (" Whether a name is free, look it up before you use it." if "name" in m["k"] else "") + f"\nWritten by {by}.", {"lines": rows, "by": by}

