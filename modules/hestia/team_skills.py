"""
modules/hestia/team_skills.py

Words for Hecate as the head of the team (``modules/hecate/conductor.py``) and for lessons (``modules/hecate/lesson.py``). What a single
module can do alone stays with it: these phrases step aside when another ability knows the whole request.
"""
from __future__ import annotations

import importlib
import logging
import re
from typing import Any

from core.skills import Skills, listed, load, plural
from modules.hecate import aims, lesson
from modules.hecate.strengths import STRENGTHS

logger = logging.getLogger(__name__)
SKILLS = Skills("hestia")
_ALONE = ("demeter", "mnemosyne", "athena", "iris", "hermes", "chronos", "hephaestus", "prometheus", "pluto", "apollo", "artemis", "dionysus", "ares", "metis", "orpheus", "oracle", "tethys", "aeolus", "charon", "soteria")
_KIND = {"trip": "trip", "trips": "trip", "travel": "trip", "decision": "decide", "decisions": "decide", "lesson": "teach", "lessons": "teach", "teaching": "teach", "business": "start", "start-up": "start", "preparation": "prepare", "research": "deliver"}


def _alone(text: str) -> bool:
    """Whether one module knows a whole request.

    Args:
        text (str): The request.

    Returns:
        bool: True if so.
    """
    for area in _ALONE:
        s = load(area)
        if s and s.match(text):
            return True
    for area in ("tethys", "charon", "aeolus"):
        try:
            if importlib.import_module(f"modules.{area}.route").classify(text):
                return True
        except Exception:
            logger.debug("%s couldn't be asked", area, exc_info=True)
    return False


def _asks(text: str) -> bool:
    """Whether a sentence is a request of its own, not an answer to a lesson's question.

    Args:
        text (str): The request.

    Returns:
        bool: True if so.
    """
    from core import urgent
    from core import known_examples
    from core.known_routes import asks_for_action
    from core.slot_extract import extract_slots
    known = known_examples.current.find(text) if known_examples.current is not None else None
    return bool(urgent.emergency(text) or extract_slots(text) or asks_for_action(text) or known and known[0] not in ("chat", "team_lesson"))


def _joint(m: dict) -> bool:
    """Whether a request is one for the team.

    Args:
        m (dict): ``all``, the request.

    Returns:
        bool: True if so.
    """
    t = aims.clean(m.get("all") or "")
    if aims.named(t):
        return True
    hit = aims.find(t)
    if hit:                                                                  # two outcomes at once, or none that a single module covers
        return hit[0] in ("deliver", "trip") or not _alone(t)
    return bool(aims.split(t)) and (bool(re.search(r"\bthen\b", t, re.I)) or not _alone(t))


def _lead(core: Any) -> Any:
    """Hecate.

    Args:
        core (Any): Hestia's core module.

    Returns:
        Any: Her conductor.

    Raises:
        ValueError: When she isn't there.
    """
    c = getattr(core, "team_lead", None)
    if c is None:
        raise ValueError("The team isn't running (team.enabled in the config). It starts with Hestia itself")
    return c


def _class(core: Any) -> Any:
    """The teacher.

    Args:
        core (Any): Hestia's core module.

    Returns:
        Any: The teacher.

    Raises:
        ValueError: When there is none.
    """
    _lead(core)
    return core.teacher


def _strength(words: str) -> str:
    """The strength that some words mean.

    Args:
        words (str): Such as "the weather" or "what people say".

    Returns:
        str: Its name, or empty.
    """
    w = words.lower().strip()
    names = {"finances": "money", "finance": "money", "budget": "money", "health": "body", "sleep": "body", "calendar": "time", "agenda": "time", "schedule": "time", "reviews": "opinions", "notes": "known", "my notes": "known", "papers": "papers", "research": "papers", "picture": "drawing", "diagram": "drawing", "map": "drawing", "narration": "voice", "audio": "voice", "sound": "voice", "web": "web", "internet": "web", "documents": "documents", "risks": "risks", "goals": "goals", "mail": "mail", "workload": "load", "deadlines": "load"}
    bare = re.sub(r"^(?:the|my|any|a|an)\s+", "", w)
    return bare if bare in STRENGTHS else names.get(bare, next((s.id for s in STRENGTHS.values() if s.title.lower() == bare), ""))


@SKILLS.add("team_run", r"(?P<all>.{8,})", check=_joint)
def team_run(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Have several modules work on one goal: planned, side by side, checked and put together.

    Say, for example: "research solid state batteries and make a presentation about it".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused; the whole request is the goal.

    Returns:
        tuple[str, dict]: The joint answer, or that they are at work.
    """
    c = _lead(core)
    run = c.start(text, wait=float(c.cfg.get("wait", 50)))
    if run.state == "working":
        busy = [t.module.capitalize() for t in run.tasks if t.state == "working" and t.module]
        return f"The team is on it: {plural(len(run.tasks), 'task')}, {len(run.good())} done" + (f", {listed(list(dict.fromkeys(busy)))} at work" if busy else "") + ". I'll tell you when it is finished; /team shows it live.", {"state": "working"}
    return run.answer, {"state": run.state, "run": run.number, "kind": run.aim.kind, "modules": list(dict.fromkeys(t.module for t in run.good())), "files": [f for t in run.good() for f in t.files], "plan_id": run.plan}


@SKILLS.add("team_report", r"(?:show|tell)(?: me)? (?:how|what) the team (?:worked|did|has done)(?: (?:on )?(?:that|it))?", r"who (?:worked|helped|was involved)(?: (?:on|with) (?:that|it|this))?", r"how is the team (?:doing|getting on)", r"team (?:report|status)", r"what is the team (?:doing|working on)")
def team_report(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Who did what for the last goal, how useful it was and who stepped in.

    Say, for example: "show how the team worked".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: Who did what for the last goal, how useful it was and who stepped in.
    """
    c = _lead(core)
    out = c.report()
    return out + ("\nStill working." if c.last.state == "working" else ""), {"state": c.last.state}


@SKILLS.add("team_stop", r"(?:stop|halt|call off) the team(?:'s work)?")
def team_stop(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Leave the goal that the team works on.

    Say, for example: "stop the team".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: Whether there was one.
    """
    on = _lead(core).stop()
    return ("I stopped the team. What is being looked up this second still finishes, but nothing more begins." if on else "The team isn't working on anything."), {"stopped": on}


@SKILLS.add("team_rate", r"(?:that|the team'?s? (?:answer|work|result)|the last team (?:answer|result)) (?:was|is|were) (?:really |very |quite |not )?(?P<w>helpful|useful|useless|helpless|good work|bad work|great work|poor work|not (?:helpful|useful))", check=lambda m: lesson.teacher is not None and lesson.teacher.c.last is not None and lesson.teacher.c.last.state == "done")
def team_rate(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Say whether the team's last answer helped, so that Hecate asks the right ones next time.

    Say, for example: "that was really helpful".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``w``.

    Returns:
        tuple[str, dict]: What she takes from it.
    """
    good = not re.search(r"\bnot\b|useless|helpless|bad|poor|wrong", text, re.I)
    run = _lead(core).rate(good)
    who = listed(list(dict.fromkeys(t.module.capitalize() for t in run.good()))) or "nobody"
    return (f"Good. {who} will be asked first for such things." if good else f"Noted. I trust {who} a little less there, and I'll plan it anew next time. Tell me what to change: \"always include the weather for trips\", or \"leave out the news for decisions\"."), {"good": good}


@SKILLS.add("team_wish", r"(?:always|from now on|next time)[, ]+(?:please )?(?P<on>include|check|add|ask about|look at) (?P<s>[\w ]{3,24}?)(?: (?:for|when it is about|when planning|in) (?:a |an |my |every )?(?P<k>[\w-]+))?", r"(?:(?:always|from now on|next time)[, ]+)?(?:please )?(?P<off>leave out|skip|don'?t (?:include|check|ask about)) (?P<s2>[\w ]{3,24}?) (?:for|when it is about|when planning|in) (?:a |an |my |every )?(?P<k2>[\w-]+)",
            check=lambda m: bool(_strength(m.get("s") or m.get("s2") or "")) and (not (m.get("k") or m.get("k2")) or (m.get("k") or m.get("k2") or "").lower() in _KIND))
def team_wish(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Say what the team should always look at, or leave out, for a kind of goal.

    Say, for example: "always include the weather for trips".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``s`` what, ``k`` the kind of goal, ``off`` to leave it out.

    Returns:
        tuple[str, dict]: What was noted.

    Raises:
        ValueError: When the words name nothing that the team can look at.
    """
    s, k = _strength(m.get("s") or m.get("s2") or ""), (m.get("k") or m.get("k2") or "").lower()
    if not s:
        raise ValueError("I can include or leave out: " + ", ".join(x.title.lower() for x in STRENGTHS.values() if x.id not in ("course", "again", "marking", "file", "sums")))
    kind = _KIND.get(k, "*")
    _lead(core).know.wish(kind, s, not m.get("off"))
    return f"Noted: {STRENGTHS[s].title.lower()} {'stays out' if m.get('off') else 'is always looked at'}" + (f" for {k}" if k else "") + ".", {"strength": s, "kind": kind, "on": not m.get("off")}


@SKILLS.add("team_who", r"(?:who|which module) (?:is|are) (?:good at|in charge of|responsible for) what", r"(?:show me )?(?:the team|your team)", r"what (?:have you|has hecate) learn(?:ed|t) (?:about|from) (?:the team|your team|working together)")
def team_who(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Who is good at what, and what Hecate learned about it.

    Say, for example: "who is good at what".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The list.
    """
    c = _lead(core)
    seen = {r["intent"]: r for r in c.know.report()}
    out = []
    for s in STRENGTHS.values():
        who = []
        for w in c.know.order(s):
            r = seen.get(w.intent)
            who.append(w.module.capitalize() + (f" ({r['trust']:.0%} useful, {r['seconds']:.0f} s)" if r and r["uses"] > 1 else "") + ("" if c.there(w.module) else " (not running)"))
        out.append(f"- {s.title}: {', then '.join({w.split(' (')[0]: w for w in reversed(who)}[n] for n in dict.fromkeys(w.split(' (')[0] for w in who))}")
    return "Who I ask for what, and in which order:\n" + "\n".join(out), {"strengths": len(out)}


# -- lessons ---------------------------------------------------------------------------------------------------------------------
_LEVEL = r"(?:,? (?:as|for|like i(?:'m| am)) (?P<lv>(?:an? )?(?:absolute |complete )?(?:beginner|child|kid|\w+[- ]year[- ]old|expert|professional|engineer|advanced learner|student|class \d+|school student)))?"


@SKILLS.add("team_teach", r"(?:teach me|give me a (?:lesson|course) (?:on|in|about)|i (?:want|would like|'d like) to (?:learn|understand)|help me (?:learn|understand)|be my (?:teacher|tutor) (?:for|in))(?: (?:about|all about|everything about))? (?P<t>.+?)" + _LEVEL,
            check=lambda m: not re.match(r"(?:something|anything|a (?:trick|word|joke|phrase|song|game|recipe|new)|how to (?:cook|make|play|say|bake|dance)|this|that|it|what|why|my)\b", m.get("t") or "", re.I) and not _alone(f"teach me {m.get('t') or ''}"))
def team_teach(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """A lesson by the whole team, step by step, that adapts to your answers.

    Say, for example: "teach me thermodynamics".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``t`` the subject, ``lv`` for whom.

    Returns:
        tuple[str, dict]: The first step with a question.

    Raises:
        ValueError: Without a subject.
    """
    topic = (m.get("t") or "").strip()
    if not topic:
        raise ValueError("Teach you what? For example \"teach me thermodynamics\"")
    from core import creative
    creative.decent(topic)
    run = _class(core).teach(topic, m.get("lv") or "", wait=float(_lead(core).cfg.get("wait", 50)) + 10)
    if run.state == "working":
        return f"The team is preparing your lesson on {topic}: {listed([t.module.capitalize() for t in run.tasks if t.state in ('working', 'done')])}. I'll begin as soon as it is ready.", {"state": "working"}
    return run.answer, {"state": run.state, "run": run.number, "lesson": run.extra.get("lesson"), "files": [f for t in run.good() for f in t.files]}


@SKILLS.add("team_lesson", r"(?:my |the )?answer(?: is|:)?\s*(?P<a>.+)", r"(?:it'?s |it is |i(?:'d| would)? say |i think (?:it'?s |it is )?|option |letter )?(?P<l>[a-e])(?: i think)?", r"(?P<n>next|go on|continue)(?: (?:part|step|please|with the (?:lesson|next (?:part|step))|the lesson))?", r"(?:please )?explain (?:it|that|this)(?: (?:again|once more))?(?P<x>(?: (?:again|differently|more simply|simpler|in (?:another|a different) way|step by step|with (?:an|another) example|as a story))*)", r"(?P<x2>i (?:don'?t|do not|didn'?t) (?:understand|get) (?:it|this|that))",
            r"(?P<r>read (?:it|this|this (?:part|step)|the (?:part|step)|that)(?: (?:out|aloud|to me))*)", r"(?P<w>(?!(?:what|who|where|when|why|how|which|is|are|do|does|did|can|could|will|would|should|hestia|hey|show|tell|remind|set|add|open|play|turn|make|teach|stop|start|yes|no)\b)[^?]{6,300})",
            check=lambda m: lesson.warm() and not (m.get("n") and _alone("next step")) and (not m.get("w") or lesson.fits(m["w"]) and not _alone(m["w"]) and not _asks(m["w"])))
def team_lesson(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Within a lesson: an answer, the next step, another explanation, or have it read aloud.

    Say, for example: "my answer is b".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``a``, ``l`` or ``w`` an answer, ``n`` next, ``x`` another way, ``r`` aloud.

    Returns:
        tuple[str, dict]: What comes next.
    """
    t = _class(core)
    if m.get("r"):
        return t.aloud()
    if m.get("n"):
        return t.next()
    if m.get("a") or m.get("l") or m.get("w"):
        return t.answer(m.get("l") or m.get("a") or m["w"])
    return t.again((m.get("x") or "").replace("again", "").strip())


@SKILLS.add("team_lessons", r"(?:show |list )?(?:my|the) lessons", r"how (?:are my lessons|is my lesson) going", r"(?P<go>continue|resume|go on with|take up) (?:my|the) (?:last )?lesson", r"(?P<stop>stop|end|pause) (?:my|the) lesson")
def team_lessons(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your lessons and how firm their ideas are; go on with one, or stop it.

    Say, for example: "show my lessons".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``go`` or ``stop``.

    Returns:
        tuple[str, dict]: The list or the step.
    """
    t = _class(core)
    if m.get("stop"):
        return t.stop(), {}
    return t.go_on() if m.get("go") else t.progress()
