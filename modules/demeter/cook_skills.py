"""
modules/demeter/cook_skills.py

Cooking with your hands full: "let's cook", "next", "repeat", "how much salt", "start the timer". The short phrases only count
while something is on the stove, so "next" goes on meaning the next song at other times.
"""
from __future__ import annotations

import re
from typing import Any

from core import foods
from core.skills import Skills, confirm, listed, plural
from core.timers import say_duration
from modules.demeter import recipes
from modules.demeter.cook import live
from modules.demeter.recipe_skills import _FOR, people, refuse

SKILLS = Skills("demeter")
_TV = r"(?: (?:and show it )?on (?:the |my )?(?P<tv>tv|television|big screen))?"


def _cooking(m: dict) -> bool:
    """Whether a short phrase is about the dish on the stove.

    Args:
        m (dict): Unused.

    Returns:
        bool: True while cooking.
    """
    return live()


@SKILLS.add("demeter_cook_start", rf"(?:let's|let us|let me|i want to|i'd like to|help me|start|begin) (?:to )?(?:cook|cooking|make|making|prepare) (?:the |a |an |some )?(?P<w>.+?){_FOR}{_TV}", rf"cook (?:me )?(?:the |a |an |some )?(?P<w2>.+?){_FOR.replace('?P<n>', '?P<n2>')}{_TV.replace('?P<tv>', '?P<tv2>')}(?: with me)?",
            check=lambda m: not re.match(r"(?:something|anything|dinner|lunch|breakfast|food)\b", w := (m.get("w") or m.get("w2") or ""), re.I) and (bool(re.fullmatch(r"(?:number |no\.? ?|#)\d+", w, re.I)) or "w2" in m or recipes.best(w, recipes.basics()) is not None or foods.food(w) is not None))
def cook_start(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Begin a dish, step by step. A dish with something you're allergic to is refused.

    Say, for example: "let's cook dal tadka for 2".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``w`` the dish, ``n`` for how many, ``tv`` to follow along on the TV.

    Returns:
        tuple[str, dict]: Apollo's word and the ingredients.
    """
    r = de.find(m.get("w") or m.get("w2") or "")
    n = people(de, {"n": m.get("n") or m.get("n2")})
    a = de.apollo(r)
    refuse(de, r, a)
    old = de.stove.get()
    de.stove.start(r, n, bool(m.get("tv") or m.get("tv2")))
    words = de.stove.go(-1)
    soak = next((s for s in [*r["items"], *r["steps"]] if re.search(r"overnight|\bsoak\w* .*\bhours?", s, re.I)), "")
    no = recipes.against(r, de.prefs())
    out = [f"{r['title']} for {plural(round(n), 'person', 'people')}, about {recipes.minutes_of(r)} minutes." + (f" {old['name']} is put aside." if old and old["name"] != r["title"] else ""), de.health(a, short=True), f"It doesn't fit your way of eating, though: {no}." if no else "",
           f"This needs time beforehand: {soak}" if soak else "", words,
           "Open /kitchen on your phone or tablet to follow along there." if not (m.get("tv") or m.get("tv2")) else "" if de.devices is not None and de.screen(words, r["title"]) else "No TV is connected and on, so follow here or at /kitchen."]
    return "\n".join(x for x in out if x), {"title": r["title"], "serves": n, "steps": len(r["steps"])}


@SKILLS.add("demeter_cook_step", r"(?:ok(?:ay)?,? |alright,? |done,? )?(?P<next>next(?: step| one)?|go on|continue|carry on|what(?:'s| is) next|done(?: with that)?|i have everything|ready)(?: please)?", r"(?:go )?(?P<back>back|previous(?: step)?|last step again|one step back)", r"(?P<again>repeat(?: (?:that|the|this))?(?: step)?|say (?:that|it) again|again|what was that|which step (?:am i on|are we on)|where (?:am i|are we|were we)|current step)", r"(?:go to |jump to |read )?step (?:number )?(?P<k>\d+)", r"(?:show|read|what are)(?: me)? the (?P<ing>ingredients)(?: again)?", check=_cooking)
def cook_step(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """The next step, the one before, or this one again.

    Say, for example: "next step".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): Which.

    Returns:
        tuple[str, dict]: The next step, the one before, or this one again.
    """
    s = de.stove.need()
    if m.get("ing"):
        return listed([x["said"] for x in recipes.rows(s["recipe"], s["serves"])]) + ".", {"step": s["at"] + 1}
    to = int(m["k"]) - 1 if m.get("k") else s["at"] + (0 if m.get("again") else -1 if m.get("back") else 1)
    words = de.stove.go(to)
    return words, {"step": de.stove.need()["at"] + 1, "of": len(s["recipe"]["steps"])}


@SKILLS.add("demeter_cook_ask", r"how (?:much|many) (?P<w>.+?)(?: (?:do i need|do i add|goes in|shall i add|should i add|now|again|is it))?", check=lambda m: live() and foods.is_name(m["w"]))
def cook_ask(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """How much of an ingredient the dish on the stove takes.

    Say, for example: "how much salt do I need".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``w`` the ingredient.

    Returns:
        tuple[str, dict]: The amount.
    """
    return de.stove.ask(m.get("w") or text), {}


@SKILLS.add("demeter_cook_clock", r"start (?:the|a|this) timer", r"(?:start|set) (?:the |a )?kitchen timer(?: for (?P<t>.+?))?(?: for (?:the )?(?P<l>[a-z ]+))?", r"(?:how (?:long|much time)(?: is)?(?: left)?(?: on)?|check|show) (?:the |my )?(?P<show>kitchen timers?)", r"(?:stop|cancel) (?:the |my )?(?P<stop>kitchen timers?)", check=lambda m: live() or bool({"t", "show", "stop"} & set(m)))
def cook_timer(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """A timer for the open step, or any kitchen timer. Several can run at once.

    Say, for example: "set a kitchen timer for 10 minutes".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``t`` how long, ``l`` its name, ``show`` or ``stop``.

    Returns:
        tuple[str, dict]: What runs.

    Raises:
        ValueError: When no time is named.
    """
    if m.get("show"):
        rows = de.timers.list()
        return ("; ".join(f"{t.label}: {say_duration(t.left(de.timers.clock()))}" for t in rows) + "." if rows else "No kitchen timer is running."), {"timers": len(rows)}
    if m.get("stop"):
        rows = de.timers.list()
        for t in rows:
            de.timers.cancel(t)
        return f"{plural(len(rows), 'timer')} stopped." if rows else "No kitchen timer was running.", {}
    s = de.stove.get()
    step = s["recipe"]["steps"][s["at"]] if s and s["at"] >= 0 else ""
    got = recipes.times(m["t"]) if m.get("t") else recipes.times(step)
    if not got:
        raise ValueError("This step names no time. Say \"set a kitchen timer for 10 minutes\"")
    what = m.get("l") or (f"{s['name']}, step {s['at'] + 1}" if s and step and not m.get("t") else s["name"] if s else "kitchen")
    t = de.timers.start(got[0][1], what)
    return f"{say_duration(got[0][1])}, running now for {what}. I'll call you.", {"timer": t.id, "seconds": got[0][1]}


@SKILLS.add("demeter_cook_finish", r"(?:i'm|i am|we're|we are) (?:done|finished|through)(?: (?:with )?(?:the )?cooking)?", r"(?:finish|end) (?:the )?(?:cooking|dish)", r"(?:the )?(?:food|dish|dinner|lunch|breakfast) is (?:ready|done)", r"(?P<stop>(?:stop|cancel|quit) (?:the )?cooking)", check=_cooking)
def cook_finish(de: Any, text: str, m: dict) -> Any:
    """End the dish: what it took leaves the pantry, and Apollo can log your serving after a yes.

    Say, for example: "I'm done cooking".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``stop`` to end without eating; ``log`` and ``sure`` after your yes.

    Returns:
        Any: What changed, and the question about the log.
    """
    if m.get("log"):
        if not m.get("sure"):
            return "Nothing was logged.", {}
        got = de.actions.request("apollo_log_meal", {"food": m["log"], "kcal": int(float(m["kcal"])), "protein": int(float(m["protein"]))}, f"log {m['log']} with Apollo")
        return (got or {}).get("response") or (f"I passed {m['log']} on to Apollo." if got else f"Apollo couldn't log it. Say \"log a meal: {m['log']}, {m['kcal']} kcal\"."), {"logged": bool(got)}
    s = de.stove.need()
    r, n = s["recipe"], s["serves"]
    de.stove.clear()
    for t in de.timers.list():
        if t.label.startswith(r["title"]):                        # the dish is off the stove, so nothing has to ring for it
            de.timers.cancel(t)
    if m.get("stop") or re.search(r"\b(?:stop|cancel|quit)\b", text, re.I):
        return f"{r['title']} is put away. The pantry stays as it was.", {}
    gone = de.take(r, n)
    a = de.apollo(r)
    de.store.add("cooked", r["title"], day=de.today().isoformat(), serves=n)
    say = f"Enjoy your {r['title'].lower()}." + (f" That used up the {listed(gone)}." if gone else "") + " Put leftovers in the fridge within two hours."
    if a and a["serving"]["kcal"] >= 20:
        k, p = round(a["serving"]["kcal"]), round(a["serving"]["protein"])
        return confirm("demeter_cook_finish", {"log": r["title"], "kcal": k, "protein": p}, f"{say} Shall Apollo log one serving, about {k} kcal and {p} g protein?", f"log a serving of {r['title']}")
    return say, {"used_up": gone}
