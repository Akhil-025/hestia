"""
modules/mnemosyne/tutor_skills.py

Four weeks of evening lessons of about 20 minutes. A short test first, so that what you know is skipped; then one idea a day with
something to do, old questions coming back when you are about to forget them, a hint before the answer, and a look back every week.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Optional

from core.book import book
from core.evidence import words
from core.skills import Skills, listed, plural
from core.think import must, think

SKILLS = Skills("mnemosyne")
_STEPS = (2, 5, 11, 24)                                            # days until a question comes back, after each right answer in a row
_DAYS = 28


def _course(name: str = "") -> dict:
    """The course that is running.

    Args:
        name (str): Its skill; the latest when empty. Defaults to ``''``.

    Returns:
        dict: The record.

    Raises:
        ValueError: When there is none.
    """
    b = book("mnemosyne")
    r = b.one("course", name) if name else next((c for c in reversed(b.all("course")) if c["state"] in ("test", "on")), None)
    if r is None:
        raise ValueError("No evening course is running. Say \"start an evening course in CFD, project: flow over my car model\"")
    return r


def right(answer: str, model: str, question: str = "") -> Optional[bool]:
    """Whether an answer says what it should, judged by its words and figures.

    Args:
        answer (str): What you said.
        model (str): The right answer.
        question (str): The question; words of it prove nothing. Defaults to ``''``.

    Returns:
        Optional[bool]: True or False when it is clear, None when somebody should judge.
    """
    if re.fullmatch(r"\W*(?:i )?(?:don'?t know|no idea|not sure|pass|skip|\?)\W*", answer.strip(), re.I) or not answer.strip():
        return False
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", model.replace(",", ""))]
    if nums and len(model.split()) <= 6:
        said = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", answer.replace(",", ""))]
        return any(abs(a - n) <= max(1e-9, 0.02 * abs(n)) for a in said for n in nums[:1])
    key = words(model) - words(question)
    if not key:
        return None
    share = len(key & words(answer)) / len(key)
    return True if share >= 0.6 else False if share == 0 else None


def judged(answer: str, model: str, question: str) -> tuple[bool, str]:
    """The verdict on an answer, with the reason; a model is asked only when words alone don't settle it.

    Args:
        answer (str): What you said.
        model (str): The right answer.
        question (str): The question.

    Returns:
        tuple[bool, str]: Whether it is right, and why not.
    """
    sure = right(answer, model, question)
    if sure is not None:
        return sure, ""
    d = think(f"Question: {question}\nRight answer: {model}\nA learner says: {answer}\nIs the main point right? Be strict and direct. Form: {{\"right\": \"yes or no\", \"why\": \"one sentence on what is wrong or missing\"}}", lambda x: str(x["right"]).lower()[:2] in ("ye", "no", "tr", "fa"), most=200)
    if d:
        return str(d["right"]).lower()[:2] in ("ye", "tr"), str(d.get("why") or "")
    return False, "I couldn't judge the wording, so I count it as not yet right"


@SKILLS.add("mnemosyne_course_start", r"start (?:an? |my )?(?:evening|four[- ]week|4[- ]week|daily) course (?:in|on|about) (?P<s>.+?)(?:\s*[,;:]\s*(?:my )?project\s*:?\s*(?P<p>.+))?")
def course_start(mn: Any, text: str, m: dict) -> tuple[str, dict]:
    """Plan four weeks around one project of yours, and begin with a short test of what you already know.

    Say, for example: "start an evening course in CFD, project: flow over my car model".

    Args:
        mn (Any): Mnemosyne.
        text (str): The request.
        m (dict): ``s`` the skill, ``p`` the project.

    Returns:
        tuple[str, dict]: The test.
    """
    skill, project = m["s"].strip(), (m.get("p") or "").strip()
    known = mn.query_study_topics({"subject": skill}) if hasattr(mn, "query_study_topics") else {}
    have = [t["name"] for t in (known or {}).get("topics") or []]
    d = must(f"Plan a course in {skill} for one learner: 20 minutes a day, four weeks." + (f" Everything leads to this project: {project}." if project else " Think of one small real project that they can finish and show, and lead everything to it.")
             + (f" Their syllabus: {listed(have[:25])}." if have else "") + " Give 16 to 20 ideas in the order in which they build on each other, small enough for one evening each. For a first test give one question for each of 6 ideas spread from easy to hard, with a short, exact answer.\n"
             'Form: {"project": "...", "ideas": ["..."], "test": [{"idea": 1, "question": "...", "answer": "..."}]}', lambda x: len(x["ideas"]) >= 8 and len(x["test"]) >= 3 and all(t["question"] and t["answer"] for t in x["test"]), "Planning a course", most=3000)
    ideas = [{"name": str(i), "state": "new"} for i in d["ideas"][:20]]
    test = [{"idea": max(1, min(len(ideas), int(re.sub(r"\D", "", str(t.get("idea"))) or 1))), "q": str(t["question"]), "a": str(t["answer"])} for t in d["test"][:6]]
    today = date.today()
    book("mnemosyne").put("course", skill, state="test", project=project or str(d.get("project") or ""), ideas=ideas, test=test, at=0, cards=[], open=None, began=today.isoformat(), log=[], hinted=False)
    c = _course(skill)
    return f"Four weeks of {skill}, ending with something you can show: {c['project']}. First {plural(len(test), 'question')} to see what I can skip; \"I don't know\" is a fine answer.\n1. {test[0]['q']}\nAnswer with \"course answer: ...\".", {"ideas": [i["name"] for i in ideas], "project": c["project"], "question": test[0]["q"]}


def _next_idea(c: dict) -> Optional[int]:
    """The next idea that isn't learned.

    Args:
        c (dict): The course.

    Returns:
        Optional[int]: Its place, or None at the end.
    """
    return next((i for i, x in enumerate(c["ideas"]) if x["state"] == "new"), None)


def _ask(c: dict, today: date) -> Optional[dict]:
    """An old question that is due.

    Args:
        c (dict): The course.
        today (date): The day that counts as today.

    Returns:
        Optional[dict]: The card, those you got wrong first.
    """
    due = [k for k in c["cards"] if k["due"] <= today.isoformat()]
    return min(due, key=lambda k: (k["streak"], k["due"])) if due else None


def _lesson(c: dict, i: int, facts: str) -> dict:
    """An idea with an example from your work, something to do and a question.

    Args:
        c (dict): The course.
        i (int): The idea.
        facts (str): What Hestia knows about your work.

    Returns:
        dict: ``idea``, ``example``, ``do``, ``question``, ``answer`` and ``hint``.
    """
    return must(f"Teach one idea of a course in {c['name']} in at most 20 minutes: {c['ideas'][i]['name']}. Known already: {listed([x['name'] for x in c['ideas'][:i] if x['state'] != 'new'][-6:]) or 'nothing yet'}. Project: {c['project']}."
                + (f" About the learner: {facts[:500]}." if facts else "") + " Explain it in at most 120 words with plain words first. One example from their work or project. One thing to do now for the project, 10 minutes. Then one question that can only be answered by using the idea, its short exact answer, and a hint that doesn't give it away.\n"
                'Form: {"idea": "...", "example": "...", "do": "...", "question": "...", "answer": "...", "hint": "..."}', lambda x: all(x[k] for k in ("idea", "do", "question", "answer")), "A lesson")


@SKILLS.add("mnemosyne_course_today", r"(?:today's |my |tonight's )(?:evening )?(?:course )?lesson(?: (?:please|now))?", r"(?:go on|continue) with my (?:evening )?course", r"what(?:'s| is) in my course (?:today|tonight)")
def course_today(mn: Any, text: str, m: dict) -> tuple[str, dict]:
    """This evening's part: first an old question that is due, then one new idea with something to do.

    Say, for example: "today's lesson".

    Args:
        mn (Any): Mnemosyne.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The question, or the lesson.
    """
    c, b, today = _course(), book("mnemosyne"), date.today()
    if c["state"] == "test":
        return f"We're still in the first test.\n{c['at'] + 1}. {c['test'][c['at']]['q']}\nAnswer with \"course answer: ...\".", {"question": c["test"][c["at"]]["q"]}
    if c.get("open"):
        o = c["open"]
        return f"This one is still open: {o['q']}\nAnswer with \"course answer: ...\".", {"question": o["q"]}
    if k := _ask(c, today):
        b.change(c["id"], open={**k, "old": True}, hinted=False)
        return f"First something from before: {k['q']}\nAnswer with \"course answer: ...\"; the new idea comes after it.", {"question": k["q"], "old": True}
    day = today.isoformat()
    if any(x["day"] == day and x["kind"] == "idea" for x in c["log"]):
        return "You had today's idea, and nothing old is due. Tomorrow goes on; use today's for the project if you have ten minutes.", {"done": True}
    i = _next_idea(c)
    if i is None or (today - date.fromisoformat(c["began"])).days > _DAYS + 7:
        b.change(c["id"], state="over")
        return f"That was the course in {c['name']}. Finish the project now and show it to somebody: {c['project']}. {_look_back(c)}", {"over": True}
    try:
        facts = mn.query_context_facts({"limit": 5})
    except Exception:
        facts = ""
    d = _lesson(c, i, str(facts or ""))
    b.change(c["id"], open={"q": str(d["question"]), "a": str(d["answer"]), "hint": str(d.get("hint") or ""), "idea": i, "old": False}, hinted=False)
    return f"{c['ideas'][i]['name']} ({sum(x['state'] != 'new' for x in c['ideas']) + 1} of {len(c['ideas'])})\n{d['idea']}\nExample: {d.get('example') or '-'}\nDo now: {d['do']}\nThen tell me: {d['question']}\nAnswer with \"course answer: ...\".", {"idea": c["ideas"][i]["name"], "question": d["question"]}


@SKILLS.add("mnemosyne_course_answer", r"course answer\s*:?\s*(?P<a>.+)")
def course_answer(mn: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your answer in the evening course: a hint before the solution, and a plain word when it is wrong.

    Say, for example: "course answer: the pressure drops where the flow is fast".

    Args:
        mn (Any): Mnemosyne.
        text (str): The request.
        m (dict): ``a``, the answer.

    Returns:
        tuple[str, dict]: The verdict and what comes next.

    Raises:
        ValueError: When no question is open.
    """
    c, b, today, a = _course(), book("mnemosyne"), date.today(), m["a"].strip()
    day = today.isoformat()
    if c["state"] == "test":
        t = c["test"][c["at"]]
        ok, _ = judged(a, t["a"], t["q"])
        test, at = [{**x, **({"ok": ok} if i == c["at"] else {})} for i, x in enumerate(c["test"])], c["at"] + 1
        if at < len(test):
            b.change(c["id"], test=test, at=at)
            return f"{'Right.' if ok else 'Not that one; it comes up in the course.'}\n{at + 1}. {test[at]['q']}", {"right": ok, "question": test[at]["q"]}
        # Everything up to the first miss is known, because later ideas build on earlier ones.
        miss = min((x["idea"] for x in test if not x["ok"]), default=None)
        top = max((x["idea"] for x in test if x["ok"]), default=0)
        skip = min(top, miss - 1) if miss else top
        ideas = [{**x, "state": "known" if i < skip else "new"} for i, x in enumerate(c["ideas"])]
        cards = [{"q": x["q"], "a": x["a"], "hint": "", "idea": x["idea"] - 1, "streak": 0, "due": (today + timedelta(days=3)).isoformat(), "wrong": 0} for x in test if not x["ok"]]
        b.change(c["id"], test=test, at=at, state="on", ideas=ideas, cards=cards)
        return f"{'Right.' if ok else 'Not that one.'} You had {sum(bool(x['ok']) for x in test)} of {len(test)}." + (f" I skip {plural(skip, 'idea')} you know." if skip else " We begin at the start.") + f" {plural(len(ideas) - skip, 'idea is', 'ideas are')} left. Say \"today's lesson\" when you're ready.", {"right": ok, "skipped": skip}
    o = c.get("open")
    if not o:
        raise ValueError("No question is open. Say \"today's lesson\"")
    ok, why = judged(a, o["a"], o["q"])
    if not ok and not c.get("hinted"):
        b.change(c["id"], hinted=True)
        hint = o.get("hint") or f"It has to do with {c['ideas'][o['idea']]['name'].lower()}. Which quantity changes, and which way?"
        return "No, that isn't right." + (f" {why.rstrip('.')}." if why else "") + f" A hint: {hint} Try once more.", {"right": False, "hint": hint}
    card = next((k for k in c["cards"] if k["q"] == o["q"]), None) or {"q": o["q"], "a": o["a"], "hint": o.get("hint") or "", "idea": o["idea"], "streak": 0, "due": day, "wrong": 0}
    clean = ok and not c.get("hinted")                             # with a hint it counts, but comes back sooner
    streak = card["streak"] + 1 if clean else 0
    new = {**card, "streak": streak, "wrong": card["wrong"] + (not ok), "due": (today + timedelta(days=1 if not ok else 2 if not clean else _STEPS[min(streak, len(_STEPS)) - 1])).isoformat()}
    ideas = [{**x, "state": "taught" if i == o["idea"] and x["state"] == "new" else x["state"]} for i, x in enumerate(c["ideas"])]
    log = c["log"] + [{"day": day, "kind": "old" if o.get("old") else "idea", "idea": o["idea"], "ok": bool(ok), "hint": bool(c.get("hinted"))}]
    b.change(c["id"], cards=[k for k in c["cards"] if k["q"] != o["q"]] + [new], ideas=ideas, log=log, open=None, hinted=False)
    say = "Right." if clean else "Right, with a hint, so it comes back in two days." if ok else f"Still not right. The answer: {o['a']}" + ("" if o["a"].endswith(".") else ".") + (f" {why.rstrip('.')}." if why else "") + " I ask it again tomorrow."
    more = " Now \"today's lesson\" for the new idea." if o.get("old") else ""
    week = (today - date.fromisoformat(c["began"])).days
    return say + more + (f"\nA week is over: {_look_back({**c, 'log': log, 'cards': [new], 'ideas': ideas})}" if week and week % 7 == 6 and not o.get("old") else ""), {"right": bool(ok), "due": new["due"]}


def _look_back(c: dict) -> str:
    """What was missed, and what that changes.

    Args:
        c (dict): The course.

    Returns:
        str: Sentences.
    """
    miss: dict[int, int] = {}
    for x in c["log"]:
        if not x["ok"] or x["hint"]:
            miss[x["idea"]] = miss.get(x["idea"], 0) + 1
    n = len(c["log"])
    if not n:
        return "You haven't answered anything yet."
    good = sum(x["ok"] and not x["hint"] for x in c["log"])
    worst = [c["ideas"][i]["name"] for i, k in sorted(miss.items(), key=lambda x: -x[1]) if k >= 2][:3]
    return f"{good} of {n} answers right at the first try." + (f" You keep missing {listed(worst)}." if worst else " Nothing went wrong twice.")


@SKILLS.add("mnemosyne_course_review", r"(?:how is|review|show) my (?:evening )?course(?: (?:going|this week))?", r"(?P<stop>stop|end) my (?:evening )?course")
def course_review(mn: Any, text: str, m: dict) -> tuple[str, dict]:
    """What you keep missing, and the plan changed for it; or end the course.

    Say, for example: "how is my course going".

    Args:
        mn (Any): Mnemosyne.
        text (str): The request.
        m (dict): ``stop`` to end it.

    Returns:
        tuple[str, dict]: The look back.
    """
    c, b = _course(), book("mnemosyne")
    if m.get("stop"):
        b.change(c["id"], state="over")
        return f"The course in {c['name']} is over. {_look_back(c)}", {"over": True}
    miss: dict[int, int] = {}
    for x in c["log"]:
        miss[x["idea"]] = miss.get(x["idea"], 0) + (not x["ok"])
    again = [i for i, k in miss.items() if k >= 2 and c["ideas"][i]["state"] == "taught"]
    if again:                                                      # an idea missed twice is taught once more before anything new
        b.change(c["id"], ideas=[{**x, "state": "new"} if i in again else x for i, x in enumerate(c["ideas"])], log=[x for x in c["log"] if x["idea"] not in again])
    left, days = sum(x["state"] == "new" for x in c["ideas"]) + len(again), max(0, _DAYS - (date.today() - date.fromisoformat(c["began"])).days)
    return (f"{c['name']}: {_look_back(c)}" + (f" I changed the plan: {listed([c['ideas'][i]['name'] for i in again])} {'comes' if len(again) == 1 else 'come'} once more before anything new." if again else "")
            + f" {plural(left, 'idea')} in {plural(days, 'day')} left" + (", more than one a day, so we drop the last ones or take longer." if left > days else ".") + f" Project: {c['project']}."), {"again": again, "left": left, "days": days}
