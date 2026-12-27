"""
modules/apollo/mind_skills.py

Calming down now, and a careful look at how you have been: guided breathing, grounding, and the two questionnaires doctors use
for low mood (PHQ-9) and anxiety (GAD-7), both free to use. Answers are kept encrypted in the medical file, for you alone.
"""
from __future__ import annotations

import re
import time
from datetime import date
from typing import Any

from core.skills import Skills, listed
from modules.apollo import aid
from modules.apollo.care_skills import file_

SKILLS = Skills("apollo")
#: name | words | seconds: in, hold, out, hold | rounds | what for
BREATHS: tuple[tuple[str, str, tuple[int, int, int, int], int, str], ...] = (
    ("even breathing", r"even|coherent|resonan\w+|slow", (5, 0, 5, 0), 18, "six breaths a minute, for three minutes; it steadies heart and mind"), ("box breathing", r"box|square|focus", (4, 4, 4, 4), 12, "to focus before something hard"),
    ("long exhale", r"4[- ]?7[- ]?8|sleep|bed|asleep|long|calm|panic|anxi\w+|stress\w*", (4, 0, 7, 0), 14, "the long way out calms fastest; good for panic and for falling asleep"), ("double sigh", r"sigh|quick|fast|double", (3, 1, 6, 0), 10, "breathe in, top it up with a second short breath, then let everything out slowly; works within a minute or two"),
)


def breath(words: str) -> tuple[str, str, tuple[int, int, int, int], int, str]:
    """The breathing that fits some words.

    Args:
        words (str): Such as "box" or "to sleep".

    Returns:
        tuple[str, str, tuple[int, int, int, int], int, str]: A row of ``BREATHS``.
    """
    return next((b for b in BREATHS if re.search(b[1], words, re.I)), BREATHS[2] if re.search(r"calm|panic", words, re.I) else BREATHS[0])


@SKILLS.add("apollo_breathe", r"(?:guide|help|lead) (?:me (?:through|with) )?(?:my |a |some )?(?P<k>[\w\- ]*?)\s?breath(?:ing|e|s)(?: exercise)?(?: (?:to|for) (?P<w>.+))?", r"(?:start|do|begin|let's do) (?:a |some )?(?P<k2>[\w\- ]*?)\s?breathing(?: exercise)?(?: (?:to|for) (?P<w2>.+))?", r"(?:help me |i need to )(?P<w3>calm down|relax|fall asleep|stop panicking)(?: now| please)?", r"i(?:'m| am) (?:having|getting) a (?P<w4>panic attack)")
def breathe(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Guided breathing: box, even, long exhale or double sigh. /apollo shows it as a moving circle.

    Say, for example: "guide my breathing".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): Which, or what for.

    Returns:
        tuple[str, dict]: The rhythm, and the seconds of each part.
    """
    name, _, (a, b, c, d), n, what = breath(" ".join(str(m.get(k) or "") for k in ("k", "k2", "w", "w2", "w3", "w4")))
    parts = [f"in through the nose for {a}", f"hold for {b}" if b else "", f"out slowly for {c}", f"wait for {d}" if d else ""]
    out = f"{name.capitalize()}, {what}.\nSit or lie comfortably, shoulders loose. Breathe {', '.join(p for p in parts if p)}. {n} rounds, about {n * (a + b + c + d) / 60:.0f} minutes. Stop if you get dizzy and breathe as you like."
    if m.get("w4") or re.search(r"panic", text, re.I):
        out = "A panic attack feels like dying, but it peaks within about 10 minutes and passes by itself. You are safe to let it pass.\n" + out + "\nThen name 5 things you see, 4 you can touch, 3 you hear, 2 you smell, 1 you taste. " + f"If this is your first one, or you have chest pain, pain in the arm, or faint: call {aid.EMERGENCY}, because it could be the heart."
    return out + "\nOpen /apollo and choose the breathing: a circle leads you.", {"breath": name, "seconds": [a, b, c, d], "rounds": n}


#: The questionnaires: id -> title, questions, bands (from, words)
SCALES: dict[str, tuple[str, tuple[str, ...], tuple[tuple[int, str], ...]]] = {
    "mood": ("PHQ-9, for low mood", ("Little interest or pleasure in doing things", "Feeling down, depressed or hopeless", "Trouble falling or staying asleep, or sleeping too much", "Feeling tired or having little energy", "Poor appetite or overeating", "Feeling bad about yourself, or that you are a failure or have let yourself or your family down", "Trouble concentrating on things, such as reading or watching television",
                                     "Moving or speaking so slowly that others could have noticed, or the opposite, being fidgety or restless", "Thoughts that you would be better off dead, or of hurting yourself in some way"), ((0, "none or hardly any signs"), (5, "mild signs"), (10, "moderate signs"), (15, "moderately severe signs"), (20, "severe signs"))),
    "worry": ("GAD-7, for anxiety", ("Feeling nervous, anxious or on edge", "Not being able to stop or control worrying", "Worrying too much about different things", "Trouble relaxing", "Being so restless that it is hard to sit still", "Becoming easily annoyed or irritable", "Feeling afraid, as if something awful might happen"), ((0, "hardly any signs"), (5, "mild signs"), (10, "moderate signs"), (15, "severe signs"))),
}
_LIVE: dict[str, float] = {}                                      # when the open questionnaire was last touched
_ANSWERS = ((r"0|not at all|never|no|not really", 0), (r"1|several(?: days)?|some(?: days|times)?|a few days", 1), (r"2|(?:more than )?half(?: (?:of )?the days)?|often|most days", 2), (r"3|nearly every day|every ?day|always|almost every day|daily", 3))


def _asking(m: dict) -> bool:
    """Whether a questionnaire waits for an answer.

    Args:
        m (dict): Unused.

    Returns:
        bool: True for half an hour after the last question.
    """
    return bool(_LIVE) and time.time() - _LIVE["at"] < 1800


def _question(kind: str, n: int) -> str:
    """One question.

    Args:
        kind (str): Of ``SCALES``.
        n (int): Its place from 0.

    Returns:
        str: The words with the answers.
    """
    q = SCALES[kind][1]
    return f"{n + 1} of {len(q)}. In the last two weeks, how often: {q[n]}?\n0 not at all, 1 several days, 2 more than half the days, 3 nearly every day. (\"Stop\" ends it.)"


@SKILLS.add("apollo_mind_answer", r"(?P<a>0|1|2|3|not at all|never|no|not really|several(?: days)?|some(?: days|times)?|a few days|(?:more than )?half(?: (?:of )?the days)?|often|most days|nearly every day|almost every day|every ?day|always|daily)", r"(?P<stop>stop|cancel|quit|stop (?:the )?(?:questionnaire|test|questions))", r"(?P<back>back|go back|previous question)", check=_asking)
def mind_answer(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Take an answer and ask the next question, or give the result.

    Say, for example: "nearly every day".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``a`` the answer, ``stop`` or ``back``.

    Returns:
        tuple[str, dict]: The next question or the result.

    Raises:
        ValueError: When no questionnaire is open.
    """
    f = file_()
    s = next(iter(f.all("asking")), None)
    if s is None:
        _LIVE.clear()
        raise ValueError("No questionnaire is open. Say \"check my mood\" or \"check my anxiety\"")
    kind, got = s["name"], list(s["answers"])
    if m.get("stop"):
        f.drop(s["id"])
        _LIVE.clear()
        return "Stopped, and nothing was kept.", {}
    if m.get("back"):
        got = got[:-1]
    else:
        got.append(next((v for rx, v in _ANSWERS if re.fullmatch(rx, (m.get("a") or "").lower().strip())), 0))
    _LIVE["at"] = time.time()
    title, questions, bands = SCALES[kind]
    if len(got) < len(questions):
        f.change(s["id"], answers=got)
        return _question(kind, len(got)), {"question": len(got) + 1}
    f.drop(s["id"])
    _LIVE.clear()
    total = sum(got)
    before = f.all("screen", kind)
    f.add("screen", kind, day=date.today().isoformat(), total=total)
    band = next(w for a, w in reversed(bands) if total >= a)
    dark = kind == "mood" and got[8] > 0
    out = []
    if dark:
        out.append(f"Before the number: you said that thoughts of being better off dead, or of hurting yourself, have come. Thank you for being honest. Please talk to a person about it today: Tele-MANAS, {aid.MIND}, free, day and night. If you might act on it now, call {aid.EMERGENCY} or go to someone you trust. Are you safe right now?")
    out.append(f"{title}: {total} of {3 * len(questions)}, {band}." + (f" Last time ({before[-1]['day']}) it was {before[-1]['total']}." if before else ""))
    out.append("This is a screening, not a diagnosis; thyroid trouble, lack of B12 or iron and poor sleep can look the same." if kind == "mood" else "This is a screening, not a diagnosis; an overactive thyroid, much coffee and poor sleep can look the same.")
    if total >= 10 or dark:
        out.append(f"From 10 it is worth talking to a doctor or psychologist soon; both kinds of trouble can be treated well. Tele-MANAS ({aid.MIND}) also helps you find someone near you.")
    elif total >= 5:
        out.append("What helps with mild signs: movement on most days, daylight in the morning, regular sleep, and seeing people. Do it again in two weeks.")
    return "\n".join(out), {"kind": kind, "total": total, "urgent": dark}


@SKILLS.add("apollo_mind_check", r"(?:check|test|screen|assess)(?: me for)? (?:my )?(?P<k>mood|depression|anxiety|mental health|worry|stress)(?: levels?)?", r"am i (?P<k2>depressed|anxious|too anxious)|do i have (?P<k3>depression|anxiety)", r"(?:start|take|do) (?:the |a )?(?P<k4>phq-?9|gad-?7|depression test|anxiety test|mood test)", r"(?:show|how did) my (?P<h>(?:mood|anxiety|mental health) (?:test|check|screening)s?(?: results| scores| history)?)(?: (?:go|develop))?")
def mind_check(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Begin the questionnaire for low mood or for anxiety, one question at a time; or show earlier results.

    Say, for example: "check my mood".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): Which, or ``h`` for the earlier ones.

    Returns:
        tuple[str, dict]: The first question.
    """
    f = file_()
    if m.get("h"):
        rows = f.all("screen")
        if not rows:
            return "No questionnaire has been filled in. Say \"check my mood\" or \"check my anxiety\".", {}
        return "\n".join(f"- {SCALES[k][0]}: " + ", ".join(f"{r['total']} ({r['day']})" for r in rows if r["name"] == k) for k in SCALES if any(r["name"] == k for r in rows)), {"count": len(rows)}
    w = " ".join(str(m.get(k) or "") for k in ("k", "k2", "k3", "k4")).lower()
    kind = "worry" if re.search(r"anxi|gad|worry|stress", w) else "mood"
    for old in f.all("asking"):
        f.drop(old["id"])
    f.add("asking", kind, answers=[])
    _LIVE["at"] = time.time()
    return f"{SCALES[kind][0]}: {len(SCALES[kind][1])} short questions, the ones doctors use. The result stays in your medical file on this computer. Answer with a number.\n{_question(kind, 0)}", {"kind": kind, "question": 1, "scales": listed(list(SCALES))}
