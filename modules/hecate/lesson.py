"""
modules/hecate/lesson.py

A lesson, taught by the whole team under Hecate: Mnemosyne brings what you already know and told her, Athena the documents, the facts and
the order of the ideas, Iris the drawing, Orpheus the narration, Metis another explanation when one didn't land and a judgement of answers
in your own words.

The lesson adapts. A wrong answer is explained from the mistake; when what an idea rests on wasn't firm either, the lesson goes back there
first. What stayed unclear is asked again at the end, and the next lesson on the subject begins with it.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Optional

from core.skills import listed, plural
from modules.hecate.aims import Aim, _tidy
from modules.hecate.conductor import Conductor, Run

logger = logging.getLogger(__name__)
_LETTERS = "ABCDE"
#: How long a single letter or "next" still belongs to the lesson.
_WARM = 45 * 60


class Teacher:
    """Gives lessons with the team."""

    def __init__(self, conductor: Conductor) -> None:
        """Take over the class.

        Args:
            conductor (Conductor): Hecate.
        """
        self.c = conductor

    # -- which lesson -----------------------------------------------------------------------------------
    def now(self) -> Optional[dict]:
        """The lesson that was touched last and isn't finished.

        Returns:
            Optional[dict]: Its record.
        """
        rows = [r for r in self.c.book.all("lesson") if not r.get("over")]
        return max(rows, key=lambda r: r.get("touched") or 0, default=None)

    def warm(self) -> bool:
        """Whether a short reply such as "b" or "next" belongs to a lesson.

        Returns:
            bool: True if so.
        """
        r = self.now()
        return bool(r and time.time() - float(r.get("touched") or 0) < _WARM)

    def fits(self, words: str) -> bool:
        """Whether some words can be an answer to the open question: they speak of what it speaks of.

        Args:
            words (str): What you said.

        Returns:
            bool: True if so.
        """
        from core.evidence import words as terms
        r = self.now()
        if r is None or time.time() - float(r.get("touched") or 0) > 900:
            return False
        c = r["concepts"][r["at"]]
        return bool(terms(words) & terms(" ".join([c["name"], c["idea"], c["ask"], c["because"], *c["options"]])))

    def _of(self, topic: str) -> Optional[dict]:
        """The latest lesson on a subject.

        Args:
            topic (str): The subject.

        Returns:
            Optional[dict]: Its record.
        """
        same = [r for r in self.c.book.all("lesson") if r["name"].lower() == topic.lower()]
        return same[-1] if same else None

    # -- beginning ----------------------------------------------------------------------------------------
    def teach(self, topic: str, level: str = "", wait: float = 60.0) -> Run:
        """Prepare a lesson with the team and give its first part.

        Args:
            topic (str): The subject.
            level (str): For whom, such as "a beginner". Defaults to ``''``.
            wait (float): Seconds to wait before answering that it is under way. Defaults to ``60.0``.

        Returns:
            Run: The work; its answer is the beginning of the lesson.
        """
        topic = _tidy(topic)
        old = self._of(topic)
        weak = [c for c, s in self._firm(old).items() if s < 0.6] if old else []
        run, c = Run(Aim("teach", f"teach me {topic}", topic)), self.c
        run.planner = "how a lesson is taught"
        wish = c.know.wishes("teach")
        for s in ("known", "documents"):
            if wish.get(s) is not False:
                c.add(run, s)
        c.add(run, "overview", must=True)
        first = [t.id for t in run.tasks]

        def material(r: Run) -> dict:
            """What the plan is made from.

            Args:
                r (Run): The run.

            Returns:
                dict: Entities.
            """
            rows = [t for t in r.good() if t.id in first]
            return {"topic": topic, "found": "\n".join(f"{t.title}: {t.text[:2500]}" for t in rows), "level": level, "weak": listed(weak), **({} if any(t.private for t in rows) else {"shared": "yes"})}
        c.add(run, "course", must=True, feed=material)
        course = run.get("course")
        if course is not None:
            course.optional = first
            course.alternatives = [first]
        if course is not None and wish.get("drawing") is not False:
            t = c.add(run, "drawing", after=["course"], feed=lambda r: {"topic": topic, "concepts": json.dumps([{k: x.get(k) for k in ("name", "after", "example")} for x in _concepts(r)])})
            if t is not None:
                t.title = "Map of the lesson"
        if course is not None and wish.get("voice") is not False:
            c.add(run, "voice", after=["course"], feed=lambda r: {"title": f"{topic} part 1", "words": _spoken(_concepts(r)[0]), **({"near": "yes"} if r.private else {})})
        return c.start("", wait=wait, run=run, then=lambda r: self._open(r, topic, level, weak))

    def _open(self, run: Run, topic: str, level: str, weak: list[str]) -> None:
        """Write the lesson down and say its beginning.

        Args:
            run (Run): The finished preparation.
            topic (str): The subject.
            level (str): For whom.
            weak (list[str]): What was unclear last time.
        """
        rows = _concepts(run)
        if not rows:
            over = run.get("overview")
            t = run.get("course")
            run.answer = (f"{over.text}\n\n" if over and over.state == "done" else "") + "I couldn't plan a whole lesson" + (f", because {t.module.capitalize()} says: {t.why.rstrip('.')}." if t is not None and t.why else ".") + " Try again in a while, or start Ollama."
            return
        plan = run.get("course").data["plan"]                             # type: ignore[union-attr]
        pic, sound, known = run.get("drawing"), run.get("voice"), run.get("known")
        n = self.c.book.add("lesson", topic, title=plan["title"], concepts=rows, level=level, at=0, reach=0, tries=0, marks={}, back=[], said=[], review=False, over=False, touched=time.time(),
                            files=[f for t in (pic, sound) if t is not None and t.state == "done" for f in t.files], private=run.private)
        out = [f"{plan['title']} in {plural(len(rows), 'step')}: {listed([c['name'].lower() for c in rows])}." + (f" {plan['why']}" if plan.get("why") else "")]
        if weak:
            out.append(f"Last time {listed(weak)} wasn't firm, so I take smaller steps there.")
        if known is not None and known.state == "done":
            out.append("You have notes on this already; the lesson builds on them.")
        if pic is not None and pic.state == "done" and pic.files:
            out.append(f"How the steps hang together: {pic.files[0]}")
        if sound is not None and sound.state == "done" and sound.files:
            out.append(f"The first step to listen to: {sound.files[0]}")
        out.append(self._part(self._get(n)))
        run.extra["lesson"] = n
        run.answer = "\n\n".join(out) + "\n\nAnswer with the letter or in your own words. You can also say \"explain it differently\", \"next part\" or \"stop the lesson\"."

    def _get(self, number: int) -> dict:
        """A lesson's record.

        Args:
            number (int): Its number.

        Returns:
            dict: The record.
        """
        return next(r for r in self.c.book.all("lesson") if r["id"] == number)

    def _part(self, r: dict) -> str:
        """The current step with its question.

        Args:
            r (dict): The lesson.

        Returns:
            str: The text.
        """
        c = r["concepts"][r["at"]]
        out = [f"Step {r['at'] + 1} of {len(r['concepts'])}: {c['name']}", c["idea"]]
        if c.get("example"):
            out.append(f"Example: {c['example']}")
        if c.get("trap"):
            out.append(f"Careful: {c['trap']}")
        return "\n".join([*out, "", _question(c)])

    # -- in the middle ----------------------------------------------------------------------------------------
    def _lesson(self) -> dict:
        """The running lesson.

        Returns:
            dict: Its record.

        Raises:
            ValueError: When there is none.
        """
        r = self.now()
        if r is None:
            raise ValueError("No lesson is running. Say \"teach me\" and a subject")
        return r

    def answer(self, words: str) -> tuple[str, dict]:
        """Judge an answer and go on from there.

        Args:
            words (str): A letter, one of the answers, or your own words.

        Returns:
            tuple[str, dict]: What comes next, and how the answer was.
        """
        r = self._lesson()
        c, w = r["concepts"][r["at"]], words.strip().strip("\"'().").strip()
        pick = _LETTERS.find(w.upper()) if len(w) == 1 else next((i for i, o in enumerate(c["options"]) if o.lower().strip(". ") == w.lower().strip(". ")), -1)
        said = ""
        if pick >= len(c["options"]) or pick < 0 and len(w) == 1:
            raise ValueError(f"The answers go from A to {_LETTERS[len(c['options']) - 1]}")
        if pick >= 0:
            share = 1.0 if pick == c["right"] else 0.0
        else:
            got = self._help("marking", w, {"answer": w, "question": c["ask"], "right": f"{c['options'][c['right']]}. {c['because']}"})
            share, said = float((got.get("data") or {}).get("share") or 0.0), got.get("text", "")
        marks = {**r["marks"], c["name"]: [*(r["marks"].get(c["name"]) or []), share][-8:]}
        self.c.book.change(r["id"], marks=marks, touched=time.time())
        r = self._get(r["id"])
        if share >= 0.6:
            praise = "Right." if pick >= 0 else said or "Right."
            nxt, d = self._go_on(r)
            return f"{praise} {c['because']}\n\n{nxt}", {"right": True, **d}
        chosen = c["options"][pick] if pick >= 0 else w
        return self._mend(r, c, chosen, said)

    def _mend(self, r: dict, c: dict, chosen: str, said: str) -> tuple[str, dict]:
        """After a wrong answer: go back to what it rests on, explain it another way, or move on and ask again at the end.

        Args:
            r (dict): The lesson.
            c (dict): The idea.
            chosen (str): The wrong answer.
            said (str): Metis's judgement, or empty.

        Returns:
            tuple[str, dict]: What comes next.
        """
        firm, names = self._firm(r), [x["name"] for x in r["concepts"]]
        if r["tries"] >= 1:                                                 # the second time: the answer, and another try at the end
            if not r.get("review"):
                self.c.book.change(r["id"], back=list(dict.fromkeys([*r["back"], c["name"]])))
            nxt, d = self._go_on(self._get(r["id"]))
            later = "" if r.get("review") else " I'll come back to it at the end."
            return f"Not yet. It is {_LETTERS[c['right']]}: {c['options'][c['right']]}. {c['because']}{later}\n\n{nxt}", {"right": False, **d}
        gap = next((a for a in c["after"] if firm.get(a, 1.0) < 0.6 and a in names), "")
        self.c.book.change(r["id"], tries=1, touched=time.time())
        if gap:
            g = r["concepts"][names.index(gap)]
            return (f"Not quite. {said + ' ' if said else ''}This rests on {gap.lower()}, and that wasn't firm yet, so once more in other words: {g.get('other') or g['idea']}\n\nWith that in mind: {_question(c)}", {"right": False, "gap": gap})
        return f"Not quite. {said + ' ' if said else ''}{self._other(r, c, chosen)}\n\nTry again: {_question(c)}", {"right": False}

    def _other(self, r: dict, c: dict, miss: str = "", way: str = "") -> str:
        """An idea in another way.

        Args:
            r (dict): The lesson.
            c (dict): The idea.
            miss (str): The wrong answer that was given. Defaults to ``''``.
            way (str): How, such as "with an example". Defaults to ``''``.

        Returns:
            str: Metis's explanation, else the one that Athena planned for this.
        """
        key = f"{c['name']}|other"
        if c.get("other") and not way and key not in r["said"]:              # already there, so nobody needs to be asked
            self.c.book.change(r["id"], said=[*r["said"], key])
            return c["other"]
        got = self._help("again", c["idea"], {"idea": c["idea"], "name": c["name"], "miss": miss, "way": way, **({} if r.get("private") else {"shared": "yes"})})
        return got.get("text") or c.get("other") or c["idea"]

    def again(self, way: str = "") -> tuple[str, dict]:
        """Explain the current step once more, differently.

        Args:
            way (str): How. Defaults to ``''``.

        Returns:
            tuple[str, dict]: The explanation and the question.
        """
        r = self._lesson()
        c = r["concepts"][r["at"]]
        self.c.book.change(r["id"], touched=time.time())
        return f"{self._other(r, c, way=way)}\n\n{_question(c)}", {"step": r["at"] + 1}

    def aloud(self) -> tuple[str, dict]:
        """Have Orpheus read the current step.

        Returns:
            tuple[str, dict]: The file.

        Raises:
            ValueError: When there is no voice.
        """
        r = self._lesson()
        got = self._help("voice", r["name"], {"title": f"{r['name']} part {r['at'] + 1}", "words": _spoken(r["concepts"][r["at"]]), **({"near": "yes"} if r.get("private") else {})})
        if not got:
            raise ValueError("Orpheus has no voice right now")
        self.c.book.change(r["id"], touched=time.time(), files=[*r["files"], got["data"].get("file")])
        return got["text"], got["data"]

    def next(self) -> tuple[str, dict]:
        """Go to the next step without an answer; it comes back at the end.

        Returns:
            tuple[str, dict]: The step, or the end.
        """
        r = self._lesson()
        c = r["concepts"][r["at"]]
        if not r["marks"].get(c["name"]) and not r.get("review"):
            self.c.book.change(r["id"], back=list(dict.fromkeys([*r["back"], c["name"]])))
        return self._go_on(self._get(r["id"]))

    def _go_on(self, r: dict) -> tuple[str, dict]:
        """The next step: a new one, then what has to be asked again, then the end.

        Args:
            r (dict): The lesson.

        Returns:
            tuple[str, dict]: Its text and ``step``, or the result.
        """
        names, last = [c["name"] for c in r["concepts"]], len(r["concepts"]) - 1
        seen = max(int(r.get("reach") or 0), r["at"])
        if seen < last:
            self.c.book.change(r["id"], at=seen + 1, reach=seen + 1, tries=0, touched=time.time())
            return self._part(self._get(r["id"])), {"step": seen + 2}
        back = [n for n in r["back"] if n in names]
        if back:
            i = names.index(back[0])
            c = r["concepts"][i]
            self.c.book.change(r["id"], at=i, tries=1, review=True, back=back[1:], touched=time.time(), marks={**r["marks"], c["name"]: r["marks"].get(c["name"]) or []})
            return f"Once more, {c['name'].lower()}, in short: {c.get('other') or c['idea']}\n\n{_question(c)}", {"step": i + 1, "review": True}
        return self._end(r)

    def _end(self, r: dict) -> tuple[str, dict]:
        """The result, and the offer to keep what wasn't firm for reviews.

        Args:
            r (dict): The lesson.

        Returns:
            tuple[str, dict]: The result, and the offer to keep what wasn't firm for reviews.
        """
        firm = self._firm(r)
        weak, good = [n for n, s in firm.items() if s < 0.6], [n for n, s in firm.items() if s >= 0.6]
        self.c.book.change(r["id"], over=True, touched=time.time(), share=round(sum(firm.values()) / max(1, len(firm)), 2))
        out = f"That was {r['title']}. " + (f"Firm: {listed([g.lower() for g in good])}. " if good else "") + (f"Not firm yet: {listed([w.lower() for w in weak])}. Say \"teach me {r['name']}\" in a few days and I begin there." if weak else "Nothing is left open.")
        runner = self.c._plans()
        keep = weak or [c["name"] for c in r["concepts"]][:3]
        if runner is not None and self.c.there("mnemosyne"):
            try:
                rows = [c for c in r["concepts"] if c["name"] in keep]
                plan = runner.create(f"Reviews for {r['name']}", [{"intent": "add_study_fact", "args": {"key": c["name"], "value": (c["because"] or c["idea"])[:400], "subject": r["name"], "raw_query": f"add to my study material: {c['name']}: {c['because'] or c['idea']}"[:400]}, "label": f"add {c['name'].lower()} to your study material"} for c in rows], origin="proposal")
                out += f"\n\nMnemosyne can ask you about {listed([k.lower() for k in keep])} again at growing intervals: say \"approve plan {plan.id[:4]}\"."
            except Exception:
                logger.warning("The reviews couldn't be offered.", exc_info=True)
        return out, {"over": True, "firm": good, "weak": weak}

    def stop(self) -> str:
        """End the lesson early; it can be continued.

        Returns:
            str: What stays.
        """
        r = self._lesson()
        self.c.book.change(r["id"], touched=0)
        return f"We stopped at step {r['at'] + 1} of {len(r['concepts'])}. \"Continue the lesson\" goes on there."

    def go_on(self) -> tuple[str, dict]:
        """Take up a lesson that was stopped.

        Returns:
            tuple[str, dict]: The current step.
        """
        r = self._lesson()
        self.c.book.change(r["id"], touched=time.time())
        return f"{r['title']}.\n\n{self._part(r)}", {"step": r["at"] + 1}

    def progress(self) -> tuple[str, dict]:
        """Every lesson and how firm its ideas are.

        Returns:
            tuple[str, dict]: The list.

        Raises:
            ValueError: Without lessons.
        """
        rows = self.c.book.all("lesson")
        if not rows:
            raise ValueError("You haven't had a lesson yet. Say \"teach me\" and a subject")
        out = []
        for r in rows[-8:]:
            firm = self._firm(r)
            weak = [n.lower() for n, s in firm.items() if s < 0.6]
            out.append(f"- {r['title']}: " + (f"{sum(s >= 0.6 for s in firm.values())} of {len(r['concepts'])} firm" if firm else "just begun") + (f", not yet {listed(weak)}" if weak else "") + ("" if r.get("over") else f"; you are at step {r['at'] + 1}"))
        return "Your lessons:\n" + "\n".join(out), {"lessons": len(rows)}

    # -- helpers ----------------------------------------------------------------------------------------------------
    @staticmethod
    def _firm(r: dict) -> dict[str, float]:
        """How firm each idea is that was asked; the latest answers count most.

        Args:
            r (dict): The lesson.

        Returns:
            dict[str, float]: Idea -> 0 to 1.
        """
        out = {}
        for name, marks in (r.get("marks") or {}).items():
            if marks:
                w = [2.0 ** i for i in range(len(marks))]
                out[name] = round(sum(a * b for a, b in zip(marks, w)) / sum(w), 2)
            else:
                out[name] = 0.0
        return out

    def _help(self, strength: str, topic: str, give: dict) -> dict:
        """Ask one module for something, with details.

        Args:
            strength (str): What for.
            topic (str): The subject.
            give (dict): Its entities.

        Returns:
            dict: ``text`` and ``data``; empty when nobody could.
        """
        from modules.hecate import judge
        for way in self.c._ways(strength, "lesson"):
            res, took = self.c._ask_module(way.intent, {**way.entities(topic[:300]), **{k: v for k, v in give.items() if v}}, way.model)
            g, _ = judge.grade(res)
            self.c.know.note(way.intent, g, took)
            if g >= 0.5 and res:
                return {"text": str(res["response"]), "data": dict(res.get("data") or {})}
        return {}


def _concepts(run: Run) -> list[dict]:
    """The ideas that Athena planned.

    Args:
        run (Run): The preparation.

    Returns:
        list[dict]: They; empty when she couldn't.
    """
    t = run.get("course")
    return list(((t.data.get("plan") or {}).get("concepts")) or []) if t is not None and t.state == "done" else []


def _question(c: dict) -> str:
    """A question with its answers.

    Args:
        c (dict): The idea.

    Returns:
        str: The text.
    """
    return c["ask"] + "\n" + "\n".join(f"{_LETTERS[i]}. {o}" for i, o in enumerate(c["options"]))


def _spoken(c: dict) -> str:
    """A step as it is read aloud.

    Args:
        c (dict): The idea.

    Returns:
        str: The text.
    """
    return re.sub(r"\s+", " ", f"{c['name']}. {c['idea']} " + (f"For example: {c['example']} " if c.get("example") else "") + (f"Be careful: {c['trap']}" if c.get("trap") else ""))


#: Set by main.py; tells the phrases whether a lesson is running.
teacher: Optional[Teacher] = None


def fits(words: str) -> bool:
    """Whether some words answer the open question of a lesson.

    Args:
        words (str): What you said.

    Returns:
        bool: True if so.
    """
    return teacher is not None and teacher.fits(words)


def warm() -> bool:
    """Whether a short reply belongs to a lesson.

    Returns:
        bool: True if so.
    """
    return teacher is not None and teacher.warm()
