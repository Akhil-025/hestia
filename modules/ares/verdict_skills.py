"""
modules/ares/verdict_skills.py

Ares on plans, past choices and deals: attacking a plan until its weakest assumption shows, with a cheap test decided beforehand; a
fuller entry in the decision journal, looked back on after 90 days; how sure you were against how often you were right; and open deals
judged by what the buyer did, not by how hopeful your notes sound.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import date, timedelta
from typing import Any, Optional

from core.book import book
from core.skills import Skills, listed, number, plural
from core.skills import day as coming
from core.think import must, think
from core.untrusted import fence

SKILLS = Skills("ares")
_LOOK_BACK = 90                                                    # days until a choice is looked at again
_ENOUGH = 10                                                       # finished entries before a pattern is worth naming


# ------------------------------------------------------------------ a plan under attack
def _grade(x: Any) -> int:
    """A mark from 1 to 5.

    Args:
        x (Any): What the model wrote, such as "4/5".

    Returns:
        int: The mark; 3 when there is none.
    """
    n = number(x)
    return max(1, min(5, round(n))) if n is not None else 3


@SKILLS.add("ares_break_plan", r"(?:break|attack|tear apart|find (?:the )?holes in|how (?:does|could|will) this fail)\s*(?:my |this |the )?(?:plan|idea|proposal)?\s*[:,]\s*(?P<plan>.{12,})")
def break_plan(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """Everything that must be true for a plan, the assumption most likely to sink it, how that would go, and a two-week test.

    Say, for example: "break my plan: quit in March and sell sensor kits to colleges".

    Args:
        ar (Any): Ares.
        text (str): The request.
        m (dict): ``plan``.

    Returns:
        tuple[str, dict]: The weak points in order, the test and the one change.
    """
    plan = m.get("plan") or text
    d = must(f"Find how this plan fails. Criticise the plan, never the person, and give no compliments.\n{fence(plan, 'the plan', 5000)}\n"
             "List 5 to 8 things that all have to be true for it to work. For each: wrong = how likely it is to be wrong (1 to 5), hurt = how badly that would hurt (1 to 5), and why. "
             "Then it is a year from now and the plan failed: tell what happened in at most 90 words, starting from the most dangerous of them. "
             "Then a cheap test of that one that fits into 14 days, with a result you can count that means go, and one that means stop. End with the one change that makes the plan stronger.\n"
             'Form: {"assumptions": [{"what": "...", "wrong": 4, "hurt": 5, "why": "..."}], "story": "...", "test": "...", "go": "...", "stop": "...", "cost": "...", "change": "..."}',
             lambda x: len(x["assumptions"]) >= 3 and all(a["what"] for a in x["assumptions"]) and x["test"] and x["go"] and x["stop"], "Attacking a plan")
    rows = sorted(({"what": str(a["what"]), "wrong": _grade(a.get("wrong")), "hurt": _grade(a.get("hurt")), "why": str(a.get("why") or "")} for a in d["assumptions"][:8]), key=lambda a: -a["wrong"] * a["hurt"])
    until = ar._journal_today() + timedelta(days=14)
    book("ares").add("plan_test", plan[:80], assumption=rows[0]["what"], test=str(d["test"]), go=str(d["go"]), stop=str(d["stop"]), until=until.isoformat())
    lines = ["It works only if all of this is true, the most dangerous first (likely to be wrong x how much it hurts):"]
    lines += [f"{i}. {a['what']} ({a['wrong']} x {a['hurt']} = {a['wrong'] * a['hurt']})" + (f": {a['why']}" if a["why"] else "") for i, a in enumerate(rows, 1)]
    lines += [f"A year from now: {d.get('story') or '-'}", f"Test number 1 by {until.day} {until:%B}: {d['test']}" + (f" (cost: {d['cost']})" if d.get("cost") else ""), f"Go if: {d['go']}", f"Stop if: {d['stop']}",
              f"The one change that would help most: {d.get('change') or '-'}", "The marks are a model's judgement, so change any you know better. Fix \"go\" and \"stop\" before you begin, not after."]
    return "\n".join(lines), {"assumptions": rows, "test": d["test"], "go": d["go"], "stop": d["stop"], "until": until.isoformat()}


# ------------------------------------------------------------------ the journal
_PARTS = (("rejected", "what you turned down", r"(?:over|instead of|rather than|not)\s+"), ("reason", "why", r"because(?: of)?\s+"), ("expected", "what you expect", r"(?:i )?expect(?:ing)?\s+"),
          ("by", "by when", r"by\s+"), ("sure", "how sure you are, in percent", r""))


def parse_entry(q: str, today: date) -> dict:
    """Read "chose A over B because C, expect D by 1 June, 70% sure, type career".

    Args:
        q (str): The entry.
        today (date): The day that counts as today.

    Returns:
        dict: ``chose``, ``rejected``, ``reason``, ``expected``, ``by`` (ISO), ``sure`` (0 to 1 or None) and ``type``.
    """
    t = " " + " ".join(q.split()) + " "
    out: dict[str, Any] = {"rejected": "", "reason": "", "expected": "", "by": "", "sure": None, "type": ""}
    if k := re.search(r"[,;.]?\s*(?:and )?(?:i(?:'m| am) )?(?:about )?(\d{1,3})\s*(?:%|percent)(?: (?:sure|confident|certain))?(?: that)?", t, re.I):
        out["sure"] = min(1.0, int(k[1]) / 100)
        t = t.replace(k[0], " , ", 1)
    if k := re.search(r"[,;.]?\s*(?:type|kind|about)\s*[:=]?\s*([\w-]+)\s*$", t, re.I):
        out["type"] = k[1].lower()
        t = t[:k.start()]
    marks = [(k.start(), k.end(), name) for name, _, rx in _PARTS if rx for k in [re.search(rf"[,;.]?\s\b{rx}", t, re.I)] if k]
    if (b := next((x for x in marks if x[2] == "by"), None)) and coming(t[b[1]:b[1] + 30], today) is None:
        marks.remove(b)                                            # "by train" is no day
    marks.sort()
    ends = [a for a, _, _ in marks[1:]] + [len(t)]
    out["chose"] = re.sub(r"^\s*(?:i )?(?:chose|decided(?: to| on)?|picked|went with|will|am going to)\s+", "", t[:marks[0][0] if marks else len(t)], flags=re.I).strip(" ,;.")
    for (_, a, name), e in zip(marks, ends):
        words = t[a:e].strip(" ,;.")
        out[name] = (coming(words, today) or today).isoformat() if name == "by" else words
    return out


@SKILLS.add("ares_decision_entry", r"(?:log a decision|decision entry|journal (?:a |this )?decision)\s*:\s*(?P<q>.+)")
def decision_entry(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """Put a choice into the journal with what you turned down, why, what you expect, by when and how sure you are.

    Say, for example: "log a decision: chose the Pune offer over the masters because of the pay, expect a raise by 1 June, 70% sure, type career".

    Args:
        ar (Any): Ares.
        text (str): The request.
        m (dict): ``q``, the entry.

    Returns:
        tuple[str, dict]: The confirmation, and what the entry doesn't say.

    Raises:
        ValueError: When it isn't clear what you chose.
    """
    today = ar._journal_today()
    e = parse_entry(m.get("q") or text, today)
    if not e["chose"]:
        raise ValueError("What did you choose? Start with \"log a decision: chose ...\"")
    review = max(today + timedelta(days=_LOOK_BACK), date.fromisoformat(e["by"]) if e["by"] else today)
    did = int(ar._db.add_decision("manual", e["chose"][:300], json.dumps({"reason": e["reason"], "expected": e["expected"], "rejected": e["rejected"], "by": e["by"], "type": e["type"], "sure": e["sure"], "words": m.get("q") or text}, ensure_ascii=False)))
    ar._db.set_review(did, review.isoformat())
    ar.events.publish("decision_made", {"id": did, "topic": e["chose"][:300], "review_at": review.isoformat(), "kind": "manual"})
    gone = [ask for name, ask, _ in _PARTS if not e[name] and e[name] != 0.0]
    return (f"Decision {did} is in the journal: {e['chose']}. I won't change this entry, and I ask how it went around {review.day} {review:%B %Y}."
            + (f" It doesn't say {listed(gone)}. Without a percentage it can't count towards your judgement." if e["sure"] is None else f" It doesn't say {listed(gone)}." if gone else "")), {"id": did, "review_on": review.isoformat(), "entry": e, "missing": gone}


def _entry(row: dict) -> dict:
    """The details of a journal row.

    Args:
        row (dict): The row.

    Returns:
        dict: The fields; empty for an old entry without them.
    """
    try:
        d = json.loads(row.get("summary") or "{}")
        return d if isinstance(d, dict) else {}
    except ValueError:
        return {}


@SKILLS.add("ares_look_back", r"look back (?:at|on) (?:my )?decision(?: (?P<n>\d+)|s)", r"decision (?P<n2>\d+) (?:turned out|went)\s*:?\s*(?P<how>.+)")
def look_back(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your own words from back then first, and only then what really happened.

    Say, for example: "look back at decision 12", then "decision 12 turned out: right, the raise came, decided well but lucky".

    Args:
        ar (Any): Ares.
        text (str): The request.
        m (dict): ``n``, and ``how`` it went.

    Returns:
        tuple[str, dict]: The old entry with a question, or the record.

    Raises:
        ValueError: When there is no such entry, or it isn't clear whether you were right.
    """
    n = int(m.get("n") or m.get("n2") or 0)
    rows = [r for r in ar._db.recent(1000) if r.get("kind") == "manual"]
    if not n:
        today = ar._journal_today().isoformat()
        due = [r for r in rows if not r.get("outcome") and (r.get("review_at") or "9999")[:10] <= today]
        if not due:
            return "No decision is due for a look back.", {"due": []}
        n = int(due[-1]["id"])
    row = ar._db.get_decision(n)
    if not row:
        raise ValueError(f"There is no decision {n} in the journal")
    e = _entry(row)
    if not m.get("how"):
        then = [f"On {str(row.get('created_at') or '')[:10]} you wrote: \"{e.get('words') or row['topic']}\"."]
        if e.get("sure") is not None:
            then.append(f"You were {e['sure']:.0%} sure.")
        return " ".join(then) + f"\nWhat really happened? Say \"decision {n} turned out: right\" or \"wrong\", with what happened, whether you decided well, and whether luck helped or hurt.", {"id": n, "entry": e}
    how = m["how"]
    wrong = re.search(r"\b(?:wrong|not (?:right|as expected)|failed|didn't happen|did not happen|worse|no)\b", how, re.I)
    right = re.search(r"\b(?:right|as (?:i )?expected|came true|worked|happened|yes|better)\b", how, re.I)
    if bool(wrong) == bool(right) and not (wrong and wrong.start() < right.start()):          # type: ignore[union-attr]
        raise ValueError(f"Did what you expected happen? Begin with right or wrong: \"decision {n} turned out: wrong, ...\"")
    came = not wrong
    well = False if re.search(r"decided (?:badly|poorly)|(?:bad|poor|rushed|careless) (?:decision|call|choice|process)", how, re.I) else True if re.search(r"decided well|(?:good|sound|careful) (?:decision|call|choice|process)", how, re.I) else None
    luck = "bad" if re.search(r"\bunluck|bad luck|unlucky", how, re.I) else "good" if re.search(r"\bluck(?:y|ily)?\b", how, re.I) else ""
    ar._db.record_outcome(n, "success" if came else "failure", how[:500])
    book("ares").put("look_back", str(n), came_true=came, well=well, luck=luck, sure=e.get("sure"), type=e.get("type") or "", words=how, day=ar._journal_today().isoformat())
    word = {(True, "good"): "It came true with help from luck, so don't take it as proof of the method.", (False, "bad"): "It failed, but bad luck had a part in it."}.get((came, luck), "")
    if well is True and not came:
        word = (word + " A sound decision can still end badly; keep the way you made it.").strip()
    elif well is False and came:
        word = (word + " It ended well although you say you decided badly; the next one may not.").strip()
    left = _ENOUGH - sum(r.get("sure") is not None for r in book("ares").all("look_back"))
    return f"Recorded for decision {n}: {'as you expected' if came else 'not as you expected'}. {word}".strip() + (f" {plural(left, 'more finished entry', 'more finished entries')} with a percentage, and I can say how good your judgement is." if left > 0 else " Ask \"how good is my judgement\"."), {"id": n, "came_true": came, "well": well, "luck": luck}


def calibration(rows: list[dict]) -> dict:
    """How sure somebody was against how often they were right.

    Args:
        rows (list[dict]): ``sure`` (0 to 1), ``came_true`` and ``type``.

    Returns:
        dict: ``sure`` and ``right`` on average, ``gap``, ``brier`` (0 is perfect, 0.25 is guessing), ``types`` and ``bands``.
    """
    def one(part: list[dict]) -> dict:
        """The averages of some entries.

        Args:
            part (list[dict]): They.

        Returns:
            dict: ``n``, ``sure``, ``right`` and ``gap``.
        """
        s, r = sum(x["sure"] for x in part) / len(part), sum(bool(x["came_true"]) for x in part) / len(part)
        return {"n": len(part), "sure": s, "right": r, "gap": s - r}
    types, bands = defaultdict(list), defaultdict(list)
    for r in rows:
        types[r.get("type") or "other"].append(r)
        bands["90% and more" if r["sure"] >= 0.9 else "70 to 89%" if r["sure"] >= 0.7 else "50 to 69%" if r["sure"] >= 0.5 else "under 50%"].append(r)
    return {**one(rows), "brier": sum((r["sure"] - bool(r["came_true"])) ** 2 for r in rows) / len(rows), "types": {k: one(v) for k, v in types.items()}, "bands": {k: one(v) for k, v in bands.items()}}


@SKILLS.add("ares_judgement", r"how (?:good|reliable|accurate) is my judge?ment", r"(?:where|when) is my judge?ment (?:off|wrong|weak)", r"(?:show|check) my (?:decision )?calibration")
def judgement(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """How sure you were against how often you were right, by type of decision, with one pattern as a rule.

    Say, for example: "how good is my judgement".

    Args:
        ar (Any): Ares.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The comparison.

    Raises:
        ValueError: With fewer than ten finished entries.
    """
    rows = [r for r in book("ares").all("look_back") if r.get("sure") is not None]
    if len(rows) < _ENOUGH:
        raise ValueError(f"{plural(len(rows), 'finished entry has', 'finished entries have')} a percentage so far. From {_ENOUGH} on a pattern means something")
    c = calibration(rows)
    lines = [f"Over {c['n']} decisions you were {c['sure']:.0%} sure on average and right {c['right']:.0%} of the time."]
    lines += [f"- {k}: {v['n']} entries, {v['sure']:.0%} sure, {v['right']:.0%} right" for k, v in sorted(c["types"].items(), key=lambda x: -x[1]["n"])]
    big = max(((k, v) for k, v in c["types"].items() if v["n"] >= 3), key=lambda x: abs(x[1]["gap"]), default=None)
    where, g = (f"about {big[0]}" if big and big[0] != "other" else "", big[1]) if big and abs(big[1]["gap"]) > abs(c["gap"]) else ("", c)
    if g["gap"] > 0.1:
        rule = f"when a decision is {where}, " if where else ""
        lines.append(f"The pattern: too sure{' ' + where if where else ''}, by {g['gap'] * 100:.0f} points. Rule for next time: {rule}take {round(g['gap'] * 100, -1):.0f} points off your first number, and write down one thing that would prove you wrong.")
    elif g["gap"] < -0.1:
        lines.append(f"The pattern: not sure enough{' ' + where if where else ''}, by {-g['gap'] * 100:.0f} points. Rule for next time: when you've done the work, decide sooner and go with it.")
    else:
        lines.append("Your percentages fit what happened. Keep making them the same way.")
    luck = sum(r.get("luck") == "good" and bool(r["came_true"]) for r in rows)
    if luck:
        lines.append(f"{luck} of those you got right with luck, by your own account.")
    lines.append(f"With {c['n']} entries this can still be chance; it gets firmer as you add more.")
    return "\n".join(lines), c


# ------------------------------------------------------------------ deals
_FIELDS = {"problem": r"problem|need|pain", "budget": r"budget", "signer": r"signs|signer|decides|decision maker", "next": r"next(?: (?:step|meeting))?", "contact": r"contact|person|mail|email", "stage": r"stage"}
_CLOSED = {"won": "won", "lost": "lost", "closed": "lost", "dead": "lost", "open": "open"}


@SKILLS.add("ares_deal_set", r"(?:new |add (?:a )?|update (?:the )?)?deal (?:with |for )?(?P<name>[^:]{2,60}?)\s*:\s*(?P<q>.+)", r"(?:the )?deal (?:with |for )?(?P<name2>.{2,60}?) (?:is|was) (?P<s>won|lost|closed|dead|open)")
def deal_set(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """Add an open deal or what you learned about it, or say that it is won or lost.

    Say, for example: "deal with Acme Pumps: 4 lakh, contact priya@acme.example, problem: seals fail, budget: approved, next: 12 January".

    Args:
        ar (Any): Ares.
        text (str): The request.
        m (dict): ``name`` with ``q``, or ``name2`` with ``s``.

    Returns:
        tuple[str, dict]: What is known and what is missing.

    Raises:
        ValueError: When a deal to close isn't there.
    """
    b, today = book("ares"), ar._journal_today()
    if m.get("s"):
        r = b.one("deal", m["name2"])
        if r is None:
            raise ValueError(f"I have no deal with {m['name2']}")
        b.change(r["id"], state=_CLOSED[m["s"].lower()], ended=today.isoformat())
        return f"The deal with {r['name']} is {_CLOSED[m['s'].lower()]}.", {"id": r["id"]}
    name, q = m["name"].strip(), m["q"]
    had = b.one("deal", name) or {}
    new: dict[str, Any] = {}
    for part in re.split(r"\s*[,;]\s*(?!\d{2,3}\b)", q):
        for key, rx in _FIELDS.items():
            if k := re.match(rf"(?:{rx})\s*[:=]?\s+(.+)|(?:{rx})\s*[:=]\s*(.+)", part, re.I):
                words = (k[1] or k[2]).strip()
                if key == "next":
                    d = coming(words, today)
                    new[key] = d.isoformat() if d else words
                else:
                    new[key] = words
                break
        else:
            v = number(part)
            if v and not re.search(r"@", part):
                new["value"] = v
            elif part.strip():
                new["notes"] = "; ".join(x for x in (had.get("notes"), part.strip()) if x)[-600:]
    b.put("deal", had.get("name") or name, **{**{"state": "open", "since": today.isoformat()}, **{k: v for k, v in had.items() if k not in ("id", "name", "made", "changed")}, **new})
    r = b.one("deal", name) or {}
    gone = [w for k, w in (("contact", "who your contact is"), ("problem", "the problem"), ("budget", "the budget"), ("signer", "who signs"), ("next", "the next meeting")) if not r.get(k)]
    return f"Deal with {r.get('name')} saved." + (f" I don't know {listed(gone)} yet." if gone else " Everything important is known."), {"deal": r, "missing": gone}


def judge(deal: dict, mails: Optional[list], events: Optional[list], today: date) -> dict:
    """The risk of a deal from what the buyer did.

    Args:
        deal (dict): The deal.
        mails (Optional[list]): Mail with them, newest first; None when it can't be read.
        events (Optional[list]): Coming calendar events; None when they can't be read.
        today (date): The day that counts as today.

    Returns:
        dict: ``risk`` (0 to 100), ``signs`` (what they did), ``gaps`` (what isn't known), ``quiet`` (days since they last wrote, or None), ``over`` (whether it looks finished) and ``read`` (whether the mail could be read).
    """
    risk, signs, gaps, over, quiet = 0, [], [], False, None
    if mails is not None:
        theirs = [r for r in mails if not r["mine"]]
        if theirs:
            quiet = (today - date.fromisoformat(theirs[0]["day"])).days
            signs.append(f"last wrote {plural(quiet, 'day')} ago" if quiet else "wrote today")
            risk += 0 if quiet <= 5 else 12 if quiet <= 10 else 25 if quiet <= 21 else 40
            people = {r["who"].lower() for r in theirs}
            if len(people) > 1:
                signs.append(f"{len(people)} people of theirs are involved")
            else:
                risk += 8
            if any(re.search(r"(?:₹|rs\.?|inr|\$|€)\s*\d|\b\d+(?:\.\d+)?\s*(?:%|lakhs?|crores?|units|pcs|pieces|kg)", r["text"], re.I) for r in theirs):
                signs.append("they shared figures")
            if any(re.search(r"\b(?:not (?:interested|moving|going)|went with|another vendor|on hold|no budget|decided against)\b", r["text"], re.I) for r in theirs[:3]):
                risk, over = 95, True
                signs.append("they wrote that it isn't going ahead")
            pushes = sum(1 for r in mails if r["mine"] and r["day"] > theirs[0]["day"])
            over = over or quiet > 45 and pushes >= 2
            if pushes >= 2 and not over:
                risk += 10
                signs.append(f"{pushes} of your mails went unanswered")
        else:
            sent = len(mails)
            risk += 45 if sent else 30
            signs.append(f"never answered your {plural(sent, 'mail')}" if sent else "no mail with them in 90 days")
            over = sent >= 3 and (today - date.fromisoformat(mails[0]["day"])).days > 30
    nxt = str(deal.get("next") or "")
    booked = [e for e in events or [] if deal["name"].lower() in str(e.get("title") or "").lower()]
    if booked:
        signs.append(f"meeting on {str(booked[0]['start'])[:10]}")
    elif re.fullmatch(r"\d{4}-\d\d-\d\d", nxt) and nxt >= today.isoformat():
        signs.append(f"next step agreed for {nxt}")
    else:
        risk += 15
        gaps.append("the next meeting" + (f" (it was {nxt})" if nxt else ""))
    for k, w, r in (("problem", "the problem", 10), ("budget", "the budget", 10), ("signer", "who signs", 12)):
        if not deal.get(k):
            gaps.append(w)
            risk += r
    return {"risk": min(100, risk), "signs": signs, "gaps": gaps, "quiet": quiet, "over": over, "read": mails is not None}


def _move(d: dict, j: dict) -> tuple[str, str, str]:
    """What went wrong, what to do and what to write, without a model.

    Args:
        d (dict): The deal.
        j (dict): From ``judge``.

    Returns:
        tuple[str, str, str]: Cause, move and message.
    """
    name = str(d.get("contact") or "").partition("@")[0].split(".")[0].split(" ")[0].title() or "there"
    about = d.get("problem") or "what we discussed"
    if j["read"] and j["quiet"] is None:
        return "I see no word from them in 90 days, so there may be no real interest yet.", "Find out whether the problem is theirs at all.", f"Hi {name}, one short question: is {about} something you want to solve this year, or not a priority?"
    if (j["quiet"] or 0) > 10:
        return "They stopped answering; something else became more important, or your contact can't move it alone.", "Ask one question that can be answered in a line.", f"Hi {name}, is {about} still something you want solved this quarter? If the timing changed, just tell me when to come back to it."
    if any("signs" in g for g in j["gaps"]):
        return "You talk to someone who may not be able to decide.", "Get the person who signs into the next talk.", f"Hi {name}, so that this doesn't stall later: who else has to agree, and could they join our next call for 15 minutes?"
    if any("budget" in g for g in j["gaps"]):
        return "Nobody has said that there is money for it.", "Ask for a range before you do more work.", f"Hi {name}, before I go into detail: is there a budget for {about}, and roughly in what range?"
    return "There is no agreed next step, so nothing pulls it forward.", "Propose two times.", f"Hi {name}, shall we settle the next step for {about}? I have time on [day] or [day]."


@SKILLS.add("ares_deal_review", r"(?:review|check|rank|go through|coach me on) (?:all )?(?:my |the )?(?:open )?deals", r"which (?:of my )?deals? (?:is|are) (?:going cold|at risk|in danger|dying)")
def deal_review(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your open deals by risk, judged on what the buyers did, with a move and a message for the three weakest.

    Say, for example: "which deals are going cold".

    Args:
        ar (Any): Ares.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The ranking.

    Raises:
        ValueError: Without any open deal.
    """
    deals, today = [d for d in book("ares").all("deal") if d.get("state") == "open"], ar._journal_today()
    if not deals:
        raise ValueError("I know of no open deals. Tell me one: \"deal with Acme Pumps: 4 lakh, contact priya@acme.example, problem: seals fail, next: 12 January\"")
    events = ar.queries.ask("hermes", "upcoming_events", {"days": 14}, default=None)
    rows, blind = [], False
    for d in deals:
        mails = ar.queries.ask("hermes", "mail_with", {"who": d.get("contact") or d["name"], "days": 90}, default=None)
        blind = blind or mails is None
        rows.append((d, judge(d, mails, events, today), mails or []))
    rows.sort(key=lambda r: -r[1]["risk"])
    lines = [f"{i}. {d['name']}" + (f" ({d['value']:,.0f})" if d.get("value") else "") + f": risk {j['risk']}. " + (listed(j["signs"]).capitalize() + ". " if j["signs"] else "") + (f"Not known: {listed(j['gaps'])}." if j["gaps"] else "Problem, budget, signer and next step are known.") for i, (d, j, _) in enumerate(rows, 1)]
    for d, j, mails in rows[:3]:
        if j["risk"] < 25:
            continue
        if j["over"]:
            lines += [f"{d['name']} is finished, as far as I can see. Close it politely:", f"  \"Hi, I take it that this isn't the right time, so I'll close it on my side. If {d.get('problem') or 'the need'} comes up again, write to me any time.\""]
            continue
        why, move, say = _move(d, j)
        got = think(f"A sales deal is at risk. Deal: {json.dumps({k: d.get(k) for k in ('name', 'problem', 'budget', 'signer', 'next')}, ensure_ascii=False)}\nWhat the buyer did: {listed(j['signs'])}. Not known: {listed(j['gaps'])}.\n" + fence("\n".join(f"{r['day']} {'me' if r['mine'] else 'buyer'}: {r['text']}" for r in mails[:6]), "the mail with them")
                    + '\nForm: {"wrong": "what probably went wrong, one sentence", "move": "the one thing to do this week", "message": "under 60 words, friendly, ends with one question"}', lambda x: x["wrong"] and x["move"] and 5 < len(x["message"].split()) < 90) if mails else None
        if got:
            why, move, say = got["wrong"], got["move"], got["message"]
        lines += [f"{d['name']}: {why} This week: {move}", f"  \"{say}\""]
    if blind:
        lines.append("I couldn't read your mail for all of them, so those are judged only by what you told me.")
    lines.append("I leave out how hopeful your notes sound. Nothing was sent or changed.")
    return "\n".join(lines), {"deals": [{"name": d["name"], **j} for d, j, _ in rows]}
