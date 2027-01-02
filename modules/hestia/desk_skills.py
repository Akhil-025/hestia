"""
modules/hestia/desk_skills.py

What Hestia does herself at the desk: the few things today that only you can decide; a last check of finished work, which trusts
nobody's word; a look at her own mistakes that turns repeated corrections into rules; and the regular jobs that go with all of it.
Each module still does its own part; this file only asks them and puts the answers together.
"""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from typing import Any, Optional

from core import creative, documents
from core.book import book
from core.evidence import numbers, support
from core.local_files import pick
from core.skills import Skills, confirm, listed, plural
from core.think import think
from core.untrusted import fence
from modules.hestia.joint_skills import _mine

SKILLS = Skills("hestia")

# ------------------------------------------------------------------ only you can decide
_CHOICE = re.compile(r"\b(?:approve|approval|confirm|decide|decision|choose|which|accept|agree|sign|quote|offer|price|budget|resign|contract|deadline|extend|cancel|refund|permission|yes or no)\b", re.I)
_HAND = re.compile(r"\b(?:send|book|order|collect|print|scan|file|upload|format|copy|schedule|arrange|call|remind|update|clean|pick up|renew|submit|enter|compile|transcribe|deliver|buy)\b", re.I)
_PERSON = re.compile(r"\b(?:with|to|from|for|ask|tell|via|cc)\s+([A-Z][a-z]{2,}(?: [A-Z][a-z]+)?)")


def sort_day(mail: list, events: list, tasks: list, bills: list, promises: list, today: date) -> dict[str, list]:
    """Put what is on the desk into three piles.

    Args:
        mail (list): Mail that waits, from Hermes.
        events (list): Events of today and tomorrow, from Hermes.
        tasks (list): Open tasks, from Hermes.
        bills (list): Bills due, from Pluto.
        promises (list): Promises due, from Hermes.
        today (date): The day that counts as today.

    Returns:
        dict[str, list]: ``decide``, ``hand`` and ``wait``. A decision has ``what``, ``by``, ``else`` (what happens otherwise), ``advice`` and ``from``.
    """
    decide, hand, wait = [], [], []
    for r in mail:
        where = f"mail from {r['who']}, \"{r['subject']}\""
        if r["kind"] == "pay":
            decide.append({"what": f"Pay or question: {r['subject']}", "by": r["due"] or "no day given", "else": "A late fee, or the service stops.", "advice": "Check that you know the sender and the amount, then pay before the day.", "from": where, "mail": r, "rank": 7})
        elif _CHOICE.search(f"{r['subject']} {r['text']}") or r["due"] and r["due"] <= (today + timedelta(days=1)).isoformat() or r["score"] >= 8:
            decide.append({"what": f"{r['who']} wants: {r['why'].rstrip('.')}", "by": r["due"] or "no day given", "else": f"{r['who']} waits and may go on without you.", "advice": "Answer today, even if it is only to say when they'll hear from you.", "from": where, "mail": r, "rank": r["score"]})
        else:
            wait.append(where)
    timed = sorted((e for e in events if "T" in str(e.get("start"))), key=lambda e: str(e["start"]))
    for a, b in zip(timed, timed[1:]):
        if str(b["start"]) < str(a.get("end") or ""):
            decide.append({"what": f"\"{a['title']}\" and \"{b['title']}\" overlap", "by": f"{str(b['start'])[:10]} {str(b['start'])[11:16]}", "else": "You miss part of one, without a word to the people in it.", "advice": f"Move the one that fewer people came for; tell them before {str(a['start'])[11:16]}.", "from": "your calendar", "rank": 9})
    for t in tasks:
        name = f"\"{t['content']}\""
        old = (today - date.fromisoformat(t["due"])).days if t["due"] else 0
        if old > 6:
            decide.append({"what": f"{name} is {old} days overdue: do it, give it a real day, or drop it", "by": "today", "else": "It stays on the list and hides what matters.", "advice": "If it hasn't hurt so far, drop it." if t["priority"] < 3 else "Give it 30 minutes today.", "from": "your task list", "rank": 4 + t["priority"]})
        elif _HAND.search(t["content"]) and not _CHOICE.search(t["content"]) and (not t["due"] or t["due"] <= (today + timedelta(days=7)).isoformat()):
            who = _PERSON.search(t["content"])
            hand.append(f"{name}" + (f": ask {who[1]}, who is in it anyway" if who else ": no name is in it, so say who") + (f", due {t['due']}" if t["due"] else ""))
        elif t["due"] and t["due"] <= today.isoformat():
            decide.append({"what": f"When today you do {name}", "by": "today", "else": "It is late from tomorrow on.", "advice": "Put it into your first free hour.", "from": "your task list", "rank": 3 + t["priority"]})
        else:
            wait.append(f"{name}" + (f", due {t['due']}" if t["due"] else ""))
    for b in bills:
        decide.append({"what": f"Pay {b['name']}", "by": str(b.get("due") or "soon"), "else": "A late fee.", "advice": "Pay it now, it takes a minute.", "from": "your bills", "rank": 6})
    for p in promises:
        if p["by"] == "me":
            decide.append({"what": f"You told {p['who']} \"{p['text']}\": keep it or move it", "by": p["due"], "else": f"{p['who']} counts on it and hears nothing.", "advice": "Do it today, or write one line with a new day.", "from": "the promise log", "rank": 8})
        else:
            hand.append(f"{p['who']} still owes you \"{p['text']}\" ({p['due']}): a reminder is in the promise log")
    seen, out = set(), []
    for d in sorted(decide, key=lambda d: (-d["rank"], str(d["by"]))):
        if d["what"] not in seen:
            seen.add(d["what"])
            out.append(d)
    return {"decide": out, "hand": hand, "wait": wait}


@SKILLS.add("day_desk", r"what (?:do i have to|must i|should i|needs me to) decide(?: today| this morning)?", r"what (?:needs|is waiting for) my decision(?: today)?", r"(?:act|be) (?:as )?my chief of staff(?: (?:today|please))?")
def day_desk(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """One short page for the day: what only you can decide, what you can hand on, and what can wait, with drafts for the answers.

    Say, for example: "what needs my decision today".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The page.
    """
    _mine()
    q, today, blind = core.queries, date.today(), []

    def ask(module: str, name: str, params: dict, what: str) -> list:
        """A module's answer, noting when it can't give one.

        Args:
            module (str): The module.
            name (str): The question.
            params (dict): Its details.
            what (str): What is missing without it.

        Returns:
            list: The rows.
        """
        got = q.ask(module, name, params, default=None)
        if got is None:
            blind.append(what)
        return list(got) if isinstance(got, (list, tuple)) else []
    mail = ask("hermes", "mail_waiting", {"most": 15}, "mail")
    events = ask("hermes", "upcoming_events", {"days": 2}, "calendar")
    tasks = ask("hermes", "open_tasks", {}, "tasks")
    bills = q.ask("pluto", "bills_due", {"days": 2}, default=None) or []
    late = q.ask("hermes", "promises_due", {"days": 1}, default=None) or []
    piles = sort_day(mail, events, tasks, bills, late, today)
    gap = f" I couldn't see your {listed(blind)}, so something may be missing." if blind else ""
    if not piles["decide"] and not piles["hand"]:
        if len(blind) == 3:
            return "I can't tell: I couldn't see your mail, calendar or tasks. Connect Google and Todoist first (docs/API_KEYS.md).", {**piles, "status": "unreachable"}
        return "A quiet day: nothing needs your decision" + (f", {plural(len(piles['wait']), 'thing')} can wait" if piles["wait"] else "") + "." + gap, piles
    voice = q.ask("metis", "voice_profile", {}, default=None) or {}
    lines = ["Only you can decide:"] if piles["decide"] else ["Nothing needs your own decision today."]
    for i, d in enumerate(piles["decide"][:6], 1):
        lines += [f"{i}. {d['what']}", f"   By: {d['by']}. If you ignore it: {d['else']}", f"   I would: {d['advice']} ({d['from']})"]
        if d.get("mail") and i <= 3:
            r = d["mail"]
            got = think(f"Write a reply of at most 60 words that I can send after filling the blanks. Don't decide for me: where a choice is mine, write [yes/no] or [day].\n{voice.get('guide') or 'Friendly and short.'}\n" + fence(f"{r['subject']}\n{r['text']}", f"a mail from {r['who']}", 1500) + '\nForm: {"reply": "..."}', lambda x: 4 < len(str(x["reply"]).split()) < 110, most=300)
            if got:
                d["draft"] = str(got["reply"]).strip()
                lines.append(f"   Draft: \"{d['draft']}\"")
    if len(piles["decide"]) > 6:
        lines.append(f"And {len(piles['decide']) - 6} smaller ones.")
    if piles["hand"]:
        lines += ["You can hand on:"] + [f"- {x}" for x in piles["hand"][:5]]
    if piles["wait"]:
        lines += [f"Can wait: {'; '.join(piles['wait'][:4])}" + (f", and {len(piles['wait']) - 4} more" if len(piles["wait"]) > 4 else "") + "."]
    return "\n".join(lines) + f"\nI sent, accepted and booked nothing.{gap}", piles


# ------------------------------------------------------------------ the last check
_LINK = re.compile(r"https?://[^\s<>\"')\]]+")
_SUM = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?(?:\s*[-+*/x×÷]\s*\d[\d,]*(?:\.\d+)?)+)\s*=\s*(-?\d[\d,]*(?:\.\d+)?)(?!\s*[-+*/x×÷\d])")
_SHARE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(?:₹|rs\.?|\$|€)?\s*(\d[\d,]*(?:\.\d+)?)\s*(?:is|=|makes|comes to|equals)\s*(?:₹|rs\.?|\$|€)?\s*(\d[\d,]*(?:\.\d+)?)", re.I)
_NAMED = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]+(?: [A-Z][a-z]+)+\b|\b(?:19|20)\d\d\b|\b\d{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December)\b", re.M)


def _calc(expr: str) -> Optional[float]:
    """Work out a sum with the usual order of operations.

    Args:
        expr (str): Such as "12 + 3 x 4".

    Returns:
        Optional[float]: The result; None when it can't be worked out.
    """
    t = [x if x in "+-*/" else float(x) for x in re.findall(r"\d+(?:\.\d+)?|[-+*/]", expr.replace(",", "").replace("x", "*").replace("×", "*").replace("÷", "/"))]
    if len(t) % 2 == 0:
        return None
    for ops in ("*/", "+-"):
        i = 1
        while i < len(t):
            if t[i] in ops:
                a, o, b = t[i - 1], t[i], t[i + 1]
                if o == "/" and not b:
                    return None
                t[i - 1:i + 2] = [a * b if o == "*" else a / b if o == "/" else a + b if o == "+" else a - b]             # type: ignore[operator]
            else:
                i += 2
    return float(t[0])                                             # type: ignore[arg-type]


def _close(a: float, said: str) -> bool:
    """Whether a result fits what was written, to the digits written.

    Args:
        a (float): The result.
        said (str): The written figure.

    Returns:
        bool: True if so.
    """
    s = said.replace(",", "").strip()
    digits = len(s.partition(".")[2])
    return abs(a - float(s)) <= 0.5 * 10 ** -digits + 1e-9


def inspect(work: str, sources: list[tuple[str, str]], links: dict[str, str]) -> list[dict]:
    """Every checkable statement in some work, with a verdict.

    Args:
        work (str): The text.
        sources (list[tuple[str, str]]): Name and text of each source.
        links (dict[str, str]): Address to ``ok`` or what is wrong with it.

    Returns:
        list[dict]: ``item``, ``verdict`` (``pass``, ``fix`` or ``hold``) and ``why``.
    """
    out = [{"item": u, "verdict": "pass" if s == "ok" else "fix", "why": "it opens" if s == "ok" else s} for u, s in links.items()]
    plain = _LINK.sub("", work)
    for m in _SUM.finditer(plain):
        r = _calc(m[1])
        if r is not None:
            ok = _close(r, m[2])
            out.append({"item": f"{m[1].strip()} = {m[2]}", "verdict": "pass" if ok else "fix", "why": "worked out again" if ok else f"it makes {r:,.6g}"})
    for m in _SHARE.finditer(plain):
        r = float(m[1]) / 100 * float(m[2].replace(",", ""))
        ok = _close(r, m[3])
        out.append({"item": m[0], "verdict": "pass" if ok else "fix", "why": "worked out again" if ok else f"it makes {r:,.6g}"})
    for s in re.split(r"(?<=[.!?])\s+(?=[\"“'(]?[A-Z0-9])|\n+", plain):
        s = re.sub(r"^[\s#>*•-]+|\s+$", "", s)
        if len(s.split()) < 4 or s.endswith("?") or not (numbers(s) or _NAMED.search(s)) or _SUM.search(s) or _SHARE.search(s):
            continue
        if not sources:
            out.append({"item": s, "verdict": "hold", "why": "it gives no source"})
            continue
        score, quote, name = max((*support(s, t), n) for n, t in sources)
        lost = {n for n in numbers(s) if not any(abs(n - x) <= max(1e-9, abs(n) * 0.006) for x in numbers(quote))}
        if score >= 0.7:
            out.append({"item": s, "verdict": "pass", "why": f"{name}: \"{quote[:110]}\""})
            continue
        # The same statement without its figures: if a source says it with other figures, the work is wrong and not only unproven.
        bare, near, where = max((*support(re.sub(r"\d[\d,.]*\d|\d", "", s), t), n) for n, t in sources)
        if lost and bare >= 0.75 and numbers(near):
            out.append({"item": s, "verdict": "fix", "why": f"{where} says \"{near[:140]}\""})
        else:
            out.append({"item": s, "verdict": "hold", "why": "I find it in none of the sources" if score < 0.45 else f"{name} says only something close: \"{quote[:110]}\""})
    return out


@SKILLS.add("work_check", r"(?:check|inspect|proof) the (?:finished )?work (?:in |on )?(?P<f>\S.*?\.(?:docx|pdf|md|txt|html|odt|pptx)[\"”']?)(?: (?:against|with|from) (?P<s>.+?))?(?:[;,.]? i (?:had )?asked for\s*:?\s*(?P<a>.+))?", r"(?:quality|final) check\s*:\s*(?P<t>.+)")
def work_check(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """The last look before work leaves your desk: every figure, name, date and link traced to a source, sums done again, and the result compared with what you asked for.

    Say, for example: "check the finished work report.docx against data.pdf and notes.txt, I asked for a one-page summary of the tests".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``f`` the work, ``s`` the sources, ``a`` what you asked for; or ``t`` the text itself.

    Returns:
        tuple[str, dict]: The verdict, what must be repaired, and what I hold back.

    Raises:
        ValueError: When the work can't be found or holds nothing.
    """
    kinds = (".docx", ".pdf", ".md", ".txt", ".html", ".odt", ".pptx")
    p = pick(m["f"], kinds) if m.get("f") else None
    if m.get("f") and p is None:
        raise ValueError(f"I can't find {m['f']}. Give its name with the ending, or the full path in quotes")
    work, sources, gone = documents.read(p) if p else m.get("t") or "", [], []
    for x in re.split(r"\s*(?:,| and )\s*", m.get("s") or ""):
        if x.strip():
            s = pick(x, kinds)
            (sources.append((s.name, documents.read(s))) if s else gone.append(x))
    urls = list(dict.fromkeys(u.rstrip(".,;") for u in _LINK.findall(work)))
    links = core.queries.ask("prometheus", "link_state", {"urls": urls}, default=None) if urls else {}
    for u in [] if links is None else urls[:8]:                    # a cited page is a source too
        got = core.queries.ask("prometheus", "page_text", {"url": u}, default=None) if links.get(u) == "ok" else None
        if got and got.get("text"):
            sources.append((got.get("title") or u, got["text"]))
    rows = inspect(work, sources, links or {})
    if links is None:
        rows += [{"item": u, "verdict": "hold", "why": "I couldn't open links right now"} for u in urls]
    asked, short = (m.get("a") or "").strip(), []
    if asked:
        want = {w for w in re.findall(r"[a-z]{5,}", asked.lower()) if w not in {"about", "which", "please", "should", "their", "there", "would", "short", "write", "summary", "report", "words", "pages"}}
        short = sorted(w for w in want if w[:6] not in work.lower())
        size = re.search(r"\b(?:under|at most|max(?:imum)?|within)\s*(\d+) words", asked, re.I)
        if size and len(work.split()) > int(size[1]) * 1.05:
            rows.append({"item": "the length", "verdict": "fix", "why": f"{len(work.split())} words, you asked for {size[1]} at most"})
    fix, hold, ok = ([r for r in rows if r["verdict"] == v] for v in ("fix", "hold", "pass"))
    if not rows:
        return "There is no figure, name, date or link in it that I could check. Read it yourself for sense and tone.", {"rows": [], "status": "unknown"}
    lines = [f"{'Hold it back' if hold else 'Send it back for repair' if fix else 'It can go'}: {len(ok)} of {len(rows)} statements pass, {len(fix)} to repair, {len(hold)} on hold."]
    if fix:
        lines += ["To repair, by whoever made it:"] + [f"- {r['item'][:200]} ({r['why']})" for r in fix[:12]]
    if hold:
        lines += ["On hold until there is a source:"] + [f"- {r['item'][:200]} ({r['why']})" for r in hold[:12]]
    if short:
        lines.append(f"You asked for {asked[:120]}. I don't see {listed(short[:6])} in it.")
    if gone:
        lines.append(f"I couldn't find the source {listed(gone)}.")
    lines.append("I repaired nothing, because then nobody would have checked the repair. I compare words and figures; whether a source is right is for you.")
    return "\n".join(lines), {"rows": rows, "fix": len(fix), "hold": len(hold), "pass": len(ok), "missing": short}


# ------------------------------------------------------------------ learning from corrections
#: Cause -> how you say it, the rule, and what right looks like.
CAUSES: dict[str, tuple[str, str, str]] = {
    "too long": (r"\b(?:too long|shorter|in short|less text|briefly|be brief|cut it down|tl;?dr|just the answer|get to the point)\b", "Give the answer in the first sentence and stop after three, unless asked for more.", "one to three sentences"),
    "too short": (r"\b(?:too short|more detail|elaborate|explain more|longer|go deeper|that'?s not enough)\b", "Give the reason and one example with every explanation.", "the answer, why, and an example"),
    "wrong form": (r"\b(?:as (?:a )?(?:table|list|bullets?|steps)|in (?:a )?(?:table|list|bullets?|steps)|no (?:bullets?|tables?|headings?|emoji)|plain text|without (?:bullets?|tables?|emoji))\b", "Use the form that was asked for last time for the same kind of question.", "the same form as after the correction"),
    "wrong unit": (r"\b(?:in (?:rupees|inr|celsius|metric|si units?|km|mm|kg|lakhs?|crores?)|not (?:in )?(?:dollars|usd|fahrenheit|miles|inches|feet|pounds))\b", "Use rupees and metric units, and convert anything else.", "₹ and SI units"),
    "misunderstood": (r"\b(?:that'?s not what i (?:asked|meant|said|want(?:ed)?)|i (?:meant|said|asked)|not what i|you misunderstood|no,? i want|wrong (?:one|thing|module|app))\b", "When a request can mean two things, ask one short question before doing anything.", "one question first"),
    "wrong facts": (r"\b(?:that'?s (?:wrong|incorrect|false|not (?:true|right|correct))|you'?re wrong|wrong (?:number|figure|date|answer|name)|made (?:that|it) up|check (?:that|it) again)\b", "Name where a figure or fact comes from, and say \"I don't know\" when there is no source.", "the fact with its source"),
    "wrong tone": (r"\b(?:too formal|less formal|more formal|too casual|stop apologi[sz]ing|don'?t apologi[sz]e|no small talk|stop saying)\b", "Keep the tone of the user's own message, without apologies or small talk.", "the plain answer"),
    "wrong language": (r"\b(?:in (?:english|hindi|hinglish|marathi) (?:please|only)|(?:speak|answer|reply) (?:in )?(?:english|hindi|hinglish|marathi))\b", "Answer in the language of the question.", "the same language"),
}


def lessons(talk: list[dict]) -> list[dict]:
    """Corrections that came more than once, by cause.

    Args:
        talk (list[dict]): ``query``, ``response`` and ``intent``, oldest first.

    Returns:
        list[dict]: ``cause``, ``times``, ``rule``, ``right`` and ``cases`` (the task, the old answer and your correction), the most frequent first.
    """
    hits: dict[str, list[dict]] = defaultdict(list)
    for a, b in zip([{}, *talk], talk):
        said = str(b.get("query") or "")
        if a.get("response") and len(said.split()) <= 30:
            for cause, (rx, _, _) in CAUSES.items():
                # "In rupees" inside the first question of a kind is a wish, not a correction; it counts only as a follow-up.
                if re.search(rx, said, re.I) and (cause in ("misunderstood", "wrong facts") or len(said.split()) <= 9 or re.match(r"\W*(?:no|not|again|i said|too|please)\b", said, re.I)):
                    hits[cause].append({"task": str(a.get("query") or ""), "old": str(a["response"]), "said": said})
                    break
    return sorted(({"cause": c, "times": len(v), "rule": CAUSES[c][1], "right": CAUSES[c][2], "cases": v} for c, v in hits.items() if len(v) > 1), key=lambda r: -r["times"])


def rules_for_chat() -> str:
    """The rules you agreed to, for the prompt of a talk.

    Returns:
        str: One line each, or "".
    """
    try:
        rows = book("hestia").all("house_rule")
    except Exception:                                              # a talk must not fail because a file is locked
        return ""
    return "\n".join(f"- {r['name']}" for r in rows[-12:])


@SKILLS.add("coach_review", r"what (?:should|can|could) you learn from (?:my corrections|this week|your mistakes)", r"(?:review|go through) (?:my corrections|your mistakes)(?: (?:this|of the|from the past|from last) week)?", r"coach yourself")
def coach_review(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """What you corrected more than once in the past week, one short rule for each, tried on one of those tasks.

    Say, for example: "what should you learn from my corrections".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The rules, with before and after, and the exact change to my instructions.
    """
    _mine()
    talk = core.queries.ask("mnemosyne", "recent_talk", {"days": 7}, default=None)
    if talk is None:
        raise ValueError("I can't read our past week right now")
    found, b = lessons(talk), book("hestia")
    have = b.all("house_rule")
    if not found:
        return f"In {plural(len(talk), 'exchange')} this week you corrected nothing twice. Single slips I leave out.", {"rules": []}
    lines, offers = [], []
    for r in found[:4]:
        case = r["cases"][0]
        lines += [f"{r['cause'].capitalize()}, {r['times']} times. Rule: {r['rule']}", f"  Wrong: to \"{case['task'][:90]}\" I said \"{' '.join(case['old'].split())[:160]}\", and you said \"{case['said'][:90]}\"."]
        with creative.own_text():
            try:
                new = creative.write(f"Answer again and follow this rule strictly: {r['rule']}\nTask: {case['task']}\nThe old answer, which may use facts you need: {case['old'][:1500]}\nThe complaint about it: {case['said']}\nGive only the new answer.", most=400)[0]
            except ValueError:
                new = ""
        lines.append(f"  Right: \"{' '.join(new.split())[:240]}\"" if new else f"  Right would be: {r['right']}. (Without my language model I can't show it.)")
        same = next((h for h in have if h.get("cause") == r["cause"]), None)
        if same is None or same["name"] != r["rule"]:
            offers.append({"cause": r["cause"], "rule": r["rule"], "instead": same["name"] if same else ""})
    b.put("rule_offer", "last", offers=offers)
    lines.append("The change to my instructions:")
    lines += [f"{i}. " + (f"replace \"{o['instead']}\" with " if o["instead"] else "add ") + f"\"{o['rule']}\"" for i, o in enumerate(offers, 1)] if offers else ["none, because these rules are already in it; I have to keep them better."]
    idle = [h["name"] for h in have if h.get("cause") and h["cause"] not in {r["cause"] for r in found} and (datetime.now().timestamp() - h["made"]) > 60 * 86400]
    if idle:
        lines.append(f"Not needed for two months, so you could drop: {listed(idle[:3])}.")
    if offers:
        lines.append("Nothing is saved yet. Say \"adopt rule 1\" or \"adopt all rules\".")
    return "\n".join(lines), {"rules": [{k: r[k] for k in ("cause", "times", "rule")} for r in found], "offers": offers}


@SKILLS.add("coach_rules", r"(?P<do>adopt|keep) (?:rule (?P<n>\d+)|(?:all |the )+(?:new )?rules)", r"drop (?:house |your )?rule (?P<d>\d+)", r"(?:show|list|what are)(?: me)? your (?:house )?rules")
def coach_rules(core: Any, text: str, m: dict) -> Any:
    """Adopt a rule that I offered, drop one, or show those I follow when we talk.

    Say, for example: "adopt rule 1" or "show your rules".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``do`` with ``n``, or ``d``.

    Returns:
        Any: The rules, or a question first.

    Raises:
        ValueError: When there is no such rule.
    """
    _mine()
    b = book("hestia")
    have = b.all("house_rule")
    if m.get("do"):
        offers = (b.one("rule_offer", "last") or {}).get("offers") or []
        some = [offers[int(m["n"]) - 1]] if m.get("n") and 0 < int(m["n"]) <= len(offers) else [] if m.get("n") else offers
        if not some:
            raise ValueError("I have no such rule to offer. Ask \"what should you learn from my corrections\" first")
        if not m.get("sure"):
            return confirm("coach_rules", {"do": "adopt", **({"n": m["n"]} if m.get("n") else {})}, "I would follow this from now on when we talk:\n" + "\n".join(f"- {o['rule']}" for o in some) + "\n", "adopt " + plural(len(some), "rule"))
        for o in some:
            for h in have:
                if h.get("cause") == o["cause"]:
                    b.drop(h["id"])
            b.add("house_rule", o["rule"], cause=o["cause"])
        b.put("rule_offer", "last", offers=[o for o in offers if o not in some])
        return f"Adopted. I follow {plural(len(b.all('house_rule')), 'rule')} now; \"show your rules\" lists them.", {"adopted": [o["rule"] for o in some]}
    if m.get("d"):
        n = int(m["d"])
        if not 0 < n <= len(have):
            raise ValueError(f"There is no rule {n}")
        b.drop(have[n - 1]["id"])
        return f"Dropped: \"{have[n - 1]['name']}\".", {}
    if not have:
        return "I follow no rules from your corrections yet. Ask \"what should you learn from my corrections\".", {"rules": []}
    return "\n".join(f"{i}. {h['name']}" for i, h in enumerate(have, 1)), {"rules": [h["name"] for h in have]}


# ------------------------------------------------------------------ the regular jobs
_WEEKDAYS = ["mon", "tue", "wed", "thu", "fri"]
#: Name, module, what is said, when, and what it needs. An empty time means: only when you ask.
ROUTINES: tuple[tuple[str, str, str, dict, str], ...] = (
    ("morning decisions", "hestia", "what needs my decision today", {"at": "08:10", "days": _WEEKDAYS}, "Google and Todoist"),
    ("meeting briefs", "hermes", "brief me on today's external meetings", {"at": "08:20", "days": _WEEKDAYS}, "Google"),
    ("promise check", "hermes", "check my promise log", {"at": "16:40", "days": _WEEKDAYS}, "Google"),
    ("cash forecast", "pluto", "13 week cash forecast", {"at": "08:40", "days": ["mon"]}, "your balance, bills and unpaid invoices"),
    ("competitor watch", "prometheus", "what changed at my competitors", {"at": "09:10", "days": ["mon"]}, "at least one competitor to watch"),
    ("lead finder", "prometheus", "find leads", {"at": "09:20", "days": ["mon"]}, "what you sell and to whom"),
    ("deal review", "ares", "which deals are going cold", {"at": "09:30", "days": ["mon"]}, "your open deals"),
    ("evening lesson", "mnemosyne", "today's lesson", {"at": "20:10"}, "a course you started, and Ollama"),
    ("correction review", "hestia", "what should you learn from my corrections", {"at": "17:10", "days": ["fri"]}, "nothing"),
    ("career gap", "artemis", "which skill should i prove next to become {}", {"at": "18:10", "days": ["sun"]}, "your resume; say the role when you switch it on"),
    ("number check", "hephaestus", "what moved in {}", {"at": "08:50", "days": ["mon"]}, "a table; say its name when you switch it on"),
    ("customer voices", "metis", "analyse the customer feedback in {}", {"at": "09:40", "dates": [1]}, "a file with feedback; say its name when you switch it on"),
    ("decision look back", "ares", "look back at my decisions", {"at": "18:30", "days": ["sun"]}, "decisions in the journal"),
    ("contract review", "athena", "review the contract lease.pdf, I am the tenant", {}, "the file"),
    ("plan attack", "ares", "break my plan: ...", {}, "Ollama"),
    ("evidence", "prometheus", "weigh the evidence: ...", {}, "the internet, and Ollama for the verdict"),
    ("process guide", "metis", "write a procedure for ...: I open ..., then ...", {}, "notes or a recording"),
    ("content week", "orpheus", "make a week of posts from idea.m4a", {}, "a recording, and Ollama"),
    ("tested tool", "hephaestus", "build a tested tool that ...", {}, "Ollama, and Docker on Windows"),
    ("work check", "hestia", "check the finished work report.docx against data.pdf", {}, "the work and its sources"),
)
_DAY_WORDS = {"mon": "Monday", "tue": "Tuesday", "wed": "Wednesday", "thu": "Thursday", "fri": "Friday", "sat": "Saturday", "sun": "Sunday"}


def _times(when: dict) -> str:
    """A trigger in words.

    Args:
        when (dict): The trigger.

    Returns:
        str: Such as "Monday at 08:40".
    """
    if not when:
        return "when you ask"
    days = when.get("days")
    day = "weekdays" if days == _WEEKDAYS else listed([_DAY_WORDS[d] for d in days]) if days else f"day {listed(when['dates'])} of the month" if when.get("dates") else "every day"
    return f"{day} at {when['at']}"


def _flows(core: Any) -> Any:
    """The workflows, which run what is regular.

    Args:
        core (Any): Hestia's core module.

    Returns:
        Any: They, or None when the background services are off.
    """
    return getattr(getattr(core, "platform", None), "workflows", None)


@SKILLS.add("routine_list", r"(?:show|list|what are)(?: me)? (?:my |your |the )?(?:regular jobs|routines)", r"which routines (?:are (?:on|there)|do you have|can you do)")
def routine_list(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """The regular jobs by module, what to say for each, and which are on.

    Say, for example: "show my routines".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The list.
    """
    w = _flows(core)
    have = w.all() if w else {}
    by: dict[str, list[str]] = defaultdict(list)
    on = []
    for name, module, say, when, needs in ROUTINES:
        row = have.get(name)
        live = bool(row and not row["off"] and not row["problems"])
        if live:
            on.append(name)
        by[module].append(f"- {name}: \"{say.format('...')}\", {_times((row['doc'].get('when') or {}) if live else when)}" + (" (on)" if live else " (off)" if when else "") + f". Needs {needs}.")
    lines = [x for mod in dict.fromkeys(r[1] for r in ROUTINES) for x in [f"{mod.capitalize()}:", *by[mod]]]
    return "\n".join(lines) + "\nSwitch one on with \"turn on the routine cash forecast\", or \"... at 7:30\".", {"on": on, "all": [r[0] for r in ROUTINES]}


@SKILLS.add("routine_set", r"(?:turn|switch) (?P<s>on|off) (?:the |my )?routine (?P<n>.+?)(?: (?:for|with|from|as) (?P<x>.+?))?(?: at (?P<at>\d{1,2}(?:[:.]\d\d)?\s*(?:am|pm)?))?", r"(?:turn|switch) (?P<s2>on|off) (?:the |my )?(?P<n2>morning decisions|meeting briefs|promise check|cash forecast|competitor watch|lead finder|deal review|evening lesson|correction review|decision look back) routine(?: at (?P<at2>\d{1,2}(?:[:.]\d\d)?\s*(?:am|pm)?))?")
def routine_set(core: Any, text: str, m: dict) -> Any:
    """Let a regular job run by itself, or stop it. What comes out waits for you; nothing is sent.

    Say, for example: "turn on the routine cash forecast at 7:30" or "turn off the routine lead finder".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``s``, ``n``, ``at`` and ``x``, a role or file that the job needs.

    Returns:
        Any: A question first, then the confirmation.

    Raises:
        ValueError: When there is no such job, or something it needs is missing.
    """
    _mine()
    w = _flows(core)
    if w is None:
        raise ValueError("The background services aren't running, so nothing can run by itself")
    name = (m.get("n") or m.get("n2") or "").strip().lower()
    r = next((x for x in ROUTINES if x[0] == name), None) or next((x for x in ROUTINES if name and name in x[0]), None)
    if r is None:
        raise ValueError(f"I have no routine called {name}. \"Show my routines\" lists them")
    name, _, say, when, needs = r
    if (m.get("s") or m.get("s2") or "").lower() == "off":
        if name not in w.all():
            raise ValueError(f"The routine {name} isn't on")
        w.switch(name, False)
        return f"{name.capitalize()} no longer runs by itself.", {"on": False}
    if not when:
        raise ValueError(f"{name.capitalize()} needs something new each time, so it only runs when you ask: \"{say}\"")
    if "{}" in say:
        x = (m.get("x") or "").strip()
        if not x:
            raise ValueError(f"It needs {needs}. Like \"turn on the routine {name} for {'an equity analyst' if name == 'career gap' else 'sales.csv'}\"")
        say = say.format(x)
    at = _clock_time(m.get("at") or m.get("at2") or "") or when["at"]
    when = {**when, "at": at}
    intent = _reaches(say)
    doc = {"name": name, "about": f"Made by \"turn on the routine {name}\".", "when": when, "allow": ["EXTERNAL"] if intent.startswith("prometheus_") else [], "steps": [{"id": "found", "do": say}, {"tell": "{{found}}"}]}
    if not doc["allow"]:
        doc.pop("allow")
    if not m.get("sure"):
        writes = "It keeps its own notes of what it saw. " if name in ("promise check", "evening lesson", "competitor watch", "lead finder") else ""
        web = "It searches the web each time. " if intent.startswith("prometheus_") or name == "career gap" else ""
        return confirm("routine_set", {k: v for k, v in (("s", "on"), ("n", name), ("at", at), ("x", m.get("x"))) if v}, f"I would say \"{say}\" to myself {_times(when)} and tell you what comes out. {web}{writes}It sends, pays and deletes nothing.", f"turn on {name}")
    full = w.write(doc)
    w.approve(full)
    w.switch(full, True)
    return f"{name.capitalize()} runs {_times(when)}. It needs {needs}. \"Turn off the routine {name}\" stops it.", {"on": True, "when": when}


def _reaches(say: str) -> str:
    """Which ability a sentence of the list leads to.

    Args:
        say (str): The sentence.

    Returns:
        str: The intent, or "".
    """
    from core.skills import classify
    return classify(say) or ""


def _clock_time(t: str) -> str:
    """A time of day as "HH:MM".

    Args:
        t (str): Such as "7", "7.30", "7:30 pm".

    Returns:
        str: The time, or "" when there is none.
    """
    m = re.fullmatch(r"\s*(\d{1,2})(?:[:.](\d\d))?\s*(am|pm)?\s*", t or "", re.I)
    if not m:
        return ""
    h = int(m[1]) % 12 + 12 * (m[3].lower() == "pm") if m[3] else int(m[1])
    return f"{h:02d}:{int(m[2] or 0):02d}" if h < 24 and int(m[2] or 0) < 60 else ""
