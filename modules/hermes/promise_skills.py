"""
modules/hermes/promise_skills.py

The log of promises, yours and other people's, kept from email and notes; and a brief before each meeting with somebody from
outside. Both read message previews only. Reminders and answers are written out for you to use; nothing is sent.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Any

from core.book import book
from core.skills import Skills, listed, plural
from core.skills import day as coming
from core.think import think
from core.untrusted import fence

SKILLS = Skills("hermes")
_VAGUE = re.compile(r"\b(?:catch up|some ?time|soon(?!er)|one day|at some point|maybe|perhaps|might|let you know if|keep you posted|think about it|try to|see what|look forward|have a look when)\b", re.I)
_PROOF = re.compile(r"\b(?:attached|please find|here (?:is|are)|enclosed|as promised|i(?:'ve| have) (?:sent|shared|uploaded|paid|submitted|booked|updated|completed|finished)|(?:is|are) (?:now )?(?:done|ready|complete|paid|live)|sharing the)\b", re.I)
_FREE = frozenset("gmail.com googlemail.com outlook.com hotmail.com live.com yahoo.com yahoo.co.in yahoo.in icloud.com rediffmail.com proton.me protonmail.com zoho.com".split())
_COMMON = frozenset("the and you your for with that this will can have from are our was has its let send share get give make take back need would could should today tomorrow week next tonight friday monday tuesday wednesday thursday saturday sunday end before later evening morning".split())


def _address(line: str) -> str:
    """The first address in a header.

    Args:
        line (str): Such as ``Priya Rao <priya@example.com>``.

    Returns:
        str: In small letters, or "".
    """
    m = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", line or "")
    return m[0].lower() if m else ""


def _content(text: str) -> set[str]:
    """The words that say what a promise is about.

    Args:
        text (str): The sentence.

    Returns:
        set[str]: Words of four letters and more, without the usual ones, cut to six letters.
    """
    return {w[:6] for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in _COMMON}


def _topic(subject: str) -> str:
    """A subject without "Re:" and "Fwd:".

    Args:
        subject (str): The subject line.

    Returns:
        str: In small letters.
    """
    return re.sub(r"^(?:\s*(?:re|fwd?|aw)\s*:\s*)+", "", subject or "", flags=re.I).strip().lower()


def between(google: Any, who: str, days: int, most: int = 25) -> list[dict]:
    """Mail with one person or company, both ways.

    Args:
        google (Any): The Google connection.
        who (str): A name, address or domain.
        days (int): How far back.
        most (int): Messages each way. Defaults to ``25``.

    Returns:
        list[dict]: ``day``, ``mine``, ``who``, ``subject`` and ``text``, newest first.
    """
    from modules.hermes.skills import _name, _sent
    out = []
    word = f'"{who}"' if " " in who else who
    for mine, q in ((False, f"from:{word} newer_than:{days}d"), (True, f"in:sent to:{word} newer_than:{days}d")):
        for e in google.search_emails(q, max_results=most) or []:
            at = _sent(e.date)
            if at:
                out.append({"day": at.isoformat(), "mine": mine, "who": _name(getattr(e, "to", "") if mine else e.sender), "subject": e.subject, "text": " ".join(e.snippet.split())[:400]})
    return sorted(out, key=lambda r: r["day"], reverse=True)


# ------------------------------------------------------------------ the log
def found(mails: list, mine: bool, today: date) -> list[dict]:
    """Clear promises in some mails.

    Args:
        mails (list): The messages, all sent by you or all received.
        mine (bool): Whether you sent them.
        today (date): For mails without a readable date.

    Returns:
        list[dict]: ``by``, ``who``, ``text``, ``due``, ``subject``, ``mail`` and ``said`` (the day).
    """
    from modules.hermes.skills import _name, _sent, promises
    out = []
    for e in mails:
        at = _sent(e.date) or today
        for p in promises(e.snippet, at):
            if p["kind"] == "promise" and not _VAGUE.search(p["text"]) and not _PROOF.search(p["text"]):
                out.append({"by": "me" if mine else "them", "who": _name(getattr(e, "to", "") or "someone" if mine else e.sender), "address": _address(getattr(e, "to", "") if mine else e.sender),
                            "text": p["text"], "due": p["due"], "subject": e.subject, "mail": e.message_id, "said": at.isoformat()})
    return out


def proof(p: dict, mails: list) -> str:
    """A later mail that shows a promise was kept: from the one who made it, in the same thread or about the same thing.

    Args:
        p (dict): The promise.
        mails (list): Mail of the same side, sent or received.

    Returns:
        str: The passage with its day, or "".
    """
    from modules.hermes.skills import _sent
    about = _content(p["text"])
    for e in mails:
        at, other = _sent(e.date), _address(getattr(e, "to", "") if p["by"] == "me" else e.sender)
        hit = _PROOF.search(e.snippet)
        if at is None or not hit or e.message_id == p.get("mail") or at.isoformat() < p["said"] or p.get("address") and other != p["address"]:
            continue
        if about & _content(f"{e.subject} {e.snippet}") and (_topic(e.subject) == _topic(p.get("subject", "")) or len(about & _content(e.snippet)) >= min(2, len(about))):
            return f"\"{' '.join(e.snippet.split())[max(0, hit.start() - 40):hit.end() + 80].strip()}\" on {at.day} {at:%b}"
    return ""


def pressing(today: date, days: int = 2) -> list[dict]:
    """Open promises that are late or due soon.

    Args:
        today (date): The day that counts as today.
        days (int): How far ahead. Defaults to ``2``.

    Returns:
        list[dict]: The entries, the longest overdue first.
    """
    edge = (today + timedelta(days=days)).isoformat()
    rows = [r for r in book("hermes").all("promise") if r["state"] == "open" and r["due"] and r["due"] <= edge]
    return [{k: r[k] for k in ("id", "by", "who", "text", "due")} for r in sorted(rows, key=lambda r: r["due"])]


def note(r: dict, today: date) -> str:
    """A short message for a promise: a friendly reminder, or a word about your own.

    Args:
        r (dict): The promise.
        today (date): The day that counts as today.

    Returns:
        str: The text.
    """
    first = (r["who"].split() or ["there"])[0]
    due = date.fromisoformat(r["due"]) if r["due"] else None
    if r["by"] == "them":
        return f"Hi {first}, a quick check on this: you wrote \"{r['text'].rstrip('.')}\"." + (f" I had {due:%A} {due.day} {due:%B} in mind." if due else "") + " Is it still on track, or is there something you need from me?"
    late = bool(due and due < today)
    return f"Hi {first}, {'sorry, this is later than I said' if late else 'a short update'}: I told you \"{r['text'].rstrip('.')}\". " + ("You will have it by [day]." if late else "It is on its way and I'm keeping to that.")


@SKILLS.add("hermes_promise_log", r"(?:update|show|check|open)(?: me)? (?:my |the )?promise (?:log|list|keeper)", r"(?:which|what) promises are (?:due|late|open|overdue)(?: (?:now|soon|this week))?", r"who owes me something")
def promise_log(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Bring the log of promises up to date and show what is late or due in the next two days, with a note for each.

    Say, for example: "check my promise log".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: What is pressing, and the notes.
    """
    from modules.hermes.skills import _need
    g, today, b = _need(he), datetime.now(he._tz).date(), book("hermes")
    last = b.one("promise_run", "last")
    days = min(30, max(2, (today - date.fromisoformat(last["day"])).days + 1)) if last else 14
    sent, got = (list(g.search_emails(f"{box} newer_than:{days}d{more}", max_results=50) or []) for box, more in (("in:sent", ""), ("in:inbox", " -category:promotions -category:social")))
    have = {(r["by"], " ".join(r["text"].lower().split())) for r in b.all("promise")}
    fresh = 0
    notes = [{"by": "me", "who": "yourself", "address": "", "text": p["text"], "due": p["due"], "subject": "a note", "mail": "", "said": today.isoformat()}
             for n in he.queries.ask("mnemosyne", "recent_notes", {"limit": 20}, default=None) or [] for p in _promised(n, today)]
    for p in found(sent, True, today) + found(got, False, today) + notes:
        key = (p["by"], " ".join(p["text"].lower().split()))
        if key not in have:
            have.add(key)
            b.add("promise", p["who"], **{k: v for k, v in p.items() if k != "who"}, who=p["who"], state="open", proof="")
            fresh += 1
    kept = []
    for r in b.all("promise"):
        if r["state"] == "open" and (why := proof(r, sent if r["by"] == "me" else got)):
            b.change(r["id"], state="done", proof=why)
            kept.append((r, why))
    b.put("promise_run", "last", day=today.isoformat())
    due, open_ = pressing(today), [r for r in b.all("promise") if r["state"] == "open"]
    lines = []
    for head, by in (("You owe:", "me"), ("Owed to you:", "them")):
        rows = [r for r in due if r["by"] == by]
        if rows:
            lines.append(head)
            for r in rows[:6]:
                d = date.fromisoformat(r["due"])
                when = f"{plural((today - d).days, 'day')} late" if d < today else "due today" if d == today else f"due {d:%A}"
                lines += [f"{r['id']}. {r['who']}: \"{r['text']}\" ({when})", f"   Draft: {note(r, today)}"]
    if not due:
        lines.append("Nothing is late or due in the next two days.")
    if kept:
        lines.append("Marked as done, with the proof: " + "; ".join(f"{r['who']}, \"{r['text'][:60]}\": {w}" for r, w in kept[:4]) + ".")
    lines.append(f"{plural(fresh, 'new promise', 'new promises')}, {len(open_)} open in all" + (f", {sum(not r['due'] for r in open_)} of them without a day" if any(not r["due"] for r in open_) else "") + ". I read previews, so one further down a long mail can be missing. Say \"promise 3 is done\" or \"drop promise 3\". I sent nothing.")
    return "\n".join(lines), {"due": due, "new": fresh, "open": len(open_), "done": [r["id"] for r, _ in kept]}


def _promised(text: str, today: date) -> list[dict]:
    """Clear promises in a note.

    Args:
        text (str): The note.
        today (date): The day that counts as today.

    Returns:
        list[dict]: As ``promises`` gives them.
    """
    from modules.hermes.skills import promises
    return [p for p in promises(text, today) if p["kind"] == "promise" and not _VAGUE.search(p["text"])]


@SKILLS.add("hermes_promise_set", r"promise (?P<n>\d+) (?:is |was )?(?P<s>done|kept|finished|settled)", r"(?P<s2>drop|forget|delete|reopen) promise (?P<n2>\d+)", r"(?:log|add|note) (?:a |the )?promise\s*:\s*(?P<new>.+)")
def promise_set(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Mark a promise as done, drop it, or add one that wasn't in your mail.

    Say, for example: "promise 3 is done" or "log a promise: Asha sends the drawings by Friday".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``n`` with ``s``, or ``new``.

    Returns:
        tuple[str, dict]: A confirmation.

    Raises:
        ValueError: When there is no such entry.
    """
    b, today = book("hermes"), datetime.now(he._tz).date()
    if m.get("new"):
        k = re.match(r"(?:(?P<me>i|i'll|i will|me)\b|(?P<who>[A-Z][\w.]*(?: [A-Z][\w.]*)?))", m["new"], re.I if re.match(r"i\b|i'll|me\b", m["new"], re.I) else 0)
        mine = bool(k and k["me"])
        when = re.search(r"\b(?:by|before|on|until|tomorrow|today|tonight|next)\b.*", m["new"], re.I)
        due = coming(when[0], today) if when else None
        to = re.search(r"\bto ([A-Z][\w.]*(?: [A-Z][\w.]*)?)", m["new"])
        who = (to[1] if to else "someone") if mine else k["who"] if k else "someone"
        n = b.add("promise", who, by="me" if mine else "them", who=who, address="", text=m["new"], due=due.isoformat() if due else "", subject="", mail="", said=today.isoformat(), state="open", proof="")
        return f"Promise {n} is in the log" + (f", due {due.day} {due:%B}" if due else ", without a day") + ".", {"id": n}
    n, how = int(m.get("n") or m.get("n2") or 0), (m.get("s") or m.get("s2") or "").lower()
    r = next((r for r in b.all("promise") if r["id"] == n), None)
    if r is None:
        raise ValueError(f"There is no promise {n} in the log. \"Check my promise log\" shows the numbers")
    state = "dropped" if how in ("drop", "forget", "delete") else "open" if how == "reopen" else "done"
    b.change(n, state=state, proof="you said so" if state == "done" else "")
    return f"Promise {n}, \"{r['text']}\", is {state}.", {"id": n, "state": state}


# ------------------------------------------------------------------ meetings with people from outside
def outsiders(e: Any) -> list[tuple[str, str]]:
    """Who in a meeting isn't from your own organisation.

    Args:
        e (Any): The calendar event.

    Returns:
        list[tuple[str, str]]: Address and name; people with a free address count unless they are you.
    """
    people = list(getattr(e, "attendees", ()) or ())
    me = next((a for a, _, mine in people if mine), "")
    home = me.partition("@")[2].lower()
    home = "" if home in _FREE else home
    out = [(a.lower(), n) for a, n, mine in people if a and not mine and a.partition("@")[2].lower() != home]
    if not people:                                                 # an event you wrote yourself may name them in its text
        out = [(a.lower(), "") for a in dict.fromkeys(re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", f"{e.title} {e.description}"))]
    return out[:6]


def brief(he: Any, e: Any, now: datetime) -> list[str]:
    """One minute's reading about a meeting.

    Args:
        he (Any): Hermes.
        e (Any): The event.
        now (datetime): The time.

    Returns:
        list[str]: Lines; what is known and what is guessed are marked.
    """
    start = datetime.fromisoformat(str(e.start).replace("Z", "+00:00")).astimezone(he._tz)
    people = outsiders(e)
    names = [n or a.partition("@")[0].replace(".", " ").title() for a, n in people]
    lines = [f"{start:%H:%M} {e.title}, with {listed(names)}"]
    mails = sorted((r for a, _ in people[:4] for r in between(he._google, a, 90, 8)), key=lambda r: r["day"], reverse=True)
    today = now.date()
    said = [{**p, "by": "me" if r["mine"] else "them", "who": r["who"], "day": r["day"]} for r in mails for p in _promised(r["text"], date.fromisoformat(r["day"]))]
    asked = [r for r in mails if not r["mine"] and "?" in r["text"]]
    facts = []
    if mails:
        x = mails[0]
        lines.append(f"  Known: last mail on {date.fromisoformat(x['day']):%d %b} from {'you' if x['mine'] else x['who']}, \"{x['subject']}\". {plural(len(mails), 'mail')} in 90 days.")
        if said:
            lines.append("  Agreed: " + "; ".join(f"{'you' if p['by'] == 'me' else p['who']}: \"{p['text']}\"" for p in said[:3]) + ".")
            slips = [p for p in said if p["due"] and p["due"] < today.isoformat()]
            if slips:
                lines.append("  Check before you go in, the day has passed: " + "; ".join(f"{'your' if p['by'] == 'me' else p['who'] + chr(39) + 's'} \"{p['text']}\"" for p in slips[:3]) + ".")
        facts = [f"{r['day']} {'you' if r['mine'] else r['who']}: {r['subject']}. {r['text']}" for r in mails[:8]]
    else:
        lines.append("  Known: no mail with them in 90 days, so this is a first contact as far as I can see.")
        place = next((a.partition("@")[2] for a, _ in people if a.partition("@")[2] not in _FREE), "")
        for r in (he.queries.ask("prometheus", "web_results", {"q": place, "n": 3}, default=None) or [])[:2] if place else []:
            lines.append(f"  Public: {r['title']}. {r['snippet'][:160]} {r['url']}")
            facts.append(f"{r['title']}: {r['snippet']}")
    d = think(f"Prepare me for a meeting: \"{e.title}\". Notes: {e.description[:500]}\n" + fence("\n".join(facts) or "nothing", "our mail and public pages")
              + '\nUse only this. Form: {"they_care_about": "...", "i_want": "...", "hardest_question": "...", "answer": "...", "opening_question": "..."}. One short sentence each.', lambda x: bool(x["opening_question"] and x["hardest_question"])) if facts else None
    if d:
        lines += [f"  Guess, they care about: {d.get('they_care_about') or '-'}", f"  Guess, what you want from it: {d.get('i_want') or '-'}", f"  Hardest question: {d['hardest_question']} You could say: {d.get('answer') or '-'}", f"  Open with: {d['opening_question']}"]
    else:
        lines.append(f"  Hardest question to expect: {'their open one, ' + chr(34) + asked[0]['text'][:160] + chr(34) if asked else 'why this, and why now?'}")
        lines.append("  Open with: " + (f"\"Where do things stand on '{_topic(mails[0]['subject'])}' from your side?\"" if mails else "\"What would make this meeting worth your time?\""))
    return lines


@SKILLS.add("hermes_meetings_brief", r"(?:brief|prepare|prep) me (?:for|on|about) (?:all )?(?:of )?(?:my |today's |tomorrow's |the )+(?P<w>today|tomorrow)?(?: )?(?:external |outside |client |customer )?meetings(?: (?P<d>today|tomorrow))?", r"(?:my |the )?(?:external |outside |client )meetings? briefs?(?: for (?P<d2>today|tomorrow))?")
def meetings_brief(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """A one-minute brief for each of today's meetings with somebody from outside; internal ones are left out.

    Say, for example: "brief me on today's external meetings".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): Unused; "tomorrow" in the request moves it by a day.

    Returns:
        tuple[str, dict]: The briefs.
    """
    from modules.hermes.skills import _need
    _need(he)
    now = datetime.now(he._tz)
    day = now.date() + timedelta(days="tomorrow" in text.lower())
    a = max(now - timedelta(minutes=10), datetime.combine(day, datetime.min.time(), he._tz)) if day == now.date() else datetime.combine(day, datetime.min.time(), he._tz)
    rows = [e for e in he._events_in_window(a, datetime.combine(day + timedelta(days=1), datetime.min.time(), he._tz)) if "T" in str(e.start) and str(e.start)[:10] <= day.isoformat()]
    out = [e for e in sorted(rows, key=lambda e: str(e.start)) if outsiders(e)]
    word = "tomorrow" if day != now.date() else "today"
    if not out:
        return f"No meetings with people from outside {word}" + (f"; {plural(len(rows), 'internal one', 'internal ones')} left out." if rows else "."), {"meetings": [], "internal": len(rows)}
    lines = [x for e in out[:6] for x in brief(he, e, now)]
    if len(rows) > len(out):
        lines.append(f"{plural(len(rows) - len(out), 'internal meeting')} left out.")
    lines.append("\"Known\" is from your mail; \"Guess\" is mine.")
    return "\n".join(lines), {"meetings": [e.title for e in out], "internal": len(rows) - len(out)}
