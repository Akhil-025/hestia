"""
modules/hermes/skills.py

Hermes's deeper abilities: a brief before a meeting, and the promises made in recent email, by you and to you. Both
read only what Gmail and Google Calendar return for the search, and send nothing.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Any, Optional

from core.skills import Skills, listed, plural
from core.skills import day as coming

SKILLS = Skills("hermes")
_PROMISE = re.compile(r"\b(?:I'?ll|I will|I'm going to|I can (?:send|share|have|get|do)|I (?:shall|promise to)|let me (?:check|get back|look|send|find)|we'?ll|we will)\b(?:[^.!?\n]|\.(?=\d)){4,160}", re.I)
_ASK = re.compile(r"\b(?:can|could|would|will) you (?:please )?(?:[^.!?\n]|\.(?=\d)){4,160}\?|\bplease (?:send|share|confirm|review|let|find|provide|complete|fill|sign|submit|reply|check|bring|call|let me know|fill in)\b(?:[^.!?\n]|\.(?=\d)){2,160}", re.I)
_EMPTY = re.compile(r"\b(?:I'?ll|I will|we'?ll|we will) (?:be (?:there|happy|glad|in touch|out)|see you|miss|never|not|have to|need)", re.I)


def _need(he: Any) -> Any:
    """The Google connection.

    Args:
        he (Any): Hermes.

    Returns:
        Any: The connection.

    Raises:
        ValueError: If Google isn't connected.
    """
    if not he._is_ready():
        raise ValueError("Google isn't connected, so I can't see your email and calendar")
    from modules.hermes.hub import is_hub
    if is_hub(he._google) and not he._google.mail_ready():
        raise ValueError(he._google.why_not())
    return he._google


def _name(sender: str) -> str:
    """The person in an address line.

    Args:
        sender (str): Such as ``Priya Rao <priya@example.com>``.

    Returns:
        str: The name, or the address before the @.
    """
    m = re.match(r"\s*\"?([^\"<]+?)\"?\s*<", sender or "")
    return m[1].strip() if m else (sender or "someone").split("@")[0].strip()


def promises(text: str, today: date) -> list[dict]:
    """Promises and requests in one message, with a day when one is named.

    Args:
        text (str): The message or its preview.
        today (date): The day it was sent, for "by Friday".

    Returns:
        list[dict]: ``kind`` (``promise`` or ``request``), ``text`` and ``due``.
    """
    body = re.split(r"\n>|\bOn [A-Z][^\n]{5,80} wrote:|-{3,} ?Original", text or "")[0]
    out = []
    for kind, rx in (("promise", _PROMISE), ("request", _ASK)):
        for m in rx.finditer(body):
            s = " ".join(m[0].split()).strip(" ,;")
            if _EMPTY.match(s):
                continue
            when = re.search(r"\b(?:by|before|on|until|this|next|tomorrow|today|tonight|end of)\b.*", s, re.I)
            due = coming(when[0], today) if when else None
            out.append({"kind": kind, "text": s, "due": due.isoformat() if due else ""})
    return out


@SKILLS.add("hermes_commitments", r"what (?:did|have) i promise[d]?(?: (?:to )?(?:anyone|people|someone))?(?: (?:in|by|over) (?:my )?e?-?mails?)?(?: (?:this|last) (?:week|month))?", r"(?:show|list|find) (?:me )?(?:the |my )?(?:commitments|promises)(?: (?:in|from) my e?-?mails?)?", r"what (?:do|did) people (?:need|want|ask) (?:from|of) me(?: (?:in|by) e?-?mail)?")
def commitments(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Promises you made and requests waiting for you, from the last weeks of email.

    Say, for example: "what did I promise people by email".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: Both lists, the soonest first.
    """
    g, days = _need(he), 30 if "month" in text.lower() else 14
    mine = list(g.search_emails(f"in:sent newer_than:{days}d", max_results=40) or [])
    theirs = list(g.search_emails(f"in:inbox newer_than:{days}d -category:promotions -category:social", max_results=40) or [])
    today = datetime.now(he._tz).date()

    def gather(mails: list, kind: str) -> list[dict]:
        """One kind of entry from some mails.

        Args:
            mails (list): The messages.
            kind (str): ``promise`` or ``request``.

        Returns:
            list[dict]: The entries.
        """
        rows = []
        for e in mails:
            for p in promises(e.snippet, _sent(e.date) or today):
                if p["kind"] == kind:
                    rows.append({**p, "with": _name(e.sender), "subject": e.subject, "late": bool(p["due"]) and p["due"] < today.isoformat()})
        return sorted(rows, key=lambda r: (not r["due"], r["due"]))
    promised, asked = gather(mine, "promise"), gather(theirs, "request")
    if not promised and not asked:
        return f"I see no promises or open requests in the previews of your last {days} days of email.", {"promised": [], "asked": []}
    lines = []
    for head, rows, who in (("You said:", promised, False), ("Others asked you:", asked, True)):
        if rows:
            lines.append(head)
            for r in rows[:7]:
                d = date.fromisoformat(r["due"]) if r["due"] else None
                lines.append(_line(r, d, who))
    lines.append("I read message previews, so a promise further down a long email can be missing. \"Remind me ...\" keeps one from slipping.")
    return "\n".join(lines), {"promised": promised, "asked": asked}


def _line(r: dict, d: Optional[date], who: bool) -> str:
    """One entry in words.

    Args:
        r (dict): The entry.
        d (Optional[date]): When it is due.
        who (bool): Whether to name the person.

    Returns:
        str: One entry in words.
    """
    due = f", {'was ' if r['late'] else ''}due {d.day} {d:%b}" if d else ""
    return f"- {r['with'] + ': ' if who else ''}\"{r['text']}\" ({r['subject'] or 'no subject'}{due})"


def _sent(header: str) -> Optional[date]:
    """The day of a message.

    Args:
        header (str): Its date header.

    Returns:
        Optional[date]: The day.
    """
    from email.utils import parsedate_to_datetime
    try:
        return parsedate_to_datetime(header).date()
    except (TypeError, ValueError, IndexError):
        return None


@SKILLS.add("hermes_meeting_brief", r"(?:prepare|brief|prep) me (?:for|on|about) (?!(?:my |the |a )?(?:next )?(?:doctor|dentist|hospital|clinic|medical))(?:my |the )?(?:next )?(?P<what>.*?)\s*(?:meeting|call|appointment)(?: with (?P<who>.+?))?(?: (?:today|tomorrow))?", r"what (?:should|do) i (?:need to )?know (?:before|for) (?:my |the )?(?:next )?(?:meeting|call)(?: with (?P<who2>.+))?")
def meeting_brief(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """What you need before a meeting: when and where, recent mail with the people in it, and what is open between you.

    Say, for example: "prepare me for my meeting with Priya".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``what`` and ``who`` name the meeting; the next one when empty.

    Returns:
        tuple[str, dict]: What you need before a meeting: when and where, recent mail with the
            people in it, and what is open between you.
    """
    g, now = _need(he), datetime.now(he._tz)
    words = [w for w in re.findall(r"[\w.@-]{3,}", f"{m.get('what', '')} {m.get('who', '')} {m.get('who2', '')}".lower()) if w not in ("the", "next", "with", "today", "tomorrow", "and")]
    rows = [e for e in he._events_in_window(now, now + timedelta(days=14)) if "T" in str(e.start)]
    hit = [e for e in rows if all(w in f"{e.title} {e.description} {e.location}".lower() for w in words)] or [e for e in rows if any(w in f"{e.title} {e.description}".lower() for w in words)]
    if not hit:
        raise ValueError(f"I see no meeting {'about ' + ' '.join(words) + ' ' if words else ''}in the next two weeks")
    e = min(hit, key=lambda x: x.start)
    start = datetime.fromisoformat(str(e.start).replace("Z", "+00:00")).astimezone(he._tz)
    left = start - now
    lines = [f"{e.title}: {start:%A} {start.day} {start:%B} at {start:%H:%M}" + (f", in {plural(max(1, round(left.total_seconds() / 60)), 'minute')}" if left < timedelta(hours=2) else "") + (f", {e.location}" if e.location else "") + "."]
    if e.description:
        lines.append("Notes on the invitation: " + " ".join(re.sub(r"<[^>]+>", " ", e.description).split())[:400])
    people = list(dict.fromkeys(re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", f"{e.description} {e.title}")))[:4]
    who = m.get("who") or m.get("who2") or ""
    if who and not people:
        people = [he._resolve_recipient(who) or who]
    stop = {"meeting", "call", "with", "sync", "weekly", "monthly", "discussion", "review", "catch", "about", "and", "the", "for"}
    topic = [w for w in re.findall(r"[A-Za-z][\w-]{3,}", e.title) if w.lower() not in stop][:3]
    queries = [f"(from:{p} OR to:{p}) newer_than:60d" for p in people] + ([" ".join(topic) + " newer_than:60d"] if topic else [])
    seen: dict[str, Any] = {}
    for q in queries[:5]:
        for x in g.search_emails(q, max_results=6) or []:
            seen.setdefault(x.message_id, x)
    mails = sorted(seen.values(), key=lambda x: _sent(x.date) or date.min, reverse=True)[:6]
    if mails:
        lines.append("Recent mail:")
        lines += [f"- {_name(x.sender)}, {d.day if (d := _sent(x.date)) else ''} {d.strftime('%b') if d else ''}: {x.subject}. {' '.join(x.snippet.split())[:140]}" for x in mails]
        opened = [(x, p) for x in mails for p in promises(x.snippet, _sent(x.date) or now.date())]
        if opened:
            lines.append("Open points: " + "; ".join(f"{_name(x.sender)}: \"{p['text']}\"" for x, p in opened[:4]) + ".")
    else:
        lines.append("I found no recent mail about it.")
    after = sorted((x for x in rows if x.start > e.start and str(x.start)[:10] == str(e.start)[:10]), key=lambda x: x.start)
    if after:
        lines.append(f"After it: {after[0].title} at {str(after[0].start)[11:16]}.")
    return "\n".join(lines), {"event": e.title, "start": start.isoformat(), "mails": len(mails), "people": listed(people)}


from modules.hermes import triage_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(triage_skills.SKILLS.items)

from modules.hermes import promise_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(promise_skills.SKILLS.items)

from modules.hermes import day_skills, finds_skills, later_skills, mail_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(day_skills.SKILLS.items)
SKILLS.items.update(later_skills.SKILLS.items)
SKILLS.items.update(finds_skills.SKILLS.items)
SKILLS.items.update(mail_skills.SKILLS.items)
