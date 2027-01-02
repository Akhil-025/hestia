"""
modules/hermes/later_skills.py

What happens by the clock: a word before each appointment, mail that goes out later, mail that comes back to you, and standing rules for the
inbox. One thread looks at all of it.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Optional

from core.book import book
from core.skills import Skills, confirm, plural
from modules.hermes.day_skills import _when, clock, line, named
from modules.hermes.event_words import read_event
from modules.hermes.hub import is_hub
from modules.hermes.letters import PostError

logger = logging.getLogger(__name__)
SKILLS = Skills("hermes")
LEAD = 10                                                                # minutes before an appointment, unless you say otherwise
_TOO_LATE = 2 * 3600                                                     # a mail that missed its time by more than this waits for your word
_thread: Optional[threading.Thread] = None


def moment(text: str, now: datetime, morning: int = 9) -> Optional[datetime]:
    """A time to do something, from words.

    Args:
        text (str): Such as "tomorrow at 9" or "on Monday".
        now (datetime): The present time.
        morning (int): The hour when only a day is said. Defaults to ``9``.

    Returns:
        Optional[datetime]: The time; None when none is named.
    """
    f = read_event(text, now)
    if f.day is None and f.begin is None:
        return None
    from datetime import time as clock_time
    hour = f.begin or clock_time({"evening": 18, "afternoon": 14, "night": 20, "tonight": 20}.get((re.search(r"\b(evening|afternoon|night|tonight)\b", text, re.I) or [""])[0].lower(), morning))
    t = datetime.combine(f.day or now.date(), hour, now.tzinfo)
    return t + timedelta(days=1) if t <= now and f.day is None else t


def _said(t: datetime, now: datetime) -> str:
    """A time in a sentence.

    Args:
        t (datetime): The time.
        now (datetime): The present time.

    Returns:
        str: Such as ``tomorrow, Saturday 2 January, at 9 AM``.
    """
    n = named(t.date(), now.date())
    return f"{n[:1].lower() + n[1:] if n.startswith('To') else 'on ' + n}, at {clock(t)}"


# -- what the clock does -------------------------------------------------------------


def lead_for(e: Any) -> int:
    """How many minutes before an appointment you want to hear of it.

    Args:
        e (Any): The appointment.

    Returns:
        int: The minutes; 0 for never.
    """
    b = book("hermes")
    title = e.title.lower()
    own = next((r for r in b.all("lead") if r["name"] != "every" and all(w in title for w in r["name"].split())), None)
    every = b.one("lead", "every")
    return int((own or every or {"minutes": LEAD})["minutes"])


def reminders(he: Any, now: datetime, events: list[Any]) -> list[str]:
    """Appointments that begin soon, each told once.

    Args:
        he (Any): Hermes.
        now (datetime): The present time.
        events (list[Any]): What comes in the next hours.

    Returns:
        list[str]: What to tell you.
    """
    b, out = book("hermes"), []
    told = list((b.one("told", "events") or {"ids": []})["ids"])
    for e in events:
        s = _when(e.start, he._tz)
        if not isinstance(s, datetime):
            continue
        key, lead = f"{e.title}|{e.start}", lead_for(e)
        if lead and key not in told and timedelta(minutes=-2) <= s - now <= timedelta(minutes=lead, seconds=20):
            left = max(0, round((s - now).total_seconds() / 60))
            out.append(f"{e.title} {'begins now' if left < 1 else 'in ' + plural(left, 'minute')}" + (f", {e.location.splitlines()[0][:80]}" if e.location else "") + ".")
            told.append(key)
    if out:
        b.put("told", "events", ids=told[-200:])
    return out


def outbox(he: Any, now: float) -> list[str]:
    """Send the mail whose time has come. Each is marked before it goes, so a crash can't send it twice.

    Args:
        he (Any): Hermes.
        now (float): The time.

    Returns:
        list[str]: What to tell you.
    """
    b, out = book("hermes"), []
    for r in b.all("outbox"):
        if r["state"] == "sending" and now - float(r.get("tried") or 0) > 300:
            b.change(r["id"], state="unsure")
            out.append(f"I don't know whether your mail to {r['name']} went out, because I was interrupted. Look into your sent mail. I don't send it again by myself.")
        if r["state"] != "waiting" or float(r["due"]) > now:
            continue
        if now - float(r["due"]) > _TOO_LATE:
            b.change(r["id"], state="late")
            out.append(f"Your mail to {r['name']} should have gone out earlier, but I wasn't running. Say \"send it now\" or \"cancel the mail to {r['name']}\".")
            continue
        out.append(_send_row(he, r, now))
    return out


def _send_row(he: Any, r: dict, now: float) -> str:
    """Send one waiting mail.

    Args:
        he (Any): Hermes.
        r (dict): It.
        now (float): The time.

    Returns:
        str: How it went.
    """
    b = book("hermes")
    b.change(r["id"], state="sending", tried=now)
    try:
        answer = he._google.letter(r["answers"]) if r.get("answers") else None
        he._google.send(r["address"], r["subject"], r["body"], answer=answer, files=r.get("files") or None)
    except (PostError, OSError) as exc:
        tries = int(r.get("tries") or 0) + 1
        again = tries < 5 and "refused" not in str(exc)                      # no net just now: try again in five minutes
        b.change(r["id"], state="waiting" if again else "late", due=now + 300 if again else r["due"], tries=tries)
        return "" if again and tries > 1 else f"Your mail to {r['name']} didn't go out: {str(exc).rstrip('.')}." + (" I'll try again in five minutes." if again else " Say \"send it now\" to try again.")
    b.drop(r["id"])
    return f"Your mail to {r['name']} has gone out: {r['subject']}."


def snoozed(he: Any, now: float) -> list[str]:
    """Mail that you wanted to see again now.

    Args:
        he (Any): Hermes.
        now (float): The time.

    Returns:
        list[str]: What to tell you.
    """
    from modules.hermes.mail_skills import DESK
    b, out = book("hermes"), []
    for r in b.all("snooze"):
        if float(r["due"]) <= now:
            from modules.hermes.letters import Mail
            DESK.rows, DESK.letter, DESK.place, DESK.at = [Mail(r["mail"], r["name"], r["sender"], "", "")], None, 0, time.monotonic()
            out.append(f"You wanted to come back to this mail from {r['who']}: {r['name']}. Say \"open 1\".")
            b.drop(r["id"])
    return out


def tidy_up(he: Any) -> int:
    """Apply your standing rules to new mail.

    Args:
        he (Any): Hermes.

    Returns:
        int: How many mails were filed.
    """
    rules, n = book("hermes").all("rule"), 0
    if not rules or not he.mail_ready() or not he._google.can_modify_mailbox:
        return 0
    from modules.hermes.imap import when_of
    for r in rules:
        ids = [e.message_id for e in he._google.search_emails(f"in:inbox is:unread from:{r['address']} newer_than:7d", max_results=20) if when_of(e.date) >= float(r["since"]) - 60]
        if ids:
            n += he._google.change(ids, r["what"])
            book("hermes").change(r["id"], count=int(r.get("count") or 0) + len(ids))
    return n


def start_clock(he: Any) -> None:
    """Look at the clock every half minute, and at new mail every three. Only one such thread runs.

    Args:
        he (Any): Hermes.
    """
    global _thread
    if _thread is not None and _thread.is_alive() or not is_hub(getattr(he, "_google", None)):
        return

    def tell(lines: list[str], kind: str) -> None:
        """Bring something to you.

        Args:
            lines (list[str]): The sentences.
            kind (str): What it is about.
        """
        for x in lines:
            if x:
                he.events.publish("alert.raised", {"text": x, "urgency": "urgent" if kind == "appointment" else "high", "kind": kind})

    def run() -> None:
        """The work, for as long as Hestia runs."""
        from modules.hermes.mail_skills import look
        events: list[Any] = []
        at_events = at_mail = -1e9
        while True:
            try:
                now = datetime.now(he._tz)
                if time.monotonic() - at_events > 240 or he._google.changed:
                    he._google.changed = False
                    events, at_events = he._google.list_events_between(now - timedelta(minutes=5), now + timedelta(hours=26), 50), time.monotonic()
                tell(reminders(he, now, events), "appointment")
                tell(outbox(he, time.time()), "outbox")
                tell(snoozed(he, time.time()), "snoozed_mail")
                if time.monotonic() - at_mail > 180:
                    at_mail = time.monotonic()
                    tell(look(he, time.time())[:5], "new_mail")
                    tidy_up(he)
            except PostError:
                logger.info("No look at mail or calendar this time.")
            except Exception:
                logger.exception("Hermes's clock stumbled.")
            time.sleep(30)
    _thread = threading.Thread(target=run, name="hermes-clock", daemon=True)
    _thread.start()


# -- appointments ------------------------------------------------------------------------


_EACH = r"(?:(?:(?:my|every|each|all(?: my)?) )?(?:meetings?|appointments?|events?|calendar events?))"


@SKILLS.add("hermes_remind_before", rf"remind me (?:(?P<n>\d+|an?|half an) (?P<u>minutes?|mins?|hours?) )?before {_EACH}", r"remind me (?P<n2>\d+|an?|half an) (?P<u2>minutes?|mins?|hours?) before (?:my |the )?(?P<w>(?!(?:meetings|appointments|events)\b).+)", rf"(?P<off>(?:don't|do not|stop) remind(?:ing)? me (?:before|of|about)) {_EACH}")
def remind_before(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """How long before appointments you hear of them: ten minutes unless you change it, for all or for one.

    Say, for example: "remind me 15 minutes before every meeting".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``n`` and ``u``, the time; ``w`` one appointment; ``off`` to stop.

    Returns:
        tuple[str, dict]: How it is now.

    Raises:
        ValueError: When the appointment isn't found.
    """
    b = book("hermes")
    if m.get("off"):
        b.put("lead", "every", minutes=0)
        return "I no longer remind you before appointments. Say \"remind me before my meetings\" to have it back.", {"minutes": 0}
    n, u = (m.get("n") or m.get("n2") or str(LEAD)).lower(), (m.get("u") or m.get("u2") or "minutes").lower()
    minutes = max(1, min(1440, int((0.5 if n == "half an" else 1 if n in ("a", "an") else int(n)) * (60 if u.startswith("h") else 1))))
    start_clock(he)
    if m.get("w"):
        from modules.hermes.day_skills import find
        hit = find(he, m["w"], datetime.now(he._tz))
        if not hit:
            raise ValueError(f"I find no appointment called {m['w']}. Put it into the calendar first")
        b.put("lead", hit[0].title.lower(), minutes=minutes)
        return f"I'll remind you {plural(minutes, 'minute')} before \"{hit[0].title}\", {line(hit[0], he._tz).split(': ')[0]} {_said(_when(hit[0].start, he._tz), datetime.now(he._tz)).split(', at')[0] if 'T' in hit[0].start else ''}".rstrip() + ".", {"minutes": minutes}
    b.put("lead", "every", minutes=minutes)
    return f"I'll remind you {plural(minutes, 'minute')} before each appointment, while I'm running.", {"minutes": minutes}


# -- sending later --------------------------------------------------------------------------


def put_out(he: Any, d: dict, at: datetime) -> tuple[str, dict]:
    """Keep a mail until its time.

    Args:
        he (Any): Hermes.
        d (dict): ``to``, ``address``, ``subject``, ``body`` and perhaps ``answers`` and ``files``.
        at (datetime): When it goes.

    Returns:
        tuple[str, dict]: A confirmation.
    """
    now = datetime.now(he._tz)
    i = book("hermes").add("outbox", d["to"], address=d["address"], subject=d["subject"], body=d["body"], answers=d.get("answers", ""), files=d.get("files") or [], due=at.timestamp(), state="waiting")
    start_clock(he)
    return f"It goes to {d['to']} {_said(at, now)}. I must be running then. Until that, \"cancel the mail to {d['to']}\" stops it.", {"id": i, "due": at.isoformat()}


@SKILLS.add("hermes_send_later", r"send (?:it|this|that|this (?:e-?mail|mail)|that (?:e-?mail|mail)|the (?:e-?mail|mail|reply)) (?P<t>(?:tomorrow|today|tonight|on|at|in|next|this|after|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b.*)", r"send (?:it|the (?:late|waiting) (?:e-?)?mails?) now(?P<now>)")
def send_later(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Let the mail that I just read out to you go at another time; or send now what missed its time.

    Say, for example: "send it tomorrow at 9 am".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``t``, the time.

    Returns:
        tuple[str, dict]: When it goes.

    Raises:
        ValueError: When there is no such mail or time.
    """
    from modules.hermes.mail_skills import DESK, _post
    _post(he)
    if not m.get("t"):
        rows = [r for r in book("hermes").all("outbox") if r["state"] in ("late", "waiting")]
        late = [r for r in rows if r["state"] == "late"] or rows
        if not late:
            raise ValueError("No mail is waiting to go out")
        if len(late) > 1:
            raise ValueError("Several are waiting: " + ", ".join(f"to {r['name']}" for r in late) + ". Say \"cancel the mail to ...\" for those that shouldn't go, then again \"send it now\"")
        return _send_row(he, late[0], time.time()), {}
    d = DESK.draft
    if d is None or time.monotonic() - d["at"] > 900:
        raise ValueError("Which mail? Write it first, for example \"send an email to Raj saying good morning\", and when I read it to you say \"send it tomorrow at 9\"")
    now = datetime.now(he._tz)
    at = moment(m["t"], now)
    if at is None or at <= now:
        raise ValueError("When shall it go? For example, \"send it tomorrow at 9 am\"")
    DESK.draft = None
    return put_out(he, d, at)


@SKILLS.add("hermes_outbox", r"(?:what|which)(?: (?:e-?)?mails?)? (?:is|are) (?:still )?(?:waiting|scheduled|planned) to (?:go out|be sent)", r"(?:show|list)(?: me)?(?: my)? (?:scheduled|waiting|planned) (?:e-?)?mails?", r"(?P<stop>don't send|do not send|cancel|stop) (?:the |my )?(?:scheduled |waiting )?(?:e-?mail|mail|reply) to (?P<who>.+)")
def outbox_show(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Mail that goes out later, or stop one.

    Say, for example: "which mails are waiting to go out".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``stop`` and ``who``.

    Returns:
        tuple[str, dict]: The list, or that it was stopped.

    Raises:
        ValueError: When none fits.
    """
    b, now = book("hermes"), datetime.now(he._tz)
    rows = [r for r in b.all("outbox") if r["state"] != "sending"]
    if m.get("stop"):
        hit = [r for r in rows if m["who"].lower() in f"{r['name']} {r['address']}".lower()]
        if not hit:
            raise ValueError(f"No mail to {m['who']} is waiting")
        for r in hit:
            b.drop(r["id"])
        return f"Stopped. {plural(len(hit), 'mail')} to {m['who']} won't be sent.", {"stopped": len(hit)}
    if not rows:
        return "No mail is waiting to go out.", {"mails": []}
    return "Waiting to go out:\n" + "\n".join(f"- to {r['name']}, {_said(datetime.fromtimestamp(float(r['due']), he._tz), now)}: {r['subject']}" + ("" if r["state"] == "waiting" else " (missed its time; \"send it now\")" if r["state"] == "late" else " (I don't know whether it went)") for r in sorted(rows, key=lambda r: float(r["due"]))), {"mails": [r["subject"] for r in rows]}


# -- coming back to a mail ------------------------------------------------------------------


@SKILLS.add("hermes_snooze", r"(?:remind me (?:of|about)|snooze|bring back|show me again) (?P<it>(?:this|that|the) (?:e-?mail|mail|message)|it|this|that)(?: (?:again )?(?P<t>.+))?", r"remind me (?P<t2>.+?) (?:of|about) (?P<it2>(?:this|that|the) (?:e-?mail|mail|message))", check=lambda m: "mail" in (m.get("it") or m.get("it2") or "").lower() or _looking())
def snooze(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Bring the open mail back to you at another time.

    Say, for example: "remind me of this mail tomorrow at 9".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``t``, the time; tomorrow morning when left out.

    Returns:
        tuple[str, dict]: When it comes back.

    Raises:
        ValueError: When no mail is open or the time has passed.
    """
    from modules.hermes.mail_skills import _open
    from modules.hermes.skills import _name
    _, le = _open(he, {"it": "it"})
    now = datetime.now(he._tz)
    at = moment(re.sub(r"^(?:until|till|for)\s+", "", m.get("t") or m.get("t2") or "tomorrow"), now)
    if at is None or at <= now:
        raise ValueError("When? For example, \"remind me of this mail tomorrow at 9\"")
    book("hermes").add("snooze", le.subject, mail=le.id, sender=le.sender, who=_name(le.sender), due=at.timestamp())
    start_clock(he)
    return f"I'll bring \"{le.subject}\" back {_said(at, now)}.", {"due": at.isoformat()}


def _looking() -> bool:
    """Whether a mail is in front of you.

    Returns:
        bool: True if so.
    """
    from modules.hermes.mail_skills import DESK
    return DESK.fresh() and DESK.letter is not None


# -- standing rules ---------------------------------------------------------------------------


@SKILLS.add("hermes_mail_rule", r"(?:always|automatically|from now on,?) (?P<do>archive|star|flag|delete|bin|trash) (?:all |any |every )?(?:e-?)?mails? from (?P<who>.+)", r"(?:always|automatically|from now on,?) mark (?:all |any |every )?(?:e-?)?mails? from (?P<who2>.+?) (?:as )?read", r"(?:what|which)(?: are)?(?: my)? (?:e-?)?mail rules(?: do i have)?(?P<show>)", r"(?:show|list)(?: me)? my (?:e-?)?mail rules(?P<show2>)", r"(?P<off>stop|no longer|don't) (?:always |automatically )?(?:archiv(?:e|ing)|starr?(?:ing)?|mark(?:ing)?|fil(?:e|ing)) (?:the )?(?:e-?)?mails? from (?P<w>.+?)(?: as read)?")
def mail_rule(he: Any, text: str, m: dict) -> Any:
    """A standing rule for somebody's mail: archive it, star it or count it as read. It only touches new mail, and never bins any.

    Say, for example: "always archive mail from Flipkart".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``do`` and ``who``; ``off`` to end one.

    Returns:
        Any: A question, then that it holds; or the rules.

    Raises:
        ValueError: When it can't be done.
    """
    b = book("hermes")
    says = {"archive": "archive", "star": "star", "read": "mark as read"}
    if m.get("off"):
        hit = [r for r in b.all("rule") if m["w"].lower() in f"{r['name']} {r['address']}".lower()]
        if not hit:
            raise ValueError(f"There is no rule for mail from {m['w']}")
        for r in hit:
            b.drop(r["id"])
        return f"The rule for mail from {m['w']} is gone.", {}
    who = m.get("who") or m.get("who2") or ""
    if not who:
        rows = b.all("rule")
        return ("Your rules for new mail:\n" + "\n".join(f"- from {r.get('shown') or r['name']} ({r['address']}): {says[r['what']]}, {plural(int(r.get('count') or 0), 'mail')} so far" for r in rows) if rows else "You have no mail rules. Say, for example, \"always archive mail from Flipkart\"."), {"rules": len(rows)}
    from modules.hermes.mail_skills import _address, _post, _quoted
    g = _post(he)
    if (m.get("do") or "").lower() in ("delete", "bin", "trash"):
        raise ValueError(f"I don't bin mail unseen, because one wrong match would be lost. \"Always archive mail from {who}\" keeps it out of the inbox, and \"unsubscribe from {who}\" stops it")
    if not g.can_modify_mailbox:
        raise ValueError("I may only read there. Say \"connect google\" once and allow changes")
    what = {"archive": "archive", "star": "star", "flag": "star"}.get((m.get("do") or "").lower(), "read")
    address = m.get("address") or _address(who)
    if not address:
        rows = g.search_emails(f"from:{_quoted(who)} newer_than:365d", max_results=10)
        found = list(dict.fromkeys(_address(e.sender).lower() for e in rows if _address(e.sender)))
        if not found:
            raise ValueError(f"I find no mail from {who}, so I don't know the address")
        if len(found) > 1:
            raise ValueError(f"{who} writes from several addresses: {', '.join(found[:5])}. Say it with one of them")
        address = found[0]
    if not m.get("sure"):
        return confirm("hermes_mail_rule", {"who": who, "do": m.get("do", ""), "address": address, "raw_query": text}, f"From now on, {says[what]} every new mail from {address} without asking?", f"{says[what]} mail from {who}")
    b.put("rule", who.lower(), address=address, what=what, shown=who, since=time.time(), count=0)
    start_clock(he)
    return f"Done. I look every three minutes. \"Stop {'archiving' if what == 'archive' else 'marking' if what == 'read' else 'starring'} mail from {who}\" ends it.", {"address": address, "what": what}
