"""Hermes in daily use: mail that is opened, answered and filed; a calendar that works without Google; and honest words when something is missing."""
from __future__ import annotations

from datetime import datetime, timedelta
from email.message import EmailMessage
from email.utils import format_datetime
from zoneinfo import ZoneInfo

import pytest

from modules.hermes import event_words, hub, imap, letters, mail_skills
from modules.hermes.agenda import Agenda, occurrences, parse
from modules.hermes.engine import HermesEngine
from modules.hermes.letters import PostError

IST = ZoneInfo("Asia/Kolkata")


def mail(sender, subject, body, ago=10, files=(), **head):
    """A mail as it comes over the wire."""
    m = EmailMessage()
    m["From"], m["To"], m["Subject"], m["Date"], m["Message-ID"] = sender, "me@x.test", subject, format_datetime(datetime.now(IST) - timedelta(minutes=ago)), f"<{subject[:5].strip()}@x>"
    for k, v in head.items():
        m[k.replace("_", "-")] = v
    m.set_content(body)
    for n, d in files:
        m.add_attachment(d, maintype="application", subtype="octet-stream", filename=n)
    return m


class Box(imap.Mailbox):
    """A mailbox in memory. Its search is the translated one, looked up in the same words."""

    def __init__(self, mails):
        super().__init__("me@x.test", "p")
        self.mails, self.sent, self.changed, self.down = {str(i): m for i, m in enumerate(mails, 1)}, [], [], ""
        self.where = dict.fromkeys(self.mails, "INBOX")

    def search(self, query, most=10):
        if self.down:
            raise PostError(self.down)
        folder, words = imap.translate(query)
        out = []
        for i, m in self.mails.items():
            le = letters.read(m, i)
            ok = folder == "all" or (self.where[i] == "INBOX") == (folder == "inbox")
            for w in words:
                if w.startswith("OR "):                                # one of several words is enough
                    import re
                    pairs = re.findall(r'(FROM|TO|TEXT) "([^"]*)"', w)
                    ok = ok and any(v.lower() in {"FROM": le.sender, "TO": le.to, "TEXT": f"{le.subject} {le.text}"}[k].lower() for k, v in pairs)
                for key, text in (("FROM ", le.sender), ("TO ", le.to), ("SUBJECT ", le.subject), ("TEXT ", f"{le.subject} {le.text}")):
                    if w.startswith(key):
                        ok = ok and w[len(key):].strip('"').lower() in text.lower()
                if w == "UNSEEN":
                    ok = ok and (i, "read") not in self.changed
            if ok and self.where[i] != "Trash":
                out.append(letters.Mail(f"me@x.test|INBOX|{i}", le.subject, le.sender, " ".join(le.text.split())[:400], le.date, le.to, True))
        return sorted(out, key=lambda e: -imap.when_of(e.date))[:most]

    def letter(self, folder, uid):
        return letters.read(self.mails[uid], f"me@x.test|{folder}|{uid}")

    def change(self, folder, uids, what):
        for u in uids:
            self.changed.append((u, what))
            if what in ("trash", "archive"):
                self.where[u] = what.capitalize()
        return len(uids)

    def send(self, m):
        self.sent.append(m)


class Google:
    """A Google connection whose sign-in may have ended."""

    can_modify_mailbox = False

    def __init__(self, on=True):
        self.on, self.trouble, self.events = on, "" if on else "Your sign-in at Google has ended", []

    def is_authenticated(self):
        return self.on

    def end(self):
        self.on, self.trouble = False, "Your sign-in at Google has ended"

    def read_emails(self, max_results=5, unread_only=True):
        self.end()                                             # found out only while reading, as in real life
        return []

    search_emails = read_emails

    def list_events_between(self, a, b, max_results=50):
        return []

    def create_event(self, title, start_dt, end_dt=None, **k):
        self.events.append((title, start_dt))
        return True


@pytest.fixture
def he(tmp_path, monkeypatch):
    """Hermes with a mailbox and her own calendar."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mail_skills, "DESK", mail_skills._Desk())
    box = Box([mail("Raj Patil <raj@c.test>", "Stack data", "Hi,\nCan you please check the 0.65 V point by Friday?\nRaj\n\nOn Mon, 28 Dec 2026 at 10:00, Me <me@x.test> wrote:\n> old words", 30, [("data.csv", b"1,2"), ("run.exe", b"MZ"), ("../../up.txt", b"x")]),
               mail("Dr. Meera <meera@c.test>", "Thesis review", f"Your review is on 5 February {datetime.now(IST).year + 1} from 3 pm to 4 pm in Seminar Hall 2.", 60),
               mail("GitHub <noreply@github.com>", "Verify", "Verification code: 482913\n2026 GitHub", 5),
               mail("Shop <offers@shop.test>", "Sale 50% off", "Buy. unsubscribe", 90, List_Unsubscribe="<mailto:leave@shop.test?subject=out-1>"),
               mail("SBI Bank <a@sbi-login.xyz>", "Account suspended", "Your account is suspended. Click here to verify your account.", 95, List_Unsubscribe="<mailto:x@bad.test>")])
    h = HermesEngine(hub.Hub(None, [box], Agenda(str(tmp_path / "a.db"), "Asia/Kolkata")), timezone_name="Asia/Kolkata", store_path=str(tmp_path / "h.db"))
    h.box, h.downloads = box, str(tmp_path / "down")
    return h


@pytest.fixture(autouse=True)
def no_clock(monkeypatch):
    """The clock doesn't run beside the tests; they turn it by hand."""
    from modules.hermes import later_skills
    monkeypatch.setattr(later_skills, "start_clock", lambda h: None)


def say(h, text):
    """What she answers to a sentence; the intent is found by the fixed rules."""
    from core import everyday
    from core.skills import classify
    intent = classify(text) or (everyday.certain(text) or {}).get("intent")
    assert intent, f"not understood: {text}"
    h.last = h.handle_skill(intent, text) if hasattr(h, "handle_skill") else run(h, intent, {"raw_query": text})
    return h.last["response"]


def run(h, intent, entities):
    """Hand a request to Hermes as the orchestrator does."""
    from modules.hermes.skills import SKILLS
    return SKILLS.handle(h, intent, entities) if SKILLS.find(intent) else h.handle(intent, entities, {})


def yes(h):
    """Your yes to what she just asked."""
    assert h.last.get("needs_confirmation"), h.last
    h.last = run(h, h.last["confirm_intent"], {**h.last["confirm_entities"], "_confirmed": True})
    return h.last["response"]


def answer(h, text):
    """Your answer to a question for a detail."""
    d = h.last["data"]
    h.last = run(h, "create_event", {**d["slot_entities"], d["missing_slot"]: text})
    return h.last["response"]


# -- honest words -----------------------------------------------------------------------------

def test_an_ended_sign_in_is_never_no_mail(he):
    he._google = hub.Hub(Google(), [], he._google.agenda)
    r = say(he, "check my email")
    assert "sign-in at Google has ended" in r and "connect google" in r.lower() and "No unread" not in r and "clear" not in r
    assert "sign-in at Google has ended" in say(he, "find emails from Raj")


def test_a_mailbox_that_cant_be_reached_says_so(he):
    he.box.down = "I can't reach college right now"
    assert "can't reach college" in say(he, "check my email")


def test_one_working_mailbox_is_enough(he):
    he._google.google = Google(on=False)
    assert "Stack data" in say(he, "check my email")


def test_without_a_mailbox_she_says_how_to_connect_one(he):
    he._google = hub.Hub(None, [], he._google.agenda)
    assert "connect_mail.py" in say(he, "check my email") and "connect_mail.py" in say(he, "find emails from Raj")
    assert "nothing" in say(he, "what's on my calendar"), "the calendar needs no mailbox"


# -- mail --------------------------------------------------------------------------------------

def test_open_answer_and_keep_together(he):
    say(he, "check my email")
    r = say(he, "open 2")
    assert "0.65 V point" in r and "old words" not in r and "data.csv" in r
    r = say(he, "reply saying I will check it tonight")
    assert "raj@c.test" in r and "I will check it tonight." in r and not he.box.sent
    yes(he)
    m = he.box.sent[0]
    assert m["To"] == "raj@c.test" and m["Subject"] == "Re: Stack data" and m["In-Reply-To"] == "<Stack@x>"


def test_it_needs_something_in_front_of_you(he):
    from core.skills import classify
    for t in ("archive it", "open 2", "mark it as read", "save the attachments"):
        assert classify(t) is None, "without a mail in front of you these mean something else"


def test_attachments_stay_in_their_folder_and_programs_stay_out(he, tmp_path):
    r = say(he, "save the attachments from the email from Raj")
    got = sorted(p.name for p in (tmp_path / "down").iterdir())
    assert got == ["data.csv", "up.txt"] and "run.exe" in r and not (tmp_path.parent / "up.txt").exists()


def test_filing_asks_before_the_bin(he):
    say(he, "archive the email from Shop")
    assert ("4", "archive") in he.box.changed
    r = say(he, "delete the email from Raj")
    assert "bin" in r and ("1", "trash") not in he.box.changed
    yes(he)
    assert ("1", "trash") in he.box.changed


def test_sign_in_code(he):
    assert say(he, "what's the verification code").startswith("482913")


@pytest.mark.parametrize("text,code", [("Your OTP is 123456 for login", "123456"), ("Use code G-482913", "G-482913"), ("123 456 is your verification code", "123 456"), ("Invoice 20261 of 4500", None), ("Your code is valid in 2026", None), ("Security code: 7K2QX9", "7K2QX9")])
def test_codes(text, code):
    assert letters.code_in(text) == code


def test_leaving_a_list_but_not_for_fraud(he):
    say(he, "unsubscribe from Shop")
    assert not he.box.sent
    yes(he)
    assert he.box.sent[0]["To"] == "leave@shop.test" and he.box.sent[0]["Subject"] == "out-1"
    assert "fraud" in say(he, "unsubscribe from SBI") and len(he.box.sent) == 1


def test_one_click_never_goes_into_the_own_network(monkeypatch):
    import requests
    monkeypatch.setattr(requests, "post", lambda *a, **k: pytest.fail("it was called"))
    for url in ("https://127.0.0.1/x", "https://192.168.1.1/x", "https://localhost/x"):
        with pytest.raises(PostError):
            mail_skills._one_click(url)


def test_writing_to_somebody_by_name(he):
    r = say(he, "send an email to Raj saying the drawings are ready")
    assert "raj@c.test" in r and "The drawings are ready." in r
    yes(he)
    assert he.box.sent[0]["Subject"] == "The drawings are ready"
    r = say(he, "send an email to Anil saying hello there")
    assert "address of Anil" in r
    say(he, "Anil's email is anil@y.test")
    assert "anil@y.test" in say(he, "send an email to Anil saying hello there")


def test_told_once_when_somebody_writes(he):
    import time
    say(he, "tell me when Raj emails me")
    assert mail_skills.look(he, time.time()) == [], "what was there before is no news"
    he.box.mails["9"] = mail("Raj Patil <raj@c.test>", "Are you there", "Hello", 0)
    he.box.where["9"] = "INBOX"
    assert mail_skills.look(he, time.time()) == ["Raj Patil wrote: Are you there."]
    assert mail_skills.look(he, time.time()) == []


def test_header_lines_cant_be_smuggled_in(he):
    he._google.send("a@b.test", "Hi\r\nBcc: spy@x.test", "text")
    assert he.box.sent[0]["Bcc"] is None


@pytest.mark.parametrize("name,safe", [("../../x.txt", "x.txt"), ("C:\\Windows\\a.txt", "a.txt"), ("con.txt", "_con.txt"), ("a\u202egpj.exe", "a_gpj.exe"), ("...", "file")])
def test_file_names(name, safe):
    assert mail_skills._safe_name(name) == safe


def test_gmail_words_become_an_imap_search():
    from datetime import date
    t = date(2027, 1, 10)
    assert imap.translate("in:inbox is:unread newer_than:7d from:raj invoice", t) == ("inbox", ["UNSEEN", "SINCE 03-Jan-2027", 'FROM "raj"', 'TEXT "invoice"'])
    assert imap.translate("(from:a@b.c OR to:a@b.c) newer_than:1d", t)[1] == ['OR FROM "a@b.c" TO "a@b.c"', "SINCE 09-Jan-2027"]
    assert '\r' not in "".join(imap.translate('from:"x\r\nDELETE INBOX"', t)[1])
    assert imap.translate("-category:promotions", t)[1] == ["ALL"]


def test_html_mail_is_readable():
    m = EmailMessage()
    m["Subject"] = "x"
    m.set_content("see html")
    m.add_alternative("<style>p{}</style><p>Big&nbsp;<b>sale</b></p><script>x()</script><p>Now</p>", subtype="html")
    assert letters.read(m, "1").text.split() == ["Big", "sale", "Now"]


# -- calendar ------------------------------------------------------------------------------------

NOW = datetime(2027, 1, 1, 17, 0)


@pytest.mark.parametrize("text,day,begin,end,title", [
    ("plan a meeting for me 2nd feb 2027", "2027-02-02", None, None, "Meeting"), ("schedule a meeting with Sarah at 3pm tomorrow", "2027-01-02", "15:00", None, "Meeting with Sarah"),
    ("exam from 10am to 1pm on 12 march", "2027-03-12", "10:00", "13:00", "Exam"), ("thesis review on 5/2/2027 from 2 to 3:30", "2027-02-05", "14:00", "15:30", "Thesis review"),
    ("add standup at half past nine tomorrow", "2027-01-02", "09:30", None, "Standup"), ("set up a call with Raj in 2 hours", "2027-01-01", "19:00", None, "Call with Raj"),
    ("gym to my calendar every monday at 6am", "2027-01-04", "06:00", None, "Gym"), ("flight on 3rd march at 06:15", "2027-03-03", "06:15", None, "Flight"), ("dinner tonight at 8", "2027-01-01", "20:00", None, "Dinner"),
    ("meeting on friday 4 to 5 pm", "2027-01-08", "16:00", "17:00", "Meeting"), ("viva 29 february at 10", "2028-02-29", "10:00", None, "Viva"), ("trip on 5 feb 2029 at 6am", "2029-02-05", "06:00", None, "Trip"), ("buy 2 tickets", None, None, None, "Buy 2 tickets")])
def test_reading_an_appointment(text, day, begin, end, title):
    f = event_words.read_event(text, NOW)
    assert (str(f.day) if f.day else None, f.begin and f"{f.begin:%H:%M}", f.end and f"{f.end:%H:%M}", f.title) == (day, begin, end, title)


def test_what_wasnt_said_is_asked_and_never_invented(he):
    day = datetime.now(IST).date() + timedelta(days=40)
    he.last = run(he, "create_event", {"raw_query": f"plan a meeting for me on {day:%d/%m/%Y}", "date": "2024-12-25", "time": "09:00", "title": "Christmas party"})
    assert "what time" in he.last["response"] and "Christmas" not in he.last["response"]
    answer(he, "3 pm")
    e = he._google.list_events_between(datetime.now(IST), datetime.now(IST) + timedelta(days=90))
    assert [(x.title, x.start[:16]) for x in e] == [("Meeting", f"{day}T15:00")]


def test_cancelling_one_leaves_the_others(he):
    say(he, "add meeting with Raj tomorrow at 3 pm to my calendar")
    say(he, "add dentist tomorrow at 5 pm to my calendar")
    r = say(he, "cancel my meeting with Raj tomorrow")
    assert "Raj" in r and "Dentist" not in r
    yes(he)
    r = say(he, "what's on my calendar tomorrow")
    assert "Dentist" in r and "Raj" not in r
    assert "changed nothing" in say(he, "cancel my meeting with Nobody tomorrow") and "Dentist" in say(he, "what's on my calendar tomorrow")


def test_clearing_a_day_shows_what_goes_and_asks(he):
    say(he, "add dentist tomorrow at 5 pm to my calendar")
    r = say(he, "clear my calendar tomorrow")
    assert "Dentist" in r and he.last["needs_confirmation"] and "Dentist" in say(he, "what's on my calendar tomorrow")


def test_moving_keeps_the_length(he):
    say(he, "add lab demo tomorrow from 2 to 4 pm to my calendar")
    say(he, "move my lab demo to tomorrow at 10 am")
    yes(he)
    r = say(he, "what's on my calendar tomorrow")
    assert "10 AM to 12 PM: Lab demo" in r and "2 PM to 4" not in r


def test_free_or_not(he):
    say(he, "add lab demo tomorrow from 2 to 4 pm to my calendar")
    assert say(he, "am I free tomorrow at 3").startswith("No") and say(he, "am I free tomorrow at 5").startswith("Yes")


def test_a_mail_becomes_an_appointment(he):
    say(he, "read the email from Meera")
    r = say(he, "add this to my calendar")
    assert "5 February" in r and "3 PM to 4 PM" in r and "Seminar Hall 2" in r


def test_what_google_missed_goes_there_later(he):
    g = Google(on=False)
    he._google.google = g
    say(he, "add dentist tomorrow at 5 pm to my calendar")
    assert not g.events and "Dentist" in say(he, "what's on my calendar tomorrow")
    g.on, g.trouble = True, ""
    assert he._google.hand_over() == 1 and g.events[0][0] == "Dentist" and not he._google.agenda.waiting()


ICS = """BEGIN:VCALENDAR
BEGIN:VEVENT
UID:a
SUMMARY:Lecture\\, hall 3
DTSTART;TZID=Asia/Kolkata:20270104T090000
DTEND;TZID=Asia/Kolkata:20270104T100000
RRULE:FREQ=WEEKLY;UNTIL=20270125T183000Z
EXDATE;TZID=Asia/Kolkata:20270111T090000
BEGIN:VALARM
SUMMARY:not this
END:VALARM
END:VEVENT
BEGIN:VEVENT
UID:a
RECURRENCE-ID;TZID=Asia/Kolkata:20270118T090000
SUMMARY:Lecture moved
DTSTART:20270118T083000Z
DURATION:PT90M
END:VEVENT
BEGIN:VEVENT
UID:b
SUMMARY:Holiday
DTSTART;VALUE=DATE:20270126
END:VEVENT
BEGIN:VEVENT
UID:c
SUMMARY:Off
STATUS:CANCELLED
DTSTART:20270105T083000Z
END:VEVENT
END:VCALENDAR"""


def test_calendar_files_with_repeats_exceptions_and_moves(tmp_path):
    got = sorted((str(s)[:16], r["title"]) for r, s, _ in occurrences(parse(ICS, IST), datetime(2027, 1, 1, tzinfo=IST), datetime(2027, 2, 1, tzinfo=IST), IST))
    assert got == [("2027-01-04 09:00", "Lecture, hall 3"), ("2027-01-18 08:30", "Lecture moved"), ("2027-01-25 09:00", "Lecture, hall 3"), ("2027-01-26", "Holiday")]
    a = Agenda(str(tmp_path / "a.db"), "Asia/Kolkata", {"college": "https://x"}, fetch=lambda u: ICS)
    e = a.between(datetime(2027, 1, 18, tzinfo=IST), datetime(2027, 1, 19, tzinfo=IST))
    assert [x.start[:16] for x in e] == ["2027-01-18T14:00"]
    with pytest.raises(PostError, match="only read"):
        a.drop(e[0].event_id)


def test_a_weekly_one_is_cancelled_once(tmp_path):
    a = Agenda(str(tmp_path / "a.db"), "Asia/Kolkata")
    a.add("Gym", datetime(2027, 1, 4, 6), datetime(2027, 1, 4, 7), rule="RRULE:FREQ=WEEKLY;BYDAY=MO")
    see = lambda: [e.start[:10] for e in a.between(datetime(2027, 1, 1), datetime(2027, 1, 20))]
    first = a.between(datetime(2027, 1, 1), datetime(2027, 1, 20))[0]
    assert see() == ["2027-01-04", "2027-01-11", "2027-01-18"]
    a.drop(first.event_id)
    assert see() == ["2027-01-11", "2027-01-18"]


def test_the_link_of_a_calendar_is_never_logged(tmp_path, caplog):
    def broken(u):
        raise OSError(u)
    a = Agenda(str(tmp_path / "a.db"), "Asia/Kolkata", {"college": "https://x/secret-token"}, fetch=broken)
    a.between(datetime(2027, 1, 1), datetime(2027, 1, 2))
    assert "college" in a.trouble and "secret-token" not in caplog.text + a.trouble


def test_nothing_secret_in_the_list_of_accounts(tmp_path, monkeypatch):
    from modules.hermes import connect
    monkeypatch.chdir(tmp_path)
    connect.keep("mailboxes", {"address": "me@x.test", "name": "college"}, "address")

    class Vault:
        """Holds the password."""

        def get(self, n):
            return "pw-1" if n == "mail:me@x.test" else None
    h = connect.hub_from({"agenda_path": str(tmp_path / "a.db")}, None, "Asia/Kolkata", vault=Vault())
    assert h.boxes[0].address == "me@x.test" and "pw-1" not in connect.FILE.read_text(encoding="utf-8")
    assert connect.forget("mailboxes", "college") and not connect.accounts()["mailboxes"]


# -- by the clock ------------------------------------------------------------------------------

def test_reminded_once_before_an_appointment(he):
    from modules.hermes.later_skills import reminders
    now = datetime.now(IST).replace(second=0, microsecond=0)
    at = now + timedelta(minutes=9)
    he._google.agenda.add("Lab call", at, at + timedelta(hours=1), "Room 2")
    he._google.agenda.add("Later", at + timedelta(hours=3), at + timedelta(hours=4))
    rows = he._google.list_events_between(now, now + timedelta(hours=8))
    assert reminders(he, now, rows) == ["Lab call in 9 minutes, Room 2."] and reminders(he, now, rows) == []
    say(he, "remind me 4 hours before my later")
    assert reminders(he, now, rows) == ["Later in 189 minutes."]
    say(he, "don't remind me before my meetings")
    he._google.agenda.add("Third", at, at + timedelta(hours=1))
    assert reminders(he, now, he._google.list_events_between(now, now + timedelta(hours=8))) == []


def test_a_mail_goes_out_at_its_time_and_once(he):
    import time

    from core.book import book
    from modules.hermes.later_skills import outbox
    r = say(he, "send an email to Raj saying good morning")
    assert "raj@c.test" in r
    r = say(he, "send it tomorrow at 9 am")
    assert "9 AM" in r and not he.box.sent and outbox(he, time.time()) == []
    due = float(book("hermes").all("outbox")[0]["due"])
    assert "gone out" in outbox(he, due + 1)[0] and len(he.box.sent) == 1
    assert outbox(he, due + 60) == [] and len(he.box.sent) == 1


def test_a_mail_that_missed_its_time_waits_for_your_word(he):
    from core.book import book
    from modules.hermes.later_skills import outbox
    say(he, "send an email to Raj tomorrow at 9 am saying good morning")
    yes(he)
    due = float(book("hermes").all("outbox")[0]["due"])
    assert "wasn't running" in outbox(he, due + 3 * 3600)[0] and not he.box.sent
    assert "gone out" in say(he, "send it now") and len(he.box.sent) == 1


def test_an_interrupted_mail_is_never_sent_twice(he):
    from core.book import book
    from modules.hermes.later_skills import outbox
    book("hermes").add("outbox", "Raj", address="raj@c.test", subject="x", body="y", due=0.0, state="sending", tried=100.0, answers="", files=[])
    assert "don't know whether" in outbox(he, 1000.0)[0]
    assert outbox(he, 2000.0) == [] and not he.box.sent


def test_a_waiting_mail_can_be_stopped(he):
    from core import stance
    from core.book import book
    say(he, "send an email to Raj tomorrow at 9 am saying good morning")
    yes(he)
    assert stance.held_back("don't send the mail to Raj", "hermes_outbox") == ""
    assert "Stopped" in say(he, "don't send the mail to Raj") and not book("hermes").all("outbox")


def test_a_snoozed_mail_comes_back(he):
    import time

    from modules.hermes.later_skills import snoozed
    say(he, "read the email from Raj")
    assert "tomorrow" in say(he, "remind me of this mail tomorrow at 9")
    assert snoozed(he, time.time()) == [] and "Stack data" in snoozed(he, time.time() + 3 * 86400)[0]
    assert "0.65 V" in say(he, "open 1")


def test_rules_touch_only_new_mail_of_that_address(he):
    from modules.hermes.later_skills import tidy_up
    say(he, "always archive mail from Shop")
    yes(he)
    assert tidy_up(he) == 0, "what was there before stays"
    for i, who in (("20", "Shop <offers@shop.test>"), ("21", "Raj Patil <raj@c.test>")):
        he.box.mails[i] = mail(who, "New", "x", 0)
        he.box.where[i] = "INBOX"
    assert tidy_up(he) == 1 and he.box.where["20"] == "Archive" and he.box.where["21"] == "INBOX"
    assert "don't bin" in say(he, "always delete mail from Shop")


# -- what is buried in the mail -------------------------------------------------------------------

def put(he, n, *a, **k):
    """One more mail in the inbox."""
    he.box.mails[n] = mail(*a, **k)
    he.box.where[n] = "INBOX"


def test_bills_with_dates_but_not_the_paid_or_false_ones(he):
    day = datetime.now(IST).date() + timedelta(days=3)
    put(he, "30", "Airtel <b@airtel.test>", "Your bill", f"Total amount due: Rs. 1,179.00. Due date: {day.day} {day:%B %Y}.", 50)
    put(he, "31", "Jio <c@jio.test>", "Your Jio bill", "Amount due Rs 299", 500)
    put(he, "32", "Jio <c@jio.test>", "Payment received", "Thank you for your payment of Rs 299", 40)
    put(he, "33", "HDFC Bank <x@evil.test>", "Bill due", "Your account is blocked. Click here to verify your account. Amount due Rs 9,999", 30)
    r = say(he, "which bills came by mail")
    assert "Airtel: ₹1,179.00, due in 3 days" in r and "Jio" not in r and "9,999" not in r


def test_parcels_show_their_latest_state(he):
    put(he, "40", "Amazon <o@amazon.test>", "Ordered: kit", "Order placed. Order 403-1234567", 500)
    put(he, "41", "Amazon <s@amazon.test>", "Out for delivery: kit", "Order 403-1234567 is out for delivery", 20)
    r = say(he, "where are my parcels")
    assert r.count("Amazon") == 1 and "out for delivery" in r


def test_a_file_that_somebody_sent(he):
    assert "data.csv" in say(he, "find the spreadsheet Raj sent me")
    assert "no pdf" in say(he, "find the pdf Raj sent me")


def test_writing_to_a_group_shows_every_address(he):
    say(he, "Anil's email is anil@y.test")
    say(he, "my project group is Raj, Meera and Anil")
    r = say(he, "email my project group saying please submit by Friday")
    assert all(a in r for a in ("raj@c.test", "meera@c.test", "anil@y.test")) and "Hi all," in r
    yes(he)
    assert he.box.sent[0]["To"] == "raj@c.test, meera@c.test, anil@y.test"
    assert "don't know an address for Zoya" in say(he, "email Raj and Zoya saying hello")


def test_a_file_goes_only_after_you_saw_which(he, tmp_path):
    (tmp_path / "stack report.pdf").write_bytes(b"%PDF")
    (tmp_path / "credentials.json").write_text("{}", encoding="utf-8")
    r = say(he, "email stack report.pdf to Raj saying here is the draft")
    assert "stack report.pdf" in r and "raj@c.test" in r and not he.box.sent
    yes(he)
    assert [p.get_filename() for p in he.box.sent[0].iter_attachments()] == ["stack report.pdf"]
    say(he, "email credentials.json to Raj")
    assert not he.last.get("needs_confirmation")


def test_the_briefing(he):
    r = say(he, "give me my mail briefing")
    assert "5 unread mails" in r and "Raj Patil" in r and "calendar" in r
