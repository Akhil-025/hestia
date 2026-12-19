"""Hermes: email templates, reply follow-ups, meeting load. Ares: the user-scored decision matrix."""
import os
import sys
from datetime import date, datetime, timedelta
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.google_agent import CalendarEvent  # noqa: E402
from modules.hermes.engine import HermesEngine, _follow_up_days  # noqa: E402
from modules.hermes.workflows import fill_template, meeting_load, placeholders  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")


def _hermes(tmp_path, ready=True, **kw):
    """Return the hermes.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        ready (bool): If True, ready. Defaults to ``True``.
        **kw: Extra keyword arguments, passed through.

    Returns:
        The hermes.
    """
    g = MagicMock()
    g.is_authenticated.return_value = ready
    g.search_emails.return_value = []
    g.send_email.return_value = True
    eng = HermesEngine(g, "Asia/Kolkata", contacts={"priya": "priya@example.com"},
                       store_path=str(tmp_path / "h.db"), **kw)
    return eng, g


def _ev(d, h1, m1, h2, m2, title="x"):
    """Return the ev.

    Args:
        d: The d.
        h1: The h1.
        m1: The m1.
        h2: The h2.
        m2: The m2.
        title (str): Title text. Defaults to ``'x'``.

    Returns:
        The ev.
    """
    s = datetime(d.year, d.month, d.day, h1, m1, tzinfo=IST)
    e = datetime(d.year, d.month, d.day, h2, m2, tzinfo=IST)
    return CalendarEvent("id-" + title, title, s.isoformat(), e.isoformat(), "", "")


# ====================================================================== templates

class TestTemplates:
    """Tests for templates."""
    def test_placeholders_and_fill(self):
        """Check that placeholders and fill."""
        assert placeholders("Hi {name}, {Minutes} late. {name}!") == ["name", "minutes"]
        text, missing = fill_template("Hi {name}, {minutes} min late on {date}", {"Name": "Ana", "minutes": 5})
        assert text == "Hi Ana, 5 min late on {date}" and missing == ["date"]

    def test_save_use_list(self, tmp_path):
        """Check that it save use list.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        eng, g = _hermes(tmp_path)
        r = eng.handle("save_template", {"name": "late", "subject": "Running late",
                                         "body": "Hi {name}, I'm running {minutes} minutes late."}, {})
        assert r["response"] == "Saved the 'late' template. It asks for: name, minutes."
        assert eng.handle("save_template", {"name": "LATE", "body": "x"}, {})["response"].startswith("Updated")
        eng.handle("save_template", {"name": "late", "subject": "Running late",
                                     "body": "Hi {name}, I'm running {minutes} minutes late."}, {})
        assert eng.handle("list_templates", {}, {})["response"] == "Your templates: late."
        # everything filled + known recipient -> the normal send flow, which asks for a yes
        r = eng.handle("use_template", {"template": "late", "to": "priya", "minutes": "10"}, {})
        assert "Say yes to send it" in r["response"] and "Hi Priya, I'm running 10 minutes late." in r["response"]
        g.send_email.assert_not_called()
        # something missing -> a draft that says what is missing, nothing sent
        r = eng.handle("use_template", {"name": "late"}, {})
        assert "Still to fill in: name, minutes." in r["response"]
        assert "don't have a template" in eng.handle("use_template", {"template": "nope"}, {})["response"]
        assert "Give the template a name" in eng.handle("save_template", {"name": "x"}, {})["response"]

    def test_templates_work_without_google(self, tmp_path):
        """Check that templates work without google.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        eng, _ = _hermes(tmp_path, ready=False)
        assert eng.handle("save_template", {"name": "t", "body": "Hi {name}"}, {})["response"].startswith("Saved")
        r = eng.handle("use_template", {"template": "t", "to": "priya", "name": "Priya"}, {})
        assert r["response"].startswith("Draft from 't' for priya") and "Say yes" not in r["response"]
        assert eng.handle("read_email", {}, {})["response"] == "Communication services are not connected. Ask me to reconnect Google."


# ====================================================================== follow-ups

class TestFollowUps:
    """Tests for follow ups."""
    @pytest.mark.parametrize("value,raw,days", [(None, "in 3 days", 3), (None, "in a week", 7), (None, "two weeks", 14),
                                                (None, "tomorrow", 1), ("5", "", 5), (None, "", 3), (None, "in 400 days", 60)])
    def test_days(self, value, raw, days):
        """Test days.

        Args:
            value: The value to work on.
            raw: The raw.
            days: Number of days.
        """
        assert _follow_up_days(value, raw) == days

    def test_reply_closes_and_due_goes_to_the_inbox(self, tmp_path):
        """Check that it reply closes and due goes to the inbox.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        eng, g = _hermes(tmp_path)
        r = eng.handle("follow_up", {"person": "priya", "about": "the invoice", "raw_query": "in a week"}, {})
        assert "follow up with priya about the invoice" in r["response"] and "check Gmail" in r["response"]
        eng.handle("follow_up", {"person": "Sam", "days": "2"}, {})            # no address known
        assert eng.inbox_items() == []                                          # nothing due yet
        # make both due
        with eng._store._lock, eng._store._conn:
            eng._store._conn.execute("UPDATE follow_ups SET due=?", ((datetime.now(IST) - timedelta(hours=1)).isoformat(),))
        titles = [i["title"] for i in eng.inbox_items()]
        assert titles == ["Follow up with priya about the invoice", "Follow up with Sam"]
        # Priya replied: checked in Gmail with her address and the date it was set
        g.search_emails.side_effect = lambda q, max_results=1: ["mail"] if "priya@example.com" in q else []
        r = eng.handle("list_follow_ups", {}, {})
        assert r["response"].startswith("1 answered since, so I've cleared it. Waiting on: Sam (due now).")
        assert "after:" in g.search_emails.call_args_list[0].args[0]

    def test_without_google_nothing_is_checked(self, tmp_path):
        """Check behaviour with without google nothing is checked.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        eng, g = _hermes(tmp_path, ready=False)
        r = eng.handle("follow_up", {"person": "priya"}, {})
        assert "add their address" in r["response"] or "hermes.contacts" in r["response"]
        assert "Waiting on: priya" in eng.handle("list_follow_ups", {}, {})["response"]
        g.search_emails.assert_not_called()
        assert "Follow up with whom" in eng.handle("follow_up", {}, {})["response"]


# ====================================================================== meeting load

class TestMeetingLoad:
    """Tests for meeting load."""
    def test_overlaps_count_once_and_free_blocks(self):
        """Check that overlaps count once and free blocks."""
        mon = date(2026, 12, 14)
        evs = [_ev(mon, 10, 0, 11, 0), _ev(mon, 10, 30, 12, 0), _ev(mon, 8, 0, 9, 30),       # 8:00-9:30 clipped at 9
               _ev(mon + timedelta(days=2), 14, 0, 17, 0)]
        from modules.hermes.engine import _event_bounds
        bounds = [_event_bounds(e, IST) for e in evs]
        load = meeting_load(bounds, [mon + timedelta(days=i) for i in range(5)], (9, 18), tz=IST)
        assert load.meeting_minutes[mon] == 30 + 120                # 9:00-9:30 and 10:00-12:00
        assert load.total_minutes == 150 + 180 and load.meetings[mon] == 3
        assert load.longest_free == (mon + timedelta(days=1), 540)
        text = load.summary("this week")
        assert text.startswith("4 meetings this week: 5.5 hours, 12% of your working hours.")
        assert "Busiest: Wednesday (3.0 h)." in text and "Meeting-free: Tuesday, Thursday, Friday." in text

    def test_heavy_week_and_empty(self):
        """Test heavy week and empty."""
        mon = date(2026, 12, 14)
        from modules.hermes.engine import _event_bounds
        heavy = meeting_load([_event_bounds(_ev(mon, 9, 0, 15, 0), IST)], [mon], (9, 18), tz=IST)
        assert "That's heavy" in heavy.summary("today")
        assert meeting_load([], [mon], (9, 18), tz=IST).summary("today") == "No meetings today: 1 clear working day."

    def test_engine_reads_the_calendar(self, tmp_path):
        """Check that engine reads the calendar.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        eng, g = _hermes(tmp_path)
        today = datetime.now(IST).date()
        mon = today - timedelta(days=today.weekday())
        g.list_events_between.return_value = [_ev(mon, 10, 0, 11, 0), _ev(mon + timedelta(days=1), 10, 0, 10, 30)]
        r = eng.handle("meeting_load", {"raw_query": "how much of my week is meetings"}, {})
        assert r["response"].startswith("2 meetings this week: 1.5 hours") and r["data"]["total_minutes"] == 90
        g.list_events_between.side_effect = RuntimeError("down")
        assert "couldn't fetch your calendar" in eng.handle("meeting_load", {}, {})["response"]


# ====================================================================== Ares decision matrix

class TestDecisionMatrix:
    """Tests for decision matrix."""
    def test_maths_and_flip_point(self):
        """Test maths and flip point."""
        from modules.ares.matrix import analyse, parse_text
        m = parse_text("salary: A 8, B 6 (weight 3); growth: A 5, B 9 (weight 2); commute: A 7, B 4")
        assert m.options == ["A", "B"] and m.weights == {"salary": 3, "growth": 2, "commute": 1}
        r = analyse(m)
        assert [o for o, _ in r.ranking] == ["A", "B"]
        assert r.ranking[0][1] == pytest.approx(41 / 6) and r.ranking[1][1] == pytest.approx(40 / 6)
        f = r.flips[0]
        assert (f.criterion, f.needed) == ("growth", pytest.approx(2.25))
        # check the flip point really is where B draws level
        m.weights["growth"] = 2.25
        assert m.total("A") == pytest.approx(m.total("B"))
        assert r.score_flip == ("B", "salary", pytest.approx(1 / 3))
        assert "gut feeling" in r.summary()

    def test_decisive_and_tie(self):
        """Test decisive and tie."""
        from modules.ares.matrix import analyse, parse_text
        decisive = analyse(parse_text("cost x2: Flat 6, House 8; space: Flat 5, House 9"))
        assert decisive.winner == "House" and "No change to a single weight" in decisive.summary()
        assert analyse(parse_text("fun: Goa 9, Manali 9; cost: Goa 6, Manali 6")).summary().startswith("It's a tie")

    @pytest.mark.parametrize("text,msg", [("which is better", "at least two options"),
                                          ("salary: A 8, B 16", "0 to 10"),
                                          ("salary: A 8, B 6; growth: A 5", "Missing scores: B on growth")])
    def test_bad_input(self, text, msg):
        """Check behaviour with bad input.

        Args:
            text: The text to work on.
            msg: Message text.
        """
        from modules.ares.matrix import MatrixInputError, analyse, parse_text
        with pytest.raises(MatrixInputError, match=msg):
            analyse(parse_text(text))

    def test_engine_and_decision_journal(self, tmp_path):
        """Test engine and decision journal.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from modules.ares.engine import AresEngine
        eng = AresEngine(memory=None, ollama_cfg={}, llm=object(), db_path=str(tmp_path / "a.db"))
        r = eng.handle("decision_matrix", {"options": ["Flat", "House"], "criteria": {"cost": 2, "space": 1},
                                           "scores": {"Flat": {"cost": 6, "space": 5}, "House": {"cost": 8, "space": 9}}}, {})
        assert r["response"].startswith("House comes out ahead: House 8.3, Flat 5.7")
        did = r["data"]["decision_id"]
        row = eng._db.get_decision(did)
        assert row["kind"] == "decision" and row["topic"] == "Flat vs House"
        bad = eng.handle("decision_matrix", {"raw_query": "which is better, A or B"}, {})
        assert bad["confidence"] == 0.5 and "salary: A 8" in bad["response"]
