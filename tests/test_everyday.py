"""What people say every day reaches the right ability without a language model, and talk in the room reaches none."""
from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from core import everyday
from core.nlu import HestiaNLU
from modules.artemis.todo_skills import SKILLS as TODO
from modules.dionysus import listen_skills
from modules.hephaestus.sum_skills import SKILLS as SUMS
from modules.pluto import market_data
from modules.pluto.quote_skills import SKILLS as QUOTES
from modules.prometheus import headline_skills, web
from modules.tethys import basic_skills as basic


@pytest.fixture(scope="module")
def nlu():
    """Understanding as main.py sets it up, with a model that must not be asked.

    Returns:
        The HestiaNLU; ``asked`` counts the questions to the model and ``guess`` is what it says.
    """
    n = HestiaNLU(model="none", prompt_mode="retrieval", max_attempts=1, use_known=True)
    n._health_check = lambda *a: True
    n.asked, n.guess = 0, "chat"

    def answer(provider, prompt):
        """The pretended model.

        Args:
            provider: Unused.
            prompt: Unused.

        Returns:
            Its choice.
        """
        n.asked += 1
        return json.dumps({"intent": n.guess, "entities": {}, "confidence": 0.95, "response": ""})
    n._call_ollama_provider = answer
    return n


@pytest.mark.parametrize("said, intent", [
    ("wake me up at 6:30", "set_reminder"), ("set an alarm for 6 am", "set_reminder"), ("cancel the wake up alarm", "cancel_reminder"), ("cancel the timer", "chronos_timer"),
    ("what is my plan for today", "get_agenda"), ("what is in the schedule now?", "get_agenda"), ("plan a meeting for me 2nd feb 2027", "create_event"),
    ("add a meeting with Ravi tomorrow at 4pm", "create_event"), ("check my email notifications", "read_email"), ("any new emails", "read_email"),
    ("what is the news in mumbai?", "prometheus_headlines"), ("tell me about news today", "prometheus_headlines"), ("what is the stock price of tcs today", "pluto_share_price"),
    ("how is the market today", "pluto_share_price"), ("give me recommendation for the rights movie", "dionysus_recommend_movie"), ("give me a recommendation for a good movie", "dionysus_recommend_movie"),
    ("close calculator.", "tethys_window"), ("close the app.", "tethys_window"), ("close the calculator app.", "tethys_window"), ("open desktop", "tethys_open_place"),
    ("volume up", "tethys_sound"), ("set volume to 40", "tethys_sound"), ("pause the music", "tethys_playback"), ("next song", "tethys_playback"), ("increase brightness", "tethys_brightness"),
    ("take a screenshot", "tethys_screenshot"), ("lock the laptop", "tethys_rest"), ("how much battery is left", "tethys_battery"),
    ("create a word file titled family in the shyam desktop", "tethys_new_file"), ("create desktop folder called jsj", "tethys_make_folder"),
    ("add buy bolts to my to do list", "artemis_todo_add"), ("what are my tasks", "artemis_todo_show"), ("add 55 plus 60.", "hephaestus_sum"), ("what is 15 percent of 2400", "hephaestus_sum"),
    ("play kesariya on youtube", "dionysus_listen"), ("call amma", "phone_do"), ("good morning", "briefing"), ("help", "agent_abilities"),
])
def test_everyday_requests_need_no_model(nlu, said, intent):
    """Most of these are from a real log, where a small model sent them elsewhere.

    Args:
        nlu: Understanding.
        said: The request.
        intent: Where it belongs.
    """
    nlu.asked, nlu.guess = 0, "chat"
    assert nlu.understand(said)["intent"] == intent and (nlu.asked == 0 or intent == "chat")


@pytest.mark.parametrize("said, intent", [
    ("close my savings account", "tethys_window"), ("close the garage door", "tethys_window"), ("pause my reading habit", "tethys_playback"), ("play hangman", "dionysus_listen"),
    ("play chess with me", "dionysus_listen"), ("what is the gold price today", "pluto_share_price"), ("forecast the share price of tcs", "pluto_share_price"), ("make a short film about a robot", "dionysus_recommend_movie"),
    ("what is 5 by 7", "hephaestus_sum"), ("add milk to my shopping list", "artemis_todo_add"), ("add call the bank to todoist", "artemis_todo_add"), ("mark meditate as done", "artemis_todo_done"),
    ("what's new in my feeds", "prometheus_headlines"), ("open the tally file", "tethys_open_place"),
])
def test_nothing_else_is_taken(nlu, said, intent):
    """The new phrases leave other abilities alone.

    Args:
        nlu: Understanding.
        said: The request.
        intent: Where it must not go.
    """
    nlu.guess = "chat"
    assert nlu.understand(said)["intent"] != intent


def test_a_guess_needs_a_word_that_speaks_for_it(nlu):
    """Wrong guesses from a real log are held back; a fitting one, also misspelt, is kept."""
    for said, guess in (("the lid is orange today", "apollo_readiness"), ("ye mere pura saman", "athena_scan_laptop"), ("we met near the canteen", "hermes_meeting_load")):
        nlu.guess = guess
        assert nlu.understand(said)["intent"] == "chat", said
    nlu.guess = "mark_holiday"
    assert nlu.understand("could i please be on leave the whole of friday")["intent"] == "mark_holiday"


def test_talk_in_the_room_is_not_a_request():
    """After an answer she still listens for a moment, but not to everybody."""
    for talk in ("the file is pulled out.", "heading to andhra pradesh.", "party over.", "multiplier.", "i'll be ready on this issue in a minute.", "veram mein na nera 6g", ""):
        assert not everyday.meant(talk), talk
    for said in ("what about friday", "and tomorrow?", "ok open whatsapp", "please add milk", "Hestia are you there", "kal ka plan batao"):
        assert everyday.meant(said), said


def test_the_voice_loop_asks_whether_it_was_meant():
    """An open question, a yes that is waited for, and known phrases always count."""
    from main import Hestia
    me = NS(_has_pending_confirmation=lambda: False, _last_spoken="Done.", nlu=NS(_knows=lambda t: t == "snooze it"))
    assert not Hestia._meant_for_me(me, "party over.") and Hestia._meant_for_me(me, "snooze it")
    me._last_spoken = "Which one do you mean?"
    assert Hestia._meant_for_me(me, "the blue one")
    me._last_spoken, me._has_pending_confirmation = "Done.", lambda: True
    assert Hestia._meant_for_me(me, "yeah do that")


def test_waking_means_the_morning():
    """Half past six is in the morning unless you say otherwise."""
    assert everyday.known_as("wake me up at 6:30") == "remind me to wake up at 6:30 am"
    assert everyday.known_as("set an alarm for 7 pm").endswith("7 pm") and everyday.known_as("wake me at 10").endswith("10 am")
    assert everyday.known_as("wake me up at 6 in the morning").endswith("6 am")
    assert " am" not in everyday.known_as("wake me up at 9 tonight")


@pytest.mark.parametrize("said, value", [("add 55 plus 60", 115), ("what is 15 percent of 2400", 360), ("20% off 1500", 1200), ("twelve times twelve", 144), ("500 minus 125 plus 30", 405), ("divide 100 by 8", 12.5),
                                         ("subtract 5 from 20", 15), ("5+1038", 1043), ("(2+3)*4", 20), ("two lakh plus 50,000", 250000)])
def test_sums(said, value):
    """Sums are calculated.

    Args:
        said: The request.
        value: The result.
    """
    assert SUMS.handle(None, "hephaestus_sum", {"raw_query": said})["data"]["value"] == pytest.approx(value)


def test_sums_that_are_none():
    """A division by zero is said, and a date isn't a sum."""
    assert "zero" in SUMS.handle(None, "hephaestus_sum", {"raw_query": "5 / 0"})["response"]
    assert SUMS.match("12-10-2026") is None and SUMS.match("5 by 7") is None


def test_the_to_do_list(tmp_path, monkeypatch):
    """Add, look, tick off, and ask when two could be meant.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    from core.book import Book
    from modules.artemis import todo_skills
    b = Book(str(tmp_path / "b.db"))
    monkeypatch.setattr(todo_skills, "book", lambda m: b)
    say = lambda intent, t: TODO.handle(None, intent, {"raw_query": t})["response"]                       # noqa: E731
    say("artemis_todo_add", "add buy bolts to my to do list")
    say("artemis_todo_add", "add buy bearings to my to do list")
    assert "already" in say("artemis_todo_add", "add buy bolts to my to do list")
    assert "2. buy bearings" in say("artemis_todo_show", "what's on my to do list")
    assert TODO.match("mark meditate as done") is None and TODO.match("mark buy bolts as done")[0].intent == "artemis_todo_done"
    assert "Which one" in say("artemis_todo_done", "mark buy as done")
    assert "1 thing left" in say("artemis_todo_done", "mark 1 as done")
    assert "empty" in say("artemis_todo_done", "remove buy bearings from my to do list")


@pytest.fixture
def windows(monkeypatch):
    """A pretended Windows that records what is pressed and posted.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.

    Returns:
        ``keys`` and ``user``.
    """
    keys = []
    user = MagicMock()
    user.keybd_event.side_effect = lambda code, a, up, b: keys.append(code) if not up else None
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", NS(user32=user, powrprof=MagicMock()), raising=False)
    monkeypatch.setattr(basic.time, "sleep", lambda s: None)
    return NS(keys=keys, user=user)


def _ask(intent, text):
    """Ask Tethys.

    Args:
        intent: The ability.
        text: The words.

    Returns:
        The answer.
    """
    return basic.SKILLS.handle(NS(config={}), intent, {"raw_query": text})


def test_sound_and_playback(windows):
    """The right keys, in the right number.

    Args:
        windows: The pretended Windows.
    """
    assert _ask("tethys_sound", "set volume to 40")["data"]["level"] == 40 and windows.keys == [0xAE] * 50 + [0xAF] * 20
    windows.keys.clear()
    _ask("tethys_sound", "volume up")
    assert windows.keys == [0xAF] * 5
    windows.keys.clear()
    _ask("tethys_sound", "mute")
    assert windows.keys == [0xAF, 0xAE, 0xAD]                                   # muting twice doesn't unmute
    windows.keys.clear()
    _ask("tethys_playback", "pause the music")
    _ask("tethys_playback", "next song")
    assert windows.keys == [0xB3, 0xB0]


def test_a_window_is_asked_to_close_not_killed(windows, monkeypatch):
    """The program gets the same message as from its X, and an open one is reported.

    Args:
        windows: The pretended Windows.
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    from modules.tethys import hands_skills
    h = NS(window=lambda n: 7 if n.lower() == "calculator" else None, _windows=lambda: [(9, "notes - Notepad")], press=MagicMock())
    monkeypatch.setattr(hands_skills, "hands", lambda: h)
    windows.user.IsWindow.return_value = 0
    assert _ask("tethys_window", "close the calculator app")["data"]["closed"] is True
    assert windows.user.PostMessageW.call_args.args[1] == 0x10
    windows.user.IsWindow.return_value = 1
    assert "asking whether to save" in _ask("tethys_window", "close the app")["response"]
    assert "no open window" in _ask("tethys_window", "close spotify")["response"]


def test_sleep_waits_for_a_yes_and_locking_does_not(windows):
    """While asleep she can't remind you, so she asks.

    Args:
        windows: The pretended Windows.
    """
    out = _ask("tethys_rest", "put the laptop to sleep")
    assert out["needs_confirmation"] and not ctypes.windll.powrprof.SetSuspendState.called
    _ask("tethys_rest", "lock the laptop")
    assert windows.user.LockWorkStation.called


def test_places_and_new_files(tmp_path, monkeypatch):
    """A folder is found by its name, and a new file never replaces one.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    (tmp_path / "desktop" / "Shyam").mkdir(parents=True)
    shown = []
    monkeypatch.setattr(basic, "usual", lambda w: tmp_path / w)
    monkeypatch.setattr(basic, "_show", shown.append)
    _ask("tethys_open_place", "open the shyam folder")
    assert shown[-1].name == "Shyam"
    for name in ("family.docx", "family (2).docx"):
        _ask("tethys_new_file", "create a word file titled family in the shyam desktop")
        assert shown[-1] == tmp_path / "desktop" / "Shyam" / name and shown[-1].stat().st_size > 1000
    _ask("tethys_new_file", "create an excel sheet called costs on the desktop")
    assert shown[-1].name == "costs.xlsx"


def test_a_price_is_no_forecast(monkeypatch):
    """The last two closes give the price and the change.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    monkeypatch.setattr(market_data, "fetch_price_history", lambda t, r="1y": NS(closes=[100.0, 110.0] if t == "TCS.NS" else [20000.0, 19000.0]))
    out = QUOTES.handle(None, "pluto_share_price", {"raw_query": "what is the stock price of TCS today"})
    assert "₹110.00, up 10.00%" in out["response"]
    assert "Sensex" in QUOTES.handle(None, "pluto_share_price", {"raw_query": "how is the market today"})["response"]


def test_headlines_come_straight_from_the_feed(monkeypatch):
    """No page and no model, and the place is searched for.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    asked = []
    feed = b"<?xml version='1.0'?><rss><channel><title>n</title><item><title>Bridge opens - Paper</title><link>https://x.example/a</link></item></channel></rss>"
    monkeypatch.setattr(web, "load", lambda url: (asked.append(url), NS(body=feed))[1])
    out = headline_skills.SKILLS.handle(None, "prometheus_headlines", {"raw_query": "what is the news in Mumbai"})
    assert "1. Bridge opens - Paper" in out["response"] and "Mumbai" in asked[0]


def test_play_starts_the_first_match(monkeypatch):
    """The video itself opens, or the results when none can be read.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    import requests
    opened = []
    monkeypatch.setattr(listen_skills.webbrowser, "open", opened.append)
    monkeypatch.setattr(requests, "get", lambda *a, **k: NS(text='{"videoId":"abcdefghijk"}'))
    listen_skills.SKILLS.handle(None, "dionysus_listen", {"raw_query": "play kesariya on youtube"})
    assert opened == ["https://www.youtube.com/watch?v=abcdefghijk"]
    monkeypatch.setattr(requests, "get", MagicMock(side_effect=requests.ConnectionError()))
    listen_skills.SKILLS.handle(None, "dionysus_listen", {"raw_query": "play kesariya"})
    assert "results?search_query=kesariya" in opened[-1]


def test_the_page_says_when_it_only_overheard():
    """The voice page marks what it heard just after an answer, and the server asks whether it was meant."""
    root = Path(__file__).resolve().parents[1]
    assert "fd.append('open', '1')" in (root / "static/voice.js").read_text(encoding="utf-8")
    assert 'request.form.get("open")' in (root / "web_ui.py").read_text(encoding="utf-8")
