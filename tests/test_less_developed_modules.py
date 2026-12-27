"""New features for the thinnest modules: Dionysus lists, Orpheus craft tools, Prometheus price history."""
import os
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

SONNET_18 = """Shall I compare thee to a summer's day?
Thou art more lovely and more temperate:
Rough winds do shake the darling buds of May,
And summer's lease hath all too short a date;
Sometime too hot the eye of heaven shines,
And often is his gold complexion dimm'd;
And every fair from fair sometime declines,
By chance or nature's changing course untrimm'd;
But thy eternal summer shall not fade,
Nor lose possession of that fair thou ow'st;
Nor shall death brag thou wander'st in his shade,
When in eternal lines to time thou grow'st:
So long as men can breathe or eyes can see,
So long lives this, and this gives life to thee."""

LIMERICK = """There was an Old Man with a beard,
Who said, 'It is just as I feared!
Two Owls and a Hen,
Four Larks and a Wren,
Have all built their nests in my beard!'"""

HAIKU = "An old silent pond\nA frog jumps into the pond\nSplash! Silence again"


# ====================================================================== Dionysus

@pytest.fixture
def dionysus(tmp_path):
    """Provide dionysus for the tests.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.

    Returns:
        The dionysus.
    """
    from modules.dionysus.db import DionysusDB
    from modules.dionysus.engine import DionysusEngine
    eng = DionysusEngine(ollama_cfg={}, llm=object())
    eng.db = DionysusDB(str(tmp_path / "d.db"))
    return eng


class TestDionysusLists:
    """Tests for dionysus lists."""
    def test_kinds_come_from_the_words(self):
        """Check that kinds come from the words."""
        from modules.dionysus.engine import _list_kind
        assert _list_kind(None, "add dune to my watchlist") == "watch"
        assert _list_kind(None, "put it on my reading list") == "read"
        assert _list_kind(None, "add hades to my games list") == "play"
        assert _list_kind(None, "save this album to listen to") == "listen"
        assert _list_kind("book", "") == "read"
        assert _list_kind(None, "add watchmen to my reading list") == "read"     # "watchmen" is not "watch"
        assert _list_kind(None, "something", default=None) is None

    @pytest.mark.parametrize("value,raw,out", [
        (None, "finished it, 4 stars", 4.0), (None, "3.5/5", 3.5), (None, "8 out of 10", 4.0), ("9/10", "", 4.5),
        ("4", "", 4.0), ("8", "", 4.0), (None, "finished season 2", None), (None, "loved it", 5.0),
        (None, "hated it", 1.0), (None, "it was ok", None), ("0", "", None)])
    def test_ratings(self, value, raw, out):
        """Test ratings.

        Args:
            value: The value to work on.
            raw: The raw.
            out: Where to write the output.
        """
        from modules.dionysus.engine import _parse_rating
        assert _parse_rating(value, raw) == out

    def test_add_show_pick_finish(self, dionysus):
        """Check that add show pick finish.

        Args:
            dionysus: The Dionysus leisure engine.
        """
        add = lambda t, q, **k: dionysus.handle("list_add", dict(title=t, raw_query=q, **k), {})["response"]
        assert add("Dune", "add dune to my watchlist") == "Added 'Dune' to your watchlist (1 on it now)."
        assert "already on your watchlist" in add("dune", "add dune to my watchlist")
        add("Project Hail Mary", "add it to my reading list")
        add("Arrival", "add arrival to my watchlist", note="short")
        listing = dionysus.handle("show_list", {"raw_query": "what's on my lists"}, {})["response"]
        assert "Watchlist (2): Dune, Arrival." in listing and "Reading list (1): Project Hail Mary." in listing
        pick = dionysus.handle("show_list", {"raw_query": "pick something from my watchlist"}, {})["response"]
        assert "'Dune'" in pick and "You added it today." in pick
        quick = dionysus.handle("show_list", {"raw_query": "pick something short from my watchlist, i'm tired"}, {})
        assert quick["data"]["pick"]["title"] == "Arrival"
        done = dionysus.handle("finish_item", {"title": "dune", "raw_query": "finished dune, 9/10"}, {})["response"]
        assert done.startswith("Marked 'Dune' as finished (4.5/5). I'll lean toward things like it.")
        assert "1 left on your watchlist" in done

    def test_finishing_feeds_recommendations(self, dionysus):
        """Test finishing feeds recommendations.

        Args:
            dionysus: The Dionysus leisure engine.
        """
        dionysus.handle("list_add", {"title": "Dune", "raw_query": "watchlist"}, {})
        dionysus.handle("finish_item", {"title": "Dune", "rating": "5"}, {})
        dionysus.handle("finish_item", {"title": "Cats", "raw_query": "watched cats, hated it"}, {})
        taste = dionysus._taste_block("movie")
        assert "liked these" in taste and "Dune" in taste and "did not like" in taste and "Cats" in taste
        assert {"Dune", "Cats"} <= {t for t in dionysus.db.seen_titles("movie")}         # never recommended again

    def test_finished_this_year_and_empty_states(self, dionysus):
        """Check that finished this year and empty states.

        Args:
            dionysus: The Dionysus leisure engine.
        """
        assert "empty" in dionysus.handle("show_list", {"raw_query": "what's on my watchlist"}, {})["response"]
        assert "Nothing finished" in dionysus.handle("show_list", {"raw_query": "what have i watched this year"}, {})["response"]
        dionysus.handle("finish_item", {"title": "Dune", "rating": "5"}, {})
        dionysus.handle("finish_item", {"title": "Heat", "rating": "4"}, {})
        out = dionysus.handle("show_list", {"raw_query": "what have i watched this year"}, {})["response"]
        assert out.startswith("2 finished this year:") and "Top rated: Dune." in out
        assert "What should I add" in dionysus.handle("list_add", {"raw_query": "add to my watchlist"}, {})["response"]


# ====================================================================== Orpheus craft

class TestSyllablesAndRhyme:
    """Tests for syllables and rhyme."""
    @pytest.mark.parametrize("word,n", [
        ("cat", 1), ("make", 1), ("table", 2), ("jumped", 1), ("wanted", 2), ("beautiful", 3), ("poetry", 3),
        ("fire", 1), ("library", 3), ("creation", 3), ("little", 2), ("cities", 2), ("houses", 2), ("evening", 2),
        ("everything", 4), ("sometime", 2), ("careful", 2), ("lonely", 2), ("lives", 1), ("boxes", 2), ("", 0)])
    def test_syllables(self, word, n):
        """Test syllables.

        Args:
            word: The word to work on.
            n: How many items to return.
        """
        from modules.orpheus.craft import count_syllables
        assert count_syllables(word) == n

    @pytest.mark.parametrize("a,b", [("beard", "feared"), ("see", "thee"), ("blue", "you"), ("light", "bite"),
                                     ("fade", "shade"), ("sky", "eye"), ("love", "above"), ("there", "air"),
                                     ("free", "sea"), ("rose", "those"), ("hen", "wren")])
    def test_rhymes(self, a, b):
        """Test rhymes.

        Args:
            a: The a.
            b: The b.
        """
        from modules.orpheus.craft import rhymes
        assert rhymes(a, b)

    @pytest.mark.parametrize("a,b", [("cat", "dog"), ("red", "blue"), ("love", "move"), ("light", "late"),
                                     ("tree", "tray"), ("rose", "rise"), ("", "x")])
    def test_not_rhymes(self, a, b):
        """Check behaviour with not rhymes.

        Args:
            a: The a.
            b: The b.
        """
        from modules.orpheus.craft import rhymes
        assert not rhymes(a, b)


class TestForms:
    """Tests for forms."""
    def test_haiku(self):
        """Test haiku."""
        from modules.orpheus.craft import analyse_form
        r = analyse_form(HAIKU)
        assert (r.form, r.fits, r.syllables) == ("haiku", True, [5, 7, 5])
        bad = analyse_form("An old silent pond\nA small green frog jumps into the pond\nSplash")
        assert bad.form == "haiku" and not bad.fits and "line 2 has 9 syllables, not 7" in bad.summary()

    def test_limerick(self):
        """Test limerick."""
        from modules.orpheus.craft import analyse_form
        r = analyse_form(LIMERICK)
        assert (r.form, r.fits, r.scheme) == ("limerick", True, "AABBA")

    def test_shakespeare_sonnet(self):
        """Test shakespeare sonnet."""
        from modules.orpheus.craft import analyse_form
        r = analyse_form(SONNET_18)
        assert r.scheme == "ABABCDCDEFEFGG" and r.form == "Shakespearean sonnet" and r.fits
        assert all(9 <= s <= 11 for s in r.syllables)

    def test_quatrain_and_free_verse(self):
        """Test quatrain and free verse."""
        from modules.orpheus.craft import analyse_form
        assert analyse_form("Roses are red\nViolets are blue\nSugar is sweet\nAnd so are you").form == "quatrain (ABCB)"
        assert analyse_form("the light\non the wall\nkept moving\nall afternoon").form == "free verse"
        assert analyse_form("").form == "nothing"


class TestWritingLog:
    """Tests for writing log."""
    def _log(self, tmp_path):
        """Log the ``TestWritingLog``.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.

        Returns:
            The result of log.
        """
        import sqlite3
        from modules.orpheus.craft import WritingLog
        return WritingLog(sqlite3.connect(tmp_path / "w.db"))

    def test_goal_streak_and_totals(self, tmp_path):
        """Test goal streak and totals.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        log = self._log(tmp_path)
        today = date(2026, 12, 18)
        assert log.streak(today) == 0
        for back, words in ((3, 600), (2, 550), (1, 700)):
            log.log(words, today - timedelta(days=back))
        assert log.streak(today) == 3                     # nothing today yet: the streak runs to yesterday
        log.set_goal(600)
        assert log.streak(today) == 1                     # the 550 day no longer counts
        log.log(300, today, "novel")
        log.log(400, today, "novel")
        assert log.words_on(today) == 700 and log.streak(today) == 2
        assert log.words_between(today - timedelta(days=6), today) == 2550
        assert log.by_project(today.replace(day=1)) == [("novel", 700)]
        log.set_goal(None)
        assert log.goal() is None
        with pytest.raises(ValueError):
            log.log(0, today)

    def test_engine_intents(self, tmp_path):
        """Test engine intents.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from modules.orpheus.engine import OrpheusEngine, _int_from
        eng = OrpheusEngine(llm=object(), db_path=tmp_path / "o.db")
        assert eng.handle("check_form", {"text": HAIKU}, {})["data"]["form"] == "haiku"
        assert "Paste the poem" in eng.handle("check_form", {}, {})["response"]
        eng.db.save("poem", LIMERICK, title="beard")
        assert eng.handle("check_form", {}, {})["response"].startswith("Checking your last poem: 5 lines")
        assert "goal set to 500" in eng.handle("writing_progress", {"raw_query": "set my writing goal to 500 words"}, {})["response"]
        r = eng.handle("log_words", {"raw_query": "I wrote 1.2k words on the novel", "project": "novel"}, {})
        assert r["response"].startswith("Logged 1,200 words on novel; 1,200 today. Goal of 500 reached.")
        assert "this week 1,200" in eng.handle("writing_progress", {"raw_query": "how's my writing going"}, {})["response"]
        assert "Removed" in eng.handle("writing_progress", {"raw_query": "remove my writing goal", "goal": "0"}, {})["response"]
        assert (_int_from("2k"), _int_from(None, "1,500 words"), _int_from(None, "none")) == (2000, 1500, None)


# ====================================================================== Prometheus price history

class TestPriceHistory:
    """Tests for price history."""
    def _engine_with_store(self, tmp_path):
        """Return the engine with store.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.

        Returns:
            The engine with store.
        """
        from modules.prometheus.engine import PrometheusEngine
        from modules.prometheus.monitor import MonitorStore
        store = MonitorStore(str(tmp_path / "m.db"))
        eng = PrometheusEngine.__new__(PrometheusEngine)
        eng._monitor_store = store
        return eng, store

    def test_history_is_recorded_and_summarised(self, tmp_path):
        """Check that history is recorded and summarised.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        eng, store = self._engine_with_store(tmp_path)
        t0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
        mid = store.add(name="headphones", url="https://shop.example/h", now=t0, track_price=True, target_price=9000)
        for day, price in ((0, 12000), (3, 10500), (6, 9500), (9, 9800)):
            store.record_success(mid, snapshot="x", now=t0 + timedelta(days=day), changed=True, price=price,
                                 currency="₹")
        store.record_success(mid, snapshot="x", now=t0 + timedelta(days=10), changed=False, price=None, currency="")
        assert [h["price"] for h in store.price_history(mid)] == [12000, 10500, 9500, 9800]
        r = eng.handle("price_history", {"name": "headphones"}, {})
        text = r["response"]
        assert text == ("headphones: now ₹9,800; lowest ₹9,500 (on 2026-12-07), highest ₹12,000, over 4 checks "
                        "since 2026-12-01. That's 18% down since tracking started. ₹800 above your target of ₹9,000.")
        store.remove(mid)
        assert store.price_history(mid) == []

    def test_choosing_and_empty_states(self, tmp_path):
        """Test choosing and empty states.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        eng, store = self._engine_with_store(tmp_path)
        assert "not tracking any prices" in eng.handle("price_history", {}, {})["response"]
        t0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
        a = store.add(name="laptop", url="https://a.example/l", now=t0, track_price=True)
        store.add(name="phone", url="https://a.example/p", now=t0, track_price=True)
        assert "Which one?" in eng.handle("price_history", {"raw_query": "price history"}, {})["response"]
        assert "haven't found a price" in eng.handle("price_history", {"name": "laptop"}, {})["response"]
        store.record_success(a, snapshot="x", now=t0, changed=True, price=50000, currency="₹")
        store.record_success(a, snapshot="x", now=t0 + timedelta(days=1), changed=True, price=48000, currency="₹")
        r = eng.handle("price_history", {"raw_query": "has the laptop got cheaper"}, {})["response"]
        assert "It's at its lowest right now." in r and "4% down" in r


def test_registered():
    """Test registered."""
    from modules.hecate.intent_registry import INTENT_MODULE_MAP as M
    for intent, mod in (("dionysus_list_add", "dionysus"), ("dionysus_show_list", "dionysus"),
                        ("dionysus_finish_item", "dionysus"), ("orpheus_check_form", "orpheus"),
                        ("orpheus_log_words", "orpheus"), ("orpheus_writing_progress", "orpheus"),
                        ("prometheus_price_history", "prometheus")):
        assert M[intent] == mod
