"""
tests/test_dionysus_party.py

Dionysus as host: the games of the party room and what each phone may know, who may enter, the planner, the games in the chat,
the deciders, and drinks.
"""
from __future__ import annotations

import json
import random
import re
import time
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import api_hub, book, skills
from modules.dionysus import arcade, bank, night_skills, party_skills, play_skills
from modules.dionysus.skills import SKILLS

ROOT = Path(__file__).resolve().parent.parent
AWAY = {"REMOTE_ADDR": "192.168.1.50"}


class Clock:
    """Time that a test moves."""

    now = 1000.0

    def __call__(self):
        """The time.

        Returns:
            float: Seconds.
        """
        return self.now


@pytest.fixture
def room():
    """A room with a clock of its own and the same dice each time.

    Returns:
        SimpleNamespace: ``r`` the room, ``t`` the clock, ``add`` and ``say``.
    """
    t = Clock()
    r = arcade.Room(t, random.Random(7))

    def add(*names):
        """Let players in.

        Args:
            *names: Their names.

        Returns:
            list: Their ids.
        """
        return [r.join(r.code, n)[0] for n in names]

    def after(seconds):
        """Let time pass.

        Args:
            seconds: How much.
        """
        t.now += seconds
        r.tick()
    return SimpleNamespace(r=r, t=t, add=add, after=after, see=lambda p="": r.state(p)["game"])


@pytest.fixture
def di(tmp_path, monkeypatch):
    """Dionysus with empty stores and no internet.

    Args:
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.

    Yields:
        DionysusEngine: The module.
    """
    from modules.dionysus.engine import DionysusEngine
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(book, "_open", {})
    monkeypatch.setattr(play_skills, "_GAME", {})
    monkeypatch.setattr(play_skills, "_seen", {})

    def offline(*a, **k):
        """There is no internet.

        Args:
            *a: Unused.
            **k: Unused.

        Raises:
            FreeAPIError: Always.
        """
        raise night_skills.FreeAPIError("offline")
    monkeypatch.setattr(api_hub, "get", offline)
    yield DionysusEngine()


def tell(d, text, **more):
    """Say something to Dionysus.

    Args:
        d: Dionysus.
        text: The words.
        **more: More details.

    Returns:
        dict: The answer.
    """
    hit = SKILLS.match(text)
    assert hit, f"not understood: {text}"
    return SKILLS.handle(d, hit[0].intent, {"raw_query": text, **more})


# -- the room ----------------------------------------------------------------------------------------------------------------

def test_the_code_lets_in_and_guessing_is_slow(room):
    """Wrong codes are refused, soon without a look at them; a name is cleaned and unique.

    Args:
        room: The room.
    """
    r = room.r
    a, key = r.join(r.code.lower(), "  Ri\x00ya\n <b>  ", "1")
    assert r.name(a) == "Riya <b>" and r.who(key) == a and r.who("") == "" and r.who("x") == ""
    assert r.name(r.join(r.code, "riya <B>")[0]) == "riya <B> 2"
    for bad in ("", "AAAAA", r.code + "A"):
        with pytest.raises(PermissionError):
            r.join(bad, "x", "2")
    for _ in range(6):
        with pytest.raises(PermissionError):
            r.join("QQQQQ", "x", "3") if r.code != "QQQQQ" else r.join("AAAAA", "x", "3")
    for _ in range(3):
        with pytest.raises(PermissionError):
            r.join("no", "x", "3")
    with pytest.raises(PermissionError, match="Wait"):
        r.join(r.code, "x", "3")                                  # even the right one, for a minute
    room.t.now += 61
    assert r.join(r.code, "x", "3")
    with pytest.raises(ValueError):
        r.join(r.code, " ")
    r.locked = True
    with pytest.raises(ValueError, match="locked"):
        r.join(r.code, "y")
    r.locked = False
    for i in range(arcade.MOST - len(r.players)):
        r.join(r.code, f"p{i}")
    with pytest.raises(ValueError, match="full"):
        r.join(r.code, "late")
    room.t.now += arcade.HOURS * 3600
    assert r.over


def test_a_state_holds_no_keys_and_no_secrets_of_others(room):
    """Whatever is played, the big screen and the other phones never get what only one may know.

    Args:
        room: The room.
    """
    ids = room.add("A", "B", "C", "D", "E", "F")
    r = room.r
    for key in arcade.GAMES:
        if key == "tune":
            continue
        r.play(key)
        for _ in range(6):
            for p in ["", *ids]:
                text = json.dumps(r.state(p, host=not p))
                assert not any(x["key"] in text for x in r.players.values())
                g = r.game
                if key == "quiz" and g.phase == "ask":
                    assert "right" not in r.state(p)["game"]
                if key == "impostor" and g.phase != "answer" and p in ("", g.bad):
                    assert g.words[(g.round - 1) % len(g.words)][0] not in json.dumps(r.state(p)["game"])
                if key == "impostor" and g.phase in ("talk", "vote") and p != g.bad:
                    assert "You are the impostor" not in text
                if key == "draw" and g.phase == "draw" and p != g.artist:
                    assert g.word not in json.dumps(r.state(p)["game"])
                if key == "charades" and g.phase in ("ready", "act") and p != g.actor:
                    assert g.titles[0] not in json.dumps(r.state(p)["game"])
                if key == "mafia" and g.phase != "end" and g.role.get(p) != "mafia":
                    assert "You are the mafia" not in text and " (mafia)" not in text
                if key == "bluff" and g.phase == "ask":
                    assert "right" not in r.state(p)["game"] and "by" not in r.state(p)["game"]
                if key == "tambola" and not p:
                    assert r.state("")["game"]["ticket"] is None
            r.game.next()
    r.stop()
    assert r.state()["game"] is None


def test_quiz_points_for_right_and_fast(room):
    """Half the points are for being right, half for speed; the first answer counts, and nobody waits when all have answered.

    Args:
        room: The room.
    """
    a, b, c = room.add("A", "B", "C")
    rows = [{"q": "?", "options": ["x", "y"], "right": 1}] * 2
    room.r.play("quiz", {"rows": rows})
    room.r.act(a, {"choice": 1})
    room.t.now += 10
    room.r.act(b, {"choice": 1})
    room.r.act(b, {"choice": 0})
    for bad in (5, -1, "1", None, 1.0):
        room.r.act(c, {"choice": bad})
    assert room.see()["phase"] == "ask" and room.see(b)["mine"] == 1
    room.r.act(c, {"choice": 0})
    g = room.see()
    assert g["phase"] == "answer" and g["right"] == 1 and g["counts"] == [1, 2]
    assert [x["points"] for x in g["scores"]] == [1000, 750, 0]
    room.after(8)
    assert room.see()["round"] == 2
    room.after(21)
    room.after(8)
    assert room.see()["phase"] == "end" and room.r.table()[0]["points"] == 1000
    with pytest.raises(ValueError):
        room.r.play("chess")
    with pytest.raises(ValueError, match="at least 5"):
        room.r.play("mafia")


def test_the_impostor_is_caught_only_by_a_clear_vote(room):
    """A majority gives two points each; a tie gives the impostor three.

    Args:
        room: The room.
    """
    ids = room.add("A", "B", "C", "D")
    room.r.play("impostor", {"n": 2})
    for clear in (True, False):
        g = room.r.game
        good = [p for p in ids if p != g.bad]
        room.r.act(good[0], {"player": g.bad})                    # nobody votes while they talk
        assert not g.votes
        g.next()
        room.r.act(g.bad, {"player": g.bad})
        assert not g.votes
        for i, p in enumerate(good):
            room.r.act(p, {"player": g.bad if clear or not i else good[0] if p != good[0] else good[1]})
        room.r.act(g.bad, {"player": good[0]})
        before = g.points[g.bad]
        assert g.phase == "answer" and g.caught is clear
        assert before >= (0 if clear else 3)
        g.next()
    assert room.see()["phase"] == "end"
    room.r.play("impostor")
    room.r.leave(room.r.game.bad)
    assert room.see()["phase"] == "answer"


def test_bluff_pays_for_truth_and_for_fooling(room):
    """Two for the dictionary, one for each person fooled, nothing for your own; the true meaning can't be typed in.

    Args:
        room: The room.
    """
    a, b, c = room.add("A", "B", "C")
    room.r.play("bluff")
    g = room.r.game
    truth = g.words[0][1]
    for bad in (truth, truth.upper() + ".", "x"):
        with pytest.raises(ValueError):
            room.r.act(a, {"text": bad})
    room.r.act(a, {"text": "A small green hat."})
    with pytest.raises(ValueError, match="same"):
        room.r.act(b, {"text": "a small green hat"})
    room.r.act(b, {"text": "a kind of soup"})
    room.r.act(c, {"text": "a slow dance"})
    rows = [t for _, t in g.rows]
    with pytest.raises(ValueError, match="own"):
        room.r.act(a, {"choice": rows.index("a small green hat")})
    room.r.act(a, {"choice": rows.index(truth)})
    room.r.act(b, {"choice": rows.index("a small green hat")})
    room.r.act(c, {"choice": rows.index("a small green hat")})
    assert g.phase == "answer" and g.points == Counter({a: 4})
    assert room.see()["by"][rows.index(truth)] == "the dictionary"


def test_drawing_takes_lines_from_the_painter_only(room):
    """Others can't draw, nonsense isn't kept, and the word is found whatever its capitals.

    Args:
        room: The room.
    """
    a, b, c = room.add("A", "B", "C")
    room.r.play("draw")
    g = room.r.game
    others = [p for p in (a, b, c) if p != g.artist]
    room.r.act(others[0], {"line": [0, 12, 1, 1, 2, 2]})
    for bad in ([0, 12, 1], [0, 12, 1, 1, 5000, 2], ["x"] * 6, [0, 12, 1, 1, 2.5, 2], [True] * 6, "line", [0] * 2000):
        room.r.act(g.artist, {"line": bad})
    assert g.strokes == []
    room.r.act(g.artist, {"line": [0, 12, 1, 1, 2, 2]})
    assert room.see(others[0])["strokes"] == [[0, 12, 1, 1, 2, 2]]
    room.r.act(g.artist, {"wipe": True})
    assert room.see()["strokes"] == [] and room.see()["canvas"] == 2
    room.r.act(g.artist, {"text": g.word})
    room.r.act(others[0], {"text": "zebra crossing"})
    room.r.act(others[0], {"text": g.word.upper()})
    assert g.points[others[0]] == 5 and g.points[g.artist] == 2 and not any(g.word in x["text"] for x in g.said)
    room.t.now += 50
    assert room.see(others[1])["hint"].startswith(g.word[0])
    room.r.act(others[1], {"text": g.word})
    assert g.phase == "answer" and g.points[others[1]] == 4


@pytest.mark.parametrize("seed", range(60))
def test_a_tambola_ticket_is_a_real_one(seed):
    """Three rows of five, every column used, in its ten and rising.

    Args:
        seed: For the dice.
    """
    t = arcade.ticket(random.Random(seed))
    assert [sum(n > 0 for n in r) for r in t] == [5, 5, 5]
    for c in range(9):
        col = [r[c] for r in t if r[c]]
        lo, hi = (1, 9) if c == 0 else (80, 90) if c == 8 else (c * 10, c * 10 + 9)
        assert col and col == sorted(set(col)) and all(lo <= n <= hi for n in col)


def test_tambola_checks_every_claim(room):
    """A claim before its time is refused; each prize goes once; the full house ends it.

    Args:
        room: The room.
    """
    a, b = room.add("A", "B")
    room.r.play("tambola")
    g = room.r.game
    g.next()
    for p in arcade.Tambola.PRIZES:
        if not g._has(a, p[0]):
            with pytest.raises(ValueError, match="Not yet"):
                room.r.act(a, {"claim": p[0]})
    top = [n for n in g.tickets[a][0] if n]
    g.called = top[:]
    room.r.act(a, {"claim": "top"})
    room.r.act(a, {"claim": "early"})
    with pytest.raises(ValueError, match="gone to A"):
        room.r.act(b, {"claim": "top"})
    room.r.act(a, {"claim": "nonsense"})
    g.host({"pause": True})
    room.t.now += 100
    assert room.see()["paused"] and g.phase == "call"
    g.host({"pause": False})
    g.called = list(range(1, 91))
    room.r.act(b, {"claim": "full"})
    assert g.phase == "end" and g.points == Counter({b: 6, a: 5})
    room.r.play("tambola")
    late = room.add("C")[0]
    assert room.see(late)["ticket"] is None
    for _ in range(100):
        room.r.game.next()
    assert sorted(room.r.game.called) == list(range(1, 91)) and room.r.game.phase == "end"


def test_mafia_nights_and_votes(room):
    """The doctor saves, the detective sees, a tie sends nobody away, and the game ends when one side has won.

    Args:
        room: The room.
    """
    ids = room.add(*"ABCDE")
    room.r.play("mafia")
    g = room.r.game
    by = {r: [p for p in ids if g.role[p] == r] for r in ("mafia", "doctor", "detective", "villager")}
    m, d, s, (v, w) = by["mafia"][0], by["doctor"][0], by["detective"][0], by["villager"]
    g.next()
    assert g.phase == "night" and "mafia" in room.see(m)["secret"] and "villager" in room.see(v)["secret"]
    with pytest.raises(ValueError, match="own"):
        room.r.act(m, {"player": m})
    for p, t in ((m, v), (d, v), (s, m), (v, w), (w, v)):
        room.r.act(p, {"player": t})
    assert g.phase == "day" and len(g.alive) == 5 and "doctor was in time" in g.news
    assert "mafia" in room.see(s)["note"] and "note" not in room.see(v)
    g.next()
    for p, t in ((m, v), (d, v), (s, m), (v, m), (w, w)):
        room.r.act(p, {"player": t})
    assert g.phase == "result" and len(g.alive) == 5              # two against two
    g.next()
    for p, t in ((m, v), (d, d), (s, w), (v, w), (w, v)):
        room.r.act(p, {"player": t})
    assert v not in g.alive and "villager" in g.news and "out" in room.see(v)["secret"] and "pick" not in room.see(v)
    room.r.act(v, {"player": m})
    g.next()
    room.r.act(v, {"player": m})
    assert g.phase == "vote" and v not in g.moves
    for p in (d, s, w):
        room.r.act(p, {"player": m})
    room.r.act(m, {"player": w})
    assert g.phase == "end" and "village has won" in g.news and g.points[d] == g.points[v] == 3 and not g.points[m]
    room.r.play("mafia")
    room.r.leave(next(p for p in ids if room.r.game.role[p] == "mafia"))
    assert room.r.game.phase == "end"


def test_the_smaller_games(room):
    """Buzzer, votes, majority, charades and the film that all want.

    Args:
        room: The room.
    """
    a, b, c, d = room.add("A", "B", "C", "D")
    r = room.r
    r.play("buzzer")
    for p in (b, a, b):
        r.act(p, {"buzz": True})
    r.game.host({"right": False})
    r.act(b, {"buzz": True})
    assert room.see()["order"] == ["A"] and room.see(a)["first"]
    r.game.host({"right": True})
    assert r.game.points == Counter({a: 1}) and room.see(b)["buzz"]
    r.play("likely")
    for p in (a, b, c):
        r.act(p, {"player": d})
    r.act(d, {"player": "nobody"})
    r.act(d, {"player": a})
    assert room.see()["result"][0] == {"name": "D", "votes": 3} and r.game.points[d] == 1
    r.play("rather")
    for p, x in ((a, 0), (b, 0), (c, 1), (d, 0)):
        r.act(p, {"choice": x})
    assert room.see()["counts"] == [3, 1] and r.game.points == Counter({a: 1, b: 1, d: 1})
    r.play("charades", {"kind": "hollywood"})
    g = r.game
    assert room.see(g.actor)["question"].startswith("You act") and sorted(map(len, g.teams)) == [2, 2]
    g.next()
    assert room.see(g.actor)["question"] in bank.CHARADES["hollywood"]
    r.act(next(p for p in (a, b, c, d) if p != g.actor), {"got": True})
    assert g.score == [0, 0]
    r.act(g.actor, {"got": True})
    r.act(g.actor, {"skip": True})
    assert g.score == [1, 0]
    r.play("match", {"kind": "horror"})
    assert all("horror" in f[2] for f in r.game.films)
    for p in (a, b, c, d):
        r.act(p, {"film": 0, "yes": False})
        r.act(p, {"film": 1, "yes": p != a})
    assert room.see()["phase"] == "ask"
    r.act(a, {"film": 2, "yes": True})
    r.act(a, {"film": 99, "yes": True})
    for p in (b, c, d):
        r.act(p, {"film": 2, "yes": True})
    assert room.see()["phase"] == "end" and room.see()["result"][0]["votes"] == 4
    with pytest.raises(ValueError, match="no songs"):
        r.play("tune")


def test_people_come_and_go_in_every_game(room):
    """Whoever joins or leaves in the middle, no game breaks.

    Args:
        room: The room.
    """
    rnd = random.Random(3)
    for key in arcade.GAMES:
        if key == "tune":
            continue
        for p in list(room.r.players):
            room.r.leave(p)
        ids = room.add(*"ABCDEFG")
        room.r.play(key)
        for step in range(60):
            for p in ids:
                b = rnd.choice(({"choice": rnd.randint(0, 3)}, {"player": rnd.choice(ids)}, {"text": rnd.choice(bank.DRAW)}, {"buzz": True}, {"claim": "early"}, {"got": True}, {"film": rnd.randint(0, 24), "yes": True}))
                try:
                    room.r.act(p, b)
                except ValueError:
                    pass                                          # a refusal is an answer
            if step % 12 == 5 and len(room.r.players) > 1:
                gone = rnd.choice(list(room.r.players))
                room.r.leave(gone)
                room.add(f"new{step}")
            if step % 3 == 0:
                room.r.game.next()
            room.after(rnd.choice((1, 30, 100)))
            for p in ["", *room.r.players]:
                json.dumps(room.r.state(p))


def test_song_wishes_and_haste(room):
    """Five wishes each, one vote each, the same song only once; a phone that floods is stopped.

    Args:
        room: The room.
    """
    a, b = room.add("A", "B")
    for i in range(5):
        room.r.act(a, {"do": "song", "title": f"Song {i}"})
    with pytest.raises(ValueError, match="five"):
        room.r.act(a, {"do": "song", "title": "one more"})
    room.r.act(b, {"do": "song", "title": "song 3"})
    top = room.r.state(b)["songs"][0]
    assert top["title"] == "Song 3" and top["votes"] == 2 and top["mine"] and len(room.r.songs) == 5
    room.r.act(b, {"do": "song", "vote": top["id"]})
    assert room.r.state(b)["songs"][0]["votes"] == 1
    with pytest.raises(ValueError, match="Slowly"):
        for _ in range(100):
            room.r.act(b, {"text": "x"})
    room.t.now += 6
    room.r.act(b, {"text": "x"})


# -- who may enter -------------------------------------------------------------------------------------------------------------

@pytest.fixture
def web(tmp_path):
    """The real web UI with a device hub, open to the home network.

    Args:
        tmp_path: A folder.

    Returns:
        SimpleNamespace: ``c`` a client, ``hub`` and ``di``.
    """
    from core.devices import DeviceHub
    from web_ui import HestiaWebUI
    hub = DeviceHub(str(tmp_path / "devices"), {}, None)
    hub.address = "http://192.168.1.20:5000"

    def make(**more):
        """A server.

        Args:
            **more: Its settings.

        Returns:
            Any: A client.
        """
        from modules.dionysus.engine import DionysusEngine
        ui = HestiaWebUI(memory=None, process_fn=lambda t: t, devices=hub, host="0.0.0.0", session_key_file=str(tmp_path / "k"), **more)
        ui.dionysus = SimpleNamespace(room=None, devices=hub)
        for n in ("open_room", "begin_game", "show_party"):
            setattr(ui.dionysus, n, getattr(DionysusEngine, n).__get__(ui.dionysus))
        return SimpleNamespace(c=ui.app.test_client(), ui=ui, di=ui.dionysus)
    return SimpleNamespace(make=make, hub=hub)


@pytest.mark.parametrize("password", [None, "correct horse"])
def test_guests_reach_the_party_and_nothing_else(web, password):
    """Closed, there is no way in; open, only the guests' three addresses are.

    Args:
        web: The server.
        password: With and without one.
    """
    s = web.make(**({"password": password} if password else {}))
    guest = {"environ_base": AWAY}
    assert s.c.get("/play", **guest).status_code == 302 and s.c.post("/api/play/join", json={}, **guest).status_code == 401
    r = s.di.open_room()
    assert s.c.get("/play", **guest).status_code == 200
    for p in ("/", "/party", "/party/screen", "/api/party", "/api/party/screen", "/api/devices", "/api/history", "/api/chat", "/play/", "/api/play/x", "/api/play/../devices"):
        assert s.c.get(p, **guest).status_code in (302, 401, 404, 405, 308), p
        assert s.c.post(p, json={"do": "close"}, **guest).status_code in (302, 401, 404, 405, 308), p
    assert s.di.room is r
    assert s.c.get("/api/play", **guest).status_code == 403
    assert s.c.post("/api/play/join", json={"code": "wrong", "name": "x"}, **guest).status_code == 403
    assert s.c.post("/api/play/join", json={"code": r.code, "name": "x"}, headers={"Origin": "https://evil.example"}, **guest).status_code == 403
    assert s.c.post("/api/play/join", data="x", **guest).status_code == 415
    key = s.c.post("/api/play/join", json={"code": r.code, "name": "Riya"}, **guest).get_json()["key"]
    h = {"headers": {"X-Play": key}, **guest}
    assert s.c.get("/api/play", **h).get_json()["me"]["name"] == "Riya"
    assert s.c.get("/api/history", **h).status_code in (302, 401)
    assert s.c.post("/api/play", data=json.dumps({"text": "x" * 70000}), content_type="application/json", **h).status_code == 415
    assert s.c.post("/api/play", json={"do": "leave"}, **h).get_json()["gone"]
    assert s.c.get("/api/play", **h).status_code == 403
    s.di.room = None
    assert s.c.get("/api/play", **h).status_code == 401


def test_a_tv_may_open_the_big_screen_only(web):
    """Its key opens the screen, which holds no secrets, and not the host's page.

    Args:
        web: The server.
    """
    s = web.make()
    _, key = web.hub.add("Bravia", "tv", "tv")
    h = {"headers": {"Authorization": "Bearer " + key}, "environ_base": AWAY}
    assert s.c.get("/party/screen", **h).status_code == 200 and s.c.get("/api/party/screen", **h).get_json() == {"open": False}
    r = s.di.open_room()
    d = s.c.get("/api/party/screen", **h).get_json()
    assert d["code"] == r.code and "<svg" in d["qr"] and "games" not in d and "qr" not in s.c.get(f"/api/party/screen?qr={r.code}", **h).get_json()
    assert s.c.get("/party", **h).status_code == 302 and s.c.post("/api/party", json={"do": "close"}, **h).status_code == 403


def test_the_hosts_buttons(web, monkeypatch):
    """Opening needs a clear yes, and each button does its work.

    Args:
        web: The server.
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.setattr(night_skills, "trivia", lambda s, n: bank.quiz("", n))
    s = web.make()

    def do(ok=200, **b):
        """Press a button.

        Args:
            ok: The answer expected.
            **b: Its details.

        Returns:
            dict: The state.
        """
        a = s.c.post("/api/party", json=b)
        assert a.status_code == ok, (b, a.get_json())
        return a.get_json()
    assert "ask you" in do(400, do="open")["error"] and s.di.room is None
    do(400, do="play", game="quiz")
    assert do(do="open", sure=True)["open"] and len(do(do="lock", on=False)["games"]) == 12
    a = s.di.room.join(s.di.room.code, "A")[0]
    s.di.room.join(s.di.room.code, "B")
    st = do(do="play", game="quiz", about="india")
    assert st["game"]["phase"] == "ask"
    assert do(do="next", seq=st["seq"], phase="ask")["game"]["phase"] == "answer"
    assert do(do="next", seq=st["seq"], phase="ask")["game"]["phase"] == "answer"       # pressed as the time ran out: not twice
    do(400, do="play", game="mafia")
    assert "TV" in do(400, do="tv")["error"]
    assert len(do(do="out", player=a)["players"]) == 1
    assert do(do="stop")["game"] is None
    assert do(do="close") == {"open": False}
    assert s.c.post("/api/party", data="x").status_code == 415
    s.ui.dionysus = None
    assert s.c.get("/api/party").status_code == 404


def test_only_new_lines_of_a_drawing_are_sent(web):
    """A page says how many lines it has.

    Args:
        web: The server.
    """
    s = web.make()
    r = s.di.open_room()
    for n in "AB":
        r.join(r.code, n)
    r.play("draw")
    for i in range(3):
        r.act(r.game.artist, {"line": [0, 12, i, 1, 2, 2]})
    g = s.c.get("/api/party?canvas=1&lines=2").get_json()["game"]
    assert g["from"] == 2 and g["strokes"] == [[0, 12, 2, 1, 2, 2]]
    assert len(s.c.get("/api/party?canvas=9&lines=2").get_json()["game"]["strokes"]) == 3


def test_what_guests_type_is_never_markup():
    """The pages set names and guesses as text only, and the guests' page doesn't load Hestia's own script."""
    for f in ("templates/play.html", "templates/party.html", "templates/party_screen.html", "static/party.js"):
        t = (ROOT / f).read_text(encoding="utf-8")
        assert "innerHTML" not in t and "insertAdjacentHTML" not in t and "document.write" not in t, f
    assert "app.js" not in (ROOT / "templates/play.html").read_text(encoding="utf-8")
    assert "'/play'" not in (ROOT / "static/sw.js").read_text(encoding="utf-8")


def test_the_room_by_word(di):
    """It asks before guests are let in, says so when phones can't reach it, and starts games.

    Args:
        di: Dionysus.
    """
    assert tell(di, "start tambola in the party room")["data"]["status"] == "cannot"
    r = tell(di, "open the party room")
    assert r["needs_confirmation"] and di.room is None
    assert tell(di, "open the party room", sure="made up")["needs_confirmation"] and di.room is None
    done = SKILLS.handle(di, r["confirm_intent"], {"raw_query": "open the party room", **r["confirm_entities"]})
    assert di.room.code in done["response"] and "webui.host" in done["response"]
    shown = []
    di.devices = SimpleNamespace(address="http://192.168.1.20:5000", show=lambda t, **k: shown.append(t) or 1)
    assert "192.168.1.20:5000/play" in tell(di, "open the party room")["response"]
    assert tell(di, "show the party on the TV")["data"]["status"] == "ok" and shown == ["http://192.168.1.20:5000/party/screen"]
    di.room.join(di.room.code, "A")
    assert "started" in tell(di, "start a quiz about india in the party room")["response"] and len(di.room.game.rows) == 6
    assert tell(di, "play name that tune with Arijit Singh on the phones")["data"]["status"] == "cannot"
    assert "can play" in tell(di, "start poker in the party room")["response"]
    assert tell(di, "stop the party game")["data"]["status"] == "ok" and di.room.game is None
    assert "closed" in tell(di, "close the party room")["response"] and di.room is None


# -- the planner -----------------------------------------------------------------------------------------------------------------

def test_a_party_from_the_first_word_to_the_last_rupee(di):
    """Plan, guests, tasks, invitation, costs.

    Args:
        di: Dionysus.
    """
    assert tell(di, "show the party plan")["data"]["status"] == "cannot"
    day = date.today() + timedelta(days=30)
    r = tell(di, f"plan a birthday party on {day.day} {day:%B} at 8 pm for 20 people with 8,000 rupees")
    assert {k: r["data"][k] for k in ("day", "at", "people", "budget")} == {"day": day.isoformat(), "at": "20:00", "people": 20, "budget": 8000}
    assert "in 30 days" in r["response"] and "Still open" not in r["response"]
    assert "3 in all" in tell(di, "add Riya, Arjun and Dev to the party")["response"]
    assert "already" in tell(di, "add riya to the party")["response"]
    tell(di, "Riya and Arjun are coming to the party")
    assert "not coming" in tell(di, "Dev can't come to the party")["response"]
    assert "allergic to peanuts" in tell(di, "Riya is allergic to peanuts for the party")["response"]
    assert tell(di, "Zoe is coming to the party")["data"]["status"] == "cannot"
    who = tell(di, "who is coming to the party")["response"]
    assert "Coming: Riya (allergic to peanuts), Arjun" in who and "Not coming: Dev" in who
    assert "allergic to peanuts" in tell(di, "how much food do we need for the party")["response"]
    left = tell(di, "what is left to do for the party")["data"]["left"]
    assert "invitations" in tell(di, "tick off the invitations for the party")["response"]
    assert tell(di, "what is left to do for the party")["data"]["left"] == left - 1
    assert tell(di, "tick off the elephant for the party")["data"]["status"] == "cannot"
    inv = tell(di, "write a funny party invitation at Juhu Beach, gate 2")
    card, ics = (Path(f).read_text(encoding="utf-8") for f in inv["data"]["files"])
    assert "Juhu Beach, gate 2" in card and "LOCATION:Juhu Beach\\, gate 2" in ics and f"DTSTART:{day:%Y%m%d}T200000" in ics
    tell(di, "Riya paid 1200 for the cake for the party")
    assert "of ₹8,000" in tell(di, "I paid 300 for the party")["response"]
    r = tell(di, "who owes whom for the party")
    assert r["data"]["payments"] == [("Arjun", "Riya", 500), ("you", "Riya", 200)]
    assert "20:00 doors open" in tell(di, "make a timeline for the party")["response"]
    move = day + timedelta(days=7)
    assert tell(di, f"move the party to {move.day} {move:%B}")["data"]["status"] == "ok" and party_skills._party()["day"] == move.isoformat()
    ask = tell(di, "cancel the party")
    assert ask["needs_confirmation"] and party_skills._party(False)
    SKILLS.handle(di, ask["confirm_intent"], {"raw_query": "cancel the party", **ask["confirm_entities"]})
    assert party_skills._party(False) is None and not book.book("dionysus").all("guest") and not book.book("dionysus").all("cost")


@pytest.mark.parametrize("words,people,budget", [("plan a party for 12 under 5k", 12, 5000), ("plan a farewell party for 30 guests within 15000", 30, 15000), ("throw a party with 25 friends", 25, None), ("plan a housewarming for 8 people with a budget of 3000", 8, 3000), ("plan a party", None, None)])
def test_numbers_in_a_plan(di, words, people, budget):
    """People are people and rupees are rupees.

    Args:
        di: Dionysus.
        words: The request.
        people: How many.
        budget: The money.
    """
    d = tell(di, words)["data"]
    assert (d.get("people"), d.get("budget")) == (people, budget)


def test_costs_settle_to_nothing():
    """After the payments everybody has paid the same, to the rupee."""
    rnd = random.Random(1)
    for _ in range(100):
        people = [f"p{i}" for i in range(rnd.randint(2, 9))]
        paid = {p: float(rnd.randint(0, 5000)) for p in rnd.sample(people, rnd.randint(1, len(people)))}
        got = party_skills.settle(paid, people)
        bal = {p: paid.get(p, 0.0) for p in people}
        for a, b, x in got:
            bal[a] += x
            bal[b] -= x
        assert len(got) < len(people) and all(abs(v - sum(paid.values()) / len(people)) <= len(people) + 1 for v in bal.values())


def test_quantities_grow_with_people():
    """More people never need less, and children need less than adults."""
    num = lambda s: float(re.search(r"[\d.]+", s)[0])             # noqa: E731
    for alcohol in (True, False):
        small, large = dict(party_skills.amounts(10, alcohol=alcohol)), dict(party_skills.amounts(40, alcohol=alcohol))
        assert all(num(large[k]) > num(small[k]) for k in small)
    assert num(dict(party_skills.amounts(20, kids=10))["rice, raw"]) < num(dict(party_skills.amounts(20))["rice, raw"])
    assert not any("alcohol" in k for k, _ in party_skills.amounts(10))


# -- games in the chat -------------------------------------------------------------------------------------------------------------

def test_short_answers_belong_to_a_game_only_while_it_is_open(di):
    """"a" is nothing without a game, other sentences stay with the others, and after the end all is as before.

    Args:
        di: Dionysus.
    """
    others = ("what time is it", "turn on the lights", "hello", "stop the music", "add milk to the shopping list", "remind me to call mum")
    for t in ("a", "7", "rock", "give me a hint", "i give up", "next one", *others):
        assert SKILLS.match(t) is None, t
    for g in ("hangman", "tic tac toe", "guess the number", "rock paper scissors", "riddles", "emoji films", "trivia", "a word game"):
        tell(di, f"let's play {g}")
        for t in others:
            assert SKILLS.match(t) is None, (g, t)
        assert "over" in tell(di, "stop the game")["response"], g
        assert SKILLS.match("a") is None
    tell(di, "let's play hangman")
    play_skills._GAME["at"] = time.time() - 1300
    assert SKILLS.match("a") is None


def test_hangman_and_the_word_game(di):
    """Letters, the whole word, the last miss, and squares that count double letters rightly.

    Args:
        di: Dionysus.
    """
    tell(di, "let's play hangman")
    play_skills._GAME["word"] = "gulab jamun"
    assert "A is in it" in tell(di, "a")["response"] and "had A already" in tell(di, "a")["response"]
    assert "No X" in tell(di, "x")["response"]
    assert tell(di, "gulab jamun")["data"]["won"] and not play_skills._GAME
    tell(di, "let's play hangman")
    play_skills._GAME["word"] = "tea"
    for c in "bcdfgh":
        tell(di, c)
    assert "It was \"tea\"" in tell(di, "i")["response"]
    assert "1 of 2" in tell(di, "my game scores")["response"]
    assert play_skills.marks("sleep", "speed") == "🟩⬛🟩🟩🟨"
    assert play_skills.marks("eerie", "crane") == "⬛⬛🟨⬛🟩" and play_skills.marks("crane", "crane") == "🟩" * 5
    tell(di, "let's play a word game")
    play_skills._GAME["word"] = "crane"
    assert "5 tries left" in tell(di, "eerie")["response"] and tell(di, "crane")["data"]["won"]


def test_nobody_beats_her_at_noughts_and_crosses():
    """Every game that you can play is tried."""
    def go(b):
        """All replies to a board.

        Args:
            b: The board with you to move.
        """
        for i in range(9):
            if b[i] == " ":
                n = b[:i] + "X" + b[i + 1:]
                w = play_skills.winner(n)
                assert w != "X"
                if not w:
                    j = play_skills.best(n)[1]
                    n = n[:j] + "O" + n[j + 1:]
                    if not play_skills.winner(n):
                        go(n)
    go(" " * 9)


def test_riddles_films_and_trivia(di):
    """Right goes on, three wrong tries tell the answer, and without the internet the built-in questions come.

    Args:
        di: Dionysus.
    """
    tell(di, "let's play riddles")
    a = play_skills._GAME["answer"]
    assert tell(di, f"is it {a}" if not a.startswith("they") else a)["data"].get("right") is True
    for _ in range(2):
        assert "Try again" in tell(di, "is it a flying submarine")["response"]
    assert "It is" in tell(di, "is it a flying submarine")["response"]
    tell(di, "stop the game")
    tell(di, "play trivia about india")
    assert len(play_skills._GAME["rows"]) == 6
    for _ in range(6):
        r = tell(di, "abcd"[play_skills._GAME["row"]["right"]])
    assert "6 of 6" in r["response"] and r["data"]["over"]


def test_trivia_from_the_internet_is_decoded(monkeypatch):
    """Open Trivia sends its text encoded.

    Args:
        monkeypatch: Pytest's monkeypatch.
    """
    row = {"question": "What%20is%201%20%2B%201%3F", "correct_answer": "2", "incorrect_answers": ["3", "%26", "5"]}
    seen = {}
    monkeypatch.setattr(api_hub, "get", lambda s, u, p=None, **k: seen.update(p) or {"response_code": 0, "results": [row] * 7})
    got = play_skills.trivia("science", 7)
    assert seen["category"] == 17 and got[0]["q"] == "What is 1 + 1?" and got[0]["options"][got[0]["right"]] == "2" and "&" in got[0]["options"]
    monkeypatch.setattr(api_hub, "get", lambda *a, **k: {"response_code": 5, "results": []})
    assert len(play_skills.trivia("", 7)) == 7


# -- chance and people ----------------------------------------------------------------------------------------------------------------

def test_dice_coins_and_choices(di):
    """The numbers fit the dice, and impossible ones are refused.

    Args:
        di: Dionysus.
    """
    for _ in range(50):
        d = tell(di, "roll 2d6+3")["data"]
        assert d["total"] == sum(d["dice"]) + 3 and all(1 <= x <= 6 for x in d["dice"])
    assert len(tell(di, "roll two dice")["data"]["dice"]) == 2 and tell(di, "roll a 20-sided dice")["data"]["total"] <= 20
    assert tell(di, "roll 200d6")["data"]["status"] == "cannot" and tell(di, "flip a coin")["data"]["result"] in ("heads", "tails")
    assert len(set(tell(di, "draw 52 cards")["data"]["cards"])) == 52
    assert 3 <= tell(di, "pick a number between 3 and 5")["data"]["result"] <= 5
    assert tell(di, "pick one: pizza, dosa or momos")["data"]["from"] == ["pizza", "dosa", "momos"]
    assert SKILLS.match("pick up milk and eggs") is None
    t = tell(di, "split Riya 9, Arjun 8, Dev 2 and Isha 1 into 2 teams")["data"]["teams"]
    assert {frozenset(x) for x in t} == {frozenset(("Riya", "Isha")), frozenset(("Arjun", "Dev"))}
    assert sorted(map(len, tell(di, "split A, B, C, D and E into 2 teams")["data"]["teams"])) == [2, 3]


def test_secret_santa_keeps_the_secret(di):
    """Nobody draws themselves or a pair kept apart; the answer names no result; each file holds one.

    Args:
        di: Dionysus.
    """
    people = [f"P{i}" for i in range(6)]
    for seed in range(100):
        d = play_skills.santa(people, [("p0", "P1")], random.Random(seed))
        assert sorted(d.values()) == people and all(a != b for a, b in d.items()) and d["P0"] != "P1" and d["P1"] != "P0"
    with pytest.raises(ValueError):
        play_skills.santa(["a", "b", "c"], [("a", "b")], random.Random(1))
    r = tell(di, "draw secret santa for Riya, Arjun, Dev, Isha but not Riya and Arjun, budget 500")
    assert len(r["data"]["files"]) == 4 and "Santa of" not in json.dumps(r)
    texts = {re.search(r"Dear (\w+)", t)[1]: t for t in (Path(f).read_text(encoding="utf-8") for f in r["data"]["files"])}
    assert "500 rupees" in texts["Riya"] and "\nArjun\n" not in texts["Riya"]


def test_prompts_come_once_each(di):
    """All of a pile come before one comes again, and a pass is always allowed.

    Args:
        di: Dionysus.
    """
    got = [tell(di, "would you rather")["response"] for _ in bank.RATHER]
    assert len(set(got)) == len(bank.RATHER)
    assert "may pass" in tell(di, "truth or dare")["response"]
    assert tell(di, "bollywood charades")["data"]["pile"] == "bollywood"
    assert not re.search(r"\b(?:drink|shot|kiss|strip|naked|beer)\b", " ".join([*bank.TRUTHS, *bank.DARES, *bank.NEVER]), re.I)


def test_the_built_in_material_is_sound():
    """Every question has four different answers, and every riddle accepts its own."""
    for s in bank.SUBJECTS:
        rows = bank.quiz(s, 99)
        assert len(rows) >= 2 and all(len(set(r["options"])) == 4 for r in rows), s
    assert all(re.search(rx, a, re.I) for _, a, rx in (*bank.RIDDLES, *bank.EMOJI))
    assert all(len(w) == 5 for w in bank.WORDS) and len(set(bank.WORDS)) == len(bank.WORDS)
    assert all(bank.subject_of(s) == s for s in bank.SUBJECTS)


def test_bucket_list_diary_and_year(di):
    """Wishes, moments, and the look back.

    Args:
        di: Dionysus.
    """
    assert tell(di, "my year in fun")["data"]["status"] == "cannot"
    tell(di, "add skydiving to my bucket list")
    assert "Done" in tell(di, "tick off skydiving from my bucket list")["response"]
    tell(di, "fun diary: we danced on the roof")
    y = tell(di, "my year in fun")["response"]
    assert "skydiving" in y.lower() and "we danced on the roof" in y


def test_gifts_and_themes_fit(di):
    """The price limit holds, and a festival gets its own theme.

    Args:
        di: Dionysus.
    """
    r = tell(di, "gift ideas for Riya who likes cooking under 800")
    assert "Riya" in r["response"] and all(int(x.replace(",", "")) <= 800 for x in re.findall(r"₹([\d,]+)", r["response"]))
    assert tell(di, "what can we do for holi")["data"]["themes"] == ["Holi garden"]
    assert tell(di, "date night ideas at home")["data"]["ideas"]


# -- drinks and music ----------------------------------------------------------------------------------------------------------------------

MOJITO = {"idDrink": "1", "strDrink": "Mojito", "strAlcoholic": "Alcoholic", "strGlass": "Highball glass", "strInstructions": "Muddle.", "strIngredient1": "Light rum", "strMeasure1": "2-3 oz ", "strIngredient2": "Lime", "strMeasure2": "1 1/2 oz ", "strIngredient3": "Milk", "strMeasure3": None}


def test_a_drink_asks_apollo_first(di, monkeypatch):
    """An allergy hides the recipe, a caution is said, and alcohol brings its line.

    Args:
        di: Dionysus.
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.setattr(api_hub, "get", lambda s, u, p=None, **k: {"drinks": [MOJITO]})
    asked, answer = [], {"blocked": "", "allergies": [], "cautions": ["Alcohol and metronidazole don't go together."]}
    di.queries = SimpleNamespace(ask=lambda mod, name, p, default=None: asked.append((mod, name, p)) or answer)
    r = tell(di, "how do I make a mojito")["response"]
    assert "45 ml Lime" in r and "60-90 ml Light rum" in r and "metronidazole" in r and "nobody drives" in r and asked[0][:2] == ("apollo", "food_check")
    assert {"rum", "alcohol"} <= {w for x in asked[0][2]["items"] for w in x["name"].split()}
    answer.update(blocked="milk", allergies=["milk"])
    r = tell(di, "how do I make a mojito")
    assert r["data"]["blocked"] and "Muddle" not in r["response"]
    assert "allergic" in tell(di, "cocktails with lime")["response"]


def test_apollo_really_knows_alcohol(tmp_path, monkeypatch):
    """The real check warns about a medicine that doesn't go with alcohol.

    Args:
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.
    """
    from modules.apollo import care_skills
    from modules.apollo.engine import ApolloEngine
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(book, "_open", {})
    ap = ApolloEngine(db_path=tmp_path / "a.db")
    ap.queries = SimpleNamespace(ask=lambda *a, default=None, **k: default)
    care_skills.file_().add("medicine", "Metronidazole", on=True)
    d = SimpleNamespace(queries=SimpleNamespace(ask=lambda mod, name, p, default=None: ap.query_food_check(p)))
    assert "Metronidazole" in night_skills._apollo(d, MOJITO)[1]
    care_skills.file_().add("record", "milk", sort="allergy")
    assert night_skills._apollo(d, MOJITO)[0]
    assert not night_skills._apollo(d, {**MOJITO, "strIngredient3": None})[0]


def test_counting_drinks_never_allows_driving(di):
    """Grams are right, and the answer is no whatever was drunk.

    Args:
        di: Dionysus.
    """
    r = tell(di, "how much alcohol is in 3 beers and a whisky")
    assert r["data"]["grams"] == round(3 * 330 * .05 * .789 + 30 * .428 * .789)
    for t in ("can i drive after 1 beer", "i had 2 beers, can i drive"):
        assert "Don't drive" in tell(di, t)["response"]
    assert "112" in tell(di, "how much alcohol is in 6 large pegs of rum")["response"]
    assert SKILLS.match("i had 2 beers") is None                  # that is for the food log


def _deezer(n=80):
    """An answer of Deezer.

    Args:
        n: How many songs.

    Returns:
        dict: The answer.
    """
    return {"data": [{"id": i, "title": f"Song {i} (Official Video)", "artist": {"name": f"Artist {i % 12}"}, "album": {"title": "x"}, "link": "https://www.deezer.com/track/1", "preview": f"https://cdn/{i}.mp3", "rank": 900000 - i * 5000, "duration": 200} for i in range(n)]}


def test_playlist_and_tunes(di, monkeypatch):
    """The best known songs lie in the third quarter, no artist follows himself, and a tune has four titles.

    Args:
        di: Dionysus.
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.setattr(night_skills.hub, "get", lambda *a, **k: _deezer())
    r = tell(di, "make a party playlist with bollywood for 2 hours")
    songs = r["data"]["songs"]
    assert 1.9 <= r["data"]["hours"] <= 2.1 and all(a["artist"] != b["artist"] for a, b in zip(songs, songs[1:-1]))
    best = [int(s["title"].split()[1]) for s in songs]
    n = len(best)
    assert sum(best[int(n * .6):int(n * .8)]) / len(best[int(n * .6):int(n * .8)]) < sum(best[:5]) / 5
    assert "music.youtube.com" in Path(r["data"]["file"]).read_text(encoding="utf-8")
    rows = night_skills.tunes("x")
    assert len(rows) == 8 and all(len(set(t["options"])) == 4 and "Official" not in t["options"][t["right"]] and t["sound"].startswith("https://") for t in rows)
    monkeypatch.setattr(night_skills.hub, "get", lambda *a, **k: _deezer(3))
    assert night_skills.tunes("x") == [] and tell(di, "make a party playlist")["data"]["status"] == "cannot"


def test_sentences_of_others_stay_with_them():
    """What sounds alike but belongs to another module isn't taken."""
    for t in ("play some music", "start a timer", "plan my week", "what's left to do today", "add milk to the list", "who is coming to the meeting", "split the bill between Riya and me", "how much protein is in 3 eggs", "how much rice do we have", "Riya paid 1200 for the cake", "how to make dal", "how do i make tea", "show my plan", "write an email", "make a playlist", "open the door", "close the game", "what should i give the baby for fever", "remind me about the party tomorrow", "toss the old files", "make 3 backups of the project", "choose a good laptop for me"):
        got = skills.classify(t)
        assert not (got or "").startswith("dionysus_") or got in ("dionysus_songs", "dionysus_listen"), (t, got)
