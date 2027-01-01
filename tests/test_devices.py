"""Tests for the device hub: keys and codes, what each key opens, readings, files, errands, notifications, the TV, the companion and the installers."""
import importlib.util
import io
import json
import os
import sqlite3
import sys
import threading
import time
import types
import urllib.error
import xml.dom.minidom
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import device_links, device_words, skills  # noqa: E402
from core.devices import DeviceHub, safe_name, shown_code  # noqa: E402
from core.request_origin import request_from  # noqa: E402
from core.web_push import WebPush, encrypt, unb64  # noqa: E402

AWAY = {"REMOTE_ADDR": "192.168.1.30"}


@pytest.fixture(autouse=True)
def _no_devices():
    """Start and end without connected devices.

    Yields:
        None: Nothing.
    """
    device_words.names([])
    device_words.hub("laptop")
    yield
    device_words.names([])


@pytest.fixture()
def hub(tmp_path):
    """A hub.

    Args:
        tmp_path: Pytest's folder.

    Returns:
        DeviceHub: The hub.
    """
    return DeviceHub(str(tmp_path / "devices"))


def web(hub, **more):
    """The web page with a hub.

    Args:
        hub: The hub.
        **more: Passed on to the page.

    Returns:
        HestiaWebUI: The page.
    """
    from web_ui import HestiaWebUI
    memory = types.SimpleNamespace(db=types.SimpleNamespace(get_recent_interactions=lambda n: [], get_all_facts=lambda: []), set_device_location=lambda *a, **k: None)
    return HestiaWebUI(memory=memory, process_fn=more.pop("process_fn", lambda t: f"heard {t}"), devices=hub, session_key_file=str(hub.folder / "session.key"), **more)


def join(client, hub, scope="owner", name="Phone", **env):
    """Join through the web page.

    Args:
        client: The test client.
        hub: The hub.
        scope: The access.
        name: The name.
        **env: Unused.

    Returns:
        dict: The answer.
    """
    r = client.post("/api/devices/join", json={"code": hub.new_code(scope), "name": name, "kind": "phone"}, environ_base=AWAY)
    assert r.status_code == 200, r.get_json()
    return r.get_json()


# -- codes and keys --------------------------------------------------------------------------------------------------
def test_a_code_works_once_and_not_after_ten_minutes(tmp_path):
    """One use, ten minutes, and only hashes are stored."""
    now = [1000.0]
    hub = DeviceHub(str(tmp_path), clock=lambda: now[0])
    code = hub.new_code()
    d, token = hub.claim(shown_code(code).lower(), "My phone", "phone")
    assert hub.authenticate(token).id == d.id
    with pytest.raises(PermissionError):
        hub.claim(code, "again", "phone")
    late = hub.new_code()
    now[0] += 601
    with pytest.raises(PermissionError):
        hub.claim(late, "late", "phone")
    raw = b"".join(p.read_bytes() for p in tmp_path.glob("devices.db*"))
    assert token.encode() not in raw and code.encode() not in raw


def test_guessing_codes_is_stopped(hub):
    """Ten wrong tries from one address, and even the right code is refused there."""
    for _ in range(10):
        with pytest.raises(PermissionError):
            hub.claim("AAAA-AAAA", "x", "phone", who="1.2.3.4")
    with pytest.raises(PermissionError, match="Too many"):
        hub.claim(hub.new_code(), "x", "phone", who="1.2.3.4")
    assert hub.claim(hub.new_code(), "x", "phone", who="5.6.7.8")


def test_a_code_made_by_another_process_works(hub):
    """``scripts/devices.py`` makes codes while Hestia runs."""
    code = DeviceHub(str(hub.folder)).new_code("sync")
    assert hub.claim(code, "PC", "desktop")[0].scope == "sync"


def test_removing_a_device_ends_its_access(hub):
    """The key stops working at once, and names stay unique."""
    a, token = hub.add("Phone", "phone", "owner")
    b, _ = hub.add("Phone", "phone", "owner")
    assert (a.name, b.name) == ("Phone", "Phone 2")
    assert hub.remove(a.id) and hub.authenticate(token) is None and not hub.remove(a.id)


# -- what each key opens ---------------------------------------------------------------------------------------------------
def test_without_a_password_only_this_computer_and_devices_get_in(hub):
    """Another address, a tunnel or a borrowed name needs a key."""
    ui = web(hub, host="0.0.0.0")
    c = ui.app.test_client()
    assert c.get("/api/devices").status_code == 200
    assert c.get("/api/devices", environ_base=AWAY).status_code == 401
    assert c.get("/", environ_base=AWAY).headers["Location"].endswith("/join")
    assert c.get("/api/devices", headers={"X-Forwarded-For": "100.64.0.1"}).status_code == 401
    assert c.get("/api/devices", headers={"Host": "evil.example"}).status_code == 401
    assert c.post("/api/devices/code", json={}, headers={"Origin": "https://evil.example"}).status_code == 403


def test_a_proxied_request_is_seen_as_remote_behind_the_real_server(hub):
    """Waitress must not hide that a request came through a tunnel."""
    ui = web(hub, host="127.0.0.1", port=0)
    seen = {}

    def serve(app, **k):
        """Keep the settings.

        Args:
            app: The app.
            **k: The settings.
        """
        seen.update(k)
    import waitress
    old, waitress.serve = waitress.serve, serve
    try:
        ui._run()
    finally:
        waitress.serve = old
    assert seen["clear_untrusted_proxy_headers"] is False


def test_an_owner_device_gets_everything_and_a_cookie_scripts_cannot_read(hub):
    """Its cookie is HttpOnly, and another site can't use it."""
    c = web(hub, host="0.0.0.0").app.test_client()
    r = c.post("/api/devices/join", json={"code": hub.new_code(), "name": "Phone"}, environ_base=AWAY)
    assert "HttpOnly" in r.headers["Set-Cookie"] and "SameSite=Lax" in r.headers["Set-Cookie"] and "key" not in r.get_json()
    assert c.get("/api/devices", environ_base=AWAY).status_code == 200
    assert c.post("/api/chat", json={"text": "hi"}, environ_base=AWAY).get_json()["response"] == "heard hi"
    assert c.post("/api/chat", json={"text": "hi"}, headers={"Origin": "https://evil.example"}, environ_base=AWAY).status_code == 403


@pytest.mark.parametrize("scope,may,may_not", [
    ("tv", ["/api/tv/screen?wait=0"], ["/api/history", "/api/devices", "/api/drops", "/api/device/errands?wait=0"]),
    ("sync", ["/api/device/errands?wait=0"], ["/api/history", "/api/devices", "/api/drops", "/api/files?q=a", "/api/tv/screen?wait=0", "/api/export"]),
    ("ask", ["/api/device/errands?wait=0"], ["/api/history", "/api/export"])])
def test_limited_keys_open_only_their_own_part(hub, scope, may, may_not):
    """A TV or a companion can't read about you.

    Args:
        hub: The hub.
        scope: The access.
        may: What opens.
        may_not: What doesn't.
    """
    _, key = hub.add("x", "tv", scope)
    c, h = web(hub, host="0.0.0.0").app.test_client(), {"Authorization": "Bearer " + key}
    for p in may:
        assert c.get(p, headers=h, environ_base=AWAY).status_code == 200, p
    for p in may_not:
        assert c.get(p, headers=h, environ_base=AWAY).status_code == 403, p
        assert c.get(p, headers=h).status_code == 403, p          # the same key from this computer


def test_only_a_key_that_may_ask_can_ask(hub):
    """``sync`` hands in, ``ask`` also asks, and asking counts as remote."""
    from core.request_origin import remote_origin
    ui = web(hub, process_fn=lambda t: f"{t} from {remote_origin()}")
    c = ui.app.test_client()
    keys = {s: hub.add(s, "phone", s)[1] for s in ("sync", "ask")}
    assert c.post("/api/device/ask", json={"text": "hi"}, headers={"Authorization": "Bearer " + keys["sync"]}).status_code == 403
    assert c.post("/api/device/ask", json={"text": "hi"}, headers={"Authorization": "Bearer " + keys["ask"]}).text == "hi from web"


def test_password_mode_still_works_and_devices_skip_it(hub):
    """The login stays for browsers without a key."""
    c = web(hub, host="0.0.0.0", password="correct horse").app.test_client()
    assert "/login" in c.get("/").headers["Location"]
    assert c.get("/join", environ_base=AWAY).status_code == 200
    join(c, hub)
    assert c.get("/api/devices", environ_base=AWAY).status_code == 200


def test_a_browser_never_gets_the_key_of_a_companion_as_a_cookie(hub):
    """The key of a companion or automation is shown once in the answer."""
    c = web(hub).app.test_client()
    d = join(c, hub, "sync", "PC")
    assert d["key"] and c.get("/api/devices", environ_base=AWAY).status_code == 401


def test_a_hub_off_page_keeps_refusing_an_open_address(tmp_path):
    """Without the hub, an address others can reach still needs a password."""
    from web_ui import HestiaWebUI
    with pytest.raises(ValueError):
        HestiaWebUI(memory=None, host="0.0.0.0", port=5000)


# -- readings ----------------------------------------------------------------------------------------------------------------
def test_readings_are_checked_and_reach_their_module(hub):
    """Nonsense is ignored; the rest goes where it belongs."""
    got = []
    hub.on_reading("steps", lambda d, v: got.append((d.name, v)))
    d, _ = hub.add("Phone", "phone", "sync")
    r = hub.report(d, {"steps": 5230, "battery": 140, "weight_kg": "heavy", "location": {"lat": 200, "lon": 1}, "day": "2026-12-25", "evil": 1})
    assert r["kept"] == ["steps"] and set(r["ignored"]) == {"battery", "weight_kg", "location", "evil"}
    assert got == [("Phone", {"value": 5230.0, "day": "2026-12-25"})]


def test_a_low_battery_is_told_once(hub):
    """Once per discharge."""
    said = []
    hub.tell = said.append
    d, _ = hub.add("Phone", "phone", "sync")
    for level, charging in ((40, 0), (12, 0), (9, 0), (60, 1), (14, 0)):
        hub.report(d, {"battery": level, "charging": charging})
    assert len(said) == 2 and "12%" in said[0]


def test_health_figures_are_corrected_not_added_up(tmp_path):
    """A phone sends the same day many times."""
    from modules.apollo.db import ApolloDB
    db = ApolloDB(str(tmp_path / "apollo.db"))
    assert [db.from_device("d1", "Phone", "sleep_hours", v, "2026-12-20") for v in (6.5, 7.25, 7.25)] == ["inserted", "updated", "unchanged"]
    rows = db.get_sleep(days=4000)
    assert [r["hours"] for r in rows] == [7.25]
    db._conn.execute("DELETE FROM sleep_logs")
    assert db.from_device("d1", "Phone", "sleep_hours", 8, "2026-12-20") == "ignored"       # you deleted it


def test_only_the_device_you_carry_says_where_you_are(hub):
    """An iPad left at home must not move you back."""
    seen = []
    device_links.connect(hub, memory=types.SimpleNamespace(set_device_location=lambda lat, lon, **k: seen.append(lat)))
    tablet, phone = hub.add("iPad", "tablet", "owner")[0], hub.add("Phone", "phone", "owner")[0]
    hub.report(tablet, {"location": {"lat": 1, "lon": 1}})
    hub.report(phone, {"location": {"lat": 2, "lon": 2}})
    hub.report(tablet, {"location": {"lat": 3, "lon": 3}})
    assert seen == [1.0, 2.0]


# -- files and the shelf ---------------------------------------------------------------------------------------------------------
def test_file_names_from_devices_are_made_safe():
    """No folders, no names Windows refuses."""
    assert safe_name("../../etc/passwd") == "passwd" and safe_name("C:\\x\\a?b.txt") == "a_b.txt" and safe_name("con.txt") == "_con.txt" and safe_name("..") == "file"


def test_shelf_keeps_files_apart_and_limits_their_size(hub):
    """Same names get a number, and too much is refused without leaving a part."""
    a, b = (hub.drop("x", stream=io.BytesIO(t), name="../a.txt") for t in (b"1", b"2"))
    assert (a["name"], b["name"]) == ("a.txt", "a (2).txt")
    with pytest.raises(ValueError):
        hub.drop("x", stream=io.BytesIO(b"x" * 50), name="big.bin", limit=10)
    assert sorted(p.name for p in (hub.folder / "files").iterdir()) == ["a (2).txt", "a.txt"]
    pc = hub.add("PC", "desktop", "sync")[0]
    assert hub.drop_file(a["id"], pc) is None and hub.drop_file(a["id"])
    assert hub.forget_drop(a["id"]) and not Path(a["file"]).exists()


def test_uploads_through_the_page(hub):
    """A file, a text and a link."""
    c = web(hub).app.test_client()
    assert c.post("/api/drops", data={"files": (io.BytesIO(b"hello"), "n.txt")}).get_json()["name"] == "n.txt"
    assert c.post("/share", data={"title": "", "text": "", "url": "https://a.example/x"}).status_code == 303
    rows = c.get("/api/drops").get_json()
    assert [r["kind"] for r in rows] == ["link", "file"] and all("file" not in r for r in rows)
    r = c.get(f"/api/drops/{rows[1]['id']}/file")
    assert r.data == b"hello" and "attachment" in r.headers["Content-Disposition"]


def test_files_are_found_by_words(hub):
    """Names count more than folders, and "latest" goes by date."""
    d = hub.add("PC", "desktop", "sync")[0]
    hub.index(d.id, [{"path": "/w/thesis/notes.txt", "size": 1, "changed": 5}, {"path": "/w/PEMFC_thesis_v1.pdf", "size": 1, "changed": 1}, {"path": "/w/PEMFC_thesis_v2.pdf", "size": 1, "changed": 9}, {"path": "/w/cat.jpg", "size": 1, "changed": 10}], True)
    assert hub.find_files("the pemfc thesis pdf")[0]["name"] == "PEMFC_thesis_v2.pdf"
    assert hub.find_files("latest thesis pdf")[0]["name"] == "PEMFC_thesis_v2.pdf"
    assert hub.find_files("budget") == []


# -- notifications ---------------------------------------------------------------------------------------------------------------------
def test_encryption_matches_the_standard():
    """The worked example in RFC 8291, appendix A."""
    from cryptography.hazmat.primitives.asymmetric import ec
    sender = ec.derive_private_key(int.from_bytes(unb64("yfWPiYE-n46HLnH0KqZOF1fJJU3MYrct3AELtAQ-oRw"), "big"), ec.SECP256R1())
    out = encrypt(b"When I grow up, I want to be a watermelon", "BCVxsr7N_eNgVRqvHtD0zTZsEc6-VV-JvLexhqUzORcxaOzi6-AYWXvTBHm4bjyPjs7Vd8pZGH6SRpkNtoIAiw4", "BTBZMqHH6r4Tts7J_aSIgg", salt=unb64("DGv6ra1nlYgDCS1FRnbzlw"), sender=sender)
    assert out == unb64("DGv6ra1nlYgDCS1FRnbzlwAAEABBBP4z9KsN6nGRTbVYI_c7VJSPQTBtkgcy27mlmlMoZIIgDll6e3vCYLocInmYWAmS6TlzAC8wEqKK6PBru3jl7A_yl95bQpu6cVPTpK4Mqgkf1CXztLVBSt2Ks3oZwbuwXPXLWyouBWLVWGNWQexSgSxsj_Qulcy4a-fN")


class Service:
    """A push service that keeps what it gets."""

    def __init__(self, code=201):
        """Set the answer.

        Args:
            code: The status.
        """
        self.code, self.got = code, []

    def __call__(self, req, timeout):
        """Take a message.

        Args:
            req: The request.
            timeout: Unused.

        Returns:
            The answer.
        """
        self.got.append(req)
        if self.code >= 400:
            raise urllib.error.HTTPError(req.full_url, self.code, "no", {}, None)
        import contextlib
        return contextlib.nullcontext()


SUB = {"endpoint": "https://web.push.apple.com/abc", "keys": {"p256dh": "BCVxsr7N_eNgVRqvHtD0zTZsEc6-VV-JvLexhqUzORcxaOzi6-AYWXvTBHm4bjyPjs7Vd8pZGH6SRpkNtoIAiw4", "auth": "BTBZMqHH6r4Tts7J_aSIgg"}}


def test_notifications_go_only_to_push_services_and_stop_when_unwanted(tmp_path):
    """A made-up address is never called, and a browser that left is forgotten."""
    s = Service()
    p = WebPush(str(tmp_path / "k"), opener=s)
    assert p.send(SUB, {"text": "x"}, urgent=True) == "sent" and s.got[0].headers["Urgency"] == "high" and s.got[0].headers["Authorization"].startswith("vapid t=")
    for bad in ("http://web.push.apple.com/a", "https://127.0.0.1/a", "https://evilpush.apple.com.example/a", "https://xpush.apple.com/"):
        assert p.send({**SUB, "endpoint": bad}, {}) == "gone"
    assert len(s.got) == 1 and WebPush(str(tmp_path / "k")).public == p.public
    hub = DeviceHub(str(tmp_path / "d"), push=WebPush(str(tmp_path / "k"), opener=Service(410)))
    d = hub.add("Phone", "phone", "owner")[0]
    hub.update(d.id, push=SUB)
    assert hub.notify("hi") == [] and not hub.get(d.id).push


def test_alerts_stay_quiet_while_you_use_hestia_or_want_peace(tmp_path):
    """Unless they are urgent."""
    s = Service()
    hub = DeviceHub(str(tmp_path / "d"), push=WebPush(str(tmp_path / "k"), opener=s))
    d = hub.add("Phone", "phone", "owner")[0]
    hub.update(d.id, push=SUB)

    def after(data):
        """How many were sent for an alert.

        Args:
            data: The alert.

        Returns:
            int: The count.
        """
        n = len(s.got)
        hub.on_speak(data)
        for t in threading.enumerate():
            if t.name == "hestia-push":
                t.join(5)
        return len(s.got) - n
    assert after({"text": "tea"}) == 1
    hub.update(d.id, info={"active": time.time()})
    assert after({"text": "tea"}) == 0 and after({"text": "fire", "priority": "urgent"}) == 1
    hub.update(d.id, info={"active": 0})
    hub.quiet = lambda: True
    assert after({"text": "tea"}) == 0


# -- the TV ------------------------------------------------------------------------------------------------------------------------------
def test_a_tv_joins_with_the_code_it_shows(hub):
    """You approve it elsewhere; it can't approve itself, and gets only the TV page."""
    ui = web(hub, host="0.0.0.0")
    tv, me = ui.app.test_client(), ui.app.test_client()
    s = tv.post("/api/tv/begin", environ_base=AWAY).get_json()
    assert tv.post("/api/tv/finish", json={"secret": s["secret"]}, environ_base=AWAY).get_json() == {"ok": False}
    assert tv.post("/api/devices/tv", json={"code": s["code"]}, environ_base=AWAY).status_code == 401
    with pytest.raises(PermissionError):
        hub.claim(s["code"], "thief", "phone")
    assert me.post("/api/devices/tv", json={"code": s["code"]}).status_code == 200
    assert tv.post("/api/tv/finish", json={"secret": s["secret"]}, environ_base=AWAY).get_json()["go"] == "/tv"
    assert tv.get("/api/history", environ_base=AWAY).status_code == 403
    assert tv.post("/api/tv/finish", json={"secret": s["secret"]}, environ_base=AWAY).status_code == 410


def test_what_is_put_on_a_tv_shows_at_once_and_private_alerts_do_not(hub):
    """A waiting TV wakes up; alerts need tv_alerts."""
    d = hub.add("TV", "tv", "tv")[0]
    out = {}
    t = threading.Thread(target=lambda: out.update(hub.on_screen(d.id, 0, 10)))
    t.start()
    time.sleep(0.2)
    hub.show("dinner", screen=d.id)
    t.join(3)
    assert out["card"]["text"] == "dinner"
    hub.on_speak({"text": "your loan payment is due"})
    assert "alert" not in hub.on_screen(d.id, 99, 0)
    hub.config["tv_alerts"] = True
    hub.on_speak({"text": "tea"})
    assert hub.on_screen(d.id, 99, 0)["alert"]["text"] == "tea"


# -- the companion --------------------------------------------------------------------------------------------------------------------------
@pytest.fixture()
def comp(tmp_path, monkeypatch):
    """The companion program as a module, with its settings in a test folder.

    Args:
        tmp_path: Pytest's folder.
        monkeypatch: Pytest's patcher.

    Returns:
        The module.
    """
    monkeypatch.setenv("HESTIA_COMPANION_HOME", str(tmp_path / "comp"))
    for k in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("NO_PROXY", "*")
    spec = importlib.util.spec_from_file_location("hestia_companion", ROOT / "companion" / "hestia_companion.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture()
def server(hub):
    """The real web server.

    Args:
        hub: The hub.

    Yields:
        str: Its address.
    """
    import waitress
    s = waitress.create_server(web(hub).app, host="127.0.0.1", port=0, threads=12, asyncore_use_poll=True, clear_untrusted_proxy_headers=False)
    threading.Thread(target=s.run, daemon=True).start()
    yield f"http://127.0.0.1:{s.effective_port}"
    s.close()


def test_companion_end_to_end(hub, server, comp, tmp_path, monkeypatch):
    """Join, list files, fetch one, receive one, and refuse the rest."""
    share = tmp_path / "share"
    (share / "sub").mkdir(parents=True)
    (share / "sub" / "report.pdf").write_bytes(b"PDF" * 1000)
    (share / "server.key").write_text("k", encoding="utf-8")
    (share / ".env").write_text("k", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("no", encoding="utf-8")
    try:
        (share / "link.txt").symlink_to(tmp_path / "outside.txt")
    except OSError:
        pass                                                                # Windows only lets administrators make links
    monkeypatch.setattr(comp, "inbox", lambda: tmp_path)
    monkeypatch.setattr(comp, "notify", lambda *a: None)
    c = comp.join(server, hub.new_code("sync"), "Study PC", [str(share)])
    assert (os.name == "nt" or comp.CONFIG.stat().st_mode & 0o77 == 0) and c["name"] == "Study PC"
    stop = threading.Event()
    t = threading.Thread(target=comp.work, args=(stop,), daemon=True)
    t.start()
    end = time.time() + 10
    while time.time() < end and not hub.find_files("report"):
        time.sleep(0.1)
    try:
        d = hub.match("study pc", True)[0]
        with hub._lock:
            names = {r[0] for r in hub._db.execute("SELECT name FROM device_files")}
        assert "report.pdf" in names and not names & {"server.key", ".env"}
        r = hub.ask(d, "fetch", {"path": hub.find_files("report")[0]["path"]})
        assert r["state"] == "done" and hub.drop_file(r["result"]["id"]).read_bytes() == b"PDF" * 1000
        for bad in (str(tmp_path / "outside.txt"), str(share / "link.txt"), str(share / "server.key"), str(share / ".." / "outside.txt")):
            assert hub.ask(d, "fetch", {"path": bad})["state"] == "failed", bad
        item = hub.drop("x", target=d.id, stream=io.BytesIO(b"song"), name="a.mp3")
        assert hub.ask(d, "put", {"id": item["id"], "name": "../a.mp3"})["state"] == "done"
        assert (tmp_path / ".._a.mp3").exists() or (tmp_path / "_a.mp3").exists()
        assert "isn't allowed" in hub.ask(d, "shutdown")["result"]["text"]
        assert "web addresses" in hub.ask(d, "open", {"url": "file:///etc/passwd"})["result"]["text"]
    finally:
        stop.set()


def test_companion_security_needs_permission_there(hub, server, comp, monkeypatch, capsys):
    """Over the real server: nothing before "allow security", then the list is fetched once and only the person there can say yes."""
    monkeypatch.setattr(comp, "send_list", lambda *a: 0)
    comp.join(server, hub.new_code("sync"), "Study PC", [])
    stop = threading.Event()
    threading.Thread(target=comp.work, args=(stop,), daemon=True).start()
    try:
        end = time.time() + 10
        while time.time() < end and not hub.match("study pc", True):
            time.sleep(0.1)
        d = hub.match("study pc", True)[0]
        assert "isn't allowed" in hub.ask(d, "security", {"do": "look"})["result"]["text"]
        assert comp.main(["allow", "security"]) == 0 and "asked here before every change" in capsys.readouterr().out
        assert "security" in hub.get(d.id).info["actions"]
        r = hub.ask(d, "security", {"do": "look"}, wait=60)
        assert r["state"] == "done" and len(r["result"]["checks"]) > 5, r
        monkeypatch.setattr(comp, "permitted", lambda what: False)
        known = r["result"]["checks"][3]["id"]
        assert "said no" in hub.ask(d, "security", {"do": "fix", "ids": [known]})["result"]["text"]
        assert "list" in hub.ask(d, "security", {"do": "fix", "ids": ["; reboot"]})["result"]["text"]
    finally:
        stop.set()


def test_companion_startup_files_are_well_formed(comp, monkeypatch):
    """Paths with spaces and ampersands survive on every system."""
    me = "/home/a b/R&D/hestia_companion.py"
    monkeypatch.setattr(comp, "WINDOWS", False)       # otherwise a Windows host never gets past the first branch
    monkeypatch.setattr(comp, "TERMUX", False)
    monkeypatch.setattr(comp, "MAC", True)
    xml.dom.minidom.parseString(comp.startup_text("/usr/bin/python3", me))
    monkeypatch.setattr(comp, "MAC", False)
    assert f'"{me}" run' in comp.startup_text("/usr/bin/python3", me)
    monkeypatch.setattr(comp, "WINDOWS", True)
    assert comp.startup_text("python.exe", "C:\\a b\\c.py").startswith('CreateObject("WScript.Shell").Run """python.exe"" ""C:\\a b\\c.py"" run", 0')


def test_an_errand_nobody_took_runs_out(tmp_path):
    """A computer that was off for hours must not lock itself when it returns."""
    now = [time.time()]
    hub = DeviceHub(str(tmp_path), clock=lambda: now[0])
    d = hub.add("PC", "desktop", "sync")[0]
    with pytest.raises(ValueError, match="no companion"):
        hub.ask(d, "lock", wait=0)
    hub.report(d, {"companion": True})
    assert hub.ask(hub.get(d.id), "lock", wait=0)["state"] == "waiting"
    now[0] += 300
    assert hub.errands(d.id, 0) == []
    other = hub.add("PC2", "desktop", "sync")[0]
    n = hub.ask(hub.get(d.id), "lock", wait=0)["id"]
    assert not hub.finish(other.id, n, True, {})                       # another device can't answer for it


# -- in words -------------------------------------------------------------------------------------------------------------------------------------
def core(hub, last="The answer is 42."):
    """Hestia's core module as the skills see it.

    Args:
        hub: The hub.
        last: The latest reply.

    Returns:
        The stand-in.
    """
    return types.SimpleNamespace(devices=hub, agent=None, _memory=types.SimpleNamespace(db=types.SimpleNamespace(get_recent_interactions=lambda n: [{"response": last}])))


def say(c, text):
    """Say something to the device skills.

    Args:
        c: The core module.
        text: The words.

    Returns:
        dict: The reply.
    """
    s = skills.load("hestia")
    return s.handle(c, s.match(text)[0].intent, {"raw_query": text})


def test_phrases_for_devices_do_not_take_other_modules_words(hub):
    """Without such a device, "lock my desktop" is Tethys's and "turn off the TV" is always Aeolus's."""
    for t in ("lock my desktop", "restart my desktop", "turn off the tv", "how much battery is left on my desktop", "show my agenda on the tv"):
        assert skills.classify(t) is None, t
    d = hub.add("Study desktop", "desktop", "sync")[0]
    hub.report(d, {"companion": True})
    hub.add("TV", "tv", "tv")
    assert skills.classify("lock my desktop") == "device_control" and skills.classify("lock the study desktop") == "device_control"
    assert skills.classify("lock my laptop") is None and skills.classify("lock my computer") is None        # the computer Hestia runs on
    assert skills.classify("turn off the tv") is None and skills.classify("show my agenda on the tv") == "device_show"
    for t in ("find my keys", "send an email to Priya", "find photos on my birthday", "where is my order", "remove milk"):
        assert skills.classify(t) is None, t
    assert skills.classify("open chrome on my desktop") == "tethys_screen_do"                                # since Hestia can work on its screen


def test_status_and_place_in_words(hub):
    """What a phone last told."""
    d = hub.add("Pixel", "phone", "owner")[0]
    hub.report(d, {"battery": 64, "charging": 1, "location": {"lat": 28.5, "lon": 77.2}})
    c = core(hub)
    assert "64%, charging" in say(c, "how much battery does my phone have")["response"]
    assert "mlat=28.5" in say(c, "where is my phone")["response"]
    assert "No device called \"ipad\"" in say(c, "where is my ipad")["response"]


def test_sending_things_in_words(hub):
    """The last answer, a text, and a device without notifications."""
    d = hub.add("Phone", "phone", "owner")[0]
    r = say(core(hub), "send that to my phone")
    assert "shelf" in r["response"] and hub.drops()[0]["text"] == "The answer is 42." and hub.drops()[0]["target"] == d.id


def test_switching_off_another_computer_asks_first(hub, monkeypatch):
    """And only does what was asked, once."""
    d = hub.add("Desk", "desktop", "sync")[0]
    hub.report(d, {"companion": True, "actions": ["lock"]})
    c, did = core(hub), []
    monkeypatch.setattr(hub, "ask", lambda d, a, args=None, **k: did.append(a) or {"state": "done", "result": {}})
    assert "allow shutdown" in say(c, "shut down my desk")["response"] if skills.classify("shut down my desk") else True
    assert "allow shutdown" in say(c, "shut down desk")["response"]
    hub.report(hub.get(d.id), {"actions": ["lock", "shutdown"]})
    r = say(c, "shut down my desktop")
    assert r["needs_confirmation"] and did == []
    s = skills.load("hestia")
    assert "shutting down" in s.handle(c, "device_control", dict(r["confirm_entities"]))["response"] and did == ["shutdown"]
    assert "too long ago" in s.handle(c, "device_control", dict(r["confirm_entities"]))["response"] and did == ["shutdown"]


def test_guests_and_telegram_cannot_connect_devices(hub):
    """Someone with access to the house has none to your devices."""
    hub.address = "http://192.168.1.2:5000"
    c = core(hub)
    with request_from("telegram", "77"):
        assert "not from Telegram" in say(c, "add a device")["response"]
        hub.limited = lambda user: user == "77"
        assert "not to these devices" in say(c, "list my devices")["response"]
    assert "/join" in say(c, "add a device")["response"]


# -- around the clock ------------------------------------------------------------------------------------------------------------------------------
def test_installers_write_valid_files(monkeypatch):
    """Windows and macOS files parse, also with awkward paths."""
    spec = importlib.util.spec_from_file_location("always_on", ROOT / "scripts" / "always_on.py")
    a = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a)
    cmd = ["C:\\R&D\\pythonw.exe", "C:\\My Files\\main.py", "--headless"]
    task = xml.dom.minidom.parseString(a.task_xml(cmd, "PC\\me").encode("utf-16"))
    assert task.getElementsByTagName("Arguments")[0].firstChild.data == '"C:\\My Files\\main.py" --headless'
    xml.dom.minidom.parseString(a.plist(cmd))
    assert "Restart=on-failure" in a.unit(cmd)


def test_app_files_fit_together(hub):
    """The manifest's icons exist and the worker covers the whole site."""
    c = web(hub, host="0.0.0.0").app.test_client()
    m = json.loads(c.get("/manifest.webmanifest", environ_base=AWAY).data)
    assert m["share_target"]["action"] == "/share"
    for i in m["icons"]:
        assert (ROOT / i["src"].lstrip("/")).exists()
    assert c.get("/sw.js", environ_base=AWAY).status_code == 200 and b"def main" in c.get("/companion.py", environ_base=AWAY).data
    assert sqlite3.connect(hub.folder / "devices.db").execute("SELECT count(*) FROM devices").fetchone()[0] == 0


def test_a_report_under_way_does_not_undo_an_allow(comp, monkeypatch):
    """Readings take seconds; permissions changed meanwhile are the ones that get sent."""
    from types import SimpleNamespace

    saved = {"allowed": ["lock"]}
    monkeypatch.setattr(comp, "load", lambda: dict(saved))

    def slow(c):
        readings = {"actions": sorted(c["allowed"])}
        saved["allowed"] = ["lock", "security"]                  # you ran "allow security" just now
        return readings

    monkeypatch.setattr(comp, "facts", slow)
    sent = []
    comp.report(SimpleNamespace(json=lambda path, data: sent.append(data)), {})
    assert sent == [{"actions": ["lock", "security"]}]
