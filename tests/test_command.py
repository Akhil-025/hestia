"""Tests for the command centre and for what a phone sends: days, apps, questions about them, and the app's own arithmetic."""
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import device_words  # noqa: E402
from core.command import Centre, register  # noqa: E402
from core.devices import DeviceHub  # noqa: E402
from modules.hestia.phone_data_skills import SKILLS  # noqa: E402

TODAY = date.today()


def ago(n):
    """A day in the past.

    Args:
        n: How many days ago.

    Returns:
        str: As YYYY-MM-DD.
    """
    return (TODAY - timedelta(days=n)).isoformat()


@pytest.fixture
def hub(tmp_path):
    """A hub with a phone that sent a week.

    Args:
        tmp_path: A folder.

    Yields:
        DeviceHub: The hub; ``phone`` is the device.
    """
    h = DeviceHub(str(tmp_path / "hub"), {})
    h.phone, h.key = h.add("OnePlus 13R", "phone", "ask", "Android")
    h.report(h.phone, {"companion": True, "actions": ["notify", "sync"], "battery": 64, "charging": 0, "network": "Wi-Fi", "ringer": "silent", "patch": "2026-12-01", "uptime_hours": 30, "missing": ["health"],
                       "days": [{"day": ago(i), "steps": 6000 + i, "screen_minutes": 200 + 10 * i, "unlocks": 50, "apps": [{"id": "com.instagram.android", "name": "Instagram", "minutes": 60 + i, "opened": 12}, {"id": "com.whatsapp", "name": "WhatsApp", "minutes": 30, "opened": 40}]} for i in range(7)]})
    h.phone = h.get(h.phone.id)
    yield h
    device_words._names = []


def test_days_are_kept_corrected_and_checked(hub):
    """A day sent again replaces the old figures, nonsense is dropped, and removing the phone removes its days."""
    d = hub.phone
    assert hub.days(d.id, ago(0)) == {ago(0): {"steps": 6000, "screen_minutes": 200, "unlocks": 50}}
    r = hub.report(d, {"days": [{"day": ago(0), "steps": 7500, "screen_minutes": 5000, "sleep_hours": True, "evil": 3, "apps": [{"id": "a", "name": "A", "minutes": 5, "opened": "x"}, {"id": "b", "minutes": -1}, "junk"]}, {"day": "2020-01-01", "steps": 1}, {"day": (TODAY + timedelta(days=9)).isoformat(), "steps": 1}, "junk", {"day": "x"}]})
    assert r["kept"] == ["days"] and hub.days(d.id, "2000-01-01")[ago(0)] == {"steps": 7500, "screen_minutes": 200, "unlocks": 50}
    assert hub.apps(d.id, ago(0)) == [{"app": "a", "name": "A", "minutes": 5.0, "opened": 0}]
    assert len(hub.days(d.id, "2000-01-01")) == 7
    assert hub.report(d, {"days": "nothing"})["ignored"] == ["days"] and hub.report(d, {"days": []})["ignored"] == ["days"]
    hub.report(d, {"days": [{"day": ago(0), "steps": 7600}]})
    assert hub.apps(d.id, ago(0)), "a report without apps doesn't delete them"
    hub.remove(d.id)
    assert hub.days(d.id, "2000-01-01") == {} and hub.apps(d.id, "2000-01-01") == []


def test_days_reach_apollo_and_a_watch_isnt_overwritten(hub):
    """Steps, sleep and weight land in Apollo on their own day; a phone on the desk doesn't lower what was counted elsewhere."""
    from core.device_links import connect
    from modules.apollo.db import ApolloDB
    db = ApolloDB(":memory:")
    connect(hub, apollo=SimpleNamespace(db=db, _tz=None))
    db.upsert_steps(ago(1), 12000, source="watch")
    hub.report(hub.phone, {"days": [{"day": ago(1), "steps": 300, "sleep_hours": 7.5, "weight_kg": 71.2}, {"day": ago(0), "steps": 5000}]})
    hub.report(hub.phone, {"days": [{"day": ago(0), "steps": 4000}]})
    steps = {r["day"]: r["steps"] for r in db.get_steps(10)}
    assert steps == {ago(1): 12000, ago(0): 4000}, "the phone may correct itself, not the watch"
    assert db._conn.execute("SELECT COUNT(*) FROM device_health").fetchone()[0] == 2


def ask(hub, text):
    """Ask about the phone.

    Args:
        hub: The hub.
        text: The question.

    Returns:
        dict: The reply.
    """
    hit = SKILLS.match(text)
    assert hit, text
    return SKILLS.handle(SimpleNamespace(devices=hub), hit[0].intent, {"raw_query": text})


def test_questions_about_the_phone(hub):
    """Screen time, one app, unlocks, a span and the whole day are answered from what was sent."""
    r = ask(hub, "what is my screen time today")["response"]
    assert "3 h 20 min" in r and "50 unlocks" in r and "Instagram 1 h" in r and "week before" in r
    assert ask(hub, "how much time did i spend on instagram yesterday")["response"].startswith("1 h 1 min on Instagram yesterday, opened 12 times")
    assert "didn't use tiktok" in ask(hub, "how long was i on tiktok today")["response"]
    assert "350 times in the last 7 days, about 50 a day" in ask(hub, "how many times did i unlock my phone in the last 7 days")["response"]
    assert "Instagram" in ask(hub, "which apps do i use the most")["response"] and "3 h 20 min" in ask(hub, "how long was i on my phone today")["response"]
    d = ask(hub, "show my phone data")["response"]
    assert "6,000 steps" in d and "Not allowed on the phone yet: Health Connect" in d
    assert "/command" in ask(hub, "open the command centre")["response"]
    for state, words in (("done", "has sent its data"), ("waiting", "can't be asked right now")):
        hub.ask = lambda *a, state=state, **k: {"state": state, "result": {}}
        assert words in ask(hub, "sync my phone")["response"]
    hub.remove(hub.phone.id)
    assert "No phone has sent" in ask(hub, "what is my screen time")["response"]
    for other in ("how long did i spend on the project", "how much time did i spend on my list", "show my data"):
        assert SKILLS.match(other) is None, other


@pytest.fixture
def ui(hub):
    """A web UI with the hub and little else.

    Args:
        hub: The hub.

    Returns:
        SimpleNamespace: The UI; ``client`` opens its pages.
    """
    from flask import Flask
    u = SimpleNamespace(app=Flask("t", template_folder=str(ROOT / "templates")), devices=hub, host="127.0.0.1", modules_on=lambda: {"core"}, soteria=None, platform=None, aeolus=None, charon=None, chronos=None, artemis=None, apollo=None, pluto=None,
                        memory=SimpleNamespace(db=SimpleNamespace(get_recent_interactions=lambda n: [{"query": "hi", "intent": "chat", "pushed_at": "x"}])), live_hub=SimpleNamespace(recent=lambda *a: []), _module_of=lambda i: "core", _iso_utc=lambda t: "2026-12-26T08:00:00+00:00")
    register(u)
    u.client = u.app.test_client()
    return u


def test_the_page_has_everything_and_survives_a_broken_part(ui, hub, monkeypatch):
    """All parts are there, a part that fails is named and the rest stays, and one device's history can be opened."""
    assert ui.client.get("/command").status_code == 200
    d = ui.client.get("/api/command").get_json()
    p = d["devices"][0]
    assert p["name"] == "OnePlus 13R" and p["today"]["steps"] == 6000 and len(p["days"]) == 7 and p["apps"][0]["name"] == "Instagram" and p["info"]["ringer"] == "silent"
    assert d["computer"]["ram_gb"] > 0 and d["here"] and d["latest"][0]["text"] == "hi" and sum(m["on"] for m in d["modules"]) == 1
    assert any("may not send Health Connect" in a["text"] for a in d["attention"]) and hub.key not in str(d)
    monkeypatch.setattr(hub, "days", lambda *a: 1 / 0)
    assert ui.client.get("/api/command").get_json()["errors"] == ["devices"]
    monkeypatch.undo()
    x = ui.client.get(f"/api/devices/{hub.phone.id}/data?days=3").get_json()
    assert [r["day"] for r in x["days"]] == [ago(2), ago(1), ago(0)] and x["apps"][0]["minutes"] == 183
    assert ui.client.get("/api/devices/nope/data").status_code == 404 and ui.client.get(f"/api/devices/{hub.phone.id}/data?days=x").status_code == 200


def test_what_needs_attention(ui, hub):
    """Low batteries, silence, failed jobs and stopped work are said, the worst first; a healthy home says nothing."""
    c, now = Centre(ui), time.time()
    dev = {"id": "a", "name": "Phone", "online": True, "missing": [], "info": {"battery": 9, "days_at": now - 9 * 3600}}
    rows = c.attention({"devices": [dev], "work": {"stopped": True, "jobs": [{"title": "Backup", "state": "failed", "ended": now, "error": "disk"}]}, "computer": {"disk_free_gb": 3}, "day": {"protection": {"scores": [{"name": "Phone", "score": 20}], "filter": "broken"}}, "checks": [{"name": "backups", "status": "warn", "detail": "none"}]})
    text = [r["text"] for r in rows]
    assert [r["level"] for r in rows] == sorted([r["level"] for r in rows]) and rows[0]["level"] == "bad" and len(rows) == 8
    assert "Phone hasn't sent its data for 9 hours. Open Hestia's app there once." in text and any("Backup" in t for t in text)
    assert c.attention({"devices": [{**dev, "info": {"battery": 80, "days_at": now}}], "work": {"jobs": []}, "computer": {"disk_free_gb": 100}, "day": {}, "checks": []}) == []


def test_slow_parts_never_hold_up_the_page(ui):
    """The last answer is given while a new one is fetched, once at a time, and a failure keeps the old one."""
    c, runs, gate = Centre(ui), [], threading.Event()

    def slow():
        """Wait for the test.

        Returns:
            int: How often it ran.
        """
        runs.append(1)
        gate.wait(5)
        return len(runs)
    began = time.time()
    assert c._slow("x", 100, slow, "first") == "first" and c._slow("x", 100, slow, "first") == "first" and time.time() - began < 2 and len(runs) == 1
    gate.set()
    for _ in range(50):
        if c._slow("x", 100, slow) == 1:
            break
        time.sleep(0.02)
    assert c._slow("x", 100, slow) == 1 and len(runs) == 1
    assert c._slow("x", 0, lambda: 1 / 0) == 1




def test_the_apps_arithmetic(tmp_path):
    """Steps over midnight and after a restart, and screen time with split screens, a dark screen and an app left open, are counted right."""
    if not shutil.which("javac"):
        pytest.skip("No Java here")
    pack = tmp_path / "local" / "hestia" / "voice"
    pack.mkdir(parents=True)
    shutil.copy(ROOT / "companion/android/src/local/hestia/voice/Tally.java", pack)
    (pack / "Probe.java").write_text("""package local.hestia.voice;
import java.util.*;
public final class Probe {
    static final TimeZone Z = TimeZone.getTimeZone("Asia/Kolkata");
    static final long M = 60000, H = 60 * M;
    static List<Tally.Event> l = new ArrayList<>();
    static void e(int type, long at, String app) { l.add(new Tally.Event(type, at, app, "p")); }
    static void is(Object want, Object got) { if (!want.equals(got)) throw new AssertionError("wanted " + want + ", got " + got); }
    public static void main(String[] x) {
        long day = Tally.midnight(1798270860000L, Z, 0);
        is("2026-12-26", Tally.day(day, Z)); is("2026-12-25", Tally.day(day - 1, Z)); is(day - 24 * H, Tally.midnight(day + 5, Z, -1));
        Map<String, Double> s = new TreeMap<>();
        Tally.steps(s, 0, 0, 90000, day + 9 * H, day - 50 * H, Z); is(0, s.size());                      // on for days: unknown, so nothing is made up
        Tally.steps(s, 90000, day + 9 * H, 90500, day + 10 * H, day - 50 * H, Z); is(500L, Math.round(s.get("2026-12-26")));
        Tally.steps(s, 90500, day + 10 * H, 300, day + 12 * H, day + 11 * H, Z); is(800L, Math.round(s.get("2026-12-26")));      // restarted
        Tally.steps(s, 300, day + 12 * H, 9000, day + 15 * H, day + 14 * H, Z); is(9800L, Math.round(s.get("2026-12-26")));      // restarted, and already higher than before
        Tally.steps(s, 9000, day + 23 * H, 10000, day + 25 * H, day + 14 * H, Z); is(10300L, Math.round(s.get("2026-12-26"))); is(500L, Math.round(s.get("2026-12-27")));
        Tally.steps(s, 10000, day + 25 * H, 10000, day + 26 * H, day + 14 * H, Z); is(500L, Math.round(s.get("2026-12-27")));
        Map<String, Double> f = new TreeMap<>(); Tally.steps(f, 0, 0, 700, day + 9 * H, day + 1 * H, Z); is(700L, Math.round(f.get("2026-12-26")));   // switched on today
        Set<String> skip = new HashSet<>(Arrays.asList("home"));
        e(1, day - 10 * M, "video");                                          // open since before midnight
        e(2, day + 20 * M, "video"); e(1, day + 20 * M, "home"); e(2, day + 30 * M, "home");
        e(18, day + 30 * M, ""); e(1, day + 30 * M, "chat"); e(1, day + 40 * M, "map"); e(2, day + 50 * M, "chat"); e(23, day + 51 * M, "chat"); e(2, day + 60 * M, "map");   // split screen
        e(1, day + 100 * M, "chat"); e(16, day + 110 * M, "");                // the screen went dark without a word from the app
        e(2, day + 111 * M, "chat"); e(18, day + 200 * M, ""); e(1, day + 200 * M, "chat");   // still open at the end
        e(1, day + 300 * M, "later");
        Tally.Screen r = Tally.screen(l, day, day + 230 * M, skip);
        is(20 + 30 + 10 + 30L, r.on / M); is(2, r.unlocks);
        is(20L, r.apps.get("video")[0] / M); is(0L, r.apps.get("video")[1]); is(60L, r.apps.get("chat")[0] / M); is(20L, r.apps.get("map")[0] / M); is(false, r.apps.containsKey("home")); is(false, r.apps.containsKey("later"));
        is(0L, Tally.screen(new ArrayList<Tally.Event>(), day, day + H, skip).on);
        System.out.println("fine");
    }
}
""", encoding="utf-8")
    r = subprocess.run(["javac", "-d", str(tmp_path / "out"), str(pack / "Tally.java"), str(pack / "Probe.java")], capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stderr
    r = subprocess.run(["java", "-cp", str(tmp_path / "out"), "local.hestia.voice.Probe"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.stdout.strip() == "fine", r.stderr


def test_the_app_and_the_hub_agree():
    """Every figure, fact and errand the app sends is one the hub knows, and each permission it asks for is in its manifest."""
    from core.devices import ACTIONS, DAILY
    src = {f.name: f.read_text(encoding="utf-8") for f in (ROOT / "companion/android/src/local/hestia/voice").glob("*.java")}
    sent = set(re.findall(r'put\(out, "(\w+)"', src["Health.java"])) | set(re.findall(r'traffic\(d, "(\w+)"', src["Phone.java"])) | {"steps", "screen_minutes", "unlocks"}
    assert sent <= set(DAILY), sent - set(DAILY)
    manifest = (ROOT / "companion/android/AndroidManifest.xml").read_text(encoding="utf-8")
    health = [f"android.permission.health.READ_{p}" for p in re.findall(r'P \+ "(\w+)"', src["Health.java"])]
    assert len(health) == 10 and all(f'"{p}"' in manifest for p in health)
    assert set(re.findall(r'"(\w+)"', src["Phone.java"][src["Phone.java"].index("JSONArray can"):].split("r.put")[0])) - {"safety"} <= ACTIONS
    assert ".SyncJob" in manifest and "BIND_JOB_SERVICE" in manifest and "VIEW_PERMISSION_USAGE" in manifest
