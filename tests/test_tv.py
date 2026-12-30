"""Step 8: the television gets what is meant for it, or nothing does."""
import json
import re

import pytest

from core.skills import classify
from modules.aeolus.bridge import HomeAssistant
from modules.aeolus.engine import AeolusEngine
from modules.aeolus.route import classify as house
from modules.aeolus.store import HomeStore

FULL = 1 | 2 | 4 | 8 | 16 | 32 | 512 | 1024 | 2048 | 4096 | 16384


class Hub:
    """Home Assistant with one Sony television, seen through two integrations."""

    def __init__(self):
        """Begin with a film playing."""
        self.sent, self.deaf = [], False
        self.states = {"media_player.bravia": ["Bravia TV", "playing", {"device_class": "tv", "supported_features": FULL, "volume_level": 0.3, "is_volume_muted": False, "source": "HDMI 1", "source_list": ["HDMI 1", "HDMI 2"], "media_title": "Film", "media_position": 100}],
                       "remote.android_tv": ["Bravia TV", "on", {"current_activity": "com.google.android.tvlauncher"}], "media_player.kitchen": ["Kitchen Speaker", "playing", {"supported_features": FULL, "volume_level": 0.5}],
                       "cover.curtain": ["Curtain", "closed", {"device_class": "curtain"}], "light.sofa": ["Sofa Light", "on", {}]}

    def __call__(self, method, url, token, body, timeout):
        """Answer one request.

        Args:
            method: HTTP method.
            url: The address.
            token: The token.
            body: The JSON body.
            timeout: Unused.

        Returns:
            bytes: The reply.
        """
        path = re.sub(r"https?://[^/]+", "", url)
        if path == "/api/states":
            return json.dumps([{"entity_id": i, "state": s, "last_changed": "2026-12-29T10:00:00+00:00", "attributes": {"friendly_name": n, **a}} for i, (n, s, a) in self.states.items()]).encode()
        if path == "/api/template":
            return "\n".join(f"{i}|{'Kitchen' if 'kitchen' in i else 'Hall'}||" for i in self.states).encode()
        if path.startswith("/api/services/"):
            service, i = ".".join(path.split("/")[3:]), body["entity_id"]
            self.sent.append((service, {k: v for k, v in body.items()}))
            if not self.deaf:
                row, a = self.states[i], self.states[i][2]
                row[1] = {"media_player.media_pause": "paused", "media_player.media_play": "playing", "media_player.media_stop": "idle"}.get(service, row[1])
                a.update({k: v for k, v in {"volume_level": body.get("volume_level"), "is_volume_muted": body.get("is_volume_muted"), "source": body.get("source"), "current_activity": body.get("activity")}.items() if v is not None})
                if service.endswith("next_track"):
                    a["media_title"] = "Next film"
            return b"[]"
        raise AssertionError(path)


@pytest.fixture
def tv(monkeypatch, tmp_path):
    """Provide Aeolus with the hub.

    Args:
        monkeypatch: Pytest's patcher.
        tmp_path: A temporary folder.

    Returns:
        AeolusEngine: The module; its hub is ``box``.
    """
    monkeypatch.setenv("HOME_ASSISTANT_TOKEN", "good")
    monkeypatch.setattr("modules.aeolus.tv_skills.time.sleep", lambda s: None)
    hub = Hub()
    e = AeolusEngine(store=HomeStore(str(tmp_path / "h.db")), hubs=[HomeAssistant("Home", "http://ha.local:8123", http=hub)])
    e.box = hub
    return e


def say(e, text):
    """Send a request the way the router would.

    Args:
        e: Aeolus.
        text: The request.

    Returns:
        dict: The reply.
    """
    assert classify(text) == "aeolus_tv", (text, classify(text))
    from modules.aeolus.skills import SKILLS
    return SKILLS.handle(e, "aeolus_tv", {"raw_query": text})


@pytest.mark.parametrize("text,service,values", [
    ("pause the tv", "media_player.media_pause", {}), ("play the film on the tv", "media_player.media_play", {}), ("skip on the tv", "media_player.media_next_track", {}), ("mute the tv", "media_player.volume_mute", {"is_volume_muted": True}),
    ("set the tv volume to 20", "media_player.volume_set", {"volume_level": 0.2}), ("turn down the tv", "media_player.volume_set", {"volume_level": 0.25}), ("switch the tv to hdmi 2", "media_player.select_source", {"source": "HDMI 2"}),
    ("open netflix on the tv", "remote.turn_on", {"activity": "com.netflix.ninja"})])
def test_what_the_tv_confirms_is_done(tv, text, service, values):
    """One call, to the television, and "done" because the new state was seen."""
    r = say(tv, text)
    assert [s for s, _ in tv.box.sent] == [service] and r["data"]["status"] == "done", r
    body = tv.box.sent[0][1]
    assert body.pop("entity_id") in ("media_player.bravia", "remote.android_tv") and body == values


@pytest.mark.parametrize("text", ["pause the tv", "set the tv volume to 20", "open netflix on the tv", "switch the tv to hdmi 2"])
def test_a_silent_tv_is_not_called_done(tv, text):
    """The hub accepts the command and nothing happens."""
    tv.box.deaf = True
    r = say(tv, text)
    assert r["data"]["status"] == "unknown" and "confirmed" in r["response"]


@pytest.mark.parametrize("text,command", [("press home on the tv", ["HOME"]), ("press down three times on the tv", ["DPAD_DOWN"] * 3), ("next channel on the tv", ["CHANNEL_UP"]), ("go back on the tv", ["BACK"])])
def test_buttons_are_only_reported_as_sent(tv, text, command):
    """A remote never answers."""
    r = say(tv, text)
    assert tv.box.sent == [("remote.send_command", {"entity_id": "remote.android_tv", "command": command})] and r["data"]["status"] == "sent"


def test_what_the_tv_cannot_do_is_refused_before_anything_is_sent(tv):
    """The set's own list of abilities decides."""
    tv.box.states["media_player.bravia"][2]["supported_features"] = 128 | 256
    r = say(tv, "pause the tv")
    assert not tv.box.sent and "doesn't let me pause" in r["response"]
    assert "no input or app" in say(tv, "open hotstar kids on the tv")["response"]


def test_an_offline_or_missing_tv_moves_nothing_else(tv):
    """No fallback to the speaker, the curtain, the laptop's volume or its screen."""
    tv.box.states["media_player.bravia"][1] = "unavailable"
    assert "offline" in say(tv, "set the tv volume to 20")["response"] and not tv.box.sent
    del tv.box.states["media_player.bravia"]
    r = say(tv, "set the tv volume to 20")
    assert "No television" in r["response"] and "didn't touch this computer" in r["response"] and not tv.box.sent


def test_a_guest_needs_access_to_media(tv, monkeypatch):
    """Whoever may only use the lights can't use the television."""
    monkeypatch.setattr(tv, "_limited", lambda: {"kinds": ["light"], "homes": [], "name": "Riya"})
    assert "weren't given access" in say(tv, "pause the tv")["response"] and not tv.box.sent


def test_other_words_stay_where_they_were():
    """Netflix is no curtain, the laptop keeps its own keys, and the house its lights."""
    assert house("open the curtains") == "aeolus_control" and house("open netflix on the tv") is None
    assert house("turn off the tv") == "aeolus_control" and classify("turn off the tv") is None
    assert classify("volume up") != "aeolus_tv" and classify("press save in notepad") == "tethys_press"


def test_the_hub_overview_works_with_real_times(tv):
    """The named question of step 4 failed as soon as a hub was connected."""
    r = tv.query_endpoint_capabilities({})
    assert r["state"] == "ok" and all(isinstance(x["state_age_seconds"], int) for x in r["endpoints"])


def test_the_checklist_keeps_what_you_saw(tmp_path, monkeypatch):
    """Everything is unconfirmed until you say so."""
    from core import book
    from modules.hestia.confirm_skills import ITEMS, SKILLS
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(book, "_open", {})
    first = SKILLS.handle(None, "hardware_checks", {"raw_query": "show the hardware checklist"})
    assert first["data"]["confirmed"] == 0 and len(first["data"]["open"]) == len(ITEMS)
    SKILLS.handle(None, "hardware_check_set", {"raw_query": "check 9 works"})
    r = SKILLS.handle(None, "hardware_check_set", {"raw_query": "check 10 fails: the laptop got quieter"})
    assert r["data"] == {"status": "ok", "item": 10, "ok": False, "open": len(ITEMS) - 2}
    assert "the laptop got quieter" in SKILLS.handle(None, "hardware_checks", {"raw_query": "show the hardware checklist"})["response"]
    assert "goes from 1" in SKILLS.handle(None, "hardware_check_set", {"raw_query": "check 77 works"})["response"]
