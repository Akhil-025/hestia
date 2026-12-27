"""Tests for Aeolus, the smart home module. The house is a stand-in that answers like Home Assistant's REST API."""
import io
import json
import re
import sys
import urllib.error
from datetime import datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.request_origin import request_from  # noqa: E402
from modules.aeolus import analytics, commands  # noqa: E402
from modules.aeolus.analytics import Meters  # noqa: E402
from modules.aeolus.automation import parse_automation  # noqa: E402
from modules.aeolus.bridge import HomeAssistant  # noqa: E402
from modules.aeolus.engine import AeolusEngine  # noqa: E402
from modules.aeolus.route import classify  # noqa: E402
from modules.aeolus.store import HomeStore  # noqa: E402

NOW = datetime(2026, 12, 26, 18, 0)
DEVICES = {
    # id: (name, room, state, attributes)
    "light.bed": ("Bed Light", "Bedroom", "on", {"brightness": 255, "supported_color_modes": ["color_temp", "hs"]}), "light.sofa": ("Sofa Light", "Living Room", "on", {"supported_color_modes": ["brightness"]}),
    "light.hall": ("Hall Light", "Hall", "off", {}), "fan.bed": ("Bedroom Fan", "Bedroom", "off", {}), "climate.bed": ("Bedroom AC", "Bedroom", "cool", {"temperature": 22, "min_temp": 16, "max_temp": 30, "hvac_modes": ["off", "cool", "dry"]}),
    "switch.geyser": ("Geyser", "Bathroom", "off", {}), "switch.pump": ("Water Pump", "Terrace", "off", {}), "cover.curtain": ("Bedroom Curtain", "Bedroom", "closed", {"device_class": "curtain"}),
    "cover.garage": ("Garage Door", "Garage", "closed", {"device_class": "garage"}), "lock.front": ("Front Door", "Hall", "locked", {}), "alarm_control_panel.home": ("House Alarm", "", "armed_away", {}),
    "binary_sensor.hall": ("Hall Motion", "Hall", "off", {"device_class": "motion"}), "binary_sensor.leak": ("Kitchen Leak", "Kitchen", "off", {"device_class": "moisture"}),
    "sensor.temp": ("Bedroom Temperature", "Bedroom", "26", {"device_class": "temperature", "unit_of_measurement": "°C"}), "sensor.co2": ("Study CO2", "Study", "700", {"device_class": "carbon_dioxide", "unit_of_measurement": "ppm"}),
    "sensor.tank": ("Water Tank Level", "Terrace", "60", {"unit_of_measurement": "%"}), "sensor.energy": ("House Energy", "", "100", {"device_class": "energy", "unit_of_measurement": "kWh"}),
    "sensor.fridge": ("Fridge Energy", "Kitchen", "10", {"device_class": "energy", "unit_of_measurement": "kWh"}), "sensor.water": ("Main Water Meter", "", "50", {"device_class": "water", "unit_of_measurement": "m³"}),
    "person.riya": ("Riya", "", "home", {}), "person.me": ("Arjun", "", "home", {}), "update.bulb": ("Bulb Firmware", "", "on", {"installed_version": "1", "latest_version": "2", "supported_features": 1}),
}


class House:
    """A stand-in for Home Assistant."""

    def __init__(self):
        """Start with every device as listed above."""
        self.now, self.sent, self.down, self.deaf = NOW, [], (), ()
        self.states = {i: {"name": n, "room": r, "state": s, "attrs": dict(a), "changed": NOW - timedelta(hours=5)} for i, (n, r, s, a) in DEVICES.items()}

    def set(self, device, state):
        """Change a device by hand.

        Args:
            device: Its id.
            state: The new state.
        """
        if self.states[device]["state"] != str(state):
            self.states[device].update(state=str(state), changed=self.now)

    def __call__(self, method, url, token, body, timeout):
        """Answer one request.

        Args:
            method: HTTP method.
            url: The address.
            token: The access token.
            body: JSON body.
            timeout: Unused.

        Returns:
            bytes: The reply.
        """
        host, path = re.match(r"(https?://[^/]+)(/.*)", url).groups()
        if host in self.down:
            raise urllib.error.URLError("no route to host")
        if token != "good":
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, io.BytesIO(b"{}"))
        if path == "/api/states":
            return json.dumps([{"entity_id": i, "state": s["state"], "last_changed": s["changed"].astimezone().isoformat(), "attributes": {"friendly_name": s["name"], **s["attrs"]}} for i, s in self.states.items()]).encode()
        if path == "/api/template":
            return "\n".join(f"{i}|{s['room']}|{'First' if s['room'] == 'Bedroom' else 'Ground'} Floor|" for i, s in self.states.items()).encode()
        if path == "/api/states/sun.sun":
            rise, dusk = datetime(2026, 12, 27, 6, 30), datetime(2026, 12, 26, 18, 10)
            return json.dumps({"attributes": {"next_rising": rise.astimezone().isoformat(), "next_setting": (dusk if self.now < dusk else dusk + timedelta(days=1, minutes=1)).astimezone().isoformat()}}).encode()
        if path.startswith("/api/services/"):
            domain, service = path.split("/")[3:]
            self.sent.append((f"{domain}.{service}", body))
            i = body.get("entity_id")
            new = {"turn_on": "on", "turn_off": "off", "lock": "locked", "unlock": "unlocked", "open_cover": "open", "close_cover": "closed", "alarm_disarm": "disarmed"}.get(service)
            if i and new and i not in self.deaf:
                self.set(i, new)
            return b"[]"
        raise AssertionError(path)


@pytest.fixture
def house(monkeypatch):
    """Provide the stand-in house, its token, and no real waiting.

    Args:
        monkeypatch: Pytest's patcher.

    Returns:
        House: The house.
    """
    monkeypatch.setenv("HOME_ASSISTANT_TOKEN", "good")
    monkeypatch.setattr("modules.aeolus.engine.time.sleep", lambda s: None)
    return House()


@pytest.fixture
def home(house, tmp_path):
    """Provide Aeolus connected to the house.

    Args:
        house: The house.
        tmp_path: A temporary folder.

    Returns:
        AeolusEngine: The module, with ``alerts`` collected.
    """
    a = AeolusEngine(HomeStore(str(tmp_path / "a.db")), [HomeAssistant("home", "http://10.0.0.5:8123", fallback_url="https://far.example", http=house)],
                     {"my_name": "Arjun", "data_dir": str(tmp_path), "record_seconds": 0}, lambda: house.now)
    a.alerts = []
    a.events = type("Events", (), {"publish": lambda self, t, p, **k: a.alerts.append(p["text"])})()
    yield a
    commands.names([])


def ask(a, text):
    """Say something to the house.

    Args:
        a: The module.
        text: The request.

    Returns:
        str: The reply.
    """
    a.last = a.handle("control", {"raw_query": text}, {})
    return a.last["response"]


def look(a, house, **later):
    """Let time pass and look at the house once.

    Args:
        a: The module.
        house: The house.
        **later: How much time passes, as for ``timedelta``.
    """
    house.now += timedelta(**(later or {"seconds": 10}))
    a._sun_at.clear()
    a.tick()


# ------------------------------------------------------------------ understanding
@pytest.mark.parametrize("text", ["turn on dark mode", "start a timer", "turn off the alarm", "lock my laptop", "what's the temperature", "open youtube", "set volume to 40%", "set a budget for heating to 50", "turn on windows hello",
                                  "when I finish a focus session, log a glass of water", "tell me when Bitcoin is above 50000", "remind me when I get home", "is Bangalore safe", "show my devices in the report", ""])
def test_other_requests_are_left_alone(text):
    """Requests that only sound like the house don't reach Aeolus.

    Args:
        text: The request.
    """
    assert classify(text) is None


def test_no_phrase_of_another_module_is_taken():
    """No alias or training example of another module reaches Aeolus, and its own examples do."""
    import yaml
    from core.skills import classify as skill
    for intent, phrases in yaml.safe_load((ROOT / "config/intent_aliases.yaml").read_text(encoding="utf-8")).items():
        assert not [p for p in phrases or [] if isinstance(p, str) and classify(p)], intent
    for f in ("nlu_examples.yaml", "nlu_examples_extra.yaml"):
        for e in yaml.safe_load((ROOT / "config" / f).read_text(encoding="utf-8"))["examples"]:
            if skill(e["utterance"]):                      # a deeper ability takes it first
                continue
            got = classify(e["utterance"])
            assert got == e["intent"] if e["intent"].startswith("aeolus_") else got is None or e["intent"].startswith("tethys_"), e["utterance"]


# ------------------------------------------------------------------ control
@pytest.mark.parametrize("text, sent", [
    ("turn off the bedroom lights", [("light.turn_off", {"entity_id": "light.bed"})]), ("set the bed light to 40%", [("light.turn_on", {"entity_id": "light.bed", "brightness_pct": 40})]),
    ("make the bed light warm white", [("light.turn_on", {"entity_id": "light.bed", "color_temp_kelvin": 2700})]), ("set the bedroom ac to 24", [("climate.set_temperature", {"entity_id": "climate.bed", "temperature": 24.0})]),
    ("set the temperature in the bedroom to 25", [("climate.set_temperature", {"entity_id": "climate.bed", "temperature": 25.0})]), ("open the curtains", [("cover.open_cover", {"entity_id": "cover.curtain"})]),
    ("turn off the ac and start the water pump", [("climate.turn_off", {"entity_id": "climate.bed"}), ("switch.turn_on", {"entity_id": "switch.pump"})]), ("lock the front door", [("lock.lock", {"entity_id": "lock.front"})]),
])
def test_commands_reach_the_right_device(home, house, text, sent):
    """Words become exactly the calls Home Assistant expects.

    Args:
        home: The module.
        house: The house.
        text: The request.
        sent: The calls.
    """
    assert "Done" in ask(home, text), home.last
    assert house.sent == sent


@pytest.mark.parametrize("text, words", [("make the sofa light blue", "can't change colour"), ("set the bedroom ac to 45", "16 to 30"), ("set the bedroom ac to heat mode", "no heat mode"), ("turn on the light", "Which one"), ("turn on the dishwasher", "know nothing")])
def test_what_cannot_be_done_is_explained(home, house, text, words):
    """An impossible or unclear command sends nothing.

    Args:
        home: The module.
        house: The house.
        text: The request.
        words: Words the reply must hold.
    """
    assert words in ask(home, text) and not house.sent


def test_a_device_that_did_not_react_is_not_called_done(home, house):
    """The state is read back after a command.

    Args:
        home: The module.
        house: The house.
    """
    house.deaf = ("light.bed",)
    assert "hasn't changed yet" in ask(home, "turn off the bed light") and home.last["data"]["status"] == "failed"
    house.set("light.sofa", "unavailable")
    assert "offline" in ask(home, "turn off the sofa light")


@pytest.mark.parametrize("text", ["unlock the front door", "open the garage", "disarm the alarm"])
def test_letting_someone_in_needs_a_yes(home, house, text):
    """Sensitive commands wait for a yes with the right token, which works once.

    Args:
        home: The module.
        house: The house.
        text: The request.
    """
    ask(home, text)
    r = home.last
    assert r["needs_confirmation"] and not house.sent
    home.handle("control", {"aeolus_plan": "home-guess", "_confirmed": True}, {})
    home.handle("control", {"raw_query": text, "_confirmed": True}, {})
    assert not house.sent
    assert "Done" in home.handle("control", {**r["confirm_entities"], "_confirmed": True}, {})["response"] and len(house.sent) == 1
    assert "no longer valid" in home.handle("control", {**r["confirm_entities"], "_confirmed": True}, {})["response"]


def test_a_family_member_controls_only_what_was_allowed(home, house):
    """Riya may switch lights from her own chat, but nothing else, and can't change the setup.

    Args:
        home: The module.
        house: The house.
    """
    assert "Riya can control lights" in ask(home, "let Riya control lights with telegram 42")
    with request_from("telegram", 42):
        assert "Done" in ask(home, "turn off the bed light")
        for text in ("turn on the geyser", "unlock the front door", "at sunset turn on the hall light", "let Riya control everything"):
            assert re.search("weren't given access|Only the owner|not change how", ask(home, text)), text
    with request_from("telegram", 7):
        assert "Done" in ask(home, "turn on the geyser")


def test_the_cloud_address_takes_over_and_a_command_is_not_sent_twice(home, house):
    """When the local address is gone the fallback is used; with both gone the reply says so.

    Args:
        home: The module.
        house: The house.
    """
    house.down = ("http://10.0.0.5:8123",)
    assert "Done" in ask(home, "turn off the bed light") and "over the internet" in ask(home, "is home assistant connected")
    house.down = ("http://10.0.0.5:8123", "https://far.example")
    assert "can't reach home" in ask(home, "turn off the bed light")

    def slow(method, url, *a):
        """Answer reads, and time out on commands.

        Args:
            method: HTTP method.
            url: The address.
            *a: The rest.

        Returns:
            bytes: The reply.
        """
        if "/services/" in url:
            house.sent.append(url)
            raise TimeoutError("timed out")
        return house(method, url, *a)
    house.down, house.sent, home.hubs["home"]._http = (), [], slow
    assert "don't know whether" in ask(home, "turn off the sofa light") and len(house.sent) == 1


def test_a_missing_or_wrong_token_is_explained(home, monkeypatch):
    """The reply names the setting, never the token.

    Args:
        home: The module.
        monkeypatch: Pytest's patcher.
    """
    monkeypatch.setenv("HOME_ASSISTANT_TOKEN", "bad-secret")
    assert "refused my access token" in ask(home, "turn off the bed light") and "bad-secret" not in home.last["response"]
    monkeypatch.delenv("HOME_ASSISTANT_TOKEN")
    assert "HOME_ASSISTANT_TOKEN" in ask(home, "turn off the bed light")


def test_without_a_house_it_says_how_to_connect():
    """An unconfigured Aeolus explains the setup and still keeps devices added by hand."""
    a = AeolusEngine(config={"homes": {"home": {"url": ""}}})
    for text in ("make tea", "turn off the bedroom lights", "how much electricity did I use today", "home dashboard"):
        assert "isn't connected yet" in ask(a, text)
    assert "2000 watts" in ask(a, "add device geyser in the bathroom, 2000 watts")
    assert "isn't connected" in ask(a, "turn on the geyser")
    commands.names([])


# ------------------------------------------------------------------ rooms, groups, names
def test_names_rooms_groups_and_replacement(home, house):
    """A new name works at once, a group switches together, and a replacement takes everything over.

    Args:
        home: The module.
        house: The house.
    """
    ask(home, "rename the bed light to Aladdin")
    assert "Done: turn off Aladdin" in ask(home, "turn off Aladdin")
    ask(home, "create a group called evening with Aladdin and living room")
    house.sent.clear()
    assert "Done" in ask(home, "turn off evening") and {b["entity_id"] for _, b in house.sent} >= {"light.bed", "light.sofa"}
    ask(home, "at sunset turn on Aladdin")
    assert "taken over" in ask(home, "replace the device Aladdin with Hall Light")
    ask(home, "turn on Aladdin")
    assert house.sent[-1][1]["entity_id"] == "light.hall"
    assert "Bedroom" in ask(home, "list my smart home devices") and "First floor" in ask(home, "list my rooms")


# ------------------------------------------------------------------ automations
@pytest.mark.parametrize("text", ["when I leave, unlock the front door", "at 7 pm open the garage", "unlock the front door in 5 minutes"])
def test_no_automation_opens_the_house(home, text):
    """Nothing unlocks or opens by itself.

    Args:
        home: The module.
        text: The request.
    """
    ask(home, text)
    assert home.last["data"]["status"] == "cannot" and not home.store.automations()


def test_an_automation_runs_once_per_event(home, house):
    """Motion switches the light on, the light goes off after its wait, and standing in the hall doesn't repeat it.

    Args:
        home: The module.
        house: The house.
    """
    assert "Automation 1" in ask(home, "when motion is detected in the hall, turn on the hall light for 5 minutes, only after 5 pm")
    look(home, house)
    house.set("binary_sensor.hall", "on")
    look(home, house)
    look(home, house)
    assert [s for s, _ in house.sent] == ["light.turn_on"]
    look(home, house, minutes=5)
    assert house.states["light.hall"]["state"] == "off"
    assert "Hall Light" in ask(home, "automation history")


def test_a_blink_between_two_looks_still_counts(home, house):
    """A sensor that went on and off again since the last look starts its automation.

    Args:
        home: The module.
        house: The house.
    """
    ask(home, "when motion is detected in the hall, turn on the hall light")
    look(home, house)
    house.now += timedelta(seconds=3)
    house.set("binary_sensor.hall", "on")
    house.set("binary_sensor.hall", "off")
    look(home, house)
    assert house.sent


def test_what_is_already_true_at_the_start_is_not_an_event(home, house):
    """A restart doesn't fire everything that happens to be true.

    Args:
        home: The module.
        house: The house.
    """
    house.set("sensor.co2", 1500)
    ask(home, "when co2 in the study is above 1000, turn on the bedroom fan")
    look(home, house)
    look(home, house)
    assert not house.sent
    for v in (600, 1200):
        house.set("sensor.co2", v)
        look(home, house)
    assert len(house.sent) == 1


def test_conditions_holds_people_and_messages(home, house):
    """A held state, a person leaving, and a condition that isn't met.

    Args:
        home: The module.
        house: The house.
    """
    ask(home, "when the tank level is below 20% for 10 minutes, start the water pump and tell me the tank is low")
    ask(home, "when everyone leaves, turn off all lights")
    ask(home, "when Riya leaves, turn on the geyser, only if it's before 5 pm")
    look(home, house)
    house.set("sensor.tank", 10)
    look(home, house)
    assert not house.sent
    look(home, house, minutes=10)
    assert house.sent == [("switch.turn_on", {"entity_id": "switch.pump"})] and "The tank is low" in home.alerts
    house.set("person.riya", "not_home")
    look(home, house)
    assert len(house.sent) == 1
    house.set("person.me", "not_home")
    look(home, house)
    assert {b["entity_id"] for _, b in house.sent[1:]} == {"light.bed", "light.sofa", "light.hall"}


def test_times_and_sunset(home, house):
    """A daily time and sunset each run once, and a one-off time ends after running.

    Args:
        home: The module.
        house: The house.
    """
    for text in ("at sunset turn on the hall light", "every day at 6:05 pm turn on the geyser", "turn off the bed light at 6:07 pm"):
        assert "Automation" in ask(home, text)
    look(home, house)
    for _ in range(12):
        look(home, house, minutes=1)
    assert sorted(b["entity_id"] for _, b in house.sent) == ["light.bed", "light.hall", "switch.geyser"]
    assert [a["enabled"] for a in home.store.automations()] == [1, 1, 0]


def test_clashes_and_impossible_triggers_are_found(home):
    """Opposite switching, a rule that undoes itself, and a sensor that isn't there.

    Args:
        home: The module.
    """
    ask(home, "every day at 7 pm turn on the bed light")
    assert "opposite ways at the same time" in ask(home, "every day at 7 pm turn off the bedroom lights")
    assert "undoes what starts it" in ask(home, "when the geyser turns on, turn off the geyser")
    assert "would never run" in ask(home, "when the kitchen humidity is above 70, turn on the bedroom fan")
    assert len(home.store.automations()) == 3


def test_a_late_step_and_a_runaway_are_stopped(home, house):
    """A wait that ended hours ago while Hestia was off is skipped, and an automation can't run without end.

    Args:
        home: The module.
        house: The house.
    """
    ask(home, "turn on the geyser in 10 minutes")
    look(home, house, hours=5)
    assert not house.sent and any("skipped" in a for a in home.alerts)
    ask(home, "when motion is detected in the hall, turn on the hall light")
    look(home, house)
    for i in range(80):
        house.set("binary_sensor.hall", "off" if i % 2 else "on")
        look(home, house)
    assert len(house.sent) == 30 and any("30 times in an hour" in a for a in home.alerts)


def test_dangers_and_silent_devices_raise_one_alert(home, house):
    """A leak alerts at once and not every ten seconds; a device that goes silent is named once.

    Args:
        home: The module.
        house: The house.
    """
    look(home, house)
    house.set("binary_sensor.leak", "on")
    house.set("fan.bed", "unavailable")
    for _ in range(3):
        look(home, house)
    assert home.alerts == ["Water leak detected: Kitchen Leak in the Kitchen."]
    look(home, house, minutes=61)
    look(home, house)
    assert sum("Bedroom Fan stopped answering" in a for a in home.alerts) == 1


# ------------------------------------------------------------------ energy, water, habits
def fill(home, device, days, per_hour, now=NOW, start=0.0):
    """Record a counter for some days.

    Args:
        home: The module.
        device: The sensor.
        days: How many days back.
        per_hour: Gives the use in one hour from its time.
        now: Until when.
        start: The first reading.

    Returns:
        float: The last reading.
    """
    t, v = (now - timedelta(days=days)).replace(hour=0, minute=0), start
    while t <= now:
        home.store.add_readings("home", [(device, v)], t.timestamp())
        v += per_hour(t)
        t += timedelta(hours=1)
    return v


def test_electricity_use_cost_and_peak(home, house, monkeypatch):
    """Use, slab cost and the busiest hour come from the meter's own readings.

    Args:
        home: The module.
        house: The house.
        monkeypatch: Pytest's patcher.
    """
    monkeypatch.setattr(analytics, "datetime", type("D", (datetime,), {"now": classmethod(lambda cls, tz=None: NOW)}))
    fill(home, "sensor.energy", 40, lambda t: 2.0 if t.hour == 20 else 0.25)
    fill(home, "sensor.fridge", 40, lambda t: 0.05)
    assert "You used 7.8 kWh yesterday" in ask(home, "how much electricity did I use yesterday")
    assert "about ₹62" in (ask(home, "set the electricity price to 8 per unit"), ask(home, "how much electricity did I use yesterday"))[1]
    assert "at 20:00 (2.00 kWh)" in ask(home, "when is my peak electricity usage")
    assert "Fridge" in ask(home, "which devices use the most power") and "1.2" in ask(home, "how much electricity did the fridge use yesterday")
    assert analytics.cost(250, [[100, 0], [200, 2], [None, 5]]) == 450
    assert analytics.grown([(0, 5), (1, 9), (2, 1), (3, 2)]) == 6       # the meter was replaced


def test_unusual_use_and_a_leak_at_night(home):
    """Twice the usual electricity and water that never stops are both pointed out.

    Args:
        home: The module.
    """
    heavy = NOW.replace(hour=0)
    fill(home, "sensor.energy", 20, lambda t: 1.5 if t >= heavy else 0.5 + 0.02 * (t.day % 3))
    fill(home, "sensor.water", 20, lambda t: 0.004)
    m = Meters(home.store, "home", home.devices())
    assert "usually about" in analytics.unusual(m, m.role("electricity"), "The house", NOW)
    assert "means a leak" in analytics.night_flow(m, m.role("water"), NOW)
    assert "72 litres" in ask(home, "how much water did we use today")


def test_habits_become_suggestions(home, house):
    """A light switched on at the same time most evenings is suggested, one switched at random isn't.

    Args:
        home: The module.
        house: The house.
    """
    for d in range(1, 11):
        day = (NOW - timedelta(days=d)).replace(hour=0)
        home.store.add_change("home", "light.hall", (day + timedelta(hours=18, minutes=30 + d % 4)).timestamp(), "off", "on")
        home.store.add_change("home", "fan.bed", (day + timedelta(hours=(d * 5) % 24)).timestamp(), "off", "on")
    r = ask(home, "suggest home automations")
    assert "turn on Hall Light around 18:30 every day" in r and "Bedroom Fan" not in r
    assert classify(re.search(r'Say "(.+?)"', r).group(1)) == "aeolus_automation"


def test_a_battery_that_runs_down(home, house):
    """The slope of the last weeks gives the days left.

    Args:
        home: The module.
        house: The house.
    """
    house.states["sensor.door_battery"] = {"name": "Door Battery", "room": "Hall", "state": "40", "attrs": {"device_class": "battery", "unit_of_measurement": "%"}, "changed": NOW}
    for d in range(20, -1, -1):
        home.store.add_readings("home", [("sensor.door_battery", 40 + 2 * d)], (NOW - timedelta(days=d)).timestamp())
    assert "about 20 days" in " ".join(analytics.failing(home.store, "home", home.devices(), NOW))


def test_old_readings_are_thinned(home):
    """After 30 days one reading an hour is kept, and recent ones all stay.

    Args:
        home: The module.
    """
    for base in (NOW - timedelta(days=40), NOW - timedelta(days=1)):
        for i in range(12):
            home.store.add_readings("home", [("sensor.temp", i)], (base + timedelta(minutes=5 * i)).timestamp())
    home.store.tidy(NOW.timestamp())
    assert len(home.store.readings("home", "sensor.temp", 0)) in (13, 14)      # an hour starts at :30 in India


# ------------------------------------------------------------------ overview
def test_reports_and_the_web_page(home, house):
    """The security report names what is open, and the page's data holds everything it draws.

    Args:
        home: The module.
        house: The house.
    """
    assert "Everything is locked and closed" in ask(home, "is my home secure")
    house.set("cover.garage", "open")
    assert "Open: Garage Door" in ask(home, "is my home secure")
    house.set("sensor.co2", 1400)
    assert "stuffy" in ask(home, "what's the co2 in the study") and "Riya and Arjun are home" in ask(home, "who is home")
    d = home.dashboard_data()
    assert {"home", "homes", "rooms", "people", "energy", "trend", "air", "security", "offline", "automations"} <= set(d) and json.dumps(d)
    page = (ROOT / "templates/home.html").read_text(encoding="utf-8")
    assert "innerHTML" not in page and "/api/aeolus/dashboard" in page
    house.down = ("http://10.0.0.5:8123", "https://far.example")
    assert "can't reach" in home.dashboard_data()["error"]
    house.down = ()
    assert "Installing" in ask(home, "install the update for bulb firmware")


def test_several_homes(house, tmp_path):
    """Each property has its own devices and automations.

    Args:
        house: The house.
        tmp_path: A temporary folder.
    """
    a = AeolusEngine(HomeStore(), [HomeAssistant(n, f"http://10.0.0.{i}:8123", http=house) for i, n in enumerate(("flat", "farmhouse"))], clock=lambda: house.now)
    ask(a, "at sunset turn on the hall light")
    assert "looking after farmhouse" in ask(a, "switch to the home farmhouse") and "no home automations" in ask(a, "list my home automations")
    ask(a, "let Riya control lights in the home flat with telegram 42")
    with request_from("telegram", 42):
        assert "weren't given access to this house" in ask(a, "turn off the bed light")
    commands.names([])


def test_a_sentence_is_an_automation_only_when_all_of_it_is():
    """Half understood isn't understood."""
    assert parse_automation("when I leave, call my mother") is None
    assert parse_automation("when the bed light turns on, turn on the fan and sing") is None
