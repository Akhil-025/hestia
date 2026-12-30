"""
modules/aeolus/engine.py

Aeolus runs the house: it controls and watches devices, runs automations, and explains electricity, water, air and
security. Home Assistant does the talking to devices (``bridge.py``); a device without it can be added by hand so its
electricity still counts.

* A command runs at once and is checked afterwards. Unlocking, opening a garage, gate or door, and turning an alarm or
  siren off always need a yes, tied to what you were shown by a one-time token, and can't be put in an automation.
* While Hestia runs, a watcher looks at the house every few seconds. It records readings, runs automations here on this
  laptop, and raises alerts for leaks, smoke and gas, devices that stop answering, and unusual use.
* Someone you gave limited access can only control what you allowed.
"""
from __future__ import annotations

from core.answers import OK, UNAVAILABLE, UNKNOWN, answer, inside_data
import logging
import re
import secrets
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from core.request_origin import as_typed, is_shared, request_user
from modules.aeolus import analytics, commands
from modules.aeolus.analytics import Meters, day_start
from modules.aeolus.automation import _DANGER, _ON, MEASURES, PRESENCE, House, conflicts, due, parse_statement, say_statement, say_when
from modules.aeolus.bridge import Device, HomeAssistant, HomeError
from modules.aeolus.commands import calls, describe, find, fits, sensitive, strip_the, wanted
from modules.aeolus.route import Request, understand
from modules.aeolus.store import HomeStore
from modules.base import BaseModule

logger = logging.getLogger(__name__)

_ASK_SECONDS = 600
_KIND_WORD = {"light": "lights", "switch": "switches", "fan": "fans", "climate": "climate", "cover": "covers", "lock": "locks", "media": "media", "detector": "detectors",
              "sensor": "sensors", "water heater": "water heaters", "humidifier": "humidifiers", "camera": "cameras", "alarm": "alarms", "vacuum": "vacuums", "valve": "valves"}
# Above this (below, for the second number) indoor air is worth a remark.
LIMITS = {"carbon_dioxide": (1000, None, "stuffy, open a window"), "pm25": (35, None, "high particulate matter"), "pm10": (100, None, "high dust"),
          "volatile_organic_compounds": (500, None, "high VOCs, ventilate"), "carbon_monoxide": (30, None, "dangerous, get out and ventilate"),
          "humidity": (70, 30, "outside the comfortable range"), "temperature": (32, 15, "outside the comfortable range"), "sound_pressure": (70, None, "loud"), "aqi": (150, None, "unhealthy")}


def _ok(text: str, **data: Any) -> dict:
    """A reply.

    Args:
        text (str): What to say.
        **data (Any): Structured details.

    Returns:
        dict: The response envelope.
    """
    return {"response": text, "data": data, "confidence": 0.95}


def _list(names: list[str], most: int = 8) -> str:
    """Names in a sentence.

    Args:
        names (list[str]): The names.
        most (int): How many to write out. Defaults to ``8``.

    Returns:
        str: Such as ``A, B and C``.
    """
    n = list(dict.fromkeys(names))
    if len(n) > most:
        return ", ".join(n[:most]) + f" and {len(n) - most} more"
    return " and ".join([", ".join(n[:-1]), n[-1]]) if len(n) > 1 else "".join(n)


class AeolusEngine(BaseModule):
    """The smart home module."""
    SKILLS = "modules.aeolus.skills"

    name = "aeolus"
    QUERIES = {"endpoint_capabilities": "query_endpoint_capabilities"}
    _INTENTS = frozenset({"control", "status", "devices", "firmware", "automation", "automation_list", "energy", "environment", "water", "presence", "security",
                          "insights", "connection", "properties", "dashboard"})

    def __init__(self, store: Optional[HomeStore] = None, hubs: Optional[list[HomeAssistant]] = None, config: Optional[dict] = None,
                 clock: Callable[[], datetime] = datetime.now) -> None:
        """Create the module.

        Args:
            store (Optional[HomeStore]): Records; in memory when omitted. Optional.
            hubs (Optional[list[HomeAssistant]]): One per property; read from *config* when omitted. Optional.
            config (Optional[dict]): The ``aeolus`` settings. Optional.
            clock (Callable[[], datetime]): The time now; for tests. Defaults to ``datetime.now``.
        """
        self.config = dict(config or {})
        self.store = store or HomeStore()
        self.hubs = {h.name: h for h in (hubs if hubs is not None else self._from_config())} or {"home": HomeAssistant("home", "")}
        self._clock = clock
        self._plans: dict[str, tuple[float, str, list[dict]]] = {}
        self._seen: dict[str, dict[str, Device]] = {}
        self._sun: dict[str, dict] = {}
        self._sun_at: dict[str, float] = {}
        self._true: dict[int, tuple[bool, float, bool]] = {}      # automation -> was true, since when, already ran
        self._last: dict[str, datetime] = {}
        self._read_at: dict[str, float] = {}
        self._told: dict[str, float] = {}
        self._down: dict[str, float] = {}
        self._where: dict[str, Optional[tuple[float, float]]] = {}
        self._tick_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._tell_router()

    def _from_config(self) -> list[HomeAssistant]:
        """The properties in the config.

        Returns:
            list[HomeAssistant]: Their hubs.
        """
        out = []
        for name, h in (self.config.get("homes") or {}).items():
            h = h or {}
            out.append(HomeAssistant(str(name).lower(), str(h.get("url") or ""), str(h.get("token_env") or "HOME_ASSISTANT_TOKEN"), str(h.get("fallback_url") or "")))
        return out

    def can_handle(self, intent: str) -> bool:
        """Whether this module has the intent.

        Args:
            intent (str): Intent name, with or without the ``aeolus_`` prefix.

        Returns:
            bool: True if so.
        """
        return intent.removeprefix("aeolus_") in self._INTENTS

    # ------------------------------------------------------------------ the house
    @property
    def home(self) -> str:
        """The property in use.

        Returns:
            str: Its name.
        """
        h = self.store.setting("", "home")
        return h if h in self.hubs else next(iter(self.hubs))

    def _connected(self, home: str) -> bool:
        """Whether a property has a hub address.

        Args:
            home (str): The property.

        Returns:
            bool: True if so.
        """
        return bool(self.hubs[home].urls)

    def devices(self, home: Optional[str] = None) -> list[Device]:
        """The property's devices, with your names, rooms and hand-added devices.

        Args:
            home (Optional[str]): The property; the one in use when omitted. Optional.

        Returns:
            list[Device]: The property's devices, with your names, rooms and hand-added devices.

        Raises:
            HomeError: If the hub can't be reached.
        """
        home = home or self.home
        notes, floors = self.store.device_notes(home), self.store.rooms(home)
        out = []
        for d in self.hubs[home].devices() if self._connected(home) else []:
            n = notes.pop(d.id, None)
            if n:
                if n["hidden"]:
                    continue
                d.name, d.room, d.watts = n["name"] or d.name, n["room"] or d.room, n["watts"]
            d.floor = floors.get(d.room.lower(), "") or d.floor
            out.append(d)
        for n in notes.values():
            if n["id"].startswith("own."):
                out.append(Device(n["id"], n["name"], n["kind"] or "switch", n["state"] or "off", room=n["room"], floor=floors.get(n["room"], ""), home=home, watts=n["watts"]))
        self._tell_router(out)
        return out

    def _tell_router(self, devices: Optional[list[Device]] = None) -> None:
        """Give the router the names in use.

        Args:
            devices (Optional[list[Device]]): The devices just read. Optional.
        """
        home = self.home
        words = [d.name for d in devices or []] + [d.id for d in devices or []] + [d.room for d in devices or []] + [d.floor for d in devices or []]
        words += [n["name"] for n in self.store.device_notes(home).values()] + list(self.store.rooms(home)) + list(self.store.groups(home)) + list(self.hubs)
        words += [w for d in devices or [] if d.kind == "person" for w in (d.name, d.name.split()[0])]
        commands.names([*words, *(commands.KNOWN if devices is None else ())])

    def _house(self, devices: list[Device], home: Optional[str] = None) -> House:
        """The house as it is now, for judging statements.

        Args:
            devices (list[Device]): Its devices.
            home (Optional[str]): The property. Optional.

        Returns:
            House: The state.
        """
        home = home or self.home
        if self._connected(home) and time.monotonic() - self._sun_at.get(home, -1e9) > 300:
            self._sun[home], self._sun_at[home] = self.hubs[home].sun(), time.monotonic()
        return House(devices, self.store.groups(home), self._sun.get(home), self._clock(), str(self.config.get("my_name") or ""), self._near(devices, home))

    def _near(self, devices: list[Device], home: str) -> Optional[bool]:
        """Whether your own device was last seen at home, for a hub that tracks nobody.

        Args:
            devices (list[Device]): The devices to choose from.
            home (str): The property.

        Returns:
            Optional[bool]: None when unknown.
        """
        if any(d.kind in ("person", "tracker") for d in devices) or not self._connected(home):
            return None
        at = self.queries.ask("mnemosyne", "device_location")
        if home not in self._where:
            self._where[home] = self.hubs[home].place()
        here = self._where[home]
        if not here or not isinstance(at, dict):
            return None
        try:
            lat, lon = float(at.get("lat", at.get("latitude"))), float(at.get("lon", at.get("longitude")))
        except (TypeError, ValueError):
            return None
        import math
        dx, dy = math.radians(lon - here[1]) * math.cos(math.radians(here[0])), math.radians(lat - here[0])
        return 6_371_000 * math.hypot(dx, dy) < float(self.config.get("home_radius_m", 200))

    # ------------------------------------------------------------------ entry point
    def query_endpoint_capabilities(self, params: dict) -> dict:
        """Home devices that can be seen, with their state and its age.

        Args:
            params (dict): What to ask about.

        Returns:
            dict: A state, the time and the values.
        """
        try:
            devices = self.devices()
        except Exception:
            return answer(UNAVAILABLE, "The home hub can't be reached")
        if not devices:
            return answer(UNAVAILABLE, "No home hub or hand-added device is set up")
        now = self._clock().timestamp()
        return answer(endpoints=[{"id": d.id, "name": d.name, "kind": d.kind, "state": d.state, "online": d.online,
                                  "state_age_seconds": round(now - d.changed) if d.changed else None} for d in devices])

    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Answer a request.

        Args:
            intent (str): Intent name.
            entities (dict): ``raw_query``; for a confirmed command also its token.
            context (dict): Conversation context, unused.

        Returns:
            dict: The response envelope.
        """
        e = entities or {}
        try:
            token = str(e.get("aeolus_plan") or "")
            if token:
                return self._approve(token, e.get("_confirmed") is True)
            text = as_typed(str(e.get("raw_query") or e.get("text") or ""))
            if not text and e.get("command"):               # another module, or a rule, asking for something
                text = str(e["command"])
            req = understand(text)
            if req is None and text:
                # A name the router didn't know yet, such as right after a start.
                self.devices()
                req = understand(text)
            if req is None or (req.intent not in ("devices", "connection", "properties") and self._empty()):
                return self._unknown(text)
            if req.intent not in ("control", "properties") and self._limited() is not None and req.intent in ("devices", "firmware", "automation", "connection"):
                return _ok("You can control the devices you were given, but not change how the house is set up.", status="not_allowed")
            return getattr(self, f"_do_{req.intent}")(req)
        except HomeError as exc:
            return _ok(str(exc), status="unreachable")
        except ValueError as exc:
            return _ok(f"{exc}.".replace("..", "."), status="cannot")

    def _empty(self) -> bool:
        """Whether there is no house yet: nothing connected and no device added by hand.

        Returns:
            bool: Whether it is so.
        """
        return not self._connected(self.home) and not self.store.device_notes(self.home)

    def _unknown(self, text: str) -> dict:
        """Say that the request wasn't understood.

        Args:
            text (str): The request.

        Returns:
            dict: The reply.
        """
        if self._empty():
            return _ok("Your house isn't connected yet. Aeolus works through Home Assistant: put its address under aeolus.homes in the config and its access token in .env. "
                       "You can also add a device by hand: \"add device geyser in the bathroom, 2000 watts\".", status="not_set_up")
        return _ok("I didn't understand that as something for the house. Try \"turn off the bedroom lights\", \"at sunset turn on the porch light\", \"how much electricity did I use today\" "
                   "or \"list my smart home devices\".", status="unknown")

    def _limited(self) -> Optional[dict]:
        """The limits of whoever is asking.

        Returns:
            Optional[dict]: Their ``kinds`` and ``homes``, or None for full access.
        """
        user = request_user()
        return next(({**m, "name": n} for n, m in self.store.members().items() if user and m["chat"] == user), None)

    # ------------------------------------------------------------------ control
    def _pick(self, devices: list[Device], c: dict, groups: dict) -> list[Device]:
        """The devices for a command, or a helpful error.

        Args:
            devices (list[Device]): Every device.
            c (dict): The command.
            groups (dict): Your groups.

        Returns:
            list[Device]: At least one device.

        Raises:
            ValueError: If nothing fits, or it isn't clear which.
        """
        hit = find(devices, c["target"], groups, fits(c))
        if c["verb"] in ("temperature", "mode", "humidity") and not hit:
            hit = [d for d in devices if d.kind in fits(c) and strip_the(c["target"]).lower() in (d.room.lower(), d.floor.lower())]
        if not hit:
            other = find(devices, c["target"], groups)
            if other:
                raise ValueError(f"{_list([d.name for d in other])} can't do that")
            near = [d.name for d in devices if d.kind in fits(c)]
            raise ValueError(f"I know nothing here called \"{c['target']}\"" + (f". I have {_list(near)}" if near else ""))
        places = [p for d in devices for p in (d.room.lower(), d.floor.lower()) if p]
        for part in re.split(r"\s*,\s*(?:and )?| and ", c["target"]):
            low = strip_the(part).lower()
            if re.search(r"\b(?:all|every|everything|both)\b|s$", part, re.I) or low in groups or any(p in low for p in places):
                continue
            some = find(devices, part, groups, fits(c))
            if len({d.name.lower() for d in some}) > 1:
                raise ValueError(f"Which one: {_list([d.name for d in some])}? Say its name, or say \"all\"")
        return hit

    def _do_control(self, req: Request) -> dict:
        """Carry out commands, now or later.

        Args:
            req (Request): The request.

        Returns:
            dict: What happened, or the question for a sensitive command.
        """
        devices, groups, limits = self.devices(), self.store.groups(self.home), self._limited()
        ask, plan = [], []
        for c in req.commands:
            hit = self._pick(devices, c, groups)
            if limits is not None:
                if limits["homes"] and self.home not in limits["homes"]:
                    return _ok("You weren't given access to this house.", status="not_allowed")
                bad = [d for d in hit if d.kind not in limits["kinds"]]
                if bad:
                    return _ok(f"You weren't given access to {_list([d.name for d in bad])}.", status="not_allowed")
            guarded = [d for d in hit if sensitive(c, d)]
            if guarded and is_shared():                      # somebody outside an open window could say yes too
                return _ok(f"I don't {c.get('do')} {_list([d.name for d in guarded])} from this speaker, because I can't tell who is asking. Ask me on your phone.", status="not_allowed")
            if guarded and (c.get("delay") or c.get("hold")):
                raise ValueError(f"I only {c.get('do')} {_list([d.name for d in guarded])} when you ask for it at that moment, not later")
            for d in guarded:
                calls(c, d)                                 # say now, not after your yes, that it can't be done
            ask += [describe(c, d.name) for d in guarded]
            plan.append({**c, "ids": [d.id for d in hit]})
        if not ask:
            return self._carry_out(plan, devices)
        token = "home-" + secrets.token_hex(12)
        now = time.monotonic()
        self._plans = {k: p for k, p in self._plans.items() if now - p[0] < _ASK_SECONDS}
        self._plans[token] = (now, self.home, plan)
        what = _list([describe(c, _list([d.name for d in devices if d.id in c["ids"]])) for c in plan])
        return {"response": f"This will {what}. Say yes to go ahead, or no to cancel.", "data": {"status": "needs_yes"}, "confidence": 0.95, "needs_confirmation": True,
                "confirm_intent": "control", "confirm_entities": {"aeolus_plan": token}, "confirm_label": what}

    def _approve(self, token: str, confirmed: bool) -> dict:
        """Carry out a sensitive command you approved, once.

        Args:
            token (str): Its token.
            confirmed (bool): Whether the orchestrator got your yes.

        Returns:
            dict: What happened.
        """
        made, home, plan = self._plans.pop(token, (-1e9, "", []))
        if not confirmed or time.monotonic() - made > _ASK_SECONDS or home != self.home:
            return _ok("That approval is no longer valid, so I did nothing. Ask me again.", status="expired")
        limits, devices = self._limited(), self.devices()
        if limits is not None and any(d.kind not in limits["kinds"] for d in devices for c in plan if d.id in c["ids"]):
            return _ok("You weren't given access to that.", status="not_allowed")
        return self._carry_out(plan, devices)

    def _carry_out(self, plan: list[dict], devices: list[Device]) -> dict:
        """Run commands whose devices are settled, and schedule the later ones.

        Args:
            plan (list[dict]): Commands with ``ids``.
            devices (list[Device]): The devices to choose from.

        Returns:
            dict: What happened.
        """
        by, lines, good = {d.id: d for d in devices}, [], True
        now = self._clock().timestamp()
        for c in plan:
            hit = [by[i] for i in c["ids"] if i in by]
            names, delay, hold = _list([d.name for d in hit]), c.pop("delay", 0), c.pop("hold", 0)
            clean = {k: v for k, v in c.items() if k != "ids"}
            if delay:
                self.store.wait(0, now + delay, [{"home": self.home}, {"do": {**clean, "ids": c["ids"]}}])
                lines.append(f"I'll {describe(clean, names)} at {datetime.fromtimestamp(now + delay):%H:%M}." + self._needs_running())
                continue
            ok, line = self._send(clean, hit)
            good &= ok
            lines.append(line)
            if hold and ok and clean["verb"] == "power":
                back = {**clean, "do": "off" if clean["do"] == "on" else "on", "ids": c["ids"]}
                self.store.wait(0, now + hold, [{"home": self.home}, {"do": back}])
                lines.append(f"I'll {describe(back, names)} again at {datetime.fromtimestamp(now + hold):%H:%M}." + self._needs_running())
        return _ok("\n".join(lines), status="done" if good else "failed")

    def _needs_running(self) -> str:
        """A warning when nothing watches the house.

        Returns:
            str: The warning, or empty.
        """
        return "" if self._thread and self._thread.is_alive() else " (This happens only while Hestia's background work is running, and it isn't now.)"

    def _send(self, c: dict, hit: list[Device], home: Optional[str] = None, check: bool = True) -> tuple[bool, str]:
        """Do one command on some devices and look whether it worked.

        Args:
            c (dict): The command.
            hit (list[Device]): The devices.
            home (Optional[str]): The property. Optional.
            check (bool): Read the state back. Defaults to ``True``.

        Returns:
            tuple[bool, str]: Whether all of them did it, and what to say.
        """
        home = home or self.home
        hub, done, bad = self.hubs[home], [], []
        for d in hit:
            if d.id.startswith("own."):
                bad.append(f"{d.name} isn't connected, so I can't switch it. Once you have, say \"mark {d.name} as {c.get('do', 'on')}\"")
                continue
            if not d.online:
                bad.append(f"{d.name} is offline")
                continue
            try:
                for service, data in calls(c, d):
                    hub.call(service, d.id, data)
                done.append(d)
            except (HomeError, ValueError) as exc:
                bad.append(str(exc).rstrip(".") if d.name in str(exc) else f"{d.name}: {str(exc).rstrip('.')}")
        slow: list[Device] = []
        if check and any(wanted(c, d) for d in done):
            slow = [d for d in done if wanted(c, d)]
            for pause in (0.3, 1.0, 2.0):
                time.sleep(pause)
                try:
                    now = {x.id: x.state for x in hub.devices()}
                except HomeError:
                    break
                slow = [d for d in slow if now.get(d.id) not in wanted(c, d)]
                if not slow:
                    break
        lines = []
        fine = [d.name for d in done if d not in slow]
        if fine:
            s = describe(c, _list(fine))
            lines.append(f"Done: {s}.")
        if slow:
            lines.append(f"I asked, but {_list([d.name for d in slow])} {'has' if len(slow) == 1 else 'have'}n't changed yet.")
        lines += [f"{b}." for b in bad]
        return not bad and not slow, " ".join(lines)

    # ------------------------------------------------------------------ state
    @staticmethod
    def _state(d: Device) -> str:
        """A device's state in words.

        Args:
            d (Device): The device.

        Returns:
            str: Such as ``on at 40%``.
        """
        if not d.online:
            return "offline"
        a = d.attrs
        if d.kind == "light" and d.state == "on" and a.get("brightness") is not None:
            return f"on at {round(float(a['brightness']) / 2.55)}%"
        if d.kind == "fan" and d.state == "on" and a.get("percentage") is not None:
            return f"on at {a['percentage']}%"
        if d.kind in ("climate", "water heater"):
            s = d.state.replace("_", " ")
            if a.get("temperature") is not None:
                s += f", set to {a['temperature']:g}°"
            return s + (f", now {a['current_temperature']:g}°" if a.get("current_temperature") is not None else "")
        if d.kind == "detector":
            on = d.state == "on"
            words = {"door": ("open", "closed"), "window": ("open", "closed"), "opening": ("open", "closed"), "garage_door": ("open", "closed"), "moisture": ("wet", "dry"), "motion": ("motion", "no motion"),
                     "occupancy": ("occupied", "empty"), "presence": ("home", "away"), "smoke": ("smoke!", "no smoke"), "gas": ("gas!", "no gas"), "carbon_monoxide": ("carbon monoxide!", "clear"),
                     "battery": ("low", "fine"), "lock": ("unlocked", "locked"), "problem": ("problem", "fine"), "connectivity": ("connected", "disconnected")}.get(d.cls, ("on", "off"))
            return words[0 if on else 1] if d.state in ("on", "off") else d.state
        return f"{d.state} {d.unit}".strip().replace("_", " ")

    def _do_status(self, req: Request) -> dict:
        """Say what state something is in.

        Args:
            req (Request): The request.

        Returns:
            dict: The state.
        """
        a, devices = req.args, self.devices()
        usable = [d for d in devices if d.kind not in ("update", "scene", "script", "button", "sensor", "person", "tracker")]
        want = {"shut": "closed", "running": "on"}.get(a.get("s", "").lower(), a.get("s", "").lower())
        if req.action == "on":
            kinds = commands.kinds_in(a.get("kind") or a.get("k2") or "")
            where = strip_the(a.get("x", "")).lower()
            rows = [d for d in usable if (not where or where in (d.room.lower(), d.floor.lower())) and d.online and d.kind not in ("camera", "detector") or d.kind == "detector" and d.cls in ("door", "window", "opening", "garage_door")
                    and (not where or where in (d.room.lower(), d.floor.lower()))]
            word = (a.get("kind") or a.get("k2") or "").lower()
            if "door" in word or "window" in word:
                w = "door" if "door" in word else "window"
                rows = [d for d in rows if w in d.cls or w in d.name.lower()]
            elif kinds:
                rows = [d for d in rows if d.kind in kinds]
            elif want == "on":
                rows = [d for d in rows if d.kind in ("light", "switch", "fan", "climate", "media", "humidifier", "water heater")]
            hit = [d for d in rows if (d.state in _ON) == (want in ("on", "open", "unlocked"))]
            return _ok(f"{_list([d.name for d in hit], 15)} {'is' if len(hit) == 1 else 'are'} {want}." if hit else f"Nothing {('in the ' + where + ' ') if where else ''}is {want}.", devices=[d.id for d in hit])
        t = a["x"]
        hit = find(usable, t, self.store.groups(self.home)) or find(devices, t, self.store.groups(self.home))
        if not hit:
            raise ValueError(f"I know nothing here called \"{strip_the(t)}\"")
        if want and len(hit) == 1:
            is_on = hit[0].state in _ON
            yes = is_on == (want in ("on", "open", "unlocked"))
            return _ok(f"{'Yes' if yes else 'No'}, {hit[0].name} is {self._state(hit[0])}.", state=hit[0].state)
        return _ok("\n".join(f"- {d.name}: {self._state(d)}" for d in hit[:30]), states={d.id: d.state for d in hit})

    # ------------------------------------------------------------------ registry, rooms and groups
    def _one(self, devices: list[Device], text: str) -> Device:
        """The single device some words mean.

        Args:
            devices (list[Device]): The devices to choose from.
            text (str): The words.

        Returns:
            Device: The device.

        Raises:
            ValueError: If there is none, or more than one.
        """
        hit = find([d for d in devices if d.kind not in ("update", "scene")], text)
        if len(hit) != 1:
            raise ValueError(f"I know nothing here called \"{strip_the(text)}\"" if not hit else f"Which one: {_list([d.name for d in hit])}")
        return hit[0]

    def _do_devices(self, req: Request) -> dict:
        """Look after the list of devices, rooms and groups.

        Args:
            req (Request): The request.

        Returns:
            dict: The reply.
        """
        a, home, act = req.args, self.home, req.action
        x, to = strip_the(a.get("x", "")), strip_the(a.get("to", ""))
        if act == "discover":
            found = self.hubs[home].flows()
            return _ok(f"Home Assistant found {len(found)}: {_list([f['title'] for f in found])}. Finish adding them in Home Assistant under Settings, Devices, because some ask for a code or a press on the device."
                       if found else "Home Assistant hasn't found anything new. Put the device in pairing mode, or say \"pair a new zigbee device\".", found=found)
        if act == "pair":
            return self._pair(x.lower().replace("-", ""))
        if act == "room":
            self.store.set_room(home, x, to or None)
            self._tell_router()
            return _ok(f"Added the room {x.lower()}{f' on the {to.lower()}' if to else ''}.")
        if act == "unroom":
            return _ok(f"Removed the room {x.lower()}." if self.store.drop_room(home, x) else f"There is no room {x.lower()} of yours. Rooms from Home Assistant are changed there.")
        if act == "groups":
            g = self.store.groups(home)
            return _ok("\n".join(f"- {n}: {len(m)} members" for n, m in g.items()) or "You have no groups.", groups=list(g))
        if act == "ungroup":
            known = x.lower() in self.store.groups(home)
            self.store.set_group(home, x, [])
            return _ok(f"Deleted the group {x.lower()}." if known else f"There is no group {x.lower()}.")
        if act == "add":
            watts = float(a.get("w", 0)) * (1000 if a.get("wu", "").lower() == "kw" else 1)
            i = "own." + re.sub(r"\W+", "_", x.lower()).strip("_")
            room = strip_the(a.get("room", "")).lower()
            self.store.note_device(home, i, name=x, room=room, watts=watts, state="off", kind=next((k for k in commands.kinds_in(x) if k != "climate"), "switch"))
            if room:
                self.store.set_room(home, room)
            self._tell_router()
            return _ok(f"Added {x}{f' in the {room}' if room else ''}. It isn't connected, so I can't switch it" + (f", but with {watts:.0f} watts I can work out its electricity when you say \"mark {x} as on\" and \"as off\"." if watts else "."), id=i)
        devices = self.devices()
        if act == "list":
            rows = [d for d in devices if d.kind not in ("update", "person", "tracker", "scene", "script", "button")]
            if x:
                rows = [d for d in rows if x.lower() in (d.room.lower(), d.floor.lower())]
            by: dict[str, list[str]] = defaultdict(list)
            for d in rows:
                by[d.room or "no room"].append(f"{d.name} ({self._state(d)})")
            return _ok(f"{len(rows)} devices:\n" + "\n".join(f"- {r.capitalize()}: {_list(n, 12)}" for r, n in sorted(by.items())) if rows else ("There are no devices" + (f" in the {x.lower()}." if x else " yet.")),
                       devices=[d.id for d in rows])
        if act == "rooms":
            by2: dict[str, dict[str, int]] = defaultdict(dict)
            floor = dict(self.store.rooms(home))
            for d in devices:
                if d.room:
                    floor[d.room.lower()] = floor.get(d.room.lower()) or d.floor.lower()
            for r, f in floor.items():
                by2[f][r] = sum(d.room.lower() == r for d in devices)
            return _ok("\n".join(f"- {(f or 'no floor').capitalize()}: " + ", ".join(f"{r} ({n} devices)" for r, n in sorted(rs.items())) for f, rs in sorted(by2.items())) or "There are no rooms yet. Say \"add room study on the first floor\".")
        if act == "group":
            members: list[str] = []
            for p in re.split(r"\s*,\s*(?:and )?| and ", a["x"]):
                p = strip_the(p)
                rooms = {d.room.lower() for d in devices} | set(self.store.rooms(home))
                if p.lower() in rooms:
                    members.append(f"room:{p.lower()}")
                    continue
                hit = find([d for d in devices if d.kind not in ("sensor", "update")], p)
                if not hit:
                    raise ValueError(f"I know nothing here called \"{p}\"")
                members += [d.id for d in hit]
            self.store.set_group(home, to, list(dict.fromkeys(members)))
            self._tell_router(devices)
            return _ok(f"Made the group {to.lower()} with {len(set(members))} members. \"Turn off {to.lower()}\" works now.")
        d = self._one(devices, x)
        if act == "rename":
            self.store.note_device(home, d.id, name=to)
            self._tell_router(devices)
            return _ok(f"{d.name} is now called {to}.")
        if act == "place":
            self.store.set_room(home, to)
            self.store.note_device(home, d.id, room=to.lower())
            self._tell_router(devices)
            return _ok(f"{d.name} is in the {to.lower()}.")
        if act == "mark":
            if not d.id.startswith("own."):
                return _ok(f"{d.name} is connected and tells me its state itself: it is {self._state(d)}.")
            if d.state != to.lower():
                self.store.add_change(home, d.id, self._clock().timestamp(), d.state, to.lower())
            self.store.note_device(home, d.id, state=to.lower())
            return _ok(f"Noted: {d.name} is {to.lower()}.")
        if act == "remove":
            if d.id.startswith("own."):
                self.store.forget_device(home, d.id)
                return _ok(f"Removed {d.name}.")
            self.store.note_device(home, d.id, hidden=1)
            return _ok(f"I'll ignore {d.name} from now on. To take it off the hub too, delete it in Home Assistant.")
        new = self._one(devices, to)
        name, room = d.name, d.room
        self.store.rename_device_id(home, d.id, new.id)
        self.store.note_device(home, new.id, name=name, room=room.lower())
        return _ok(f"The new device has taken over the name {name}{f', the {room.lower()}' if room else ''}, and its groups, automations and history.")

    def _pair(self, tech: str) -> dict:
        """Open the hub for a new device.

        Args:
            tech (str): The technology, or empty.

        Returns:
            dict: What to do.
        """
        hub = self.hubs[self.home]
        if tech in ("zigbee", ""):
            for service, data in (("zha.permit", {"duration": 120}), ("mqtt.publish", {"topic": "zigbee2mqtt/bridge/request/permit_join", "payload": "{\"time\": 120}"})):
                try:
                    hub.call(service, "", data)
                    return _ok("The Zigbee hub accepts new devices for two minutes. Put the device in pairing mode now (usually by holding its button), then say \"find new devices\".", status="pairing")
                except HomeError as exc:
                    if "reach" in str(exc) or "token" in str(exc):
                        raise
            if tech:
                return _ok("Home Assistant has no Zigbee hub that I can open. Add one there first (ZHA or Zigbee2MQTT, with a USB stick).", status="no_radio")
        how = {"zwave": "Settings, Devices, Z-Wave, Add device", "matter": "the Home Assistant phone app: Settings, Devices, Add device, Matter. It scans the code on the device", "thread": "the Home Assistant phone app, the same way as Matter",
               "bluetooth": "Settings, Devices. Bluetooth devices near the hub appear there by themselves", "mqtt": "your MQTT broker. Devices that announce themselves appear by themselves"}.get(tech, "Settings, Devices, Add integration")
        return _ok(f"Add it in Home Assistant under {how}. I can use it as soon as it is there.", status="manual")

    def _do_firmware(self, req: Request) -> dict:
        """List or install device updates.

        Args:
            req (Request): The request.

        Returns:
            dict: The reply.
        """
        rows = [d for d in self.devices() if d.kind == "update" and d.state == "on"]
        if req.action == "check":
            return _ok("Updates:\n" + "\n".join(f"- {d.name}: {d.attrs.get('installed_version')} to {d.attrs.get('latest_version')}" for d in rows) + "\nSay \"install the update for ...\" for one."
                       if rows else "Every device is up to date.", updates=[d.id for d in rows])
        name = strip_the(req.args["x"]).lower()
        hit = [d for d in rows if name in d.name.lower()]
        if len(hit) != 1:
            raise ValueError(f"There is no update waiting for \"{name}\"" if not hit else f"Which one: {_list([d.name for d in hit])}")
        if not int(hit[0].attrs.get("supported_features") or 0) & 1:
            return _ok(f"{hit[0].name} has an update, but it can only be installed with the maker's own app.", status="cannot")
        self.hubs[self.home].call("update.install", hit[0].id)
        return _ok(f"Installing {hit[0].name}, version {hit[0].attrs.get('latest_version')}. Leave the device powered until it's done.", status="started")

    # ------------------------------------------------------------------ automations
    def _do_automation(self, req: Request) -> dict:
        """Create, pause, resume, delete or run an automation.

        Args:
            req (Request): The request.

        Returns:
            dict: The reply.
        """
        if req.action == "create":
            return self._create(req.args["said"], req.automation or {})
        n = int(req.args["x"])
        rows = self.store.automations(number=n)
        if not rows:
            return _ok(f"There is no automation {n}.", status="missing")
        if req.action == "delete":
            self.store.drop_automation(n)
            return _ok(f"Deleted automation {n}: {rows[0]['said']}.")
        if req.action == "run":
            ok, detail = self._run_actions(rows[0], rows[0]["spec"]["then"], self.devices(rows[0]["home"]))
            return _ok(f"Ran automation {n}. {detail}", status="done" if ok else "failed")
        self.store.set_automation(n, enabled=req.action == "resume")
        self._true.pop(n, None)
        return _ok(f"Automation {n} is {'on again' if req.action == 'resume' else 'paused'}.")

    def _create(self, said: str, spec: dict) -> dict:
        """Check an automation against the real house and save it.

        Args:
            said (str): Your words.
            spec (dict): The automation.

        Returns:
            dict: What it will do.
        """
        devices, home = self.devices(), self.home
        groups, house = self.store.groups(home), self._house(devices)
        for a in spec["then"]:
            if "do" in a:
                hit = self._pick(devices, a["do"], groups)
                guarded = [d.name for d in hit if sensitive(a["do"], d)]
                if guarded:
                    raise ValueError(f"I don't {a['do'].get('do')} {_list(guarded)} by automation, because it could let someone in while you're away. Ask me at that moment")
        for s in ([spec["when"]["if"]] if "if" in spec["when"] else []) + spec["only"]:
            if house.true(s) is None and s["is"] != "dark":
                raise ValueError(f"Nothing here can tell me whether {say_statement(s)}, so that automation would never run. Say \"list my smart home devices\" to see the sensors")
        if spec["when"].get("at") in ("sunrise", "sunset") and not self._sun.get(home):
            raise ValueError("Home Assistant doesn't tell me when the sun sets. Turn on its Sun integration")
        n = self.store.add_automation(home, said, spec)
        what = ", then ".join(self._say_action(a) for a in spec["then"])
        text = f"Automation {n}: {say_when(spec['when']) if not spec['once'] else 'once at ' + spec['when']['at']}" + "".join(f", only if {say_statement(s)}" for s in spec["only"]) + f", {what}."
        clash = [c for c in self._conflicts() if re.search(rf"\b{n}\b", c)]
        return _ok(text + self._needs_running() + ("\nBut: " + " ".join(clash) if clash else ""), id=n, conflicts=clash)

    @staticmethod
    def _say_action(a: dict) -> str:
        """An action in words.

        Args:
            a (dict): The action.

        Returns:
            str: The words.
        """
        if "wait" in a:
            return f"wait {a['wait'] // 60} minutes" if a["wait"] >= 60 else f"wait {a['wait']} seconds"
        if "say" in a:
            return "tell you" + (f" \"{a['say']}\"" if a["say"] else "")
        return describe(a["do"], a["do"]["target"])

    def _conflicts(self) -> list[str]:
        """Automations that work against each other.

        Returns:
            list[str]: One line per problem.
        """
        devices, groups = self.devices(), self.store.groups(self.home)

        def same(a: str, b: str) -> bool:
            """Whether two targets share a device.

            Args:
                a (str): One target.
                b (str): The other.

            Returns:
                bool: True if so.
            """
            sw = [d for d in devices if d.kind not in ("sensor", "update")]
            return bool({d.id for d in find(sw, a, groups)} & {d.id for d in find(sw, b, groups)})
        return conflicts(self.store.automations(self.home), same)

    def _do_automation_list(self, req: Request) -> dict:
        """List automations, what they did, or how they clash.

        Args:
            req (Request): The request.

        Returns:
            dict: A dictionary with the details.
        """
        rows = self.store.automations(self.home)
        if req.action == "conflicts":
            c = self._conflicts()
            return _ok("\n".join(f"- {x}" for x in c) or "Your automations don't clash.", conflicts=c)
        if req.action == "history":
            names = {r["id"]: r["said"] for r in rows}
            runs = self.store.runs(limit=20)
            return _ok("\n".join(f"- {datetime.fromtimestamp(r['at']):%d %b %H:%M}, " + (f"automation {r['automation']}" if r["automation"] else "timer") + (f" ({names[r['automation']][:60]})" if r["automation"] in names else "")
                                 + f": {'' if r['ok'] else 'failed. '}{r['detail']}" for r in runs) or "No automation has run yet.", runs=len(runs))
        return _ok("\n".join(f"{r['id']}. {r['said']}" + ("" if r["enabled"] else " (paused)") + (f", last ran {datetime.fromtimestamp(r['last_run']):%d %b %H:%M}" if r["last_run"] else "") for r in rows)
                   or "You have no home automations. Try \"at sunset, turn on the porch light\".", automations=[r["id"] for r in rows])

    def _run_actions(self, auto: dict, actions: list[dict], devices: list[Device]) -> tuple[bool, str]:
        """Do an automation's actions up to its next wait, and keep the rest for later.

        Args:
            auto (dict): The automation; ``id`` 0 for a timer.
            actions (list[dict]): What is left to do.
            devices (list[Device]): The property's devices.

        Returns:
            tuple[bool, str]: Whether it worked, and what happened.
        """
        good, lines = True, []
        for i, a in enumerate(actions):
            if "home" in a:
                continue
            if "wait" in a:
                self.store.wait(auto["id"], self._clock().timestamp() + a["wait"], [{"home": auto["home"]}, *actions[i + 1:]])
                lines.append("The rest follows " + (f"in {a['wait'] // 60} minutes." if a["wait"] >= 60 else f"in {a['wait']} seconds."))
                break
            if "say" in a:
                words = re.sub(r"^to ", "", a["say"])
                self._alert(words[:1].upper() + words[1:] or f"{auto.get('said', 'Your automation')}: it happened just now.", "high", "home_automation")
                lines.append("Told you.")
                continue
            c = dict(a["do"])
            ids = c.pop("ids", None)
            try:
                hit = [d for d in devices if d.id in ids] if ids else self._pick(devices, c, self.store.groups(auto["home"]))
                if any(sensitive(c, d) for d in hit):
                    raise ValueError("I don't do that by automation")
                ok, line = self._send(c, hit, auto["home"])
            except (HomeError, ValueError) as exc:
                ok, line = False, f"{exc}."
            good &= ok
            lines.append(line)
        text = " ".join(lines)
        self.store.log_run(auto["id"], good, text)
        if auto["id"]:
            self.store.set_automation(auto["id"], ran=self._clock().timestamp())
        if not good:
            self._alert(f"A home automation didn't fully work ({auto.get('said', 'a timer')}): {text}", "normal", "home_automation", f"auto{auto['id']}", 86400)
        return good, text

    # ------------------------------------------------------------------ the watcher
    def start(self) -> None:
        """Start watching the house in the background. Main calls this in the one process that does background work.
        """
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()

        def loop() -> None:
            """Look at the house until told to stop."""
            while not self._stop.wait(max(2.0, float(self.config.get("poll_seconds", 10)))):
                try:
                    self.tick()
                except Exception:
                    logger.exception("Aeolus: a look at the house failed.")
        self._thread = threading.Thread(target=loop, name="aeolus-watch", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop watching."""
        self._stop.set()

    def tick(self) -> None:
        """Look at every property once: record, run what is due, and raise alerts."""
        with self._tick_lock:
            for r in self.store.take_waiting(self._clock().timestamp()):
                home = next((a["home"] for a in r["actions"] if "home" in a), self.home)
                if home in self.hubs:
                    self._later(r, home)
            for home in self.hubs:
                if self._connected(home) or self.store.device_notes(home):
                    self._watch(home)

    def _later(self, row: dict, home: str) -> None:
        """Go on with a sequence whose wait is over.

        Args:
            row (dict): The waiting sequence.
            home (str): The property.
        """
        auto = next(iter(self.store.automations(number=row["automation"])), None) if row["automation"] else {"id": 0, "home": home, "said": "a timer"}
        if auto is None:
            return
        late = self._clock().timestamp() - row["due"]
        if late > 3600:                                     # Hestia was off; turning things on hours late would surprise you
            self.store.log_run(auto["id"], False, f"Skipped, because it was due {late / 3600:.1f} hours earlier while Hestia wasn't running.")
            self._alert(f"Something I was going to do at home ({auto['said']}) was due while Hestia was off, so I skipped it.", "high", "home_automation")
            return
        try:
            self._run_actions(auto, row["actions"], self.devices(home))
        except HomeError as exc:
            self.store.log_run(auto["id"], False, str(exc))
            self.store.wait(row["automation"], self._clock().timestamp() + 60, row["actions"])

    def _watch(self, home: str) -> None:
        """Look at one property.

        Args:
            home (str): The property.
        """
        now = self._clock()
        stamp = now.timestamp()
        try:
            devices = self.devices(home)
        except HomeError as exc:
            first = self._down.setdefault(home, stamp)
            if stamp - first > 300:
                self._alert(f"I haven't reached {home} for {int((stamp - first) / 60)} minutes, so its automations aren't running. {exc}", "high", "home_connection", f"down:{home}", 6 * 3600)
            return
        if self._down.pop(home, None) is not None and f"down:{home}" in self._told:
            self._told.pop(f"down:{home}")
            self._alert(f"{home.capitalize()} is connected again.", "normal", "home_connection")
        before = self._seen.get(home)
        house = self._house(devices, home)
        last, sun = self._last.get(home, now), house.sun
        blinks: list[Device] = []
        for d in devices:
            old = (before or {}).get(d.id)
            if old is None or d.kind in ("sensor", "update", "button", "scene"):
                continue
            if old.state != d.state:
                self.store.add_change(home, d.id, d.changed if last.timestamp() - 60 < d.changed <= stamp else stamp, old.state, d.state)
            elif d.kind == "detector" and d.changed > old.changed + 0.001 and d.state in ("on", "off"):
                blinks.append(d)                            # it went on and off again between two looks
        if stamp - self._read_at.get(home, 0) >= float(self.config.get("record_seconds", 300)):
            self.store.add_readings(home, [(d.id, d.number) for d in devices if d.kind == "sensor" and d.number is not None], stamp)
            self._read_at[home] = stamp
        self._automations(home, devices, house, last, now, sun, blinks)
        self._seen[home], self._last[home] = {d.id: d for d in devices}, now
        if self.config.get("alerts", True):
            self._watch_dangers(home, devices, stamp)
            if last.date() != now.date() or last.hour != now.hour:
                self._hourly(home, devices, now)

    def _automations(self, home: str, devices: list[Device], house: House, last: datetime, now: datetime, sun: dict, blinks: list[Device]) -> None:
        """Run the automations whose moment has come.

        Args:
            home (str): The property.
            devices (list[Device]): Its devices.
            house (House): Its state.
            last (datetime): The previous look.
            now (datetime): This look.
            sun (dict): Sunrise and sunset.
            blinks (list[Device]): Detectors that changed and changed back since the previous look.
        """
        flipped = None
        if blinks:
            ids = {d.id for d in blinks}
            flipped = House([Device(**{**d.__dict__, "state": "off" if d.state == "on" else "on"}) if d.id in ids else d for d in devices], house.groups, sun, now, house.me, house.home_now)
        for a in self.store.automations(home):
            if not a["enabled"]:
                self._true.pop(a["id"], None)
                continue
            when = a["spec"]["when"]
            if "at" in when:
                # The hub gives the next sunset; just after it, that is tomorrow's, and yesterday's time is tried too.
                go = due(when, last, now, sun)
                if when["at"] in ("sunrise", "sunset") and a["last_run"] and now.timestamp() - a["last_run"] < 3600:
                    go = False                              # tomorrow's sunset less a day can fall a little after today's
            else:
                s, stamp = when["if"], now.timestamp()
                is_true = house.true(s)
                if is_true is None:                         # an unreachable sensor is no news
                    continue
                was = self._true.get(a["id"])
                if was is None:                             # first look: what is already true isn't an event
                    self._true[a["id"]] = (is_true, stamp, is_true and not s.get("hold"))
                    continue
                truth, since, ran = was
                if is_true and not truth:
                    truth, since, ran = True, stamp, False
                elif not is_true:
                    truth, ran = False, False
                blink = not is_true and not s.get("hold") and flipped is not None and bool(flipped.true(s))
                go = truth and not ran and stamp - since >= s.get("hold", 0) or blink
                self._true[a["id"]] = (truth, since, ran or go)
            if not go:
                continue
            # An unknown condition counts as not met: doing nothing is the safer mistake.
            unmet = [s for s in a["spec"]["only"] if not house.true(s)]
            if unmet:
                continue
            if len(self.store.runs(time.time() - 3600, 40, a["id"])) >= 30:
                self.store.set_automation(a["id"], enabled=False)
                self._alert(f"I paused home automation {a['id']} ({a['said']}) because it ran 30 times in an hour.", "high", "home_automation")
                continue
            self._run_actions(a, a["spec"]["then"], devices)
            if a["spec"].get("once"):
                self.store.set_automation(a["id"], enabled=False)

    def _alert(self, text: str, urgency: str, kind: str, key: str = "", every: float = 0.0) -> None:
        """Tell you something, not more often than allowed.

        Args:
            text (str): The message.
            urgency (str): ``normal``, ``high`` or ``urgent``.
            kind (str): What it is about.
            key (str): Messages with the same key are held back. Defaults to ``''``.
            every (float): Seconds between two of them. Defaults to ``0.0``.
        """
        now = self._clock().timestamp()
        if key and now - self._told.get(key, -1e12) < every:
            return
        if key:
            self._told[key] = now
        self.events.publish("alert.raised", {"text": text, "urgency": urgency, "kind": kind})

    def _watch_dangers(self, home: str, devices: list[Device], stamp: float) -> None:
        """Alert on leaks, smoke and gas, and on devices that stopped answering.

        Args:
            home (str): The property.
            devices (list[Device]): Its devices.
            stamp (float): The time now.
        """
        place = "" if len(self.hubs) == 1 else f" at {home}"
        names = {c: w for w, cs in _DANGER.items() for c in cs}
        for d in devices:
            key = f"danger:{home}:{d.id}"
            if d.kind == "detector" and d.cls in names:
                if d.state == "on":
                    word = {"leak": "Water leak", "smoke": "Smoke", "gas": "Carbon monoxide" if d.cls == "carbon_monoxide" else "Gas"}[names[d.cls]]
                    self._alert(f"{word} detected{place}: {d.name}{f' in the {d.room}' if d.room else ''}.", "urgent", "home_danger", key, 900)
                elif d.state == "off":
                    self._told.pop(key, None)
        gone = [d for d in devices if not d.online and d.changed and stamp - d.changed > float(self.config.get("offline_minutes", 60)) * 60 and d.kind not in ("update", "button", "scene", "tracker")]
        fresh = [d for d in gone if f"off:{home}:{d.id}" not in self._told]
        for d in devices:
            if d.online:
                self._told.pop(f"off:{home}:{d.id}", None)
        for d in fresh:
            self._told[f"off:{home}:{d.id}"] = stamp
        if fresh and home in self._seen:
            self._alert(f"{_list([d.name for d in fresh])} stopped answering{place}.", "normal", "home_connection")

    def _hourly(self, home: str, devices: list[Device], now: datetime) -> None:
        """Slower checks: use far above normal, a night-long water flow, devices needing care, and housekeeping.

        Args:
            home (str): The property.
            devices (list[Device]): Its devices.
            now (datetime): The time.
        """
        m, day = Meters(self.store, home, devices), now.date().isoformat()
        for what, word in (("electricity", "The house"), ("water", "Water: the house")):
            d = m.role(what)
            text = analytics.unusual(m, d, word, now) if d else None
            if text:
                self._alert(text, "normal", "home_usage", f"use:{home}:{what}:{day}", 86400)
        w = m.role("water")
        leak = analytics.night_flow(m, w, now) if w and now.hour == 6 else None
        if leak:
            self._alert(leak, "high", "home_danger", f"flow:{home}:{day}", 86400)
        if now.hour == 9:
            care = analytics.failing(self.store, home, devices, now)
            if care:
                self._alert("At home: " + " ".join(care[:5]), "normal", "home_care", f"care:{home}:{now.isocalendar()[1]}", 6 * 86400)
        if now.hour == 3:
            self.store.tidy(now.timestamp())

    # ------------------------------------------------------------------ energy and water
    def _span(self, text: str) -> tuple[float, float, str]:
        """A period in words as two times.

        Args:
            text (str): Such as "last week"; today when empty.

        Returns:
            tuple[float, float, str]: From, to, and how to name it.
        """
        t, now = (text or "today").lower(), self._clock()
        today = day_start(0, now)
        m = re.search(r"(\d+) days", t)
        if m:
            return day_start(min(int(m.group(1)), 730), now), now.timestamp(), f"in the last {m.group(1)} days"
        month = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        last_month = (month.replace(year=month.year - 1, month=12) if month.month == 1 else month.replace(month=month.month - 1)).timestamp()
        monday = day_start(now.weekday(), now)
        return {"yesterday": (day_start(1, now), today, "yesterday"), "this week": (monday, now.timestamp(), "this week"), "last week": (monday - 7 * 86400, monday, "last week"),
                "this month": (month.timestamp(), now.timestamp(), "this month"), "last month": (last_month, month.timestamp(), "last month"),
                "this year": (month.replace(month=1).timestamp(), now.timestamp(), "this year")}.get(t, (today, now.timestamp(), "today"))

    def _tariff(self) -> Any:
        """The price of electricity.

        Returns:
            Any: A price, or slabs; None when unknown.
        """
        return self.store.setting(self.home, "tariff") or self.config.get("tariff")

    def _money(self, kwh: float) -> str:
        """The cost of some electricity in words.

        Args:
            kwh (float): Units.

        Returns:
            str: Such as ``, about ₹120``; empty without a price.
        """
        c = analytics.cost(kwh, self._tariff())
        return "" if c is None else f", about {self.config.get('currency', '₹')}{c:,.0f}"

    @staticmethod
    def _no_meter(what: str) -> dict:
        """Say that nothing measures something.

        Args:
            what (str): What is missing.

        Returns:
            dict: The reply.
        """
        return _ok(f"Nothing at home tells me {what}. If a sensor does, say \"use [its name] as the {'water' if 'water' in what else 'tank' if 'tank' in what else 'electricity'} meter\".", status="no_meter")

    def _do_energy(self, req: Request) -> dict:
        """Answer about electricity.

        Args:
            req (Request): The request.

        Returns:
            dict: The answer.
        """
        a, act, home = req.args, req.action, self.home
        if act == "price":
            self.store.set_setting(home, "tariff", float(a["n"]))
            return _ok(f"I'll use {self.config.get('currency', '₹')}{float(a['n']):g} a unit. For slab rates, set aeolus.tariff in the config.")
        devices = self.devices()
        m = Meters(self.store, home, devices)
        if act == "meter":
            d = self._one([x for x in devices if x.kind == "sensor"], a["x"])
            role = {"power": "electricity"}.get(a["to"].lower(), a["to"].lower())
            self.store.set_setting(home, f"meter:{role}", d.id)
            return _ok(f"I'll read {role} from {d.name}. The history starts now.")
        since, until, words = self._span(a.get("span", ""))
        if act == "battery":
            d2 = m.role("battery")
            return _ok(f"{d2.name} is at {d2.number:.0f}%.", level=d2.number) if d2 and d2.number is not None else self._no_meter("how full a home battery is")
        if act == "solar":
            d2 = m.role("solar")
            if d2 is None:
                return self._no_meter("what solar panels make")
            made = m.used(d2, since, until)
            now_w = next((x for x in devices if x.cls == "power" and re.search(r"solar|\bpv\b", x.name, re.I) and x.number is not None), None)
            return _ok((f"Solar made {made:.1f} kWh {words}." if made is not None else f"I don't have enough solar readings {words} yet.") + (f" Right now it gives {now_w.number:.0f} {now_w.unit}." if now_w else ""), kwh=made)
        total = m.role("electricity")
        parts = [(n, r, v) for n, r, d in m.consumers() if (v := m.used(d, since, until)) is not None]
        if act == "top":
            if a.get("by", "").lower() == "room":
                rooms: dict[str, float] = defaultdict(float)
                for _, r, v in parts:
                    rooms[r or "no room"] += v
                parts = [(r, "", v) for r, v in rooms.items()]
            parts = sorted((p for p in parts if p[2] > 0), key=lambda p: -p[2])
            return _ok(f"Electricity {words}:\n" + "\n".join(f"- {n}: {v:.2f} kWh{self._money(v) if not isinstance(self._tariff(), list) else ''}" for n, _, v in parts[:10]) if parts else
                       "No device has measured electricity in that time. A smart plug with a meter does, or add a device with its watts.", by={n: v for n, _, v in parts})
        if act == "peak":
            if total is None:
                return self._no_meter("how much electricity the whole house uses")
            h = m.hourly(total, day_start(14, self._clock()))
            if len(h) < 12:
                return _ok("I need at least a day or two of readings to see your busiest hours.", status="too_early")
            top = sorted(h, key=lambda x: -h[x])[:3]
            low = min(h, key=lambda x: h[x])
            return _ok("You use the most electricity at " + _list([f"{x:02d}:00 ({h[x]:.2f} kWh)" for x in top]) + f" and the least at {low:02d}:00 ({h[low]:.2f} kWh), as an average of the last two weeks.", hours=h)
        if act == "used" and a.get("x"):
            name = strip_the(a["x"]).lower()
            rows = [(n, v) for n, _, v in parts if name in n.lower() or n.lower() in name]
            return _ok("\n".join(f"{n} used {v:.2f} kWh {words}{self._money(v) if not isinstance(self._tariff(), list) else ''}." for n, v in rows) or f"Nothing measures the electricity of {name}.")
        now = " Right now it draws {:.0f} W.".format(p.number * (1000 if p.unit.lower() == "kw" else 1)) if (p := next((d for d in devices if d.cls == "power" and d.number is not None and total
                                                                                                           and (d.id == total.id or re.search(r"total|main|house|home|grid", d.name, re.I))), None)) else ""
        used = m.used(total, since, until) if total else None
        guess = ""
        if used is None and parts:
            used, guess = sum(v for _, _, v in parts), " (only the devices that are measured)"
        if used is None:
            return self._no_meter("how much electricity the whole house uses") if not total else _ok(f"I don't have enough readings {words} yet." + now, status="too_early")
        if act == "cost" and not self._tariff():
            return _ok(f"You used {used:.1f} kWh {words}{guess}. Tell me the price for a cost: \"set the electricity price to 8 per unit\".", kwh=used)
        text = f"You used {used:.1f} kWh {words}{guess}{self._money(used)}.{now}"
        if act == "cost" and words == "this month":
            n = self._clock()
            share = (n.timestamp() - since) / 86400
            if share >= 3:
                import calendar
                text += f" At this rate the month comes to {used / share * calendar.monthrange(n.year, n.month)[1]:.0f} kWh{self._money(used / share * calendar.monthrange(n.year, n.month)[1])}."
        return _ok(text, kwh=used, cost=analytics.cost(used, self._tariff()))

    def _do_water(self, req: Request) -> dict:
        """Answer about water.

        Args:
            req (Request): The request.

        Returns:
            dict: The answer.
        """
        devices = self.devices()
        m = Meters(self.store, self.home, devices)
        if req.action == "tank":
            t = m.role("tank")
            if t is None or t.number is None:
                return self._no_meter("how full the tank is")
            rate = m.store.last_before(self.home, t.id, self._clock().timestamp() - 3600)
            trend = "" if not rate or abs(rate[1] - t.number) < 1 else " and filling" if t.number > rate[1] else " and going down"
            return _ok(f"{t.name} is at {t.number:.0f}{t.unit or '%'}{trend}.", level=t.number)
        if req.action == "leak":
            rows = [d for d in devices if d.kind == "detector" and d.cls == "moisture"]
            wet = [d.name for d in rows if d.state == "on"]
            w = m.role("water")
            flow = analytics.night_flow(m, w, self._clock()) if w else None
            if not rows and not w:
                return self._no_meter("whether water leaks")
            return _ok((f"Yes: {_list(wet)} is wet." if wet else f"No, {_list([d.name for d in rows])} {'is' if len(rows) == 1 else 'are'} dry." if rows else "No leak sensor is installed.") + (" " + flow if flow else ""), wet=wet)
        since, until, words = self._span(req.args.get("span", ""))
        w = m.role("water")
        if w is None:
            return self._no_meter("how much water you use")
        used = m.used(w, since, until)
        if used is None:
            return _ok(f"I don't have enough readings {words} yet.", status="too_early")
        length = until - since
        before = m.used(w, since - length, since)
        odd = analytics.unusual(m, w, "The house", self._clock()) if words == "today" else None
        return _ok(f"You used {used:.0f} litres of water {words}" + (f", against {before:.0f} in the same time before that" if before is not None else "") + "." + (" " + odd if odd else ""), litres=used)

    # ------------------------------------------------------------------ air, people, protection
    def _do_environment(self, req: Request) -> dict:
        """Read the indoor sensors.

        Args:
            req (Request): The request.

        Returns:
            dict: The readings.
        """
        devices = self.devices()
        house = House(devices, now=self._clock())
        where = strip_the(req.args.get("x", "")).lower()
        where = "" if where in ("home", "house", "the house", "indoors") else where
        if req.action == "one":
            what = req.args["what"].lower()
            rows = house.measuring(what, where)
            if not rows and what == "temperature":          # a thermostat knows it too
                rows = [Device(d.id, d.name, "sensor", str(d.attrs["current_temperature"]), "temperature", "°", d.room) for d in devices
                        if d.kind == "climate" and d.attrs.get("current_temperature") is not None and (not where or where in (d.room.lower(), d.floor.lower()) or where in d.name.lower())]
            if not rows:
                raise ValueError(f"No sensor {'in the ' + where if where else 'at home'} measures {what}")
            return _ok("\n".join(f"{d.name}: {d.number:g} {d.unit}{self._remark(d)}".replace(" °", "°") for d in rows), values={d.id: d.number for d in rows})
        cls = {c for m in MEASURES.values() for c in m} - {"power", "battery", "tank"}
        rows = [d for d in devices if d.kind == "sensor" and d.cls in cls and d.number is not None and (not where or where in (d.room.lower(), d.floor.lower()) or where in d.name.lower())]
        if not rows:
            raise ValueError(f"No air sensor covers {'the ' + where if where else 'the house'}")
        rows.sort(key=lambda d: (d.room, d.cls))
        return _ok("\n".join(f"- {(d.room.capitalize() + ': ') if d.room else ''}{d.name} {d.number:g} {d.unit}{self._remark(d)}".replace(" °", "°") for d in rows), values={d.id: d.number for d in rows})

    @staticmethod
    def _remark(d: Device) -> str:
        """A short remark on a reading outside the usual limits.

        Args:
            d (Device): The sensor.

        Returns:
            str: The remark, or empty.
        """
        hi, lo, text = LIMITS.get(d.cls, (None, None, ""))
        v = d.number
        if v is None or re.search(r"outside|outdoor|fridge|freezer|water", d.name, re.I) or d.cls == "temperature" and "F" in d.unit:
            return ""
        return f" ({text})" if hi is not None and v > hi or lo is not None and v < lo else ""

    def _do_presence(self, req: Request) -> dict:
        """Say who is home or whether a room is in use.

        Args:
            req (Request): The request.

        Returns:
            dict: The answer.
        """
        devices = self.devices()
        house = self._house(devices)
        x = strip_the(req.args.get("x", "")).lower()
        if req.action == "room":
            if x in ("occupied", "empty"):
                rooms = sorted({d.room.lower() for d in devices if d.kind == "detector" and d.cls in PRESENCE and d.room})
                hit = [r for r in rooms if house.occupied(r) == (x == "occupied")]
                return _ok(f"{_list([r.capitalize() for r in hit])} {'is' if len(hit) == 1 else 'are'} {x}." if hit else f"No room is {x}." if rooms else "No room has a motion or presence sensor.", rooms=hit)
            o = house.occupied("" if x in ("house", "home") else x)
            if o is None:
                raise ValueError(f"The {x} has no motion or presence sensor")
            return _ok(f"The {x} is {'occupied' if o else 'empty, as far as its sensor can tell'}.", occupied=o)
        p = house.people()
        if not p:
            return _ok("Nothing tells me who is home. In Home Assistant, add people and the phone app for each.", status="no_tracking")
        if req.action == "one":
            hit2 = [(n, v) for n, v in p.items() if x in n.split()]
            return _ok(f"{hit2[0][0].title()} is {'home' if hit2[0][1] else 'away'}.") if hit2 else _ok(f"I don't track anyone called {x.title()}.")
        here = [n.title() for n, v in p.items() if v]
        return _ok(f"{_list(here)} {'is' if len(here) == 1 else 'are'} home." if here else "Nobody is home.", home=here, away=[n.title() for n, v in p.items() if not v])

    def _do_security(self, req: Request) -> dict:
        """Report on locks, doors, alarms and cameras, or take a picture.

        Say, for example: "is my home secure".

        Args:
            req (Request): The request.

        Returns:
            dict: The report.
        """
        devices = self.devices()
        if req.action == "camera":
            x = strip_the(req.args.get("x", "")).lower()
            cams = [d for d in devices if d.kind == "camera"]
            hit = [d for d in cams if x in d.name.lower() or x == d.room.lower()] or (cams if len(cams) == 1 else [])
            if x == "door":
                hit = [d for d in cams if re.search(r"door|bell|entrance|porch", d.name, re.I)] or hit
            if len(hit) != 1:
                raise ValueError(f"Which camera: {_list([d.name for d in cams])}" if cams else "There is no camera at home")
            data = self.hubs[self.home].snapshot(hit[0].id)
            path = Path(self.config.get("data_dir", "data/aeolus")) / "snapshots" / f"{re.sub(r'[^a-z0-9]+', '-', hit[0].name.lower())}-{self._clock():%Y%m%d-%H%M%S}.{'png' if data[:4] == bytes([137, 80, 78, 71]) else 'jpg'}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return _ok(f"I saved a picture from {hit[0].name}: {path.resolve()}", path=str(path))
        locks = [d for d in devices if d.kind == "lock"]
        doors = [d for d in devices if d.kind == "detector" and d.cls in ("door", "window", "opening", "garage_door") or d.kind == "cover" and d.cls in ("garage", "gate", "door", "window")]
        alarms, cams = [d for d in devices if d.kind == "alarm"], [d for d in devices if d.kind == "camera"]
        danger = [d for d in devices if d.kind == "detector" and d.cls in {c for v in _DANGER.values() for c in v} and d.state == "on"]
        opened, unlocked = [d.name for d in doors if d.state in _ON], [d.name for d in locks if d.state in ("unlocked", "open", "jammed")]
        off = [d.name for d in locks + doors + alarms + cams if not d.online]
        if not (locks or doors or alarms or cams):
            return _ok("There are no locks, door sensors, alarms or cameras at home that I can see.", status="none")
        lines = [f"Danger: {_list([d.name for d in danger])}."] if danger else []
        if locks:
            lines.append(f"Unlocked: {_list(unlocked)}." if unlocked else "Every lock is locked.")
        if doors:
            lines.append(f"Open: {_list(opened)}." if opened else "Every door and window with a sensor is closed.")
        lines += [f"{d.name} is {self._state(d)}." for d in alarms]
        if cams:
            lines.append(f"{len([d for d in cams if d.online])} of {len(cams)} cameras are online.")
        if off:
            lines.append(f"Not answering: {_list(off)}.")
        fine = not (opened or unlocked or off or danger)
        return _ok(("Everything is locked and closed. " if fine else "") + " ".join(lines), secure=fine, open=opened, unlocked=unlocked)

    # ------------------------------------------------------------------ advice and health
    def _do_insights(self, req: Request) -> dict:
        """Suggest automations and savings, and point out unusual use and devices needing care.

        Args:
            req (Request): The request.

        Returns:
            dict: The findings.
        """
        devices, home, now, act = self.devices(), self.home, self._clock(), req.action
        m, parts = Meters(self.store, home, devices), []
        if act in ("suggest", "all"):
            have = [r["said"].lower() for r in self.store.automations(home)]
            verb = {"on": "turn on", "off": "turn off", "open": "open", "close": "close"}
            tips = [f"You {verb[h['do']]} {h['device']} around {h['at']} {h['days']} (seen {h['seen']} times in two weeks). Say \"{h['days']} at {h['at']}, {verb[h['do']]} the {h['device']}\"."
                    for h in analytics.habits(self.store, home, devices, now) if not any(h["device"].lower() in s for s in have)][:5]
            parts += tips or (["I see no habit regular enough to automate yet. I need about two weeks of use."] if act == "suggest" else [])
        if act in ("save", "all"):
            parts += self._saving(m, devices)
        if act in ("unusual", "all"):
            odd = [t for w, n in (("electricity", "The house"), ("water", "The house")) if (d := m.role(w)) and (t := analytics.unusual(m, d, n, now))]
            odd += [t for n, _, d in m.consumers() if not d.watts and (t := analytics.unusual(m, d, n, now))]
            w = m.role("water")
            flow = analytics.night_flow(m, w, now) if w else None
            parts += odd + ([flow] if flow else []) or (["Nothing unusual today, compared with earlier days."] if act == "unusual" else [])
        if act in ("care", "all"):
            parts += analytics.failing(self.store, home, devices, now) or (["No device needs attention."] if act == "care" else [])
        return _ok("\n".join(f"- {p}" for p in parts) if len(parts) > 1 else "".join(parts) or "I don't have enough history yet. Ask again in a week or two.", findings=parts)

    def _saving(self, m: Meters, devices: list[Device]) -> list[str]:
        """Ways to use less electricity, from what was measured.

        Args:
            m (Meters): The meters.
            devices (list[Device]): The devices to choose from.

        Returns:
            list[str]: The ideas.
        """
        out, now = [], self._clock()
        house = self._house(devices)
        on = [d for d in devices if d.kind in ("light", "switch", "fan", "climate", "media") and d.state in _ON and d.online]
        people = house.people()
        if people and not any(people.values()) and on:
            out.append(f"Nobody is home, and {_list([d.name for d in on])} {'is' if len(on) == 1 else 'are'} on.")
        empty = [d.name for d in on if d.room and house.occupied(d.room.lower()) is False]
        if empty and not out:
            out.append(f"{_list(empty)} {'is' if len(empty) == 1 else 'are'} on in an empty room.")
        since = day_start(14, now)
        use = sorted(((v, n) for n, _, d in m.consumers() if (v := m.used(d, since)) is not None), reverse=True)
        if use and use[0][0] > 1:
            out.append(f"{use[0][1]} used the most in the last two weeks: {use[0][0]:.1f} kWh{self._money(use[0][0]) if not isinstance(self._tariff(), list) else ''}.")
        for n, _, d in m.consumers():
            if d.watts:
                continue
            h = m.hourly(d, day_start(7, now))
            idle = [h[x] for x in (2, 3, 4) if x in h]
            if len(idle) == 3 and 0.004 < sum(idle) / 3 < 0.1:
                year = sum(idle) / 3 * 8760
                if year > 40:
                    out.append(f"{n} draws about {sum(idle) / 3 * 1000:.0f} W at night, {year:.0f} kWh a year. If that's standby, switch it off at the plug.")
        for d in on:
            t = d.attrs.get("temperature")
            if d.kind == "climate" and d.state == "cool" and isinstance(t, (int, float)) and t < 24 and "F" not in str(d.attrs.get("unit_of_measurement", "")):
                out.append(f"{d.name} is set to {t:g}°. 24° uses clearly less; India's Bureau of Energy Efficiency recommends it.")
        return out or ["I see nothing obvious to save from what is measured. Smart plugs with a meter would show more."]

    def _do_connection(self, req: Request) -> dict:
        """Check the hub and the devices' connections.

        Args:
            req (Request): The request.

        Returns:
            dict: The state.
        """
        hub = self.hubs[self.home]
        devices = self.devices()
        if req.action == "reconnect":
            d = self._one(devices, req.args["x"])
            hub.call("homeassistant.reload_config_entry", d.id)
            time.sleep(1.5)
            now = next((x for x in self.devices() if x.id == d.id), d)
            return _ok(f"I reloaded the connection of {d.name}. It is {self._state(now)}." + ("" if now.online else " Check its power and distance to the hub."), online=now.online)
        real = [d for d in devices if not d.id.startswith("own.") and d.kind not in ("update", "button", "scene")]
        gone = [d for d in real if not d.online]
        if req.action == "hub":
            return _ok(f"Yes, I reach {self.home} over {'the home network' if hub.via == 'local' else 'the internet, because the home address did not answer'}. {len(real) - len(gone)} of {len(real)} devices answer.", via=hub.via) \
                if self._connected(self.home) else self._unknown("")
        now = self._clock().timestamp()
        return _ok(f"{len(gone)} of {len(real)} devices don't answer:\n" + "\n".join(f"- {d.name}" + (f", for {(now - d.changed) / 3600:.0f} hours" if d.changed and now - d.changed > 3600 else "") for d in gone[:20])
                   if gone else f"All {len(real)} devices answer.", offline=[d.id for d in gone])

    # ------------------------------------------------------------------ properties and people
    def _do_properties(self, req: Request) -> dict:
        """Switch between homes, and manage who may control what.

        Args:
            req (Request): The request.

        Returns:
            dict: The reply.
        """
        a, x = req.args, strip_the(req.args.get("x", "")).lower()
        if req.action == "list":
            return _ok("\n".join(f"- {h}{' (in use)' if h == self.home else ''}{'' if self._connected(h) else ', not connected'}" for h in self.hubs) + "\nTo add one, put it under aeolus.homes in the config.", homes=list(self.hubs))
        limits = self._limited()
        if limits is not None and (req.action != "switch" or limits["homes"] and x not in limits["homes"]):
            return _ok("Only the owner can change that.", status="not_allowed")
        if req.action == "switch":
            self.store.set_setting("", "home", x)
            self._tell_router()
            return _ok(f"I'm looking after {x} now.")
        if req.action == "members":
            m = self.store.members()
            return _ok("You can control everything. " + (" ".join(f"{n.title()} can control {_list([_KIND_WORD.get(k, k) for k in v['kinds']])}{' at ' + _list(v['homes']) if v['homes'] else ''}{'' if v['chat'] else ' (no Telegram chat linked yet)'}." for n, v in m.items())
                                                         or "Nobody else has been given access."), members=list(m))
        if req.action == "disallow":
            return _ok(f"{x.title()} can no longer control the house." if self.store.drop_member(x) else f"{x.title()} had no access.")
        what, home = a["to"].lower(), strip_the(a.get("home", "")).lower()
        if home and home not in self.hubs:
            raise ValueError(f"There is no home called {home}")
        every = bool(re.search(r"\b(?:everything|home|house|all devices)\b", what))
        kinds = list(dict.fromkeys(k for p in re.split(r"\s*,\s*(?:and )?| and ", what) for k in commands.kinds_in(p))) if not every else [k for k in _KIND_WORD if k not in ("lock", "alarm", "camera")]
        if not kinds:
            raise ValueError("Say what they may control, such as \"let Riya control lights and fans\"")
        old = self.store.members().get(x, {})
        chat = a.get("chat") or old.get("chat", "")
        self.store.set_member(x, chat, kinds, [home] if home else old.get("homes", []))
        return _ok(f"{x.title()} can control {_list([_KIND_WORD.get(k, k) for k in kinds])}{f' at {home}' if home else ''}" + (", but not locks, alarms or cameras" if every else "") + "."
                   + ("" if chat else f" Hestia knows people by their Telegram chat, so link it: \"let {x.title()} control lights with telegram 123456789\"."), kinds=kinds)

    # ------------------------------------------------------------------ dashboard
    def dashboard_data(self) -> dict:
        """Everything the home page shows, for the web UI.

        Returns:
            dict: ``home``, ``rooms``, ``energy``, ``air``, ``security``, ``automations``, ``people`` and ``trend``;
                ``error`` when the house can't be reached.
        """
        try:
            devices = self.devices()
        except HomeError as exc:
            return {"home": self.home, "error": str(exc)}
        now, m = self._clock(), Meters(self.store, self.home, devices)
        rooms: dict[str, list[dict]] = defaultdict(list)
        for d in devices:
            if d.kind in ("light", "switch", "fan", "climate", "cover", "lock", "media", "humidifier", "water heater", "valve", "vacuum"):
                rooms[d.room or "No room"].append({"id": d.id, "name": d.name, "kind": d.kind, "state": self._state(d), "on": d.state in _ON, "online": d.online})
        total, trend = m.role("electricity"), []
        if total:
            for i in range(13, -1, -1):
                trend.append({"day": f"{datetime.fromtimestamp(day_start(i, now)):%d %b}", "kwh": round(m.used(total, day_start(i, now), day_start(i - 1, now) if i else now.timestamp()) or 0, 2)})
        cls = {"temperature", "humidity", "carbon_dioxide", "pm25", "pm10", "aqi", "volatile_organic_compounds", "sound_pressure", "illuminance"}
        return {"home": self.home, "homes": list(self.hubs), "rooms": dict(sorted(rooms.items())), "people": self._house(devices).people(),
                "energy": {"today": trend[-1]["kwh"] if trend else None, "cost": analytics.cost(trend[-1]["kwh"], self._tariff()) if trend else None, "currency": self.config.get("currency", "₹")}, "trend": trend,
                "air": [{"name": d.name, "room": d.room, "value": f"{d.number:g} {d.unit}", "remark": self._remark(d).strip(" ()")} for d in devices if d.cls in cls and d.number is not None],
                "security": self._do_security(Request("security", "report"))["response"], "offline": [d.name for d in devices if not d.online],
                "automations": [{"id": r["id"], "said": r["said"], "enabled": bool(r["enabled"])} for r in self.store.automations(self.home)]}

    def _do_dashboard(self, req: Request) -> dict:
        """Sum the house up, or show how something changed over time.

        Args:
            req (Request): The request.

        Returns:
            dict: The summary.
        """
        if req.action == "trend":
            return self._trend(req)
        d = self.dashboard_data()
        if "error" in d:
            return _ok(d["error"], status="unreachable")
        on = [x["name"] for r in d["rooms"].values() for x in r if x["on"] and x["kind"] in ("light", "switch", "fan", "climate", "media", "humidifier", "water heater")]
        lines = [f"{d['home'].capitalize()}: {sum(len(r) for r in d['rooms'].values())} devices in {len(d['rooms'])} rooms.", f"On: {_list(on, 10)}." if on else "Everything is off."]
        if d["people"]:
            lines.append(self._do_presence(Request("presence", "who"))["response"])
        lines.append(d["security"])
        if d["energy"]["today"] is not None:
            lines.append(f"Electricity today: {d['energy']['today']:.1f} kWh{self._money(d['energy']['today'])}.")
        bad = [f"{a['name']} {a['value']} ({a['remark']})" for a in d["air"] if a["remark"]]
        if bad:
            lines.append(f"Air: {_list(bad)}.")
        if d["offline"]:
            lines.append(f"Not answering: {_list(d['offline'])}.")
        active = sum(a["enabled"] for a in d["automations"])
        lines.append(f"{active} automation{'' if active == 1 else 's'} active. The web page /home shows this with controls.")
        return _ok("\n".join(lines), **d)

    def _trend(self, req: Request) -> dict:
        """How one sensor changed over days.

        Args:
            req (Request): The request.

        Returns:
            dict: One line per day.
        """
        devices = self.devices()
        x = strip_the(req.args["x"]).lower()
        s = parse_statement(f"{x} is above 0")
        rows = House(devices).measuring(s["what"], s["where"]) if s and s["is"] == "number" else []
        rows = rows or [d for d in find(devices, x) if d.kind == "sensor"] or [d for d in devices if d.kind == "sensor" and x in d.name.lower()]
        if not rows:
            raise ValueError(f"No sensor measures \"{x}\"")
        d, now = rows[0], self._clock()
        since = self._span(req.args.get("span") or "the last 7 days")[0]
        points = self.store.readings(self.home, d.id, since)
        if len(points) < 2 and self._connected(self.home) and not d.id.startswith("own."):       # the hub remembers about ten days itself
            for t, v in self.hubs[self.home].history(d.id, since):
                try:
                    points.append((t, float(v)))
                except ValueError:
                    continue
        by: dict[str, list[float]] = defaultdict(list)
        for t, v in points:
            by[datetime.fromtimestamp(t).strftime("%d %b")].append(v)
        if not by:
            return _ok(f"I have no readings of {d.name} for that time yet.", status="too_early")
        return _ok(f"{d.name}, now {self._state(d)}:\n" + "\n".join(f"- {day}: {min(v):g} to {max(v):g}, average {sum(v) / len(v):.1f} {d.unit}" for day, v in by.items()),
                   points=[(round(t), v) for t, v in points][-500:], at=now.timestamp())
