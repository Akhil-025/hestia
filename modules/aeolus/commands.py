"""
modules/aeolus/commands.py

Turns a sentence into something to do in the house, finds the devices it means, and builds the Home Assistant calls.

``parse_command`` looks only at the words, so the router can use it without contacting the house. ``find`` matches the
words to real devices: a name you gave, a group, a room or floor with a kind of device, or everything of a kind.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Optional

from modules.aeolus.bridge import Device

# Words for things in a house -> the kinds of device they can be.
THINGS: dict[str, tuple[str, ...]] = {
    r"lights?|lamps?|bulbs?|lighting|tube ?lights?|led strips?": ("light",),
    r"fans?": ("fan",),
    r"acs?|a/cs?|air ?con(?:ditioner|ditioning)?s?|thermostats?|heat ?pumps?|heating|climate": ("climate",),
    r"heaters?|radiators?": ("climate", "switch", "water heater"),
    r"geysers?|water heaters?|boilers?": ("water heater", "switch"),
    r"curtains?|blinds?|shades?|shutters?|covers?|awnings?|garage(?: door)?s?|gates?|windows?|pergola": ("cover",),
    r"locks?|doors?": ("lock", "cover"),
    r"valves?|sprinklers?|irrigation": ("valve", "switch"),
    r"humidifiers?|dehumidifiers?": ("humidifier",),
    r"alarms?|alarm system|security system": ("alarm",),
    r"sirens?": ("siren",),
    r"tvs?|televisions?|speakers?|soundbars?": ("media", "switch"),
    r"vacuums?|robot vacuums?|robot cleaners?": ("vacuum",),
    r"lawn ?mowers?": ("mower",),
    r"cameras?|doorbells?": ("camera", "switch"),
    r"plugs?|sockets?|outlets?|switches|pumps?|motors?|purifiers?|air purifiers?|ventilation|exhausts?|exhaust fans?|washing machines?|washers?|dryers?|dishwashers?|"
    r"fridges?|refrigerators?|freezers?|ovens?|microwaves?|kettles?|coffee machines?|coffee makers?|chimneys?|coolers?|air coolers?|appliances?|inverters?|chargers?": ("switch", "fan", "media", "climate"),
}
_ANY = "|".join(THINGS)
_THING = re.compile(rf"\b(?:{_ANY})\b", re.I)
_ROOMISH = re.compile(r"\b(?:\w*room|kitchen|hall(?:way)?|study|office|porch|balcony|terrace|garage|garden|house|home|nursery|den|lounge|loft|attic|basement|floor|upstairs|downstairs)\b", re.I)
_NOT_HOME = re.compile(r"^(?:an? |windows \w)|[=(){}\\]|\bscreen\b|\b(?:budget|goal|remind\w*|timer|target|alert|volume|meeting|event|project|music|song|tab|page|file)\b", re.I)
_EVERYTHING = re.compile(r"^(?:everything|all devices|all the devices)(?: (?:in|on) (?:the )?(?P<where>.+))?$", re.I)
ON_OFF = ("light", "switch", "fan", "climate", "media", "humidifier", "siren", "water heater", "valve")
COLOURS = {
    "red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255), "yellow": (255, 220, 0), "orange": (255, 120, 0), "purple": (140, 0, 255),
    "pink": (255, 90, 170), "cyan": (0, 255, 255), "magenta": (255, 0, 255), "violet": (120, 0, 255), "turquoise": (0, 220, 200), "gold": (255, 190, 40),
}
WHITES = {"warm white": 2700, "warm": 2700, "candle light": 2000, "soft white": 3000, "neutral white": 4000, "white": 4000, "cool white": 5000, "cool": 5500, "daylight": 6000}
_MODES = {"cool": "cool", "cooling": "cool", "heat": "heat", "heating": "heat", "auto": "auto", "dry": "dry", "fan only": "fan_only", "fan": "fan_only", "heat cool": "heat_cool"}
_T = r"(?P<target>.+?)"
_COLOUR = "|".join(sorted([*COLOURS, *WHITES], key=len, reverse=True))
_FORMS: tuple[tuple["re.Pattern[str]", str], ...] = tuple((re.compile(rf"^(?:{p})$", re.I), v) for p, v in (
    (rf"(?:turn|switch|put) (?P<do>on|off) {_T}", "power"),
    (rf"(?:turn|switch|put) {_T} (?P<do>on|off)", "power"),
    (rf"(?P<do>start|stop) {_T}", "power"),
    (rf"(?:set|change|turn) (?:the )?brightness (?:of|in|for|on) {_T} to (?P<n>\d{{1,3}}) ?(?:%|percent)?", "brightness"),
    (rf"(?:set|dim|brighten|turn) {_T} (?:to |at )(?P<n>\d{{1,3}}) ?(?:%|percent)(?: brightness)?", "level"),
    (rf"(?P<step>dim|brighten) {_T}", "step"),
    (rf"make {_T} (?P<step>brighter|dimmer|darker)", "step"),
    (rf"(?:set|turn|change|make) {_T} (?:to )?(?P<k>\d{{4}}) ?k(?:elvin)?", "kelvin"),
    (rf"(?:set|turn|change|make) {_T} (?:to |into )?(?P<colour>{_COLOUR})", "colour"),
    (rf"(?:set|change|turn) (?:the )?temperature (?:of|in|for|on) {_T} to (?P<n>\d{{1,2}}(?:\.\d)?) ?(?:°|degrees?|deg)? ?c?", "temperature"),
    (rf"(?:set|change|turn) {_T} to (?P<n>\d{{1,2}}(?:\.\d)?) ?(?:°|degrees?|deg)? ?c?", "temperature"),
    (rf"(?:set|change) (?:the )?humidity (?:of|in|for|on) {_T} to (?P<n>\d{{1,3}}) ?(?:%|percent)?", "humidity"),
    (rf"(?:set|switch|change|put) {_T} (?:to |on |in )(?P<mode>cool|cooling|heat|heating|auto|dry|fan only|fan)(?: mode)?", "mode"),
    (rf"(?P<do>open|close|shut) {_T}(?: (?P<n>\d{{1,3}}) ?(?:%|percent))?", "cover"),
    (rf"(?P<do>lock|unlock) {_T}", "lock"),
    (r"(?P<do>arm|disarm) (?P<target>(?:the |my )?(?:home |house )?(?:alarm(?: system)?|security system|house))(?: (?:in |to |for |as )?(?P<how>home|away|night)(?: mode)?)?", "alarm"),
    (rf"(?:send )?{_T} (?:back )?to (?:its |the )?dock|dock {_T.replace('target', 'target2')}", "dock"),
    (rf"(?:activate|start|set) (?:the )?scene {_T}|(?:activate|set) (?:the )?(?P<target2>.+?) scene", "scene"),
    (rf"press (?:the )?{_T} button", "press"),
))
_TAIL = re.compile(r"\s+(?:please|now|right now)$", re.I)
_LEAD = re.compile(r"^\s*(?:hey\s+)?(?:hestia[,\s]+|aeolus[,:\s]+)?(?:please\s+|can you\s+|could you\s+|would you\s+|i want (?:you )?to\s+)*", re.I)
_DELAY = re.compile(r"^(?P<rest>.+?),? (?P<how>in|after|for) (?P<n>\d{1,3}|an?|half an) ?(?P<u>seconds?|secs?|minutes?|mins?|hours?|hrs?)$", re.I)


def names(words: Iterable[str]) -> None:
    """Tell the router the names of real devices, rooms and groups, so "turn on Aladdin" is understood.

    Args:
        words (Iterable[str]): The names.
    """
    global KNOWN
    KNOWN = frozenset(w.lower().strip() for w in words if len(w.strip()) > 2)


KNOWN: frozenset[str] = frozenset()


def seconds(n: str, unit: str) -> int:
    """A spoken duration in seconds.

    Args:
        n (str): The number, "a", "an" or "half an".
        unit (str): The unit of time.

    Returns:
        int: A spoken duration in seconds.
    """
    v = 0.5 if n.lower().startswith("half") else 1.0 if n.lower() in ("a", "an") else float(n)
    return int(v * (1 if unit.lower().startswith("s") else 60 if unit.lower().startswith("m") else 3600))


def strip_the(text: str) -> str:
    """Drop articles and politeness around a name.

    Args:
        text (str): The words.

    Returns:
        str: The name.
    """
    return re.sub(r"^(?:all (?:of )?)?(?:the|my|our) ", "", _TAIL.sub("", " ".join(text.split()).strip(" .,!?'\"")), flags=re.I).strip()


def is_home_thing(text: str) -> bool:
    """Whether some words name something in a house.

    Args:
        text (str): The words.

    Returns:
        bool: True for a kind of device or a name Aeolus knows.
    """
    t = strip_the(text).lower()
    return bool(_THING.search(t) or _EVERYTHING.match(t) or t in KNOWN or t.startswith(tuple(f"{k} " for k in ("group", "device"))))


def parse_command(text: str) -> Optional[dict]:
    """Read one command.

    Args:
        text (str): Such as "turn off the bedroom lights".

    Returns:
        Optional[dict]: ``verb``, ``target``, its values, and ``delay`` or ``hold`` in seconds; None when it isn't about
            the house.
    """
    if re.search(r"\b(?:not|never|don['’]t|except|without)\b", text or "", re.I):
        return None
    body = _TAIL.sub("", _LEAD.sub("", text or "", count=1).strip().rstrip("?.!").strip())
    extra: dict[str, Any] = {}
    m = _DELAY.match(body)
    if m and not re.search(r"\bto$", m.group("rest")):
        extra["hold" if m.group("how").lower() == "for" else "delay"] = seconds(m.group("n"), m.group("u"))
        body = m.group("rest")
    for rx, verb in _FORMS:
        m = rx.match(body)
        if not m:
            continue
        g = {k: v for k, v in m.groupdict().items() if v is not None}
        target = strip_the(g.pop("target", "") or g.pop("target2", ""))
        g.pop("target2", None)
        placed = verb in ("temperature", "brightness", "humidity") and bool(_ROOMISH.search(target)) and bool(re.search(r"\b(?:temperature|brightness|humidity) (?:of|in|for|on)\b", body, re.I))
        if verb == "cover" and re.search(r"\bon (?:the |my )?(?:\w+ )*(?:tv|television|bravia)$", target, re.I):
            continue                                        # "open netflix on the tv" opens an app, not a curtain
        if not target or verb not in ("scene", "press", "alarm") and not placed and not is_home_thing(target):
            continue
        if target.lower() not in KNOWN and (_NOT_HOME.search(target) or verb == "power" and re.fullmatch(r"alarms?", target, re.I)):
            continue
        # Text after a comma or another verb means this is more than one command.
        if re.search(r"[,;]| (?:and|then) (?:turn|switch|set|open|close|lock|unlock|start|stop|dim|arm)\b", target, re.I):
            return None
        joined = re.split(r"\s*,\s*(?:and )?| and ", target, flags=re.I)
        if len(joined) > 1 and target.lower() not in KNOWN and not all(is_home_thing(p) or _ROOMISH.search(p) for p in joined):
            return None
        if verb == "power" and g["do"].lower() in ("start", "stop"):
            if not re.search(r"\b(?:pumps?|motors?|vacuum|robot|cleaner|mower|washing machine|dishwasher|dryer|irrigation|sprinklers?|fans?|purifier|ventilation|exhaust)\b", target, re.I):
                continue
            g["do"] = "on" if g["do"].lower() == "start" else "off"
        if verb == "temperature" and not 5 <= float(g["n"]) <= 80:
            continue
        if verb == "level" and re.search(r"\bhumidifier|humidity", target, re.I):
            verb = "humidity"
        return {"verb": verb, "target": target, **{k: v.lower() for k, v in g.items()}, **extra}
    return None


def split_commands(text: str) -> list[dict]:
    """Read several commands joined by "and", "then" or commas. "Turn off the fan and the lights" shares its verb.

    Args:
        text (str): The commands.

    Returns:
        list[dict]: The commands; empty unless every part is one.
    """
    if re.search(r"\b(?:not|never|don['’]t|except|without)\b", text or "", re.I):
        return []
    one = parse_command(text)
    if one:
        return [one]
    out: list[dict] = []
    for part in re.split(r"\s*(?:;|,?\s+(?:and\s+)?then\s+|,\s*(?:and\s+)?|\s+and\s+(?:also\s+)?)\s*", _LEAD.sub("", text or "", count=1), flags=re.I):
        if not part.strip():
            continue
        c = parse_command(part)
        if c is None and out and is_home_thing(part) and not re.match(r"(?:turn|switch|set|open|close|lock|unlock|when|if)\b", part, re.I):
            c = {**{k: v for k, v in out[-1].items() if k not in ("delay", "hold")}, "target": strip_the(part)}
        if c is None:
            return []
        out.append(c)
    return out


# ------------------------------------------------------------------ finding the devices
def kinds_in(text: str) -> tuple[str, ...]:
    """The kinds of device some words mean.

    Args:
        text (str): The words.

    Returns:
        tuple[str, ...]: The kinds; empty when no kind is named.
    """
    for words, kinds in THINGS.items():
        if re.search(rf"\b(?:{words})\b", text, re.I):
            return kinds
    return ()


def _same(a: str, b: str) -> bool:
    """Whether two names are the same, ignoring case, plural and punctuation.

    Args:
        a (str): One name.
        b (str): The other.

    Returns:
        bool: True if so.
    """
    def norm(s: str) -> str:
        """Put a name in a comparable form.

        Args:
            s (str): The name.

        Returns:
            str: The form.
        """
        return " ".join(w[:-1] if w.endswith("s") and len(w) > 3 else w for w in re.sub(r"[^\w ]", " ", s.lower().replace("_", " ")).split())
    return norm(a) == norm(b)


def find(devices: list[Device], target: str, groups: Optional[dict[str, list[str]]] = None, only: tuple[str, ...] = ()) -> list[Device]:
    """The devices some words mean.

    Args:
        devices (list[Device]): Every device in the property.
        target (str): The words.
        groups (Optional[dict[str, list[str]]]): Your groups. Optional.
        only (tuple[str, ...]): Kinds the command makes sense for. Defaults to ``()``.

    Returns:
        list[Device]: The devices; empty when nothing fits.
    """
    t = re.sub(r"^device ", "", strip_the(target), flags=re.I)
    pool = [d for d in devices if not only or d.kind in only]
    exact = [d for d in pool if d.id == t.lower() or _same(d.name, t)]
    if exact:
        return exact
    bare = re.sub(r"^group |\bgroup$", "", t, flags=re.I).strip()
    for name, members in (groups or {}).items():
        if _same(name, bare):
            return [d for d in pool if d.id in members or f"room:{d.room.lower()}" in members]
    if re.search(r",| and ", t):
        both = [d for p in re.split(r"\s*,\s*(?:and )?| and ", t) for d in find(devices, p, groups, only)]
        return list({d.id: d for d in both}.values())
    m = _EVERYTHING.match(t)
    where = (m.group("where") or "").strip() if m else ""
    if m and not where:
        return [d for d in pool if d.kind in ("light", "switch", "fan", "climate", "media")]
    kinds = kinds_in(t)
    low = f" {t.lower()} "
    places = {p for d in devices for p in (d.room.lower(), d.floor.lower()) if p}
    named = [p for p in sorted(places, key=len, reverse=True) if f" {p} " in low]
    if m and where:
        named = named or [where.lower()]
        return [d for d in pool if named[0] in (d.room.lower(), d.floor.lower()) and d.kind in ON_OFF]
    if named:
        in_place = [d for d in pool if named[0] in (d.room.lower(), d.floor.lower())]
        fit = [d for d in in_place if d.kind in kinds] if kinds else in_place
        # A smart plug called "Geyser" is a switch; the word in its name decides.
        return _narrow(fit, t, named[0]) or [d for d in in_place if _shares(d.name, t, named[0])]
    if kinds:
        words = [w for w in re.findall(r"\w+", re.sub(rf"\b(?:{_ANY})\b", " ", t, flags=re.I).lower()) if w not in ("the", "in", "of", "all", "on", "my")]
        fit = [d for d in pool if d.kind in kinds]
        if not words:
            return _narrow(fit, t, "")
        hit = [d for d in fit if all(re.search(rf"\b{re.escape(w)}", d.name.lower()) for w in words)]
        if hit:
            return hit
    hit = [d for d in pool if t.lower() in d.name.lower()]
    return hit if hit and len(t) > 2 else []


def _shares(name: str, text: str, place: str) -> bool:
    """Whether a device's name has the thing word of a request in it.

    Args:
        name (str): The device's name.
        text (str): The request's words.
        place (str): The room in them, which doesn't count.

    Returns:
        bool: True if so.
    """
    words = {w.rstrip("s") for w in re.findall(r"\w{2,}", text.lower())} - {w.rstrip("s") for w in place.split()} - {"the", "in", "of", "on"}
    return any(re.search(rf"\b{re.escape(w)}", name.lower()) for w in words)


def _narrow(fit: list[Device], text: str, place: str) -> list[Device]:
    """For loose words such as "geyser" or "pump", keep the devices whose name has the word.

    Args:
        fit (list[Device]): Devices of a possible kind.
        text (str): The request's words.
        place (str): The room in them.

    Returns:
        list[Device]: The devices.
    """
    kinds = kinds_in(text)
    if kinds == ("cover",):                                 # a garage door isn't a curtain, although the hub calls both covers
        m = re.search(r"\b(garage|gate|window|curtain|blind|shade|shutter|awning|pergola)", text, re.I)
        word = m.group(1).lower() if m else ""
        named = [d for d in fit if word and (word in d.name.lower() or word == d.cls)]
        soft = [d for d in fit if d.cls not in ("garage", "gate", "door", "window") and not re.search(r"garage|gate|door|window|roof", d.name, re.I)]
        return named or (soft if word in ("curtain", "blind", "shade", "shutter") else fit if not word or place else [])
    if len(kinds) <= 1:
        return fit
    named = [d for d in fit if _shares(d.name, text, place)]
    return named or [d for d in fit if d.kind == kinds[0] and kinds[0] != "switch"]


# ------------------------------------------------------------------ what to send
_FITS = {"power": (*ON_OFF, "vacuum", "mower", "camera"), "brightness": ("light",), "level": ("light", "fan", "cover"), "step": ("light",), "kelvin": ("light",), "colour": ("light",),
         "temperature": ("climate", "water heater"), "humidity": ("humidifier", "climate"), "mode": ("climate",), "cover": ("cover", "valve", "lock"), "lock": ("lock",),
         "alarm": ("alarm",), "dock": ("vacuum", "mower"), "scene": ("scene",), "press": ("button",)}


def fits(command: dict) -> tuple[str, ...]:
    """The kinds of device a command makes sense for.

    Args:
        command (dict): The command to check.

    Returns:
        tuple[str, ...]: The kinds.
    """
    return _FITS[command["verb"]]


def sensitive(command: dict, d: Device) -> bool:
    """Whether a command lets someone into the house or turns protection off, so it always needs a yes.

    Args:
        command (dict): The command to check.
        d (Device): The device.

    Returns:
        bool: True if so.
    """
    v, do = command["verb"], command.get("do", "")
    if d.kind == "lock":
        return do in ("unlock", "open", "off")
    if d.kind == "alarm":
        return do == "disarm"
    if d.kind == "cover":
        door = d.cls in ("garage", "gate", "door") or bool(re.search(r"\b(?:garage|gate|door)\b", d.name, re.I))
        return door and (do == "open" or v == "level" and int(command.get("n", 0)) > 0)
    return d.kind in ("siren", "camera") and do == "off"


def calls(command: dict, d: Device) -> list[tuple[str, dict]]:
    """The Home Assistant calls for one device.

    Args:
        command (dict): The command to check.
        d (Device): The device.

    Returns:
        list[tuple[str, dict]]: Service and values.

    Raises:
        ValueError: If the device can't do that. The message is shown to the user.
    """
    v, dom, do = command["verb"], d.id.split(".")[0], command.get("do", "")
    n = float(command["n"]) if "n" in command else 0.0
    if v == "power":
        if dom == "vacuum":
            return [("vacuum.start" if do == "on" else "vacuum.stop", {})]
        if dom == "lawn_mower":
            return [("lawn_mower.start_mowing" if do == "on" else "lawn_mower.pause", {})]
        if dom == "valve":
            return [("valve.open_valve" if do == "on" else "valve.close_valve", {})]
        return [(f"{dom}.turn_{do}", {})]
    if v in ("brightness", "level") and dom == "light":
        return [("light.turn_on", {"brightness_pct": min(int(n), 100)}) if n else ("light.turn_off", {})]
    if v == "level":
        return [("fan.set_percentage", {"percentage": min(int(n), 100)})] if dom == "fan" else [("cover.set_cover_position", {"position": min(int(n), 100)})]
    if v == "step":
        return [("light.turn_on", {"brightness_step_pct": 25 if command["step"] in ("brighten", "brighter") else -25})]
    if v in ("kelvin", "colour"):
        modes = d.attrs.get("supported_color_modes") or []
        k = int(command["k"]) if v == "kelvin" else WHITES.get(command["colour"])
        if k:
            if "color_temp" not in modes and not any(m.startswith("rgb") and "w" in m for m in modes):
                raise ValueError(f"{d.name} can't change its white")
            return [("light.turn_on", {"color_temp_kelvin": k})]
        if not any(m in ("hs", "rgb", "xy", "rgbw", "rgbww") for m in modes):
            raise ValueError(f"{d.name} can't change colour")
        return [("light.turn_on", {"rgb_color": list(COLOURS[command["colour"]])})]
    if v == "temperature":
        lo, hi = d.attrs.get("min_temp"), d.attrs.get("max_temp")
        if lo is not None and hi is not None and not float(lo) <= n <= float(hi):
            raise ValueError(f"{d.name} goes from {lo:g} to {hi:g} degrees")
        if d.attrs.get("temperature") is None and d.attrs.get("target_temp_low") is not None:
            return [(f"{dom}.set_temperature", {"target_temp_low": n - 1, "target_temp_high": n + 1})]
        return [(f"{dom}.set_temperature", {"temperature": n})]
    if v == "humidity":
        return [(f"{dom}.set_humidity", {"humidity": min(int(n), 100)})]
    if v == "mode":
        mode, can = _MODES[command["mode"]], d.attrs.get("hvac_modes") or []
        if can and mode not in can:
            raise ValueError(f"{d.name} has no {command['mode']} mode, only {', '.join(m for m in can)}")
        return [("climate.set_hvac_mode", {"hvac_mode": mode})]
    if v == "cover":
        if dom == "lock":
            return [("lock.unlock" if do == "open" else "lock.lock", {})]
        if "n" in command:
            pos = min(int(n), 100)
            return [(f"{dom}.set_{dom}_position", {"position": pos if do == "open" else 100 - pos})]
        return [(f"{dom}.{'open' if do == 'open' else 'close'}_{dom}", {})]
    if v == "lock":
        return [(f"lock.{do}", {})]
    if v == "alarm":
        if d.attrs.get("code_format") and (do == "disarm" or d.attrs.get("code_arm_required")):
            raise ValueError(f"{d.name} wants its code, and codes don't belong in a chat. Use its keypad or the Home Assistant app")
        return [("alarm_control_panel.alarm_disarm", {}) if do == "disarm" else (f"alarm_control_panel.alarm_arm_{command.get('how', 'away')}", {})]
    if v == "dock":
        return [("vacuum.return_to_base" if dom == "vacuum" else "lawn_mower.dock", {})]
    return [("scene.turn_on", {}) if v == "scene" else ("button.press", {})]


def wanted(command: dict, d: Device) -> tuple[str, ...]:
    """The states that show a command worked; empty when the state can't tell.

    Args:
        command (dict): The command to check.
        d (Device): The device.

    Returns:
        tuple[str, ...]: The states.
    """
    v, do = command["verb"], command.get("do", "")
    if v == "power" and d.kind in ("light", "switch", "fan", "humidifier", "siren"):
        return (do,)
    if v == "power" and do == "off" and d.kind in ("climate", "media"):
        return ("off", "standby")
    if v == "lock" or d.kind == "lock":
        return ("locked", "locking") if do in ("lock", "close", "shut") else ("unlocked", "unlocking", "open")
    if v == "cover" and "n" not in command:
        return ("open", "opening") if do == "open" else ("closed", "closing")
    return ()


def describe(command: dict, name: str) -> str:
    """A command in words, for confirmations and lists.

    Args:
        command (dict): The command to check.
        name (str): The device or target.

    Returns:
        str: Such as ``turn off the bedroom lights``.
    """
    v, do = command["verb"], command.get("do", "")
    s = {"power": f"turn {do} {name}", "brightness": f"set {name} to {command.get('n')}%", "level": f"set {name} to {command.get('n')}%", "step": f"make {name} {command.get('step')}",
         "kelvin": f"set {name} to {command.get('k')} K", "colour": f"set {name} to {command.get('colour')}", "temperature": f"set {name} to {command.get('n')} degrees",
         "humidity": f"set {name} to {command.get('n')}% humidity", "mode": f"set {name} to {command.get('mode')}", "cover": f"{do} {name}" + (f" {command['n']}%" if "n" in command else ""),
         "lock": f"{do} {name}", "alarm": f"{do} {name}" + (f" ({command['how']})" if "how" in command else ""), "dock": f"send {name} to its dock",
         "scene": f"activate the scene {name}", "press": f"press {name}"}[v]
    return s.replace("make " + name + " dim", f"dim {name}") if v == "step" and command.get("step") == "dim" else s
