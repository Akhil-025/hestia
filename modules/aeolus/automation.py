"""
modules/aeolus/automation.py

Automations for the house: reading them from a sentence, and deciding when they run.

A trigger is a time, sunrise or sunset, or a statement about the house that becomes true ("the hall motion sensor
detects motion", "co2 in the study goes above 1000", "everyone leaves"). Statements are also used as conditions. Only the
change from false to true starts an automation, so it runs once and not on every look.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

from modules.aeolus.bridge import Device
from modules.aeolus.commands import _LEAD, find, seconds, split_commands, strip_the

DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
MEASURES = {"temperature": ("temperature",), "humidity": ("humidity",), "co2": ("carbon_dioxide",), "carbon dioxide": ("carbon_dioxide",), "carbon monoxide": ("carbon_monoxide",),
            "pm2.5": ("pm25",), "pm 2.5": ("pm25",), "pm25": ("pm25",), "pm10": ("pm10",), "voc": ("volatile_organic_compounds", "volatile_organic_compounds_parts"),
            "air quality": ("aqi",), "aqi": ("aqi",), "noise": ("sound_pressure",), "noise level": ("sound_pressure",), "light level": ("illuminance",), "brightness": ("illuminance",),
            "power": ("power",), "power usage": ("power",), "battery": ("battery",), "tank level": ("tank",), "water level": ("tank",), "tank": ("tank",)}
_M = "|".join(sorted((re.escape(m) for m in MEASURES), key=len, reverse=True))
_CLOCK = r"(?P<h>\d{1,2})(?::(?P<mi>\d{2}))?\s*(?P<ap>am|pm)?"
_SUN = r"(?:(?P<sn>\d{1,3}) (?P<su>minutes?|hours?) (?P<sw>before|after) )?(?P<sun>sunrise|sunset)"
_DAYS = rf"(?P<days>every ?day|daily|every night|every morning|every evening|(?:on )?weekdays|(?:on )?weekends|(?:every|on) (?:{'|'.join(DAYS)})s?(?:(?:,| and|, and) (?:{'|'.join(DAYS)})s?)*)"


def clock(h: str, mi: Optional[str], ap: Optional[str]) -> Optional[str]:
    """A spoken time as ``HH:MM``.

    Args:
        h (str): Hour.
        mi (Optional[str]): Minutes. Optional.
        ap (Optional[str]): "am" or "pm". Optional.

    Returns:
        Optional[str]: The time, or None if there is no such time.
    """
    hour = int(h)
    if ap:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if ap.lower() == "pm" else 0)
    return f"{hour:02d}:{int(mi or 0):02d}" if hour < 24 and int(mi or 0) < 60 else None


def days_in(text: str) -> list[int]:
    """The weekdays some words mean.

    Args:
        text (str): Such as "on weekdays".

    Returns:
        list[int]: 0 for Monday to 6 for Sunday.
    """
    t = text.lower()
    if "weekday" in t:
        return [0, 1, 2, 3, 4]
    if "weekend" in t:
        return [5, 6]
    return [i for i, d in enumerate(DAYS) if d in t] or list(range(7))


# ------------------------------------------------------------------ statements about the house
def parse_statement(text: str) -> Optional[dict]:
    """Read a statement that is true or false about the house.

    Args:
        text (str): Such as "bedroom temperature goes above 28".

    Returns:
        Optional[dict]: The statement; ``hold`` is how long it must stay true, in seconds.
    """
    t = " ".join((text or "").strip().rstrip(".,").split())
    hold = 0
    m = re.match(r"^(.*?) for (?:more than |over |at least )?(\d{1,3}|an?|half an) ?(seconds?|minutes?|mins?|hours?)$", t, re.I)
    if m:
        t, hold = m.group(1), seconds(m.group(2), m.group(3))
    m = re.match(rf"^(?:it(?:'s| is) )?after {_CLOCK}$", t, re.I)
    if m and clock(m["h"], m["mi"], m["ap"]):
        return {"is": "time", "from": clock(m["h"], m["mi"], m["ap"]), "to": "23:59"}
    m = re.match(rf"^(?:it(?:'s| is) )?before {_CLOCK}$", t, re.I)
    if m and clock(m["h"], m["mi"], m["ap"]):
        return {"is": "time", "from": "00:00", "to": clock(m["h"], m["mi"], m["ap"])}
    m = re.match(rf"^(?:it(?:'s| is) )?(?:between|from) {_CLOCK} (?:and|to) {_CLOCK.replace('P<h>', 'P<h2>').replace('P<mi>', 'P<mi2>').replace('P<ap>', 'P<ap2>')}$", t, re.I)
    if m:
        a, b = clock(m["h"], m["mi"], m["ap"] or m["ap2"]), clock(m["h2"], m["mi2"], m["ap2"])
        return {"is": "time", "from": a, "to": b} if a and b else None
    if re.match(r"^it(?:'s| is|) (?:gets? )?dark(?: outside)?$", t, re.I):
        return {"is": "dark"}
    m = re.match(r"^(?P<who>everyone|everybody|nobody|no one|someone|somebody|anyone|i|[a-z]+) (?P<how>leaves?|(?:has |have |am |is )?left(?: home)?|leaves? (?:home|the house)|arrives?(?: home)?|gets? home|comes? home|reach(?:es)? home|"
                 r"(?:is|am|are) (?:at )?home|(?:is|am|are) (?:away|out|not (?:at )?home))$", t, re.I)
    if m:
        who, how = m["who"].lower(), m["how"].lower()
        away = bool(re.search(r"leave|left|away|out|not ", how))
        who = {"everybody": "everyone", "no one": "nobody", "somebody": "someone", "anyone": "someone"}.get(who, who)
        if who == "nobody":
            who, away = "everyone", True
        return {"is": "presence", "who": who, "away": away, "hold": hold}
    # "the bedroom temperature is above 28", "co2 in the study goes above 1000"
    m = re.match(rf"^(?:the )?(?:(?P<a>.+?) )?(?P<what>{_M})(?: (?:in|of|on|from) (?:the )?(?P<b>.+?))? (?:is|goes|gets|rises|falls|drops|reads|climbs)? ?(?P<w>above|over|below|under|more than|less than|higher than|lower than) "
                 r"(?P<n>-?\d+(?:\.\d+)?) ?(?:%|percent|degrees?(?: c(?:elsius)?)?|°c?|ppm|w|watts?|kw|db|lux|µg/m³|ug/m3)?$", t, re.I)
    if m:
        n = float(m["n"]) * (1000 if re.search(r"\d ?kw$", t, re.I) else 1)
        return {"is": "number", "what": m["what"].lower(), "where": strip_the(m["a"] or m["b"] or "").lower(), "above": bool(re.search("above|over|more|higher", m["w"], re.I)), "n": n, "hold": hold}
    m = re.match(r"^(?:there(?:'s| is) )?(?P<no>no )?(?P<what>motion|movement|presence)(?: is)?(?P<no2> not)?(?: detected)?(?: (?:in|at|on|by) (?:the )?(?P<where>.+))?$|"
                 r"^(?:the )?(?P<where2>.+?) (?:is|becomes|gets) (?P<oc>occupied|empty|vacant)$|^(?:the )?(?P<where3>.+?) (?:motion|presence|occupancy)(?: sensor)? (?:detects (?:motion|someone|movement)|is triggered)$", t, re.I)
    if m:
        yes = not (m["no"] or m["no2"] or (m["oc"] or "").lower() in ("empty", "vacant"))
        return {"is": "occupied", "where": strip_the(m["where"] or m["where2"] or m["where3"] or "").lower(), "yes": yes, "hold": hold}
    m = re.match(r"^(?:there(?:'s| is) )?(?:a |any )?(?P<what>water leak|leak|smoke|gas leak|gas|fire)(?: is)?(?: detected)?(?: (?:in|at) (?:the )?(?P<where>.+))?$", t, re.I)
    if m:
        what = {"water leak": "leak", "fire": "smoke", "gas leak": "gas"}.get(m["what"].lower(), m["what"].lower())
        return {"is": "danger", "what": what, "where": strip_the(m["where"] or "").lower(), "hold": hold}
    m = re.match(r"^(?:the )?(?P<d>.+?) (?:goes offline|is offline|stops responding|is unreachable)$", t, re.I)
    if m:
        return {"is": "state", "device": strip_the(m["d"]).lower(), "to": "offline", "hold": hold}
    m = re.match(r"^(?:the )?(?P<d>.+?) (?:is |gets |has been |is left |turns |is turned |is switched )?(?P<s>on|off|opens?|closes?|closed|locked|unlocked|rings?|running|finish(?:es|ed)|done)$", t, re.I)
    if m:
        s = m["s"].lower()
        to = {"opens": "open", "closes": "closed", "close": "closed", "ring": "on", "rings": "on", "running": "on", "finishes": "off", "finished": "off", "done": "off"}.get(s, s)
        return {"is": "state", "device": strip_the(m["d"]).lower(), "to": to, "hold": hold}
    return None


_ON = ("on", "open", "unlocked", "playing", "heat", "cool", "home", "detected", "cleaning", "opening", "heat_cool", "auto", "dry", "fan_only", "eco", "performance", "electric", "mowing")
_DANGER = {"leak": ("moisture",), "smoke": ("smoke",), "gas": ("gas", "carbon_monoxide")}
PRESENCE = ("occupancy", "motion", "presence", "moving")


class House:
    """The state of one property at one moment, for judging statements."""

    def __init__(self, devices: list[Device], groups: Optional[dict] = None, sun: Optional[dict] = None, now: Optional[datetime] = None,
                 me: str = "", home_now: Optional[bool] = None) -> None:
        """Keep the state.

        Args:
            devices (list[Device]): Every device.
            groups (Optional[dict]): Your groups. Optional.
            sun (Optional[dict]): The next ``sunrise`` and ``sunset``. Optional.
            now (Optional[datetime]): The time. Optional.
            me (str): Your name in the hub, for "when I leave". Defaults to ``''``.
            home_now (Optional[bool]): Whether your own device is at home, when the hub doesn't track people. Optional.
        """
        self.devices, self.groups, self.sun = devices, groups or {}, sun or {}
        self.now, self.me, self.home_now = now or datetime.now(), me.lower(), home_now

    def people(self) -> dict[str, bool]:
        """Who is at home.

        Returns:
            dict[str, bool]: Lower-case name -> at home.
        """
        rows = {d.name.lower(): d.state == "home" for d in self.devices if d.kind == "person" and d.state not in ("unknown", "unavailable")}
        if not rows:
            rows = {d.name.lower(): d.state == "home" for d in self.devices if d.kind == "tracker" and d.state not in ("unknown", "unavailable")}
        if not rows and self.home_now is not None:
            rows = {"you": self.home_now}
        return rows

    def dark(self) -> Optional[bool]:
        """Whether the sun is down.

        Returns:
            Optional[bool]: True after sunset; None when unknown.
        """
        a, b = self.sun.get("sunrise"), self.sun.get("sunset")
        return a < b if a and b else None

    def measuring(self, what: str, where: str = "") -> list[Device]:
        """The sensors that measure something, somewhere.

        Args:
            what (str): Such as ``temperature``.
            where (str): A room, floor or sensor name; anywhere when empty. Defaults to ``''``.

        Returns:
            list[Device]: The sensors that have a number now.
        """
        cls = MEASURES.get(what, (what,))
        rows = [d for d in self.devices if d.number is not None and (d.cls in cls or "tank" in cls and re.search(r"\btank\b", d.name, re.I))]
        if not where:
            inside = [d for d in rows if not re.search(r"outside|outdoor", d.name, re.I)]
            return inside or rows
        w = where.lower()
        return ([d for d in rows if w in (d.room.lower(), d.floor.lower())] or [d for d in rows if w in d.name.lower()])

    def occupied(self, where: str = "") -> Optional[bool]:
        """Whether someone is in a room.

        Args:
            where (str): The room or sensor; the whole house when empty. Defaults to ``''``.

        Returns:
            Optional[bool]: None when no sensor covers it.
        """
        rows = [d for d in self.devices if d.kind == "detector" and d.cls in PRESENCE and d.state in ("on", "off")
                and (not where or where in (d.room.lower(), d.floor.lower()) or where in d.name.lower())]
        return any(d.state == "on" for d in rows) if rows else None

    def true(self, s: dict) -> Optional[bool]:
        """Judge a statement.

        Args:
            s (dict): The statement.

        Returns:
            Optional[bool]: True or false, or None when the house can't tell.
        """
        kind = s["is"]
        if kind == "time":
            t, a, b = self.now.strftime("%H:%M"), s["from"], s["to"]
            return a <= t <= b if a <= b else t >= a or t <= b
        if kind == "dark":
            return self.dark()
        if kind == "presence":
            p = self.people()
            if not p:
                return None
            if s["who"] == "everyone":
                return not any(p.values()) if s["away"] else all(p.values())
            if s["who"] == "someone":
                return not all(p.values()) if s["away"] else any(p.values())
            who = self.me if s["who"] == "i" else s["who"]
            hit = [v for n, v in p.items() if who and who in n.split()] or (list(p.values()) if s["who"] == "i" and len(p) == 1 else [])
            return hit[0] != s["away"] if hit else None
        if kind == "number":
            rows = [d.number for d in self.measuring(s["what"], s["where"])]
            return any(v > s["n"] if s["above"] else v < s["n"] for v in rows if v is not None) if rows else None
        if kind == "occupied":
            o = self.occupied(s["where"])
            return None if o is None else o == s["yes"]
        if kind == "danger":
            rows2 = [d for d in self.devices if d.kind == "detector" and d.cls in _DANGER[s["what"]] and (not s["where"] or s["where"] in (d.room.lower(), d.floor.lower()) or s["where"] in d.name.lower())]
            return any(d.state == "on" for d in rows2) if rows2 else None
        ds = find([d for d in self.devices if d.kind not in ("update", "scene", "button", "sensor")], s["device"], self.groups)
        if not ds:
            return None
        if s["to"] == "offline":
            return any(not d.online for d in ds)
        ds = [d for d in ds if d.online]
        if not ds:
            return None
        if s["to"] in ("off", "closed", "locked"):
            return all(d.state not in _ON for d in ds)
        return any(d.state == s["to"] or s["to"] in ("on", "open") and d.state in _ON for d in ds)


# ------------------------------------------------------------------ reading an automation
def _actions(text: str) -> Optional[list[dict]]:
    """Read what an automation does: commands, waits and messages, in order.

    Args:
        text (str): Such as "turn on the porch light, wait 5 minutes, turn it off".

    Returns:
        Optional[list[dict]]: The actions, or None if a part isn't understood.
    """
    out: list[dict] = []
    for part in re.split(r"\s*(?:;|,?\s+(?:and\s+)?then\s+|,\s*(?:and\s+)?|\s+and\s+(?=(?:turn|switch|set|open|close|lock|arm|dim|start|stop|wait|notify|tell|alert|send|activate)\b))\s*", text.strip().rstrip(".")):
        if not part:
            continue
        m = re.match(r"^wait (?:for )?(\d{1,3}|an?|half an) ?(seconds?|minutes?|mins?|hours?)$", part, re.I)
        if m:
            out.append({"wait": seconds(m.group(1), m.group(2))})
            continue
        m = re.match(r"^(?:notify|tell|alert|warn|let) me(?: know)?(?: (?:that|about|when)?\s*(.+))?$|^send me (?:a |an )?(?:notification|alert|message)(?: (?:saying|that) (.+))?$", part, re.I)
        if m:
            out.append({"say": (m.group(1) or m.group(2) or "").strip()})
            continue
        last = next((a["do"]["target"] for a in reversed(out) if "do" in a), "")
        if last:
            part = re.sub(r"\b(?:it|them)\b", f"the {last}", part, flags=re.I)
        cmds = split_commands(part)
        if not cmds:
            return None
        for c in cmds:
            delay, hold = c.pop("delay", 0), c.pop("hold", 0)
            if delay:
                out.append({"wait": delay})
            out.append({"do": c})
            if hold and c["verb"] == "power":
                out += [{"wait": hold}, {"do": {**c, "do": "off" if c["do"] == "on" else "on"}}]
    return out or None


def _trigger(text: str) -> Optional[dict]:
    """Read a time or sun trigger.

    Args:
        text (str): Such as "at 7 pm on weekdays".

    Returns:
        Optional[dict]: A time or sun trigger. None when there is nothing to give.
    """
    t = " ".join(text.strip().split())
    for p in (rf"^(?:{_DAYS} )?at (?:{_CLOCK}|{_SUN})$", rf"^at (?:{_CLOCK}|{_SUN})(?: {_DAYS})?$", rf"^{_DAYS},? (?:at )?(?:{_CLOCK}|{_SUN})$", rf"^(?:{_DAYS} )?{_SUN}$"):
        m = re.match(p, t, re.I)
        if not m:
            continue
        g = m.groupdict()
        days = days_in(g["days"]) if g.get("days") else list(range(7))
        if g.get("sun"):
            off = int(g["sn"] or 0) * (60 if (g["su"] or "").lower().startswith("h") else 1) * (-1 if (g["sw"] or "").lower() == "before" else 1)
            return {"at": g["sun"].lower(), "offset": off, "days": days, "every": bool(g.get("days"))}
        c = clock(g["h"], g.get("mi"), g.get("ap"))
        return {"at": c, "days": days, "every": bool(g.get("days"))} if c else None
    return None


def parse_automation(text: str) -> Optional[dict]:
    """Read an automation from a sentence.

    Args:
        text (str): Such as "when motion is detected in the hall, turn on the hall light for 5 minutes, only after 6 pm".

    Returns:
        Optional[dict]: ``when`` (time, or a statement under ``if``), ``only`` (conditions), ``then`` (actions) and
            ``once``; None when it isn't one for the house.
    """
    t = _LEAD.sub("", text or "", count=1).strip().rstrip("?.!")
    t = re.sub(r"^(?:create|add|make|set up) (?:an? |a new )?(?:home |house )?automation(?: (?:to|that|so that))?\s*:?\s*", "", t, flags=re.I)
    only: list[dict] = []
    while True:                                             # trailing conditions: ", only if nobody is home", "but only after 6 pm"
        m = re.match(r"^(.+?),? (?:but )?(?:only (?:if|when|while)?|(?:as long as|provided)) ?(.+)$", t, re.I)
        if not m:
            break
        parts = [parse_statement(p) for p in re.split(r"\s+and\s+(?=it|the|nobody|everyone|someone|there|after|before|between)", m.group(2))]
        if not all(parts):
            return None
        only, t = [p for p in parts if p] + only, m.group(1)
    m = re.match(r"^(?:when(?:ever)?|if|as soon as|once) (?P<w>.+?)(?:,\s*(?:then\s+)?|\s+then\s+)(?P<a>.+)$", t, re.I)
    if m:
        first, *rest = re.split(r"\s+(?:and|while)\s+(?=(?:it|the|nobody|everyone|someone|there|after|before|between|no|i) ?)", m["w"])
        s, more = parse_statement(first), [parse_statement(r) for r in rest]
        acts = _actions(m["a"])
        if s is None or not all(more) or not acts or s["is"] == "time":
            return None
        return {"when": {"if": s}, "only": [x for x in more if x] + only, "then": acts, "once": False}
    # "Alert me when co2 in the study is above 1000", "turn on the fan when the bedroom temperature is above 28"
    m = re.match(r"^(?P<a>.+?),? (?:when(?:ever)?|if) (?P<w>.+)$", t, re.I)
    if m:
        s, acts = parse_statement(m["w"]), _actions(m["a"])
        if s and acts and s["is"] != "time":
            return {"when": {"if": s}, "only": only, "then": acts, "once": False}
        return None
    clocky = rf"(?:(?:{_DAYS.replace('P<days>', 'P<d1>')},? )?(?:at )(?:{re.sub(r'P<', 'P<x', _CLOCK)}|{re.sub(r'P<', 'P<x', _SUN)})(?:,? {_DAYS.replace('P<days>', 'P<d2>')})?|{_DAYS.replace('P<days>', 'P<d3>')},? (?:at )?(?:{re.sub(r'P<', 'P<y', _CLOCK)}|{re.sub(r'P<', 'P<y', _SUN)})|\d{{1,3}} (?:minutes?|hours?) (?:before|after) (?:sunrise|sunset))"
    for p in (rf"^(?P<w>{clocky}),? (?P<a>.+)$", rf"^(?P<a>.+?),? (?P<w>{clocky})$"):
        m = re.match(p, t, re.I)
        if m:
            tr, acts = _trigger(m["w"]), _actions(m["a"])
            if tr and acts:
                every = tr.pop("every") or bool(re.search(r"\b(?:every|daily|weekdays|weekends)\b", t, re.I))
                return {"when": tr, "only": only, "then": acts, "once": not every and tr["at"] not in ("sunrise", "sunset")}
    return None


# ------------------------------------------------------------------ deciding when
def due(when: dict, last: datetime, now: datetime, sun: dict) -> bool:
    """Whether a time trigger fell between two looks.

    Args:
        when (dict): The trigger.
        last (datetime): The previous look.
        now (datetime): This look.
        sun (dict): The next ``sunrise`` and ``sunset`` as known at the previous look.

    Returns:
        bool: True if it is time.
    """
    if when["at"] in ("sunrise", "sunset"):
        at = sun.get(when["at"])
        if not at:
            return False
        times = [datetime.fromtimestamp(at) + timedelta(minutes=when.get("offset", 0), days=n) for n in (-1, 0)]
    else:
        h, m = map(int, when["at"].split(":"))
        times = [now.replace(hour=h, minute=m, second=0, microsecond=0) - timedelta(days=n) for n in (1, 0)]
    return any(last < t <= now and t.weekday() in when.get("days", range(7)) for t in times)


def conflicts(rows: list[dict], same: Callable[[str, str], bool]) -> list[str]:
    """Automations that work against each other.

    Args:
        rows (list[dict]): The automations.
        same (Callable[[str, str], bool]): Whether two targets share a device.

    Returns:
        list[str]: One line per problem.
    """
    def powers(r: dict) -> list[tuple[str, str]]:
        """What an automation switches before its first wait.

        Args:
            r (dict): The automation.

        Returns:
            list[tuple[str, str]]: Target, and on or off.
        """
        out = []
        for a in r["spec"]["then"]:
            if "wait" in a:
                break
            c = a.get("do") or {}
            if c.get("verb") in ("power", "cover", "lock"):
                out.append((c["target"], "on" if c["do"] in ("on", "open", "unlock") else "off"))
        return out

    def meet(a: dict, b: dict) -> str:
        """Why two triggers can happen together.

        Args:
            a (dict): One trigger.
            b (dict): The other.

        Returns:
            str: The reason, or empty.
        """
        if "at" in a and "at" in b:
            if a["at"] == b["at"] and a.get("offset", 0) == b.get("offset", 0) and set(a.get("days", [])) & set(b.get("days", [])):
                return "at the same time"
            return ""
        x, y = a.get("if"), b.get("if")
        if x and y and x["is"] == y["is"] == "number" and x["what"] == y["what"] and x["where"] == y["where"]:
            lo, hi = (x, y) if x["above"] else (y, x)
            if x["above"] == y["above"] or lo["n"] < hi["n"]:
                return f"while {x['what']} is between their limits" if x["above"] != y["above"] else f"on the same {x['what']} change"
            return ""
        return "on the same event" if x and x == y else ""
    out = []
    on = [r for r in rows if r["enabled"]]
    for i, a in enumerate(on):
        for t, s in powers(a):
            w = a["spec"]["when"].get("if") or {}
            if w.get("is") == "state" and same(t, w["device"]) and (w["to"] in ("on", "open", "unlocked")) != (s == "on"):
                out.append(f"Automation {a['id']} undoes what starts it: it reacts to {w['device']} being {w['to']}.")
        for b in on[i + 1:]:
            why = meet(a["spec"]["when"], b["spec"]["when"])
            for t, s in powers(a):
                for u, v in powers(b):
                    if s != v and same(t, u):
                        if why:
                            out.append(f"Automations {a['id']} and {b['id']} switch {t} in opposite ways {why}.")
                        wa, wb = (x["spec"]["when"].get("if") or {} for x in (a, b))
                        if wa.get("is") == wb.get("is") == "state" and same(wa["device"], u) and same(wb["device"], t):
                            out.append(f"Automations {a['id']} and {b['id']} can set each other off in a loop.")
    return list(dict.fromkeys(out))


def say_when(when: dict) -> str:
    """A trigger in words.

    Args:
        when (dict): The trigger.

    Returns:
        str: The words.
    """
    if "at" not in when:
        return "when " + say_statement(when["if"])
    d = when.get("days", list(range(7)))
    days = "every day" if len(d) == 7 else "on weekdays" if d == [0, 1, 2, 3, 4] else "on weekends" if d == [5, 6] else "on " + ", ".join(DAYS[i].capitalize() for i in d)
    off = when.get("offset", 0)
    return f"{days} at " + (f"{abs(off)} minutes {'before' if off < 0 else 'after'} " if off else "") + when["at"]


def say_statement(s: dict) -> str:
    """A statement in words.

    Args:
        s (dict): The statement.

    Returns:
        str: The words.
    """
    k: Any = s["is"]
    out = {"time": lambda: f"it is between {s['from']} and {s['to']}", "dark": lambda: "it is dark",
           "presence": lambda: f"{'you are' if s['who'] == 'i' else s['who'] + ' is'} {'away' if s['away'] else 'home'}",
           "number": lambda: f"{(s['where'] + ' ') if s['where'] else ''}{s['what']} is {'above' if s['above'] else 'below'} {s['n']:g}",
           "occupied": lambda: f"{s['where'] or 'the house'} is {'occupied' if s['yes'] else 'empty'}",
           "danger": lambda: f"{s['what']} is detected" + (f" in {s['where']}" if s["where"] else ""), "state": lambda: f"{s['device']} is {s['to']}"}[k]()
    return out + (f" for {s['hold'] // 60 or s['hold']} {'minutes' if s['hold'] >= 60 else 'seconds'}" if s.get("hold") else "")
