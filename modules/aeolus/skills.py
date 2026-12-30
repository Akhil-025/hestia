"""
modules/aeolus/skills.py

Aeolus's deeper care of the house: trying an automation on the days that have already happened before you add it, how
long a room really takes to cool or warm, learned from its own sensors, and where the electricity goes that nobody
uses. None of them switches anything.
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Optional

import numpy as np

from core.skills import Skills, listed, plural

SKILLS = Skills("aeolus")


def _need(ae: Any) -> list:
    """The devices.

    Args:
        ae (Any): Aeolus.

    Returns:
        list: The devices in the house in use.

    Raises:
        ValueError: If no house is connected.
    """
    if ae._empty():
        raise ValueError("Your house isn't connected yet, so I have nothing to learn from. The steps are in docs/OPERATIONS.md under \"The house\"")
    return ae.devices()


# ------------------------------------------------------------------ trying an automation on the past
def replay(ae: Any, spec: dict, devices: list, since: float, now: datetime) -> tuple[list[datetime], list[datetime]]:
    """Run an automation's trigger over recorded history.

    Args:
        ae (Any): Aeolus.
        spec (dict): The parsed automation.
        devices (list): The devices now.
        since (float): From.
        now (datetime): Until.

    Returns:
        tuple[list[datetime], list[datetime]]: When it would have run, and when it was triggered but a condition stopped it.
    """
    from modules.aeolus.automation import House
    from modules.aeolus.bridge import Device
    store, home = ae.store, ae.home
    changes = store.changes(home, since)
    events: list[tuple[float, str, str]] = [(c["at"], c["device"], c["new"]) for c in changes]
    state = {d.id: Device(**d.__dict__) for d in devices}
    for c in reversed(changes):                            # wind the house back to the start
        if c["device"] in state:
            state[c["device"]].state = c["old"]
    for d in devices:
        if d.kind == "sensor" and d.number is not None:
            rows = store.readings(home, d.id, since)
            events += [(t, d.id, str(v)) for t, v in rows]
            if rows:
                state[d.id].state = str(rows[0][1])
    events.sort()
    sun = ae._house(devices).sun or {}

    def house(at: datetime) -> House:
        """The house at one moment.

        Args:
            at (datetime): The moment.

        Returns:
            House: Its state.
        """
        turn = {}
        for k, t in sun.items():                           # today's sunrise and sunset stand in for the last weeks'
            c = datetime.fromtimestamp(t)
            n = at.replace(hour=c.hour, minute=c.minute, second=0, microsecond=0)
            turn[k] = (n if n > at else n + timedelta(days=1)).timestamp()
        return House(list(state.values()), store.groups(home), turn, at, str(ae.config.get("my_name") or ""))
    when, ran, held = spec["when"], [], []

    def go(at: datetime) -> None:
        """Count a run, if the conditions were met.

        Args:
            at (datetime): The moment.
        """
        h = house(at)
        (ran if all(h.true(s) for s in spec["only"]) else held).append(at)
    if "at" in when:
        day, times = datetime.fromtimestamp(since).replace(hour=0, minute=0, second=0, microsecond=0), []
        while day < now:
            if when["at"] in ("sunrise", "sunset"):
                if sun.get(when["at"]):
                    c = datetime.fromtimestamp(sun[when["at"]])
                    times.append(day.replace(hour=c.hour, minute=c.minute) + timedelta(minutes=when.get("offset", 0)))
            else:
                h, mi = map(int, when["at"].split(":"))
                times.append(day.replace(hour=h, minute=mi))
            day += timedelta(days=1)
        i = 0
        for t in times:
            if not since <= t.timestamp() <= now.timestamp() or t.weekday() not in when.get("days", range(7)):
                continue
            while i < len(events) and events[i][0] <= t.timestamp():
                if events[i][1] in state:
                    state[events[i][1]].state = events[i][2]
                i += 1
            go(t)
        return ran, held
    s, hold = when["if"], when["if"].get("hold", 0)
    truth, since_true, done = house(datetime.fromtimestamp(since)).true(s), since, True      # what was already true isn't an event
    for t, dev, new in events:
        if dev not in state or state[dev].state == new:
            continue
        if truth and not done and hold and t - since_true >= hold:
            go(datetime.fromtimestamp(since_true + hold))
            done = True
        state[dev].state = new
        is_true = house(datetime.fromtimestamp(t)).true(s)
        if is_true and not truth:
            since_true, done = t, False
            if not hold:
                go(datetime.fromtimestamp(t))
                done = True
        if is_true is not None:
            truth = is_true
    if truth and not done and hold and now.timestamp() - since_true >= hold:
        go(datetime.fromtimestamp(since_true + hold))
    return ran, held


@SKILLS.add("aeolus_simulate", r"(?:simulate|test|try out|dry run)(?: (?:this|the|an?))?(?: home)? automation\s*[:,]\s*(?P<a>.+)", r"what would (?:have happened|happen) (?:last week |in the last (?:week|month) )?(?:with|if i (?:added|had)) (?:this|the) automation\s*[:,]\s*(?P<a2>.+)")
def simulate(ae: Any, text: str, m: dict) -> tuple[str, dict]:
    """When an automation would have run over the last two weeks.

    Say, for example: "simulate automation: when motion is detected in the hall, turn on the hall
    light, only after 7 pm".

    Args:
        ae (Any): Aeolus.
        text (str): The request.
        m (dict): ``a``, the automation in words.

    Returns:
        tuple[str, dict]: How often and when, and what looks wrong.
    """
    from modules.aeolus.automation import parse_automation, say_when
    devices, said = _need(ae), m.get("a") or m.get("a2") or ""
    spec = parse_automation(said)
    if not spec:
        raise ValueError("I don't understand that as an automation. Try \"simulate automation: when motion is detected in the hall, turn on the hall light, only after 7 pm\"")
    now = ae._clock()
    first = min([c["at"] for c in ae.store.changes(ae.home, now.timestamp() - 14 * 86400)[:1]] + [x[0][0] for d in devices if d.kind == "sensor" and (x := ae.store.readings(ae.home, d.id, now.timestamp() - 14 * 86400))], default=None)
    if first is None or now.timestamp() - first < 86400:
        raise ValueError("I need at least a day of recorded history for that. It builds up while Hestia runs")
    if "if" in spec["when"] and ae._house(devices).true(spec["when"]["if"]) is None:
        raise ValueError(f"I can't judge \"{say_when(spec['when'])}\" with the devices you have, so it would never run")
    ran, held = replay(ae, spec, devices, first, now)
    days = (now.timestamp() - first) / 86400
    lines = [f"Over the last {plural(round(days), 'day')} it would have run {plural(len(ran), 'time')}" + (f", about {len(ran) / days:.1f} a day" if ran else "") + "."]
    if ran:
        hours = Counter(t.hour for t in ran)
        peak = sorted(hours.items(), key=lambda x: -x[1])[:3]
        lines.append(f"Mostly around {listed([f'{h:02d}:00' for h, _ in sorted(peak)])}; the latest was {ran[-1]:%A} at {ran[-1]:%H:%M}.")
        night = sum(t.hour < 6 for t in ran)
        if night >= max(2, 0.15 * len(ran)):
            lines.append(f"{plural(night, 'run')} would have been between midnight and 6. Add \"only after 6 am\" if that would wake someone.")
        close = sum((b - a).total_seconds() < 300 for a, b in zip(ran, ran[1:]))
        if close >= max(3, 0.25 * len(ran)):
            lines.append("It would often have run again within five minutes. A waiting time, such as \"for 5 minutes\", would calm it.")
    if held:
        lines.append(f"Your conditions would have stopped it {plural(len(held), 'more time')}.")
    if not ran and not held:
        lines.append("Nothing in that time set it off. Check the device or the limit you chose.")
    lines.append(f"Nothing was switched. To add it, say \"{said.strip()}\". Very short signals between two looks aren't in the record, so the real number can be a little higher.")
    return "\n".join(lines), {"runs": [t.isoformat() for t in ran], "stopped": len(held), "days": round(days, 1)}


# ------------------------------------------------------------------ how a room warms and cools
def thermal(times: np.ndarray, temp: np.ndarray, on: np.ndarray, outside: Optional[np.ndarray]) -> Optional[dict]:
    """Fit a room: it drifts towards the outside (or its own resting) temperature, and the machine pulls it.

    Args:
        times (np.ndarray): Seconds.
        temp (np.ndarray): Room temperature.
        on (np.ndarray): Whether the machine ran, 0 or 1.
        outside (Optional[np.ndarray]): Outdoor temperature at the same times. Optional.

    Returns:
        Optional[dict]: ``leak`` (share of the difference lost each hour), ``rest`` (offset or resting temperature), ``pull`` (degrees an hour),
        ``fit`` (0 to 1); None when the data can't show it.
    """
    grid = np.arange(times[0], times[-1], 900.0)
    if len(grid) < 40:
        return None
    t = np.interp(grid, times, temp)
    w = np.interp(grid, times, on)
    out = np.interp(grid, times, outside) if outside is not None else np.zeros_like(grid)
    near = np.array([np.min(np.abs(times - g)) < 1800 for g in grid[::4]]).repeat(4)[:len(grid)]
    # Half-hour steps in which the machine didn't switch; over such a step the room follows an exponential exactly.
    rate = t[2:] - t[:-2]
    x = np.column_stack([out[1:-1] - t[:-2], np.ones(len(rate)), w[1:-1]])
    ok = near[1:-1] & (np.abs(w[2:] - w[:-2]) < 1e-6) & (np.abs(w[1:-1] - w[:-2]) < 1e-6) & np.isin(np.round(w[1:-1], 3), (0.0, 1.0))
    if ok.sum() < 40 or w[1:-1][ok].sum() < 8 or (1 - w[1:-1][ok]).sum() < 8:
        return None
    coef, *_ = np.linalg.lstsq(x[ok], rate[ok], rcond=None)
    left = rate[ok] - x[ok] @ coef
    r2 = 1 - left.var() / max(rate[ok].var(), 1e-9)
    if not 0.002 < coef[0] < 0.95:
        return None
    leak = -np.log(1 - coef[0]) / 0.5
    return {"leak": float(leak), "rest": float(coef[1] / coef[0]), "pull": float(coef[2] / coef[0] * leak), "fit": float(r2)}


def minutes_to(model: dict, start: float, target: float, outside: float) -> tuple[Optional[float], float]:
    """How long the machine needs.

    Args:
        model (dict): From ``thermal``.
        start (float): Temperature now.
        target (float): Temperature wanted.
        outside (float): Outdoor temperature, or 0 when the model has none.

    Returns:
        tuple[Optional[float], float]: Minutes, or None if it never gets there, and the temperature it would settle at.
    """
    end = outside + model["rest"] + model["pull"] / model["leak"]
    share = (target - end) / (start - end) if start != end else 1.0
    if share <= 0 or share > 1:
        return None if share <= 0 else 0.0, end
    return float(-np.log(share) / model["leak"] * 60), end


@SKILLS.add("aeolus_preheat", r"how long (?:does|will|would) (?:it take (?:the |my )?(?P<r>[\w ]+?) to|(?:the |my )?(?P<r2>[\w ]+?) take to) (?:cool|warm|heat|get)(?: down| up)?(?: to)? (?P<t>\d+(?:\.\d+)?)\s*(?:°|degrees?)?\s*c?(?: by (?P<by>[\d:]+\s*(?:am|pm)?))?", r"when should i (?:turn|switch) on the (?:ac|heating|heater) (?:so that|for) (?:the |my )?(?P<r3>[\w ]+?) (?:is|to be) (?P<t3>\d+(?:\.\d+)?)\s*(?:°|degrees?)?\s*c? (?:by|at) (?P<by3>[\d:]+\s*(?:am|pm)?)")
def preheat(ae: Any, text: str, m: dict) -> tuple[str, dict]:
    """How long a room takes to reach a temperature, learned from its own history.

    Say, for example: "how long does the bedroom take to cool to 24".

    Args:
        ae (Any): Aeolus.
        text (str): The request.
        m (dict): ``r`` the room, ``t`` the temperature, ``by`` a time.

    Returns:
        tuple[str, dict]: The time it needs and when to start.
    """
    from modules.aeolus.automation import House, clock
    devices = _need(ae)
    room, target = (m.get("r") or m.get("r2") or m.get("r3") or "").strip(), float(m.get("t") or m.get("t3") or 0)
    if not room or not target:
        raise ValueError("Which room, and how warm? For example \"how long does the bedroom take to cool to 24\"")
    house = House(devices, ae.store.groups(ae.home))
    sensor = next(iter(house.measuring("temperature", room)), None)
    unit = next((d for d in devices if d.kind == "climate" and (room.lower() in d.room.lower() or room.lower() in d.name.lower())), None) or next((d for d in devices if d.kind in ("switch", "climate") and re.search(r"\b(?:ac|heater|heating|air ?con)", d.name, re.I) and room.lower() in f"{d.room} {d.name}".lower()), None)
    if sensor is None or unit is None:
        raise ValueError(f"I need a temperature sensor and an AC or heater in the {room}; I see " + ("no sensor" if sensor is None else "no AC or heater") + " there")
    now = ae._clock()
    since = now.timestamp() - 30 * 86400
    rows = ae.store.readings(ae.home, sensor.id, since)
    if len(rows) < 60:
        raise ValueError(f"I have too few temperature readings of the {room} yet. Give me a few days in which the {unit.name} runs now and then")
    ch = ae.store.changes(ae.home, since, unit.id)
    t = np.array([r[0] for r in rows])
    state = np.empty(len(t))
    now_on, k = (ch[0]["old"] if ch else unit.state) not in ("off", "unavailable", "unknown"), 0
    for i, x in enumerate(t):
        while k < len(ch) and ch[k]["at"] <= x:
            now_on = ch[k]["new"] not in ("off", "unavailable", "unknown")
            k += 1
        state[i] = now_on
    out = next((d for d in devices if d.kind == "sensor" and d.cls == "temperature" and re.search(r"outside|outdoor", f"{d.name} {d.room}", re.I)), None)
    o = ae.store.readings(ae.home, out.id, since) if out else []
    outside = np.interp(t, [r[0] for r in o], [r[1] for r in o]) if len(o) > 50 else None
    model = thermal(t, np.array([r[1] for r in rows]), state, outside)
    here = sensor.number if sensor.number is not None else rows[-1][1]
    if model is None or model["fit"] < 0.15 or abs(model["pull"]) < 0.2:
        raise ValueError(f"The readings of the {room} don't show a clear effect of the {unit.name} yet, so any time I gave would be a guess")
    if (target < here) != (model["pull"] < 0):
        return f"The {room} is at {here:.1f}° now, and the {unit.name} {'cools' if model['pull'] < 0 else 'warms'} it, so it can't bring it to {target:g}°.", {"now": here}
    mins, end = minutes_to(model, here, target, outside[-1] if outside is not None else 0.0)
    if mins is None:
        return f"It wouldn't get there: with the {unit.name} on, the {room} settles at about {end:.1f}° in today's conditions.", {"settles": end, **model}
    half = np.log(2) / model["leak"]
    lines = [f"About {round(mins / 5) * 5 or 5} minutes from {here:.1f}° to {target:g}° with the {unit.name} on."]
    by = m.get("by") or m.get("by3")
    if by and (c := re.match(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", by.strip(), re.I)):
        at = clock(c[1], c[2], c[3])
        if at:
            h, mi = (int(x) for x in str(at).split(":"))
            goal = now.replace(hour=h, minute=mi, second=0, microsecond=0)
            goal += timedelta(days=goal <= now)
            start = goal - timedelta(minutes=mins * 1.1 + 5)
            lines.append(f"To be ready by {goal:%H:%M}, switch it on at {start:%H:%M}: \"turn on {unit.name} at {start:%H:%M}\"." if start > now else "Switch it on now; it will be a little late.")
    lines.append(f"The {room} loses half of a temperature difference in {half:.1f} hours when it's off" + (", so it holds well." if half > 5 else "; sealing gaps and closing curtains would help." if half < 2 else "."))
    lines.append(f"Learned from {plural(len(rows), 'reading')} of {sensor.name}" + ("" if outside is not None else "; an outdoor sensor would make it more exact") + ".")
    return "\n".join(lines), {"minutes": mins, **model}


# ------------------------------------------------------------------ electricity nobody uses
@SKILLS.add("aeolus_energy_saver", r"(?:how (?:can|do|could) i|help me) (?:save|cut|reduce|lower)(?: my| on)?(?: the)? (?:electricity|energy|power)(?: (?:bill|use|usage|costs?|at home))?", r"(?:what(?:'s| is) (?:my|the)|find (?:my|the)|show (?:me )?(?:my|the)) (?:standby|always[- ]on|phantom|vampire) (?:power|load|use|consumption)", r"where am i wasting (?:electricity|energy|power)")
def energy_saver(ae: Any, text: str, m: dict) -> tuple[str, dict]:
    """What runs all the time, what costs most, and what this month will come to.

    Say, for example: "where am I wasting electricity".

    Args:
        ae (Any): Aeolus.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: Savings, largest first.
    """
    from modules.aeolus import analytics
    devices = _need(ae)
    now = ae._clock()
    meters = analytics.Meters(ae.store, ae.home, devices)
    main = meters.role("electricity")
    tips: list[tuple[float, str]] = []
    data: dict = {}
    lines: list[str] = []
    day = 86400.0
    if main is not None:
        hours = []
        t = now.replace(minute=0, second=0, microsecond=0) - timedelta(days=14)
        while t < now - timedelta(hours=1):
            v = meters.used(main, t.timestamp(), t.timestamp() + 3600)
            if v is not None:
                hours.append((t, v))
            t += timedelta(hours=1)
        if len(hours) >= 72:
            vals = sorted(v for _, v in hours)
            base, total = vals[len(vals) // 12], sum(vals) / len(vals)
            data.update(always_on_watts=base * 1000, daily=total * 24)
            share = base / total if total else 0
            month = base * 24 * 30
            lines.append(f"About {base * 1000:.0f} watts run all the time. That is {share:.0%} of your electricity, {month:.0f} kWh a month{ae._money(month)}.")
            if base * 1000 > 150:
                tips.append((month * 0.3, "The always-on part is large. A fridge and a router need about 80 to 120 watts; look for a second fridge, set-top boxes, a pump, or a computer left on."))
            start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
            used = meters.used(main, start.timestamp(), now.timestamp())
            if used is not None and now.day >= 3:
                gone = (now - start).total_seconds() / day
                whole = ((start + timedelta(days=32)).replace(day=1) - start).days
                ahead = used + (whole - gone) * total * 24
                data["month"] = ahead
                lines.append(f"This month is heading for {ahead:.0f} kWh{ae._money(ahead)}.")
                tariff = ae._tariff()
                if isinstance(tariff, list):
                    for top, price in tariff:
                        after = next((p for u, p in tariff if u is None or u > (top or 0)), price)
                        if top and top < ahead < top * 1.15 and after > price:
                            tips.append(((ahead - top) * 2, f"You will pass {top:g} units by about {ahead - top:.0f}, and those cost {after:g} each instead of {price:g}. Staying under saves about {ae.config.get('currency', '₹')}{(analytics.cost(ahead, tariff) or 0) - (analytics.cost(top, tariff) or 0):,.0f}."))
    since = now.timestamp() - 14 * day
    rows = []
    for name, _, d in meters.consumers():
        if main is not None and d.id == main.id:
            continue
        v = meters.used(d, since, now.timestamp())
        if v:
            rows.append((v * 30 / 14, name))
    rows.sort(key=lambda r: -r[0])
    if rows:
        lines.append("Largest you measure: " + listed([f"{n} {v:.0f} kWh a month" for v, n in rows[:4]]) + ".")
        data["devices"] = {n: round(v, 1) for v, n in rows}
    changes = ae.store.changes(ae.home, since)
    away = [d for d in devices if d.kind == "person"]
    if away:
        home = {d.id: d.state == "home" for d in away}
        for c in reversed(changes):
            if c["device"] in home:
                home[c["device"]] = c["old"] == "home"
        lit = {d.id: d.state == "on" for d in devices if d.kind in ("light", "fan", "climate", "media_player")}
        kind = {d.id: d for d in devices}
        for c in reversed(changes):
            if c["device"] in lit:
                lit[c["device"]] = c["old"] not in ("off", "unavailable", "unknown")
        waste: Counter = Counter()
        last = since
        for c in changes + [{"device": "", "new": "", "at": now.timestamp()}]:
            if not any(home.values()):
                for x, on in lit.items():
                    if on:
                        waste[x] += (c["at"] - last) / 3600
            last = c["at"]
            if c["device"] in home:
                home[c["device"]] = c["new"] == "home"
            elif c["device"] in lit:
                lit[c["device"]] = c["new"] not in ("off", "unavailable", "unknown")
        left = [(h, kind[x].name) for x, h in waste.most_common(4) if h >= 3]
        if left:
            data["left_on"] = {n: round(h, 1) for h, n in left}
            tips.append((sum(h for h, _ in left) * 0.2, f"Left on with nobody home in the last two weeks: {listed([f'{n} ({h:.0f} h)' for h, n in left])}. \"When everyone leaves, turn off all lights\" would take care of that."))
    cold = [d for d in devices if d.kind == "climate" and d.state in ("cool", "auto", "heat_cool") and isinstance(d.attrs.get("temperature"), (int, float)) and d.attrs["temperature"] < 24]
    if cold:
        tips.append((8.0 * len(cold), f"{cold[0].name} is set to {cold[0].attrs['temperature']:g}°. Each degree warmer saves roughly 6% of its electricity; 24 to 26 with a fan feels much the same."))
    if not lines and not tips:
        raise ValueError("I can't see any electricity use yet. A meter or smart plugs that count will show it, and I need about three days of it")
    tips.sort(key=lambda x: -x[0])
    lines += [f"{i}. {t}" for i, (_, t) in enumerate(tips, 1)]
    if main is None:
        lines.append("Without a sensor for the whole house I can only speak for the devices that count their own use.")
    return "\n".join(lines), {**data, "tips": [t for _, t in tips]}


from modules.aeolus import power_skills, tv_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(tv_skills.SKILLS.items)
SKILLS.items.update(power_skills.SKILLS.items)
