"""
modules/aeolus/power_skills.py

Plans for the house: how much the solar panels will give, when to charge a battery or run a machine, how to cool a room at
the lowest cost, which machine drew what from the total, machines that behave oddly, a map of the house, and what to do
about the air. These are plans and readings; nothing here switches a device.
"""
from __future__ import annotations

import json
import math
import re
import statistics
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

import numpy as np

from core.book import book
from core.skills import Skills, listed, plural

SKILLS = Skills("aeolus")
#: Opens an address; replaced in tests.
opener: Callable[..., Any] = urllib.request.urlopen


def _need(ae: Any) -> list:
    """The devices of the connected house.

    Args:
        ae (Any): Aeolus.

    Returns:
        list: The devices.
    """
    from modules.aeolus.skills import _need as need                        # that file takes in this one, so not at the top
    return need(ae)


def place(ae: Any) -> tuple[float, float]:
    """Where the house is.

    Args:
        ae (Any): Aeolus.

    Returns:
        tuple[float, float]: Latitude and longitude.

    Raises:
        ValueError: When it isn't known.
    """
    at = ae.config.get("location") or {}
    if at.get("lat") is not None or at.get("latitude") is not None:
        return float(at.get("lat", at.get("latitude"))), float(at.get("lon", at.get("longitude")))
    if ae._connected(ae.home) and (got := ae.hubs[ae.home].place()):
        return got
    raise ValueError("I don't know where your house is. Set aeolus.location in the configuration, such as {lat: 18.52, lon: 73.86}")


def ahead(lat: float, lon: float, what: str) -> dict[str, list]:
    """The hourly weather for today and tomorrow, from Open-Meteo.

    Args:
        lat (float): Latitude.
        lon (float): Longitude.
        what (str): The values, with commas.

    Returns:
        dict[str, list]: ``time`` and each value.

    Raises:
        ValueError: When it can't be reached.
    """
    try:
        with opener(urllib.request.Request(f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&hourly={what}&forecast_days=2&past_days=0&timezone=auto", headers={"User-Agent": "Hestia/1"}), timeout=15) as r:
            return json.loads(r.read().decode())["hourly"]
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError("I can't reach the weather forecast right now") from exc


def sun(lat: float, lon: float, at: datetime) -> tuple[float, float]:
    """Height and direction of the sun (within about half a degree).

    Args:
        lat (float): Latitude.
        lon (float): Longitude.
        at (datetime): The moment, in universal time.

    Returns:
        tuple[float, float]: Degrees above the horizon, and from north through east.
    """
    n = at.timetuple().tm_yday + (at.hour + at.minute / 60) / 24 - 1
    g = 2 * math.pi * n / 365.25
    eq = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    dec = 0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g)
    h, la = math.radians((at.hour * 60 + at.minute + eq + 4 * lon) / 4 - 180), math.radians(lat)
    up = math.asin(max(-1, min(1, math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(h))))
    az = math.atan2(-math.sin(h) * math.cos(dec), math.cos(la) * math.sin(dec) - math.sin(la) * math.cos(dec) * math.cos(h))
    return math.degrees(up), math.degrees(az) % 360


def panels(lat: float, lon: float, utc: list[datetime], direct: list[float], diffuse: list[float], temp: list[float], kwp: float, tilt: float, face: float) -> list[float]:
    """What panels give in each hour.

    Args:
        lat (float): Latitude.
        lon (float): Longitude.
        utc (list[datetime]): The middle of each hour, universal time.
        direct (list[float]): Direct normal irradiance, W/m².
        diffuse (list[float]): Diffuse irradiance, W/m².
        temp (list[float]): Air temperature.
        kwp (float): Peak power.
        tilt (float): Degrees from flat.
        face (float): Direction, 180 for south.

    Returns:
        list[float]: Kilowatt-hours.
    """
    out = []
    for t, dn, df, ta in zip(utc, direct, diffuse, temp):
        up, az = sun(lat, lon, t)
        cos = math.sin(math.radians(up)) * math.cos(math.radians(tilt)) + math.cos(math.radians(up)) * math.sin(math.radians(tilt)) * math.cos(math.radians(az - face))
        ghi = max(0, math.sin(math.radians(up))) * (dn or 0) + (df or 0)
        plane = (dn or 0) * max(0, cos) * (up > 0) + (df or 0) * (1 + math.cos(math.radians(tilt))) / 2 + 0.2 * ghi * (1 - math.cos(math.radians(tilt))) / 2
        cell = (ta if ta is not None else 25) + plane * 25 / 800
        out.append(max(0.0, kwp * plane / 1000 * (1 - 0.0038 * (cell - 25)) * 0.86))
    return out


def solar_hours(ae: Any) -> tuple[list[datetime], list[float], str]:
    """The expected solar output for today and tomorrow, hour by hour.

    Args:
        ae (Any): Aeolus.

    Returns:
        tuple[list[datetime], list[float], str]: Hours, kWh, and what the estimate rests on.

    Raises:
        ValueError: Without the size of the system.
    """
    from datetime import timezone

    from modules.aeolus.analytics import Meters
    s = ae.config.get("solar") or {}
    if not s.get("kwp"):
        raise ValueError("How large are your panels? Set aeolus.solar in the configuration, such as {kwp: 3, tilt: 18, facing: 180}")
    lat, lon = place(ae)
    w = ahead(lat, lon, "direct_normal_irradiance,diffuse_radiation,temperature_2m")
    hours = [datetime.fromisoformat(t) for t in w["time"]]
    # Open-Meteo gives the average of the hour before each time; the middle of that hour counts.
    utc = [(t - timedelta(minutes=30)).astimezone(timezone.utc).replace(tzinfo=None) for t in hours]
    kwh = panels(lat, lon, utc, w["direct_normal_irradiance"], w["diffuse_radiation"], w["temperature_2m"], float(s["kwp"]), float(s.get("tilt", abs(lat) * 0.9)), float(s.get("facing", 180 if lat >= 0 else 0)))
    hours = [t - timedelta(hours=1) for t in hours]
    note, b, now = "", book("aeolus"), ae._clock()
    for d in {t.date() for t in hours}:
        if d == now.date() + timedelta(days=1) or b.one("sun", d.isoformat()) is None:
            b.put("sun", d.isoformat(), kwh=round(sum(k for t, k in zip(hours, kwh) if t.date() == d), 3))
    m = Meters(ae.store, ae.home, ae.devices() if not ae._empty() else [])
    if meter := m.role("solar"):
        ratio = []
        for r in b.all("sun")[-21:]:
            day = datetime.fromisoformat(r["name"])
            if day.date() < now.date() and r["kwh"] > 0.5 and (got := m.used(meter, day.timestamp(), (day + timedelta(days=1)).timestamp())):
                ratio.append(got / r["kwh"])
        if len(ratio) >= 5:
            k = max(0.3, min(1.5, statistics.median(ratio)))
            kwh = [x * k for x in kwh]
            note = f"corrected by what your panels really gave on {plural(len(ratio), 'day')} ({k:.0%} of the calculation)"
    return hours, kwh, note or "calculated from the weather forecast and the size of your panels; after five days with a solar meter I correct it by what they really give"


@SKILLS.add("aeolus_solar_forecast", r"(?:how much|what)(?: power| electricity| energy)? will (?:my |the )?(?:solar(?: panels| system)?|panels|pv) (?:give|make|produce|generate)(?: (?:today|tomorrow))?", r"(?:show (?:me )?(?:the )?)?solar forecast(?: (?:for )?(?:today|tomorrow))?")
def solar_forecast(ae: Any, text: str, m: dict) -> tuple[str, dict]:
    """What the solar panels will give today and tomorrow.

    Say, for example: "how much will my solar panels make tomorrow".

    Args:
        ae (Any): Aeolus.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The forecast with the best hours.
    """
    hours, kwh, note = solar_hours(ae)
    out, data = [], {}
    for i, d in enumerate(sorted({t.date() for t in hours if t.date() >= ae._clock().date()})[:2]):
        rows = [(t, k) for t, k in zip(hours, kwh) if t.date() == d]
        top = max(rows, key=lambda x: x[1])
        good = [t.hour for t, k in rows if k > 0.6 * top[1] and k > 0]
        out.append(f"{('Today', 'Tomorrow')[i]}: about {sum(k for _, k in rows):.1f} kWh, best from {min(good):02d}:00 to {max(good) + 1:02d}:00, up to {top[1]:.1f} kW." if good else f"{('Today', 'Tomorrow')[i]}: almost nothing.")
        data[d.isoformat()] = round(sum(k for _, k in rows), 2)
    return "\n".join(out) + f"\nIt is {note}.", data


def prices(ae: Any, hours: list[datetime]) -> list[float]:
    """The price of a unit in each hour.

    Args:
        ae (Any): Aeolus.
        hours (list[datetime]): The hours in question.

    Returns:
        list[float]: Prices; the same for every hour unless ``aeolus.time_tariff`` gives times.
    """
    t = ae._tariff()
    flat = float(t) if isinstance(t, (int, float)) else float(t[-1][1]) if t else 8.0
    out = []
    for h in hours:
        p = flat
        for r in ae.config.get("time_tariff") or []:
            a, b = int(str(r["from"]).split(":")[0]), int(str(r["to"]).split(":")[0])
            if a <= h.hour < b if a < b else h.hour >= a or h.hour < b:
                p = float(r["price"])
        out.append(p)
    return out


def usual(ae: Any, hours: list[datetime]) -> Optional[list[float]]:
    """What the house usually uses in each hour.

    Args:
        ae (Any): Aeolus.
        hours (list[datetime]): The hours in question.

    Returns:
        Optional[list[float]]: kWh; None without a meter.
    """
    from modules.aeolus.analytics import Meters
    m = Meters(ae.store, ae.home, ae.devices())
    main = m.role("electricity")
    by = m.hourly(main, ae._clock().timestamp() - 21 * 86400) if main else {}
    return [max(0.0, by.get(h.hour, statistics.mean(by.values()))) for h in hours] if len(by) >= 18 else None


def battery(load: list[float], solar: list[float], price: list[float], size: float, power: float, start: float, sell: float = 0.0, keep: float = 0.1, loss: float = 0.1) -> dict:
    """The cheapest way to use a battery, by linear programming.

    Args:
        load (list[float]): kWh used in each hour.
        solar (list[float]): kWh from the panels.
        price (list[float]): Price of a unit from the grid.
        size (float): Capacity in kWh.
        power (float): Largest charging and discharging power in kW.
        start (float): Charge now, 0 to 1.
        sell (float): What the grid pays for a unit. Defaults to ``0.0``.
        keep (float): Share kept as reserve. Defaults to ``0.1``.
        loss (float): Lost over charge and discharge together. Defaults to ``0.1``.

    Returns:
        dict: ``charge``, ``give``, ``level``, ``cost`` and ``without`` (the cost with no battery).

    Raises:
        ValueError: When there is no such plan.
    """
    from scipy.optimize import linprog
    n, eff = len(load), math.sqrt(1 - loss)
    # Unknowns in each hour: bought, sold, charged, given.
    c = np.concatenate([price, [-sell] * n, [1e-4] * n, [1e-4] * n])
    eye, low = np.eye(n), np.tril(np.ones((n, n)))
    a_eq, b_eq = np.hstack([eye, -eye, -eye, eye]), np.array(load) - np.array(solar)
    level = np.hstack([np.zeros((n, 2 * n)), low * eff, -low / eff])
    first = min(max(start, keep), 1) * size
    end = np.zeros(4 * n) - level[-1]                                       # don't leave it emptier than it was
    r = linprog(c, np.vstack([level, -level, end]), np.concatenate([np.full(n, size - first), np.full(n, first - keep * size), [0]]), a_eq, b_eq, bounds=[(0, None)] * (2 * n) + [(0, power)] * (2 * n), method="highs")
    if not r.success:
        raise ValueError("I found no plan that fits the battery's limits")
    x = r.x
    return {"charge": x[2 * n:3 * n], "give": x[3 * n:], "level": (first + low @ (x[2 * n:3 * n] * eff - x[3 * n:] / eff)) / size, "cost": float(np.dot(price, x[:n]) - sell * x[n:2 * n].sum()), "without": float(sum(p * max(0, q - s) - sell * max(0, s - q) for p, q, s in zip(price, load, solar)))}


@SKILLS.add("aeolus_battery_plan", r"(?:when should i|plan (?:when to|how to)|how should i|make a plan to) (?:charge|use) (?:my |the )?(?:home |house )?battery(?: (?:today|tomorrow))?", r"(?:make a |show (?:me )?(?:the )?)?battery plan(?: (?:for )?(?:today|tomorrow))?")
def battery_plan(ae: Any, text: str, m: dict) -> tuple[str, dict]:
    """When to charge and use the house battery at the lowest cost.

    Say, for example: "make a battery plan".

    Args:
        ae (Any): Aeolus.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The plan for the next 24 hours.

    Raises:
        ValueError: Without a battery or usage.
    """
    from modules.aeolus.analytics import Meters
    b = ae.config.get("battery") or {}
    if not b.get("kwh"):
        raise ValueError("How large is your battery? Set aeolus.battery in the configuration, such as {kwh: 5, kw: 2.5}")
    now = ae._clock().replace(minute=0, second=0, microsecond=0)
    hours = [now + timedelta(hours=i) for i in range(24)]
    load = usual(ae, hours)
    if load is None:
        raise ValueError("I need the readings of a meter for the whole house over some days to know what you use")
    try:
        h, k, _ = solar_hours(ae)
        by = dict(zip(h, k))
    except ValueError:
        by = {}
    solar, price = [by.get(t, 0.0) for t in hours], prices(ae, hours)
    d = Meters(ae.store, ae.home, ae.devices()).role("battery")
    start = (d.number / 100) if d and d.number is not None else 0.5
    r = battery(load, solar, price, float(b["kwh"]), float(b.get("kw") or b["kwh"] / 2), start, float(b.get("sell") or 0))
    cur = ae.config.get("currency", "₹")

    def spans(v: Any) -> list[str]:
        """Runs of hours in which something happens.

        Args:
            v (Any): kWh in each hour.

        Returns:
            list[str]: Such as "10:00 to 14:00 (3.2 kWh)".
        """
        out, i = [], 0
        while i < 24:
            if v[i] > 0.05:
                j = i
                while j < 24 and v[j] > 0.05:
                    j += 1
                out.append(f"{hours[i]:%H:%M} to {hours[j - 1] + timedelta(hours=1):%H:%M} ({sum(v[i:j]):.1f} kWh)")
                i = j
            i += 1
        return out
    save = r["without"] - r["cost"]
    if save < 0.5:
        return f"With one price all day{' and no spare solar power' if not sum(solar) else ''}, moving electricity through the battery saves nothing; keep it full for power cuts.", {"saves": save}
    return f"Charge {listed(spans(r['charge'])) or 'not at all'}.\nUse it {listed(spans(r['give'])) or 'not at all'}.\nThat costs about {cur}{r['cost']:.0f} instead of {cur}{r['without']:.0f} for the next 24 hours, starting at {start:.0%}{'' if d else ' (assumed)'} and keeping 10% in reserve. It counts 10% lost in the battery, but not its wear.", {"cost": r["cost"], "without": r["without"], "level": [float(x) for x in r["level"]]}


_LOADS = {"washing machine": (2, 1.0), "dishwasher": (2, 1.2), "dryer": (2, 2.5), "water heater": (1, 2.0), "geyser": (1, 2.0), "ev": (6, 10.0), "car": (6, 10.0), "scooter": (4, 2.5), "pump": (1, 0.75), "motor": (1, 0.75), "iron": (1, 1.0), "oven": (1, 1.5)}


@SKILLS.add("aeolus_best_time", rf"(?:when (?:should|do) i (?:run|start|charge|use|switch on|turn on)|(?:what(?:'s| is) the )?(?:best|cheapest) time (?:to|for) (?:run|charge|use|start|running|charging)?) ?(?:the |my )?(?P<w>{'|'.join(_LOADS)})\b(?:.*?(?:before|by|until) (?P<by>\d{{1,2}}(?::\d\d)?\s*(?:am|pm)?))?.*")
def best_time(ae: Any, text: str, m: dict) -> tuple[str, dict]:
    """The cheapest hours for a machine, from the prices and the sun.

    Say, for example: "when should i run the washing machine".

    Args:
        ae (Any): Aeolus.
        text (str): The request.
        m (dict): ``w`` and ``by``.

    Returns:
        tuple[str, dict]: When to start.

    Raises:
        ValueError: When the time is too short.
    """
    w = m["w"].lower()
    run, kwh = _LOADS[w]
    now = ae._clock()
    start = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    end = start + timedelta(hours=24)
    if m.get("by") and (c := re.match(r"(\d{1,2})(?::(\d\d))?\s*(am|pm)?", m["by"], re.I)):
        h = int(c[1]) % 12 + 12 * (c[3].lower() == "pm") if c[3] else int(c[1])
        end = now.replace(hour=h % 24, minute=0, second=0, microsecond=0)
        end += timedelta(days=end <= now)
    hours = [start + timedelta(hours=i) for i in range(int((end - start).total_seconds() // 3600))]
    if len(hours) < run:
        raise ValueError(f"A {w} needs about {plural(run, 'hour')}, and there isn't that much time")
    price, load = prices(ae, hours), (usual(ae, hours) if not ae._empty() else None) or [0.3] * len(hours)
    try:
        h_, k_, _ = solar_hours(ae)
        by = dict(zip(h_, k_))
    except ValueError:
        by = {}
    each = kwh / run
    sums = [(sum(price[i + j] * max(0.0, each - max(0.0, by.get(hours[i + j], 0) - load[i + j])) for j in range(run)), i) for i in range(len(hours) - run + 1)]
    best, i = min(sums)
    worst, cur = max(sums)[0], ae.config.get("currency", "₹")
    if worst - best < 0.5:
        return f"It makes no difference: it costs about {cur}{best:.0f} at any time until then{', because the sun covers it' if best < 0.5 else ''}." + ("" if ae.config.get("time_tariff") else " If you pay by time of day, set aeolus.time_tariff in the configuration."), {"saves": 0}
    return f"Start the {w.upper() if w == 'ev' else w} at {hours[i]:%H:%M}{' tomorrow' if hours[i].date() > now.date() else ''}. It costs about {cur}{best:.0f} then and up to {cur}{worst:.0f} at other times" + (", because the sun covers part of it" if any(by.get(hours[i + j], 0) > load[i + j] for j in range(run)) else "") + f". I assumed {kwh:g} kWh over {plural(run, 'hour')}.", {"start": hours[i].isoformat(), "cost": best, "worst": worst}


def cooling(model: dict, start: float, outside: list[float], want: list[Optional[float]], price: list[float], kw: float, band: float = 0.7) -> dict:
    """The cheapest hours to run an AC or heater, by linear programming on the learned room.

    Args:
        model (dict): From ``thermal``.
        start (float): Temperature now.
        outside (list[float]): Outdoor temperature in each hour.
        want (list[Optional[float]]): The temperature wanted in each hour, or None when nobody is there.
        price (list[float]): Price of a unit.
        kw (float): Power when running.
        band (float): Allowed difference. Defaults to ``0.7``.

    Returns:
        dict: ``on`` (share of each hour), ``temp``, ``cost`` and ``miss`` (largest shortfall).
    """
    from scipy.optimize import linprog
    n, a = len(outside), math.exp(-model["leak"])
    gain, sign = model["pull"] / model["leak"] * (1 - a), 1 if model["pull"] < 0 else -1
    free, x = [], start
    for o in outside:
        x = x * a + (o + model["rest"]) * (1 - a)
        free.append(x)
    act = np.array([[gain * a ** (i - j) if j <= i else 0.0 for j in range(n)] for i in range(n)])
    rows, lim = [], []
    for i, w in enumerate(want):
        if w is None:
            continue
        slack = np.zeros(n)
        slack[i] = -1
        rows.append(np.concatenate([sign * act[i], slack]))
        lim.append(sign * (w - free[i]) + band)
    c = np.concatenate([np.array(price) * kw, np.full(n, 1000.0)])
    r = linprog(c, np.array(rows) if rows else None, lim if rows else None, bounds=[(0, 1)] * n + [(0, None)] * n, method="highs")
    on = r.x[:n]
    return {"on": on, "temp": np.array(free) + act @ on, "cost": float(np.dot(price, on) * kw), "miss": float(r.x[n:].max())}


@SKILLS.add("aeolus_climate_plan", r"(?:plan|make a plan for) (?:the )?(?:cooling|heating|ac|air ?con(?:ditioning)?|temperature)(?: of| in| for)? (?:the |my )?(?P<r>[\w ]+?) (?:to|at) (?P<t>\d+(?:\.\d+)?)\s*(?:°|degrees?)?\s*c? from (?P<a>\d{1,2}(?::\d\d)?\s*(?:am|pm)?) (?:to|until) (?P<b>\d{1,2}(?::\d\d)?\s*(?:am|pm)?)")
def climate_plan(ae: Any, text: str, m: dict) -> tuple[str, dict]:
    """When to run the AC so that a room is right when you are there, at the lowest cost.

    Say, for example: "plan the cooling of the bedroom to 24 from 22:00 to 6:00".

    Args:
        ae (Any): Aeolus.
        text (str): The request.
        m (dict): ``r``, ``t``, ``a`` and ``b``.

    Returns:
        tuple[str, dict]: When to run the AC so that a room is right when you are there, at the
            lowest cost.
    """
    from modules.aeolus.skills import preheat
    _need(ae)

    def hour(s: str) -> int:
        """An hour of the day.

        Args:
            s (str): Such as "9 pm".

        Returns:
            int: 0 to 23.
        """
        c = re.match(r"(\d{1,2})(?::\d\d)?\s*(am|pm)?", s, re.I)
        return (int(c[1]) % 12 + 12 * (c[2].lower() == "pm") if c[2] else int(c[1])) % 24           # type: ignore[index]
    said, model = preheat(ae, text, {"r": m["r"], "t": m["t"]})
    if "leak" not in model:
        raise ValueError(said)
    now = ae._clock().replace(minute=0, second=0, microsecond=0)
    hours = [now + timedelta(hours=i) for i in range(24)]
    a, b = hour(m["a"]), hour(m["b"])
    want = [float(m["t"]) if (a <= h.hour < b if a < b else h.hour >= a or h.hour < b) else None for h in hours]
    house = [d for d in ae.devices() if d.kind == "sensor" and d.cls == "temperature" and d.number is not None]
    room = next(d for d in house if m["r"].lower() in f"{d.room} {d.name}".lower())
    out = next((d for d in house if re.search(r"outside|outdoor", f"{d.name} {d.room}", re.I)), None)
    try:
        w = ahead(*place(ae), "temperature_2m")
        by = {datetime.fromisoformat(t): v for t, v in zip(w["time"], w["temperature_2m"])}
        outside = [by.get(h, 28.0) for h in hours]
    except ValueError:
        outside = [out.number if out else 0.0] * 24
    if out is None:                                                          # the room was learned without an outdoor sensor
        outside = [0.0] * 24
    kw = float((ae.config.get("ac_watts") or 1500)) / 1000
    price = prices(ae, hours)
    r = cooling(model, float(room.number), outside, want, price, kw)          # type: ignore[arg-type]
    runs = [f"{h:%H:%M} ({x:.0%} of the hour)" for h, x in zip(hours, r["on"]) if x > 0.05]
    allday = cooling(model, float(room.number), outside, [float(m["t"])] * 24, price, kw)["cost"]          # type: ignore[arg-type]
    cur = ae.config.get("currency", "₹")
    return (f"Run it at {listed(runs)}." if runs else "It needn't run at all.") + f" That costs about {cur}{r['cost']:.0f}, against {cur}{allday:.0f} for keeping {m['t']}° all day." + (f" It would still be off by up to {r['miss'] + 0.7:.1f}° at the hottest time." if r["miss"] > 0.3 else "") + " I plan with what I learned about the room; I don't switch anything by myself.", {"on": [float(x) for x in r["on"]], "temp": [float(x) for x in r["temp"]], "cost": r["cost"]}


def edges(points: list[tuple[float, float]], least: float = 80.0) -> list[dict]:
    """Machines seen in the total: jumps up paired with the matching jump down.

    Args:
        points (list[tuple[float, float]]): Seconds and watts, closely spaced.
        least (float): The smallest jump that counts. Defaults to ``80.0``.

    Returns:
        list[dict]: ``at``, ``watts`` and ``hours``.
    """
    steps, i = [], 1
    while i < len(points):
        if points[i][0] - points[i - 1][0] > 900:
            i += 1
            continue
        base, j = points[i - 1][1], i
        while j + 1 < len(points) and abs(points[j + 1][1] - points[j][1]) > least / 2 and points[j + 1][0] - points[j][0] < 300 and (points[j + 1][1] - points[j][1]) * (points[j][1] - base) > 0:
            j += 1
        d = points[j][1] - base
        if abs(d) >= least:
            steps.append((points[i][0], d))
        i = j + 1
    out, open_ = [], []
    for t, d in steps:
        if d > 0:
            open_.append((t, d))
            continue
        near = [(abs(-d - w) / w, k) for k, (t0, w) in enumerate(open_) if abs(-d - w) <= max(60, 0.15 * w) and t - t0 < 12 * 3600]
        if near:
            t0, w = open_.pop(min(near)[1])
            out.append({"at": t0, "watts": (w - d) / 2, "hours": (t - t0) / 3600})
    return out


@SKILLS.add("aeolus_breakdown", r"(?:break down|split|what makes up|disaggregate) (?:my |the )?(?:electricity|power|energy)(?: (?:use|usage|bill|consumption))?(?: (?:by|into) (?:machine|appliance|device)s?)?", r"(?:which|what) (?:appliances?|machines?) (?:used|drew|ran)(?: .*)?")
def breakdown(ae: Any, text: str, m: dict) -> tuple[str, dict]:
    """Which machines ran, read out of the total power.

    Say, for example: "break down my electricity use by appliance".

    Args:
        ae (Any): Aeolus.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: Groups of similar runs with a guess what they are.

    Raises:
        ValueError: Without a power meter that reports often.
    """
    from modules.aeolus.analytics import Meters
    devices = _need(ae)
    main = Meters(ae.store, ae.home, devices).role("electricity")
    power = main if main and (main.cls == "power" or main.unit.lower() in ("w", "kw")) else next((d for d in devices if d.kind == "sensor" and d.cls == "power" and re.search(r"total|main|grid|house|home", d.name, re.I)), None)
    if power is None:
        raise ValueError("For that I need a meter that reports the power of the whole house in watts, not only the units")
    rows = ae.store.readings(ae.home, power.id, ae._clock().timestamp() - 7 * 86400)
    if len(rows) < 200 or statistics.median(b[0] - a[0] for a, b in zip(rows, rows[1:])) > 120:
        raise ValueError("The meter reports too seldom. At least one reading a minute is needed to see single machines")
    k = 1000 if power.unit.lower() == "kw" else 1
    runs = edges([(t, v * k) for t, v in rows])
    if not runs:
        raise ValueError("I can't make out single machines in the readings")
    groups: list[list[dict]] = []
    for r in sorted(runs, key=lambda r: r["watts"]):
        if groups and r["watts"] <= 1.15 * statistics.mean(x["watts"] for x in groups[-1]) + 20:
            groups[-1].append(r)
        else:
            groups.append([r])

    def name(g: list[dict]) -> str:
        """What a group probably is.

        Args:
            g (list[dict]): The runs.

        Returns:
            str: The guess.
        """
        w, h, n = statistics.mean(r["watts"] for r in g), statistics.median(r["hours"] for r in g), len(g)
        if w < 250 and n > 30 and h < 1:
            return "probably the fridge"
        if w > 1500 and h < 0.7:
            return "probably a geyser, kettle or iron"
        if 700 <= w <= 2200 and h >= 0.7 or 700 <= w <= 2200 and n > 25:
            return "probably an AC"
        if 500 <= w <= 1300 and h < 0.4:
            return "a mixer, microwave or pump"
        return "unknown"
    data = sorted(({"watts": statistics.mean(r["watts"] for r in g), "runs": len(g), "kwh": sum(r["watts"] * r["hours"] for r in g) / 1000, "guess": name(g)} for g in groups), key=lambda x: -x["kwh"])
    used = Meters(ae.store, ae.home, devices).used(power, ae._clock().timestamp() - 7 * 86400) or 0
    seen = sum(d["kwh"] for d in data)
    return "Seen in the total power of the last 7 days:\n" + "\n".join(f"- {d['watts']:.0f} W, {plural(d['runs'], 'run')}, {d['kwh']:.1f} kWh: {d['guess']}" for d in data[:8] if d["kwh"] >= 0.1) + (f"\nThat explains {min(1, seen / used):.0%} of the {used:.0f} kWh; the rest runs all the time or changes slowly." if used else "") + "\nThese are guesses from size and rhythm. A plug that measures power tells you for sure.", {"groups": data, "total": used}


def cycles(points: list[tuple[float, float]], on: float) -> list[dict]:
    """Single runs of one machine.

    Args:
        points (list[tuple[float, float]]): Seconds and watts.
        on (float): The power above which it runs.

    Returns:
        list[dict]: ``at``, ``hours``, ``kwh`` and ``peak``.
    """
    out: list[dict] = []
    cur: list[tuple[float, float]] = []
    for t, w in points:
        if w > on and (not cur or t - cur[-1][0] < 1800):
            cur.append((t, w))
        elif cur:
            if len(cur) > 1:
                e = sum((a[1] + b[1]) / 2 * (b[0] - a[0]) for a, b in zip(cur, cur[1:])) / 3.6e6
                out.append({"at": cur[0][0], "hours": (cur[-1][0] - cur[0][0]) / 3600, "kwh": e, "peak": max(x[1] for x in cur)})
            cur = [(t, w)] if w > on else []
    return out


@SKILLS.add("aeolus_appliance_health", r"(?:are|is) (?:any of )?(?:my |the )?(?:appliances|machines|(?P<n>[\w ]+?)) (?:working (?:properly|normally|fine)|behaving (?:oddly|strangely|normally)|failing|about to fail|using more power than (?:usual|normal))", r"check (?:my |the )?(?:appliances|machines)")
def appliance_health(ae: Any, text: str, m: dict) -> tuple[str, dict]:
    """Machines that run longer, more often or stronger than they used to.

    Say, for example: "are my appliances working properly".

    Args:
        ae (Any): Aeolus.
        text (str): The request.
        m (dict): ``n``, one machine.

    Returns:
        tuple[str, dict]: The findings.

    Raises:
        ValueError: Without measured machines.
    """
    from modules.aeolus.analytics import Meters
    devices, now = _need(ae), ae._clock().timestamp()
    out, seen, m_ = [], 0, Meters(ae.store, ae.home, devices)
    skip = {d.id for d in (m_.role("electricity"), m_.role("solar")) if d}
    for d in devices:
        if d.id in skip or d.kind != "sensor" or d.cls != "power" or d.number is None or m.get("n") and m["n"].lower() not in f"{d.name} {d.room}".lower():
            continue
        rows = [(t, v * (1000 if d.unit.lower() == "kw" else 1)) for t, v in ae.store.readings(ae.home, d.id, now - 60 * 86400)]
        if len(rows) < 100:
            continue
        top = float(np.percentile([v for _, v in rows], 95))
        runs = cycles(rows, max(5.0, 0.3 * top))
        new, old = [r for r in runs if r["at"] > now - 7 * 86400], [r for r in runs if r["at"] <= now - 7 * 86400]
        if len(old) < 10 or len(new) < 3:
            continue
        seen += 1
        days = max(1.0, (now - 7 * 86400 - old[0]["at"]) / 86400)
        said = []
        for k, word in (("hours", "runs last"), ("kwh", "runs use"), ("peak", "peak power is")):
            a, b = [r[k] for r in old], [r[k] for r in new]
            mid = statistics.median(a)
            mad = statistics.median(abs(x - mid) for x in a) * 1.4826 or 0.05 * mid
            now_ = statistics.median(b)
            if abs(now_ - mid) > 3 * mad and abs(now_ - mid) > 0.25 * mid:
                said.append(f"{word} {now_ / mid - 1:+.0%} against before")
        rate = len(new) / 7 / (len(old) / days)
        if rate > 1.5 or rate < 0.5:
            said.append(f"it starts {rate:.1f} times as often")
        if said:
            tip = " For a fridge that often means a dirty condenser, a worn door seal or low refrigerant." if re.search(r"fridge|refrigerator|freezer", d.name, re.I) else " For an AC, clean the filter first." if re.search(r"\bac\b|air ?con", d.name, re.I) else ""
            out.append(f"- {d.name}: {'; '.join(said)}.{tip}")
    if not seen:
        raise ValueError("I need a few weeks of power readings of a single machine, from a plug that measures")
    return (f"{plural(len(out), 'machine')} changed in the last week:\n" + "\n".join(out) + "\nA change in weather or use can also be the reason." if out else f"All {seen} measured machines run as they used to."), {"checked": seen, "changed": len(out)}


@SKILLS.add("aeolus_air_advice", r"(?:should i|is it (?:a )?(?:good|bad)(?: time| idea)? to) open (?:the |a )?windows?(?: now)?", r"(?:how (?:can|do) i|help me) (?:improve|get better) (?:the )?(?:indoor )?air(?: quality)?(?: (?:at home|inside|in here|in the house))?", r"should i (?:turn on|run|use) the (?:air )?purifier(?: now)?")
def air_advice(ae: Any, text: str, m: dict) -> tuple[str, dict]:
    """Whether to open a window or run a purifier, from the air inside and outside.

    Say, for example: "should i open the window".

    Args:
        ae (Any): Aeolus.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The text to say, and the data behind it.

    Raises:
        ValueError: When nothing measures the air.
    """
    devices = _need(ae)
    inside: dict[str, tuple[float, str]] = {}
    outside: dict[str, float] = {}
    for d in devices:
        if d.kind == "sensor" and d.number is not None and d.cls in ("pm25", "carbon_dioxide", "humidity", "temperature"):
            if re.search(r"outside|outdoor|balcony|terrace", f"{d.name} {d.room}", re.I):
                outside[d.cls] = d.number
            elif d.cls not in inside or d.number > inside[d.cls][0]:
                inside[d.cls] = (d.number, d.room or d.name)
    if "pm25" not in outside:
        try:
            lat, lon = place(ae)
            with opener(urllib.request.Request(f"https://air-quality-api.open-meteo.com/v1/air-quality?latitude={lat}&longitude={lon}&current=pm2_5", headers={"User-Agent": "Hestia/1"}), timeout=10) as r:
                outside["pm25"] = float(json.loads(r.read().decode())["current"]["pm2_5"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if not inside:
        raise ValueError("No sensor in the house measures the air. One for CO2 and fine dust (PM2.5) is enough")
    co2, dust, o = inside.get("carbon_dioxide"), inside.get("pm25"), outside.get("pm25")
    said = []
    if co2:
        said.append(f"CO2 is {co2[0]:.0f} ppm in the {co2[1]}" + (", which is stuffy" if co2[0] > 1000 else ", which is fine"))
    if dust:
        said.append(f"fine dust inside is {dust[0]:.0f} µg/m³")
    if o is not None:
        said.append(f"fine dust outside is {o:.0f} µg/m³")
    stuffy = bool(co2 and co2[0] > 1000)
    dirty = o is not None and o > 35 and o > (dust[0] if dust else 0)
    if o is None:
        do = "Open a window for ten minutes" + ("." if stuffy else " if the air outside is clean; I can't see how it is.")
    elif stuffy and dirty:
        do = "Open a window for only five to ten minutes, then close it and run a purifier: you need fresh air, but the air outside is dusty."
    elif dirty:
        do = "Keep the windows closed" + (" and run the purifier." if dust and dust[0] > 25 else ".")
    elif stuffy or dust and dust[0] > o + 5:
        do = "Yes, open the windows; the air outside is better."
    else:
        do = "The air is fine as it is; you may open the windows."
    hot = "temperature" in outside and "temperature" in inside and outside["temperature"] > inside["temperature"][0] + 3
    return do + (" It is hotter outside, so keep it short." if hot and do.startswith("Yes") else "") + " " + "; ".join(said)[:1].upper() + "; ".join(said)[1:] + ".", {"inside": {k: v[0] for k, v in inside.items()}, "outside": outside}


@SKILLS.add("aeolus_home_map", r"(?:show|draw|make)(?: me)? (?:a |the )?(?:map|model|digital twin|floor ?plan|plan) of (?:my |the )?(?:house|home|flat)", r"(?P<d>.+?) is (?:next to|connected to|beside) (?:the )?(?P<e>.+? room|kitchen|hall|bathroom|balcony|bedroom|study) in (?:my |the )?(?:house|home|flat)")
def home_map(ae: Any, text: str, m: dict) -> tuple[str, dict]:
    """The rooms with what is in them, what they measure now, and what is missing.

    Say, for example: "show me a map of my house".

    Args:
        ae (Any): Aeolus.
        text (str): The request.
        m (dict): ``d`` and ``e``, two rooms that touch.

    Returns:
        tuple[str, dict]: The model of the house.
    """
    b = book("aeolus")
    if m.get("d"):
        x, y = sorted(re.sub(r"^(?:the|my) ", "", s.strip().lower()) for s in (m["d"], m["e"]))
        b.put("beside", f"{x} | {y}")
        return f"Noted: {x} and {y} are next to each other.", {}
    devices = _need(ae)
    rooms: dict[str, list] = defaultdict(list)
    for d in devices:
        rooms[d.room or "no room yet"].append(d)
    beside = defaultdict(list)
    for r in b.all("beside"):
        x, y = r["name"].split(" | ")
        beside[x].append(y)
        beside[y].append(x)
    out, data = [], {}
    for r, ds in sorted(rooms.items(), key=lambda x: (x[0] == "no room yet", x[0])):
        got = [f"{d.number:g}{d.unit if d.unit.startswith(('°', '%')) else ' ' + d.unit} {d.cls.replace('_', ' ')}" for d in ds if d.kind == "sensor" and d.number is not None and d.cls in ("temperature", "humidity", "carbon_dioxide", "pm25", "illuminance")]
        on = [d.name for d in ds if d.kind in ("light", "switch", "climate", "fan", "media_player", "cover", "lock") and d.state in ("on", "open", "unlocked", "cool", "heat", "playing")]
        have = [d.name for d in ds if d.kind not in ("sensor", "binary_sensor")]
        out.append(f"- {r}: {listed(have[:6]) or 'no devices to switch'}" + (f"; {', '.join(got[:4])}" if got else "") + (f"; on now: {listed(on[:5])}" if on else "") + (f"; next to {listed(beside[r.lower()])}" if beside.get(r.lower()) else ""))
        data[r] = {"devices": [d.id for d in ds], "beside": beside.get(r.lower(), []), "on": on}
    return f"{plural(len([r for r in rooms if r != 'no room yet']), 'room')}, {plural(len(devices), 'device')}:\n" + "\n".join(out) + ("\nTell me what touches what, like \"the kitchen is next to the hall in my house\"." if not beside else ""), {"rooms": data}
