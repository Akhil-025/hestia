"""
modules/aeolus/analytics.py

Works things out from what the house recorded: electricity and water used, cost, busy hours, habits worth automating,
unusual use, and devices that look like they need attention. Arithmetic only; no language model.
"""
from __future__ import annotations

import re
import statistics
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Optional

from modules.aeolus.automation import _ON
from modules.aeolus.bridge import Device
from modules.aeolus.store import HomeStore

_TO_KWH = {"wh": 0.001, "kwh": 1.0, "mwh": 1000.0}
_TO_LITRES = {"l": 1.0, "m³": 1000.0, "m3": 1000.0, "gal": 3.785, "ft³": 28.317, "ml": 0.001}


def day_start(days_ago: int = 0, now: Optional[datetime] = None) -> float:
    """Midnight of a day.

    Args:
        days_ago (int): 0 for today. Defaults to ``0``.
        now (Optional[datetime]): The time. Optional.

    Returns:
        float: Seconds since 1970.
    """
    n = now or datetime.now()
    return (n.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=days_ago)).timestamp()


def grown(points: list[tuple[float, float]]) -> float:
    """How much a counter rose. A counter that went back to zero starts again from there.

    Args:
        points (list[tuple[float, float]]): Time and reading, oldest first.

    Returns:
        float: The rise.
    """
    total = 0.0
    for (_, a), (_, b) in zip(points, points[1:]):
        total += b - a if b >= a else b if b < a * 0.5 else 0.0
    return total


def integral(points: list[tuple[float, float]], longest: float = 1800.0) -> float:
    """Energy from power readings. Gaps longer than *longest* count only that long, so an outage isn't filled in.

    Args:
        points (list[tuple[float, float]]): Time and watts, oldest first.
        longest (float): Seconds. Defaults to ``1800.0``.

    Returns:
        float: Kilowatt-hours.
    """
    return sum((a + b) / 2 * min(t2 - t1, longest) for (t1, a), (t2, b) in zip(points, points[1:])) / 3_600_000


class Meters:
    """Electricity and water, from the best source each device offers."""

    def __init__(self, store: HomeStore, home: str, devices: list[Device]) -> None:
        """Look at one property.

        Args:
            store (HomeStore): The records.
            home (str): The property.
            devices (list[Device]): Its devices now.
        """
        self.store, self.home, self.devices = store, home, devices

    def role(self, what: str) -> Optional[Device]:
        """The sensor that measures the whole house, solar, a battery, water or a tank.

        Args:
            what (str): ``electricity``, ``solar``, ``battery``, ``water`` or ``tank``.

        Returns:
            Optional[Device]: The one you chose, else the one whose name says so.
        """
        chosen = self.store.setting(self.home, f"meter:{what}")
        by_id = {d.id: d for d in self.devices}
        if chosen in by_id:
            return by_id[chosen]
        rx, cls = {"electricity": (r"\b(?:total|main|mains|grid|house|home|smart meter|electricity)\b", ("energy", "power")), "solar": (r"\bsolar|\bpv\b", ("energy", "power")),
                   "battery": (r"\b(?:powerwall|home battery|inverter battery|battery storage|house battery)\b", ("battery",)), "water": (r"\bwater\b", ("water", "volume", "volume_flow_rate")),
                   "tank": (r"\btank\b", None)}[what]
        rows = [d for d in self.devices if d.kind == "sensor" and d.number is not None and re.search(rx, d.name, re.I) and (cls is None or d.cls in cls)]
        rows.sort(key=lambda d: (("energy", "water", "battery", "power").index(d.cls) if d.cls in ("energy", "water", "battery", "power") else 9))
        return rows[0] if rows else None

    def _span(self, d: Device, since: float, until: float) -> list[tuple[float, float]]:
        """Readings in a period, with the last one before it so the first hour counts.

        Args:
            d (Device): The device.
            since (float): From.
            until (float): Up to this time.

        Returns:
            list[tuple[float, float]]: The readings.
        """
        rows = self.store.readings(self.home, d.id, since, until + 1)
        prev = self.store.last_before(self.home, d.id, since) if not rows or rows[0][0] > since + 1 else None
        return ([prev] if prev and since - prev[0] < 7200 else []) + rows

    def used(self, d: Device, since: float, until: float = 1e12) -> Optional[float]:
        """What one sensor or device used.

        Args:
            d (Device): The sensor, or a device you added with its wattage.
            since (float): From.
            until (float): Up to this time. Defaults to ``1000000000000.0``.

        Returns:
            Optional[float]: kWh or litres, or None without enough readings.
        """
        if d.watts:
            return self.on_hours(d, since, until) * d.watts / 1000
        rows = self._span(d, since, until)
        if len(rows) < 2:
            return None
        u = d.unit.lower()
        if d.cls == "power" or u in ("w", "kw"):
            return integral(rows) * (1000 if u == "kw" else 1)
        return grown(rows) * (_TO_KWH.get(u) or _TO_LITRES.get(u) or 1.0)

    def on_hours(self, d: Device, since: float, until: float = 1e12) -> float:
        """How long a device was on.

        Args:
            d (Device): The device.
            since (float): From.
            until (float): Up to this time. Defaults to ``1000000000000.0``.

        Returns:
            float: How long a device was on.
        """
        end = min(until, datetime.now().timestamp())
        rows = self.store.changes(self.home, since, d.id, end)
        on = (rows[0]["old"] if rows else d.state) in _ON
        total, last = 0.0, since
        for r in rows:
            total += r["at"] - last if on else 0
            on, last = r["new"] in _ON, r["at"]
        return (total + (max(end - last, 0) if on else 0)) / 3600

    def consumers(self) -> list[tuple[str, str, Device]]:
        """The devices whose electricity can be measured, one source each.

        Returns:
            list[tuple[str, str, Device]]: Name, room and the sensor to read.
        """
        skip = {d.id for d in (self.role("electricity"), self.role("solar")) if d}
        best: dict[str, Device] = {}
        for d in self.devices:
            if d.id in skip or not (d.watts or d.kind == "sensor" and d.cls in ("energy", "power")):
                continue
            base = re.sub(r"\s*\b(?:energy|power|consumption|usage|total|today|current)\b", "", d.name, flags=re.I).strip() or d.name
            if base not in best or d.cls == "energy" and best[base].cls != "energy":
                best[base] = d
        return [(n, d.room, d) for n, d in best.items()]

    def hourly(self, d: Device, since: float) -> dict[int, float]:
        """Average use in each hour of the day.

        Args:
            d (Device): The sensor.
            since (float): From.

        Returns:
            dict[int, float]: Hour -> kWh or litres a day.
        """
        out: dict[int, list[float]] = defaultdict(list)
        t = datetime.fromtimestamp(since).replace(minute=0, second=0, microsecond=0)
        now = datetime.now()
        while t < now:
            v = self.used(d, t.timestamp(), (t + timedelta(hours=1)).timestamp())
            if v is not None:
                out[t.hour].append(v)
            t += timedelta(hours=1)
        return {h: sum(v) / len(v) for h, v in out.items()}


def cost(kwh: float, tariff: Any) -> Optional[float]:
    """What electricity costs.

    Args:
        kwh (float): Units used in the billing period.
        tariff (Any): A price per unit, or slabs as ``[[up_to, price], ...]`` with None for the last limit.

    Returns:
        Optional[float]: The cost, or None without a tariff.
    """
    if not tariff:
        return None
    if isinstance(tariff, (int, float)):
        return kwh * float(tariff)
    total, low = 0.0, 0.0
    for up_to, price in tariff:
        top = float("inf") if up_to is None else float(up_to)
        total += max(0.0, min(kwh, top) - low) * float(price)
        low = top
    return total


def habits(store: HomeStore, home: str, devices: list[Device], now: Optional[datetime] = None) -> list[dict]:
    """Things you switch at about the same time most days, which an automation could do.

    Args:
        store (HomeStore): The records.
        home (str): The property.
        devices (list[Device]): Its devices.
        now (Optional[datetime]): The time. Optional.

    Returns:
        list[dict]: ``device``, ``do``, ``at``, ``days`` and ``seen``, most regular first.
    """
    since, out = day_start(14, now), []
    by: dict[tuple[str, bool], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    names = {d.id: d for d in devices if d.kind in ("light", "switch", "fan", "climate", "water heater", "cover", "humidifier")}
    for c in store.changes(home, since):
        if c["device"] in names and (c["old"] in _ON) != (c["new"] in _ON) and "unavailable" not in (c["old"], c["new"]):
            t = datetime.fromtimestamp(c["at"])
            by[(c["device"], c["new"] in _ON)][t.date().isoformat()].append(t.hour * 60 + t.minute)
    for (dev, on), days in by.items():
        if len(days) < 6:
            continue
        # The minute of the day with the most days that have a change within half an hour of it.
        best = max({m for v in days.values() for m in v}, key=lambda m: sum(any(abs(x - m) <= 30 for x in v) for v in days.values()))
        near = [min(v, key=lambda x: abs(x - best)) for v in days.values() if any(abs(x - best) <= 30 for x in v)]
        if len(near) >= 6 and len(near) >= 0.7 * len(days):
            mid = int(statistics.median(near)) // 5 * 5
            dates = [datetime.fromisoformat(d).weekday() for d, v in days.items() if any(abs(x - best) <= 30 for x in v)]
            out.append({"device": names[dev].name, "do": ("open" if on else "close") if names[dev].kind == "cover" else ("on" if on else "off"), "at": f"{mid // 60:02d}:{mid % 60:02d}",
                        "days": "on weekdays" if max(dates) < 5 else "every day", "seen": len(near), "kind": names[dev].kind})
    return sorted(out, key=lambda x: -x["seen"])


def unusual(meters: Meters, d: Device, what: str, now: Optional[datetime] = None) -> Optional[str]:
    """Whether today's use so far is far above the same part of earlier days.

    Args:
        meters (Meters): The property's meters.
        d (Device): The sensor.
        what (str): Its name in the message.
        now (Optional[datetime]): The time. Optional.

    Returns:
        Optional[str]: The finding, or None. Needs seven earlier days.
    """
    n = now or datetime.now()
    part = n.timestamp() - day_start(0, n)
    if part < 3 * 3600:
        return None
    past = [v for i in range(1, 22) if (v := meters.used(d, day_start(i, n), day_start(i, n) + part)) is not None]
    today = meters.used(d, day_start(0, n), n.timestamp())
    if today is None or len(past) < 7:
        return None
    mean, sd = statistics.mean(past), statistics.stdev(past)
    if today > mean + max(3 * sd, 0.3 * mean) and today - mean > (0.3 if d.unit.lower() not in _TO_LITRES else 20):
        unit = "litres" if d.unit.lower() in _TO_LITRES else "kWh"
        return f"{what} has used {today:.1f} {unit} so far today; by this time it is usually about {mean:.1f}."
    return None


def night_flow(meters: Meters, d: Device, now: Optional[datetime] = None) -> Optional[str]:
    """Whether water ran through every hour of last night, which usually means a leak.

    Args:
        meters (Meters): The property's meters.
        d (Device): The water meter.
        now (Optional[datetime]): The time. Optional.

    Returns:
        Optional[str]: The finding, or None.
    """
    n = now or datetime.now()
    if n.hour < 5:
        return None
    base = day_start(0, n)
    hours = [meters.used(d, base + h * 3600, base + (h + 1) * 3600) for h in (1, 2, 3, 4)]
    if all(v is not None and v > 0.5 for v in hours):
        return f"Water ran in every hour between 1 and 5 last night ({sum(v or 0 for v in hours):.0f} litres). That usually means a leak."
    return None


def failing(store: HomeStore, home: str, devices: list[Device], now: Optional[datetime] = None) -> list[str]:
    """Devices that look like they need attention soon.

    Args:
        store (HomeStore): The records.
        home (str): The property.
        devices (list[Device]): Its devices.
        now (Optional[datetime]): The time. Optional.

    Returns:
        list[str]: One line per device.
    """
    n = (now or datetime.now()).timestamp()
    out = []
    drops: dict[str, int] = defaultdict(int)
    for c in store.changes(home, n - 7 * 86400):
        drops[c["device"]] += c["new"] == "unavailable"
    for d in devices:
        if drops.get(d.id, 0) >= 5:
            out.append(f"{d.name} lost its connection {drops[d.id]} times this week. Move it closer to the hub, or check its power.")
        if d.cls == "battery" and d.kind == "sensor" and d.number is not None:
            rows = store.readings(home, d.id, n - 30 * 86400)
            if len(rows) > 10 and rows[-1][0] - rows[0][0] > 5 * 86400:
                # Least-squares slope, counted from the last battery change.
                last = max((i for i in range(1, len(rows)) if rows[i][1] > rows[i - 1][1] + 20), default=0)
                rows = rows[last:]
                if len(rows) > 5 and rows[-1][0] - rows[0][0] > 3 * 86400:
                    xm, ym = statistics.mean(t for t, _ in rows), statistics.mean(v for _, v in rows)
                    slope = sum((t - xm) * (v - ym) for t, v in rows) / (sum((t - xm) ** 2 for t, _ in rows) or 1) * 86400
                    if slope < -0.05 and d.number / -slope < 30:
                        out.append(f"{d.name} is at {d.number:.0f}% and will be empty in about {max(d.number / -slope, 0):.0f} days.")
                        continue
            if d.number <= 15:
                out.append(f"{d.name} is at {d.number:.0f}%. Change or charge it soon.")
    m = Meters(store, home, devices)
    for name, _, s in m.consumers():
        if s.cls != "energy":
            continue
        a, b = m.used(s, n - 28 * 86400, n - 14 * 86400), m.used(s, n - 14 * 86400)
        first = store.last_before(home, s.id, n - 27 * 86400)
        if first and a and b and a > 1 and b > 1.4 * a:
            out.append(f"{name} used {b:.1f} kWh in the last two weeks and {a:.1f} in the two before. If you haven't used it more, have it looked at.")
    return out
