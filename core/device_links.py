"""
core/device_links.py

Where the things a device hands in belong: a phone's location to Mnemosyne, health figures to Apollo, photos to Iris; and
what a TV page may show of your day. ``main.py`` calls ``connect`` once.
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from typing import Any, Callable, Optional

from core.devices import Device, DeviceHub

logger = logging.getLogger(__name__)


def connect(hub: DeviceHub, *, memory: Any = None, apollo: Any = None, iris: Any = None, chronos: Any = None, ask: Optional[Callable[[str, str, dict], dict]] = None) -> None:
    """Connect the hub to the modules that are there.

    Args:
        hub (DeviceHub): The part that keeps the paired devices.
        memory (Any): Mnemosyne, for the location.
        apollo (Any): Apollo, for health figures.
        iris (Any): Iris, for photos.
        chronos (Any): Chronos, for the TV's agenda.
        ask (Optional[Callable[[str, str, dict], dict]]): Asks a module for something. Optional.
    """
    if memory is not None:
        hub.on_reading("location", lambda d, v: _location(hub, memory, d, v))
    db = getattr(apollo, "db", None)
    if db is not None:
        def today() -> str:
            """Today where you are.

            Returns:
                str: As YYYY-MM-DD.
            """
            return datetime.now(getattr(apollo, "_tz", None)).date().isoformat()

        def steps(d: Device, v: dict) -> None:
            """Keep a day's steps. A phone that lay on the desk doesn't overwrite what a watch or an import counted.

            Args:
                d (Device): The device.
                v (dict): ``value`` and maybe ``day``.
            """
            day, n = v.get("day") or today(), int(v["value"])
            old = next((r for r in db.get_steps(400) if r["day"] == day), None) if n else {"steps": 1, "source": ""}
            if old is None or n > int(old["steps"]) or (n and old.get("source") == d.name):
                db.upsert_steps(day, n, source=d.name)

        hub.on_reading("steps", steps)

        def vital(key: str) -> Any:
            """Take a day's figure of a watch into the medical file.

            Args:
                key (str): The vital sign.

            Returns:
                Any: The sink.
            """
            def put(d: Device, v: dict) -> None:
                """Keep it.

                Args:
                    d (Device): The device.
                    v (dict): ``value`` and maybe ``day``.
                """
                from modules.apollo.body import VITALS, keep
                if VITALS[key].low <= float(v["value"]) <= VITALS[key].high:
                    at = datetime.now() if not v.get("day") or v["day"] == today() else datetime.fromisoformat(f"{v['day']}T08:00")
                    keep(key, float(v["value"]), at=at, source=d.name)
            return put

        hub.on_reading("resting_heart", vital("rest"))
        hub.on_reading("oxygen", vital("oxygen"))
        for what in ("sleep_hours", "weight_kg", "workout_minutes", "water_ml"):
            hub.on_reading(what, lambda d, v, what=what: db.from_device(d.id, d.name, what, v["value"], v.get("day") or today()))
    if iris is not None and hasattr(iris, "ingest"):
        hub.on_reading("photo", _Photos(iris, str(hub.folder / "photos")).new)
    hub.tv_facts(_tv(hub, chronos, ask))


def _location(hub: DeviceHub, memory: Any, d: Device, v: dict) -> None:
    """Take a device's place as yours, if it is the one you carry.

    A tablet, laptop or TV may be at home while you are not, so they only count when no phone has said where it is today.

    Args:
        hub (DeviceHub): The part that keeps the paired devices.
        memory (Any): Mnemosyne.
        d (Device): The device.
        v (dict): ``lat`` and ``lon``.
    """
    now = time.time()
    phone = any(x.kind == "phone" and x.id != d.id and now - float((x.info.get("location") or {}).get("at") or 0) < 86400 for x in hub.devices())
    if d.kind == "phone" or not phone:
        memory.set_device_location(v["lat"], v["lon"], source="browser_gps")


class _Photos:
    """Adds new photos to Iris, together rather than one by one."""

    def __init__(self, iris: Any, folder: str, wait: float = 20.0) -> None:
        """Remember where the photos arrive.

        Args:
            iris (Any): Iris, who knows your pictures.
            folder (str): The folder to watch.
            wait (float): Seconds without a new photo before they are added. Defaults to ``20.0``.
        """
        self._iris, self._folder, self._wait, self._timer, self._lock = iris, folder, wait, None, threading.Lock()

    def new(self, d: Device, path: str) -> None:
        """A photo arrived.

        Args:
            d (Device): Where it came from.
            path (str): The file.
        """
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(self._wait, self._add)
            self._timer.daemon = True
            self._timer.start()

    def _add(self) -> None:
        """Add everything new in the folder."""
        try:
            r = self._iris.ingest(self._folder)
            logger.info("Photos from your devices: %s new.", (r or {}).get("ingested"))
        except Exception:
            logger.exception("Photos from a device couldn't be added to Iris.")


def _tv(hub: DeviceHub, chronos: Any, ask: Optional[Callable]) -> Callable[[], dict]:
    """What the TV page shows by itself.

    Args:
        hub (DeviceHub): The part that keeps the paired devices.
        chronos (Any): Chronos, who knows your reminders.
        ask (Optional[Callable]): Asks a module. Optional.

    Returns:
        Callable[[], dict]: Gives ``agenda``, ``holiday`` and ``weather``, each at most a few minutes old.
    """
    shown = [str(x) for x in (hub.config.get("tv_shows") if hub.config.get("tv_shows") is not None else ["agenda", "weather"])]
    kept: dict[str, tuple[float, Any]] = {}
    lock = threading.Lock()

    def fresh(name: str, seconds: float, make: Callable[[], Any]) -> Any:
        """A value, made again once it is old.

        Args:
            name (str): What it is.
            seconds (float): How long it stays good.
            make (Callable[[], Any]): Makes it.

        Returns:
            Any: The value; None when it can't be made.
        """
        with lock:
            at, v = kept.get(name, (0.0, None))
            if time.monotonic() - at < seconds and at:
                return v
            try:
                v = make()
            except Exception:
                logger.warning("The TV page couldn't get the %s.", name, exc_info=True)
                v = None
            kept[name] = (time.monotonic(), v)
            return v

    def facts() -> dict:
        """The day.

        Returns:
            dict: What the TV may show.
        """
        out: dict = {}
        if "agenda" in shown and chronos is not None:
            day = fresh("agenda", 60, lambda: chronos.dashboard_data(1)) or {}
            out["agenda"] = [{"when": x.get("when"), "title": x.get("text") or "", "source": x.get("source") or ""} for x in day.get("today") or []][:8]
            out["holiday"] = day.get("holiday")
        if "weather" in shown and ask is not None:
            r = fresh("weather", 1800, lambda: ask("chronos", "get_weather", {"raw_query": "what is the weather"})) or {}
            if not r.get("response") or r.get("error") or float(r.get("confidence", 1)) < 0.5 or "couldn't" in str(r["response"]):
                with lock:
                    kept["weather"] = (kept["weather"][0] - 1500, None)          # ask again in five minutes
            else:
                out["weather"] = str(r["response"])[:240]
        return out
    return facts
