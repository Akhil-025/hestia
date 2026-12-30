"""
core/devices.py

The hub that all your devices connect to. Hestia runs in one place; a phone, tablet, TV, laptop or desktop is a
*device* with its own key, which you can take away at any time.

Three kinds of key ("scope"):

* ``owner``  a browser of yours: everything Hestia's page can do.
* ``tv``     a screen others can see: only the TV page (time, weather, today, what you put on it).
* ``sync``   the companion program on another computer, or an automation on a phone: hands in readings and files and
  fetches its own errands. It can't read anything about you. ``ask`` adds asking questions ("Hey Siri, ask Hestia").

A new device joins with a code: eight letters, ten minutes, one use, and few wrong tries. Only a hash of each key is
kept. A device never opens a port: it asks the hub for errands, so it works behind any router.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import secrets
import socket
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from core import device_words
from core.safe_sqlite import SafeConnection

logger = logging.getLogger(__name__)

SCOPES = ("owner", "tv", "sync", "ask")
#: Letters and digits that can't be mistaken for each other on a TV across the room.
_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
CODE_SECONDS = 600
#: What a companion can be asked to do. It keeps its own copy of this list and refuses anything else.
ACTIONS = frozenset({"notify", "open", "ring", "say", "clipboard_get", "clipboard_set", "lock", "sleep", "shutdown", "restart", "volume", "mute", "unmute", "play", "pause", "next", "previous", "fetch", "put", "index", "screen", "security", "sync", "hands"})
#: Readings a device may hand in, with the range that makes sense.
READINGS = {"battery": (0, 100), "charging": (0, 1), "steps": (0, 200000), "sleep_hours": (0, 24), "heart_rate": (20, 260), "water_ml": (0, 10000), "weight_kg": (20, 400), "workout_minutes": (0, 1440), "disk_free_gb": (0, 1e6), "disk_total_gb": (0, 1e6), "memory_used": (0, 100), "cpu_used": (0, 100),
            "cpu_load": (0, 100), "ram_gb": (0, 10000), "gpu_gb": (0, 1000), "temperature": (-20, 130), "latency_ms": (0, 60000)}
#: A phone's figures for a whole day. Sending a day again corrects it.
DAILY = {"steps": (0, 200000), "distance_km": (0, 500), "calories": (0, 20000), "workout_minutes": (0, 1440), "screen_minutes": (0, 1440), "unlocks": (0, 5000), "sleep_hours": (0, 24), "heart_avg": (20, 260), "heart_low": (20, 260),
         "heart_high": (20, 260), "resting_heart": (20, 200), "oxygen": (50, 100), "weight_kg": (20, 400), "water_ml": (0, 20000), "mobile_mb": (0, 1e6), "wifi_mb": (0, 1e7)}
_DAYS_KEPT = 400

_SCHEMA = """
CREATE TABLE IF NOT EXISTS devices (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL, scope TEXT NOT NULL, token TEXT NOT NULL UNIQUE,
    platform TEXT NOT NULL DEFAULT '', created REAL NOT NULL, seen REAL NOT NULL, info TEXT NOT NULL DEFAULT '{}',
    push TEXT NOT NULL DEFAULT '', notify INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS device_codes (
    code TEXT PRIMARY KEY, scope TEXT NOT NULL, name TEXT NOT NULL DEFAULT '', screen TEXT NOT NULL DEFAULT '', approved INTEGER NOT NULL DEFAULT 0, until REAL NOT NULL);
CREATE TABLE IF NOT EXISTS device_commands (
    id INTEGER PRIMARY KEY, device TEXT NOT NULL, action TEXT NOT NULL, args TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'waiting',
    result TEXT NOT NULL DEFAULT '', made REAL NOT NULL, until REAL NOT NULL);
CREATE TABLE IF NOT EXISTS device_files (
    device TEXT NOT NULL, path TEXT NOT NULL, name TEXT NOT NULL, size INTEGER NOT NULL, changed REAL NOT NULL, PRIMARY KEY (device, path));
CREATE TABLE IF NOT EXISTS device_readings (
    device TEXT NOT NULL, what TEXT NOT NULL, value REAL NOT NULL, at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS device_readings_at ON device_readings (device, what, at);
CREATE TABLE IF NOT EXISTS device_days (
    device TEXT NOT NULL, day TEXT NOT NULL, what TEXT NOT NULL, value REAL NOT NULL, PRIMARY KEY (device, day, what));
CREATE TABLE IF NOT EXISTS device_apps (
    device TEXT NOT NULL, day TEXT NOT NULL, app TEXT NOT NULL, name TEXT NOT NULL, minutes REAL NOT NULL, opened INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (device, day, app));
CREATE TABLE IF NOT EXISTS device_contacts (name TEXT PRIMARY KEY, number TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS device_drops (
    id INTEGER PRIMARY KEY, source TEXT NOT NULL, target TEXT NOT NULL DEFAULT '', kind TEXT NOT NULL, text TEXT NOT NULL DEFAULT '',
    file TEXT NOT NULL DEFAULT '', name TEXT NOT NULL DEFAULT '', size INTEGER NOT NULL DEFAULT 0, made REAL NOT NULL);
"""


@dataclass
class Device:
    """One device."""

    id: str
    name: str
    kind: str
    scope: str
    platform: str = ""
    created: float = 0.0
    seen: float = 0.0
    info: dict = field(default_factory=dict)
    push: dict = field(default_factory=dict)
    notify: bool = True

    @property
    def trusted(self) -> bool:
        """Whether you let it change the computer Hestia runs on, as if you sat in front of it.

        Returns:
            bool: True if so.
        """
        return bool(self.info.get("trusted"))

    @property
    def companion(self) -> bool:
        """Whether the companion program runs on it, so that it can carry out errands.

        Returns:
            bool: True if so.
        """
        return self.scope in ("sync", "ask") and bool(self.info.get("companion"))

    def public(self, now: float) -> dict:
        """What the devices page shows.

        Args:
            now (float): The time.

        Returns:
            dict: The device without its key or push address.
        """
        return {"id": self.id, "name": self.name, "kind": self.kind, "scope": self.scope, "platform": self.platform, "created": self.created, "seen": self.seen, "online": self.online(now),
                "companion": self.companion, "push": bool(self.push), "notify": self.notify, "trusted": self.trusted, "voice": bool(self.info.get("voice")), "info": {k: v for k, v in self.info.items() if k != "mac"}}

    def online(self, now: float) -> bool:
        """Whether it was heard from just now.

        Args:
            now (float): The time.

        Returns:
            bool: True within two minutes.
        """
        return now - self.seen < 120


def _hash(token: str) -> str:
    """What is kept of a key or code.

    Args:
        token (str): The key.

    Returns:
        str: Its SHA-256.
    """
    return hashlib.sha256(token.encode()).hexdigest()


def plain_code(text: str) -> str:
    """A code as typed, without spaces, dashes and lower case.

    Args:
        text (str): What was typed.

    Returns:
        str: A code as typed, without spaces, dashes and lower case.
    """
    return re.sub(r"[^A-Z0-9]", "", str(text or "").upper()).replace("0", "O").replace("1", "I").replace("O", "Q").replace("I", "J")[:16]


def shown_code(code: str) -> str:
    """A code with a dash in the middle.

    Args:
        code (str): Eight characters.

    Returns:
        str: Such as ``K7QP-3MXA``.
    """
    return f"{code[:4]}-{code[4:]}"


def safe_name(name: str) -> str:
    """A file name without folders or characters Windows refuses.

    Args:
        name (str): The name a device gave.

    Returns:
        str: A file name without folders or characters Windows refuses.
    """
    n = re.sub(r"[\x00-\x1f<>:\"/\\|?*]+", "_", str(name or "").replace("\\", "/").rsplit("/", 1)[-1]).strip(" .")
    stem = n.split(".")[0].upper()
    if stem in {"CON", "PRN", "AUX", "NUL"} or re.fullmatch(r"(?:COM|LPT)\d", stem):
        n = "_" + n
    return n[-150:] or "file"


class DeviceHub:
    """Knows every device, and passes readings, files, errands and notifications between them."""

    def __init__(self, folder: str = "data/devices", config: Optional[dict] = None, push: Any = None, clock: Callable[[], float] = time.time) -> None:
        """Open the hub.

        Args:
            folder (str): Where devices and their files are kept. Defaults to ``'data/devices'``.
            config (Optional[dict]): The ``devices:`` section. Optional.
            push (Any): A ``core.web_push.WebPush``, or None without notifications.
            clock (Callable[[], float]): The time. Defaults to the system's.
        """
        self.folder, self.config, self.push, self._clock = Path(folder), dict(config or {}), push, clock
        self.folder.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.folder / "devices.db"), check_same_thread=False, factory=SafeConnection)
        self._db.executescript("PRAGMA journal_mode=WAL;" + _SCHEMA)
        self._lock = threading.RLock()
        self._news = threading.Condition()                 # wakes a waiting companion or TV
        self._tries: dict[str, list[float]] = {}
        self._sinks: dict[str, Callable[[Device, Any], Any]] = {}
        self._screen: dict[str, dict] = {}
        self._warned: dict[str, float] = {}
        self.tell: Callable[[str], None] = lambda text: None
        self.quiet: Callable[[], bool] = lambda: False      # do-not-disturb
        self.address = ""                                   # what other devices open; empty when they can't reach the page
        self.limited: Callable[[str], bool] = lambda user: False
        self.on_join: Optional[Callable[[Device], None]] = None   # told about every new device; set by main
        self._tv_facts: Callable[[], dict] = dict

    # -- joining -------------------------------------------------------------------
    def new_code(self, scope: str = "owner", name: str = "") -> str:
        """Make a code that lets one device join.

        Args:
            scope (str): What the device may do. Defaults to ``'owner'``.
            name (str): A name for it, or empty to let it choose. Defaults to ``''``.

        Returns:
            str: A code that lets one device join.

        Raises:
            ValueError: For an unknown scope.
        """
        if scope not in SCOPES:
            raise ValueError(f"There is no kind of access called {scope}")
        code = "".join(secrets.choice(_LETTERS) for _ in range(8))
        self._save_code(code, scope, name)
        return code

    def _save_code(self, code: str, scope: str, name: str = "", screen: str = "") -> None:
        """Keep a code's hash until it runs out. It is in the database so that ``scripts/devices.py`` can make one too.

        Args:
            code (str): The pairing code.
            scope (str): What it gives.
            name (str): The device's name. Defaults to ``''``.
            screen (str): The hash of a waiting TV's secret. Defaults to ``''``.
        """
        with self._lock:
            self._forget_codes()
            self._db.execute("INSERT INTO device_codes (code, scope, name, screen, until) VALUES (?,?,?,?,?)", (_hash(plain_code(code)), scope, name, screen, self._clock() + CODE_SECONDS))
            self._db.commit()

    def _forget_codes(self) -> None:
        """Drop codes that ran out."""
        self._db.execute("DELETE FROM device_codes WHERE until <= ?", (self._clock(),))

    def _may_try(self, who: str) -> None:
        """Limit guesses: ten in ten minutes from one address, sixty from all together.

        Args:
            who (str): The address.

        Raises:
            PermissionError: After too many.
        """
        now = self._clock()
        with self._lock:
            for key, most in ((who, 10), ("*", 60)):
                row = self._tries[key] = [t for t in self._tries.get(key, []) if now - t < CODE_SECONDS]
                if len(row) >= most:
                    raise PermissionError("Too many tries. Wait ten minutes and make a new code.")
            for key in (who, "*"):
                self._tries[key].append(now)

    def claim(self, code: str, name: str, kind: str, platform: str = "", who: str = "") -> tuple[Device, str]:
        """Join with a code.

        Args:
            code (str): As typed.
            name (str): What the device calls itself.
            kind (str): ``phone``, ``tablet``, ``tv``, ``laptop``, ``desktop`` or ``other``.
            platform (str): Its system. Defaults to ``''``.
            who (str): Its address, for the limit on guesses. Defaults to ``''``.

        Returns:
            tuple[Device, str]: The device and its key, which is not kept.

        Raises:
            PermissionError: For a wrong or old code.
        """
        self._may_try(who)
        with self._lock:
            self._forget_codes()
            key = _hash(plain_code(code))
            row = self._db.execute("SELECT scope, name FROM device_codes WHERE code=? AND screen=''", (key,)).fetchone()
            used = self._db.execute("DELETE FROM device_codes WHERE code=? AND screen=''", (key,)).rowcount
            self._db.commit()
            if row is None or not used:
                raise PermissionError("That code is wrong or too old. Make a new one on a device that is already connected.")
            self._tries.pop(who, None)
        return self.add(row[1] or name, kind, row[0], platform)

    def add(self, name: str, kind: str, scope: str, platform: str = "") -> tuple[Device, str]:
        """Register a device.

        Args:
            name (str): Its name; made unique.
            kind (str): Its kind.
            scope (str): What it may do.
            platform (str): Its system. Defaults to ``''``.

        Returns:
            tuple[Device, str]: The device and its key.
        """
        name = " ".join(re.sub(r"[^\w .'()-]", " ", str(name or "")).split())[:40] or kind
        kind = kind if kind in ("phone", "tablet", "tv", "laptop", "desktop") else "other"
        token, now = secrets.token_urlsafe(32), self._clock()
        with self._lock:
            have = {d.name.lower() for d in self.devices()}
            base, n = name, 2
            while name.lower() in have:
                name, n = f"{base} {n}", n + 1
            d = Device(secrets.token_hex(4), name, kind, scope, str(platform)[:60], now, now)
            self._db.execute("INSERT INTO devices (id, name, kind, scope, token, platform, created, seen) VALUES (?,?,?,?,?,?,?,?)", (d.id, name, kind, scope, _hash(token), d.platform, now, now))
            self._db.commit()
        self._learn_names()
        if self.on_join is not None:
            try:
                self.on_join(d)
            except Exception:
                logger.exception("Nobody could be told about the new device.")
        return d, token

    def begin_screen(self, who: str = "") -> dict:
        """A TV asks to join: it shows a code, and you approve it from a device that is already connected.

        Args:
            who (str): Its address. Defaults to ``''``.

        Returns:
            dict: ``code`` to show and ``secret`` to ask with.
        """
        self._may_try(who)
        code, secret = "".join(secrets.choice(_LETTERS) for _ in range(8)), secrets.token_urlsafe(24)
        self._save_code(code, "tv", screen=_hash(secret))
        return {"code": shown_code(code), "secret": secret, "seconds": CODE_SECONDS}

    def approve_screen(self, code: str, name: str = "TV") -> bool:
        """Let the TV that shows a code join.

        Args:
            code (str): The code on its screen.
            name (str): What to call it. Defaults to ``'TV'``.

        Returns:
            bool: Whether a TV was waiting with it.
        """
        with self._lock:
            self._forget_codes()
            n = self._db.execute("UPDATE device_codes SET approved=1, name=? WHERE code=? AND screen<>''", (name, _hash(plain_code(code)))).rowcount
            self._db.commit()
        return bool(n)

    def finish_screen(self, secret: str) -> Optional[tuple[Device, str]]:
        """The TV asks whether it was approved.

        Args:
            secret (str): From ``begin_screen``.

        Returns:
            Optional[tuple[Device, str]]: The device and its key, once; None while waiting.

        Raises:
            PermissionError: When the code ran out.
        """
        with self._lock:
            self._forget_codes()
            row = self._db.execute("SELECT code, approved, name FROM device_codes WHERE screen=?", (_hash(str(secret or "")),)).fetchone()
            if row is None:
                raise PermissionError("That code ran out")
            if not row[1]:
                return None
            self._db.execute("DELETE FROM device_codes WHERE code=?", (row[0],))
            self._db.commit()
        return self.add(row[2] or "TV", "tv", "tv")

    # -- who is it -------------------------------------------------------------------
    def _row(self, r: tuple) -> Device:
        """A database row as a device.

        Args:
            r (tuple): The row.

        Returns:
            Device: The device.
        """
        return Device(r[0], r[1], r[2], r[3], r[4], r[5], r[6], json.loads(r[7] or "{}"), json.loads(r[8]) if r[8] else {}, bool(r[9]))

    def devices(self) -> list[Device]:
        """Every device, most recently seen first.

        Returns:
            list[Device]: Every device, most recently seen first.
        """
        with self._lock:
            return [self._row(r) for r in self._db.execute("SELECT id,name,kind,scope,platform,created,seen,info,push,notify FROM devices ORDER BY seen DESC").fetchall()]

    def get(self, device: str) -> Optional[Device]:
        """One device.

        Args:
            device (str): Its id.

        Returns:
            Optional[Device]: The device.
        """
        return next((d for d in self.devices() if d.id == device), None)

    def authenticate(self, token: str) -> Optional[Device]:
        """Who holds a key.

        Args:
            token (str): The key.

        Returns:
            Optional[Device]: The device, or None.
        """
        if not token or len(token) > 200:
            return None
        now = self._clock()
        with self._lock:
            r = self._db.execute("SELECT id,name,kind,scope,platform,created,seen,info,push,notify FROM devices WHERE token=?", (_hash(token),)).fetchone()
            if r is None:
                return None
            d = self._row(r)
            if now - d.seen > 20:
                self._db.execute("UPDATE devices SET seen=? WHERE id=?", (now, d.id))
                self._db.commit()
                d.seen = now
        return d

    def update(self, device: str, *, name: Optional[str] = None, notify: Optional[bool] = None, info: Optional[dict] = None, push: Optional[dict] = None, kind: Optional[str] = None) -> None:
        """Change what is known about a device.

        Args:
            device (str): Its id.
            name (Optional[str]): A new name. Optional.
            notify (Optional[bool]): Whether it gets notifications. Optional.
            info (Optional[dict]): Facts to add. Optional.
            push (Optional[dict]): Its push subscription; empty to forget it. Optional.
            kind (Optional[str]): A better idea of what it is. Optional.
        """
        with self._lock:
            d = self.get(device)
            if d is None:
                return
            if name:
                self._db.execute("UPDATE devices SET name=? WHERE id=?", (" ".join(re.sub(r"[^\w .'()-]", " ", name).split())[:40] or d.name, device))
            if notify is not None:
                self._db.execute("UPDATE devices SET notify=? WHERE id=?", (int(notify), device))
            if info:
                self._db.execute("UPDATE devices SET info=? WHERE id=?", (json.dumps({**d.info, **info}), device))
            if push is not None:
                self._db.execute("UPDATE devices SET push=? WHERE id=?", (json.dumps(push) if push else "", device))
            if kind in ("phone", "tablet", "tv", "laptop", "desktop"):
                self._db.execute("UPDATE devices SET kind=? WHERE id=?", (kind, device))
            self._db.commit()
        if name:
            self._learn_names()

    def remove(self, device: str) -> bool:
        """Take a device's key away and forget what it handed in. Files you received from it stay.

        Args:
            device (str): Its id.

        Returns:
            bool: Whether it existed.
        """
        with self._lock:
            n = self._db.execute("DELETE FROM devices WHERE id=?", (device,)).rowcount
            for t in ("device_commands", "device_files", "device_readings", "device_days", "device_apps"):
                self._db.execute(f"DELETE FROM {t} WHERE device=?", (device,))
            self._db.commit()
        self._learn_names()
        self._wake()
        return bool(n)

    def _learn_names(self) -> None:
        """Tell the phrase matcher which names exist."""
        device_words.names([(d.name, d.kind, d.companion) for d in self.devices()])

    def match(self, words: str, companion: bool = False) -> list[Device]:
        """The devices some words mean.

        Args:
            words (str): Such as "phone", "work laptop" or "Pixel".
            companion (bool): Only those that can carry out errands. Defaults to ``False``.

        Returns:
            list[Device]: Exact names first, then a kind; most recently seen first.
        """
        w = device_words.plain(words)
        kind = device_words.KINDS.get(w, w)
        rows = [d for d in self.devices() if d.companion or not companion]
        return [d for d in rows if d.name.lower() == w] or [d for d in rows if w and w in d.name.lower()] or [d for d in rows if d.kind == kind] or ([d for d in rows if d.kind in ("laptop", "desktop")] if kind in ("computer", "desktop") else [])

    # -- phone numbers ----
    def save_contact(self, name: str, number: str) -> bool:
        """Keep someone's phone number, for calls and texts from a phone that can't look it up itself.

        Args:
            name (str): The name.
            number (str): The phone number.

        Returns:
            bool: Whether it looked like one.
        """
        n = re.sub(r"[^\d+]", "", number)
        if not 5 <= len(n.strip("+")) <= 15 or not name.strip():
            return False
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO device_contacts VALUES (?, ?)", (" ".join(name.lower().split())[:80], n))
            self._db.commit()
        return True

    def import_contacts(self, card: str) -> int:
        """Read the contacts a phone shares as a vCard file.

        Args:
            card (str): The file's text.

        Returns:
            int: How many had a number.
        """
        n = 0
        for one in re.split(r"(?i)END:VCARD", card.replace("\r\n ", "").replace("\n ", ""))[:20000]:
            name = re.search(r"(?im)^(?:item\d+\.)?FN[^:\n]*:(.+)$", one)
            tel = re.findall(r"(?im)^(?:item\d+\.)?TEL([^:\n]*):(?:tel:)?(.+)$", one)
            if name and tel:
                best = next((t for t in tel if re.search(r"cell|mobile|iphone", t[0], re.I)), tel[0])
                n += self.save_contact(name[1].strip(), best[1])
        return n

    def number_of(self, who: str) -> tuple[str, str]:
        """Someone's number.

        Args:
            who (str): A name, or a number itself.

        Returns:
            tuple[str, str]: The full name and the number.

        Raises:
            ValueError: When it isn't known or several fit.
        """
        if re.fullmatch(r"[\d +()-]{5,20}", who.strip()):
            return who.strip(), re.sub(r"[^\d+]", "", who)
        w = " ".join(re.sub(r"^(?:my|the) ", "", who.lower().strip()).split())
        with self._lock:
            rows = self._db.execute("SELECT name, number FROM device_contacts").fetchall()
        hit = [r for r in rows if r[0] == w] or [r for r in rows if w in r[0].split()] or [r for r in rows if set(w.split()) <= set(r[0].split())]
        if not hit:
            raise ValueError(f"I don't have a number for {who}. Say \"{who}'s number is\" and the number, or share your contacts file with me once (Devices page)")
        if len({r[1] for r in hit}) > 1:
            raise ValueError(f"I know more than one: {', '.join(r[0].title() for r in hit[:5])}. Say the full name")
        return hit[0][0].title(), hit[0][1]

    # -- readings ----------------------------------------------------------------------
    def on_reading(self, what: str, sink: Callable[[Device, Any], Any]) -> None:
        """Say where one kind of reading belongs.

        Args:
            what (str): Such as ``steps`` or ``location``.
            sink (Callable[[Device, Any], Any]): Takes the device and the value.
        """
        self._sinks[what] = sink

    def report(self, device: Device, data: dict) -> dict:
        """Take in what a device measured.

        Args:
            device (Device): The device that reports.
            data (dict): Readings, ``location`` (``lat`` and ``lon``), ``day`` for daily ones, and facts such as ``model``.

        Returns:
            dict: ``kept`` and ``ignored`` names.
        """
        now, kept, ignored, facts = self._clock(), [], [], {}
        day = str(data.get("day") or "")
        extra = {"day": day} if re.fullmatch(r"\d{4}-\d\d-\d\d", day) else {}
        for k, v in list(data.items())[:60]:
            if k == "day":
                continue
            if k == "days":
                n = self._take_days(device, v)
                facts["days_at"] = now
                (kept if n else ignored).append(k)
                continue
            if k == "location" and isinstance(v, dict):
                try:
                    lat, lon = float(v["lat"]), float(v["lon"])
                    ok = -90 <= lat <= 90 and -180 <= lon <= 180
                except (KeyError, TypeError, ValueError):
                    ok = False
                if ok:
                    facts["location"] = {"lat": round(lat, 6), "lon": round(lon, 6), "at": now, "accuracy": v.get("accuracy") if isinstance(v.get("accuracy"), (int, float)) else None}
                    self._pass_on("location", device, {"lat": lat, "lon": lon})
                (kept if ok else ignored).append(k)
            elif k in READINGS:
                try:
                    x = float(v)
                except (TypeError, ValueError):
                    ignored.append(k)
                    continue
                lo, hi = READINGS[k]
                if not lo <= x <= hi:
                    ignored.append(k)
                    continue
                facts[k] = x
                kept.append(k)
                self._keep(device.id, k, x, now)
                self._pass_on(k, device, {"value": x, **extra})
            elif k in ("gpu", "models", "cores", "model", "os", "timezone", "language", "screen", "network", "host", "ip", "mac", "focus", "folders", "version", "companion", "actions", "files", "voice", "ringer", "patch", "app", "sharing", "missing", "uptime_hours"):
                facts[k] = v if isinstance(v, (int, float, bool)) else [str(x)[:120] for x in v][:40] if isinstance(v, list) else str(v)[:120]
                kept.append(k)
            else:
                ignored.append(str(k)[:40])
        if facts:
            self.update(device.id, info={**facts, "reported": now})
            if "companion" in facts:
                self._learn_names()
        self._battery(device, facts)
        return {"kept": kept, "ignored": ignored}

    def _take_days(self, device: Device, rows: Any) -> int:
        """Take in whole days: figures and the time in each app.

        Args:
            device (Device): The device that reports.
            rows (Any): A list of days: ``day``, any of ``DAILY`` and ``apps`` (``id``, ``name``, ``minutes``, ``opened``).

        Returns:
            int: How many days were usable.
        """
        n, today = 0, datetime.fromtimestamp(self._clock()).date()
        for r in rows[:16] if isinstance(rows, list) else []:
            try:
                day = date.fromisoformat(str(r["day"]))
            except (KeyError, TypeError, ValueError):
                continue
            if not -_DAYS_KEPT < (day - today).days <= 1:              # a phone east of here may be a day ahead
                continue
            good, key = {}, day.isoformat()
            for what, (lo, hi) in DAILY.items():
                x = r.get(what)
                if isinstance(x, (int, float)) and not isinstance(x, bool) and lo <= x <= hi:
                    good[what] = float(x)
            apps = {}
            for a in r["apps"][:200] if isinstance(r.get("apps"), list) else []:
                if isinstance(a, dict) and a.get("id") and isinstance(a.get("minutes"), (int, float)) and 0 <= a["minutes"] <= 1440:
                    opened = a.get("opened")
                    apps[str(a["id"])[:120]] = (str(a.get("name") or a["id"])[:80], round(float(a["minutes"]), 1), max(0, min(9999, int(opened))) if isinstance(opened, (int, float)) else 0)
            with self._lock:
                self._db.executemany("INSERT INTO device_days VALUES (?,?,?,?) ON CONFLICT (device, day, what) DO UPDATE SET value=excluded.value", [(device.id, key, k, x) for k, x in good.items()])
                if isinstance(r.get("apps"), list):
                    self._db.execute("DELETE FROM device_apps WHERE device=? AND day=?", (device.id, key))
                    self._db.executemany("INSERT INTO device_apps VALUES (?,?,?,?,?,?)", [(device.id, key, i, *x) for i, x in apps.items()])
                old = (today - timedelta(days=_DAYS_KEPT)).isoformat()
                for t in ("device_days", "device_apps"):
                    self._db.execute(f"DELETE FROM {t} WHERE day < ?", (old,))
                self._db.commit()
            for k, x in good.items():
                self._pass_on(k, device, {"value": x, "day": key})
            n += bool(good or apps)
        return n

    def days(self, device: str, since: str, until: str = "9999") -> dict[str, dict[str, float]]:
        """A device's figures by day.

        Args:
            device (str): Its id.
            since (str): The first day, as YYYY-MM-DD.
            until (str): The last day. Defaults to no end.

        Returns:
            dict[str, dict[str, float]]: Day to figures, oldest first.
        """
        out: dict[str, dict[str, float]] = {}
        with self._lock:
            for day, what, value in self._db.execute("SELECT day, what, value FROM device_days WHERE device=? AND day>=? AND day<=? ORDER BY day", (device, since, until)):
                out.setdefault(day, {})[what] = value
        return out

    def apps(self, device: str, since: str, until: str = "9999") -> list[dict]:
        """The time in each app, the longest first.

        Args:
            device (str): Its id.
            since (str): The first day.
            until (str): The last day. Defaults to no end.

        Returns:
            list[dict]: ``app``, ``name``, ``minutes`` and ``opened``.
        """
        with self._lock:
            rows = self._db.execute("SELECT app, MAX(name), SUM(minutes), SUM(opened) FROM device_apps WHERE device=? AND day>=? AND day<=? GROUP BY app ORDER BY 3 DESC", (device, since, until)).fetchall()
        return [{"app": a, "name": b, "minutes": round(c, 1), "opened": d} for a, b, c, d in rows]

    def _keep(self, device: str, what: str, value: float, now: float) -> None:
        """Store a reading, unless the same value was stored within the last hour.

        Args:
            device (str): The device's id.
            what (str): The reading.
            value (float): Its value.
            now (float): The time.
        """
        with self._lock:
            last = self._db.execute("SELECT value, at FROM device_readings WHERE device=? AND what=? ORDER BY at DESC LIMIT 1", (device, what)).fetchone()
            if last is None or last[0] != value or now - last[1] > 3600:
                self._db.execute("INSERT INTO device_readings VALUES (?,?,?,?)", (device, what, value, now))
                if secrets.randbelow(200) == 0:
                    self._db.execute("DELETE FROM device_readings WHERE at < ?", (now - 90 * 86400,))
                self._db.commit()

    def readings(self, device: str, what: str, since: float = 0.0) -> list[tuple[float, float]]:
        """The history of one reading.

        Args:
            device (str): The device's id.
            what (str): The reading.
            since (float): From when. Defaults to ``0.0``.

        Returns:
            list[tuple[float, float]]: Time and value, oldest first.
        """
        with self._lock:
            return self._db.execute("SELECT at, value FROM device_readings WHERE device=? AND what=? AND at>=? ORDER BY at", (device, what, since)).fetchall()

    def _pass_on(self, what: str, device: Device, value: Any) -> None:
        """Hand a reading to the module it belongs to.

        Args:
            what (str): The reading.
            device (Device): Where it came from.
            value (Any): Its value.
        """
        sink = self._sinks.get(what)
        if sink:
            try:
                sink(device, value)
            except Exception:
                logger.exception("A reading (%s) from a device couldn't be stored.", what)

    def _battery(self, device: Device, facts: dict) -> None:
        """Warn once when a battery is nearly empty.

        Args:
            device (Device): The device that reports.
            facts (dict): What it just reported.
        """
        level = facts.get("battery")
        if level is None:
            return
        if level > 30 or facts.get("charging"):
            self._warned.pop(device.id, None)
        elif level <= float(self.config.get("low_battery", 15)) and device.id not in self._warned:
            self._warned[device.id] = self._clock()
            self.tell(f"{device.name} is at {level:.0f}% battery and not charging.")

    # -- errands -----------------------------------------------------------------------
    def _wake(self) -> None:
        """Wake everything that waits for news."""
        with self._news:
            self._news.notify_all()

    def ask(self, device: Device, action: str, args: Optional[dict] = None, wait: float = 20.0, keep: float = 120.0) -> dict:
        """Give a companion an errand and wait for the result.

        Args:
            device (Device): The device that reports.
            action (str): One of ``ACTIONS``.
            args (Optional[dict]): Its details. Optional.
            wait (float): Seconds to wait. Defaults to ``20.0``.
            keep (float): Seconds after which the errand is dropped if the device never asked for it. Defaults to ``120.0``.

        Returns:
            dict: ``state`` (``done``, ``failed`` or ``waiting``) and ``result``.

        Raises:
            ValueError: For an unknown errand or a device without the companion.
        """
        if action not in ACTIONS:
            raise ValueError(f"No device can {action}")
        if not device.companion:
            raise ValueError(f"{device.name} has no companion program, so I can only send it notifications. The Devices page shows how to add it")
        now = self._clock()
        with self._lock:
            self._db.execute("DELETE FROM device_commands WHERE made < ?", (now - 7 * 86400,))
            num = int(self._db.execute("INSERT INTO device_commands (device, action, args, made, until) VALUES (?,?,?,?,?)", (device.id, action, json.dumps(args or {}), now, now + keep)).lastrowid)
            self._db.commit()
        self._wake()
        end = time.monotonic() + wait
        while True:
            with self._lock:
                r = self._db.execute("SELECT state, result FROM device_commands WHERE id=?", (num,)).fetchone()
            if r is not None and r[0] in ("done", "failed") and action == "hands":         # what was on a screen isn't kept
                with self._lock:
                    self._db.execute("DELETE FROM device_commands WHERE id=?", (num,))
                    self._db.commit()
            if r is None or r[0] in ("done", "failed"):
                return {"id": num, "state": r[0] if r else "failed", "result": json.loads(r[1] or "{}") if r else {}}
            left = end - time.monotonic()
            if left <= 0:
                return {"id": num, "state": "waiting", "result": {}}
            with self._news:
                self._news.wait(min(left, 1.0))

    def errands(self, device: str, wait: float = 25.0) -> list[dict]:
        """A companion asks what to do; waits until there is something.

        Args:
            device (str): Its id.
            wait (float): Longest wait in seconds. Defaults to ``25.0``.

        Returns:
            list[dict]: ``id``, ``action`` and ``args``, each handed out once.
        """
        end = time.monotonic() + min(50.0, max(0.0, wait))
        while True:
            with self._lock:
                rows = self._db.execute("SELECT id, action, args FROM device_commands WHERE device=? AND state='waiting' AND until>? ORDER BY id LIMIT 10", (device, self._clock())).fetchall()
                for r in rows:
                    self._db.execute("UPDATE device_commands SET state='taken' WHERE id=?", (r[0],))
                self._db.commit()
            left = end - time.monotonic()
            if rows or left <= 0:
                return [{"id": r[0], "action": r[1], "args": json.loads(r[2])} for r in rows]
            with self._news:
                self._news.wait(min(left, 2.0))

    def finish(self, device: str, number: int, ok: bool, result: Any) -> bool:
        """A companion says how an errand went.

        Args:
            device (str): Its id.
            number (int): The errand.
            ok (bool): Whether it worked.
            result (Any): What came of it.

        Returns:
            bool: Whether the errand was this device's.
        """
        with self._lock:
            n = self._db.execute("UPDATE device_commands SET state=?, result=? WHERE id=? AND device=? AND state='taken'", ("done" if ok else "failed", json.dumps(result if isinstance(result, dict) else {"text": str(result)})[:400000], int(number), device)).rowcount
            self._db.commit()
        self._wake()
        return bool(n)

    @staticmethod
    def wake_up(mac: str, broadcast: str = "255.255.255.255") -> bool:
        """Switch on a sleeping computer in the same network (Wake-on-LAN).

        Args:
            mac (str): Its network address.
            broadcast (str): Where to send it. Defaults to the whole network.

        Returns:
            bool: Whether the packet went out; the computer doesn't answer.
        """
        raw = re.sub(r"[^0-9a-f]", "", str(mac or "").lower())
        if len(raw) != 12:
            return False
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            s.sendto(b"\xff" * 6 + bytes.fromhex(raw) * 16, (broadcast, 9))
        return True

    # -- files -------------------------------------------------------------------------
    def index(self, device: str, files: Iterable[dict], fresh: bool) -> int:
        """Keep the names of the files on a device, so they can be found while it is off.

        Args:
            device (str): Its id.
            files (Iterable[dict]): ``path``, ``size`` and ``changed``.
            fresh (bool): Whether this is the first part of a new list, so the old one goes.

        Returns:
            int: How many are known now.
        """
        with self._lock:
            if fresh:
                self._db.execute("DELETE FROM device_files WHERE device=?", (device,))
            for f in list(files)[:5000]:
                p = str(f.get("path") or "")[:600]
                if p:
                    self._db.execute("INSERT OR REPLACE INTO device_files VALUES (?,?,?,?,?)", (device, p, re.split(r"[\\/]", p)[-1], int(f.get("size") or 0), float(f.get("changed") or 0)))
            self._db.commit()
            return int(self._db.execute("SELECT count(*) FROM device_files WHERE device=?", (device,)).fetchone()[0])

    def find_files(self, words: str, device: str = "", most: int = 10) -> list[dict]:
        """Files on your devices whose name or folder holds the words.

        Args:
            words (str): What to look for.
            device (str): Only this device's id. Defaults to all.
            most (int): How many. Defaults to ``10``.

        Returns:
            list[dict]: ``device``, ``path``, ``name``, ``size`` and ``changed``, best first.
        """
        skip = {"the", "my", "a", "an", "file", "files", "document", "named", "called", "latest", "newest", "last", "recent", "about", "for", "of", "with"}
        w = [x for x in re.findall(r"\w+", words.lower()) if x not in skip]
        kinds = {"pdf": (".pdf",), "photo": (".jpg", ".jpeg", ".png", ".heic"), "photos": (".jpg", ".jpeg", ".png", ".heic"), "spreadsheet": (".xlsx", ".csv", ".ods"), "excel": (".xlsx", ".xls"), "presentation": (".pptx", ".ppt", ".key"), "word": (".docx", ".doc"), "video": (".mp4", ".mov", ".mkv")}
        with self._lock:
            rows = self._db.execute("SELECT device, path, name, size, changed FROM device_files" + (" WHERE device=?" if device else ""), (device,) if device else ()).fetchall()
        out = []
        for r in rows:
            low, path = r[2].lower(), r[1].lower()
            s = 0.0
            for x in w:
                if x in kinds and low.endswith(kinds[x]):
                    s += 1
                elif x in low:
                    s += 2 if re.search(rf"(?:^|[\W_]){re.escape(x)}", low) else 1.2
                elif x in path:
                    s += 0.5
                else:
                    s -= 1.5
            if s > 0 or not w:
                out.append((s, r))
        new = bool(re.search(r"\b(?:latest|newest|last|recent)\b", words, re.I))
        best = max((s for s, _ in out), default=0)
        out = [(s, r) for s, r in out if s >= 0.6 * best]
        out.sort(key=lambda x: (-x[1][4],) if new else (-x[0], -x[1][4]))
        return [dict(zip(("device", "path", "name", "size", "changed"), r)) for _, r in out[:most]]

    def drop(self, source: str, *, target: str = "", text: str = "", stream: Any = None, name: str = "", kind: str = "", limit: Optional[int] = None) -> dict:
        """Keep something that one device hands over: a text, a link or a file.

        Args:
            source (str): The giving device's id, or ``hestia``.
            target (str): The device it is for; empty for all. Defaults to ``''``.
            text (str): A text or link. Defaults to ``''``.
            stream (Any): A file to read, or None.
            name (str): The file's name. Defaults to ``''``.
            kind (str): ``text``, ``link``, ``photo`` or ``file``; worked out when empty. Defaults to ``''``.
            limit (Optional[int]): Most bytes; ``devices.max_file_mb`` when omitted. Optional.

        Returns:
            dict: The kept item.

        Raises:
            ValueError: If a file is too large.
        """
        path, size, now = "", 0, self._clock()
        if stream is not None:
            most = limit or int(float(self.config.get("max_file_mb", 500)) * 1e6)
            name = safe_name(name)
            kind = kind or ("photo" if re.search(r"\.(?:jpe?g|png|heic|heif|webp|gif)$", name, re.I) else "file")
            home = self.folder / ("photos" if kind == "photo" else "files")
            home.mkdir(exist_ok=True)
            out, n = home / name, 2
            while out.exists():
                out, n = home / f"{Path(name).stem} ({n}){Path(name).suffix}", n + 1
            part = out.with_name(out.name + ".part")
            try:
                with open(part, "wb") as f:
                    while chunk := stream.read(1 << 20):
                        size += len(chunk)
                        if size > most:
                            raise ValueError(f"That file is larger than {most / 1e6:.0f} MB (devices.max_file_mb)")
                        f.write(chunk)
                part.replace(out)
            finally:
                part.unlink(missing_ok=True)
            path, name = str(out), out.name
            if name.lower().endswith(".vcf") and size < 5e7:
                n = self.import_contacts(out.read_text(encoding="utf-8", errors="replace"))
                text = f"{n} phone numbers added" if n else ""
            if kind == "photo":
                self._pass_on("photo", self.get(source) or Device("", "", "", ""), path)
        else:
            text = str(text or "")[:20000]
            kind = kind or ("link" if re.fullmatch(r"https?://\S+", text.strip()) else "text")
        with self._lock:
            num = int(self._db.execute("INSERT INTO device_drops (source, target, kind, text, file, name, size, made) VALUES (?,?,?,?,?,?,?,?)", (source, target, kind, text, path, name, size, now)).lastrowid)
            self._db.commit()
        self._wake()
        return {"id": num, "kind": kind, "text": text, "name": name, "size": size, "file": path, "made": now, "source": source, "target": target}

    def drops(self, device: str = "", most: int = 40) -> list[dict]:
        """What was handed over lately.

        Args:
            device (str): Only what this device may see; empty for everything. Defaults to ``''``.
            most (int): How many. Defaults to ``40``.

        Returns:
            list[dict]: Newest first.
        """
        with self._lock:
            rows = self._db.execute("SELECT id, source, target, kind, text, file, name, size, made FROM device_drops" + (" WHERE target IN ('', ?)" if device else "") + " ORDER BY id DESC LIMIT ?", (device, most) if device else (most,)).fetchall()
        return [dict(zip(("id", "source", "target", "kind", "text", "file", "name", "size", "made"), r)) for r in rows]

    def drop_file(self, number: int, device: Optional[Device] = None) -> Optional[Path]:
        """The file of a handed-over item.

        Args:
            number (int): The item.
            device (Optional[Device]): Who asks; a companion gets only what is meant for it. Optional.

        Returns:
            Optional[Path]: The file, or None.
        """
        with self._lock:
            r = self._db.execute("SELECT file, target FROM device_drops WHERE id=?", (int(number),)).fetchone()
        if not r or not r[0] or (device is not None and device.scope != "owner" and r[1] != device.id):
            return None
        p = Path(r[0])
        return p if p.is_file() and self.folder.resolve() in p.resolve().parents else None

    def forget_drop(self, number: int) -> bool:
        """Delete a handed-over item and its copy on the hub.

        Args:
            number (int): The item.

        Returns:
            bool: Whether it existed.
        """
        p = self.drop_file(number)
        if p:
            p.unlink(missing_ok=True)
        with self._lock:
            n = self._db.execute("DELETE FROM device_drops WHERE id=?", (int(number),)).rowcount
            self._db.commit()
        return bool(n)

    # -- notifications ----------------------------------------------------------------------
    def on_speak(self, data: Any) -> None:
        """Hestia says something on its own: bring it to where you are.

        A device you are using shows it on its page already, so the others stay quiet unless it is urgent.

        Args:
            data (Any): ``text`` and ``priority``.
        """
        d = data if isinstance(data, dict) else {}
        text = str(d.get("text") or "").strip()
        if not text:
            return
        urgent = str(d.get("priority") or "") == "urgent"
        now = self._clock()
        using = [x for x in self.devices() if x.scope == "owner" and now - float(x.info.get("active") or 0) < 60]
        if self.config.get("tv_alerts", False):                 # off: a TV is a screen that visitors can read
            self.show(text, kind="alert", seconds=60)
        if not urgent and (using or self.quiet()):
            return
        threading.Thread(target=self.notify, args=(text,), kwargs={"urgent": urgent}, name="hestia-push", daemon=True).start()

    def notify(self, text: str, *, title: str = "Hestia", urgent: bool = False, only: Optional[Device] = None, url: str = "/", ring: bool = False) -> list[str]:
        """Send a notification.

        Args:
            text (str): The message.
            title (str): Its heading. Defaults to ``'Hestia'``.
            urgent (bool): Whether it may wake a phone. Defaults to ``False``.
            only (Optional[Device]): One device; every device that wants them when omitted. Optional.
            url (str): What a tap opens. Defaults to ``'/'``.
            ring (bool): Whether to vibrate and stay until it is tapped. Defaults to ``False``.

        Returns:
            list[str]: The names of the devices it was sent to.
        """
        out = []
        for d in [only] if only else [x for x in self.devices() if x.notify]:
            if d.push and self.push is not None:
                r = self.push.send(d.push, {"title": title, "text": text[:900], "url": url, "ring": ring}, urgent=urgent or ring)
                if r == "sent":
                    out.append(d.name)
                    continue
                if r == "gone":
                    self.update(d.id, push={})
            if d.companion and d.online(self._clock()):
                if self.ask(d, "ring" if ring else "notify", {"text": text[:900], "title": title}, wait=8, keep=60)["state"] == "done":
                    out.append(d.name)
        return out

    # -- the TV ---------------------------------------------------------------------------
    def show(self, text: str, *, screen: str = "", kind: str = "card", title: str = "", seconds: float = 600.0) -> int:
        """Put something on a TV page.

        Args:
            text (str): What to show.
            screen (str): The TV's id; every TV when empty. Defaults to ``''``.
            kind (str): ``card``, ``alert`` or ``link``. Defaults to ``'card'``.
            title (str): A heading. Defaults to ``''``.
            seconds (float): How long. Defaults to ``600.0``.

        Returns:
            int: On how many TVs that are on.
        """
        now, n = self._clock(), 0
        for d in self.devices():
            if d.scope == "tv" and (not screen or d.id == screen):
                with self._lock:
                    old = self._screen.get(d.id) or {}
                    self._screen[d.id] = {**old, "seq": int(old.get("seq", 0)) + 1, kind if kind == "alert" else "card": {"kind": kind, "title": title, "text": text[:4000], "until": now + seconds}}
                n += d.online(now)
        self._wake()
        return n

    def on_screen(self, device: str, after: int, wait: float = 20.0) -> dict:
        """What a TV should show; waits for news.

        Args:
            device (str): The TV's id.
            after (int): The last number it saw.
            wait (float): Longest wait. Defaults to ``20.0``.

        Returns:
            dict: ``seq``, ``card``, ``alert`` and the day's facts.
        """
        end = time.monotonic() + min(40.0, max(0.0, wait))
        while True:
            with self._lock:
                s = dict(self._screen.get(device) or {"seq": 0})
            left = end - time.monotonic()
            if s["seq"] != after or left <= 0:
                break
            with self._news:
                self._news.wait(min(left, 2.0))
        now = self._clock()
        out = {"seq": s["seq"], **{k: {**s[k], "left": round(s[k]["until"] - now)} for k in ("card", "alert") if s.get(k) and s[k]["until"] > now}}
        try:
            out["today"] = self._tv_facts()
        except Exception:
            logger.exception("The TV page's facts couldn't be read.")
            out["today"] = {}
        return out

    def tv_facts(self, fn: Callable[[], dict]) -> None:
        """Say where the TV page gets the day's facts.

        Args:
            fn (Callable[[], dict]): Gives them.
        """
        self._tv_facts = fn
