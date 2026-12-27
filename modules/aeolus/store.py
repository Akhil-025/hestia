"""
modules/aeolus/store.py

What Aeolus keeps about the house: names, rooms and groups you gave, automations and what they did, readings over time,
state changes, meters, and who may control what. Lives at ``data/aeolus/aeolus.db``.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

from core.safe_sqlite import SafeConnection

_SCHEMA = """
CREATE TABLE IF NOT EXISTS home_devices (
    home TEXT NOT NULL,
    id TEXT NOT NULL,
    name TEXT NOT NULL DEFAULT '',
    room TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL DEFAULT '',
    watts REAL NOT NULL DEFAULT 0,
    state TEXT NOT NULL DEFAULT '',
    hidden INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (home, id)
);
CREATE TABLE IF NOT EXISTS home_rooms (
    home TEXT NOT NULL,
    name TEXT NOT NULL,
    floor TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (home, name)
);
CREATE TABLE IF NOT EXISTS home_groups (
    home TEXT NOT NULL,
    name TEXT NOT NULL,
    members TEXT NOT NULL,
    PRIMARY KEY (home, name)
);
CREATE TABLE IF NOT EXISTS home_automations (
    id INTEGER PRIMARY KEY,
    home TEXT NOT NULL,
    said TEXT NOT NULL,
    spec TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    last_run REAL
);
CREATE TABLE IF NOT EXISTS home_automation_runs (
    id INTEGER PRIMARY KEY,
    automation INTEGER NOT NULL,
    at REAL NOT NULL,
    ok INTEGER NOT NULL,
    detail TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS home_waiting (
    id INTEGER PRIMARY KEY,
    automation INTEGER NOT NULL,
    due REAL NOT NULL,
    actions TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS home_readings (
    home TEXT NOT NULL,
    device TEXT NOT NULL,
    at REAL NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (home, device, at)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS home_changes (
    home TEXT NOT NULL,
    device TEXT NOT NULL,
    at REAL NOT NULL,
    old TEXT NOT NULL,
    new TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS home_changes_by ON home_changes (home, device, at);
CREATE TABLE IF NOT EXISTS home_members (
    name TEXT PRIMARY KEY,
    chat TEXT NOT NULL DEFAULT '',
    kinds TEXT NOT NULL,
    homes TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS home_settings (
    home TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (home, key)
);
"""


class HomeStore:
    """SQLite store for the house."""

    def __init__(self, path: str = ":memory:") -> None:
        """Open or create the store.

        Args:
            path (str): Database file; ``:memory:`` for tests. Defaults to ``':memory:'``.
        """
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, factory=SafeConnection)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._conn:
            self._conn.executescript(_SCHEMA)

    def _all(self, sql: str, args: tuple = ()) -> list[dict]:
        """Read rows.

        Args:
            sql (str): The query.
            args (tuple): Its values. Defaults to ``()``.

        Returns:
            list[dict]: The rows.
        """
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, args).fetchall()]

    def _do(self, sql: str, args: tuple = ()) -> int:
        """Change rows.

        Args:
            sql (str): The statement.
            args (tuple): Its values. Defaults to ``()``.

        Returns:
            int: Rows changed.
        """
        with self._lock, self._conn:
            return self._conn.execute(sql, args).rowcount

    # -- devices, rooms, groups ------------------------------------------------
    def device_notes(self, home: str) -> dict[str, dict]:
        """What you said about devices: names, rooms, and devices you added by hand.

        Args:
            home (str): The property.

        Returns:
            dict[str, dict]: Device id -> its row.
        """
        return {r["id"]: r for r in self._all("SELECT * FROM home_devices WHERE home=?", (home,))}

    def note_device(self, home: str, id: str, **fields: Any) -> None:
        """Set something about a device.

        Args:
            home (str): The property.
            id (str): The device.
            **fields (Any): Any of ``name``, ``room``, ``kind``, ``watts``, ``state`` and ``hidden``.
        """
        allowed = {k: v for k, v in fields.items() if k in ("name", "room", "kind", "watts", "state", "hidden")}
        with self._lock, self._conn:
            self._conn.execute("INSERT OR IGNORE INTO home_devices (home, id) VALUES (?,?)", (home, id))
            for k, v in allowed.items():
                self._conn.execute(f"UPDATE home_devices SET {k}=? WHERE home=? AND id=?", (v, home, id))     # noqa: S608 (k is from the list above)

    def forget_device(self, home: str, id: str) -> None:
        """Forget what you said about a device, and one you added by hand altogether.

        Args:
            home (str): The property.
            id (str): The device.
        """
        self._do("DELETE FROM home_devices WHERE home=? AND id=?", (home, id))

    def rename_device_id(self, home: str, old: str, new: str) -> None:
        """Give a new device the name, room, groups, automations and history of the one it replaces.

        Args:
            home (str): The property.
            old (str): The old device's id.
            new (str): The new device's id.
        """
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM home_devices WHERE home=? AND id=?", (home, new))
            for t, c in (("home_devices", "id"), ("home_changes", "device")):
                self._conn.execute(f"UPDATE {t} SET {c}=? WHERE home=? AND {c}=?", (new, home, old))          # noqa: S608
            self._conn.execute("UPDATE OR IGNORE home_readings SET device=? WHERE home=? AND device=?", (new, home, old))
            for t, c in (("home_groups", "members"), ("home_automations", "spec")):
                self._conn.execute(f"UPDATE {t} SET {c}=replace({c}, ?, ?) WHERE home=?", (json.dumps(old), json.dumps(new), home))    # noqa: S608

    def rooms(self, home: str) -> dict[str, str]:
        """The rooms you registered.

        Args:
            home (str): The property.

        Returns:
            dict[str, str]: Room -> floor.
        """
        return {r["name"]: r["floor"] for r in self._all("SELECT name, floor FROM home_rooms WHERE home=? ORDER BY name", (home,))}

    def set_room(self, home: str, name: str, floor: Optional[str] = None) -> None:
        """Register a room, or put it on a floor.

        Args:
            home (str): The property.
            name (str): The room.
            floor (Optional[str]): Its floor; unchanged when omitted. Optional.
        """
        self._do("INSERT OR IGNORE INTO home_rooms (home, name) VALUES (?,?)", (home, name.lower()))
        if floor is not None:
            self._do("UPDATE home_rooms SET floor=? WHERE home=? AND name=?", (floor.lower(), home, name.lower()))

    def drop_room(self, home: str, name: str) -> bool:
        """Remove a room; its devices have no room afterwards.

        Args:
            home (str): The property.
            name (str): The room.

        Returns:
            bool: True if there was one.
        """
        self._do("UPDATE home_devices SET room='' WHERE home=? AND room=?", (home, name.lower()))
        return self._do("DELETE FROM home_rooms WHERE home=? AND name=?", (home, name.lower())) > 0

    def groups(self, home: str) -> dict[str, list[str]]:
        """Your groups. A member is a device id, or ``room:name``.

        Args:
            home (str): The property.

        Returns:
            dict[str, list[str]]: Group -> members.
        """
        return {r["name"]: json.loads(r["members"]) for r in self._all("SELECT name, members FROM home_groups WHERE home=? ORDER BY name", (home,))}

    def set_group(self, home: str, name: str, members: list[str]) -> None:
        """Save a group, or delete it when it has no members.

        Args:
            home (str): The property.
            name (str): Its name.
            members (list[str]): Its members.
        """
        if members:
            self._do("INSERT OR REPLACE INTO home_groups (home, name, members) VALUES (?,?,?)", (home, name.lower(), json.dumps(members)))
        else:
            self._do("DELETE FROM home_groups WHERE home=? AND name=?", (home, name.lower()))

    # -- automations -----------------------------------------------------------
    def add_automation(self, home: str, said: str, spec: dict) -> int:
        """Save an automation.

        Args:
            home (str): The property.
            said (str): Your words.
            spec (dict): Trigger, conditions and actions.

        Returns:
            int: Its number.
        """
        with self._lock, self._conn:
            return int(self._conn.execute("INSERT INTO home_automations (home, said, spec, created_at) VALUES (?,?,?,?)",
                                          (home, said, json.dumps(spec), time.time())).lastrowid)

    def automations(self, home: Optional[str] = None, number: Optional[int] = None) -> list[dict]:
        """Your automations.

        Args:
            home (Optional[str]): Only this property's. Optional.
            number (Optional[int]): Only this one. Optional.

        Returns:
            list[dict]: Your automations.
        """
        rows = self._all("SELECT * FROM home_automations WHERE (? IS NULL OR home=?) AND (? IS NULL OR id=?) ORDER BY id", (home, home, number, number))
        return [{**r, "spec": json.loads(r["spec"])} for r in rows]

    def set_automation(self, number: int, enabled: Optional[bool] = None, ran: Optional[float] = None) -> None:
        """Pause, resume or stamp an automation.

        Args:
            number (int): Its number.
            enabled (Optional[bool]): On or off. Optional.
            ran (Optional[float]): When it last ran. Optional.
        """
        if enabled is not None:
            self._do("UPDATE home_automations SET enabled=? WHERE id=?", (int(enabled), number))
        if ran is not None:
            self._do("UPDATE home_automations SET last_run=? WHERE id=?", (ran, number))

    def drop_automation(self, number: int) -> bool:
        """Delete an automation and anything it still had to do.

        Args:
            number (int): Its number.

        Returns:
            bool: True if there was one.
        """
        self._do("DELETE FROM home_waiting WHERE automation=?", (number,))
        return self._do("DELETE FROM home_automations WHERE id=?", (number,)) > 0

    def log_run(self, number: int, ok: bool, detail: str) -> None:
        """Record what an automation did.

        Args:
            number (int): Its number.
            ok (bool): Whether everything worked.
            detail (str): What happened.
        """
        self._do("INSERT INTO home_automation_runs (automation, at, ok, detail) VALUES (?,?,?,?)", (number, time.time(), int(ok), detail))

    def runs(self, since: float = 0.0, limit: int = 20, number: Optional[int] = None) -> list[dict]:
        """What automations did.

        Args:
            since (float): Only after this time. Defaults to ``0.0``.
            limit (int): How many. Defaults to ``20``.
            number (Optional[int]): Only this automation. Optional.

        Returns:
            list[dict]: The runs, newest first.
        """
        return self._all("SELECT * FROM home_automation_runs WHERE at>? AND (? IS NULL OR automation=?) ORDER BY id DESC LIMIT ?", (since, number, number, limit))

    def wait(self, number: int, due: float, actions: list) -> None:
        """Keep the rest of a sequence for later. It survives a restart.

        Args:
            number (int): The automation.
            due (float): When to go on.
            actions (list): What is left.
        """
        self._do("INSERT INTO home_waiting (automation, due, actions) VALUES (?,?,?)", (number, due, json.dumps(actions)))

    def take_waiting(self, now: float) -> list[dict]:
        """Take the sequences whose wait is over.

        Args:
            now (float): The time now.

        Returns:
            list[dict]: ``automation``, ``due`` and ``actions``.
        """
        with self._lock:
            rows = self._all("SELECT * FROM home_waiting WHERE due<=? ORDER BY due", (now,))
            for r in rows:
                self._do("DELETE FROM home_waiting WHERE id=?", (r["id"],))
        return [{**r, "actions": json.loads(r["actions"])} for r in rows]

    # -- readings and changes ----------------------------------------------------
    def add_readings(self, home: str, rows: list[tuple[str, float]], at: float) -> None:
        """Record numbers.

        Args:
            home (str): The property.
            rows (list[tuple[str, float]]): Device and value.
            at (float): When.
        """
        with self._lock, self._conn:
            self._conn.executemany("INSERT OR REPLACE INTO home_readings (home, device, at, value) VALUES (?,?,?,?)", [(home, d, at, v) for d, v in rows])

    def readings(self, home: str, device: str, since: float, until: float = 1e12) -> list[tuple[float, float]]:
        """A device's numbers over time.

        Args:
            home (str): The property.
            device (str): The device it is about.
            since (float): From.
            until (float): Up to this time. Defaults to ``1000000000000.0``.

        Returns:
            list[tuple[float, float]]: Time and value, oldest first.
        """
        return [(r["at"], r["value"]) for r in self._all("SELECT at, value FROM home_readings WHERE home=? AND device=? AND at>=? AND at<? ORDER BY at", (home, device, since, until))]

    def last_before(self, home: str, device: str, at: float) -> Optional[tuple[float, float]]:
        """The last number before a time.

        Args:
            home (str): The property.
            device (str): The device it is about.
            at (float): The time.

        Returns:
            Optional[tuple[float, float]]: Time and value, or None.
        """
        rows = self._all("SELECT at, value FROM home_readings WHERE home=? AND device=? AND at<? ORDER BY at DESC LIMIT 1", (home, device, at))
        return (rows[0]["at"], rows[0]["value"]) if rows else None

    def add_change(self, home: str, device: str, at: float, old: str, new: str) -> None:
        """Record that a device changed state.

        Args:
            home (str): The property.
            device (str): The device it is about.
            at (float): When.
            old (str): From.
            new (str): The new value.
        """
        self._do("INSERT INTO home_changes (home, device, at, old, new) VALUES (?,?,?,?,?)", (home, device, at, old, new))

    def changes(self, home: str, since: float, device: Optional[str] = None, until: float = 1e12) -> list[dict]:
        """State changes.

        Args:
            home (str): The property.
            since (float): From.
            device (Optional[str]): Only this device. Optional.
            until (float): Up to this time. Defaults to ``1000000000000.0``.

        Returns:
            list[dict]: The changes, oldest first.
        """
        return self._all("SELECT * FROM home_changes WHERE home=? AND at>=? AND at<? AND (? IS NULL OR device=?) ORDER BY at", (home, since, until, device, device))

    def tidy(self, now: float) -> None:
        """Thin old readings to one an hour after 30 days, and drop everything after two years.

        Args:
            now (float): The time now.
        """
        month, years = now - 30 * 86400, now - 730 * 86400
        self._do("DELETE FROM home_readings WHERE at<? AND EXISTS (SELECT 1 FROM home_readings k WHERE k.home=home_readings.home AND k.device=home_readings.device "
                 "AND k.at>home_readings.at AND CAST(k.at/3600 AS INTEGER)=CAST(home_readings.at/3600 AS INTEGER))", (month,))
        for t in ("home_readings", "home_changes", "home_automation_runs"):
            self._do(f"DELETE FROM {t} WHERE at<?", (years,))                                                 # noqa: S608

    # -- people and settings -------------------------------------------------------
    def members(self) -> dict[str, dict]:
        """People with limited access.

        Returns:
            dict[str, dict]: Name -> ``chat``, ``kinds`` and ``homes``.
        """
        return {r["name"]: {"chat": r["chat"], "kinds": json.loads(r["kinds"]), "homes": json.loads(r["homes"])} for r in self._all("SELECT * FROM home_members ORDER BY name")}

    def set_member(self, name: str, chat: str, kinds: list[str], homes: list[str]) -> None:
        """Save what someone may control.

        Args:
            name (str): The person.
            chat (str): Their Telegram chat id, or empty.
            kinds (list[str]): Kinds of device they may control.
            homes (list[str]): Properties; empty for all.
        """
        self._do("INSERT OR REPLACE INTO home_members (name, chat, kinds, homes) VALUES (?,?,?,?)", (name.lower(), chat, json.dumps(kinds), json.dumps(homes)))

    def drop_member(self, name: str) -> bool:
        """Remove someone.

        Args:
            name (str): The person.

        Returns:
            bool: True if they were there.
        """
        return self._do("DELETE FROM home_members WHERE name=?", (name.lower(),)) > 0

    def setting(self, home: str, key: str, default: Any = None) -> Any:
        """Read a setting of a home.

        Args:
            home (str): The property; empty for all of them.
            key (str): Its name.
            default (Any): When it isn't set. Optional.

        Returns:
            Any: A setting of a home.
        """
        rows = self._all("SELECT value FROM home_settings WHERE home=? AND key=?", (home, key))
        return json.loads(rows[0]["value"]) if rows else default

    def set_setting(self, home: str, key: str, value: Any) -> None:
        """Save a setting.

        Args:
            home (str): The property; empty for all of them.
            key (str): Its name.
            value (Any): The value; None removes it.
        """
        if value is None:
            self._do("DELETE FROM home_settings WHERE home=? AND key=?", (home, key))
        else:
            self._do("INSERT OR REPLACE INTO home_settings (home, key, value) VALUES (?,?,?)", (home, key, json.dumps(value)))
