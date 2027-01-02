"""
modules/hermes/agenda.py

Hestia's own calendar, kept on this computer, so that appointments work without any account. It can also show calendars that others
publish as a link (an iCal address of Google, Outlook, Apple or a college); those are read, never changed.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterator, Optional
from zoneinfo import ZoneInfo

from core.google_agent import CalendarEvent
from modules.hermes.letters import PostError

logger = logging.getLogger(__name__)
_MOST = 2000


def _unfold(text: str) -> list[str]:
    """The lines of a calendar file.

    Args:
        text (str): The file.

    Returns:
        list[str]: Whole lines.
    """
    return re.sub(r"\r?\n[ \t]", "", text.replace("\r\n", "\n")).split("\n")


def _clean(v: str) -> str:
    """A text value without its escapes.

    Args:
        v (str): The value.

    Returns:
        str: The words.
    """
    return v.replace("\\n", "\n").replace("\\N", "\n").replace("\\,", ",").replace("\\;", ";").replace("\\\\", "\\").strip()


def _time(v: str, params: str, tz: Any) -> Any:
    """A time of a calendar file.

    Args:
        v (str): Such as ``20270202T150000Z``.
        params (str): Such as ``TZID=Asia/Kolkata``.
        tz (Any): Your time zone, when none is given.

    Returns:
        Any: A time with its zone, or a date for a whole day.
    """
    v = v.strip()
    if re.fullmatch(r"\d{8}", v):
        return datetime.strptime(v, "%Y%m%d").date()
    t = datetime.strptime(v.rstrip("Z")[:15], "%Y%m%dT%H%M%S")
    if v.endswith("Z"):
        return t.replace(tzinfo=ZoneInfo("UTC"))
    zone = re.search(r"TZID=\"?([^;\":]+)", params)
    try:
        return t.replace(tzinfo=ZoneInfo(zone[1]) if zone else tz)
    except Exception:                                                        # Outlook writes names of its own
        return t.replace(tzinfo=ZoneInfo("Asia/Kolkata") if zone and "India" in zone[1] else tz)


def parse(text: str, tz: Any) -> list[dict]:
    """The appointments of a calendar file.

    Args:
        text (str): The file.
        tz (Any): Your time zone.

    Returns:
        list[dict]: ``uid``, ``title``, ``start``, ``end``, ``location``, ``notes``, ``rule``, ``without`` and ``instead``.
    """
    rows: list[dict] = []
    row: Optional[dict] = None
    inner = 0
    for line in _unfold(text):
        up = line.strip().upper()
        if up == "BEGIN:VEVENT":
            row, inner = {"without": [], "rule": "", "instead": None, "location": "", "notes": "", "title": "(no title)", "uid": "", "end": None}, 0
        elif row is None:
            continue
        elif up.startswith("BEGIN:"):
            inner += 1                                                       # an alarm inside
        elif up == "END:VEVENT":
            if row.get("start") is not None and row.get("status") != "CANCELLED":
                if row["end"] is None:
                    row["end"] = row["start"] + (row.pop("length", None) or (timedelta(hours=1) if isinstance(row["start"], datetime) else timedelta(days=1)))
                rows.append(row)
            row = None
        elif up.startswith("END:"):
            inner -= 1
        elif not inner and (m := re.match(r"([A-Z-]+)((?:;[^:\"]*(?:\"[^\"]*\"[^:\"]*)*)?):(.*)$", line, re.I | re.S)):
            k, p, v = m[1].upper(), m[2], m[3]
            try:
                if k in ("DTSTART", "DTEND", "RECURRENCE-ID"):
                    row[{"DTSTART": "start", "DTEND": "end", "RECURRENCE-ID": "instead"}[k]] = _time(v, p, tz)
                elif k == "EXDATE":
                    row["without"] += [_time(x, p, tz) for x in v.split(",")]
                elif k == "RRULE":
                    row["rule"] = v.strip()
                elif k == "DURATION" and (d := re.fullmatch(r"P(?:(\d+)W)?(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:\d+S)?)?", v.strip())):
                    w, dd, h, mi = (int(x or 0) for x in d.groups())
                    row["length"] = timedelta(weeks=w, days=dd, hours=h, minutes=mi)
                elif k in ("SUMMARY", "LOCATION", "DESCRIPTION", "UID", "STATUS"):
                    row[{"SUMMARY": "title", "LOCATION": "location", "DESCRIPTION": "notes", "UID": "uid", "STATUS": "status"}[k]] = _clean(v)
            except ValueError:
                logger.debug("a calendar line couldn't be read", exc_info=True)
    return rows


def occurrences(rows: list[dict], start: datetime, end: datetime, tz: Any) -> Iterator[tuple[dict, Any, Any]]:
    """When appointments take place within a time, repeated ones each time.

    Args:
        rows (list[dict]): From ``parse``.
        start (datetime): From.
        end (datetime): To.
        tz (Any): Your time zone.

    Yields:
        tuple[dict, Any, Any]: The appointment, its start and its end.
    """
    from dateutil.rrule import rrulestr

    def at(v: Any) -> datetime:
        """A date or time as a time.

        Args:
            v (Any): It.

        Returns:
            datetime: With its zone.
        """
        return v if isinstance(v, datetime) else datetime.combine(v, datetime.min.time(), tz)
    moved = {(r["uid"], at(r["instead"])) for r in rows if r["instead"] is not None}
    for r in rows:
        long = at(r["end"]) - at(r["start"])
        if not r["rule"] or r["instead"] is not None:
            if at(r["start"]) < end and at(r["end"]) > start:
                yield r, r["start"], r["end"]
            continue
        first = at(r["start"])
        try:
            rule = re.sub(r"UNTIL=(\d{8})(T\d{6}Z?)?", lambda m: "UNTIL=" + _time(m[1] + (m[2] or "T235959"), "", first.tzinfo).astimezone(ZoneInfo("UTC")).strftime("%Y%m%dT%H%M%SZ"), r["rule"])
            days = rrulestr(rule, dtstart=first)
            skip = {at(x) for x in r["without"]}
            for n, t in enumerate(days.xafter(start - long, inc=True)):
                if t >= end or n > 400:
                    break
                if t + long > start and t not in skip and (r["uid"], t) not in moved:
                    yield r, (t.date() if not isinstance(r["start"], datetime) else t), ((t + long).date() if not isinstance(r["start"], datetime) else t + long)
        except (ValueError, TypeError):
            logger.debug("a repeat rule couldn't be read", exc_info=True)


class Agenda:
    """Your appointments on this computer, and calendars behind links."""

    def __init__(self, path: str = "data/hermes/agenda.db", tz: str = "Asia/Kolkata", links: Optional[dict[str, str]] = None, fetch: Optional[Callable[[str], str]] = None) -> None:
        """Open the calendar.

        Args:
            path (str): The file. Defaults to ``'data/hermes/agenda.db'``.
            tz (str): Your time zone. Defaults to ``'Asia/Kolkata'``.
            links (Optional[dict[str, str]]): Name to iCal address. Optional.
            fetch (Optional[Callable[[str], str]]): Gets an address. Optional.
        """
        self._path, self.tz, self.links, self._fetch = path, ZoneInfo(tz), dict(links or {}), fetch or _get
        self._seen: dict[str, tuple[float, list[dict]]] = {}
        self.trouble = ""
        self._lock = threading.RLock()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._db()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS agenda_events (id TEXT PRIMARY KEY, title TEXT, start TEXT, end TEXT, location TEXT, notes TEXT, rule TEXT, without TEXT DEFAULT '[]', waiting INTEGER DEFAULT 0)")

    def _db(self) -> sqlite3.Connection:
        """The file.

        Returns:
            sqlite3.Connection: A new connection.
        """
        return sqlite3.connect(self._path, timeout=10)

    def _own(self) -> list[dict]:
        """Your own appointments in the form of ``parse``.

        Returns:
            list[dict]: All of them.
        """
        with self._lock, closing(self._db()) as db:
            got = db.execute("SELECT id, title, start, end, location, notes, rule, without FROM agenda_events").fetchall()
        when = lambda s: date.fromisoformat(s) if len(s) == 10 else datetime.fromisoformat(s).replace(tzinfo=self.tz)                      # noqa: E731  (kept as wall-clock time)
        return [{"uid": i, "title": t, "start": when(s), "end": when(e), "location": lo, "notes": n, "rule": r, "without": [when(x) for x in json.loads(w or "[]")], "instead": None} for i, t, s, e, lo, n, r, w in got]

    def _linked(self) -> list[tuple[str, dict]]:
        """Appointments behind your links, fetched at most every ten minutes.

        Returns:
            list[tuple[str, dict]]: The calendar's name and the appointment.
        """
        out, self.trouble = [], ""
        for name, url in self.links.items():
            at, rows = self._seen.get(name, (0.0, []))
            if time.monotonic() - at > 600 or not at:
                try:
                    rows = parse(self._fetch(url), self.tz)[:_MOST]
                    self._seen[name] = (time.monotonic(), rows)
                except Exception:
                    logger.warning("The calendar %s couldn't be fetched.", name)   # never the address: who has it can read the calendar
                    self.trouble = f"I couldn't reach the calendar {name}" + (", so I use what I saw last" if rows else "")
            out += [(name, r) for r in rows]
        return out

    def between(self, start: datetime, end: datetime, most: int = 50) -> list[CalendarEvent]:
        """What takes place within a time.

        Args:
            start (datetime): From.
            end (datetime): To.
            most (int): How many at most. Defaults to ``50``.

        Returns:
            list[CalendarEvent]: The soonest first.
        """
        start, end = (t if t.tzinfo else t.replace(tzinfo=self.tz) for t in (start, end))
        out = [CalendarEvent(f"own|{r['uid']}|{s.isoformat()}", r["title"], s.isoformat(), e.isoformat(), r["location"], r["notes"]) for r, s, e in occurrences(self._own(), start, end, self.tz)]
        by: dict[str, list[dict]] = {}
        for name, r in self._linked():
            by.setdefault(name, []).append(r)
        for name, rows in by.items():
            for r, s, e in occurrences(rows, start, end, self.tz):
                a, b = (x.astimezone(self.tz).isoformat() if isinstance(x, datetime) else x.isoformat() for x in (s, e))
                out.append(CalendarEvent(f"link|{name}|{r['uid']}", r["title"], a, b, r["location"], r["notes"]))
        return sorted(out, key=lambda e: (e.start[:10], "T" in e.start, e.start))[:most]

    def add(self, title: str, start: Any, end: Any, location: str = "", notes: str = "", rule: str = "", waiting: bool = False) -> str:
        """Write an appointment down.

        Args:
            title (str): What.
            start (Any): From; a date for a whole day.
            end (Any): To.
            location (str): Where. Defaults to ``''``.
            notes (str): More words. Defaults to ``''``.
            rule (str): How it repeats, in the form of calendar files. Defaults to ``''``.
            waiting (bool): Whether it should go to Google once that works again. Defaults to ``False``.

        Returns:
            str: Its id.
        """
        i = uuid.uuid4().hex[:12]
        text = lambda t: (t.astimezone(self.tz) if t.tzinfo else t).replace(tzinfo=None).isoformat(timespec="minutes") if isinstance(t, datetime) else t.isoformat()             # noqa: E731
        with self._lock, closing(self._db()) as db, db:
            db.execute("INSERT INTO agenda_events (id, title, start, end, location, notes, rule, waiting) VALUES (?,?,?,?,?,?,?,?)", (i, title, text(start), text(end), location, notes, rule.removeprefix("RRULE:"), int(waiting)))
        return i

    def drop(self, event_id: str, all_times: bool = False) -> bool:
        """Take an appointment out; of a repeated one only that time.

        Args:
            event_id (str): From ``between``.
            all_times (bool): Every time of a repeated one. Defaults to ``False``.

        Returns:
            bool: Whether it was there.

        Raises:
            PostError: For a calendar that is only read.
        """
        kind, _, rest = event_id.partition("|")
        if kind == "link":
            raise PostError(f"That is in the calendar {rest.split('|')[0]}, which I can only read. Change it there")
        i, _, when = rest.partition("|")
        with self._lock, closing(self._db()) as db, db:
            row = db.execute("SELECT rule, without FROM agenda_events WHERE id=?", (i,)).fetchone()
            if row is None:
                return False
            if row[0] and when and not all_times:
                t = when if len(when) == 10 else datetime.fromisoformat(when).replace(tzinfo=None).isoformat(timespec="minutes")
                db.execute("UPDATE agenda_events SET without=? WHERE id=?", (json.dumps([*json.loads(row[1] or "[]"), t]), i))
            else:
                db.execute("DELETE FROM agenda_events WHERE id=?", (i,))
        return True

    def waiting(self) -> list[dict]:
        """Appointments that Google hasn't got yet.

        Returns:
            list[dict]: In the form of ``parse``.
        """
        with self._lock, closing(self._db()) as db:
            ids = {r[0] for r in db.execute("SELECT id FROM agenda_events WHERE waiting=1")}
        return [r for r in self._own() if r["uid"] in ids]


def _get(url: str) -> str:
    """Fetch a calendar.

    Args:
        url (str): Its address; ``webcal`` counts as ``https``.

    Returns:
        str: The file.

    Raises:
        PostError: When it isn't a calendar.
    """
    import requests
    url = re.sub(r"^webcal:", "https:", url.strip(), flags=re.I)
    if not url.lower().startswith("https://"):
        raise PostError("The address of a calendar begins with https")
    r = requests.get(url, timeout=20, stream=True, headers={"User-Agent": "Hestia"})
    r.raise_for_status()
    data = b"".join(part for n, part in enumerate(r.iter_content(65536)) if n < 160)                 # ten megabytes at most
    text = data.decode("utf-8", "replace")
    if "BEGIN:VCALENDAR" not in text[:2000]:
        raise PostError("That address gives no calendar")
    return text
