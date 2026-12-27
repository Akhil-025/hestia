"""
modules/chronos/planning.py

The intents for time blocks (modules/chronos/blocks.py): set time aside,
plan backward from a deadline, say a block is done or needs longer, and
snooze a reminder until you're next free. Also the check-in when a block
ends, run from the heartbeat.
"""
from __future__ import annotations

import logging
import re
from datetime import date, datetime, time, timedelta
from typing import Any, Optional

logger = logging.getLogger(__name__)

PLANNING_INTENTS = frozenset({"block_time", "plan_backward", "block_done", "extend_block", "smart_snooze"})

_SPAN_RE = re.compile(
    r"\b(?:from\s+)?(?P<h1>\d{1,2})(?::(?P<m1>\d{2}))?\s*(?P<ap1>am|pm)?\s*(?:-|to|until|till)\s*"
    r"(?P<h2>\d{1,2})(?::(?P<m2>\d{2}))?\s*(?P<ap2>am|pm)?\b", re.I)
_AT_RE = re.compile(r"\bat\s+(?P<h>\d{1,2})(?::(?P<m>\d{2}))?\s*(?P<ap>am|pm)?\b", re.I)


def _hour(h: int, ap: Optional[str], other_ap: Optional[str] = None) -> int:
    """Turn a clock hour into 24-hour time, guessing afternoon for 1 to 7 with no am/pm.

    Args:
        h (int): Hour as said.
        ap (Optional[str]): ``am``/``pm``, if said.
        other_ap (Optional[str]): The other end's ``am``/``pm``, used when this end has none.

    Returns:
        int: Hour 0 to 23.
    """
    ap = (ap or other_ap or "").lower()
    if ap == "pm" and h < 12:
        return h + 12
    if ap == "am" and h == 12:
        return 0
    if not ap and 1 <= h <= 7:
        return h + 12
    return h


def parse_span(text: str, day: date, tz: Any) -> Optional[tuple[datetime, datetime]]:
    """Read "2 to 4", "from 9:30 to 11am", or "at 3 for 90 minutes" on *day*.

    Args:
        text (str): What you said.
        day (date): The day meant.
        tz (Any): Time zone.

    Returns:
        Optional[tuple[datetime, datetime]]: Start and end, or None.
    """
    from .recurrence import parse_duration
    m = _SPAN_RE.search(text or "")
    if m:
        h1 = _hour(int(m["h1"]), m["ap1"], m["ap2"])
        h2 = _hour(int(m["h2"]), m["ap2"], m["ap1"])
        if not (0 <= h1 < 24 and 0 <= h2 < 24):
            return None
        start = datetime.combine(day, time(h1, int(m["m1"] or 0)), tzinfo=tz)
        end = datetime.combine(day, time(h2, int(m["m2"] or 0)), tzinfo=tz)
        if end <= start and h2 < 12:
            end += timedelta(hours=12)
        return (start, end) if end > start else None
    m = _AT_RE.search(text or "")
    dur = parse_duration(text or "")
    if m and dur:
        h = _hour(int(m["h"]), m["ap"])
        start = datetime.combine(day, time(h, int(m["m"] or 0)), tzinfo=tz)
        return start, start + dur
    return None


def _title(text: str) -> str:
    """The "for ..." part of a block request ("block 2 to 4 for thesis writing" -> "thesis writing").

    Args:
        text (str): What you said.

    Returns:
        str: The title, or ``Focus time``.
    """
    m = re.search(r"\bfor\s+(?!\d+\s*(?:min|minute|hour|hr|h)\b)(?:the\s+|my\s+)?(.+?)\s*(?:tomorrow|today|on\s+\w+.*)?$",
                  text or "", re.I)
    t = (m.group(1) if m else "").strip(" .")
    return t[:1].upper() + t[1:] if t else "Focus time"


def _fmt(d: datetime) -> str:
    """Short clock time ("2:30 PM").

    Args:
        d (datetime): The time.

    Returns:
        str: Formatted time.
    """
    return d.strftime("%I:%M %p").lstrip("0")


class ChronosPlanningMixin:
    """Time-block handlers for ChronosEngine (needs ``self._blocks``, ``self._tz``, ``self._now_in``)."""

    def _busy_for(self, day: date) -> list[Any]:
        """Everything that makes *day* busy: reminders, calendar events, goals and blocks.

        Args:
            day (date): The day it is about.

        Returns:
            list[Any]: Agenda items.
        """
        from . import agenda as agenda_mod
        now = self._now_in(self._tz)
        try:
            return agenda_mod.build_agenda(self._svc, day, self._tz, now, hermes=self._hermes,
                                           artemis=self._artemis, blocks=self._blocks).items
        except Exception:
            logger.debug("busy_for: agenda unavailable", exc_info=True)
            return self._blocks.busy_for(day, self._tz) if self._blocks else []

    def _dispatch_planning(self, intent: str, entities: dict) -> dict:
        """Answer one of ``PLANNING_INTENTS``.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._blocks is None:
            return {"response": "Time blocks aren't available right now.", "data": {}, "confidence": 0.3}
        return getattr(self, f"_p_{intent}")(entities)

    def _p_block_time(self, entities: dict) -> dict:
        """Set time aside ("block 2 to 4 tomorrow for thesis writing").

        Args:
            entities (dict): ``start``/``end`` (ISO) or words in the raw query; ``title``.

        Returns:
            dict: Response dict.
        """
        raw = str(entities.get("raw_query") or "")
        day = self._day_from(raw)
        span = None
        if entities.get("start") and entities.get("end"):
            try:
                span = (datetime.fromisoformat(str(entities["start"])), datetime.fromisoformat(str(entities["end"])))
            except ValueError:
                span = None
        span = span or parse_span(raw, day, self._tz)
        if span is None:
            return {"response": "When? For example: \"block 2 to 4 tomorrow for thesis writing\".", "data": {},
                    "confidence": 0.4}
        start, end = span
        title = str(entities.get("title") or "").strip() or _title(raw)
        clash = [i for i in self._busy_for(start.date()) if getattr(i, "when", None) and not getattr(i, "all_day", False)
                 and i.when < end and (getattr(i, "end", None) or i.when + timedelta(minutes=30)) > start]
        bid = self._blocks.add(title, start, end)
        note = (" It overlaps " + ", ".join(getattr(i, "text", "something") for i in clash[:3]) + ".") if clash else ""
        return {"response": f"Blocked {_fmt(start)} to {_fmt(end)} {start:%a %d %b} for {title}.{note}",
                "data": {"block_id": bid, "start": start.isoformat(), "end": end.isoformat(), "clashes": len(clash)},
                "confidence": 0.9}

    def _p_plan_backward(self, entities: dict) -> dict:
        """Place the hours a task needs in your free time before its deadline, latest first.

        Args:
            entities (dict): ``task``, ``hours`` (or a duration in the words) and ``deadline`` (or a day).

        Returns:
            dict: Response dict.
        """
        from . import clock as clk
        from .blocks import plan_backward
        from .recurrence import parse_duration
        raw = str(entities.get("raw_query") or "")
        now = self._now_in(self._tz)
        dur = None
        if entities.get("hours"):
            try:
                dur = timedelta(hours=float(entities["hours"]))
            except (TypeError, ValueError):
                dur = None
        dur = dur or parse_duration(raw)
        if not dur:
            return {"response": "How long will it take? For example: \"I need 6 hours for the report before "
                                "Friday\".", "data": {}, "confidence": 0.4}
        dl_day = None
        if entities.get("deadline"):
            dl_day = clk.parse_day(str(entities["deadline"]), now.date(), "future")
        if dl_day is None:
            m = re.search(r"\b(?:before|by|until|due)\s+(.+?)(?:[,.]|$)", raw, re.I)
            dl_day = clk.parse_day(m.group(1).strip(), now.date(), "future") if m else None
        if dl_day is None:
            return {"response": "By when? Say \"before Friday\" or \"by the 20th\".", "data": {}, "confidence": 0.4}
        deadline = datetime.combine(dl_day, time(0, 0), tzinfo=self._tz)     # done before that day starts
        task = str(entities.get("task") or "").strip() or _title(re.sub(r"\b(?:before|by)\s+.+$", "", raw, flags=re.I))
        blocks, short = plan_backward(int(dur.total_seconds() // 60), deadline, now, self._busy_for, self._tz)
        if not blocks:
            return {"response": f"There's no free time before {dl_day:%A %d %b} for {task}.",
                    "data": {"blocks": [], "missing_minutes": short}, "confidence": 0.7}
        plan = f"{task} by {dl_day.isoformat()}"
        for s, e in blocks:
            self._blocks.add(task, s, e, plan=plan)
        lines = [f"- {s:%a %d %b} {_fmt(s)} to {_fmt(e)}" for s, e in blocks]
        tail = (f"\n{short // 60} h {short % 60} min didn't fit; free up some time or move the deadline."
                if short else "")
        return {"response": f"Planned {task} in {len(blocks)} block{'s' if len(blocks) != 1 else ''} before "
                            f"{dl_day:%A %d %b}:\n" + "\n".join(lines) + tail,
                "data": {"blocks": [(s.isoformat(), e.isoformat()) for s, e in blocks], "missing_minutes": short},
                "confidence": 0.9}

    def _p_block_done(self, entities: dict) -> dict:
        """Mark the current (or most recent) block done.

        Args:
            entities (dict): ``block_id``. Optional.

        Returns:
            dict: Response dict.
        """
        now = self._now_in(self._tz)
        b = self._blocks.get(int(entities["block_id"])) if str(entities.get("block_id") or "").isdigit() \
            else self._blocks.latest_today(now)
        if b is None:
            return {"response": "There's no time block today to mark done.", "data": {}, "confidence": 0.6}
        self._blocks.set_status(b["id"], "done")
        self._blocks.mark_checked_in(b["id"])
        return {"response": f"Marked \"{b['title']}\" done.", "data": {"block_id": b["id"]}, "confidence": 0.9}

    def _p_extend_block(self, entities: dict) -> dict:
        """Give the current (or just-ended) block more time ("30 more minutes").

        Args:
            entities (dict): ``minutes`` or a duration in the words; ``block_id``. Optional.

        Returns:
            dict: Response dict.
        """
        from .recurrence import parse_duration
        now = self._now_in(self._tz)
        raw = str(entities.get("raw_query") or "")
        mins = entities.get("minutes")
        if not mins:
            d = parse_duration(raw)
            mins = int(d.total_seconds() // 60) if d else 30
        b = self._blocks.latest_today(now)
        if not re.search(r"\bblock\b|\bsession\b", raw, re.I):
            # "Add 5 minutes" with a timer counting down means the timer, unless you're inside a block as well.
            timers = self._timer_board().list()
            in_block = b is not None and b["start"] <= now <= b["end"]
            if timers and in_block:
                return {"response": f"The {timers[0].label} timer or the \"{b['title']}\" block? Say \"add {int(mins)} minutes to "
                                    f"the timer\" or \"extend the block by {int(mins)} minutes\".", "data": {}, "confidence": 0.5}
            if timers:
                return self._timer({"raw_query": f"add {int(mins)} minutes to the timer"})
        if b is None:
            return {"response": "There's no time block to extend.", "data": {}, "confidence": 0.6}
        nb = self._blocks.extend(b["id"], int(mins))
        nxt = [i for i in self._busy_for(now.date()) if getattr(i, "when", None) and getattr(i, "source", "") != "block"
               and b["end"] <= i.when < nb["end"]]
        warn = f" That runs into {nxt[0].text} at {_fmt(nxt[0].when)}." if nxt else ""
        return {"response": f"\"{b['title']}\" now runs until {_fmt(nb['end'])}.{warn}",
                "data": {"block_id": b["id"], "end": nb["end"].isoformat()}, "confidence": 0.9}

    def _p_smart_snooze(self, entities: dict) -> dict:
        """Snooze a reminder until you're next free, judged from your agenda and blocks.

        Args:
            entities (dict): ``task`` to pick which reminder. Optional.

        Returns:
            dict: Response dict.
        """
        from .blocks import next_free_start
        now = self._now_in(self._tz)
        start = next_free_start(self._busy_for(now.date()), now, self._tz)
        if start is None:
            start = datetime.combine(now.date() + timedelta(days=1), time(9, 0), tzinfo=self._tz)
        minutes = max(5, int((start - now).total_seconds() // 60))
        raw = re.sub(r"\b(?:until|till|for when|when)\s+(?:i'?m|i am|i'll be|i will be)\s+(?:free|available|done)\b.*$",
                     "", str(entities.get("raw_query") or ""), flags=re.I).strip()
        res = self._snooze_reminder(dict(entities, raw_query=raw, duration=f"{minutes} minutes"))
        if res.get("data", {}).get("snoozed"):
            res["response"] = f"You're next free at {_fmt(start)}" + (
                "" if start.date() == now.date() else f" {start:%A}") + ". " + res["response"]
        return res

    def check_block_endings(self) -> int:
        """Ask once about each block that just ended: done, or more time? (raised as an alert for Hestia).

        Returns:
            int: How many were asked about.
        """
        if self._blocks is None:
            return 0
        now = self._now_in(self._tz)
        n = 0
        for b in self._blocks.just_ended(now):
            self._blocks.mark_checked_in(b["id"])
            self.events.publish("alert.raised", {
                "text": f"Your block \"{b['title']}\" just ended. Done, or want more time? "
                        "Say \"block done\" or \"30 more minutes\".",
                "urgency": "high", "kind": "block_end", "why": "A time block you set ended."})
            n += 1
        return n

    def run_background_jobs(self) -> int:
        """Heartbeat hook: check in on time blocks that just ended.

        Returns:
            int: How many were asked about.
        """
        try:
            return self.check_block_endings()
        except Exception:
            logger.exception("block check-in failed")
            return 0
