"""
modules/hestia/phone_data_skills.py

What your phone measured, in words: screen time, time in an app, unlocks, steps and the rest of the day, and "sync my phone".
The figures come from the Android app (``companion/android``) and are kept by ``core/devices.py``.
"""
from __future__ import annotations

import re
import time
from datetime import date, timedelta
from typing import Any

from core.skills import Skills, listed, plural

SKILLS = Skills("hestia")
_WHEN = r"(?P<when>today|yesterday|this week|last week|this month|(?:in |over )?the (?:last|past) \d{1,2} days|so far)"
_PHONE = r"(?:my |the )?phone"


def _span(words: str, today: date) -> tuple[date, date, str]:
    """The days some words mean.

    Args:
        words (str): Such as "this week"; today when empty.
        today (date): The day that counts as today.

    Returns:
        tuple[date, date, str]: First and last day, and how to say it.
    """
    w = (words or "today").lower()
    if w == "yesterday":
        return today - timedelta(days=1), today - timedelta(days=1), "yesterday"
    if w == "this week":
        return today - timedelta(days=today.weekday()), today, "this week"
    if w == "last week":
        a = today - timedelta(days=today.weekday() + 7)
        return a, a + timedelta(days=6), "last week"
    if w == "this month":
        return today.replace(day=1), today, "this month"
    m = re.search(r"\d+", w)
    if m:
        n = max(1, min(90, int(m[0])))
        return today - timedelta(days=n - 1), today, f"in the last {plural(n, 'day')}"
    return today, today, "today"


def span_of(minutes: float) -> str:
    """Minutes in words.

    Args:
        minutes (float): How many minutes.

    Returns:
        str: Such as ``2 h 15 min``.
    """
    n = round(minutes)
    return f"{n} min" if n < 60 else f"{n // 60} h {n % 60} min" if n % 60 else f"{n // 60} h"


def _phone(core: Any, need: str = "") -> tuple[Any, Any]:
    """The hub and the phone that sends its data.

    Args:
        core (Any): Hestia's core module.
        need (str): What the question is about, for the explanation. Defaults to ``''``.

    Returns:
        tuple[Any, Any]: The hub and the device.

    Raises:
        ValueError: When no phone sends anything.
    """
    from modules.hestia.device_skills import _hub
    hub = _hub(core)
    since = (date.today() - timedelta(days=30)).isoformat()
    rows = [d for d in hub.devices() if hub.days(d.id, since)]
    if not rows:
        raise ValueError(f"No phone has sent {need or 'its data'} yet. On Android, install Hestia's app (Devices page, \"Hey Hestia\" on a phone) and allow it under \"This phone's data\". An iPhone can send steps and sleep with a Shortcuts automation, but Apple lets nothing read its screen time")
    return hub, max(rows, key=lambda d: float(d.info.get("days_at") or 0))


@SKILLS.add("device_usage", rf"(?:what(?:'s| is| was)|how (?:much|high) (?:is|was)|show(?: me)?) my (?P<screen>screen ?time)(?: {_WHEN})?", rf"how (?:(?:long|much time) (?:was i|have i been|did i spend|have i spent|do i spend)|much (?:was i|have i been)) on (?P<app>(?!my list|the project|work\b|.*\bon (?:my|the|this) (?:laptop|computer|pc|desktop)\b|(?:my|the|this) (?:laptop|computer|pc|desktop)\b).+?)(?: {_WHEN})", rf"how (?:long|much time) (?:was i|have i been|did i spend|have i spent) on (?P<app2>{_PHONE}|instagram|whatsapp|youtube|facebook|reddit|x|twitter|snapchat|chrome|telegram|netflix)",
            rf"how (?:often|many times) (?:did|have) i (?P<unlock>unlock(?:ed)?|pick(?:ed)? up|check(?:ed)?) {_PHONE}(?: {_WHEN})?", rf"(?:which|what) apps (?:do|did|have) i use(?:d)? (?P<most>the most|most)(?: {_WHEN})?", rf"(?:my )?screen ?time(?: {_WHEN})?")
def usage(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Screen time, the time in one app, or how often the phone was unlocked.

    Say, for example: "what is my screen time today" or "how long was I on my phone today".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): What and when.

    Returns:
        tuple[str, dict]: The answer.

    Raises:
        ValueError: When the phone doesn't send it.
    """
    hub, d = _phone(core, "its screen time")
    a, b, when = _span(str(m.get("when") or ""), date.today())
    days, apps = hub.days(d.id, a.isoformat(), b.isoformat()), hub.apps(d.id, a.isoformat(), b.isoformat())
    have = [x for x in days.values() if "screen_minutes" in x]
    if not have:
        raise ValueError(f"{d.name} has no screen time for {when.removeprefix('in ')}." + (" Open Hestia's app there and allow \"Screen time\" under \"This phone's data\"" if "screen" in (d.info.get("missing") or []) else ""))
    total, unlocks, n = sum(x["screen_minutes"] for x in have), int(sum(x.get("unlocks", 0) for x in have)), len(have)
    data = {"minutes": total, "unlocks": unlocks, "days": n, "apps": apps[:15]}
    if m.get("unlock"):
        return f"You unlocked {d.name} {plural(unlocks, 'time')} {when}" + (f", about {round(unlocks / n)} a day" if n > 1 else "") + ".", data
    app = str(m.get("app") or m.get("app2") or "").strip().lower()
    if app and not re.fullmatch(_PHONE, app):
        hit = [x for x in apps if x["name"].lower() == app] or [x for x in apps if app in x["name"].lower() or app in x["app"].lower()]
        if not hit:
            return f"You didn't use {app} on {d.name} {when}, or only for seconds.", {**data, "app": app}
        x = hit[0]
        return f"{span_of(x['minutes'])} on {x['name']} {when}, opened {plural(x['opened'], 'time')}" + (f"; about {span_of(x['minutes'] / n)} a day" if n > 1 else "") + ".", {**data, "app": x}
    top = listed([f"{x['name']} {span_of(x['minutes'])}" for x in apps[:5]])
    if m.get("most"):
        return (f"Most used {when}: {top}." if apps else f"No app was used {when}."), data
    before = hub.days(d.id, (a - timedelta(days=7)).isoformat(), (a - timedelta(days=1)).isoformat())
    past = [x["screen_minutes"] for x in before.values() if "screen_minutes" in x]
    usual = f" Your average in the week before was {span_of(sum(past) / len(past))} a day." if len(past) >= 3 else ""
    return f"{span_of(total)} on {d.name} {when}" + (f", about {span_of(total / n)} a day" if n > 1 else "") + (f", with {plural(unlocks, 'unlock')}" if unlocks else "") + "." + (f" Most: {top}." if apps else "") + usual, data


@SKILLS.add("device_day", rf"(?:show|give|tell)(?: me)? (?:my phone(?:'s)? data|what my phone measured|my phone(?:'s)? (?:day|summary))(?: {_WHEN})?", rf"what (?:did|has) my phone (?:measured?|recorded?|send|sent|collected?)(?: {_WHEN})?")
def day(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Everything the phone measured.

    Say, for example: "show my phone data" or "how many steps did I take today".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``when``.

    Returns:
        tuple[str, dict]: The figures.
    """
    from modules.hestia.device_skills import _ago
    hub, d = _phone(core)
    a, b, when = _span(str(m.get("when") or ""), date.today())
    days = list(hub.days(d.id, a.isoformat(), b.isoformat()).values())
    if not days:
        raise ValueError(f"{d.name} sent nothing for {when.removeprefix('in ')}")

    def of(k: str, how: str = "sum") -> float:
        """One figure over the days.

        Args:
            k (str): Which.
            how (str): ``sum`` or ``mean``. Defaults to ``'sum'``.

        Returns:
            float: The figure; 0 when unknown.
        """
        v = [x[k] for x in days if x.get(k)]
        return (sum(v) if how == "sum" else sum(v) / len(v)) if v else 0.0
    nights = sum(bool(x.get("sleep_hours")) for x in days)
    bits = [of("steps") and f"{of('steps'):,.0f} steps" + (f" ({of('distance_km'):.1f} km)" if of("distance_km") else ""), of("screen_minutes") and f"{span_of(of('screen_minutes'))} of screen time", of("unlocks") and plural(int(of("unlocks")), "unlock"),
            nights and (f"{of('sleep_hours', 'mean'):.1f} hours of sleep" + (" a night" if nights > 1 else "")), of("heart_avg", "mean") and f"heart rate {of('heart_avg', 'mean'):.0f} on average", of("resting_heart", "mean") and f"resting {of('resting_heart', 'mean'):.0f}",
            of("workout_minutes") and f"{span_of(of('workout_minutes'))} of workouts", of("weight_kg", "mean") and f"{of('weight_kg', 'mean'):.1f} kg", of("mobile_mb") and f"{of('mobile_mb') / 1000:.1f} GB of mobile data"]
    lacks = d.info.get("missing") or []
    names = {"steps": "steps", "screen": "screen time", "health": "Health Connect", "traffic": "data use", "place": "location"}
    return f"{d.name} {when}: " + listed([x for x in bits if x] or ["nothing measured yet"]) + f". Last sent {_ago(float(d.info.get('days_at') or 0))}." + (f" Not allowed on the phone yet: {listed([names.get(x, x) for x in lacks])}." if lacks else ""), {"days": days}


@SKILLS.add("device_sync", rf"(?:sync|refresh|update|fetch)(?: the)? (?:data (?:from|of) )?{_PHONE}(?:'s)?(?: data| now)?", rf"(?:get|pull) (?:the )?(?:latest |new )?data from {_PHONE}")
def sync(core: Any, text: str, m: dict) -> str:
    """Ask the phone to send its data now.

    Say, for example: "sync my phone".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Nothing.

    Returns:
        str: How it went.

    Raises:
        ValueError: When no phone can be asked.
    """
    from modules.hestia.device_skills import _ago, _hub
    hub = _hub(core)
    rows = [d for d in hub.devices() if "sync" in (d.info.get("actions") or [])]
    if not rows:
        raise ValueError("No phone runs version 1.3 of Hestia's Android app yet. The Devices page has it, under \"Hey Hestia\" on a phone")
    out = []
    for d in rows:
        if d.online(time.time()) and hub.ask(d, "sync", {}, wait=20, keep=60)["state"] == "done":
            out.append(f"{d.name} has sent its data.")
        else:
            out.append(f"{d.name} can't be asked right now; it last sent {_ago(float(d.info.get('days_at') or d.seen))}. It sends by itself every quarter of an hour, and at once when you open the app there.")
    return " ".join(out)


@SKILLS.add("device_dashboard", r"(?:open|show|show me|go to)(?: me)? (?:the |my )?(?:command cent(?:er|re)|control cent(?:er|re)|mission control)")
def dashboard(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Where the command centre is.

    Say, for example: "open the command centre".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Nothing.

    Returns:
        tuple[str, dict]: The address.
    """
    base = str(getattr(getattr(core, "devices", None), "address", "") or "http://127.0.0.1:5000")
    return f"The command centre is at {base}/command: every device, your phone's day, protection, the house and what I'm working on, live.", {"url": base + "/command"}
