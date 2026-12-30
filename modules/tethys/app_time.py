"""
modules/tethys/app_time.py

How long you use each program on this computer. It is off until you say "track my app time". Only the names of programs and minutes a
day are kept, never what a window is called, and nothing is counted while you are away.
"""
from __future__ import annotations

import ctypes
import logging
import re
import subprocess
import sys
import threading
import time
from datetime import date, timedelta
from typing import Any, Callable, Optional

from core.book import book
from core.skills import Skills, listed, plural

logger = logging.getLogger(__name__)
SKILLS = Skills("tethys")
EVERY, AWAY = 5.0, 120.0
_NAMES = {"msedge": "Edge", "chrome": "Chrome", "firefox": "Firefox", "code": "VS Code", "explorer": "File Explorer", "winword": "Word", "excel": "Excel", "powerpnt": "PowerPoint", "olk": "Outlook", "outlook": "Outlook", "ms-teams": "Teams",
          "windowsterminal": "Terminal", "sldworks": "SolidWorks", "acad": "AutoCAD", "ansyswbu": "Ansys Workbench", "matlab": "MATLAB", "vlc": "VLC", "freecad": "FreeCAD", "fusion360": "Fusion", "catia": "CATIA", "cnext": "CATIA", "pycharm64": "PyCharm"}
_IGNORE = {"lockapp", "searchhost", "shellexperiencehost", "startmenuexperiencehost", "applicationframehost", "logonui"}
_PC = r"(?:my |the |this )?(?:laptop|computer|pc|desktop)"
_WHEN = r"(?P<when>today|yesterday|this week|(?:in |over )?the (?:last|past) (?:7 days|week))"


def _front_windows() -> str:
    """The program in front on Windows, unless you are away.

    Returns:
        str: Such as ``chrome``; "" for none.
    """
    import psutil

    class Last(ctypes.Structure):
        """When a key or the mouse was last used."""

        _fields_ = [("size", ctypes.c_uint32), ("tick", ctypes.c_uint32)]
    user, kernel = ctypes.windll.user32, ctypes.windll.kernel32                            # type: ignore[attr-defined]
    last = Last(8, 0)
    if user.GetLastInputInfo(ctypes.byref(last)) and ((kernel.GetTickCount() & 0xFFFFFFFF) - last.tick) % (1 << 32) > AWAY * 1000:
        return ""
    user.GetForegroundWindow.restype = ctypes.c_void_p
    pid = ctypes.c_uint32()
    h = user.GetForegroundWindow()
    if not h:
        return ""
    user.GetWindowThreadProcessId(ctypes.c_void_p(h), ctypes.byref(pid))
    return psutil.Process(pid.value).name().lower().removesuffix(".exe")


def _front_linux() -> str:
    """The program in front on Linux with X11.

    Returns:
        str: Such as ``firefox``; "" for none.
    """
    import psutil
    r = subprocess.run(["xdotool", "getactivewindow", "getwindowpid"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5)
    return psutil.Process(int(r.stdout)).name().lower() if r.stdout.strip().isdigit() else ""


def shown(program: str) -> str:
    """A program's name as people say it.

    Args:
        program (str): Such as ``winword``.

    Returns:
        str: Such as "Word".
    """
    return _NAMES.get(program, program.replace("_", " ").replace("-", " ").title())


class Clock:
    """Counts in the background."""

    def __init__(self, front: Optional[Callable[[], str]] = None) -> None:
        """Prepare it.

        Args:
            front (Optional[Callable[[], str]]): Names the program in front; for tests. Optional.
        """
        self.front = front or (_front_windows if sys.platform == "win32" else _front_linux)
        self._held: dict[tuple[str, str], float] = {}
        self._off = threading.Event()
        self._lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None

    def tick(self, seconds: float = EVERY) -> None:
        """Count the program in front for some seconds.

        Args:
            seconds (float): How long since the last time. Defaults to ``5.0``.
        """
        name = self.front()
        if name and name not in _IGNORE:
            with self._lock:
                k = (date.today().isoformat(), name)
                self._held[k] = self._held.get(k, 0.0) + seconds

    def save(self) -> None:
        """Write what was counted."""
        with self._lock:
            store = book("tethys")
            for day in sorted({d for d, _ in self._held}):
                have = dict((store.all("app_time", day) or [{}])[-1].get("seconds") or {})
                keys = [key for key in self._held if key[0] == day]
                for key in keys:
                    name = key[1]
                    have[name] = round(have.get(name, 0) + self._held[key])
                store.put("app_time", day, seconds=have)
                for key in keys:
                    del self._held[key]

    def start(self) -> None:
        """Count from now on."""
        if self.thread is None or not self.thread.is_alive():
            self._off.clear()
            self.thread = threading.Thread(target=self._loop, daemon=True, name="tethys-app-time")
            self.thread.start()

    def stop(self) -> None:
        """Stop counting."""
        self._off.set()
        self.save()

    def _loop(self) -> None:
        """Look every few seconds, and write once a minute."""
        n = faults = 0
        while not self._off.wait(EVERY):
            try:
                self.tick()
                faults = 0
            except Exception:                                                            # a program that has just closed; on a desktop without this, always
                faults += 1
                if faults == 20:
                    logger.warning("App time can't see which program is in front here, so it stopped counting.", exc_info=True)
                    return
            n += 1
            if n % 12 == 0:
                try:
                    self.save()
                except Exception:
                    logger.exception("App time save failed. Retrying next minute.")


CLOCK = Clock()


def _on() -> bool:
    """Whether you switched it on.

    Returns:
        bool: True if so.
    """
    return bool((book("tethys").all("setting", "app_time") or [{}])[-1].get("on"))


def resume() -> None:
    """Go on counting after a start, if it was on."""
    try:
        if _on():
            CLOCK.start()
    except Exception:
        logger.warning("App time couldn't start.", exc_info=True)


@SKILLS.add("tethys_app_time", r"(?P<on>(?:start |please )?(?:track(?:ing)?|record(?:ing)?|count(?:ing)?) (?:my |the )?(?:app|program|laptop|computer) (?:time|usage))", r"(?P<off>(?:stop|end|turn off) (?:tracking|recording|counting)? ?(?:my |the )?(?:app|program|laptop|computer) (?:time|usage)(?: tracking)?)",
            r"(?P<gone>(?:delete|forget|clear) (?:all )?(?:my |the )?(?:app|laptop|computer) (?:time|usage)(?: history| records?| data)?)",
            rf"(?:what|which) (?:apps|programs) (?:did|have) i used? on {_PC}(?: {_WHEN})?", rf"(?:my |show (?:me )?my |what(?:'s| is| was) my )?(?:app|laptop|computer) (?:time|usage)(?: {_WHEN})?",
            rf"how (?:long|much time) (?:was i|have i been|did i (?:spend|use)|have i spent)(?: on| in)? (?P<app>.+?) on {_PC}(?: {_WHEN})?", rf"how (?:long|much time) (?:was i|have i been|did i spend|have i spent) on {_PC}(?: {_WHEN})?")
def app_time(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """How long you used each program on this computer.

    Say, for example: "track my app time", then "what apps did I use on my laptop today".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``on``, ``off``, ``gone``, ``app`` or ``when``.

    Returns:
        tuple[str, dict]: The hours by program.

    Raises:
        ValueError: When nothing was counted.
    """
    b = book("tethys")
    if m.get("on") or m.get("off"):
        from modules.tethys.file_skills import here
        here(te)
        b.put("setting", "app_time", on=bool(m.get("on")))
        if m.get("off"):
            CLOCK.stop()
            return "I no longer count how long you use programs. What I have stays until you say \"delete my app time\".", {"on": False}
        CLOCK.start()
        return "From now on I count how long you use each program here. I keep only the program's name and the minutes, on this computer.", {"on": True}
    if m.get("gone"):
        rows = b.all("app_time")
        for r in rows:
            b.drop(r["id"])
        return f"I deleted {plural(len(rows), 'day')} of app time.", {"days": len(rows)}
    CLOCK.save()
    when, today = (m.get("when") or "today").lower(), date.today()
    days = [today - timedelta(days=1)] if when == "yesterday" else [today] if when == "today" else [today - timedelta(days=i) for i in range(7)]
    total: dict[str, int] = {}
    for r in b.all("app_time"):
        if r["name"] in {d.isoformat() for d in days}:
            for k, s in r["seconds"].items():
                total[k] = total.get(k, 0) + int(s)
    if not total:
        raise ValueError(f"I counted nothing {when}" if _on() else "I don't count that yet. Say \"track my app time\" and I start")
    say = lambda s: plural(round(s / 60), "minute") if s < 5400 else f"{s / 3600:.1f} hours"                               # noqa: E731
    when = when if when in ("today", "yesterday") else "in the last 7 days"
    if m.get("app"):
        want = re.sub(r"\W", "", m["app"].lower())
        s = sum(v for k, v in total.items() if want in re.sub(r"\W", "", (k + shown(k)).lower()))
        return (f"You used {m['app']} for {say(s)} {when}." if s else f"You didn't use {m['app']} {when}."), {"seconds": s}
    rows = sorted(total.items(), key=lambda r: -r[1])
    return f"{say(sum(total.values()))[:1].upper()}{say(sum(total.values()))[1:]} at the computer {when}: " + listed([f"{shown(k)} {say(s)}" for k, s in rows[:7] if s >= 30] or [shown(rows[0][0])]) + ".", {"seconds": total}
