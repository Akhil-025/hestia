"""
modules/tethys/basic_skills.py

The laptop's everyday controls: sound, playback, brightness, closing and minimising windows, usual folders, a screenshot, locking, sleep.
No language model takes part, so they answer at once. Your other computers have the same through ``modules/hestia/device_skills.py``.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from core.request_origin import is_guest
from core.skills import Skills, confirm
from modules.tethys.file_skills import here, usual

SKILLS = Skills("tethys")
_UP, _DOWN, _MUTE, _NEXT, _BACK, _PLAY = 0xAF, 0xAE, 0xAD, 0xB0, 0xB1, 0xB3
_MINE = r"(?: (?:on|of) (?:my |the |this )?(?:laptop|computer|pc))?"
_NOW = r"(?: please| now)?"


def _windows() -> None:
    """Refuse a guest, and a computer that these controls aren't made for.

    Raises:
        ValueError: When it can't be done.
    """
    if is_guest():
        raise ValueError("Only the owner can control this computer")
    if sys.platform != "win32":
        raise ValueError("I can only control sound, screen and windows on a computer with Windows")


def _press(code: int, times: int = 1) -> None:
    """Press one of the keyboard's media keys.

    Args:
        code (int): The key.
        times (int): How often. Defaults to ``1``.
    """
    import ctypes
    for _ in range(times):
        ctypes.windll.user32.keybd_event(code, 0, 0, 0)                                    # type: ignore[attr-defined]
        ctypes.windll.user32.keybd_event(code, 0, 2, 0)                                    # type: ignore[attr-defined]


@SKILLS.add("tethys_sound", rf"(?P<mute>mute|unmute)(?: (?:the |my )?(?:sound|volume|laptop|computer|pc|it))?{_NOW}", rf"(?:turn |switch )?(?:the |my )?(?:volume|sound){_MINE} (?P<way>up|down|off|on){_NOW}", rf"turn (?P<way2>up|down) (?:the |my )?(?:volume|sound){_MINE}{_NOW}",
            rf"(?P<way3>increase|raise|decrease|lower|reduce) (?:the |my )?(?:volume|sound){_MINE}(?: (?:a (?:bit|little)|more))?{_NOW}", r"(?:make it |a (?:bit|little) )?(?P<way4>louder|quieter|softer)(?: please)?",
            rf"(?:(?:set|turn|change|put|increase|decrease|raise|lower|reduce) )?(?:the |my )?(?:volume|sound){_MINE} (?:to |at )?(?P<n>\d{{1,3}}) ?(?:%|percent)?{_NOW}", rf"(?P<full>full|max|maximum) volume{_NOW}")
def sound(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """Louder, quieter, a certain volume, or no sound on this computer.

    Say, for example: "set volume to 40".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``way``, ``n`` in percent, ``mute`` or ``full``.

    Returns:
        tuple[str, dict]: How it is now.
    """
    _windows()
    way = (m.get("mute") or m.get("way") or m.get("way2") or m.get("way3") or m.get("way4") or "").lower()
    if m.get("n") or m.get("full"):
        level = min(100, int(m.get("n") or 100))
        _press(_DOWN, 50)                                                                  # each press is 2 %, so this is silence from anywhere
        _press(_UP, round(level / 2))
        return f"The volume is at {level}%.", {"level": level}
    if way in ("mute", "off"):
        _press(_UP)                                                                        # a volume key ends a mute, so the next press always mutes
        _press(_DOWN)
        _press(_MUTE)
        return "Muted.", {"muted": True}
    if way in ("unmute", "on"):
        _press(_DOWN)
        _press(_UP)
        return "The sound is on again.", {"muted": False}
    up = way in ("up", "increase", "raise", "louder")
    _press(_UP if up else _DOWN, 5)
    return "Louder." if up else "Quieter.", {"up": up}


@SKILLS.add("tethys_playback", rf"(?P<do>pause|stop|resume|continue|unpause) (?:the |this |my )?(?:music|song|songs|video|playback|track|player|podcast){_MINE}{_NOW}", rf"(?:play |skip to )?(?:the )?(?P<do2>next|previous|last) (?:song|track|video|one){_NOW}", rf"(?P<do3>skip) (?:this|the|it)?(?: ?(?:song|track|one|video))?{_NOW}",
            rf"(?P<do4>play|pause) it(?: again)?{_NOW}")
def playback(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """Pause, go on or skip in whatever is playing on this computer.

    Say, for example: "pause the music".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``do``.

    Returns:
        tuple[str, dict]: What was pressed.
    """
    _windows()
    do = (m.get("do") or m.get("do2") or m.get("do3") or m.get("do4") or "").lower()
    if do in ("next", "skip"):
        _press(_NEXT)
        return "Next one.", {"key": "next"}
    if do in ("previous", "last"):
        _press(_BACK, 2)                                                                   # the first press only goes to the start of this one
        return "The one before.", {"key": "previous"}
    _press(_PLAY)                                                                          # one key both pauses and goes on
    return ("Paused." if do in ("pause", "stop") else "Playing."), {"key": "play"}


@SKILLS.add("tethys_brightness", rf"(?:turn |switch )?(?:the |my )?(?:screen )?brightness{_MINE} (?P<way>up|down){_NOW}", rf"turn (?P<way2>up|down) (?:the |my )?(?:screen )?brightness{_NOW}", rf"(?P<way3>increase|raise|decrease|lower|reduce) (?:the |my )?(?:screen )?brightness{_MINE}{_NOW}",
            rf"(?:(?:set|turn|change|put|increase|decrease|raise|lower|reduce) )?(?:the |my )?(?:screen )?brightness{_MINE} (?:to |at )?(?P<n>\d{{1,3}}) ?(?:%|percent)?{_NOW}", r"make (?:the |my )?screen (?P<way4>brighter|darker|dimmer)")
def brightness(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """Make this laptop's screen brighter or darker.

    Say, for example: "set brightness to 60".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``way``, or ``n`` in percent.

    Returns:
        tuple[str, dict]: How bright it is now.

    Raises:
        ValueError: When the screen doesn't let itself be set.
    """
    _windows()
    way = (m.get("way") or m.get("way2") or m.get("way3") or m.get("way4") or "").lower()
    to = str(max(5, min(100, int(m["n"])))) if m.get("n") else f"[Math]::Max(5, [Math]::Min(100, (Get-CimInstance -Namespace root/wmi WmiMonitorBrightness).CurrentBrightness {'+' if way in ('up', 'increase', 'raise', 'brighter') else '-'} 20))"
    script = f"$ErrorActionPreference='Stop'; $n = {to}; Get-CimInstance -Namespace root/wmi WmiMonitorBrightnessMethods | Invoke-CimMethod -MethodName WmiSetBrightness -Arguments @{{Timeout=0; Brightness=[byte]$n}} | Out-Null; $n"
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Windows didn't answer, so the brightness is as it was") from exc
    if r.returncode or not r.stdout.strip().isdigit():
        raise ValueError("This screen doesn't let programs change its brightness. Use the laptop's own keys or the monitor's buttons")
    return f"The brightness is at {r.stdout.strip()}%.", {"level": int(r.stdout.strip())}


_THIS = re.compile(r"(?:the |this |that |my |current )?(?:app|application|program|window|it)", re.I)


@SKILLS.add("tethys_window", rf"(?P<do>close|quit|exit|minimi[sz]e|hide|maximi[sz]e) (?:the |my |this )?(?P<w>[\w][\w .+#&-]{{0,40}}?)(?: (?:app|application|program|window))?{_NOW}", rf"(?:show|go to) (?:the |my )?(?P<all>desktop){_NOW}", rf"minimi[sz]e (?P<all2>everything|all(?: (?:the |my )?windows)?){_NOW}",
            check=lambda m: bool(m.get("all") or m.get("all2")) or _closes(m.get("w") or ""))
def window(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """Close, minimise or maximise a program's window, or show the desktop. A program with unsaved work asks you itself.

    Say, for example: "close calculator".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``do`` and ``w``, the program; "the app" is the one in front.

    Returns:
        tuple[str, dict]: What happened.

    Raises:
        ValueError: When no such window is open.
    """
    here(te)
    _windows()
    import ctypes

    from modules.tethys.hands_skills import hands
    h = hands()
    if m.get("all") or m.get("all2"):
        h.press("win+d")
        return "Here is the desktop.", {"desktop": True}
    do, name = m["do"].lower(), m["w"].strip()
    found: list[int] = []
    if _THIS.fullmatch(name):
        found = [w for w, _ in h._windows()[:1]]
        name = h._windows()[0][1].split(" - ")[-1] if found else "a window"
    elif (first := h.window(name)) is not None:
        found = [first]
    if not found:
        raise ValueError(f"I see no open window of {name}")
    if do.startswith(("minimi", "hide", "maximi")):
        ctypes.windll.user32.ShowWindow(ctypes.c_void_p(found[0]), 3 if do.startswith("maximi") else 6)          # type: ignore[attr-defined]
        return f"{name.capitalize()} is {'maximised' if do.startswith('maximi') else 'minimised'}.", {"window": name}
    ctypes.windll.user32.PostMessageW(ctypes.c_void_p(found[0]), 0x10, 0, 0)                                      # type: ignore[attr-defined]
    for _ in range(15):
        time.sleep(0.1)
        if not ctypes.windll.user32.IsWindow(ctypes.c_void_p(found[0])) or not ctypes.windll.user32.IsWindowVisible(ctypes.c_void_p(found[0])):      # type: ignore[attr-defined]
            return f"{name.capitalize()} is closed.", {"window": name, "closed": True}
    return f"{name.capitalize()} is still open. It may be asking whether to save something.", {"window": name, "closed": False}


#: What people close that is no program.
_NOT_A_WINDOW = re.compile(r"\b(?:account|deal|goal|task|ticket|issue|position|loan|tab|tabs|door|garage|curtains?|blinds?|valve|gate|session|conversation|chat|trip|project|book|note|file|port|list|reminder|event|habit|circuit|menu|day|month|books|lights?)\b", re.I)


def _closes(name: str) -> bool:
    """Whether "close ..." is about a window: "the app", or a program that this computer has.

    Args:
        name (str): What is to be closed.

    Returns:
        bool: True if so.
    """
    from modules.tethys.hands import words
    n = re.sub(r"\s+", " ", name).strip().lower()
    if _THIS.fullmatch(n):
        return True
    return not _NOT_A_WINDOW.search(n) and (n in words.PROGRAMS or n in _COMMON)


_COMMON = {"whatsapp", "chrome", "google chrome", "edge", "firefox", "brave", "youtube", "spotify", "notepad", "calculator", "word", "excel", "powerpoint", "outlook", "vs code", "vscode", "visual studio code", "telegram", "file explorer", "explorer", "paint", "settings", "task manager", "teams", "zoom", "vlc", "solidworks", "ansys", "matlab", "autocad", "browser", "discord", "steam"}
_PLACE = r"(?P<{}>desktop|documents|downloads|pictures|photos|videos|music)"


@SKILLS.add("tethys_open_place", r"(?:open|show)(?: me)? (?:the |my )?" + _PLACE.format("p") + rf"(?: folder)?{_MINE}{_NOW}", r"(?:open|show)(?: me)? (?:the |my )?folder (?:called |named )?(?P<n>[\w][\w .-]{0,60}?)(?: (?:on|in|from) (?:the |my )?" + _PLACE.format("p2") + r")?(?: folder)?",
            r"open (?:the |my )?(?P<n2>[\w][\w .-]{0,60}?) folder(?: (?:on|in|from) (?:the |my )?" + _PLACE.format("p3") + r")?",
            check=lambda m: not (m.get("p") or "").lower() in ("music", "photos"))
def open_place(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """Open the desktop, the downloads or a folder of yours in the file explorer.

    Say, for example: "open my downloads folder".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``p`` is the usual place, ``n`` the folder in it.

    Returns:
        tuple[str, dict]: What was opened.

    Raises:
        ValueError: When there is no such folder.
    """
    here(te)
    name = (m.get("n") or m.get("n2") or "").strip()
    place = (m.get("p") or m.get("p2") or m.get("p3") or "").lower().replace("photos", "pictures")
    if name:
        spots = [usual(place)] if place else [usual(w) for w in ("desktop", "documents", "downloads")]
        near = [p for s in spots if s.is_dir() for p in s.iterdir() if p.is_dir() and name.lower() in p.name.lower()]
        near.sort(key=lambda p: (p.name.lower() != name.lower(), len(p.name)))
        if not near:
            raise ValueError(f"I find no folder called \"{name}\" {'in ' + place.title() if place else 'on the desktop, in Documents or in Downloads'}")
        to = near[0]
    else:
        to = usual(place)
    _show(to)
    return f"I opened {to.name}.", {"path": str(to)}


def _show(path: Path) -> None:
    """Open a folder or a file the way a double click does.

    Args:
        path (Path): The folder or file.

    Raises:
        ValueError: When this computer can't.
    """
    try:
        if sys.platform == "win32":
            os.startfile(str(path))                                                         # type: ignore[attr-defined]
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as exc:
        raise ValueError(f"I couldn't open {path.name} ({exc.strerror or exc})") from exc


@SKILLS.add("tethys_screenshot", rf"(?:take|make|get|capture)(?: me)? (?:a |the )?(?:screen ?shot|screen ?capture)(?: of (?:my |the |this )?(?:screen|laptop|computer|pc))?{_NOW}", rf"screen ?shot{_NOW}")
def screenshot(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """Keep a picture of this computer's screen in Pictures, Screenshots.

    Say, for example: "take a screenshot".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: Where it is.

    Raises:
        ValueError: When the screen can't be read.
    """
    here(te)
    _windows()
    from PIL import ImageGrab
    folder = usual("pictures") / "Screenshots"
    folder.mkdir(parents=True, exist_ok=True)
    to = folder / time.strftime("Hestia %Y-%m-%d %H%M%S.png")
    try:
        ImageGrab.grab(all_screens=True).save(to)
    except OSError as exc:
        raise ValueError("Windows doesn't let me see the screen now; perhaps it is locked") from exc
    return f"The screenshot is in Pictures, Screenshots: {to.name}.", {"path": str(to)}


@SKILLS.add("tethys_rest", rf"(?P<do>lock) (?:my |the |this )?(?:laptop|computer|pc|screen|windows){_NOW}", rf"(?:put )?(?:my |the |this )(?:laptop|computer|pc) to (?P<do2>sleep){_NOW}", rf"(?P<do3>sleep|suspend) (?:my |the |this )(?:laptop|computer|pc){_NOW}")
def rest(te: Any, text: str, m: dict) -> Any:
    """Lock this computer, or put it to sleep after your yes.

    Say, for example: "lock the laptop".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``do``, or ``sure`` after your yes.

    Returns:
        Any: What happened, or a question.
    """
    _windows()
    import ctypes
    if m.get("sure"):
        ctypes.windll.powrprof.SetSuspendState(0, 0, 0)                                    # type: ignore[attr-defined]
        return "Good night.", {"asleep": True}
    if m.get("do"):
        ctypes.windll.user32.LockWorkStation()                                             # type: ignore[attr-defined]
        return "Locked. I go on working.", {"locked": True}
    return confirm("tethys_rest", {"sleep": "1"}, "While the laptop sleeps, reminders and your phone can't reach me. Put it to sleep?", "put the laptop to sleep")


@SKILLS.add("tethys_battery", rf"(?:how much|what(?:'s| is)(?: my| the)?) (?:battery|charge)(?: level| percentage)?(?: (?:is |do i have )?left| do i have)?{_MINE}{_NOW}", rf"(?:my |the )?battery(?: level| status| percentage)?{_MINE}{_NOW}", r"is (?:my |the )?(?:laptop|computer|pc) (?:charging|plugged in)")
def battery(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """How full this laptop's battery is.

    Say, for example: "how much battery is left".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The charge, and the time left when it is running on it.

    Raises:
        ValueError: When this computer has no battery.
    """
    import psutil
    b = getattr(psutil, "sensors_battery", lambda: None)()
    if b is None:
        raise ValueError("This computer has no battery that I can see")
    left = f", about {b.secsleft // 3600} h {b.secsleft % 3600 // 60} min left" if not b.power_plugged and 0 < b.secsleft < 172800 else ""
    return f"The laptop is at {b.percent:.0f}%{' and plugged in' if b.power_plugged else left}.", {"percent": b.percent, "plugged": bool(b.power_plugged)}


_KINDS = {"word": ".docx", "excel": ".xlsx", "powerpoint": ".pptx", "text": ".txt", "notepad": ".txt"}


@SKILLS.add("tethys_new_file", r"(?:create|make|start|open)(?: me)? (?:a |an )?(?:new |blank |empty )*(?P<k>word|excel|powerpoint|text|notepad) (?:file|document|doc|sheet|workbook|spreadsheet|presentation)(?: (?:called|named|titled) [\"“']?(?P<n>[^\"”'/\\:]{1,80}?)[\"”']?)?(?: (?:on|in|to|inside) (?:my |the )?(?P<p>[\w][\w .-]{0,50}?)(?: folder| (?:on|in) (?:my |the )?(?P<p2>desktop|documents|downloads))?)?",
            check=lambda m: bool(m.get("n") or m.get("p")))
def new_file(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """Make an empty Word, Excel, PowerPoint or text file with a name, and open it.

    Say, for example: "create a word file called family on the desktop".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``k`` is the kind, ``n`` the name, ``p`` the place.

    Returns:
        tuple[str, dict]: Where it is.

    Raises:
        ValueError: When there is no such folder, or it can't be written.
    """
    here(te)
    kind = m["k"].lower()
    name = re.sub(r"[<>:\"/\\|?*\x00-\x1f]", "", m.get("n") or "New document").strip(" .") or "New document"
    said = (m.get("p") or "desktop").lower().strip()
    usuals = ("desktop", "documents", "downloads")
    if said in usuals:
        folder = usual(said)
    else:                                                                                   # "in the shyam desktop": the folder Shyam on the desktop
        want = re.sub(r" (?:desktop|documents|downloads)$", "", said)
        folder = next((p for w in usuals if usual(w).is_dir() for p in usual(w).iterdir() if p.is_dir() and p.name.lower() == want), None)              # type: ignore[assignment]
        if folder is None:
            raise ValueError(f"I find no folder called \"{want}\" on the desktop, in Documents or in Downloads")
    to, n = folder / (name + _KINDS[kind]), 2
    while to.exists():
        to, n = folder / f"{name} ({n}){_KINDS[kind]}", n + 1
    try:
        if kind == "word":
            from docx import Document
            Document().save(str(to))
        elif kind == "excel":
            from openpyxl import Workbook
            Workbook().save(str(to))
        elif kind == "powerpoint":
            from pptx import Presentation
            Presentation().save(str(to))
        else:
            to.write_text("", encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"I couldn't make it there ({exc.strerror or exc})") from exc
    _show(to)
    return f"I made {to.name} in {folder.name} and opened it.", {"path": str(to)}
