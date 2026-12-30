"""
modules/tethys/hands/near.py

The part of Hestia's hands that runs on another computer of yours, inside the companion. It carries out one small thing at a time (read the
window, click here, type this) and stops when the person there presses Esc twice or moves the mouse. What to do, and what needs a yes, is
decided by Hestia; nothing here thinks. Standard library only, besides what ``windows.py`` or ``linux.py`` need.
"""
from __future__ import annotations

import re
import sys
import threading
import time
from typing import Any, Optional

from .banner import Banner
from .view import View, pack

QUIET = 12.0                    # seconds without work until the notice goes away
MOVED = 45


def desktop() -> Any:
    """This computer's screen, mouse and keyboard.

    Returns:
        Any: ``windows.Hands`` or ``linux.Hands``.

    Raises:
        ValueError: On another system.
    """
    if sys.platform == "win32":
        from .windows import Hands
        return Hands()
    if sys.platform.startswith("linux"):
        from .linux import Hands as Linux
        return Linux()
    raise ValueError("I can use the screen on Windows, Linux and Android, not on a Mac")


class Near:
    """Does what it is told on this screen."""

    def __init__(self, hands: Any = None, banner: Any = None) -> None:
        """Get ready.

        Args:
            hands (Any): The desktop; this computer's when omitted. Optional.
            banner (Any): Makes the notice; for tests. Optional.
        """
        self.hands = hands or desktop()
        self._make, self._note = banner or Banner, None
        self._lock, self._last, self._mark, self._stopped, self._job = threading.RLock(), 0.0, None, "", ""
        self._watching, self._pause = False, threading.Event()

    def _watch(self) -> None:
        """While there is work: wait for Esc twice, and take the notice away once it is quiet."""
        down, before = False, 0.0
        while time.monotonic() - self._last < QUIET:
            now = bool(self.hands.escape())
            if now and not down and time.monotonic() > self._own_esc:
                if time.monotonic() - before < 1.2:
                    self._stopped = "Esc was pressed twice there, so I stopped."
                before = time.monotonic()
            down = now
            self._pause.wait(0.02)
        with self._lock:
            self._watching = False
            if self._note is not None:
                self._note.close()
                self._note = None

    _own_esc = 0.0

    def do(self, a: dict) -> dict:
        """One thing.

        Args:
            a (dict): ``call`` and its details; ``job`` is the same for everything that belongs to one request.

        Returns:
            dict: What came of it; ``stopped`` with a sentence when the person there stopped it.

        Raises:
            ValueError: When it can't be done.
        """
        with self._lock:
            if a.get("job") != self._job:
                self._job, self._stopped, self._mark = str(a.get("job") or ""), "", None
            self._last = time.monotonic()
            call, h = str(a.get("call") or ""), self.hands
            if call == "end":
                self._last = 0.0
                return {}
            if not self._watching:
                self._watching = True
                self._note = self._make()
                threading.Thread(target=self._watch, daemon=True, name="hestia-near").start()
            if self._mark is not None and not self._stopped and call in ("focus", "click", "type", "press", "scroll"):
                x, y = h.pointer()
                if abs(x - self._mark[0]) + abs(y - self._mark[1]) > MOVED:
                    self._stopped = "Somebody moved the mouse there, so I stopped."
            if self._stopped:
                return {"stopped": self._stopped}
            if self._note is not None and a.get("tell"):
                self._note.say(str(a["tell"]))
            out = self._one(call, a, h)
            if call in ("click", "scroll", "open", "web") or call == "focus" and self._mark is None:
                self._mark = h.pointer()
            self._last = time.monotonic()
            return {"stopped": self._stopped} if self._stopped else out

    def _one(self, call: str, a: dict, h: Any) -> dict:
        """The thing itself.

        Args:
            call (str): Which one.
            a (dict): Its details.
            h (Any): The desktop.

        Returns:
            dict: What came of it.

        Raises:
            ValueError: When it isn't one of the known things.
        """
        window = a.get("window")
        if call == "read":
            return pack(h.read(window))
        if call == "window":
            return {"id": h.window(str(a.get("name") or ""))}
        if call == "focus":
            return {"ok": bool(h.focus(window))}
        if call == "open":
            return {"said": h.open(str(a.get("name") or "")[:80])}
        if call == "web":
            address = str(a.get("address") or "")
            return {"said": h.web(address) if re.match(r"(?:https?://)?[\w.-]+\.\w{2,}(?:[/:?#]|$)", address) else "that isn't a web address"}
        if call == "click":
            x, y = int(a["x"]), int(a["y"])
            x0, y0 = h.pointer()
            for k in range(1, 13):                                  # so that whoever sits there sees where it goes
                t = k / 12
                t = t * t * (3 - 2 * t)
                h.move(round(x0 + (x - x0) * t), round(y0 + (y - y0) * t))
                time.sleep(0.012)
            h.click(x, y, str(a.get("how") or ""))
            return {}
        if call == "type":
            h.type(str(a.get("text") or "")[:20000], lambda: bool(self._stopped))
            return {}
        if call == "press":
            if "esc" in str(a.get("keys")):
                self._own_esc = time.monotonic() + 0.6
            h.press(str(a.get("keys") or ""))
            return {}
        if call == "scroll":
            h.scroll("up" if a.get("way") == "up" else "down", View("", id=window))
            return {}
        raise ValueError(f"This computer doesn't know \"{call[:20]}\". Its companion may be older than Hestia: run there: python hestia_companion.py allow hands")


_near: Optional[Near] = None


def do(a: dict) -> dict:
    """One thing on this computer, with the desktop connected once.

    Args:
        a (dict): As ``Near.do``.

    Returns:
        dict: What came of it.
    """
    global _near
    if _near is None:
        _near = Near()
    return _near.do(a)
