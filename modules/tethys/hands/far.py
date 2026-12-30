"""
modules/tethys/hands/far.py

Hestia's hands on another device: the same abilities as on this computer, each sent over as a small errand. On a computer the companion
carries them out (``near.py``), on an Android phone Hestia's app does (``HandsService``).
"""
from __future__ import annotations

import re
import secrets
from typing import Any, Callable, Optional

from .view import View, unpack


class Interrupted(Exception):
    """The person at the other device stopped it."""


class Hands:
    """The screen of another device."""

    def __init__(self, hub: Any, device: Any) -> None:
        """Connect.

        Args:
            hub (Any): The device hub (``core/devices.py``).
            device (Any): The device.
        """
        self.hub, self.device, self.job, self.telling = hub, device, secrets.token_hex(6), ""
        self._at = (0, 0)
        self.phone = device.info.get("voice") == "android"

    def tell(self, text: str) -> None:
        """What the notice on the other screen says from the next step on.

        Args:
            text (str): In a few words.
        """
        self.telling = text

    def _do(self, call: str, wait: float = 25.0, **a: Any) -> dict:
        """Send one thing and wait until it is done.

        Args:
            call (str): Which one.
            wait (float): Seconds. Defaults to ``25.0``.
            **a (Any): Its details.

        Returns:
            dict: What came of it.

        Raises:
            Interrupted: When the person there stopped it.
            ValueError: When it failed or the device doesn't answer.
        """
        r = self.hub.ask(self.device, "hands", {"call": call, "job": self.job, "tell": self.telling, **a}, wait=wait, keep=wait)
        if r["state"] == "waiting":
            raise ValueError(f"{self.device.name} doesn't answer")
        out = r["result"] if isinstance(r["result"], dict) else {}
        if r["state"] != "done":
            raise ValueError(str(out.get("text") or f"{self.device.name} couldn't do that").rstrip("."))
        if out.get("stopped"):
            raise Interrupted(str(out["stopped"])[:200])
        return out

    def read(self, window: Any = None) -> View:
        """What is in a window.

        Args:
            window (Any): Its number there; the one in front when omitted. Optional.

        Returns:
            View: Its items.
        """
        return unpack(self._do("read", window=window))

    def window(self, name: str) -> Any:
        """An open window by its title or program.

        Args:
            name (str): Part of it.

        Returns:
            Any: Its number there, or None.
        """
        return self._do("window", name=name).get("id")

    def focus(self, window: Any) -> bool:
        """Bring a window to the front.

        Args:
            window (Any): Its number there.

        Returns:
            bool: Whether it is there now.
        """
        return bool(self._do("focus", window=window).get("ok"))

    def open(self, name: str) -> str:
        """Start a program or app.

        Args:
            name (str): What it is called there.

        Returns:
            str: "" or why not.
        """
        return str(self._do("open", 45.0, name=name).get("said") or "")

    def web(self, address: str) -> str:
        """Open a website.

        Args:
            address (str): The address.

        Returns:
            str: "" or why not.
        """
        return str(self._do("web", address=address if re.match(r"https?://", address) else "https://" + address).get("said") or "")

    def pointer(self) -> tuple[int, int]:
        """Where the last click went. The other device watches its own mouse.

        Returns:
            tuple[int, int]: Pixels.
        """
        return self._at

    def move(self, x: int, y: int) -> None:
        """Nothing: the other device moves its mouse when it clicks.

        Args:
            x (int): Unused.
            y (int): Unused.
        """

    def click(self, x: int, y: int, how: str = "") -> None:
        """Click or tap.

        Args:
            x (int): Pixels from the left.
            y (int): Pixels from the top.
            how (str): "", ``double`` or ``right``. Defaults to ``''``.
        """
        self._at = (x, y)
        self._do("click", x=x, y=y, how=how)

    def type(self, text: str, stopped: Callable[[], bool] = lambda: False) -> None:
        """Type a text, in pieces so that it can be stopped from here too.

        Args:
            text (str): The text.
            stopped (Callable[[], bool]): Says when to give up. Optional.
        """
        size = 4000 if self.phone else 400
        for i in range(0, len(text), size):
            if stopped():
                return
            self._do("type", 60.0, text=text[i:i + size])

    def press(self, keys: str) -> None:
        """Press a key or combination.

        Args:
            keys (str): Such as ``ctrl+s``.
        """
        self._do("press", keys=keys)

    def scroll(self, way: str, view: View) -> None:
        """Scroll a window.

        Args:
            way (str): ``up`` or ``down``.
            view (View): The window.
        """
        self._do("scroll", way=way, window=view.id)

    def escape(self) -> bool:
        """Nothing to watch here: the other device does it.

        Returns:
            bool: Always False.
        """
        return False

    def end(self) -> None:
        """Say that the job is over, so that the notice goes away."""
        try:
            self._do("end", 5.0)
        except (ValueError, Interrupted):
            pass


def able(device: Any) -> Optional[str]:
    """Why Hestia can't work on a device's screen, if she can't.

    Args:
        device (Any): The device.

    Returns:
        Optional[str]: The reason with what to do about it, or None when she can.
    """
    if "hands" in (device.info.get("actions") or []):
        return None
    if device.info.get("voice") == "android":
        return f"{device.name} doesn't let me use its screen yet. Open Hestia's app there and tap \"Let Hestia use this phone\""
    if device.companion:
        return f"{device.name} doesn't let me use its screen yet. Run there once: python hestia_companion.py allow hands"
    if device.kind == "tv":
        return "A TV doesn't let anybody work on its screen from outside. I can show things on it and control it through the house"
    if device.platform in ("iOS", "iPadOS") or device.kind == "tablet":
        return "Apple lets no app use the screen of an iPhone or iPad. I can send things there and answer you on it"
    return f"{device.name} is only connected as a browser. For its screen it needs the companion or, on a phone, Hestia's app: open Devices and choose \"Add a device\""
