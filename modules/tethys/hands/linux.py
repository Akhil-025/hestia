"""
modules/tethys/hands/linux.py

Hestia's eyes and hands on Linux with X11: the accessibility bus (AT-SPI) names what is in a window, ``xdotool`` moves the mouse and types.
Needs the packages ``xdotool``, ``x11-utils``, ``at-spi2-core`` and ``python3-gi`` with ``gir1.2-atspi-2.0``. Wayland doesn't let programs do this.
"""
from __future__ import annotations

import ctypes
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from .view import Item, View

_KINDS = {"push button": "button", "button": "button", "toggle button": "button", "radio button": "button", "check box": "check", "link": "link", "entry": "field", "password text": "field", "text": "document", "spin button": "field",
          "combo box": "combo", "menu": "menu", "menu item": "menu item", "check menu item": "menu item", "radio menu item": "menu item", "page tab": "tab", "list item": "listitem", "table cell": "listitem", "icon": "listitem", "tree item": "listitem",
          "label": "text", "static": "text", "heading": "text", "paragraph": "text", "document web": "document"}
_KEYS = {"enter": "Return", "esc": "Escape", "tab": "Tab", "space": "space", "backspace": "BackSpace", "delete": "Delete", "insert": "Insert", "home": "Home", "end": "End", "pageup": "Prior", "pagedown": "Next", "up": "Up",
         "down": "Down", "left": "Left", "right": "Right", "win": "super", "back": "XF86Back"}
_OURS = re.compile(r"\bHestia\b")


def _x(*args: str) -> str:
    """Run xdotool.

    Args:
        *args (str): Its arguments.

    Returns:
        str: What it printed; "" when it failed.
    """
    r = subprocess.run(["xdotool", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    return r.stdout.strip() if r.returncode == 0 else ""


class Hands:
    """A Linux desktop."""

    def __init__(self) -> None:
        """Connect to the desktop.

        Raises:
            ValueError: When something is missing here.
        """
        if not os.environ.get("DISPLAY") or os.environ.get("XDG_SESSION_TYPE") == "wayland":
            raise ValueError("I need a desktop with X11 here; Wayland doesn't let a program use the mouse")
        if not shutil.which("xdotool") or not shutil.which("xprop"):
            raise ValueError("I need xdotool and xprop here: sudo apt install xdotool x11-utils")
        try:
            import gi  # pyright: ignore[reportMissingImports]
            gi.require_version("Atspi", "2.0")
            from gi.repository import Atspi  # pyright: ignore[reportMissingImports]
        except (ImportError, ValueError):
            raise ValueError("I need the accessibility library here: sudo apt install python3-gi gir1.2-atspi-2.0 at-spi2-core") from None
        self.at = Atspi
        self._lock = threading.RLock()
        self._origin = (0, 0)
        self._x11 = ctypes.CDLL("libX11.so.6")
        self._x11.XOpenDisplay.restype = ctypes.c_void_p
        self._x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        self._x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._display = self._x11.XOpenDisplay(None)
        self._esc = self._x11.XKeysymToKeycode(self._display, 0xFF1B) & 0xFF if self._display else 0

    # -- windows ----------------------------------------------------------------------------------------------------------
    def _windows(self) -> list[tuple[str, str, int]]:
        """The open windows, the one in front first.

        Returns:
            list[tuple[str, str, int]]: X's number, the title and the process of each.
        """
        r = subprocess.run(["xprop", "-root", "_NET_CLIENT_LIST_STACKING"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
        ids = re.findall(r"0x[0-9a-f]+", r.stdout)[::-1]
        active = _x("getactivewindow")
        ids.sort(key=lambda i: str(int(i, 16)) != active)
        out = []
        for i in ids:
            n = str(int(i, 16))
            title = _x("getwindowname", n)
            if title:
                out.append((n, title, int(_x("getwindowpid", n) or 0)))
        return out

    def window(self, name: str) -> Optional[str]:
        """An open window by its title or program.

        Args:
            name (str): Part of it.

        Returns:
            Optional[str]: Its number.
        """
        want = name.lower().strip()
        rows = [w for w in self._windows() if not _OURS.search(w[1])]
        for test in (lambda w: want in w[1].lower(), lambda w: want.replace(" ", "") in self._program(w[2]).replace("-", "").replace("_", "")):
            for w in rows:
                if test(w):
                    return w[0]
        return None

    @staticmethod
    def _program(pid: int) -> str:
        """The name of a process.

        Args:
            pid (int): Its number.

        Returns:
            str: Such as ``gnome-calculator``; "" when unknown.
        """
        try:
            return Path(os.readlink(f"/proc/{pid}/exe")).name.lower() if pid else ""
        except OSError:
            return ""

    def read(self, window: Optional[str] = None) -> View:
        """What is in a window.

        Args:
            window (Optional[str]): Its number; the one in front when omitted. Optional.

        Returns:
            View: Its items, from top to bottom.

        Raises:
            ValueError: When there is no such window.
        """
        with self._lock:
            rows = self._windows()
            hit = next((w for w in rows if w[0] == window), None) if window else next((w for w in rows if not _OURS.search(w[1])), None)
            if window and hit is not None and rows and rows[0][2] == hit[2]:
                hit = rows[0]                               # a dialog of the same program is in front of it
            if hit is None:
                raise ValueError("The window I was working in is closed" if window else "I see no open window")
            frame, items = self._frame(hit), []
            g = dict(re.findall(r"(\w+)=(-?\d+)", _x("getwindowgeometry", "--shell", hit[0])))
            self._origin = int(g.get("X", 0)), int(g.get("Y", 0))
            if frame is not None:
                self._collect(frame, items, 0)
            items.sort(key=lambda i: (i.y // 12, i.x))
            return View(hit[1], self._program(hit[2]), items, hit[0])

    def _frame(self, w: tuple[str, str, int]) -> Any:
        """A window on the accessibility bus.

        Args:
            w (tuple[str, str, int]): From ``_windows``.

        Returns:
            Any: Its top element, or None.
        """
        desk = self.at.get_desktop(0)
        loose = None
        for a in range(desk.get_child_count()):
            try:
                app = desk.get_child_at_index(a)
                if app is None:
                    continue
                own = app.get_process_id() == w[2]
                for i in range(app.get_child_count()):
                    f = app.get_child_at_index(i)
                    if f is None:
                        continue
                    if (f.get_name() or "") == w[1] and (own or not w[2]):
                        return f
                    if own and (loose is None or f.get_state_set().contains(self.at.StateType.ACTIVE)):
                        loose = f
            except Exception:                               # a program that is just closing
                continue
        return loose

    def _collect(self, node: Any, out: list[Item], depth: int) -> None:
        """Gather what is visible below an element.

        Args:
            node (Any): The element.
            out (list[Item]): Takes the items.
            depth (int): How deep it is.
        """
        if len(out) > 600 or depth > 40:
            return
        at = self.at
        try:
            states = node.get_state_set()
            if depth and not states.contains(at.StateType.SHOWING):
                return
            role = node.get_role_name()
            kind = _KINDS.get(role)
            if kind:
                box = node.get_extents(at.CoordType.SCREEN)
                x, y = box.x, box.y
                if not x and not y:                         # GTK 4 only knows places inside the window
                    box = node.get_extents(at.CoordType.WINDOW)
                    x, y = box.x + self._origin[0], box.y + self._origin[1]
                name = (node.get_name() or "").strip()
                secret, value = role == "password text", ""
                if kind in ("field", "document") and not secret:
                    try:
                        value = at.Text.get_text(node, 0, min(400, at.Text.get_character_count(node)))
                    except Exception:
                        value = ""
                if kind == "document" and not states.contains(at.StateType.EDITABLE):
                    kind, name = "text", name or value
                    value = ""
                if kind == "text" and not name:
                    try:
                        name = at.Text.get_text(node, 0, min(200, at.Text.get_character_count(node))).strip()
                    except Exception:
                        name = ""
                state = "on" if states.contains(at.StateType.CHECKED) or states.contains(at.StateType.PRESSED) else "selected" if states.contains(at.StateType.SELECTED) else ""
                if name or value or kind in ("field", "document"):
                    out.append(Item(kind, name[:200], x + box.width // 2, y + box.height // 2, max(0, box.width), max(0, box.height), secret, value or "", states.contains(at.StateType.FOCUSED), state))
            for i in range(min(node.get_child_count(), 400)):
                child = node.get_child_at_index(i)
                if child is not None:
                    self._collect(child, out, depth + 1)
        except Exception:
            return

    def focus(self, window: str) -> bool:
        """Bring a window to the front.

        Args:
            window (str): Its number.

        Returns:
            bool: Whether it, or a dialog of it, is there now.
        """
        for _ in range(10):
            now = _x("getactivewindow")
            if now == window or now and _x("getwindowpid", now) == _x("getwindowpid", window) != "":
                return True
            _x("windowactivate", window)
            time.sleep(0.05)
        return False

    # -- opening ----------------------------------------------------------------------------------------------------------
    def programs(self) -> list[str]:
        """What the menu lists.

        Returns:
            list[str]: The names.
        """
        out = []
        for folder in (Path.home() / ".local/share/applications", Path("/usr/share/applications")):
            for f in folder.glob("*.desktop") if folder.is_dir() else []:
                t = f.read_text(encoding="utf-8", errors="replace")
                if "NoDisplay=true" not in t and (n := re.search(r"^Name=(.+)$", t, re.M)):
                    out.append(n[1])
        return out

    def open(self, name: str) -> str:
        """Start a program, or go to it when it is open.

        Args:
            name (str): As the menu calls it.

        Returns:
            str: "" or why not.
        """
        if (w := self.window(name)) is not None:
            self.focus(w)
            return ""
        want, best = name.lower().strip(), None
        for folder in (Path.home() / ".local/share/applications", Path("/usr/local/share/applications"), Path("/usr/share/applications")):
            for f in sorted(folder.glob("*.desktop")) if folder.is_dir() else []:
                t = f.read_text(encoding="utf-8", errors="replace").split("\n[")[0]
                field = lambda k: next(iter(re.findall(rf"^{k}=(.*)$", t, re.M)), "")               # noqa: E731
                if field("NoDisplay") == "true" or not field("Exec"):
                    continue
                n = field("Name").lower()
                score = 3 if n == want else 2 if n.startswith(want) else 1 if re.search(rf"\b{re.escape(want)}\b", n + " " + field("GenericName").lower() + " " + f.stem.lower()) else 0
                if score and (best is None or score > best[0]):
                    best = (score, field("Exec"))
        cmd = [a for a in shlex.split(best[1]) if not a.startswith("%")] if best else [want] if re.fullmatch(r"[\w.+-]+", want) and shutil.which(want) else []
        if not cmd:
            return f"I find no program called \"{name}\""
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        return ""

    def web(self, address: str) -> str:
        """Open a website in the browser.

        Args:
            address (str): With or without https.

        Returns:
            str: "" or why not.
        """
        import webbrowser
        return "" if webbrowser.open(address if "://" in address else "https://" + address) else "I find no browser here"

    # -- mouse and keyboard ------------------------------------------------------------------------------------------------
    def pointer(self) -> tuple[int, int]:
        """Where the mouse is.

        Returns:
            tuple[int, int]: Pixels from the left and the top.
        """
        m = re.search(r"x:(-?\d+) y:(-?\d+)", _x("getmouselocation"))
        return (int(m[1]), int(m[2])) if m else (0, 0)

    def move(self, x: int, y: int) -> None:
        """Move the mouse.

        Args:
            x (int): Pixels from the left.
            y (int): Pixels from the top.
        """
        _x("mousemove", str(x), str(y))

    def click(self, x: int, y: int, how: str = "") -> None:
        """Click.

        Args:
            x (int): Pixels from the left.
            y (int): Pixels from the top.
            how (str): "", ``double`` or ``right``. Defaults to ``''``.
        """
        _x("mousemove", str(x), str(y))
        _x("click", *(["--repeat", "2", "--delay", "60"] if how == "double" else []), "3" if how == "right" else "1")

    def type(self, text: str, stopped: Callable[[], bool] = lambda: False) -> None:
        """Type a text.

        Args:
            text (str): The text.
            stopped (Callable[[], bool]): Says when to give up. Optional.
        """
        for i, line in enumerate(text.split("\n")):
            if i:
                _x("key", "Return")
            for k in range(0, len(line), 20):
                if stopped():
                    return
                _x("type", "--delay", "8", "--", line[k:k + 20])

    def press(self, keys: str) -> None:
        """Press a key or combination.

        Args:
            keys (str): Such as ``ctrl+s``.
        """
        _x("key", "+".join(_KEYS.get(k, k.upper() if re.fullmatch(r"f\d+", k) else k) for k in keys.split("+")))

    def scroll(self, way: str, view: View) -> None:
        """Turn the wheel in the middle of a window.

        Args:
            way (str): ``up`` or ``down``.
            view (View): The window.
        """
        g = dict(re.findall(r"(\w+)=(-?\d+)", _x("getwindowgeometry", "--shell", str(view.id))))
        self.move(int(g.get("X", 0)) + int(g.get("WIDTH", 400)) // 2, int(g.get("Y", 0)) + int(g.get("HEIGHT", 300)) // 2)
        _x("click", "--repeat", "5", "--delay", "20", "4" if way == "up" else "5")

    def escape(self) -> bool:
        """Whether Esc is held down now.

        Returns:
            bool: True if so.
        """
        if not self._display or not self._esc:
            return False
        state = ctypes.create_string_buffer(32)
        self._x11.XQueryKeymap(self._display, state)
        return bool(state.raw[self._esc // 8] & (1 << self._esc % 8))
