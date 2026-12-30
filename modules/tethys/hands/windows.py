"""
modules/tethys/hands/windows.py

Hestia's eyes and hands on Windows: UI Automation, which screen readers use, names what is in a window, and Windows' own input
functions move the mouse and type. There are two ways into UI Automation: the package ``comtypes`` (it comes with ``pywinauto``), and
without it, or when it fails, a PowerShell that stays open. The second needs nothing installed and is a little slower.

A whole window is read in one call. Everything runs in one thread, because UI Automation objects belong to the thread that made them,
and because that thread sees real pixels also when Windows shows everything at 125 or 150 percent.
"""
from __future__ import annotations

import ctypes
import functools
import json
import logging
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional

from .view import Item, View

logger = logging.getLogger(__name__)

#: UI Automation's numbers for kinds of controls.
_KINDS = {50000: "button", 50002: "check", 50003: "combo", 50004: "field", 50005: "link", 50007: "listitem", 50011: "menu item", 50013: "button", 50016: "field", 50019: "tab", 50020: "text", 50024: "listitem", 50029: "listitem", 50030: "document",
          50031: "button", 50035: "listitem"}
_NAME, _KIND, _BOX, _FOCUS, _SECRET, _ENABLED, _VALUE, _TOGGLE, _SELECTED = 30005, 30003, 30001, 30008, 30019, 30010, 30045, 30086, 30079
_VK = {"ctrl": 0x11, "shift": 0x10, "alt": 0x12, "win": 0x5B, "enter": 0x0D, "esc": 0x1B, "tab": 0x09, "space": 0x20, "backspace": 0x08, "delete": 0x2E, "insert": 0x2D, "back": 0xA6, "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
       "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27, **{f"f{i}": 0x6F + i for i in range(1, 13)}}
_EXTENDED = {0x2E, 0x2D, 0x24, 0x23, 0x21, 0x22, 0x25, 0x26, 0x27, 0x28, 0x5B}
_OURS = re.compile(r"\bHestia\b")
_NOT_APPS = {"Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"}


class _Mouse(ctypes.Structure):
    """A mouse event, as Windows wants it."""

    _fields_ = [("dx", ctypes.c_int32), ("dy", ctypes.c_int32), ("data", ctypes.c_uint32), ("flags", ctypes.c_uint32), ("time", ctypes.c_uint32), ("extra", ctypes.c_size_t)]


class _Key(ctypes.Structure):
    """A key event, as Windows wants it."""

    _fields_ = [("vk", ctypes.c_uint16), ("scan", ctypes.c_uint16), ("flags", ctypes.c_uint32), ("time", ctypes.c_uint32), ("extra", ctypes.c_size_t)]


class _Either(ctypes.Union):
    """One of the two."""

    _fields_ = [("mouse", _Mouse), ("key", _Key)]


class Input(ctypes.Structure):
    """What ``SendInput`` takes: 40 bytes on 64-bit Windows."""

    _fields_ = [("kind", ctypes.c_uint32), ("what", _Either)]


#: Reads windows on request: a handle a line in, a window as one line of JSON out. It changes nothing.
READER = r"""
[Console]::OutputEncoding = New-Object Text.UTF8Encoding $false
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes, WindowsBase
$A = [Windows.Automation.AutomationElement]
$valued = [Windows.Automation.ValuePattern]; $toggled = [Windows.Automation.TogglePattern]; $chosen = [Windows.Automation.SelectionItemPattern]
$c = New-Object Windows.Automation.CacheRequest
$props = $A::NameProperty, $A::ControlTypeProperty, $A::BoundingRectangleProperty, $A::HasKeyboardFocusProperty, $A::IsPasswordProperty, $A::IsEnabledProperty, $valued::ValueProperty, $toggled::ToggleStateProperty, $chosen::IsSelectedProperty
foreach ($p in $props) { $c.Add($p) }
$c.AutomationElementMode = [Windows.Automation.AutomationElementMode]::None
$seen = New-Object Windows.Automation.AndCondition([Windows.Automation.Automation]::ControlViewCondition, (New-Object Windows.Automation.PropertyCondition($A::IsOffscreenProperty, $false)))
[Console]::Out.WriteLine('ready')
while ($null -ne ($line = [Console]::In.ReadLine())) {
  try {
    $e = $A::FromHandle([IntPtr][long]$line)
    $h = $c.Activate()
    try { $all = $e.FindAll([Windows.Automation.TreeScope]::Descendants, $seen) } finally { $h.Dispose() }
    $rows = New-Object Collections.ArrayList
    foreach ($x in $all) {
      if ($rows.Count -ge 1500) { break }
      $b = $x.GetCachedPropertyValue($A::BoundingRectangleProperty)
      if ($b.IsEmpty) { continue }
      $secret = [bool]$x.GetCachedPropertyValue($A::IsPasswordProperty)
      $text = ''; if (-not $secret) { $text = [string]$x.GetCachedPropertyValue($valued::ValueProperty) }
      if ($text.Length -gt 400) { $text = $text.Substring(0, 400) }
      [void]$rows.Add(@([int]$x.GetCachedPropertyValue($A::ControlTypeProperty).Id, [string]$x.GetCachedPropertyValue($A::NameProperty), [int]$b.Left, [int]$b.Top, [int]$b.Right, [int]$b.Bottom,
        [bool]$x.GetCachedPropertyValue($A::HasKeyboardFocusProperty), $secret, [bool]$x.GetCachedPropertyValue($A::IsEnabledProperty), $text, [int]$x.GetCachedPropertyValue($toggled::ToggleStateProperty), [bool]$x.GetCachedPropertyValue($chosen::IsSelectedProperty)))
    }
    [Console]::Out.WriteLine((ConvertTo-Json -InputObject @{ rows = $rows } -Compress -Depth 4))
  } catch { [Console]::Out.WriteLine((ConvertTo-Json -InputObject @{ error = [string]$_.Exception.Message } -Compress)) }
}
"""


class Shell:
    """The PowerShell that reads windows when ``comtypes`` can't."""

    def __init__(self) -> None:
        """Nothing is started before it is needed."""
        self._p: Any = None

    def rows(self, window: int) -> list[tuple]:
        """What is in a window.

        Args:
            window (int): Its handle.

        Returns:
            list[tuple]: As ``Hands._rows``.

        Raises:
            ValueError: When Windows doesn't let it.
        """
        if self._p is None or self._p.poll() is not None:
            import base64
            self._p = subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand", base64.b64encode(READER.encode("utf-16-le")).decode()], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", creationflags=0x08000000)
            if "ready" not in self._p.stdout.readline():
                raise ValueError("Windows' own PowerShell can't read windows here")
        self._p.stdin.write(f"{int(window)}\n")
        self._p.stdin.flush()
        d = json.loads(self._p.stdout.readline() or '{"error": "it stopped"}')
        if "error" in d:
            raise ValueError(str(d["error"]))
        rows = d.get("rows") or []
        return [tuple(r) for r in ([rows] if rows and not isinstance(rows[0], list) else rows)]


def key_events(text: str) -> list[Input]:
    """The key events that type a text, in any script and with emoji.

    Args:
        text (str): Without line breaks.

    Returns:
        list[Input]: Down and up for each UTF-16 unit.
    """
    raw = text.encode("utf-16-le")
    out = []
    for i in range(0, len(raw), 2):
        for up in (0, 2):
            out.append(Input(1, _Either(key=_Key(0, int.from_bytes(raw[i:i + 2], "little"), 4 | up, 0, 0))))
    return out


def stroke_events(code: int, scan: int, caps: bool = False) -> list[Input]:
    """The strokes of a real key for a character, as a keyboard sends them. Every program understands these.

    Args:
        code (int): From ``VkKeyScanExW``: the key in the low byte; 256 for Shift.
        scan (int): The key's place on the keyboard.
        caps (bool): Whether Caps Lock is on. Defaults to ``False``.

    Returns:
        list[Input]: Down and up, with Shift around them when the character needs it.
    """
    key = code & 0xFF
    shift = bool(code & 0x100) != (caps and 0x41 <= key <= 0x5A)
    one = [Input(1, _Either(key=_Key(key, scan, up, 0, 0))) for up in (0, 2)]
    return [Input(1, _Either(key=_Key(0x10, 0x2A, 0, 0, 0))), *one, Input(1, _Either(key=_Key(0x10, 0x2A, 2, 0, 0)))] if shift else one


def combo_events(keys: str) -> list[Input]:
    """The key events of a combination: all down in order, then up in reverse.

    Args:
        keys (str): Such as ``ctrl+s``.

    Returns:
        list[Input]: The events.
    """
    codes = [_VK.get(k) or ord(k.upper()) for k in keys.split("+")]
    return [Input(1, _Either(key=_Key(v, 0, (1 if v in _EXTENDED else 0) | up, 0, 0))) for up, row in ((0, codes), (2, codes[::-1])) for v in row]


def _own_thread(fn: Callable) -> Callable:
    """Run a method in the one thread that owns the connection to Windows.

    Args:
        fn (Callable): The method.

    Returns:
        Callable: The method, safe to call from any thread.
    """
    @functools.wraps(fn)
    def run(self: "Hands", *args: Any, **kwargs: Any) -> Any:
        """Hand the call over.

        Args:
            self ('Hands'): The desktop.
            *args (Any): Passed on.
            **kwargs (Any): Passed on.

        Returns:
            Any: What the method returns.
        """
        return self._thread.submit(fn, self, *args, **kwargs).result()
    return run


class Hands:
    """A Windows desktop."""

    def __init__(self) -> None:
        """Connect to the desktop.

        Raises:
            ValueError: When the package is missing.
        """
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hestia-hands")
        self._apps: list[tuple[str, str]] = []
        self._thread.submit(self._connect).result()

    def _connect(self) -> None:
        """Prepare the thread: real pixels and UI Automation.

        Raises:
            ValueError: When the package is missing.
        """
        self.user, self.kernel = ctypes.windll.user32, ctypes.windll.kernel32                                  # type: ignore[attr-defined]
        self.user.GetForegroundWindow.restype = self.user.GetWindow.restype = self.user.GetDesktopWindow.restype = self.kernel.GetConsoleWindow.restype = self.user.GetKeyboardLayout.restype = ctypes.c_void_p
        self.kernel.SetConsoleTitleW("Hestia")                                                                 # so that a terminal running Hestia isn't taken for the window you mean
        try:
            self.user.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
            self.user.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        except (AttributeError, OSError):
            logger.debug("Windows is too old for per-monitor pixels.")
        self.shell, self.way = Shell(), "comtypes"
        try:
            self._connect_com()
        except Exception as exc:                                                                               # not installed, or its files can't be made here
            logger.info("Windows are read through PowerShell (%s: %s).", type(exc).__name__, exc)
            self.way = "PowerShell"

    def _connect_com(self) -> None:
        """Connect to UI Automation directly."""
        import comtypes
        import comtypes.client
        try:
            comtypes.CoInitialize()
        except OSError:
            pass
        comtypes.client.GetModule("UIAutomationCore.dll")
        from comtypes.gen import UIAutomationClient as uia                                                     # type: ignore[import-not-found]
        self.uia = uia
        self.auto = comtypes.client.CreateObject(uia.CUIAutomation, interface=uia.IUIAutomation)
        ask = self.auto.CreateCacheRequest()
        for p in (_NAME, _KIND, _BOX, _FOCUS, _SECRET, _ENABLED, _VALUE, _TOGGLE, _SELECTED):
            ask.AddProperty(p)
        ask.AutomationElementMode = uia.AutomationElementMode_None                                             # only the values, so nothing is asked twice
        self._ask = ask
        self._seen = self.auto.CreateAndCondition(self.auto.ControlViewCondition, self.auto.CreatePropertyCondition(30022, False))      # 30022: scrolled out of view

    # -- windows ----------------------------------------------------------------------------------------------------------
    def _text(self, h: int, get: str = "GetWindowTextW") -> str:
        """The title or class of a window.

        Args:
            h (int): Its handle.
            get (str): Which function reads it. Defaults to ``'GetWindowTextW'``.

        Returns:
            str: The text.
        """
        b = ctypes.create_unicode_buffer(400)
        getattr(self.user, get)(ctypes.c_void_p(h), b, 400)
        return b.value

    def _program(self, h: int) -> str:
        """The program of a window.

        Args:
            h (int): Its handle.

        Returns:
            str: Such as ``notepad``; "" when Windows doesn't say.
        """
        pid = ctypes.c_uint32()
        self.user.GetWindowThreadProcessId(ctypes.c_void_p(h), ctypes.byref(pid))
        try:
            import psutil
            return psutil.Process(pid.value).name().lower().removesuffix(".exe")
        except Exception:
            return ""

    def _windows(self) -> list[tuple[int, str]]:
        """The open windows, the one in front first, without the taskbar and Hestia's own.

        Returns:
            list[tuple[int, str]]: Handle and title of each.
        """
        out: list[tuple[int, str]] = []
        mine = self.kernel.GetConsoleWindow()
        h = self.user.GetWindow(ctypes.c_void_p(self.user.GetDesktopWindow()), 5)                              # the first child: the topmost window
        while h and len(out) < 200:
            if self.user.IsWindowVisible(ctypes.c_void_p(h)) and h != mine and not self.user.GetWindowLongW(ctypes.c_void_p(h), -20) & 0x80:      # 0x80: tool windows
                hidden = ctypes.c_int()
                try:
                    ctypes.windll.dwmapi.DwmGetWindowAttribute(ctypes.c_void_p(h), 14, ctypes.byref(hidden), 4)                      # type: ignore[attr-defined]
                except (AttributeError, OSError):
                    pass
                t = self._text(h)
                if t and not hidden.value and not _OURS.search(t) and self._text(h, "GetClassNameW") not in _NOT_APPS:
                    out.append((h, t))
            h = self.user.GetWindow(ctypes.c_void_p(h), 2)
        front = self.user.GetForegroundWindow()
        return sorted(out, key=lambda w: w[0] != front)

    def _find(self, name: str) -> Optional[int]:
        """An open window by its title or program.

        Args:
            name (str): Part of it.

        Returns:
            Optional[int]: Its handle.
        """
        want = re.sub(r"^https?://(?:www\.)?|\.(?:com|org|net|in|io)(?:/.*)?$", "", name.lower().strip())
        rows = [w for w in self._windows() if not self.user.IsIconic(ctypes.c_void_p(w[0]))] + [w for w in self._windows() if self.user.IsIconic(ctypes.c_void_p(w[0]))]
        for h, t in rows:
            if re.search(rf"(?<!\w){re.escape(want)}(?!\w)", t.lower()):
                return h
        for h, t in rows:
            if want.replace(" ", "") in self._program(h):
                return h
        return None

    @_own_thread
    def window(self, name: str) -> Optional[int]:
        """An open window by its title or program.

        Args:
            name (str): Part of it.

        Returns:
            Optional[int]: Its handle.
        """
        return self._find(name)

    @_own_thread
    def read(self, window: Optional[int] = None) -> View:
        """What is in a window, in one call.

        Args:
            window (Optional[int]): Its handle; the one in front when omitted. Optional.

        Returns:
            View: Its items, from top to bottom.

        Raises:
            ValueError: When there is no such window, or it doesn't answer.
        """
        h = window
        if h:
            if not self.user.IsWindow(ctypes.c_void_p(h)):
                raise ValueError("The window I was working in is closed")
            front = self.user.GetForegroundWindow()
            if front and front != h and self._pid(front) == self._pid(h) and not _OURS.search(self._text(front)):
                h = front                                                                                      # a dialog of the same program is in front of it
        else:
            rows = self._windows()
            if not rows:
                raise ValueError("I see no open window")
            h = rows[0][0]
        if self.user.IsHungAppWindow(ctypes.c_void_p(h)):
            raise ValueError(f"\"{self._text(h)[:50]}\" doesn't respond")
        title, app, items = self._text(h), self._program(h), []
        rect = (ctypes.c_long * 4)()
        self.user.GetWindowRect(ctypes.c_void_p(h), rect)
        try:
            rows = self._rows(h)
        except Exception as exc:                                                                               # usually a program run as administrator
            raise ValueError(f"I can't read \"{title[:50]}\". A program that runs as administrator only lets another administrator in") from exc
        for number, name, left, top, right, bottom, focused, secret, enabled, value, on, chosen in rows:
            kind = _KINDS.get(number)
            if kind is None or not enabled and kind != "text":
                continue
            name, x, y = (name or "").strip(), (left + right) // 2, (top + bottom) // 2
            if right <= left or bottom <= top or not (rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]):
                continue
            value = "" if secret or kind not in ("field", "combo", "document") else str(value or "")[:400]
            if not (name or value or kind in ("field", "document")):
                continue
            state = "" if kind not in ("check", "button", "menu item", "tab", "listitem") else "on" if on == 1 and kind in ("check", "button", "menu item") else "off" if on == 0 and kind == "check" else "selected" if chosen and kind in ("tab", "listitem") else ""
            items.append(Item(kind, name[:200], x, y, right - left, bottom - top, bool(secret), value, bool(focused), state))
        items.sort(key=lambda i: (i.y // 12, i.x))
        return View(title, app, items, h)

    def _rows(self, h: int) -> list[tuple]:
        """Everything in a window, read the first way, or the second when that fails.

        Args:
            h (int): The window's handle.

        Returns:
            list[tuple]: Number of the kind, name, left, top, right, bottom, has the keyboard, is a password, enabled, value, toggle and selected.
        """
        if self.way != "comtypes":
            return self.shell.rows(h)
        try:
            found = self.auto.ElementFromHandle(ctypes.c_void_p(h)).FindAllBuildCache(self.uia.TreeScope_Descendants, self._seen, self._ask)
            out = []
            for i in range(min(found.Length, 1500)):
                e = found.GetElement(i)
                b, secret = e.CachedBoundingRectangle, bool(e.CachedIsPassword)
                out.append((e.CachedControlType, e.CachedName, b.left, b.top, b.right, b.bottom, bool(e.CachedHasKeyboardFocus), secret, bool(e.CachedIsEnabled), "" if secret else e.GetCachedPropertyValue(_VALUE),
                            e.GetCachedPropertyValue(_TOGGLE), e.GetCachedPropertyValue(_SELECTED) is True))
            if out:
                return out
            raise ValueError("it named nothing")
        except Exception as exc:
            out = self.shell.rows(h)                                                                           # raises by itself when the window can't be read at all
            logger.info("A window was read through PowerShell (%s: %s).", type(exc).__name__, exc)
            if out:
                self.way = "PowerShell"
            return out

    def _pid(self, h: int) -> int:
        """The process of a window.

        Args:
            h (int): Its handle.

        Returns:
            int: The number.
        """
        pid = ctypes.c_uint32()
        self.user.GetWindowThreadProcessId(ctypes.c_void_p(h), ctypes.byref(pid))
        return pid.value

    @_own_thread
    def focus(self, window: int) -> bool:
        """Bring a window to the front.

        Args:
            window (int): Its handle.

        Returns:
            bool: Whether it, or a dialog of the same program, is there now.
        """
        h = ctypes.c_void_p(window)
        for attempt in range(3):
            front = self.user.GetForegroundWindow()
            if front == window or front and self._pid(front) == self._pid(window) and not self.user.IsIconic(h):
                return True
            if self.user.IsIconic(h):
                self.user.ShowWindow(h, 9)
            me, other = self.kernel.GetCurrentThreadId(), self.user.GetWindowThreadProcessId(ctypes.c_void_p(front), None) if front else 0
            joined = bool(other and other != me and self.user.AttachThreadInput(me, other, True))              # only the program in front may hand over the focus
            if attempt:
                self._send([Input(1, _Either(key=_Key(0x12, 0, f, 0, 0))) for f in (0, 2)])                    # a tap on Alt lifts that lock too
            self.user.BringWindowToTop(h)
            self.user.SetForegroundWindow(h)
            if joined:
                self.user.AttachThreadInput(me, other, False)
            time.sleep(0.12)
        return self.user.GetForegroundWindow() == window

    # -- opening ----------------------------------------------------------------------------------------------------------
    def programs(self) -> list[str]:
        """What the Start menu lists, read once.

        Returns:
            list[str]: The names.
        """
        if not self._apps:
            out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-StartApps | Select-Object Name,AppID | ConvertTo-Json -Compress"],
                                 capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=40, creationflags=0x08000000).stdout
            try:
                rows = json.loads(out or "[]")
            except ValueError:
                rows = []
            self._apps = [(str(r["Name"]), str(r["AppID"])) for r in (rows if isinstance(rows, list) else [rows])]
        return [a[0] for a in self._apps]

    def open(self, name: str) -> str:
        """Start a program from the Start menu, or go to it when it is open.

        Args:
            name (str): As the Start menu calls it.

        Returns:
            str: "" or why not.
        """
        if (h := self.window(name)) is not None:
            self.focus(h)
            return ""
        self.programs()
        hit = best_app(name, self._apps)
        if hit is None:
            return f"the Start menu has no program called \"{name}\""
        subprocess.Popen(["explorer.exe", "shell:AppsFolder\\" + hit[1]])
        return ""

    def web(self, address: str) -> str:
        """Open a website in your browser.

        Args:
            address (str): With or without https.

        Returns:
            str: "" or why not.
        """
        import webbrowser
        return "" if webbrowser.open(address if "://" in address else "https://" + address) else "I find no browser here"

    # -- mouse and keyboard ------------------------------------------------------------------------------------------------
    def _send(self, events: list[Input]) -> None:
        """Hand events to Windows.

        Args:
            events (list[Input]): The events.

        Raises:
            ValueError: When Windows takes none, as it does for a program that runs as administrator.
        """
        row = (Input * len(events))(*events)
        if self.user.SendInput(len(events), row, ctypes.sizeof(Input)) != len(events):
            raise ValueError("Windows doesn't let me use the mouse and keyboard there")

    @_own_thread
    def pointer(self) -> tuple[int, int]:
        """Where the mouse is.

        Returns:
            tuple[int, int]: Pixels from the left and the top.
        """
        p = (ctypes.c_long * 2)()
        self.user.GetCursorPos(p)
        return p[0], p[1]

    @_own_thread
    def move(self, x: int, y: int) -> None:
        """Move the mouse.

        Args:
            x (int): Pixels from the left.
            y (int): Pixels from the top.
        """
        self.user.SetCursorPos(int(x), int(y))

    @_own_thread
    def click(self, x: int, y: int, how: str = "") -> None:
        """Click.

        Args:
            x (int): Pixels from the left.
            y (int): Pixels from the top.
            how (str): "", ``double`` or ``right``. Defaults to ``''``.
        """
        self.user.SetCursorPos(int(x), int(y))
        time.sleep(0.03)
        down, up = (8, 16) if how == "right" else (2, 4)
        for _ in range(2 if how == "double" else 1):
            self._send([Input(0, _Either(mouse=_Mouse(0, 0, 0, f, 0, 0))) for f in (down, up)])
            time.sleep(0.04)

    def type(self, text: str, stopped: Callable[[], bool] = lambda: False) -> None:
        """Type a text, whatever the keyboard's language.

        Args:
            text (str): The text.
            stopped (Callable[[], bool]): Says when to give up. Optional.
        """
        for i, line in enumerate(text.split("\n")):
            if i:
                self.press("enter")
            for ch in line:
                if stopped():
                    return
                self._thread.submit(self._stroke, ch).result()
                time.sleep(0.012)                                                                              # faster, and the new Notepad loses letters

    def _stroke(self, ch: str) -> None:
        """Type one character: with its real key when the keyboard has one, because some programs (the calculator) ignore anything else.

        Args:
            ch (str): The character.
        """
        front = self.user.GetForegroundWindow()
        layout = self.user.GetKeyboardLayout(self.user.GetWindowThreadProcessId(ctypes.c_void_p(front), None) if front else 0)
        code = self.user.VkKeyScanExW(ctypes.c_wchar(ch), ctypes.c_void_p(layout)) if " " <= ch <= "~" else -1
        if code & 0xFFFF == 0xFFFF or code & 0x600:                                                            # not on this keyboard, or only with Ctrl or AltGr
            self._send(key_events(ch))
        else:
            self._send(stroke_events(code & 0x1FF, self.user.MapVirtualKeyW(code & 0xFF, 0), bool(self.user.GetKeyState(0x14) & 1)))

    @_own_thread
    def press(self, keys: str) -> None:
        """Press a key or combination.

        Args:
            keys (str): Such as ``ctrl+s``.
        """
        self._send(combo_events(keys))

    @_own_thread
    def scroll(self, way: str, view: View) -> None:
        """Turn the wheel in the middle of a window.

        Args:
            way (str): ``up`` or ``down``.
            view (View): The window.
        """
        r = (ctypes.c_long * 4)()
        self.user.GetWindowRect(ctypes.c_void_p(view.id), r)
        self.user.SetCursorPos((r[0] + r[2]) // 2, (r[1] + r[3]) // 2)
        time.sleep(0.03)
        for _ in range(5):
            self._send([Input(0, _Either(mouse=_Mouse(0, 0, (120 if way == "up" else -120) & 0xFFFFFFFF, 0x0800, 0, 0)))])
            time.sleep(0.03)

    def escape(self) -> bool:
        """Whether Esc is held down now, or was tapped since the last look.

        Returns:
            bool: True if so.
        """
        return bool(self.user.GetAsyncKeyState(0x1B) & 0x8001)


def best_app(name: str, apps: list[tuple[str, str]]) -> Optional[tuple[str, str]]:
    """The Start menu entry a name means.

    Args:
        name (str): Such as "vs code".
        apps (list[tuple[str, str]]): Name and id of each entry.

    Returns:
        Optional[tuple[str, str]]: The entry.
    """
    short = {"vs code": "visual studio code", "vscode": "visual studio code", "chrome": "google chrome", "edge": "microsoft edge", "browser": "microsoft edge", "explorer": "file explorer", "files": "file explorer", "terminal": "windows terminal", "teams": "microsoft teams",
             "mail": "outlook", "calc": "calculator"}
    want = name.lower().strip()
    best: Optional[tuple[int, int, tuple[str, str]]] = None
    for w in dict.fromkeys((want, short.get(want, want))):
        for a in apps:
            n = a[0].lower()
            if re.search(r"\b(?:uninstall|readme|release notes|help|website)\b", n) and not re.search(r"\b(?:uninstall|readme|help)\b", want):
                continue
            score = 4 if n == w else 3 if n.startswith(w + " ") else 2 if re.search(rf"\b{re.escape(w)}\b", n) else 1 if all(p in n for p in w.split()) else 0
            if score and (best is None or (score, -len(n)) > best[:2]):
                best = (score, -len(n), a)
    return best[2] if best else None
