"""
modules/tethys/hands/banner.py

The notice on the screen while Hestia works there: what it does now and how to stop it. It runs as a program of its own, takes its text from
its input, one line at a time, and closes when that ends. It never takes the keyboard, and clicks go through it on Windows.
"""
from __future__ import annotations

import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional


class Banner:
    """The notice, seen from Hestia. Without a screen or tkinter it does nothing."""

    def __init__(self) -> None:
        """Open it."""
        self._p: Optional[subprocess.Popen] = None
        try:
            self._p = subprocess.Popen([sys.executable, str(Path(__file__).resolve())], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                                       **({"creationflags": 0x08000000} if sys.platform == "win32" else {}))
        except OSError:
            pass

    def say(self, text: str) -> None:
        """Show what happens now.

        Args:
            text (str): In a few words.
        """
        if self._p is not None and self._p.stdin is not None:
            try:
                self._p.stdin.write(" ".join(text.split())[:70] + "\n")
                self._p.stdin.flush()
            except (OSError, ValueError):
                self._p = None

    def close(self) -> None:
        """Take it away."""
        if self._p is not None and self._p.stdin is not None:
            try:
                self._p.stdin.close()
                self._p.wait(2)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                self._p.kill()
        self._p = None


def show() -> None:
    """Draw it, in its own program."""
    import tkinter as tk
    root = tk.Tk()
    root.title("Hestia at work")
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.configure(bg="#c8552b")
    inner = tk.Frame(root, bg="#2b1d16", padx=16, pady=9)
    inner.pack(padx=2, pady=2)
    now = tk.Label(inner, text="Hestia is starting", fg="#f1e6d3", bg="#2b1d16", font=("Segoe UI", 12, "bold"))
    now.pack()
    tk.Label(inner, text="Esc twice or move the mouse to stop", fg="#c9b59b", bg="#2b1d16", font=("Segoe UI", 10)).pack()

    def place() -> None:
        """Keep it in the middle, just above the taskbar."""
        root.update_idletasks()
        w, h = root.winfo_reqwidth(), root.winfo_reqheight()
        root.geometry(f"{w}x{h}+{(root.winfo_screenwidth() - w) // 2}+{root.winfo_screenheight() - h - 64}")
    place()
    if sys.platform == "win32":
        import ctypes
        user = ctypes.windll.user32                                                       # type: ignore[attr-defined]
        user.GetParent.restype = ctypes.c_void_p
        h = ctypes.c_void_p(user.GetParent(ctypes.c_void_p(root.winfo_id())) or root.winfo_id())
        user.SetWindowLongW(h, -20, user.GetWindowLongW(h, -20) | 0x08000000 | 0x80 | 0x20 | 0x80000)      # no focus, no taskbar, clicks go through
        root.attributes("-alpha", 0.95)
    said: "queue.Queue[Optional[str]]" = queue.Queue()

    def listen() -> None:
        """Take in what Hestia says."""
        sys.stdin.reconfigure(encoding="utf-8")                                           # type: ignore[union-attr]
        for line in sys.stdin:
            said.put(line.strip())
        said.put(None)

    def turn() -> None:
        """Show the newest line, or close."""
        while not said.empty():
            t = said.get()
            if t is None:
                root.destroy()
                return
            now.config(text="Hestia: " + t)
            place()
        root.after(50, turn)
    threading.Thread(target=listen, daemon=True).start()
    turn()
    root.mainloop()


if __name__ == "__main__":
    show()
