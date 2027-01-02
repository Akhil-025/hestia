"""
modules/tethys/phone_screen.py

The screen of your Android phone in a window on this computer, through scrcpy (Genymobile, Apache 2.0). Mouse and keyboard work in that
window. Nothing goes through the internet: it runs over the cable or your own network.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Optional

from core.local_files import new
from core.skills import Skills

SKILLS = Skills("tethys")
_QUIET = 0x08000000 if os.name == "nt" else 0                       # no black window beside it


def program(name: str) -> Optional[str]:
    """Where scrcpy or adb is.

    Args:
        name (str): ``scrcpy`` or ``adb``.

    Returns:
        Optional[str]: The program; None when it isn't installed.
    """
    if p := shutil.which(name):
        return p
    base = os.environ.get("LOCALAPPDATA")
    if base:                                                       # winget puts it here, and a program that runs already doesn't see the new path
        hits = sorted((Path(base) / "Microsoft" / "WinGet" / "Packages").glob(f"Genymobile.scrcpy*/**/{name}.exe"))
        if hits:
            return str(hits[-1])
    return None


def phones(adb: str, run: Callable[..., Any] = subprocess.run) -> list[tuple[str, str]]:
    """The phones that adb sees.

    Args:
        adb (str): The program.
        run (Callable[..., Any]): Runs it; another one in tests. Defaults to ``subprocess.run``.

    Returns:
        list[tuple[str, str]]: Number and state: ``device`` when ready, ``unauthorized`` when the phone still asks.
    """
    out = run([adb, "devices"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=25, creationflags=_QUIET).stdout
    return [(a, b) for a, b in re.findall(r"^(\S+)\t(\w+)", out, re.M)]


@SKILLS.add("tethys_phone_screen", r"(?P<stop>(?:stop|close|end) (?:mirroring|showing|recording) (?:my |the )?(?:android )?phone(?:'s)?(?: screen)?)", r"(?P<rec>record) (?:my |the )?(?:android )?phone(?:'s)? screen",
            r"(?:mirror|cast|project) (?:my |the )?(?:android )?phone(?:'s)?(?: screen)?(?: (?:on|onto|to|in) (?:my |the |this )?(?:laptop|computer|pc))?(?P<opt>(?:,? (?:with|and|but) .+)?)",
            r"(?:show|put|open|control|see) (?:my |the )?(?:android )?phone(?:'s)?(?: screen)? (?:on|onto|from|in) (?:my |the |this )?(?:laptop|computer|pc)(?P<opt2>(?:,? (?:with|and|but) .+)?)")
def phone_screen(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your Android phone's screen in a window here, to look at, to use with mouse and keyboard, or to record.

    Say, for example: "mirror my phone screen".

    Args:
        te (Any): Tethys.
        text (str): "mirror my phone with the phone's screen off".
        m (dict): ``stop`` ends it, ``rec`` records.

    Returns:
        tuple[str, dict]: What happened.

    Raises:
        ValueError: With the next step, when something is missing.
    """
    state = te.__dict__.setdefault("_phone_screen", {})
    old = state.get("process")
    if m.get("stop"):
        if not old or old.poll() is not None:
            return "No phone is being shown.", {"running": False}
        old.terminate()
        try:
            old.wait(8)
        except subprocess.TimeoutExpired:
            old.kill()
        state.clear()
        return "Closed. If you don't need USB debugging for anything else, switch it off on the phone again: it lets any computer you once allowed control it.", {"running": False}
    if old and old.poll() is None:
        return "Your phone is already shown in its window.", {"running": True}
    tool = program("scrcpy")
    if not tool:
        raise ValueError("This needs scrcpy, a free program. Say \"install scrcpy\", or run: winget install --exact --id Genymobile.scrcpy. It is for Android; an iPhone can't do this")
    adb = program("adb") or str(Path(tool).with_name("adb.exe" if os.name == "nt" else "adb"))
    try:
        seen = phones(adb)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("scrcpy is there, but its helper adb doesn't start. Install it again with winget") from exc
    ready = [n for n, s in seen if s == "device"]
    if not ready:
        if any(s == "unauthorized" for _, s in seen):
            raise ValueError("Your phone is asking whether it may trust this computer. Unlock it, press Allow, then ask me again")
        raise ValueError("I see no phone. On it, open Settings, About phone, and tap Build number seven times; then Developer options, USB debugging on. Connect the cable, unlock it and press Allow")
    low = text.lower()
    args = [tool, "--serial", ready[0], "--window-title", "Phone", "--max-size", "1600"]
    data: dict[str, Any] = {"running": True}
    if re.search(r"screen (?:is )?(?:off|dark|black)", low):
        args += ["--turn-screen-off", "--stay-awake"]
    if re.search(r"(?:no|without) (?:sound|audio)", low):
        args.append("--no-audio")
    if re.search(r"(?:only|just) (?:look|watch|view)|view[- ]only|(?:no|without) control", low):
        args.append("--no-control")
    if m.get("rec"):
        data["file"] = str(new("tethys", "phone screen.mkv"))      # an mkv stays readable when it is cut off
        args += ["--record", data["file"]]
    p = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=str(Path(tool).parent) if os.name == "nt" else None, creationflags=_QUIET)
    time.sleep(1.5)
    if p.poll() is not None:
        raise ValueError("scrcpy closed again at once. Unlock the phone, unplug and plug the cable, and try once more")
    state["process"] = p
    return ("Recording your phone's screen to " + data["file"] + ". " if m.get("rec") else "Your phone is in a window now; mouse and keyboard work in it. ") + "Close the window or say \"stop mirroring my phone\" to end it.", data
