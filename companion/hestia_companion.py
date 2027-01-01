#!/usr/bin/env python3
"""
Hestia companion: connects this computer to the Hestia that runs on another one.

    python hestia_companion.py join http://HUB:5000 K7QP-3MXA     connect with a code from Hestia's Devices page
    python hestia_companion.py install                            start by itself from now on
    python hestia_companion.py folders ~/Documents ~/Projects     which folders Hestia may search and fetch from
    python hestia_companion.py allow shutdown                     allow something that is off (or: deny lock)
    python hestia_companion.py allow screen                       show the screen once when asked, after a yes here each time
    python hestia_companion.py allow clipboard_sync               share the clipboard with your other computers that allow it
    python hestia_companion.py allow models                       let Hestia use the Ollama models on this computer
    python hestia_companion.py allow hands                        let Hestia use this computer's mouse and keyboard for you
    python hestia_companion.py status | run | leave | uninstall

One file, nothing to install besides Python 3.9 or newer. Works on Windows, macOS, Linux and Android (Termux with
Termux:API). It opens no port: it asks the hub for errands. It does only what is in ALLOWED below and what you allowed
here, whatever the hub asks, and it never lists or sends files that hold keys or passwords.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

VERSION = 4
HOME = Path(os.environ.get("HESTIA_COMPANION_HOME") or Path.home() / ".hestia-companion")
CONFIG = HOME / "config.json"
TERMUX = "com.termux" in os.environ.get("PREFIX", "")
WINDOWS, MAC = os.name == "nt", sys.platform == "darwin"
#: On from the start. Everything else has to be allowed here first.
ALLOWED = ["notify", "open", "ring", "say", "clipboard_get", "clipboard_set", "lock", "volume", "mute", "unmute", "play", "pause", "next", "previous", "fetch", "put", "index"]
OFF = ["sleep", "shutdown", "restart", "screen", "clipboard_sync", "models", "security", "hands"]
PIECE = 4 << 20                                                 # a large file travels in pieces, so a break costs little
SKIP_FOLDERS = {"node_modules", "__pycache__", "appdata", "library", "venv", "$recycle.bin", "system volume information", "site-packages"}
SECRET = re.compile(r"^\.|\.(?:key|pem|pfx|p12|kdbx|keystore|jks|ppk|ovpn|wallet)$|^id_(?:rsa|dsa|ecdsa|ed25519)|credential|password|passwd|secret", re.I)
MOST_FILES = 200000


class Refused(Exception):
    """The hub no longer knows this computer's key."""


def load() -> dict:
    """Read the settings.

    Returns:
        dict: The settings; empty before joining.
    """
    try:
        return json.loads(CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save(c: dict) -> None:
    """Write the settings so that only you can read them.

    Args:
        c (dict): The settings.
    """
    HOME.mkdir(parents=True, exist_ok=True)
    part = CONFIG.with_suffix(".part")
    with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
        json.dump(c, f, indent=2)
    part.replace(CONFIG)


class Hub:
    """Talks to Hestia."""

    def __init__(self, address: str, key: str = "") -> None:
        """Remember where the hub is.

        Args:
            address (str): Such as ``http://192.168.1.20:5000``.
            key (str): This computer's key. Defaults to ``''``.
        """
        self.address, self.key = address.rstrip("/"), key

    def call(self, path: str, data: object = None, stream: object = None, size: int = 0, timeout: float = 30, start: int = 0) -> object:
        """Send a request.

        Args:
            path (str): The address to ask, such as ``/api/chat``.
            data (object): Sent as JSON when given.
            stream (object): An open file to send instead.
            size (int): Its length. Defaults to ``0``.
            timeout (float): Seconds to wait. Defaults to ``30``.
            start (int): Leave out this many bytes at the beginning. Defaults to ``0``.

        Returns:
            object: The open answer.

        Raises:
            Refused: When the key is no longer good.
        """
        head = {"User-Agent": f"HestiaCompanion/{VERSION} ({platform.system()})"}
        if self.key:
            head["Authorization"] = "Bearer " + self.key
        if start:
            head["Range"] = f"bytes={start}-"
        body = None
        if stream is not None:
            body, head["Content-Type"], head["Content-Length"] = stream, "application/octet-stream", str(size)
        elif data is not None:
            body, head["Content-Type"] = json.dumps(data).encode(), "application/json"
        try:
            return urllib.request.urlopen(urllib.request.Request(self.address + path, data=body, headers=head), timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                raise Refused("Hestia no longer knows this computer. Join again with a new code.") from None
            try:
                said = json.loads(exc.read().decode()).get("error")
            except ValueError:
                said = ""
            raise OSError(said or f"Hestia answered {exc.code}") from None

    def json(self, path: str, data: object = None, **more: object) -> object:
        """Send a request and read JSON.

        Args:
            path (str): The address to ask, such as ``/api/chat``.
            data (object): Sent as JSON when given.
            **more (object): Passed on to ``call``.

        Returns:
            object: The answer.
        """
        with self.call(path, data, **more) as r:                    # type: ignore[arg-type]
            return json.loads(r.read().decode())


# -- this computer --------------------------------------------------------------------------------------------------
def run(*cmd: str, text: str = "", give: "str | None" = None, wait: float = 15) -> str:
    """Run a program of the system.

    Args:
        *cmd (str): The program and its arguments, never a shell line.
        text (str): Handed over as the environment variable HESTIA_TEXT, so it can't be read as a command. Defaults to ``''``.
        give (str | None): Written to its input. Optional.
        wait (float): Seconds. Defaults to ``15``.

    Returns:
        str: What it printed.

    Raises:
        OSError: When it is missing or fails.
    """
    if not shutil.which(cmd[0]):
        raise OSError(f"{cmd[0]} isn't installed here")
    flags = {"creationflags": 0x08000000} if WINDOWS else {}
    try:
        r = subprocess.run(cmd, input=give, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=wait, env={**os.environ, "HESTIA_TEXT": text}, **flags)
    except subprocess.TimeoutExpired:
        raise OSError(f"{cmd[0]} didn't finish") from None
    if r.returncode:
        raise OSError((r.stderr or r.stdout or f"{cmd[0]} failed").strip()[:300])
    return r.stdout


def powershell(script: str, text: str = "", wait: float = 20) -> str:
    """Run a fixed PowerShell script.

    Args:
        script (str): The script; it reads words from ``$env:HESTIA_TEXT``.
        text (str): The words. Defaults to ``''``.
        wait (float): Seconds. Defaults to ``20``.

    Returns:
        str: What it printed.
    """
    return run("powershell", "-NoProfile", "-NonInteractive", "-Command", "[Console]::OutputEncoding=[Text.Encoding]::UTF8;" + script, text=text, wait=wait)


def osa(script: str, *args: str) -> str:
    """Run a fixed AppleScript.

    Args:
        script (str): The lines inside ``on run argv``.
        *args (str): Its arguments.

    Returns:
        str: What it printed.
    """
    return run("osascript", "-e", f"on run argv\n{script}\nend run", *args)


def first(*choices: tuple, **more: object) -> str:
    """Run the first program that is installed.

    Args:
        *choices (tuple): Programs with their arguments.
        **more (object): Passed on to ``run``.

    Returns:
        str: What it printed.

    Raises:
        OSError: When none is installed.
    """
    for c in choices:
        if shutil.which(c[0]):
            return run(*c, **more)                                  # type: ignore[arg-type]
    raise OSError("This needs one of: " + ", ".join(c[0] for c in choices))


def key(code: int, times: int = 1) -> None:
    """Press a media key on Windows.

    Args:
        code (int): The virtual key.
        times (int): How often. Defaults to ``1``.
    """
    import ctypes
    for _ in range(times):
        ctypes.windll.user32.keybd_event(code, 0, 0, 0)             # type: ignore[attr-defined]
        ctypes.windll.user32.keybd_event(code, 0, 2, 0)             # type: ignore[attr-defined]


def notify(title: str, text: str) -> None:
    """Show a notification.

    Args:
        title (str): The heading.
        text (str): The message.
    """
    if WINDOWS:
        powershell("Add-Type -AssemblyName System.Windows.Forms,System.Drawing;$t,$b=$env:HESTIA_TEXT -split \"`n\",2;$n=New-Object System.Windows.Forms.NotifyIcon;"
                   "$n.Icon=[System.Drawing.SystemIcons]::Information;$n.Visible=$true;$n.ShowBalloonTip(9000,$t,$b,'None');Start-Sleep 6;$n.Dispose()", f"{title}\n{text or ' '}")
    elif TERMUX:
        run("termux-notification", "--title", title, "--content", text)
    elif MAC:
        osa("display notification (item 2 of argv) with title (item 1 of argv)", title, text)
    else:
        run("notify-send", "--app-name=Hestia", "--", title, text)


def speak(text: str) -> None:
    """Say something aloud.

    Args:
        text (str): The words.
    """
    if WINDOWS:
        powershell("(New-Object -ComObject SAPI.SpVoice).Speak($env:HESTIA_TEXT)|Out-Null", text, 90)
    elif TERMUX:
        run("termux-tts-speak", give=text, wait=90)
    elif MAC:
        run("say", give=text, wait=90)
    else:
        first(("spd-say", "--wait", "-e"), ("espeak-ng", "--stdin"), ("espeak", "--stdin"), give=text, wait=90)


def ring(text: str) -> None:
    """Make noise for ten seconds, so the device can be found.

    Args:
        text (str): Shown as well.
    """
    try:
        notify("Hestia is looking for this device", text)
    except OSError:
        pass
    end = time.time() + 10
    while time.time() < end:
        if WINDOWS:
            import winsound
            winsound.Beep(1200, 350)                                # type: ignore[attr-defined]
        elif TERMUX:
            run("termux-vibrate", "-f", "-d", "600")
            run("termux-tts-speak", "-s", "ALARM", "Here I am")
        elif MAC:
            run("afplay", "/System/Library/Sounds/Sosumi.aiff")
        else:
            first(("canberra-gtk-play", "-i", "alarm-clock-elapsed"), ("paplay", "/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga"), ("spd-say", "--wait", "Here I am"))
        time.sleep(0.4)


def clipboard(text: "str | None" = None) -> str:
    """Read or fill the clipboard.

    Args:
        text (str | None): What to put in it; it is read when omitted. Optional.

    Returns:
        str: What is in it.
    """
    if WINDOWS:
        return powershell("Get-Clipboard -Raw").rstrip("\r\n") if text is None else (powershell("Set-Clipboard -Value $env:HESTIA_TEXT", text), text)[1]
    if TERMUX:
        return run("termux-clipboard-get") if text is None else (run("termux-clipboard-set", give=text), text)[1]
    if MAC:
        return run("pbpaste") if text is None else (run("pbcopy", give=text), text)[1]
    if text is None:
        return first(("wl-paste", "--no-newline"), ("xclip", "-selection", "clipboard", "-o"), ("xsel", "-b", "-o"))
    tool = next((c for c in (("wl-copy",), ("xclip", "-selection", "clipboard"), ("xsel", "-b", "-i")) if shutil.which(c[0])), None)
    if tool is None:
        raise OSError("This needs one of: wl-copy, xclip, xsel")
    p = subprocess.Popen(tool, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)      # it stays to serve the text
    assert p.stdin is not None
    p.stdin.write(text.encode())
    p.stdin.close()
    return text


def private(text: str) -> bool:
    """Whether a copied text looks like a password, key or card number.

    Args:
        text (str): The text to check.

    Returns:
        bool: True if it should stay on this computer.
    """
    t = text.strip()
    if len(t) > 15000 or re.search(r"-----BEGIN|\b(?:sk|pk|ghp|gho|xox[bp]|AKIA|AIza)[-_\w]{12,}|password|passwd|\botp\b", t, re.I):
        return True
    if re.fullmatch(r"\d{4,8}|(?:\d[ -]?){13,19}", t):
        return True
    kinds = sum(bool(re.search(p, t)) for p in (r"[a-z]", r"[A-Z]", r"\d", r"[^\w\s]"))
    return bool(re.fullmatch(r"\S{8,64}", t)) and kinds >= 3 and not re.match(r"https?://|[\w.+-]+@[\w-]+\.|[A-Za-z]:\\|/", t)


def media(action: str) -> None:
    """Control the music or video that plays.

    Args:
        action (str): ``play``, ``pause``, ``next`` or ``previous``.
    """
    if WINDOWS:
        key({"next": 0xB0, "previous": 0xB1}.get(action, 0xB3))
    elif MAC:
        verb = {"play": "play", "pause": "pause", "next": "next track", "previous": "previous track"}[action]
        osa("".join(f'if application "{a}" is running then\ntell application "{a}" to {verb}\nreturn "ok"\nend if\n' for a in ("Spotify", "Music")) + 'error "Neither Spotify nor Music is open"')
    elif TERMUX:
        raise OSError("Android doesn't let Termux control other players")
    else:
        run("playerctl", action)


def volume(level: "int | None", mute: "bool | None" = None) -> None:
    """Set the volume, or switch the sound off or on.

    Args:
        level (int | None): 0 to 100. Optional.
        mute (bool | None): Whether to switch it off. Optional.
    """
    if WINDOWS:
        if mute is not None:
            level = 0 if mute else 40
        key(0xAE, 50)
        key(0xAF, int(level or 0) // 2)
    elif MAC:
        run("osascript", "-e", f"set volume {'with' if mute else 'without'} output muted" if mute is not None else f"set volume output volume {int(level or 0)}")
    elif TERMUX:
        most = next((int(x["max_volume"]) for x in json.loads(run("termux-volume")) if x["stream"] == "music"), 15)
        run("termux-volume", "music", str(round(most * (0 if mute else 40 if mute is False else int(level or 0)) / 100)))
    elif mute is not None:
        first(("wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", str(int(mute))), ("pactl", "set-sink-mute", "@DEFAULT_SINK@", str(int(mute))), ("amixer", "-q", "set", "Master", "mute" if mute else "unmute"))
    else:
        first(("wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{int(level or 0)}%"), ("pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{int(level or 0)}%"), ("amixer", "-q", "set", "Master", f"{int(level or 0)}%"))


def power(action: str) -> None:
    """Lock, sleep, shut down or restart.

    Args:
        action (str): Which one.
    """
    if TERMUX:
        raise OSError("Android doesn't allow this")
    if WINDOWS:
        cmd = {"lock": ("rundll32.exe", "user32.dll,LockWorkStation"), "sleep": ("rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"),
               "shutdown": ("shutdown", "/s", "/t", "30"), "restart": ("shutdown", "/r", "/t", "30")}[action]
    elif MAC:
        cmd = {"lock": ("pmset", "displaysleepnow"), "sleep": ("pmset", "sleepnow"), "shutdown": ("osascript", "-e", 'tell application "System Events" to shut down'),
               "restart": ("osascript", "-e", 'tell application "System Events" to restart')}[action]
    else:
        cmd = {"lock": ("loginctl", "lock-session"), "sleep": ("systemctl", "suspend"), "shutdown": ("systemctl", "poweroff"), "restart": ("systemctl", "reboot")}[action]
    run(*cmd)


def battery() -> dict:
    """Read the charge of this computer and whether it is plugged in.

    Returns:
        dict: ``battery`` and ``charging``; empty without one.
    """
    try:
        if WINDOWS:
            import ctypes

            class Power(ctypes.Structure):
                """What Windows fills in."""

                _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte), ("saver", ctypes.c_ubyte), ("left", ctypes.c_ulong), ("full", ctypes.c_ulong)]
            p = Power()
            ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p))                            # type: ignore[attr-defined]
            return {"battery": p.percent, "charging": int(p.ac == 1)} if p.percent <= 100 and not p.flag & 128 else {}
        if TERMUX:
            b = json.loads(run("termux-battery-status", wait=8))
            return {"battery": b["percentage"], "charging": int(b.get("plugged") != "UNPLUGGED")}
        if MAC:
            t = run("pmset", "-g", "batt")
            m = re.search(r"(\d+)%", t)
            return {"battery": int(m[1]), "charging": int("AC Power" in t)} if m else {}
        for d in Path("/sys/class/power_supply").glob("BAT*"):
            return {"battery": int((d / "capacity").read_text(encoding="utf-8")), "charging": int((d / "status").read_text(encoding="utf-8").strip() != "Discharging")}
    except (OSError, ValueError, KeyError, AttributeError):
        pass
    return {}


def kind() -> str:
    """What sort of device this is.

    Returns:
        str: ``phone``, ``laptop`` or ``desktop``.
    """
    return "phone" if TERMUX else "laptop" if battery() else "desktop"


def machine(c: dict) -> dict:
    """What this computer can do and how it is: processor, memory, graphics card, models, temperature, way to the hub.

    Args:
        c (dict): The settings.

    Returns:
        dict: Those that can be read.
    """
    out: dict = {"cores": os.cpu_count() or 1}
    try:
        out["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
        out["cpu_load"] = round(min(100.0, 100 * os.getloadavg()[0] / (os.cpu_count() or 1)), 1)
    except (AttributeError, OSError, ValueError):
        if WINDOWS:
            try:
                a, b = powershell("(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory; (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average").split()[:2]
                out["ram_gb"], out["cpu_load"] = round(float(a) / 1e9, 1), float(b)
            except (OSError, ValueError):
                pass
    if shutil.which("nvidia-smi"):
        try:
            name, mem, warm = (x.strip() for x in run("nvidia-smi", "--query-gpu=name,memory.total,temperature.gpu", "--format=csv,noheader,nounits").splitlines()[0].split(","))
            out["gpu"], out["gpu_gb"], out["temperature"] = name, round(float(mem) / 1024, 1), float(warm)
        except (OSError, ValueError, IndexError):
            pass
    try:
        heat = [int(p.read_text(encoding="utf-8")) / 1000 for p in Path("/sys/class/thermal").glob("thermal_zone*/temp")]
        if heat and 0 < max(heat) < 120:
            out["temperature"] = max(heat)
    except (OSError, ValueError):
        pass
    if "models" in c.get("allowed", ALLOWED):
        try:
            with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2) as r:
                out["models"] = [m["name"] for m in json.loads(r.read().decode()).get("models", [])][:40]
        except (OSError, ValueError, KeyError):
            pass
    try:
        u, t = urllib.parse.urlsplit(c.get("hub", "")), time.monotonic()
        with socket.create_connection((u.hostname or "", u.port or (443 if u.scheme == "https" else 80)), timeout=3) as s:
            out["latency_ms"], out["ip"] = round(1000 * (time.monotonic() - t), 1), s.getsockname()[0]
    except (OSError, ValueError):
        pass
    if metered():
        out["network"] = "metered"
    return out


def metered() -> bool:
    """Whether this connection costs by the amount, such as a phone's hotspot.

    Returns:
        bool: True if the system says so.
    """
    try:
        if WINDOWS:
            return "Unrestricted" not in powershell("[void][Windows.Networking.Connectivity.NetworkInformation,Windows,ContentType=WindowsRuntime]; [Windows.Networking.Connectivity.NetworkInformation]::GetInternetConnectionProfile().GetConnectionCost().NetworkCostType")
        if TERMUX:
            return not json.loads(run("termux-wifi-connectioninfo")).get("ssid")
        if shutil.which("nmcli"):
            return "yes" in run("nmcli", "-t", "-f", "GENERAL.METERED", "dev", "show").split("\n")[0]
    except (OSError, ValueError):
        pass
    return False


def permitted(what: str) -> bool:
    """Ask the person in front of this computer; no answer within half a minute means no.

    Args:
        what (str): The question.

    Returns:
        bool: Whether they said yes.

    Raises:
        OSError: When nobody can be asked.
    """
    if WINDOWS:
        return powershell("$r=(New-Object -ComObject WScript.Shell).Popup($env:HESTIA_TEXT,30,'Hestia',4+32+256+4096); $r", what, 40).strip() == "6"
    if MAC:
        try:
            return "Allow" in osa('display dialog (item 1 of argv) buttons {"No", "Allow"} default button "No" giving up after 30 with title "Hestia"', what)
        except OSError:
            return False
    if shutil.which("zenity"):
        return subprocess.run(["zenity", "--question", "--title=Hestia", "--timeout=30", "--default-cancel", "--no-markup", "--text=" + what], capture_output=True).returncode == 0
    if shutil.which("kdialog"):
        try:
            return subprocess.run(["kdialog", "--title", "Hestia", "--warningyesno", what], capture_output=True, timeout=30).returncode == 0
        except subprocess.TimeoutExpired:
            return False
    raise OSError("This computer can't ask the person in front of it, so nothing was done (install zenity there)")


def screenshot() -> Path:
    """A picture of the screen.

    Returns:
        Path: A temporary PNG file.
    """
    to = HOME / f"screen-{uuid.uuid4().hex}.png"
    HOME.mkdir(parents=True, exist_ok=True)
    if WINDOWS:
        powershell("Add-Type -AssemblyName System.Windows.Forms,System.Drawing; $b=[Windows.Forms.SystemInformation]::VirtualScreen; $i=New-Object Drawing.Bitmap $b.Width,$b.Height; $g=[Drawing.Graphics]::FromImage($i); $g.CopyFromScreen($b.Location,[Drawing.Point]::Empty,$b.Size); $i.Save($env:HESTIA_TEXT)", str(to))
    elif MAC:
        run("screencapture", "-x", str(to))
    else:
        first(("grim", str(to)), ("gnome-screenshot", "-f", str(to)), ("scrot", str(to)), ("import", "-window", "root", str(to)))
    return to


def send_file(hub: "Hub", p: Path) -> dict:
    """Hand over a file; a large one in pieces that go on where a broken connection stopped.

    Args:
        hub (Hub): The connection to Hestia's computer.
        p (Path): The file.

    Returns:
        dict: What the hub kept.

    Raises:
        OSError: When it fails again and again, or the file changes meanwhile.
    """
    st = p.stat()
    if st.st_size <= 2 * PIECE:
        with p.open("rb") as f:
            return hub.json("/api/device/file?name=" + urllib.parse.quote(p.name), stream=f, size=st.st_size, timeout=600)        # type: ignore[return-value]
    q = urllib.parse.urlencode({"name": p.name, "size": st.st_size, "mark": f"{st.st_mtime_ns:x}"})
    bad = 0
    while True:
        try:
            at = int(hub.json("/api/device/part?" + q)["have"])                                   # type: ignore[index]
            while at < st.st_size:
                if p.stat().st_mtime_ns != st.st_mtime_ns:
                    raise OSError("The file changed while it was being sent")
                with p.open("rb") as f:
                    f.seek(at)
                    piece = f.read(PIECE)
                r = hub.json(f"/api/device/part?{q}&at={at}", stream=io.BytesIO(piece), size=len(piece), timeout=300)
                at, bad = int(r["have"]), 0                                                      # type: ignore[index]
                if r.get("id"):                                                                 # type: ignore[union-attr]
                    return r                                                                     # type: ignore[return-value]
            raise OSError("The hub lost the file")
        except Refused:
            raise
        except OSError as exc:
            bad += 1
            if bad > 8 or "changed" in str(exc):
                raise
            time.sleep(min(60, 2 ** bad))


def facts(c: dict) -> dict:
    """What this computer reports about itself.

    Args:
        c (dict): The settings.

    Returns:
        dict: The readings.
    """
    out: dict = {"companion": True, "version": VERSION, "host": socket.gethostname(), "os": f"{'Android' if TERMUX else platform.system()} {platform.release()}"[:60], "actions": sorted(c.get("allowed", ALLOWED)),
                 "folders": [str(f) for f in c.get("folders", [])], **battery()}
    try:
        d = shutil.disk_usage(Path.home())
        out["disk_free_gb"], out["disk_total_gb"] = round(d.free / 1e9, 1), round(d.total / 1e9, 1)
    except OSError:
        pass
    out.update(machine(c))
    node = uuid.getnode()
    if not node >> 40 & 1:                                          # otherwise Python made it up
        out["mac"] = ":".join(f"{node:012x}"[i:i + 2] for i in range(0, 12, 2))
    if TERMUX and c.get("location", True):
        try:
            p = json.loads(run("termux-location", "-p", "network", wait=25))
            out["location"] = {"lat": p["latitude"], "lon": p["longitude"], "accuracy": p.get("accuracy")}
        except (OSError, ValueError, KeyError):
            pass
    return out


# -- files -----------------------------------------------------------------------------------------------------------
def may_send(path: str, c: dict) -> Path:
    """Check that a file is in a folder you shared.

    Args:
        path (str): The file.
        c (dict): The settings.

    Returns:
        Path: The real file.

    Raises:
        OSError: When it isn't.
    """
    p = Path(path).expanduser().resolve()
    for f in c.get("folders", []):
        root = Path(f).expanduser().resolve()
        if root in p.parents and p.is_file() and not any(SECRET.search(x) for x in p.relative_to(root).parts):
            return p
    raise OSError("That file isn't in a folder this computer shares")


def scan(c: dict) -> "list[dict]":
    """List the files in the shared folders.

    Args:
        c (dict): The settings.

    Returns:
        list[dict]: ``path``, ``size`` and ``changed``.
    """
    out: list = []
    for f in c.get("folders", []):
        for at, dirs, files in os.walk(Path(f).expanduser().resolve()):
            dirs[:] = [d for d in dirs if d.lower() not in SKIP_FOLDERS and not SECRET.search(d)]
            for n in files:
                if SECRET.search(n):
                    continue
                try:
                    s = os.stat(os.path.join(at, n))
                except OSError:
                    continue
                out.append({"path": os.path.join(at, n), "size": s.st_size, "changed": int(s.st_mtime)})
                if len(out) >= MOST_FILES:
                    return out
    return out


def send_list(hub: Hub, c: dict) -> int:
    """Tell the hub which files there are.

    Args:
        hub (Hub): The connection to Hestia's computer.
        c (dict): The settings.

    Returns:
        int: How many.
    """
    rows = scan(c)
    for i in range(0, max(1, len(rows)), 2000):
        hub.json("/api/device/index", {"fresh": i == 0, "files": rows[i:i + 2000]}, timeout=60)
    hub.json("/api/device/report", {"files": len(rows)})
    return len(rows)


def inbox() -> Path:
    """Where files from your other devices arrive.

    Returns:
        Path: ``Downloads/Hestia``.
    """
    p = (Path.home() / "storage" / "downloads" if TERMUX and (Path.home() / "storage" / "downloads").exists() else Path.home() / "Downloads") / "Hestia"
    p.mkdir(parents=True, exist_ok=True)
    return p


# -- errands ----------------------------------------------------------------------------------------------------------
def do(hub: Hub, c: dict, action: str, a: dict) -> dict:
    """Carry out an errand.

    Args:
        hub (Hub): The connection to Hestia's computer.
        c (dict): The settings.
        action (str): What to do.
        a (dict): Its details.

    Returns:
        dict: What came of it.

    Raises:
        OSError: When it isn't allowed or fails.
    """
    if action not in ALLOWED + OFF or action not in c.get("allowed", ALLOWED):
        raise OSError(f"\"{action}\" isn't allowed on this computer. To allow it, run there: python hestia_companion.py allow {action}")
    text = str(a.get("text") or "")
    if action == "notify":
        threading.Thread(target=_quietly, args=(notify, str(a.get("title") or "Hestia"), text), daemon=True).start()
    elif action == "ring":
        threading.Thread(target=_quietly, args=(ring, text), daemon=True).start()
        return {"text": "Ringing"}
    elif action == "say":
        threading.Thread(target=_quietly, args=(speak, text), daemon=True).start()
    elif action == "open":
        url = str(a.get("url") or "")
        if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
            raise OSError("Only web addresses can be opened")
        if TERMUX:
            run("termux-open-url", url)
        else:
            import webbrowser
            if not webbrowser.open(url):
                raise OSError("No browser could be opened")
    elif action == "clipboard_get":
        return {"clipboard": clipboard()[:15000]}
    elif action == "clipboard_set":
        clipboard(text)
    elif action in ("play", "pause", "next", "previous"):
        media(action)
    elif action in ("volume", "mute", "unmute"):
        volume(max(0, min(100, int(float(a.get("level") or 0)))) if action == "volume" else None, None if action == "volume" else action == "mute")
    elif action == "fetch":
        p = may_send(str(a.get("path") or ""), c)
        if p.stat().st_size > 25e6 and not a.get("anyway") and metered():
            raise OSError(f"{p.name} has {p.stat().st_size / 1e6:.0f} MB and this computer is on a metered connection. Say \"anyway\" to send it all the same")
        r = send_file(hub, p)
        return {"id": r["id"], "name": r["name"], "size": r["size"]}                                 # type: ignore[index]
    elif action == "put":
        name = re.sub(r"[\x00-\x1f<>:\"/\\|?*]+", "_", str(a.get("name") or "file")).strip(" .") or "file"
        to, n = inbox() / name, 2
        while to.exists():
            to, n = inbox() / f"{Path(name).stem} ({n}){Path(name).suffix}", n + 1
        part = to.with_name(to.name + ".part")
        part.unlink(missing_ok=True)
        for go in range(9):                                        # after a break, go on where it stopped
            try:
                have = part.stat().st_size if part.exists() else 0
                with hub.call(f"/api/device/file/{int(a.get('id') or 0)}", timeout=600, start=have) as r, part.open("ab" if have and r.status == 206 else "wb") as f:                          # type: ignore[attr-defined]
                    want = r.headers.get("Content-Length")                                       # type: ignore[attr-defined]
                    begin = f.tell()
                    shutil.copyfileobj(r, f)
                    if want and f.tell() - begin < int(want):
                        raise OSError("The connection broke")
                break
            except Refused:
                raise
            except OSError:
                if go == 8:
                    raise
                time.sleep(min(60, 2 ** go))
        part.replace(to)
        threading.Thread(target=_quietly, args=(notify, "From your other device", f"{to.name} is in {to.parent}"), daemon=True).start()
        return {"text": f"Saved as {to.name}"}
    elif action == "screen":
        if not permitted("Hestia asks to see this screen once. The picture goes to your own Hestia only."):
            raise OSError("The person at the computer said no")
        shot = screenshot()
        try:
            r = send_file(hub, shot)
        finally:
            shot.unlink(missing_ok=True)
        return {"id": r["id"], "name": r["name"], "size": r["size"]}
    elif action == "security":
        return security(a)
    elif action == "hands":
        return hands(a)
    elif action == "index":
        return {"text": f"{send_list(hub, c)} files"}
    else:
        power(action)
    return {}


def get_shield(hub: Hub) -> str:
    """Fetch the list of security checks. This happens only when you allow it on this computer, never on the hub's word.

    Args:
        hub (Hub): The connection to Hestia's computer.

    Returns:
        str: What to tell you.

    Raises:
        OSError: When it isn't what it should be.
    """
    with hub.call("/api/device/shield.py") as r:
        text = r.read(2 << 20).decode("utf-8")                      # type: ignore[attr-defined]
    try:
        compile(text, "hestia_shield.py", "exec")
    except SyntaxError as exc:
        raise OSError("The list of checks arrived damaged. Try again") from exc
    if "class Shield" not in text:
        raise OSError("That isn't the list of checks. Try again")
    HOME.mkdir(parents=True, exist_ok=True)
    part = HOME / "hestia_shield.part"
    part.write_text(text, encoding="utf-8")
    part.replace(HOME / "hestia_shield.py")
    return f"The checks are in {HOME / 'hestia_shield.py'}, where you can read them. Hestia can look at this computer's security now. You are asked here before every change."


def get_hands(hub: Hub) -> str:
    """Fetch the program that uses the mouse and keyboard. This happens only when you allow it on this computer, never on the hub's word.

    Args:
        hub (Hub): The connection to Hestia's computer.

    Returns:
        str: What to tell you.

    Raises:
        OSError: When it isn't what it should be.
    """
    import zipfile
    if TERMUX:
        raise OSError("On a phone, Hestia's Android app does this, not this program")
    if MAC:
        raise OSError("This doesn't work on a Mac yet")
    with hub.call("/api/device/hands.zip") as r:
        raw = r.read(4 << 20)                                       # type: ignore[attr-defined]
    HOME.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            files = {n: z.read(n).decode("utf-8") for n in z.namelist() if re.fullmatch(r"hestia_hands/\w+\.py", n)}
        for n, text in files.items():
            compile(text, n, "exec")
    except (zipfile.BadZipFile, SyntaxError, UnicodeDecodeError) as exc:
        raise OSError("It arrived damaged. Try again") from exc
    if "hestia_hands/near.py" not in files:
        raise OSError("That isn't what I asked for. Hestia may be older than this program")
    (HOME / "hestia_hands").mkdir(exist_ok=True)
    for n, text in files.items():
        part = (HOME / n).with_suffix(".part")
        part.write_text(text, encoding="utf-8")
        part.replace(HOME / n)
    return (f"The program is in {HOME / 'hestia_hands'}, where you can read it. Hestia can now open programs, click and type here when you ask her. A notice shows while she does. "
            "Esc twice or moving the mouse stops her, and she asks before she sends, buys or deletes anything. To take it back: python hestia_companion.py deny hands")


def hands(a: dict) -> dict:
    """Read a window, click or type here, one thing at a time.

    Args:
        a (dict): What to do.

    Returns:
        dict: What came of it.

    Raises:
        OSError: When the program is missing or it fails.
    """
    if not (HOME / "hestia_hands" / "near.py").exists():
        raise OSError("The program for that isn't here yet. Run on that computer: python hestia_companion.py allow hands")
    if str(HOME) not in sys.path:
        sys.path.insert(0, str(HOME))
    import importlib
    try:
        return importlib.import_module("hestia_hands.near").do(a)
    except ValueError as exc:
        raise OSError(str(exc)) from None


def security(a: dict) -> dict:
    """Check this computer's security, or change something from the fixed list after asking the person here.

    Args:
        a (dict): ``do`` (``look``, ``fix`` or ``undo``), ``ids`` or ``numbers``.

    Returns:
        dict: What was found or changed.

    Raises:
        OSError: When the list is missing or the person said no.
    """
    import importlib.util
    f = HOME / "hestia_shield.py"
    if TERMUX or not f.exists():
        raise OSError("A phone checks its security with Hestia's Android app, not with this program" if TERMUX else "The list of checks isn't here yet. Run on that computer: python hestia_companion.py allow security")
    spec = importlib.util.spec_from_file_location("hestia_shield", f)
    mod = importlib.util.module_from_spec(spec)                       # type: ignore[arg-type]
    sys.modules["hestia_shield"] = mod
    spec.loader.exec_module(mod)                                      # type: ignore[union-attr]
    s = mod.Shield(HOME)
    if a.get("do") == "look":
        got = s.audit()
        for r in got["checks"]:
            if isinstance(r["value"], (str, list, dict)):
                r["value"] = str(r["value"])[:150]
        return got
    if a.get("do") == "fix":
        ids = [str(i) for i in a.get("ids") or []][:80]
        what = [s.checks[i].title for i in ids if i in s.checks]
        if not what:
            raise OSError("None of these changes is on this computer's list")
        if not permitted("Hestia asks to make this computer safer:\n\n- " + "\n- ".join(what[:30]) + (f"\n- and {len(what) - 30} more" if len(what) > 30 else "") + "\n\nEach change can be undone. Allow it?"):
            raise OSError("The person at the computer said no")
        return {"changes": s.apply(ids)}
    if a.get("do") == "undo":
        nums = [int(n) for n in a.get("numbers") or []]
        what = [s.checks[r["id"]].title for r in s.journal() if r["number"] in nums and r["id"] in s.checks]
        if not permitted("Hestia asks to put these settings back, which makes this computer easier to attack:\n\n- " + "\n- ".join(what[:30]) + "\n\nAllow it?"):
            raise OSError("The person at the computer said no")
        return {"changes": s.undo(nums)}
    raise OSError("That isn't something I can do here")


def _quietly(fn: object, *args: str) -> None:
    """Run something whose failure should only be written down.

    Args:
        fn (object): The function.
        *args (str): Its arguments.
    """
    try:
        fn(*args)                                                   # type: ignore[operator]
    except Exception as exc:
        log(f"{getattr(fn, '__name__', 'it')} failed: {exc}")


def log(text: str) -> None:
    """Write a line to the log.

    Args:
        text (str): The line.
    """
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}"
    if sys.stdout is not None:
        print(line, flush=True)
    try:
        f = HOME / "companion.log"
        if f.exists() and f.stat().st_size > 500000:
            f.replace(HOME / "companion.old.log")
        with f.open("a", encoding="utf-8") as h:
            h.write(line + "\n")
    except OSError:
        pass


def report(hub: "Hub", c: dict) -> dict:
    """Tell Hestia how this computer is.

    Args:
        hub (Hub): Where to.
        c (dict): The settings to use when the saved ones can't be read.

    Returns:
        dict: The settings used.
    """
    now = load() or c
    data = facts(now)
    now = load() or now                                   # gathering takes seconds; "allow" may have run meanwhile
    hub.json("/api/device/report", {**data, "actions": sorted(now.get("allowed", ALLOWED))})
    return now


def work(stop: "threading.Event | None" = None) -> int:
    """Stay connected: report, list files and carry out errands until stopped.

    Args:
        stop (threading.Event | None): Ends it. Optional.

    Returns:
        int: The exit status.
    """
    c = load()
    if not c.get("key"):
        print("Join first: python hestia_companion.py join http://HUB:5000 CODE")
        return 1
    stop = stop or threading.Event()
    hub = Hub(c["hub"], c["key"])
    state = {"bad": 0}
    log(f"Connecting to {hub.address}")

    def tell() -> None:
        """Report every five minutes and list the files every half hour."""
        listed = -1e9
        while not stop.is_set():
            try:
                now = report(hub, c)
                if now.get("folders") and time.monotonic() - listed > 1800:
                    send_list(hub, now)
                    listed = time.monotonic()
            except Refused:
                pass
            except Exception as exc:
                log(f"Reporting failed: {exc}")
            stop.wait(300)

    def one(e: dict) -> None:
        """Carry out one errand and say how it went.

        Args:
            e (dict): The errand.
        """
        try:
            ok, result = True, do(hub, load() or c, str(e["action"]), e.get("args") or {})
        except Exception as exc:
            ok, result = False, {"text": str(exc) or type(exc).__name__}
        if e["action"] != "hands" or not ok:
            log(f"{e['action']}: {'done' if ok else result['text']}")
        try:
            hub.json(f"/api/device/errands/{int(e['id'])}", {"ok": ok, "result": result})
        except Exception as exc:
            log(f"The answer couldn't be sent: {exc}")

    def share() -> None:
        """Keep the clipboard the same on the computers that allow it. Passwords and long texts stay here.
        """
        last = None
        while not stop.is_set():
            now = load() or c
            if "clipboard_sync" not in now.get("allowed", ALLOWED):
                last = None
                stop.wait(30)
                continue
            try:
                text = clipboard()
                if last is not None and text != last and private(text):
                    last = text                                    # remembered so that it isn't looked at again, but not sent
                got = hub.json("/api/device/clip", {"text": text if last is not None and text != last else None})
                last = text
                if isinstance(got, dict) and got.get("text") and got["text"] != text:
                    clipboard(got["text"])
                    last = got["text"]
            except (OSError, ValueError, Refused):
                pass
            stop.wait(2.5)

    threading.Thread(target=tell, daemon=True).start()
    threading.Thread(target=share, daemon=True).start()
    while not stop.is_set():
        try:
            for e in hub.json("/api/device/errands?wait=25", timeout=45):                           # type: ignore[union-attr]
                threading.Thread(target=one, args=(e,), daemon=True).start()
            if state["bad"]:
                log("Connected again")
            state["bad"] = 0
        except Refused as exc:
            log(str(exc))
            stop.wait(600)
        except Exception as exc:
            state["bad"] += 1
            if state["bad"] in (1, 10, 100):
                log(f"Hestia can't be reached ({exc}); trying again")
            stop.wait(min(60, 2 ** min(6, state["bad"])))
    return 0


# -- starting by itself --------------------------------------------------------------------------------------------------
def startup_file() -> Path:
    """The file that makes the system start the companion.

    Returns:
        Path: Where it is.
    """
    if WINDOWS:
        return Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs/Startup/Hestia companion.vbs"
    if TERMUX:
        return Path.home() / ".termux/boot/hestia-companion"
    if MAC:
        return Path.home() / "Library/LaunchAgents/local.hestia.companion.plist"
    return Path.home() / ".config/systemd/user/hestia-companion.service"


def startup_text(python: str, me: str) -> str:
    """What that file holds.

    Args:
        python (str): The Python program.
        me (str): This file.

    Returns:
        str: What that file holds.
    """
    from xml.sax.saxutils import escape
    if WINDOWS:
        w = Path(python).with_name("pythonw.exe")
        return f'CreateObject("WScript.Shell").Run """{w if w.exists() else python}"" ""{me}"" run", 0, False\r\n'
    if TERMUX:
        return f'#!/data/data/com.termux/files/usr/bin/sh\ntermux-wake-lock\nexec "{python}" "{me}" run\n'
    if MAC:
        return ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n<plist version="1.0"><dict>'
                f"<key>Label</key><string>local.hestia.companion</string><key>ProgramArguments</key><array><string>{escape(python)}</string><string>{escape(me)}</string><string>run</string></array>"
                "<key>RunAtLoad</key><true/><key>KeepAlive</key><true/></dict></plist>\n")
    return f'[Unit]\nDescription=Hestia companion\nAfter=network-online.target\n\n[Service]\nExecStart="{python}" "{me}" run\nRestart=always\nRestartSec=10\n\n[Install]\nWantedBy=default.target\n'


def install() -> str:
    """Start with the system from now on, and start now.

    Returns:
        str: What to tell you.
    """
    HOME.mkdir(parents=True, exist_ok=True)
    me = HOME / "hestia_companion.py"
    if Path(__file__).resolve() != me.resolve():
        shutil.copyfile(__file__, me)
    f = startup_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(startup_text(sys.executable, str(me)), encoding="utf-16" if WINDOWS else "utf-8")
    if WINDOWS:
        subprocess.Popen(["wscript.exe", str(f)])
    elif TERMUX:
        f.chmod(0o700)
        subprocess.Popen(["sh", str(f)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        return "Installed and running. It also starts after a reboot if the Termux:Boot app is installed."
    elif MAC:
        subprocess.run(["launchctl", "unload", str(f)], capture_output=True)
        run("launchctl", "load", str(f))
    else:
        run("systemctl", "--user", "daemon-reload")
        run("systemctl", "--user", "enable", "--now", "hestia-companion")
    return "Installed and running. It starts by itself when you sign in."


def uninstall() -> str:
    """Stop starting with the system.

    Returns:
        str: What to tell you.
    """
    f = startup_file()
    if not WINDOWS and not TERMUX:
        if MAC:
            subprocess.run(["launchctl", "unload", str(f)], capture_output=True)
        elif shutil.which("systemctl"):
            subprocess.run(["systemctl", "--user", "disable", "--now", "hestia-companion"], capture_output=True)
    f.unlink(missing_ok=True)
    return "It no longer starts by itself." + (" It keeps running until you sign out." if WINDOWS or TERMUX else "")


def join(address: str, code: str, name: str = "", folders: "list[str] | None" = None) -> dict:
    """Connect with a code.

    Args:
        address (str): The hub.
        code (str): The pairing code that Hestia shows.
        name (str): What to call this computer. Defaults to its own name.
        folders (list[str] | None): Shared folders. Optional.

    Returns:
        dict: The settings.
    """
    if not address.startswith(("http://", "https://")):
        address = "http://" + address
    hub = Hub(address)
    r = hub.json("/api/devices/join", {"code": code, "name": name or socket.gethostname().split(".")[0], "kind": kind(), "platform": "Android" if TERMUX else platform.system()})
    if not r.get("key"):                                            # type: ignore[union-attr]
        raise OSError("That code is for a browser. Choose \"Computer that Hestia can control and search\" on the Devices page.")
    old = load()
    c = {"hub": hub.address, "key": r["key"], "name": r["name"], "allowed": old.get("allowed") or list(ALLOWED), "folders": folders if folders is not None else old.get("folders") or []}            # type: ignore[index]
    save(c)
    hub.key = r["key"]                                              # type: ignore[index]
    hub.json("/api/device/report", facts(c))
    return c


def main(argv: "list[str] | None" = None) -> int:
    """The command line.

    Args:
        argv (list[str] | None): Arguments. Optional.

    Returns:
        int: The exit status.
    """
    ap = argparse.ArgumentParser(description="Connects this computer to Hestia.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("join", help="connect with a code from the Devices page")
    j.add_argument("address")
    j.add_argument("code")
    j.add_argument("--name", default="")
    j.add_argument("--folders", nargs="*", help="folders Hestia may search")
    for n in ("run", "status", "install", "uninstall", "leave"):
        sub.add_parser(n)
    sub.add_parser("folders", help="set the shared folders; none given shares nothing").add_argument("paths", nargs="*")
    for n in ("allow", "deny"):
        sub.add_parser(n).add_argument("what", choices=ALLOWED + OFF)
    a = ap.parse_args(argv)
    c = load()
    try:
        if a.cmd == "join":
            folders = a.folders
            if folders is None and sys.stdin is not None and sys.stdin.isatty():
                usual = [str(p) for p in (Path.home() / n for n in ("Documents", "Desktop", "Downloads")) if p.is_dir()]
                said = input(f"Which folders may Hestia search and fetch files from?\nEnter for {', '.join(usual) or 'none'}; \"none\"; or your own, separated by ;\n> ").strip()
                folders = usual if not said else [] if said.lower() == "none" else [x.strip() for x in said.split(";") if x.strip()]
            c = join(a.address, a.code, a.name, folders)
            print(f"Connected as {c['name']}." + ("" if c["hub"].startswith("https") else "\nThis address isn't encrypted, so use it only on a network you trust.") + "\nNow run: python hestia_companion.py install")
        elif a.cmd == "run":
            return work()
        elif a.cmd == "install":
            if not c.get("key"):
                raise OSError("Join first: python hestia_companion.py join http://HUB:5000 CODE")
            print(install())
        elif a.cmd == "uninstall":
            print(uninstall())
        elif a.cmd == "leave":
            if c.get("key"):
                try:
                    Hub(c["hub"], c["key"]).json("/api/device/leave", {})
                except (OSError, Refused):
                    print("Hestia couldn't be told. Remove this computer on its Devices page too.")
            CONFIG.unlink(missing_ok=True)
            uninstall()
            print("Disconnected.")
        elif not c.get("key"):
            raise OSError("This computer isn't connected yet.")
        elif a.cmd == "folders":
            bad = [p for p in a.paths if not Path(p).expanduser().is_dir()]
            if bad:
                raise OSError("No such folder: " + ", ".join(bad))
            c["folders"] = [str(Path(p).expanduser().resolve()) for p in a.paths]
            save(c)
            print(f"Shared: {', '.join(c['folders']) or 'nothing'}. {send_list(Hub(c['hub'], c['key']), c)} files listed.")
        elif a.cmd in ("allow", "deny"):
            if a.cmd == "allow" and a.what == "security":
                print(get_shield(Hub(c["hub"], c["key"])))
            if a.cmd == "allow" and a.what == "hands":
                print(get_hands(Hub(c["hub"], c["key"])))
            c["allowed"] = sorted((set(c.get("allowed", ALLOWED)) | {a.what}) if a.cmd == "allow" else set(c.get("allowed", ALLOWED)) - {a.what})
            save(c)
            Hub(c["hub"], c["key"]).json("/api/device/report", facts(c))
            print(f"{a.what} is {'allowed' if a.cmd == 'allow' else 'off'}.")
        else:
            Hub(c["hub"], c["key"]).json("/api/device/report", facts(c))
            print(f"Connected to {c['hub']} as {c['name']}.\nShared folders: {', '.join(c.get('folders', [])) or 'none'}\nAllowed: {', '.join(c.get('allowed', ALLOWED))}")
        return 0
    except (OSError, Refused) as exc:
        print(getattr(exc, "reason", None) or exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
