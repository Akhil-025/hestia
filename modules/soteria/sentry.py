"""
modules/soteria/sentry.py

The guards that never sleep. None of them needs administrator rights, and none sends anything anywhere:

* false doors: ports that nobody has a reason to knock on. Whoever does is looking for a way in.
* false papers: documents that nobody has a reason to change. Ransomware changes them first or last.
* the seal: sensitive places of the system (accounts, certificates, proxy, hosts file, name servers), compared with before.
* the camera and the microphone: which program uses them, and since when.
* the way out: which programs talk to which addresses, and remote control programs that scammers like.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import socket
import sys
import threading
import time
from collections import deque
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from core import shield

logger = logging.getLogger(__name__)
#: The false doors: telnet, FTP, databases, screen sharing, Android debugging, old Windows control.
DOORS = {21: "file transfer", 23: "telnet", 2323: "telnet of cameras", 1433: "a database", 3306: "a database", 5555: "Android debugging", 5900: "screen sharing", 6379: "a database", 8291: "router control", 9200: "a search server"}
#: Programs that let somebody else use this computer. Good in good hands; the first thing a "support call" asks for.
REMOTE = re.compile(r"^(?:anydesk|teamviewer|tv_w32|rustdesk|ultraviewer\w*|ammyy\w*|aa_v3|supremo\w*|screenconnect\S*|connectwise\S*|logmein\w*|lmi_rescue\w*|gotoassist\w*|splashtop\w*|srserver|remoting_host|quickassist|zohoassist\w*|zaservice|dwagent\w*|getscreen\w*|alpemix\w*|netsupport\w*|client32|winvnc\w*|tvnserver|vncserver\w*)(?:\.exe)?$", re.I)
_CALM = re.compile(r"^(?:system|registry|memcompression|msmpeng|mssense|nissrv|svchost|searchindexer|searchhost|tiworker|trustedinstaller|onedrive|googledrivefs|dropbox|explorer|ollama|ollama_llama_server|steam|steamservice|epicgameslauncher|systemd\S*|dbus\S*|journald|rsyslogd|chrome|msedge|firefox|brave|code|robocopy|7zfm|7zg|7z|winrar|ffmpeg)(?:\.exe)?$", re.I)
_NAMES = ("! accounts overview.docx", "! passwords old.xlsx", "zz family photos.zip", "zz tax papers.pdf")

_SEAL = r"""
$ErrorActionPreference = 'SilentlyContinue'; $ProgressPreference = 'SilentlyContinue'
$g = Get-LocalGroup | Where-Object { "$($_.SID)" -eq 'S-1-5-32-544' } | Select-Object -First 1
$i = Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings'
$Out = [ordered]@{
  admins = @(Get-LocalGroupMember -Group $g.Name | ForEach-Object { "$($_.Name)" } | Sort-Object)
  users = @(Get-LocalUser | Where-Object { $_.Enabled } | ForEach-Object { "$($_.Name)" } | Sort-Object)
  roots = @(Get-ChildItem Cert:\LocalMachine\Root, Cert:\CurrentUser\Root | ForEach-Object { "$($_.Thumbprint)|$($_.GetNameInfo('SimpleName', $false))|$($_.Issuer -eq $_.Subject)" } | Sort-Object -Unique)
  proxy = @(@($(if ($i.ProxyEnable) { "$($i.ProxyServer)" }), "$($i.AutoConfigURL)") | Where-Object { $_ })
  dns = @(Get-DnsClientServerAddress -AddressFamily IPv4 | ForEach-Object { $_.ServerAddresses } | Where-Object { $_ } | Sort-Object -Unique)
}
$J = ConvertTo-Json -InputObject $Out -Depth 4 -Compress
"""
_EYES = r"""
$ErrorActionPreference = 'SilentlyContinue'; $ProgressPreference = 'SilentlyContinue'
$Rows = New-Object System.Collections.ArrayList
foreach ($hive in 'HKCU:', 'HKLM:') { foreach ($what in 'webcam', 'microphone') {
  $root = "$hive\Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\$what"
  foreach ($k in @(Get-ChildItem $root) + @(Get-ChildItem "$root\NonPackaged")) {
    $p = Get-ItemProperty $k.PSPath; if ($null -eq $p.LastUsedTimeStart) { continue }
    $a = 0; $b = 0; if ($p.LastUsedTimeStart -gt 0) { $a = [DateTimeOffset]::FromFileTime($p.LastUsedTimeStart).ToUnixTimeSeconds() }; if ($p.LastUsedTimeStop -gt 0) { $b = [DateTimeOffset]::FromFileTime($p.LastUsedTimeStop).ToUnixTimeSeconds() }
    [void]$Rows.Add([ordered]@{ what = $what; app = ($k.PSChildName -replace '#', '\'); start = $a; stop = $b; allowed = "$($p.Value)" })
  }
} }
$J = ConvertTo-Json -InputObject ([ordered]@{ rows = @($Rows) }) -Depth 4 -Compress
"""


class Doors:
    """Ports that nothing lives behind. A visitor gets no word, only a note."""

    def __init__(self, tell: Callable[[str, int, int], None], clock: Callable[[], float] = time.time) -> None:
        """Set up; nothing listens yet.

        Args:
            tell (Callable[[str, int, int], None]): Hears of a visitor: address, port, and how many of the doors it tried lately.
            clock (Callable[[], float]): The time; for tests. Defaults to ``time.time``.
        """
        self._tell, self._clock, self._stop = tell, clock, threading.Event()
        self._socks: list[socket.socket] = []
        self._seen: dict[str, deque] = {}
        self._told: dict[str, tuple[float, int]] = {}
        self.where: list[tuple[str, int]] = []

    def open(self, addresses: Iterable[str], ports: Iterable[int] = tuple(DOORS)) -> list[int]:
        """Open them.

        Args:
            addresses (Iterable[str]): This computer's own addresses at home.
            ports (Iterable[int]): The ports; those in use are left alone. Defaults to ``DOORS``.

        Returns:
            list[int]: Those that are open.
        """
        self.close()
        self._stop = threading.Event()
        for a in dict.fromkeys(addresses):
            for p in ports:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                        s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                    s.bind((a, p))
                    s.listen(8)
                    s.settimeout(1.0)
                except OSError:
                    s.close()
                    continue
                self._socks.append(s)
                self.where.append((a, s.getsockname()[1]))
                threading.Thread(target=self._wait, args=(s, a, s.getsockname()[1], self._stop), daemon=True, name="soteria-door").start()
        return sorted({p for _, p in self.where})

    def _wait(self, s: socket.socket, own: str, port: int, stop: threading.Event) -> None:
        """Wait behind one door.

        Args:
            s (socket.socket): It.
            own (str): This computer's address there.
            port (int): Its port.
            stop (threading.Event): Set when it closes.
        """
        while not stop.is_set():
            try:
                c, who = s.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            c.close()
            if who[0] != own:                                    # Soteria's own look at the network comes by here too
                self.visit(who[0], port)

    def visit(self, address: str, port: int) -> None:
        """Note a visitor, and speak up once an hour, or again when it tries many doors.

        Args:
            address (str): Who.
            port (int): Which door.
        """
        now = self._clock()
        rows = self._seen.setdefault(address, deque(maxlen=200))
        rows.append((now, port))
        many = len({p for t, p in rows if now - t < 300})
        at, before = self._told.get(address, (-1e9, 0))
        if now - at > 3600 or many >= 3 > before:
            self._told[address] = (now, many)
            self._tell(address, port, many)

    def close(self) -> None:
        """Close them all."""
        self._stop.set()
        for s in self._socks:
            s.close()
        self._socks, self.where = [], []


def _locked(f: Callable) -> Callable:
    """Run a method of the papers while holding their lock."""
    @wraps(f)
    def held(self: Any, *a: Any) -> Any:
        """Hold the lock, then run it."""
        with self.lock:
            return f(self, *a)
    return held


class Papers:
    """Documents that nobody needs. When one changes, something is changing files that isn't you."""

    def __init__(self, record: Any) -> None:
        """Open the record of them.

        Args:
            record (Any): A JSON file.
        """
        self._file = Path(record)
        #: Held while the papers or their record change: the night watch and your own requests run at once.
        self.lock = threading.RLock()

    def rows(self) -> dict[str, list]:
        """Where they lie.

        Say, for example: "show security changes" or "watch me@example.com for leaks".

        Returns:
            dict[str, list]: Path to size, time and fingerprint.
        """
        try:
            return dict(json.loads(self._file.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return {}

    @_locked
    def lay(self, folders: Iterable[Path]) -> list[str]:
        """Lay them out. A file of yours with the same name is never touched.

        Args:
            folders (Iterable[Path]): Where.

        Returns:
            list[str]: Their paths.
        """
        have = self.rows()
        for f in folders:
            for name in _NAMES:
                p = f / name
                if str(p) in have or p.exists() or not f.is_dir():
                    continue
                body = b"PK\x03\x04" + b"This file guards your documents for Hestia. Please leave it alone; \"stand down the guards\" removes it.\r\n" * 40 + secrets.token_bytes(4096)
                try:
                    p.write_bytes(body)
                    if sys.platform == "win32":
                        import ctypes
                        ctypes.windll.kernel32.SetFileAttributesW(str(p), 2)                      # hidden from you, not from ransomware
                    s = p.stat()
                except OSError:
                    continue
                have[str(p)] = [s.st_size, s.st_mtime_ns, hashlib.sha256(body).hexdigest()]
        self._keep(have)
        return list(have)

    def _keep(self, rows: dict) -> None:
        """Write the record.

        Args:
            rows (dict): It.
        """
        self._file.parent.mkdir(parents=True, exist_ok=True)
        self._file.write_text(json.dumps(rows, indent=1), encoding="utf-8")

    @_locked
    def look(self) -> list[tuple[str, str]]:
        """Which of them changed. Looking costs almost nothing: the content is only read when size or time differ.

        Returns:
            list[tuple[str, str]]: Path and "changed" or "gone".
        """
        rows, out, new = self.rows(), [], False
        for p, (size, at, mark) in list(rows.items()):
            try:
                s = os.stat(p)
                if (s.st_size, s.st_mtime_ns) == (size, at):
                    continue
                if s.st_size == size and hashlib.sha256(Path(p).read_bytes()).hexdigest() == mark:
                    rows[p], new = [size, s.st_mtime_ns, mark], True                               # a copy program touched it
                    continue
                out.append((p, "changed"))
            except FileNotFoundError:
                out.append((p, "gone" if Path(p).parent.is_dir() else ""))
            except OSError:
                out.append((p, "changed"))
        if new:
            self._keep(rows)
        return [x for x in out if x[1]]

    @_locked
    def forget(self, paths: Iterable[str]) -> None:
        """Leave some out of the record, after their alarm.

        Args:
            paths (Iterable[str]): They.
        """
        gone = set(paths)
        self._keep({p: v for p, v in self.rows().items() if p not in gone})

    @_locked
    def remove(self) -> int:
        """Take them away. One that was changed stays, for it may be evidence.

        Returns:
            int: How many are gone.
        """
        n, bad = 0, {p for p, _ in self.look()}
        for p in self.rows():
            if p not in bad:
                try:
                    os.unlink(p)
                    n += 1
                except OSError:
                    logger.info("A guard paper couldn't be removed: %s", p)
        self._keep({})
        return n


class Writers:
    """Which programs write much, so that one that encrypts files can be found."""

    def __init__(self) -> None:
        """Begin with nothing."""
        self._last: dict[int, tuple[float, int, float]] = {}
        self.fast: dict[int, float] = {}

    def look(self) -> None:
        """Take the numbers; call it every few seconds."""
        import psutil
        now, new = time.monotonic(), {}
        self.fast = {}
        for p in psutil.process_iter(["pid", "create_time"]):
            try:
                io = p.io_counters()
                w = getattr(io, "write_chars", io.write_bytes)               # on Linux the disk's own number comes late
            except (psutil.Error, OSError, AttributeError):
                continue
            new[p.pid] = (now, w, p.info["create_time"])
            old = self._last.get(p.pid)
            if old and old[2] == p.info["create_time"] and now > old[0]:
                self.fast[p.pid] = (w - old[1]) / (now - old[0])
        self._last = new

    def suspects(self, least: float = 1_000_000) -> list[dict]:
        """Programs that write more than a megabyte a second and aren't known to do so.

        Args:
            least (float): Bytes a second. Defaults to a megabyte.

        Returns:
            list[dict]: ``pid``, ``name``, ``path``, ``rate`` and ``made``, the busiest first.
        """
        import psutil
        out, family = [], {os.getpid(), os.getppid()}
        for pid, rate in sorted(self.fast.items(), key=lambda x: -x[1]):
            if rate < least or pid in family:
                continue
            try:
                p = psutil.Process(pid)
                name, path = p.name(), p.exe()
                if _CALM.match(name) or os.getpid() in {q.pid for q in p.parents()}:
                    continue
                out.append({"pid": pid, "name": name, "path": path, "rate": rate, "made": p.create_time()})
            except (psutil.Error, OSError):
                continue
        return out[:3]


def freeze(row: dict) -> bool:
    """Stop a program where it stands. It loses nothing and can go on later.

    Args:
        row (dict): From ``Writers.suspects``.

    Returns:
        bool: Whether it stands still.
    """
    import psutil
    try:
        p = psutil.Process(row["pid"])
        if p.create_time() != row["made"]:
            return False                                         # the number belongs to another program by now
        p.suspend()
        return True
    except (psutil.Error, OSError):
        return False


def thaw(row: dict, end: bool = False) -> bool:
    """Let a program go on, or end it.

    Args:
        row (dict): As for ``freeze``.
        end (bool): Whether to end it. Defaults to ``False``.

    Returns:
        bool: Whether that worked.
    """
    import psutil
    try:
        p = psutil.Process(row["pid"])
        if p.create_time() != row["made"]:
            return False
        p.kill() if end else p.resume()
        return True
    except (psutil.Error, OSError):
        return False


def seal(run: Optional[Callable[[str], dict]] = None, system: str = "") -> dict[str, list[str]]:
    """The sensitive places of the system as they are now.

    Args:
        run (Optional[Callable[[str], dict]]): Runs PowerShell; for tests. Optional.
        system (str): ``windows`` or another; found out when empty. Defaults to ``''``.

    Returns:
        dict[str, list[str]]: ``admins``, ``users``, ``roots``, ``proxy``, ``dns`` and ``hosts``.
    """
    win = (system or ("windows" if sys.platform == "win32" else "")) == "windows"
    if win:
        got = (run or shield.run_windows)(_SEAL)
        out = {k: [str(x) for x in (v if isinstance(v, list) else [v] if v else [])] for k, v in got.items()}
        hosts = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/drivers/etc/hosts"
    else:
        out, hosts = {"admins": [], "users": [], "roots": [], "proxy": [v for k, v in os.environ.items() if k.lower() in ("http_proxy", "https_proxy") and v], "dns": []}, Path("/etc/hosts")
        try:
            out["admins"] = sorted({u for line in Path("/etc/group").read_text(encoding="utf-8").splitlines() for g, _, _, us in [(line.split(":") + [""] * 4)[:4]] if g in ("sudo", "wheel", "admin") for u in us.split(",") if u})
            out["users"] = sorted(x.split(":")[0] for x in Path("/etc/passwd").read_text(encoding="utf-8").splitlines() if x.split(":")[2:3] and (x.split(":")[2] == "0" or 1000 <= int(x.split(":")[2]) < 60000))
            out["roots"] = sorted(f.name for d in ("/usr/local/share/ca-certificates", "/etc/pki/ca-trust/source/anchors") for f in Path(d).glob("*"))
            out["dns"] = sorted(re.findall(r"^\s*nameserver\s+(\S+)", Path("/etc/resolv.conf").read_text(encoding="utf-8"), re.M))
        except (OSError, ValueError):
            logger.debug("Part of the seal can't be read.", exc_info=True)
    try:
        out["hosts"] = sorted({" ".join(x.split("#")[0].split()) for x in hosts.read_text(encoding="utf-8", errors="replace").splitlines()} - {""})
    except OSError:
        out["hosts"] = []
    return out


_SAY = {"admins": ("may change everything on this computer now", True), "users": ("can sign in to this computer now", True), "roots": ("is a new root certificate; whoever has its key can read your encrypted traffic", True),
        "proxy": ("sees all your web traffic now, because it was set as a proxy", True), "dns": ("answers now where your sites are (name server)", False), "hosts": ("was added to the hosts file, which sends sites elsewhere", True)}


def broken(before: dict, now: dict) -> list[tuple[str, bool]]:
    """What was added to the sensitive places.

    Args:
        before (dict): The seal from before.
        now (dict): The seal now.

    Returns:
        list[tuple[str, bool]]: In words, and whether it is urgent.
    """
    out = []
    for k, (words, urgent) in _SAY.items():
        if k not in before:
            continue
        for x in sorted(set(now.get(k) or []) - set(before[k] or [])):
            if k == "roots" and x.count("|") >= 2 and re.search(r"\b(?:microsoft|digicert|globalsign|sectigo|let'?s encrypt|isrg|entrust|verisign|google trust|amazon|godaddy|certum|usertrust|identrust|comodo|baltimore|quovadis|thawte|geotrust|symantec|ssl\.com|starfield|t-telesec|emsign|ncode|cca india)\b", x, re.I):
                continue                                         # Windows fetches these itself when a site needs them
            shown = x.split("|")[1] if k == "roots" and "|" in x else x
            if k == "hosts" and re.match(r"(?:0\.0\.0\.0|127\.0\.0\.1|::1?)\s", x):
                words_, bad = "was added to the hosts file; it blocks that site", bool(re.search(r"microsoft|defender|windowsupdate|avast|kaspersky|bitdefender|norton|mcafee|malwarebytes|virustotal", x, re.I))
                out.append((f"{shown} {words_}", bad))
            else:
                out.append((f"{shown} {words}", urgent))
    return out


def eyes(run: Optional[Callable[[str], dict]] = None, system: str = "") -> list[dict]:
    """Which programs used the camera or the microphone, as Windows keeps it.

    Args:
        run (Optional[Callable[[str], dict]]): Runs PowerShell; for tests. Optional.
        system (str): ``windows`` or another; found out when empty. Defaults to ``''``.

    Returns:
        list[dict]: ``what``, ``app``, ``path``, ``now`` (it uses it right now) and ``at`` (when it last did), the latest first.
    """
    if (system or ("windows" if sys.platform == "win32" else "")) != "windows":
        out = []
        import psutil
        for p in psutil.process_iter(["name", "pid"]):
            try:
                held = [f for f in (os.readlink(x) for x in Path(f"/proc/{p.pid}/fd").glob("*"))]
            except OSError:
                continue
            for what, rx in (("webcam", r"^/dev/video"), ("microphone", r"^/dev/snd/pcm\w*c$")):
                if any(re.match(rx, h) for h in held):
                    out.append({"what": what, "app": p.info["name"], "path": "", "now": True, "at": time.time()})
        return out
    rows = (run or shield.run_windows)(_EYES).get("rows") or []
    out = []
    for r in rows if isinstance(rows, list) else [rows]:
        path = str(r.get("app") or "")
        name = path.rsplit("\\", 1)[-1] if "\\" in path else path.split("_")[0].rsplit(".", 1)[-1]
        start, stop = float(r.get("start") or 0), float(r.get("stop") or 0)
        if start:
            out.append({"what": r["what"], "app": name, "path": path, "now": stop < start, "at": max(start, stop)})
    return sorted(out, key=lambda r: (not r["now"], -r["at"]))


def remote_control() -> list[str]:
    """Programs running now that let somebody else use this computer.

    Returns:
        list[str]: Their names.
    """
    import psutil
    return sorted({p.info["name"] for p in psutil.process_iter(["name"]) if p.info["name"] and REMOTE.match(p.info["name"])})


def talking() -> list[dict]:
    """Which programs hold connections to the internet right now.

    Returns:
        list[dict]: ``program``, ``path``, ``to`` (addresses) and ``ports``, the most talkative first.
    """
    import ipaddress

    import psutil
    out: dict[str, dict] = {}
    try:
        rows = psutil.net_connections("inet")
    except (psutil.Error, OSError):
        return []
    for c in rows:
        if not c.raddr or not c.pid or not ipaddress.ip_address(c.raddr.ip.split("%")[0]).is_global:
            continue
        try:
            p = psutil.Process(c.pid)
            name, path = p.name(), p.exe()
        except (psutil.Error, OSError):
            continue
        r = out.setdefault(path or name, {"program": name, "path": path, "to": set(), "ports": set()})
        r["to"].add(c.raddr.ip)
        r["ports"].add(c.raddr.port)
    return [{**r, "to": sorted(r["to"]), "ports": sorted(r["ports"])} for r in sorted(out.values(), key=lambda r: -len(r["to"]))]
