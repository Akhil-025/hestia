"""
modules/soteria/care.py

Small tools a security suite brings along: virus scans, a clean browser for banking, a sealed room for a file you don't trust,
shredding a file, and programs with an update waiting.
"""
from __future__ import annotations

import base64
import html
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional

from core import shield

_SCAN = r"""
$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'; $Out = @{ error = ''; found = @() }
try {
  $exe = Get-ChildItem "$env:ProgramData\Microsoft\Windows Defender\Platform\*\MpCmdRun.exe" -ErrorAction SilentlyContinue | Sort-Object FullName | Select-Object -Last 1
  if (-not $exe) { $exe = Get-Item "$env:ProgramFiles\Windows Defender\MpCmdRun.exe" }
  $since = Get-Date
  if ($Kind -eq 'path') { & $exe.FullName -Scan -ScanType 3 -File $F | Out-Null } elseif ($Kind -eq 'full') { & $exe.FullName -Scan -ScanType 2 | Out-Null } else { & $exe.FullName -Scan -ScanType 1 | Out-Null }
  $Out.code = $LASTEXITCODE
  $n = @{}; foreach ($t in Get-MpThreat -ErrorAction SilentlyContinue) { $n["$($t.ThreatID)"] = "$($t.ThreatName)" }
  $Out.found = @(Get-MpThreatDetection -ErrorAction SilentlyContinue | Where-Object { $_.LastThreatStatusChangeTime -ge $since -or $_.InitialDetectionTime -ge $since } | ForEach-Object { "$($n["$($_.ThreatID)"]): $(@($_.Resources)[0])" })
} catch { $Out.error = "$($_.Exception.Message)" }
$J = ConvertTo-Json -InputObject $Out -Depth 3 -Compress
"""
_BROWSERS = (("Microsoft Edge", r"Microsoft\Edge\Application\msedge.exe", "microsoft-edge"), ("Google Chrome", r"Google\Chrome\Application\chrome.exe", "google-chrome"), ("Brave", r"BraveSoftware\Brave-Browser\Application\brave.exe", "brave-browser"), ("Chromium", "", "chromium"), ("Firefox", r"Mozilla Firefox\firefox.exe", "firefox"))


def scan(kind: str = "quick", path: str = "", run: Optional[Callable[..., dict]] = None, system: str = "") -> dict:
    """Let the antivirus of this computer look for malware: Defender on Windows, ClamAV elsewhere.

    Args:
        kind (str): "quick", "full" or "path". Defaults to ``'quick'``.
        path (str): What to look at. Defaults to ``''``.
        run (Optional[Callable[..., dict]]): Runs PowerShell; for tests. Optional.
        system (str): ``windows`` or another; found out when empty. Defaults to ``''``.

    Returns:
        dict: ``found``, what it found.

    Raises:
        ValueError: When there is no antivirus or it failed.
    """
    if (system or ("windows" if sys.platform == "win32" else "")) == "windows":
        b = base64.b64encode(path.encode()).decode()
        try:
            got = (run or shield.run_windows)(f"$Kind = '{kind}'; $F = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{b}'))\n{_SCAN}", seconds=6 * 3600)
        except OSError as exc:
            raise ValueError(str(exc)) from exc
        if got.get("error"):
            raise ValueError(f"Defender said: {got['error']}")
        rows = got.get("found") or []
        return {"found": rows if isinstance(rows, list) else [rows], "code": got.get("code")}
    exe = shutil.which("clamdscan") or shutil.which("clamscan")
    if not exe:
        raise ValueError("There is no antivirus here. ClamAV is free: sudo apt install clamav")
    r = subprocess.run([exe, "--infected", "--no-summary", *(["-r"] if exe.endswith("clamscan") else ["--multiscan", "--fdpass"]), path or str(Path.home())], capture_output=True, text=True, errors="replace", timeout=6 * 3600, encoding="utf-8")
    if r.returncode > 1:
        raise ValueError(f"ClamAV said: {(r.stderr or r.stdout).strip()[-200:]}")
    return {"found": [x.removesuffix(" FOUND") for x in r.stdout.splitlines() if x.endswith("FOUND")], "code": r.returncode}


def sticks() -> dict[str, str]:
    """Removable drives that are plugged in.

    Returns:
        dict[str, str]: Where each is mounted, to a mark that tells one stick from another.
    """
    import psutil
    out = {}
    for p in psutil.disk_partitions():
        if "removable" in p.opts or p.mountpoint.startswith(("/media/", "/run/media/", "/Volumes/")):
            try:
                out[p.mountpoint] = f"{p.device}|{psutil.disk_usage(p.mountpoint).total}|{p.fstype}"
            except OSError:
                continue
    return out


def browser() -> tuple[str, str]:
    """A browser that is installed here.

    Returns:
        tuple[str, str]: Its name and program; both empty when there is none.
    """
    for name, path, cmd in _BROWSERS:
        for root in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            p = Path(os.environ.get(root, "")) / path.replace("\\", "/")
            if path and os.environ.get(root) and p.is_file():
                return name, str(p)
        if shutil.which(cmd):
            return name, str(shutil.which(cmd))
    return "", ""


def safe_browser(address: str = "about:blank", start: Optional[Callable[[list[str]], Any]] = None) -> str:
    """Open a browser that knows nothing: no add-ons, no history, no other sites signed in. All it learns is deleted when it closes.

    Args:
        address (str): Where it goes first. Defaults to an empty page.
        start (Optional[Callable[[list[str]], Any]]): Starts a program; for tests. Optional.

    Returns:
        str: The browser's name.

    Raises:
        ValueError: When no browser is installed, or the address isn't one.
    """
    import threading
    name, exe = browser()
    if not exe:
        raise ValueError("I find no browser on this computer")
    if address != "about:blank" and not re.fullmatch(r"https://[\w.-]+(?::\d+)?(?:/[^\s\"'<>|&^]*)?", address):
        raise ValueError("I only open addresses that begin with https:// there")
    room = Path(tempfile.mkdtemp(prefix="hestia_safe_"))
    if name == "Firefox":
        (room / "user.js").write_text('user_pref("dom.security.https_only_mode", true);\nuser_pref("datareporting.policy.dataSubmissionEnabled", false);\nuser_pref("signon.rememberSignons", false);\nuser_pref("browser.aboutwelcome.enabled", false);\n', encoding="utf-8")
        args = [exe, "-no-remote", "-profile", str(room), address]
    else:
        args = [exe, f"--user-data-dir={room}", "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-sync", "--disable-background-networking", "--disable-features=PasswordManagerOnboarding", "--new-window", address]
    p = (start or (lambda a: subprocess.Popen(a, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)))(args)

    def tidy() -> None:
        """Delete everything it learned, once it is closed."""
        try:
            p.wait()
        except (OSError, AttributeError):
            return
        for _ in range(20):
            shutil.rmtree(room, ignore_errors=True)
            if not room.exists():
                return
            time.sleep(3)
    threading.Thread(target=tidy, daemon=True, name="soteria-browser").start()
    return name


def sealed_room(file: Path, start: Optional[Callable[[str], Any]] = None) -> Path:
    """Open a file in Windows Sandbox: a second Windows without network that is gone when you close it. It gets a copy that it can only read.

    Args:
        file (Path): The file.
        start (Optional[Callable[[str], Any]]): Opens the room; for tests. Optional.

    Returns:
        Path: The file that describes the room.

    Raises:
        ValueError: When Windows Sandbox isn't there.
    """
    exe = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "WindowsSandbox.exe"
    if start is None and not exe.is_file():
        raise ValueError("The sealed room is Windows Sandbox, and it isn't switched on. On Windows Pro say \"turn on windows sandbox\" to Tethys. Windows Home doesn't have it; there, look at the file on virustotal.com instead of opening it")
    room = Path(tempfile.mkdtemp(prefix="hestia_room_"))
    (room / "in").mkdir()
    shutil.copy2(file, room / "in" / file.name)
    w = room / "room.wsb"
    w.write_text(f"<Configuration><Networking>Disable</Networking><VGpu>Disable</VGpu><AudioInput>Disable</AudioInput><VideoInput>Disable</VideoInput><PrinterRedirection>Disable</PrinterRedirection><ClipboardRedirection>Disable</ClipboardRedirection><ProtectedClient>Enable</ProtectedClient>"
                 f"<MappedFolders><MappedFolder><HostFolder>{html.escape(str(room / 'in'))}</HostFolder><SandboxFolder>C:\\Suspect</SandboxFolder><ReadOnly>true</ReadOnly></MappedFolder></MappedFolders><LogonCommand><Command>explorer.exe C:\\Suspect</Command></LogonCommand></Configuration>", encoding="utf-8")
    (start or (lambda p: os.startfile(p)))(str(w))                                    # type: ignore[attr-defined]
    return w


def shred(path: Path) -> int:
    """Overwrite a file and delete it.

    Args:
        path (Path): It.

    Returns:
        int: Its size.

    Raises:
        ValueError: When it isn't a file of yours.
    """
    p = path.resolve()
    guarded = [Path(os.environ[k]).resolve() for k in ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData") if os.environ.get(k)] + [Path(x) for x in ("/usr", "/bin", "/sbin", "/lib", "/etc", "/System", "/boot", "/var")] + [Path(__file__).resolve().parents[2]]
    if path.is_symlink() or not p.is_file():
        raise ValueError(f"{path.name} isn't a file that I can shred")
    if any(p.is_relative_to(g) for g in guarded):
        raise ValueError(f"{p.name} belongs to the system, a program or Hestia; I don't shred that")
    size = p.stat().st_size
    try:
        with p.open("r+b", buffering=0) as f:
            for turn in range(2):
                f.seek(0)
                left = size
                while left > 0:
                    n = min(left, 1 << 20)
                    f.write(secrets.token_bytes(n) if turn == 0 else bytes(n))
                    left -= n
                os.fsync(f.fileno())
            f.truncate(0)
        q = p.with_name(secrets.token_hex(8))
        p.rename(q)
        q.unlink()
    except OSError as exc:
        raise ValueError(f"{p.name} is in use or protected, so I couldn't shred it ({exc.strerror or exc})") from exc
    return size


def behind(run: Optional[Callable[[list[str]], str]] = None) -> list[dict]:
    """Programs with an update waiting.

    Args:
        run (Optional[Callable[[list[str]], str]]): Runs a program and gives its output; for tests. Optional.

    Returns:
        list[dict]: ``name``, ``id``, ``have`` and ``new``.

    Raises:
        ValueError: When there is nothing here that knows.
    """
    def out(args: list[str]) -> str:
        """Run a program.

        Say, for example: "show security changes".

        Args:
            args (list[str]): It.

        Returns:
            str: Its output.
        """
        return subprocess.run(args, capture_output=True, timeout=180, stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.decode("utf-8", "replace")
    if run or shutil.which("winget"):
        text = (run or out)(["winget", "upgrade", "--include-unknown", "--accept-source-agreements", "--disable-interactivity"])
        rows, cut = [], None
        for line in text.replace("\r", "\n").splitlines():
            if cut is None:
                if re.search(r"\bId\b", line) and re.search(r"\bAvailable\b", line):
                    line = line[line.find("Name"):] if "Name" in line else line
                    cut = [line.index(h) for h in ("Name", "Id", "Version", "Available")] + [line.find("Source") if "Source" in line else 10 ** 6]
                continue
            if set(line.strip()) <= {"-"} or len(line) < cut[3]:
                continue
            v = [line[a:b].strip() for a, b in zip(cut, cut[1:])]
            if v[1] and " " not in v[1] and v[3]:
                rows.append({"name": v[0], "id": v[1], "have": v[2], "new": v[3]})
        return rows
    if shutil.which("apt"):
        return [{"name": m[1], "id": m[1], "have": m[3], "new": m[2]} for m in re.finditer(r"^([^/\s]+)/\S+ (\S+) \S+ \[upgradable from: ([^\]]+)\]", out(["apt", "list", "--upgradable"]), re.M)]
    raise ValueError("I find neither winget nor apt here, so I can't see which programs are behind")
