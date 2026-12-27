#!/usr/bin/env python3
"""
scripts/always_on.py

Makes Hestia start by itself and come back after a crash, on Windows, macOS and Linux (a Raspberry Pi too).

    python scripts/always_on.py install      start with the computer from now on, and start now
    python scripts/always_on.py install --voice    the same, and keep listening for "Hey Hestia" here
    python scripts/always_on.py status       is it running, and can your devices reach it
    python scripts/always_on.py uninstall
    python scripts/always_on.py show         print what would be installed, change nothing

It runs ``python main.py --headless --quiet``: everything except the terminal and the wake word. Nothing needs administrator
rights. On Windows it starts when you sign in.
"""
from __future__ import annotations

import argparse
import getpass
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
NAME = "Hestia"
LABEL = "local.hestia.hub"
VOICE = False


def command() -> list[str]:
    """What is started: everything without a terminal, or with the wake word when you asked for ``--voice``.

    Returns:
        list[str]: Python without a console window on Windows, and its arguments.
    """
    python = Path(sys.executable)
    if os.name == "nt" and python.with_name("pythonw.exe").exists():
        python = python.with_name("pythonw.exe")
    return [str(python), str(ROOT / "main.py"), "--voice" if VOICE else "--headless", "--quiet"]


def task_xml(cmd: list[str], user: str) -> str:
    """The Windows task: at sign-in, no time limit, also on battery, again a minute after a crash.

    Args:
        cmd (list[str]): The command.
        user (str): Whose sign-in starts it.

    Returns:
        str: The XML that ``schtasks`` reads.
    """
    args = " ".join(f'"{a}"' if " " in a or "\\" in a else a for a in cmd[1:])
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Triggers><LogonTrigger><Enabled>true</Enabled><UserId>{escape(user)}</UserId></LogonTrigger></Triggers>
  <Principals><Principal id="Author"><UserId>{escape(user)}</UserId><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <StartWhenAvailable>true</StartWhenAvailable>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <RestartOnFailure><Interval>PT1M</Interval><Count>999</Count></RestartOnFailure>
  </Settings>
  <Actions Context="Author"><Exec><Command>{escape(cmd[0])}</Command><Arguments>{escape(args)}</Arguments><WorkingDirectory>{escape(str(ROOT))}</WorkingDirectory></Exec></Actions>
</Task>
"""


def plist(cmd: list[str]) -> str:
    """The macOS launch agent.

    Args:
        cmd (list[str]): The command.

    Returns:
        str: The property list.
    """
    args = "".join(f"<string>{escape(a)}</string>" for a in cmd)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
            f'<plist version="1.0"><dict><key>Label</key><string>{LABEL}</string><key>ProgramArguments</key><array>{args}</array><key>WorkingDirectory</key><string>{escape(str(ROOT))}</string>'
            "<key>RunAtLoad</key><true/><key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict><key>ThrottleInterval</key><integer>15</integer></dict></plist>\n")


def unit(cmd: list[str]) -> str:
    """The Linux service.

    Args:
        cmd (list[str]): The command.

    Returns:
        str: The unit file.
    """
    line = " ".join(f'"{a}"' for a in cmd).replace("%", "%%")
    where = str(ROOT).replace("%", "%%")
    return f"[Unit]\nDescription=Hestia\nAfter=network-online.target ollama.service\nStartLimitIntervalSec=0\n\n[Service]\nWorkingDirectory={where}\nExecStart={line}\nRestart=on-failure\nRestartSec=15\nTimeoutStopSec=40\n\n[Install]\nWantedBy=default.target\n"


def target() -> tuple[str, Path, str]:
    """What this system needs.

    Returns:
        tuple[str, Path, str]: The kind (``task``, ``launchd`` or ``systemd``), the file and its text.
    """
    cmd = command()
    if os.name == "nt":
        user = f"{os.environ.get('USERDOMAIN', '')}\\{getpass.getuser()}".lstrip("\\")
        return "task", Path(tempfile.gettempdir()) / "hestia-task.xml", task_xml(cmd, user)
    if sys.platform == "darwin":
        return "launchd", Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist", plist(cmd)
    return "systemd", Path.home() / ".config/systemd/user/hestia.service", unit(cmd)


def call(*cmd: str) -> tuple[bool, str]:
    """Run a system command.

    Args:
        *cmd (str): The command.

    Returns:
        tuple[bool, str]: Whether it worked and what it said.
    """
    if shutil.which(cmd[0]) is None:
        return False, f"{cmd[0]} isn't available here"
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def startup_folder() -> Path:
    """The Windows folder whose contents start at sign-in, for computers that don't allow tasks.

    Returns:
        Path: The file in it.
    """
    return Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs/Startup/Hestia.vbs"


def install() -> str:
    """Install and start.

    Returns:
        str: What to tell you.

    Raises:
        RuntimeError: When the system refuses.
    """
    kind, file, text = target()
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-16" if kind == "task" else "utf-8")
    if kind == "task":
        ok, said = call("schtasks", "/Create", "/TN", NAME, "/XML", str(file), "/F")
        file.unlink(missing_ok=True)
        if ok:
            call("schtasks", "/Run", "/TN", NAME)
            return "Installed. Hestia starts when you sign in, and again after a crash."
        python, script = command()[:2]
        startup_folder().write_text(f'Set s=CreateObject("WScript.Shell")\ns.CurrentDirectory="{ROOT}"\ns.Run """{python}"" ""{script}"" {command()[2]} --quiet", 0, False\n', encoding="utf-16")
        subprocess.Popen(["wscript.exe", str(startup_folder())])
        return f"Windows refused a scheduled task ({said[:120]}), so I used the Startup folder. Hestia starts when you sign in, but not again after a crash."
    if kind == "launchd":
        call("launchctl", "unload", str(file))
        ok, said = call("launchctl", "load", "-w", str(file))
    else:
        call("systemctl", "--user", "daemon-reload")
        ok, said = call("systemctl", "--user", "enable", "--now", "hestia.service")
        if ok:
            lingers, _ = call("loginctl", "enable-linger", getpass.getuser())
            return "Installed. Hestia starts with the computer, and again after a crash." if lingers else "Installed. Hestia starts when you sign in. For a start without signing in, run: sudo loginctl enable-linger " + getpass.getuser()
    if not ok:
        raise RuntimeError(f"The system refused: {said[:300]}")
    return "Installed. Hestia starts when you sign in, and again after a crash."


def uninstall() -> str:
    """Remove it again.

    Returns:
        str: What to tell you.
    """
    kind, file, _ = target()
    if kind == "task":
        call("schtasks", "/End", "/TN", NAME)
        call("schtasks", "/Delete", "/TN", NAME, "/F")
        startup_folder().unlink(missing_ok=True)
    elif kind == "launchd":
        call("launchctl", "unload", "-w", str(file))
        file.unlink(missing_ok=True)
    else:
        call("systemctl", "--user", "disable", "--now", "hestia.service")
        file.unlink(missing_ok=True)
        call("systemctl", "--user", "daemon-reload")
    return "Removed. Hestia no longer starts by itself."


def status() -> str:
    """Whether Hestia answers, and whether other devices can reach it.

    Returns:
        str: The answer.
    """
    import yaml
    try:
        cfg = yaml.safe_load((ROOT / "config/laptop_config.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        cfg = {}
    web, dev = cfg.get("webui") or {}, cfg.get("devices") or {}
    host, port = str(web.get("host") or "127.0.0.1"), int(web.get("port") or 5000)
    at = "127.0.0.1" if host in ("0.0.0.0", "localhost", "::") else host
    try:
        with urllib.request.urlopen(f"http://{at}:{port}/api/auth/status", timeout=5) as r:
            up = r.status == 200
    except OSError:
        up = False
    lines = ["Hestia is running." if up else "Hestia isn't answering. The log is in logs/."]
    if dev.get("address"):
        lines.append(f"Your devices use {dev['address']}.")
    elif host in ("127.0.0.1", "localhost"):
        lines.append("Only this computer can open it. See \"Every device\" in docs/OPERATIONS.md.")
    else:
        lines.append(f"Devices in your home network can open port {port} on this computer.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """The command line.

    Args:
        argv (list[str] | None): Arguments. Optional.

    Returns:
        int: The exit status.
    """
    p = argparse.ArgumentParser(description="Keeps Hestia running around the clock.")
    p.add_argument("what", choices=["install", "uninstall", "status", "show"])
    p.add_argument("--voice", action="store_true", help="also listen for \"Hey Hestia\" on this computer's microphone")
    a = p.parse_args(argv)
    global VOICE
    VOICE = a.voice
    if a.what == "show":
        kind, file, text = target()
        print(f"{kind}: {file}\n\n{text}")
        return 0
    try:
        print({"install": install, "uninstall": uninstall, "status": status}[a.what]())
        return 0
    except (RuntimeError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
