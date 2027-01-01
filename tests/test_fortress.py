"""Tests for Soteria's fortress: the bubble on a pretended Windows and a real nftables, the guards, the safe box, leaks, scams and family rules."""
import base64
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import api_hub as hub  # noqa: E402
from core import shield  # noqa: E402
from core.book import Book  # noqa: E402
from core.request_origin import request_from  # noqa: E402
from modules.soteria import bubble, care, dns, identity, net, safebox, sentry  # noqa: E402
from modules.soteria import fortress_skills as words  # noqa: E402
from modules.soteria.bubble import Bubble  # noqa: E402
from modules.soteria.engine import HERE, SoteriaEngine  # noqa: E402
from modules.soteria.safebox import SafeBox  # noqa: E402
from modules.soteria.skills import SKILLS  # noqa: E402
from modules.soteria.vpn import Vpn  # noqa: E402

PWSH = shutil.which("pwsh") or ("/home/claude/pwsh/pwsh" if Path("/home/claude/pwsh/pwsh").exists() else None)
PHRASE = "one two three four five six"

_WALL = r"""
$World = Get-Content -Raw '@STATE@' | ConvertFrom-Json -AsHashtable
function Get-NetFirewallProfile { foreach ($n in $World.fw.Keys) { [pscustomobject]@{ Name = $n; Enabled = $World.fw[$n][0]; DefaultInboundAction = $World.fw[$n][1]; DefaultOutboundAction = $World.fw[$n][2] } } }
function Set-NetFirewallProfile { param($Profile, $Enabled, $DefaultInboundAction, $DefaultOutboundAction) foreach ($p in $Profile) { $World.fw[$p] = @("$Enabled", "$DefaultInboundAction", "$DefaultOutboundAction") } }
function New-NetFirewallRule { param($DisplayName, $Group, $Direction, $Protocol, $LocalPort, $RemotePort, $RemoteAddress, $Program, $Service, $InterfaceAlias, $Action) if ($World.fail -and $DisplayName -match $World.fail) { throw 'no such thing' }; $World.rules += @{ name = $DisplayName; group = $Group; dir = $Direction; proto = "$Protocol"; lport = @($LocalPort); rport = @($RemotePort); addr = @($RemoteAddress); prog = "$Program"; svc = "$Service"; nic = "$InterfaceAlias"; act = $Action } }
function Get-NetFirewallRule { [CmdletBinding()] param($Group) foreach ($r in $World.rules) { if ($r.group -eq $Group) { [pscustomobject]@{ name = $r.name; group = $r.group } } } }
function Remove-NetFirewallRule { param([Parameter(ValueFromPipeline)]$x) process { $World.rules = @($World.rules | Where-Object { $_.group -ne $x.group }) } }
function Get-NetAdapter { [CmdletBinding()] param($Name, [switch]$IncludeHidden) if ($World.nic -like $Name) { [pscustomobject]@{ Name = $World.nic; Status = 'Up' } } }
function New-ScheduledTaskAction { param($Execute, $Argument) $Argument }
function New-ScheduledTaskSettingsSet { param([switch]$StartWhenAvailable, [switch]$AllowStartIfOnBatteries, [switch]$DontStopIfGoingOnBatteries) 'set' }
function New-ScheduledTaskTrigger { param([switch]$Once, $At) $At }
function Register-ScheduledTask { param($TaskName, $Action, $Trigger, $Settings, $User, $RunLevel, [switch]$Force) $World.task = @{ name = $TaskName; act = $Action; at = ([DateTimeOffset]$Trigger).ToUnixTimeSeconds(); user = $User } }
function Unregister-ScheduledTask { [CmdletBinding()] param($TaskName, [switch]$Confirm) $World.task = $null }
"""


@pytest.fixture
def wall(tmp_path):
    """A pretended Windows Firewall that the real scripts work on.

    Args:
        tmp_path: A folder.

    Returns:
        SimpleNamespace: ``run`` a script, ``read`` its state, ``write`` it.
    """
    if PWSH is None:
        pytest.skip("PowerShell isn't installed here")
    f = tmp_path / "wall.json"
    f.write_text(json.dumps({"fw": {"Domain": ["True", "NotConfigured", "NotConfigured"], "Private": ["False", "Allow", "Allow"], "Public": ["True", "Block", "NotConfigured"]}, "rules": [{"name": "yours", "group": "other"}], "task": None, "nic": "CloudflareWARP", "fail": ""}), encoding="utf-8")

    def run(text):
        """Run it.

        Args:
            text: The script.

        Returns:
            dict: Its answer.
        """
        (tmp_path / "w.ps1").write_text(_WALL.replace("@STATE@", str(f)) + text + f"\nConvertTo-Json -InputObject $World -Depth 6 | Set-Content '{f}'\n[IO.File]::WriteAllText('{tmp_path / 'w.out'}', \"$J\")\n", encoding="utf-8")
        r = subprocess.run([PWSH, "-NoProfile", "-File", str(tmp_path / "w.ps1")], capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace")
        assert r.returncode == 0, r.stdout + r.stderr
        return json.loads((tmp_path / "w.out").read_text(encoding="utf-8") or "{}")
    return SimpleNamespace(run=run, read=lambda: json.loads(f.read_text(encoding="utf-8")), write=lambda s: f.write_text(json.dumps(s), encoding="utf-8"))


def test_the_bubble_goes_up_and_comes_down_exactly(wall, tmp_path):
    """Each level sets its rules, a second level keeps the memory of the first state, and opening restores it to the letter.

    Args:
        wall: The pretended firewall.
        tmp_path: A folder.
    """
    b, before = Bubble(tmp_path / "s", 5000, "windows", wall.run), wall.read()
    b.raise_to("guard")
    now = wall.read()
    assert all(v[0] == "True" and v[1] == "Block" for v in now["fw"].values()) and now["fw"]["Private"][2] == "Allow"
    mine = [r for r in now["rules"] if r["group"] == bubble.GROUP]
    assert {r["name"] for r in now["rules"]} >= {"yours"} and any(r["act"] == "Allow" and r["lport"] == [5000] and "192.168.0.0/16" in r["addr"] and r["prog"] for r in mine)
    assert not any(r["act"] == "Block" and 5000 in r["lport"] for r in mine) and any(445 in r["rport"] and r["addr"] == ["Internet"] for r in mine)
    b.raise_to("lockdown", 5, trial=True)
    now = wall.read()
    assert all(v[2] == "Block" for v in now["fw"].values()) and now["task"]["user"] == "SYSTEM" and abs(now["task"]["at"] - time.time() - 300) < 60
    assert any(r.get("svc") == "Dnscache" for r in now["rules"]) and any(r.get("prog") == sys.executable and r["dir"] == "Outbound" for r in now["rules"])
    b.open()
    now = wall.read()
    assert now["fw"] == before["fw"] and now["rules"] == before["rules"] and now["task"] is None and b.state()["level"] == ""


def test_windows_itself_takes_a_trial_back(wall, tmp_path):
    """What the scheduled task runs restores the firewall, also when Hestia is gone.

    Args:
        wall: The pretended firewall.
        tmp_path: A folder.
    """
    b, before = Bubble(tmp_path / "s", 5000, "windows", wall.run), wall.read()
    b.raise_to("isolation", 30)
    s = wall.read()
    assert any(r["name"].endswith("nothing out") for r in s["rules"]) and not any(r.get("act") == "Allow" for r in s["rules"])
    code = base64.b64decode(re.search(r"-EncodedCommand (\S+)", s["task"]["act"])[1]).decode("utf-16-le")
    wall.run(code + "\n$J = '{}'")
    assert wall.read()["fw"] == before["fw"] and wall.read()["rules"] == before["rules"]


def test_a_failure_leaves_nothing_behind(wall, tmp_path):
    """When one rule is refused, all of it is taken back and the state stays open.

    Args:
        wall: The pretended firewall.
        tmp_path: A folder.
    """
    before = wall.read()
    wall.write({**before, "fail": "time"})
    b = Bubble(tmp_path / "s", 5000, "windows", wall.run)
    with pytest.raises(ValueError, match="put everything back"):
        b.raise_to("lockdown", 5)
    assert wall.read()["fw"] == before["fw"] and wall.read()["rules"] == before["rules"] and not b.state()["level"]


def test_the_kill_switch_needs_a_tunnel(wall, tmp_path, monkeypatch):
    """Only the tunnel's adapter and program may go out; without a connected tunnel nothing changes.

    Args:
        wall: The pretended firewall.
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "pf"))
    b = Bubble(tmp_path / "s", 5000, "windows", wall.run)
    with pytest.raises(ValueError, match="no tunnel"):
        b.raise_to("tunnel", 5)
    d = tmp_path / "pf" / "Cloudflare" / "Cloudflare WARP"
    d.mkdir(parents=True)
    (d / "warp-svc.exe").write_text("x", encoding="utf-8")
    b.raise_to("tunnel", 5)
    rules = [r for r in wall.read()["rules"] if r.get("dir") == "Outbound" and r["act"] == "Allow"]
    assert any(r["nic"] == "CloudflareWARP" for r in rules) and any(r["prog"].endswith("warp-svc.exe") for r in rules)
    b.open()
    wall.write({**wall.read(), "nic": "Wi-Fi"})
    with pytest.raises(ValueError, match="not connected"):
        b.raise_to("tunnel", 5)


def test_a_level_ends_and_state_knows(tmp_path):
    """After its time a level counts as gone; keeping needs a trial.

    Args:
        tmp_path: A folder.
    """
    now = [1000.0]
    b = Bubble(tmp_path, 5000, "linux", lambda t: {}, lambda: now[0])
    b.raise_to("lockdown", 5, trial=True)
    assert b.state()["level"] == "lockdown" and b.state()["trial"]
    b.keep()
    now[0] += 9999
    assert b.state()["level"] == "lockdown"
    with pytest.raises(ValueError):
        b.keep()
    b.raise_to("isolation", 1)
    now[0] += 61
    assert b.state()["level"] == ""
    with pytest.raises(ValueError):
        Bubble(tmp_path, 5000, "mac", lambda t: {}).raise_to("guard")


@pytest.mark.skipif(os.name == "nt" or not shutil.which("nft") or not shutil.which("unshare") or os.geteuid() != 0, reason="needs root and nftables")
def test_linux_rules_are_accepted_by_the_kernel():
    """In a network of its own, each level loads and opening leaves nothing."""
    for level in ("guard", "tunnel", "lockdown", "isolation"):
        t = bubble.linux(level, 5000, "wg0", "9.9.9.9:51820", dns=True)
        r = subprocess.run(["unshare", "-n", "sh", "-c", f"{t}\nnft list table inet {bubble.TABLE}; {bubble.linux('', 5000)}; echo left; nft list ruleset"], capture_output=True, text=True, timeout=30, encoding="utf-8", errors="replace")
        if "Operation not permitted" in r.stderr:
            pytest.skip("no nftables in this container")
        up, _, left = r.stdout.partition("left\n")
        assert "policy drop" in up and not left.strip(), (level, r.stderr)
        assert ("tcp dport 5000" in up) == (level != "isolation")
    with pytest.raises(ValueError):
        bubble.linux("tunnel", 5000, "wg0; rm -rf /", "1.2.3.4:5")


def test_all_scripts_are_valid_powershell(tmp_path):
    """The guards' and the scan's scripts parse.

    Args:
        tmp_path: A folder.
    """
    if PWSH is None:
        pytest.skip("PowerShell isn't installed here")
    for name, t in {"seal": sentry._SEAL, "eyes": sentry._EYES, "scan": care._SCAN, "up": bubble.windows("lockdown", [], 5000, ["C:\\a b\\it's.exe"], until=9e9), "down": bubble.windows("", [], 5000)}.items():
        f = tmp_path / f"{name}.ps1"
        f.write_text(t, encoding="utf-8")
        r = subprocess.run([PWSH, "-NoProfile", "-Command", f"$e=$null;$t=$null;[void][System.Management.Automation.Language.Parser]::ParseFile('{f}',[ref]$t,[ref]$e);$e.Count;$e|%{{$_.Message}}"], capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace")
        assert r.stdout.split("\n")[0] == "0", (name, r.stdout)


# -- the guards ------------------------------------------------------------------------------------------------------------------
def test_false_doors_report_visitors_once():
    """A real knock is heard, your own is not, and many doors make it urgent."""
    seen, now = [], [100.0]
    d = sentry.Doors(lambda a, p, n: seen.append((a, p, n)), lambda: now[0])
    try:
        ports = d.open(["127.0.0.1"], [0])
        assert len(ports) == 1
        c = socket.socket()
        c.bind(("127.0.0.2", 0))
        c.connect(("127.0.0.1", ports[0]))
        assert c.recv(10) == b""
        c.close()
        socket.create_connection(("127.0.0.1", ports[0])).close()
        time.sleep(0.4)
        assert seen == [("127.0.0.2", ports[0], 1)]
    finally:
        d.close()
    seen.clear()
    for p in (21, 21, 23, 3306, 5900, 6379):
        d.visit("192.168.1.66", p)
    assert [s[2] for s in seen] == [1, 3]
    now[0] += 4000
    d.visit("192.168.1.66", 21)
    assert len(seen) == 3


def test_false_papers_notice_every_change(tmp_path):
    """Changed, renamed or deleted papers are noticed; a touched one isn't, and a file of yours with that name is left alone.

    Args:
        tmp_path: A folder.
    """
    d = tmp_path / "Documents"
    d.mkdir()
    own = d / sentry._NAMES[0]
    own.write_text("mine", encoding="utf-8")
    p = sentry.Papers(tmp_path / "r" / "papers.json")
    laid = [Path(x) for x in p.lay([d])]
    assert len(laid) == 3 and own.read_text(encoding="utf-8") == "mine" and p.look() == []
    os.utime(laid[0], (1, 1))
    assert p.look() == []
    with open(laid[0], "r+b") as fh:              # Windows won't truncate-open a hidden file
        fh.write(os.urandom(5000))
    laid[1].rename(laid[1].with_suffix(".locked"))
    assert sorted(w for _, w in p.look()) == ["changed", "gone"]
    p.forget(x for x, _ in p.look())
    assert p.look() == [] and p.remove() == 1 and own.exists() and laid[0].exists()


def test_a_program_that_encrypts_is_frozen(soteria, monkeypatch):
    """The busy writer is stopped when a paper changes, can go on, and is never ended without you.

    Args:
        soteria: The module.
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.setattr(soteria, "_nightwatch", lambda: None)      # its own looks would fall between the ones below
    soteria.post(["papers"], act=True)
    big = soteria.desk.parent / "big"
    q = subprocess.Popen([getattr(sys, "_base_executable", sys.executable), "-c", f"import time\nf=open({str(big)!r},'wb')\nwhile 1:\n f.write(b'x'*300000); f.flush(); f.seek(0); time.sleep(0.01)"], start_new_session=True)
    try:
        import psutil
        me = psutil.Process(q.pid)
        soteria.writers.suspects = lambda least=0: [{"pid": q.pid, "name": "locker.exe", "path": "/tmp/locker.exe", "rate": 5e6, "made": me.create_time()}]
        for _ in range(300):                                                # a busy computer is slow to start it
            if big.exists() and big.stat().st_size:
                break
            time.sleep(0.1)
        soteria.writers.look()
        time.sleep(0.6)
        soteria.writers.look()
        assert soteria.writers.fast.get(q.pid, 0) > 1_000_000
        with open(next(soteria.desk.glob("*.docx")), "r+b") as fh:
            fh.write(b"encrypted")
        soteria.look_at_papers()
        assert me.status() == psutil.STATUS_STOPPED and soteria.said[-1][0] == "urgent" and "locker.exe" in soteria.said[-1][1]
        r = say(soteria, "let the frozen program go on")
        time.sleep(0.2)
        assert "going on" in r["response"] and me.status() != psutil.STATUS_STOPPED and not soteria.frozen()
        assert not sentry.freeze({"pid": q.pid, "made": 1.0}), "another program with the same number is left alone"
    finally:
        q.kill()
    soteria.dismiss(["papers"])
    assert not list(soteria.desk.glob("zz *"))


def test_known_programs_are_never_suspects():
    """Browsers, Windows itself and Hestia aren't frozen."""
    assert all(sentry._CALM.match(x) for x in ("chrome.exe", "MsMpEng.exe", "OneDrive.exe", "System", "ollama.exe")) and not sentry._CALM.match("invoice.exe")
    w = sentry.Writers()
    w.fast = {os.getpid(): 9e9, os.getppid(): 9e9}
    assert w.suspects() == []


def test_the_seal_tells_what_was_added():
    """New administrators, roots, proxies and hosts lines are named; what Windows adds itself is not."""
    old = {"admins": ["PC\\me"], "users": ["me"], "roots": ["A|Old|True"], "proxy": [], "dns": ["192.168.1.1"], "hosts": []}
    new = {"admins": ["PC\\me", "PC\\helper"], "users": ["me"], "roots": ["A|Old|True", "B|DigiCert Global Root G3|True", "C|Superfish|True"], "proxy": ["10.0.0.9:8080"], "dns": ["6.6.6.6"], "hosts": ["1.2.3.4 mybank.com", "0.0.0.0 ads.example", "127.0.0.1 update.microsoft.com"]}
    rows = sentry.broken(old, new)
    text = " / ".join(t for t, _ in rows)
    assert "PC\\helper" in text and "Superfish" in text and "10.0.0.9" in text and "mybank.com" in text and "DigiCert" not in text
    assert dict(rows)[next(t for t, _ in rows if "ads.example" in t)] is False and dict(rows)[next(t for t, _ in rows if "microsoft" in t)] is True
    assert sentry.broken(old, old) == [] and sentry.broken({}, new) == []


def test_camera_and_remote_programs():
    """Windows' notes are read, and remote control programs are known by name."""
    rows = sentry.eyes(lambda t: {"rows": [{"what": "webcam", "app": "C:\\Users\\me\\spy.exe", "start": 200, "stop": 100}, {"what": "microphone", "app": "MSTeams_8wekyb3d8bbwe", "start": 50, "stop": 60}, {"what": "webcam", "app": "Never_x", "start": 0, "stop": 0}]}, "windows")
    assert [(r["app"], r["now"]) for r in rows] == [("spy.exe", True), ("MSTeams", False)]
    assert all(sentry.REMOTE.match(x) for x in ("AnyDesk.exe", "TeamViewer.exe", "rustdesk.exe", "QuickAssist.exe")) and not any(sentry.REMOTE.match(x) for x in ("explorer.exe", "teams.exe", "anydata.exe"))


# -- the safe box ----------------------------------------------------------------------------------------------------------------
def test_the_safe_box_keeps_versions_and_opens_only_with_the_phrase(tmp_path):
    """Only changes are copied, old versions come back, nothing readable lies in the box, and nothing is overwritten.

    Args:
        tmp_path: A folder.
    """
    docs, disk, now = tmp_path / "docs", tmp_path / "disk", [1_800_000_000.0]
    docs.mkdir()
    disk.mkdir()
    (docs / "thesis.txt").write_text("the first secret version", encoding="utf-8")
    (docs / "photo.jpg").write_bytes(b"\xff\xd8" + os.urandom(9_000_000))
    b = SafeBox(disk, PHRASE, lambda: now[0])
    r = b.copy([docs])
    assert r["files"] == r["new"] == 2 and b.prove() == 2
    now[0] += 86400
    (docs / "thesis.txt").write_text("the second secret version!", encoding="utf-8")
    r = b.copy([docs])
    assert r["new"] == 1 and r["files"] == 2 and not r["alarm"]
    raw = b"".join(p.read_bytes() for p in disk.rglob("*") if p.is_file())
    assert b"secret" not in raw and b"thesis" not in raw
    again = SafeBox(disk, " ONE two  three four five six ", lambda: now[0])
    first, last = again.days()
    for day, text in ((first, "first"), (last, "second")):
        d, rows = again.find("thesis", day)
        assert again.back(d, rows, tmp_path / "out") == (1, []) and d == day
        assert any(text in p.read_text(encoding="utf-8") for p in (tmp_path / "out").rglob("thesis*.txt"))
    assert len(list((tmp_path / "out").rglob("thesis*.txt"))) == 2
    with pytest.raises(ValueError, match="another recovery phrase"):
        SafeBox(disk, "wrong words")
    for piece in (disk / "hestia-safebox" / "pieces").rglob("*"):
        if piece.is_file():
            raw = piece.read_bytes()
            piece.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError, match="damaged"):
        again.prove(9)


def test_the_safe_box_survives_ransomware(tmp_path):
    """When many files turn into noise an alarm is raised, no old copy is thrown away, and restoring offers the good one.

    Args:
        tmp_path: A folder.
    """
    docs, disk, now = tmp_path / "docs", tmp_path / "disk", [1_800_000_000.0]
    docs.mkdir()
    disk.mkdir()
    for i in range(30):
        (docs / f"n{i}.txt").write_text(f"note {i} " * 500, encoding="utf-8")
    b = SafeBox(disk, PHRASE, lambda: now[0])
    b.copy([docs], keep=1)
    now[0] += 86400
    for i in range(30):
        (docs / f"n{i}.txt").write_bytes(os.urandom(5000))
    r = b.copy([docs], keep=1)
    assert r["alarm"] and r["noise"] == 30 and len(b.days()) == 2
    now[0] += 86400
    assert not b.copy([docs], keep=1)["alarm"] and len(b.days()) == 3, "the copy with the alarm protects those before it"
    d, rows = b.find("n7.txt", b.days()[0])
    assert b.back(d, rows, tmp_path / "out")[0] == 1 and "note 7" in next((tmp_path / "out").rglob("n7.txt")).read_text(encoding="utf-8")


def test_old_copies_are_thinned_with_their_pieces(tmp_path):
    """Pieces that no copy needs go with the oldest copies.

    Args:
        tmp_path: A folder.
    """
    docs, disk, now = tmp_path / "docs", tmp_path / "disk", [1_800_000_000.0]
    docs.mkdir()
    disk.mkdir()
    b = SafeBox(disk, PHRASE, lambda: now[0])
    for i in range(4):
        (docs / "a.txt").write_text(f"version {i}", encoding="utf-8")
        b.copy([docs], keep=2)
        now[0] += 86400
    assert len(b.days()) == 2 and sum(p.is_file() for p in (b.home / "pieces").rglob("*")) == 2 and b.prove() == 1


# -- you as the target -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text, level", [
    ("Dear customer, your electricity connection will be disconnected tonight at 9.30 pm. Immediately call officer +91 98765 43210", "scam"), ("This is CBI. A parcel with drugs in your name was found, you are under digital arrest. Stay on the video call and don't tell anyone", "scam"),
    ("SBI: your account is blocked, update your KYC now http://sbi-kyc-update.xyz", "scam"), ("Congratulations! You have won the KBC lottery of 25 lakh. Pay the processing fee to claim", "careful"), ("Earn 5000 per day, just like YouTube videos. Message on telegram t.me/easyjob", "careful"),
    ("Hi mum, this is my new number, my phone is broken. I urgently need 20000", "careful"), ("Please install AnyDesk so that I can refund your money, then enter your UPI PIN to receive it", "scam"),
    ("Your OTP for login is 482913. Do not share it with anyone. - HDFC Bank", "none"), ("Shall we meet at 6 at the library?", "none"), ("Your Amazon order was delivered today.", "none"), ("The meeting on Friday is moved to 11. Please bring the report.", "none")])
def test_scams_are_recognised(text, level):
    """Common tricks in India are named, and ordinary messages aren't accused.

    Args:
        text: The message.
        level: The verdict.
    """
    from modules.soteria.api_skills import _tricks
    d = identity.scam(text, _tricks)
    assert d["level"] == level or level == "careful" and d["level"] == "scam", d
    assert (level == "none") == (not d["why"] or d["points"] < 3)


def test_only_five_characters_of_a_password_leave(monkeypatch):
    """The question holds no more than the start of the fingerprint.

    Args:
        monkeypatch: Pytest's monkeypatch.
    """
    import hashlib
    asked, h = [], hashlib.sha1(b"P@ssw0rd").hexdigest().upper()

    def get(name, url, **k):
        """Answer as Pwned Passwords.

        Args:
            name: The service.
            url: The address.
            **k: Unused.

        Returns:
            str: Two lines.
        """
        asked.append(url)
        return f"{'0' * 35}:3\r\n{h[5:]}:1234\r\n"
    monkeypatch.setattr(hub, "get", get)
    assert identity.pwned("P@ssw0rd") == 1234 and identity.pwned("something else") == 0
    assert asked[0].endswith("/" + h[:5]) and h[5:] not in asked[0]
    assert identity.strength("P@ssw0rd")[0] < 45 and identity.strength(identity.invent())[0] > 90 and len(identity.invent(True).split("-")) == 6
    assert len({identity.invent() for _ in range(50)}) == 50


def test_an_export_is_judged_without_repeating_passwords(soteria, tmp_path, monkeypatch):
    """Sites are named, passwords never.

    Args:
        soteria: The module.
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.setattr(identity, "pwned", lambda p: 99 if p == "dhoni123" else 0)
    f = tmp_path / "logins.csv"
    f.write_text("name,url,username,password\nx,https://www.shop.in/login,me,dhoni123\ny,https://mail.example,me,dhoni123\nz,https://bank.in,me,kW8#vR2!pLq9zT4mXe7b\n", encoding="utf-8")
    r = say(soteria, f"check the passwords in \"{f}\"")
    assert "shop.in: seen 99 times" in r["response"] and "mail.example and shop.in" in r["response"] and "dhoni123" not in json.dumps(r) and "bank.in" not in r["response"]
    r = say(soteria, "is my password hunter2 safe")
    assert "Don't tell me a password" in r["response"] and "hunter2" not in r["response"]


def test_leaks_ask_first_and_new_ones_are_reported(soteria, monkeypatch):
    """The address goes out only after a yes, and only new leaks are news.

    Args:
        soteria: The module.
        monkeypatch: Pytest's monkeypatch.
    """
    rows, asked = [{"breach": "OldShop", "xposed_date": "2019", "xposed_data": "Email addresses;Passwords"}], []

    def get(name, url, **k):
        """Answer as XposedOrNot.

        Args:
            name: The service.
            url: The address.
            **k: Unused.

        Returns:
            dict: The leaks.
        """
        asked.append(url)
        return {"ExposedBreaches": {"breaches_details": list(rows)}}
    monkeypatch.setattr(hub, "get", get)
    monkeypatch.setattr("modules.soteria.fortress.time.sleep", lambda s: None)
    r = say(soteria, "watch me@example.com for leaks")
    assert not asked and "XposedOrNot" in r["response"]
    assert "OldShop (2019)" in yes(soteria, r)["response"]
    assert soteria.check_leaks() == [] and not soteria.said
    rows.append({"breach": "NewShop", "xposed_date": "2026", "xposed_data": "Passwords"})
    assert [x[1]["name"] for x in soteria.check_leaks()] == ["NewShop"] and "NewShop" in soteria.said[-1][1] and soteria.said[-1][0] == "urgent"
    monkeypatch.setattr(hub, "get", lambda *a, **k: {"ExposedBreaches": None})
    assert identity.leaks("a@b.co") == []
    with pytest.raises(ValueError):
        identity.leaks("nonsense")


# -- family rules --------------------------------------------------------------------------------------------------------------------
def test_family_rules_in_the_filter(tmp_path):
    """Adult sites, safe search and bedtime count for the child's device only, and a parent's exception wins.

    Args:
        tmp_path: A folder.
    """
    asked = []

    def outside(q):
        """Answer as a resolver.

        Args:
            q: The question.

        Returns:
            bytes: An address.
        """
        _, name, _, end = dns.question(q)
        asked.append(name)
        return dns.reply(q, end, "216.239.38.120")
    now = [time.mktime((2027, 1, 4, 20, 0, 0, 0, 0, -1))]
    f = dns.Filter(tmp_path, outside, lambda ip: "kid" if ip.endswith(".9") else "me", lambda: now[0])
    f.family = {"kid": {"adult": True, "safe": True, "from": "21:30", "to": "06:30"}}
    assert f.load_family() == ["adult"]
    assert f.refresh(["adult"], lambda url: b"\n".join([b"bad.example", b"worse.example", b"a.example", b"b.example", b"c.example", b"d.example"])) == {} and f.special["adult"]
    ask = lambda name, ip, kind=1: f.answer(dns.ask_for(name)[:-4] + bytes([0, kind, 0, 1]), ip)                       # noqa: E731
    first = lambda raw: next((v for k, _, _, v in dns.records(raw) if k in (1, 28)), "")                                  # noqa: E731
    assert first(ask("www.bad.example", "192.168.1.9")) == "0.0.0.0" and first(ask("www.bad.example", "192.168.1.5")) == "216.239.38.120"
    asked.clear()
    assert first(ask("www.google.co.in", "192.168.1.9")) and asked == ["forcesafesearch.google.com"]
    assert first(ask("www.google.co.in", "192.168.1.9", 28)) == ""
    asked.clear()
    ask("www.google.co.in", "192.168.1.5")
    assert asked == ["www.google.co.in"]
    f.paused = now[0] + 999
    assert first(ask("bad.example", "192.168.1.9")) == "0.0.0.0", "a pause of the ad filter doesn't lift a family rule"
    f.allow.add("bad.example")
    assert f.verdict("bad.example", "kid") == ("", "")
    now[0] += 2 * 3600
    assert f.verdict("school.example", "kid")[0] == "bedtime" and f.verdict("school.example", "me") == ("", "")
    now[0] += 9 * 3600
    assert f.verdict("school.example", "kid") == ("", "") and "www.bad.example" not in f.names


# -- small tools -----------------------------------------------------------------------------------------------------------------------
def test_shredding_overwrites_and_refuses_the_system(tmp_path):
    """The old content is gone from the same place on the disk, and system files are safe.

    Args:
        tmp_path: A folder.
    """
    f, link = tmp_path / "old.txt", tmp_path / "same"
    f.write_bytes(b"secret" * 1000)
    os.link(f, link)
    assert care.shred(f) == 6000 and not f.exists() and b"secret" not in link.read_bytes()
    for bad in ("/etc/passwd", str(ROOT / "main.py")):
        with pytest.raises(ValueError):
            care.shred(Path(bad))
    s = tmp_path / "ln"
    try:
        s.symlink_to("/etc/passwd")
    except OSError:
        return                                                              # Windows only lets administrators make links
    with pytest.raises(ValueError):
        care.shred(s)


def test_safe_browser_and_sealed_room(tmp_path, monkeypatch):
    """The browser gets an empty profile that is deleted; the room gets a copy and no network.

    Args:
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.setattr(care, "browser", lambda: ("Test", "/bin/true"))
    seen = []

    def start(args):
        """Note how it is started.

        Args:
            args: The command.

        Returns:
            SimpleNamespace: A program that ends at once.
        """
        seen.append(args)
        return SimpleNamespace(wait=lambda: 0)
    care.safe_browser("https://bank.example", start)
    room = Path(next(a for a in seen[0] if a.startswith("--user-data-dir=")).split("=", 1)[1])
    time.sleep(0.3)
    assert "--disable-extensions" in seen[0] and seen[0][-1] == "https://bank.example" and not room.exists()
    for bad in ("http://bank.example", "file:///etc/passwd", "https://a.b/ --no-sandbox"):
        with pytest.raises(ValueError):
            care.safe_browser(bad, start)
    f = tmp_path / "a&b.exe"
    f.write_bytes(b"MZ")
    w = care.sealed_room(f, lambda p: None)
    text = w.read_text(encoding="utf-8")
    assert "<Networking>Disable</Networking>" in text and "<ReadOnly>true</ReadOnly>" in text and (w.parent / "in" / "a&b.exe").exists()
    shutil.rmtree(w.parent)


def test_updates_and_scans_are_read():
    """winget's table and Defender's findings."""
    table = "\r- \nName                 Id                 Version   Available  Source\n----------------------------------------------------------------\nGoogle Chrome        Google.Chrome      140.0.1   143.0.2    winget\nVLC media player     VideoLAN.VLC       3.0.18    3.0.21     winget\n2 upgrades available.\n"
    assert [(r["name"], r["have"], r["new"]) for r in care.behind(lambda a: table)] == [("Google Chrome", "140.0.1", "143.0.2"), ("VLC media player", "3.0.18", "3.0.21")]
    seen = []

    def run(text, seconds=0):
        """Answer as Defender.

        Args:
            text: The script.
            seconds: Unused.

        Returns:
            dict: One threat.
        """
        seen.append(text)
        return {"error": "", "found": "EICAR: C:\\x.com", "code": 2}
    assert care.scan("path", "C:\\a'b; rm", run, "windows")["found"] == ["EICAR: C:\\x.com"] and "a'b" not in seen[0]


# -- in words ------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def soteria(tmp_path, monkeypatch):
    """Soteria with a pretended network, folder and firewall.

    Args:
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.

    Yields:
        SoteriaEngine: The module; ``said`` lists its alerts, ``ran`` the scripts of the bubble, ``desk`` is your folder.
    """
    desk = tmp_path / "home" / "Documents"
    desk.mkdir(parents=True)
    monkeypatch.setattr(shield, "LINUX", (shield.Check("t.easy", "The easy one is on", "software", "Because.", "echo off", "^on$", "true", "true", admin=False, weight=3),))
    e = SoteriaEngine({"data_dir": str(tmp_path / "d"), "filter": {"port": 0}}, Book(str(tmp_path / "book.db")), shield.Shield(tmp_path / "shield", "linux"), dns.Filter(tmp_path / "lists", lambda q: b""), Vpn(tmp_path / "vpn", run=lambda t: {}, system="linux"))
    e.said, e.ran, e.desk = [], [], desk
    e.events = SimpleNamespace(publish=lambda name, p: e.said.append((p["urgency"], p["text"])))
    e.bubble._run = lambda t: e.ran.append(t) or {}
    e.phrase = lambda: PHRASE
    monkeypatch.setattr(e, "_desks", lambda: [desk])
    monkeypatch.setattr(e, "addresses", lambda: ["127.0.0.1"])
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path / "home"))
    for n, v in (("address", lambda: "192.168.1.10"), ("gateway", lambda: "192.168.1.1"), ("wifi", lambda: {"name": "Cafe", "lock": "Open", "good": False}), ("neighbours", lambda n=None, sweep=True: {"192.168.1.20": "aa:bb:cc:dd:ee:20"})):
        monkeypatch.setattr(net, n, v)
    yield e
    e.dismiss(["doors", "papers"])
    e.stop()


def say(so, text, **more):
    """Say something to Soteria.

    Args:
        so: The module.
        text: The words.
        **more: Answers to a question.

    Returns:
        dict: Her answer.
    """
    s, _ = SKILLS.match(text)
    return SKILLS.handle(so, s.intent, {"raw_query": text, **more})


def yes(so, r):
    """Say yes to a question.

    Args:
        so: The module.
        r: The question.

    Returns:
        dict: Her answer.
    """
    assert r["needs_confirmation"]
    return SKILLS.handle(so, r["confirm_intent"], {"raw_query": "", **r["confirm_entities"]})


def test_nothing_goes_up_without_a_yes(soteria):
    """The wall, the guards and the shredder ask first; a far phone can't open the wall.

    Args:
        soteria: The module.
    """
    r = say(soteria, "raise the bubble")
    assert not soteria.ran and "administrator rights" in r["response"]
    assert yes(soteria, r)["data"]["level"] == "guard" and len(soteria.ran) == 1 and soteria.bubble.state()["level"] == "guard"
    with request_from("phone"):
        assert "at the computer" in say(soteria, "open the bubble")["response"]
    assert soteria.bubble.state()["level"] == "guard"
    r = say(soteria, "lockdown")
    assert "on trial for 5 minutes" in r["response"]
    assert "keep the lockdown" in yes(soteria, r)["response"] and soteria.bubble.state()["trial"]
    say(soteria, "keep the lockdown")
    assert not soteria.bubble.state()["trial"]
    r = say(soteria, "phantom zone for 2 hours")
    assert "after 120 minutes" in r["response"]
    yes(soteria, r)
    assert soteria.bubble.state()["level"] == "isolation" and abs(soteria.bubble.state()["until"] - time.time() - 7200) < 5
    yes(soteria, say(soteria, "let me out"))
    assert soteria.bubble.state()["level"] == "" and "delete table" in soteria.ran[-1]


def test_the_whole_fortress_in_one_sentence(soteria):
    """One yes raises settings, bubble, guards and watch, and the layers say so.

    Args:
        soteria: The module.
    """
    r = say(soteria, "raise the shields")
    assert "Raise the bubble" in r["response"] and "Post 5 guards" in r["response"] and not soteria.guards()
    r = yes(soteria, r)
    assert "The bubble is up" in r["response"] and len(soteria.guards()) == 5 and soteria.setting("watch") and len(list(soteria.desk.iterdir())) == 4
    up = {x["id"] for x in soteria.layers() if x["up"]}
    assert up >= {"bubble", "ransom", "doors", "seal", "eyes", "usb", "net"}
    r = say(soteria, "compare yourself with norton") if SKILLS.match("compare yourself with norton") else say(soteria, "how do you compare with norton")
    assert "Bitwarden" in r["response"] and "virus engine" in r["response"]
    say(soteria, "stand down the guards")
    assert not soteria.guards() and not list(soteria.desk.iterdir())


def test_the_safe_box_in_words(soteria, tmp_path):
    """Set up after a yes, copied, shown and restored by talking.

    Args:
        soteria: The module.
        tmp_path: A folder.
    """
    (soteria.desk / "plan.txt").write_text("my plan", encoding="utf-8")
    disk = tmp_path / "disk"
    disk.mkdir()
    r = say(soteria, f"set up a safe box on \"{disk}\"")
    assert "recovery phrase" in r["response"] and not list(disk.iterdir())
    assert "ready" in yes(soteria, r)["response"] and (disk / "hestia-safebox").is_dir()
    assert "1 copy" in say(soteria, "what is in my safe box")["response"]
    (soteria.desk / "plan.txt").unlink()
    r = say(soteria, "restore plan from my safe box")
    assert "plan.txt" in r["response"]
    yes(soteria, r)
    assert next((tmp_path / "home" / "Restored by Hestia").rglob("plan.txt")).read_text(encoding="utf-8") == "my plan"
    assert "one of those that I copy" in say(soteria, f"set up a safe box on \"{soteria.desk}\"")["response"]


def test_family_in_words(soteria, monkeypatch):
    """Rules are shown, set after a yes, and lifted.

    Args:
        soteria: The module.
        monkeypatch: Pytest's monkeypatch.
    """
    soteria.store.put("member", "aa:bb:cc:dd:ee:20", label="Tablet", ip="192.168.1.20")
    monkeypatch.setattr(soteria.filter, "refresh", lambda which, get=None: {})
    r = say(soteria, "protect the tablet for my children")
    assert "no adult sites" in r["response"] and not soteria.store.all("family")
    yes(soteria, r)
    yes(soteria, say(soteria, "bedtime for the tablet 9:30 pm to 6:30 am"))
    f = soteria.filter.family["aa:bb:cc:dd:ee:20"]
    assert f["adult"] and f["safe"] and (f["from"], f["to"]) == ("21:30", "06:30")
    say(soteria, "remove the family rules from the tablet")
    assert not soteria.filter.family
    assert words._clock("9", True) == "21:00" and words._clock("7", False) == "07:00" and words._clock("12 am", False) == "00:00"


@pytest.mark.parametrize("text, intent", [
    ("create your own bubble", "bubble"), ("put my laptop in the kyln", "bubble"), ("adx florence mode", "bubble"), ("phantom zone", "bubble"), ("cut the internet", "bubble"), ("kill switch", "bubble"), ("full power", "fortress"), ("which layers of protection do i have", "fortress"), ("are you as good as norton", "fortress"),
    ("post the guards", "guards"), ("protect my files against ransomware", "guards"), ("who is using my camera", "camera"), ("is someone watching me", "camera"), ("what is my laptop talking to", "talking"), ("has me@example.com been leaked", "leaks"), ("make a strong password", "passwords"),
    ("is this a scam: you won a lottery", "scam"), ("run a full virus scan", "scan"), ("open a safe browser for sbi.co.in", "safe_browser"), ("open setup.exe in the phantom zone", "room"), ("shred old.pdf", "shred"), ("vulnerability scan", "behind"), ("block social media on the tablet", "family"), ("safe search for every device", "family"), ("is this wifi safe", "tunnel"), ("block ads on my wifi", "filter"), ("block facebook.com", "site"), ("cut off the tv from the internet", "device_rule")])
def test_phrases(text, intent):
    """Everyday sentences reach the right ability.

    Args:
        text: The sentence.
        intent: The ability.
    """
    s, _ = SKILLS.match(text)
    assert s.intent == f"soteria_{intent}"


def test_every_layer_says_how_to_raise_it(soteria):
    """The sentence beside each layer is understood.

    Args:
        soteria: The module.
    """
    for x in soteria.layers():
        assert SKILLS.match(x["say"].replace("and the message", ": pay now")), x["say"]


def test_other_modules_keep_their_phrases():
    """Requests that only sound alike go elsewhere."""
    for t in ("make a bubble chart of sales", "open the window", "shred the cheese", "make a password reminder", "start a lockdown diary", "check the tablet battery", "keep the change", "restore my last backup", "compare paris and rome", "scan my passport photo", "is this a real diamond"):
        m = SKILLS.match(t)
        assert m is None or m[0].intent not in {f"soteria_{x}" for x in ("bubble", "fortress", "shred", "passwords", "safebox", "family", "scan", "scam")}, (t, m[0].intent)


def test_the_page_has_everything(soteria):
    """The page shows the layers, judges a message without permission, and raises a level only here.

    Args:
        soteria: The module.
    """
    from flask import Flask

    from core.soteria_web import register
    ui = SimpleNamespace(app=Flask("t", template_folder=str(ROOT / "templates")), devices=None, soteria=soteria, host="127.0.0.1")
    register(ui)
    c, far = ui.app.test_client(), {"REMOTE_ADDR": "192.168.1.50"}
    d = c.get("/api/soteria").get_json()["fortress"]
    assert len(d["layers"]) > 18 and {g["id"] for g in d["guards"]} == set(soteria_guards()) and [x[0] for x in d["levels"]] == ["guard", "tunnel", "lockdown", "isolation"]
    post = lambda b, **k: c.post("/api/soteria", json=b, **k)                                                              # noqa: E731
    assert post({"do": "scam", "text": "share your OTP now or your account will be blocked"}, environ_base=far).get_json()["level"] == "scam"
    assert len(post({"do": "password", "new": "signs"}).get_json()["password"]) == 20 and post({"do": "password"}).status_code == 400
    assert post({"do": "bubble", "level": "guard"}, environ_base=far).status_code == 400 and not soteria.ran
    assert post({"do": "bubble", "level": "lockdown"}).get_json()["result"] and soteria.bubble.state()["trial"]
    assert post({"do": "bubble", "keep": True}).status_code == 200 and post({"do": "bubble", "level": "nonsense"}).status_code == 400
    assert post({"do": "bubble", "level": ""}).status_code == 200 and not soteria.bubble.state()["level"]
    assert post({"do": "guard", "on": True, "ids": ["seal"]}).status_code == 200 and soteria.guards() == ["seal"]


def soteria_guards():
    """The guards' names.

    Returns:
        list: They.
    """
    from modules.soteria.fortress import GUARDS
    return list(GUARDS)


def test_what_changes_is_told(soteria, monkeypatch):
    """The rounds report a broken seal, a remote program, a new camera user, a stick, and the end of a level.

    Args:
        soteria: The module.
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.setattr(sentry, "seal", lambda run=None, system="": {"admins": ["me"]})
    monkeypatch.setattr(sentry, "eyes", lambda run=None, system="": [])
    monkeypatch.setattr(care, "sticks", lambda: {})
    soteria.post(["seal", "eyes", "usb"])
    monkeypatch.setattr(sentry, "seal", lambda run=None, system="": {"admins": ["me", "thief"]})
    assert soteria.check_seal() and "thief" in soteria.said[-1][1] and soteria.check_seal() == []
    monkeypatch.setattr(sentry, "remote_control", lambda: ["AnyDesk.exe"])
    assert soteria.check_remote() == ["AnyDesk.exe"] and soteria.check_remote() == [] and "hang up" in soteria.said[-1][1]
    monkeypatch.setattr(sentry, "eyes", lambda run=None, system="": [{"what": "webcam", "app": "spy.exe", "path": "", "now": True, "at": 1}])
    assert len(soteria.check_eyes()) == 1 and soteria.check_eyes() == []
    monkeypatch.setattr(care, "sticks", lambda: {"E:\\": "stick"})
    monkeypatch.setattr(care, "scan", lambda *a, **k: {"found": ["EICAR"]})
    assert soteria.check_sticks() == ["E:\\"]
    time.sleep(0.2)
    assert "EICAR" in soteria.said[-1][1] and soteria.check_sticks() == []
    words.raise_level(soteria, "isolation", 0.0001)
    time.sleep(0.02)
    soteria.check_bubble()
    assert "time is over" in soteria.said[-1][1] and len(soteria.store.all("alarm")) == 5
    assert soteria.report(HERE)["id"] == HERE and safebox.places() is not None


def test_the_papers_record_is_not_read_half_written(tmp_path, monkeypatch):
    """The night watch rewrites the record while you dismiss the guard: every paper still goes."""
    desk = tmp_path / "Documents"
    desk.mkdir()
    papers = sentry.Papers(tmp_path / "papers.json")
    laid = papers.lay([desk])
    emptied, go_on, real = threading.Event(), threading.Event(), Path.write_text

    def slow(self, text, *a, **k):
        if threading.current_thread().name == "night":
            real(self, "", *a, **k)                                        # as writing does: emptied first, then filled
            emptied.set()
            go_on.wait(1.0)
        return real(self, text, *a, **k)

    monkeypatch.setattr(Path, "write_text", slow)
    night = threading.Thread(target=papers.forget, args=([],), name="night")
    night.start()
    assert emptied.wait(5)
    removed = papers.remove()
    go_on.set()
    night.join(5)
    assert removed == len(laid) and not list(desk.iterdir())


def test_a_late_look_lays_nothing_after_the_guard_is_dismissed(soteria):
    """A round of the night watch already under way when you dismiss the guard leaves nothing behind."""
    soteria.post(["papers"], act=True)
    soteria._quiet_until = 1.0                                              # an earlier alarm has run out
    soteria.dismiss(["papers"])
    soteria.look_at_papers()
    assert not list(soteria.desk.iterdir())
