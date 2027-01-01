"""Tests for Soteria: the checks and their undo, the filter, the private network, the watch, malware, chat and page."""
import json
import os
import re
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import shield  # noqa: E402
from core.book import Book  # noqa: E402
from core.request_origin import request_from  # noqa: E402
from modules.soteria import dns, guide, malware, net  # noqa: E402
from modules.soteria.engine import HERE, HOME, SoteriaEngine  # noqa: E402
from modules.soteria.skills import SKILLS  # noqa: E402
from modules.soteria.vpn import Vpn, VpnError  # noqa: E402

PWSH = shutil.which("pwsh") or ("/home/claude/pwsh/pwsh" if Path("/home/claude/pwsh/pwsh").exists() else None)

# A Windows made of tables, so that the real scripts can run anywhere.
_WINDOWS = r"""
$ErrorActionPreference = 'Stop'
$World = Get-Content -Raw '@STATE@' | ConvertFrom-Json -AsHashtable
function RegGet($p, $n) { $k = "$p\$n"; if ($World.reg.ContainsKey($k)) { [pscustomobject]@{ exists = $true; value = $World.reg[$k].value; kind = $World.reg[$k].kind } } else { [pscustomobject]@{ exists = $false; value = $null; kind = '' } } }
function RegSet($p, $n, $v, $kind) { $World.reg["$p\$n"] = @{ value = $v; kind = "$kind" } }
function RegBack($p, $n, $b) { if ($b.exists) { RegSet $p $n $b.value $b.kind } else { $World.reg.Remove("$p\$n") } }
function Get-MpComputerStatus { [pscustomobject]$World.mp }
function Get-MpPreference { [pscustomobject]$World.pref }
function Set-MpPreference { for ($i = 0; $i -lt $args.Count; $i += 2) { $World.pref["$($args[$i])".TrimStart('-').TrimEnd(':')] = $args[$i + 1] } }
function Add-MpPreference { param($AttackSurfaceReductionRules_Ids, $AttackSurfaceReductionRules_Actions) Remove-MpPreference -AttackSurfaceReductionRules_Ids $AttackSurfaceReductionRules_Ids; $World.pref.AttackSurfaceReductionRules_Ids = @($World.pref.AttackSurfaceReductionRules_Ids) + $AttackSurfaceReductionRules_Ids; $World.pref.AttackSurfaceReductionRules_Actions = @($World.pref.AttackSurfaceReductionRules_Actions) + $(if ("$AttackSurfaceReductionRules_Actions" -eq 'Enabled') { 1 } else { [int]$AttackSurfaceReductionRules_Actions }) }
function Remove-MpPreference { [CmdletBinding()] param($AttackSurfaceReductionRules_Ids) $n = @(); $a = @(); $oi = @($World.pref.AttackSurfaceReductionRules_Ids); $oa = @($World.pref.AttackSurfaceReductionRules_Actions); for ($i = 0; $i -lt $oi.Count; $i++) { if ($oi[$i] -and $oi[$i] -ne $AttackSurfaceReductionRules_Ids) { $n += $oi[$i]; $a += $oa[$i] } }; $World.pref.AttackSurfaceReductionRules_Ids = $n; $World.pref.AttackSurfaceReductionRules_Actions = $a }
function Update-MpSignature { $World.mp.AntivirusSignatureAge = 0 }
function Get-NetFirewallProfile { foreach ($n in $World.fw.Keys) { [pscustomobject]@{ Name = $n; Enabled = $World.fw[$n][0]; DefaultInboundAction = $World.fw[$n][1] } } }
function Set-NetFirewallProfile { param($Profile, $Enabled, $DefaultInboundAction) foreach ($p in $Profile) { $World.fw[$p] = @("$Enabled", "$DefaultInboundAction") } }
function Get-Service { [CmdletBinding()] param($Name) if ($World.svc.ContainsKey($Name)) { [pscustomobject]@{ StartType = $World.svc[$Name][0]; Status = $World.svc[$Name][1] } } }
function Set-Service { param($Name, $StartupType) $World.svc[$Name][0] = $StartupType }
function Stop-Service { [CmdletBinding()] param($Name, [switch]$Force) $World.svc[$Name][1] = 'Stopped' }
function Start-Service { param($Name) $World.svc[$Name][1] = 'Running' }
function Get-LocalUser { [pscustomobject]@{ SID = 'S-1-5-21-1-501'; Enabled = $World.guest } }
function Disable-LocalUser { $World.guest = $false }
function Enable-LocalUser { $World.guest = $true }
function Get-HotFix { [pscustomobject]@{ InstalledOn = (Get-Date).AddDays(-200) } }
function Get-CimInstance { throw 'not here' }
"""


def _state(**more):
    """A badly protected Windows.

    Args:
        **more: Other tables.

    Returns:
        dict: Its state.
    """
    return {"reg": {r"HKLM\SYSTEM\CurrentControlSet\Services\mrxsmb10\Start": {"value": 2, "kind": "DWord"}, r"HKCU\Software\Microsoft\Windows\CurrentVersion\Explorer\Advanced\HideFileExt": {"value": 1, "kind": "DWord"},
                    r"HKLM\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon\AutoAdminLogon": {"value": "1", "kind": "String"}},
            "mp": {"AMRunningMode": "Normal", "IsTamperProtected": False, "AntivirusSignatureAge": 9},
            "pref": {"DisableRealtimeMonitoring": True, "MAPSReporting": 0, "DisableBlockAtFirstSeen": True, "PUAProtection": 0, "EnableNetworkProtection": 0, "EnableControlledFolderAccess": 0,
                     "AttackSurfaceReductionRules_Ids": ["be9ba2d9-53ea-4cdc-84e5-9b1eeee46550"], "AttackSurfaceReductionRules_Actions": [2]},
            "fw": {"Domain": ["True", "NotConfigured"], "Private": ["False", "NotConfigured"], "Public": ["True", "Allow"]},
            "svc": {"DiagTrack": ["Automatic", "Running"], "RemoteRegistry": ["Disabled", "Stopped"], "WinRM": ["Automatic", "Running"]}, "guest": True, **more}


@pytest.fixture
def windows(tmp_path, monkeypatch):
    """A pretended Windows that the real PowerShell scripts work on.

    Args:
        tmp_path: A folder.
        monkeypatch: Swaps the runner.

    Returns:
        SimpleNamespace: ``read()`` gives its state, ``write()`` sets it, ``runs`` lists whether each run had administrator rights.
    """
    if PWSH is None:
        pytest.skip("PowerShell isn't installed here")
    f = tmp_path / "windows.json"
    f.write_text(json.dumps(_state()), encoding="utf-8")
    runs = []

    def run(text, admin=False, seconds=240):
        """Run a script against the tables.

        Args:
            text: The script.
            admin: Whether rights were asked for.
            seconds: Unused.

        Returns:
            dict: Its result.
        """
        runs.append(admin)
        body = _WINDOWS.replace("@STATE@", str(f)) + text.removeprefix(shield._PROLOGUE) + f"\nConvertTo-Json -InputObject $World -Depth 6 | Set-Content '{f}'\n[IO.File]::WriteAllText('{tmp_path / 'out.json'}', $J)\n"
        (tmp_path / "run.ps1").write_text(body, encoding="utf-8")
        r = subprocess.run([PWSH, "-NoProfile", "-File", str(tmp_path / "run.ps1")], capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace")
        assert r.returncode == 0, r.stdout + r.stderr
        return json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(shield, "run_windows", run)
    return SimpleNamespace(read=lambda: json.loads(f.read_text(encoding="utf-8")), write=lambda s: f.write_text(json.dumps(s), encoding="utf-8"), runs=runs)


def test_windows_is_checked_fixed_and_put_back_exactly(windows, tmp_path):
    """Every change on the Windows list works on the real scripts, and undoing gives back the state from before.

    Args:
        windows: The pretended Windows.
        tmp_path: A folder.
    """
    s, before = shield.Shield(tmp_path / "s", "windows"), windows.read()
    seen = {c["id"]: c for c in s.audit()["checks"]}
    assert seen["defender.realtime"]["state"] == "open" and seen["windows.updates"]["state"] == "open" and seen["network.registry"]["state"] == "ok"
    assert not [c for c in seen.values() if c["state"] == "unknown" and c["id"] not in ("hardware.disk", "hardware.tpm", "hardware.firmware", "windows.account")]
    assert windows.read() == before, "looking changes nothing"
    todo = [i for i, c in seen.items() if c["state"] == "open" and s.checks[i].fix]
    assert len(todo) > 30
    out = s.apply(todo)
    assert [r["id"] for r in out if not r["ok"]] == [] and windows.runs == [False, False, True], "one question for everything that needs rights"
    again = {c["id"]: c["state"] for c in s.audit()["checks"]}
    assert all(again[i] == "ok" for i in todo)
    back = s.undo([r["number"] for r in out])
    assert [r for r in back if not r["done"]] == []
    after = windows.read()
    after["mp"]["AntivirusSignatureAge"] = before["mp"]["AntivirusSignatureAge"]          # an update isn't undone
    after["pref"]["AttackSurfaceReductionRules_Ids"], after["pref"]["AttackSurfaceReductionRules_Actions"] = [x if isinstance(x, list) else [x] for x in (after["pref"]["AttackSurfaceReductionRules_Ids"], after["pref"]["AttackSurfaceReductionRules_Actions"])]
    assert after == before
    with pytest.raises(shield.ShieldError):
        s.undo([out[0]["number"]])


def test_another_antivirus_is_left_alone(windows, tmp_path):
    """With another antivirus, Defender's settings don't count.

    Args:
        windows: The pretended Windows.
        tmp_path: A folder.
    """
    windows.write(_state(mp={"AMRunningMode": "Passive Mode"}))
    real = _WINDOWS.replace("function Get-CimInstance { throw 'not here' }", "function Get-CimInstance { [pscustomobject]@{ displayName = 'Other AV' } }")
    globals()["_WINDOWS"], old = real, _WINDOWS
    try:
        seen = {c["id"]: c for c in shield.Shield(tmp_path, "windows").audit()["checks"]}
    finally:
        globals()["_WINDOWS"] = old
    assert seen["defender.realtime"]["state"] == "skip" and "Other AV" in seen["defender.realtime"]["value"]


def test_the_scripts_are_valid_powershell(tmp_path):
    """Everything that runs on Windows parses, the private network's and the malware look's scripts too.

    Args:
        tmp_path: A folder.
    """
    if PWSH is None:
        pytest.skip("PowerShell isn't installed here")
    from modules.soteria.engine import _OPEN_53
    v = Vpn(tmp_path / "vpn", run=lambda t: {}, system="windows")
    v.set_up("home.example.org")
    v.add("phone", "all")
    texts = {"vpn_on": v.script(True, r"C:\Program Files\WireGuard\wireguard.exe"), "vpn_off": v.script(False, "x"), "open": _OPEN_53.replace("@DO@", "$true"), "auto": malware._AUTOSTART, "found": malware._FOUND, "file": malware._FILE,
             "prologue": shield.script(list(shield.WINDOWS), "look")}
    for name, t in texts.items():
        f = tmp_path / f"{name}.ps1"
        f.write_text(t, encoding="utf-8")
        r = subprocess.run([PWSH, "-NoProfile", "-Command", f"$e=$null;$t=$null;[void][System.Management.Automation.Language.Parser]::ParseFile('{f}',[ref]$t,[ref]$e);$e.Count;$e|%{{$_.Message}}"], capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace")
        assert r.stdout.split("\n")[0] == "0", (name, r.stdout)


def test_every_check_is_complete():
    """Each check says why, and either can be changed and undone or says what to do."""
    for system in ("windows", "linux", "mac"):
        for i, t in shield.describe(system).items():
            assert t["area"] in shield.AREAS and t["why"] and (t["auto"] or t["how"]), i
    for checks in (shield.WINDOWS, shield.LINUX, shield.MAC):
        assert len({c.id for c in checks}) == len(checks)
        assert all(bool(c.fix) == bool(c.undo) for c in checks)


@pytest.fixture
def sh(monkeypatch):
    """The ``sh`` that the Linux checks run in. On Windows it is Git's, which usually isn't on the PATH.

    Args:
        monkeypatch: Extends the PATH.
    """
    if shutil.which("sh"):
        return
    git = shutil.which("git")
    folder = next((d / "usr/bin" for d in Path(git).resolve().parents if (d / "usr/bin/sh.exe").is_file()), None) if git else None
    if folder is None:
        pytest.skip("There is no sh here")
    monkeypatch.setenv("PATH", os.environ["PATH"] + os.pathsep + str(folder))


@pytest.fixture
def linux(tmp_path, monkeypatch, sh):
    """The Linux list with harmless checks that change a file.

    Args:
        tmp_path: A folder.
        monkeypatch: Swaps the list.
        sh: The shell.

    Returns:
        SimpleNamespace: ``shield`` and the file ``at``.
    """
    f = tmp_path / "setting"
    f.write_text("off", encoding="utf-8")
    C, p = shield.Check, f.as_posix()                                    # sh would swallow backslashes
    monkeypatch.setattr(shield, "LINUX", (
        C("t.easy", "The easy one is on", "software", "Because.", f'cat "{p}"', "^on$", f'printf on > "{p}"', f'printf off > "{p}"', admin=False, weight=3, note="It hums"),
        C("t.strict", "The strict one is on", "network", "Because.", "echo off", "^on$", "false", "true", admin=False, strict=True),
        C("t.hand", "Only you can do this one", "hardware", "Because.", "echo off", "^on$", how="Turn the knob.")))
    monkeypatch.setattr(shield, "describe", lambda system, real=shield.describe: real(system))
    return SimpleNamespace(shield=shield.Shield(tmp_path / "shield", "linux"), at=f)


def test_changes_are_written_down_and_only_from_the_list(linux):
    """A change is recorded with its state from before; anything not on the list, or only yours to do, is refused.

    Args:
        linux: The harmless list.
    """
    s = linux.shield
    out = s.apply(["t.easy", "t.strict"])
    assert [r["ok"] for r in out] == [True, False] and out[1]["number"] and linux.at.read_text(encoding="utf-8") == "on"
    assert s.journal()[0]["before"] == "off"
    assert s.undo([1])[0]["done"] and linux.at.read_text(encoding="utf-8") == "off" and s.journal()[0]["undone"]
    for bad in ("t.hand", "rm -rf /", ""):
        with pytest.raises(shield.ShieldError):
            s.apply([bad])


# -- the filter ----------------------------------------------------------------------------------------------------------
def q(name, kind=1, num=7, extra=b""):
    """A question.

    Args:
        name: The site.
        kind: 1 for IPv4, 28 for IPv6.
        num: Its number.
        extra: Bytes at the end.

    Returns:
        bytes: The message.
    """
    return struct.pack("!HHHHHH", num, 0x0100, 1, 0, 0, 1 if extra else 0) + b"".join(bytes([len(p)]) + p.encode() for p in name.split(".")) + b"\0" + struct.pack("!HH", kind, 1) + extra


def enc(name):
    """A name as it stands in a message.

    Args:
        name: The name.

    Returns:
        bytes: Its form.
    """
    return b"".join(bytes([len(p)]) + p.encode() for p in name.split(".")) + b"\0"


def outside(table, log=None):
    """A resolver that knows a few names.

    Args:
        table: Name to a list of (type, value).
        log: Gets every name asked. Optional.

    Returns:
        Callable: Answers a question.
    """
    def ask(data):
        """Answer.

        Args:
            data: The question.

        Returns:
            bytes: The answer.
        """
        num, name, _kind, end = dns.question(data)
        if log is not None:
            log.append(name)
        rows = table.get(name, [])
        body = b"".join(b"\xc0\x0c" + struct.pack("!HHI", t, 1, 300) + struct.pack("!H", len(v)) + v for t, v in ((t, socket.inet_aton(v) if t == 1 else enc(v)) for t, v in rows))
        return struct.pack("!HHHHHH", num, 0x8180, 1, len(rows), 0, 0) + data[12:end] + body
    return ask


def ips(data):
    """The addresses in an answer.

    Args:
        data: The answer.

    Returns:
        list: The addresses.
    """
    return [r[3] for r in dns.records(data) if r[0] in (1, 28)]


@pytest.fixture
def filt(tmp_path):
    """A filter with a small list and a pretended outside.

    Args:
        tmp_path: A folder.

    Returns:
        dns.Filter: The filter; ``asked`` lists what reached the outside, ``now`` is its clock.
    """
    asked, now = [], [1000.0]
    f = dns.Filter(tmp_path / "lists", outside({"good.example": [(1, "93.184.216.34")], "shop.example": [(5, "x.tracker.example"), (1, "5.6.7.8")], "evil.example": [(1, "192.168.1.1")], "nas.example": [(1, "192.168.1.9")]}, asked), clock=lambda: now[0])
    f.groups = {"ads and trackers": {"tracker.example", "ads.good.example"}}
    f.asked, f.now = asked, now
    return f


def test_ads_get_no_address_and_the_rest_works(filt):
    """A listed name and everything below it is blocked for IPv4 and IPv6; others are answered and kept.

    Args:
        filt: The filter.
    """
    assert ips(filt.answer(q("a.b.tracker.example"))) == ["0.0.0.0"] and ips(filt.answer(q("TRACKER.example", 28))) == ["::"]
    assert dns.records(filt.answer(q("tracker.example", 65))) == []
    got = filt.answer(q("good.example", num=42))
    assert ips(got) == ["93.184.216.34"] and got[:2] == b"\0\x2a" and filt.asked == ["good.example"]
    filt.now[0] += 100
    again = filt.answer(q("good.example", num=43))
    assert filt.asked == ["good.example"] and again[:2] == b"\0\x2b" and dns.records(again)[0][2] == 200, "from the cache, with a shorter lifetime"
    filt.now[0] += 300
    filt.answer(q("good.example"))
    assert len(filt.asked) == 2
    n = filt.take()
    assert n["count"]["asked"] == 6 and n["count"]["blocked"] == 3 and "good.example" not in str(n), "visited sites aren't written down"


def test_hidden_trackers_and_attacks_on_the_home_are_stopped(filt):
    """A tracker behind the site's own name is found, and an outside name may not point into the home.

    Args:
        filt: The filter.
    """
    assert ips(filt.answer(q("shop.example"))) == ["0.0.0.0"]
    assert filt.answer(q("evil.example"))[3] & 15 == 3
    filt.rule("allow", "nas.example")
    assert ips(filt.answer(q("nas.example"))) == ["192.168.1.9"]
    assert filt.answer(q("use-application-dns.net"))[3] & 15 == 3 and filt.answer(q("printer.lan"))[3] & 15 == 3
    assert "printer.lan" not in filt.asked


def test_strangers_get_silence(filt):
    """Only private networks are answered, and broken messages never raise.

    Args:
        filt: The filter.
    """
    assert filt.answer(q("good.example"), "8.8.8.8") == b"" and filt.answer(q("good.example"), "2001:db8::1") == b""
    assert filt.answer(q("good.example"), "100.101.2.3") and filt.answer(q("good.example"), "::ffff:192.168.1.5")
    import random
    r = random.Random(1)
    base = q("good.example")
    for _ in range(3000):
        b = bytearray(base[:r.randrange(len(base) + 1)])
        for _ in range(r.randrange(4)):
            if b:
                b[r.randrange(len(b))] = r.randrange(256)
        filt.answer(bytes(b))
    with pytest.raises(dns.Bad):
        dns.read_name(b"\xc0\x00", 0)


def test_your_own_rules_win(filt):
    """The more exact rule counts; pausing and leaving a device alone work; a cut-off device gets nothing.

    Args:
        filt: The filter.
    """
    assert filt.rule("allow", "https://www.tracker.example/x") == "tracker.example" and filt.verdict("a.tracker.example") == ("", "")
    filt.rule("block", "a.tracker.example")
    assert filt.verdict("a.tracker.example")[0] == "your own list"
    filt.rule("forget", "tracker.example")
    assert filt.verdict("b.tracker.example")[0]
    filt.paused = filt.now[0] + 60
    assert filt.verdict("b.tracker.example") == ("", "") and filt.verdict("a.tracker.example")[0]
    filt.paused = 0
    filt.free, filt.cut = {"10.0.0.2"}, {"10.0.0.3"}
    assert filt.verdict("b.tracker.example", "10.0.0.2") == ("", "") and ips(filt.answer(q("good.example"), "10.0.0.3")) == ["0.0.0.0"]
    assert filt.verdict("ctldl.windowsupdate.com") == ("", "")
    with pytest.raises(ValueError):
        filt.rule("block", "nonsense")


def test_lists_are_read_and_a_broken_one_is_not_used(filt):
    """All three forms are read, and a list that suddenly shrinks doesn't replace a good one.

    Args:
        filt: The filter.
    """
    assert dns.parse_list("# x\n0.0.0.0 a.example # y\n||b.example^\n*.c.example\nd.example\n!z\n127.0.0.1 localhost\n1.2.3.4\n") == {"a.example", "b.example", "c.example", "d.example"}
    good = "\n".join(f"n{i}.bad.example" for i in range(40)).encode()
    assert filt.refresh(["ads"], lambda url: good) == {} and filt.verdict("n3.bad.example")[0] == "ads and trackers"
    assert "ads" in filt.refresh(["ads"], lambda url: b"<html>sorry</html>") and filt.verdict("n3.bad.example")[0]
    assert filt.refresh(["nope"], lambda url: good) == {"nope": "unknown list"}


def test_it_answers_real_programs(filt):
    """Over the network, with UDP and TCP; an answer too long for UDP says so."""
    where = filt.start(["127.0.0.1"], 0)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(5)
            for name, want in (("good.example", ["93.184.216.34"]), ("tracker.example", ["0.0.0.0"])):
                s.sendto(q(name), where[0])
                assert ips(s.recv(4096)) == want
            filt.local["big.lan"] = "10.0.0.1"
            filt._ask = lambda d: outside({"long.example": [(1, "1.1.1.1")] * 60})(d)
            s.sendto(q("long.example"), where[0])
            cut = s.recv(4096)
            assert cut[2] & 2 and len(cut) < 100
        with socket.create_connection(where[0], 5) as t:
            for _ in range(2):
                m = q("long.example")
                t.sendall(struct.pack("!H", len(m)) + m)
                assert len(ips(dns._exact(t, struct.unpack("!H", dns._exact(t, 2))[0]))) == 60
    finally:
        filt.stop()
    with pytest.raises(OSError):
        socket.create_connection(where[0], 0.5)


def test_when_the_outside_is_down(filt):
    """An old answer is better than none; without one the failure is said, never asked in plain text.

    Args:
        filt: The filter.
    """
    filt.answer(q("good.example"))
    filt.now[0] += 5000

    def dead(data):
        """No connection.

        Args:
            data: The question.

        Raises:
            OSError: Always.
        """
        raise OSError("down")
    filt._ask = dead
    assert ips(filt.answer(q("good.example"))) == ["93.184.216.34"] and filt.answer(q("other.example"))[3] & 15 == 2


def test_questions_leave_the_house_encrypted(tmp_path):
    """DNS over TLS and over HTTPS both work, check the certificate, keep the connection, and fall back.

    Args:
        tmp_path: A folder.
    """
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    key = ec.generate_private_key(ec.SECP256R1())
    who, now = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "dns.test")]), datetime.now(timezone.utc)
    cert = x509.CertificateBuilder().subject_name(who).issuer_name(who).public_key(key.public_key()).serial_number(1).not_valid_before(now - timedelta(days=1)).not_valid_after(now + timedelta(days=1)).add_extension(x509.SubjectAlternativeName([x509.DNSName("dns.test")]), False).add_extension(x509.BasicConstraints(True, None), True).sign(key, hashes.SHA256())
    (tmp_path / "c.pem").write_bytes(cert.public_bytes(serialization.Encoding.PEM) + key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(tmp_path / "c.pem")
    answer, joined = outside({"good.example": [(1, "9.8.7.6")]}), {"tls": 0, "https": 0}
    listen = {k: socket.create_server(("127.0.0.1", 0)) for k in joined}

    def serve(kind):
        """A resolver.

        Args:
            kind: ``tls`` or ``https``.
        """
        def talk(c):
            """One connection.

            Args:
                c: The connection.
            """
            try:
                with ctx.wrap_socket(c, server_side=True) as s:
                    joined[kind] += 1
                    while True:
                        if kind == "tls":
                            m = dns._exact(s, struct.unpack("!H", dns._exact(s, 2))[0])
                            r = answer(m)
                            s.sendall(struct.pack("!H", len(r)) + r)
                        else:
                            head = b""
                            while not head.endswith(b"\r\n\r\n"):
                                head += dns._exact(s, 1)
                            m = dns._exact(s, int(re.search(rb"Content-Length: (\d+)", head)[1]))
                            r = answer(m)
                            s.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(r) + r)
            except OSError:
                pass
        while True:
            try:
                c, _ = listen[kind].accept()
            except OSError:
                return
            threading.Thread(target=talk, args=(c,), daemon=True).start()
    for k in joined:
        threading.Thread(target=serve, args=(k,), daemon=True).start()
    trust = ssl.create_default_context(cafile=str(tmp_path / "c.pem"))
    at = {k: (k, "127.0.0.1", listen[k].getsockname()[1], "dns.test") for k in joined}
    up = dns.Upstream([at["tls"]], trust)
    assert ips(up(q("good.example"))) == ips(up(q("good.example", num=9))) == ["9.8.7.6"] and joined["tls"] == 1
    assert ips(dns.Upstream([("tls", "127.0.0.1", 1, "dns.test"), at["https"]], trust, wait=1)(q("good.example"))) == ["9.8.7.6"] and joined["https"] == 1
    with pytest.raises(OSError):
        dns.Upstream([(*at["tls"][:3], "someone.else")], trust)(q("good.example"))
    with pytest.raises(OSError):
        dns.Upstream([at["tls"]])(q("good.example"))
    for s in listen.values():
        s.close()


# -- the network, the private network, malware ---------------------------------------------------------------------------
def test_reading_the_systems_tables():
    """Windows, Linux and macOS tables are understood, and groups aren't devices."""
    win = "Interface: 192.168.1.10 --- 0xb\n  Internet Address      Physical Address      Type\n  192.168.1.1           a4-b1-c2-d3-e4-f5     dynamic\n  224.0.0.22            01-00-5e-00-00-16     static\n  192.168.1.255         ff-ff-ff-ff-ff-ff     static\n"
    assert net.parse_neighbours(win) == {"192.168.1.1": "a4:b1:c2:d3:e4:f5"}
    assert net.parse_neighbours("? (192.168.1.7) at 8:0:27:1:2:3 on en0 ifscope [ethernet]\n192.168.1.8 dev wlan0 lladdr 02:11:22:33:44:55 REACHABLE\n192.168.1.9 dev wlan0  FAILED") == {"192.168.1.7": "08:00:27:01:02:03", "192.168.1.8": "02:11:22:33:44:55"}
    assert net.random_address("02:11:22:33:44:55") and not net.random_address("a4:b1:c2:d3:e4:f5")
    w = net.parse_wifi("    SSID                   : Home\n    BSSID                  : a4\n    Authentication         : WPA2-Personal\n")
    assert w == {"name": "Home", "lock": "WPA2-Personal", "good": True}
    assert net.parse_wifi("    SSID : Cafe\n    Authentication : Open\n")["good"] is False and net.parse_wifi("no:x:WPA2\nyes:My\\:net:WPA3")["name"] == "My:net" and net.parse_wifi("") == {}


def test_doors_are_only_tried_at_home():
    """An address outside the home network is never touched."""
    import ipaddress
    s = socket.create_server(("127.0.0.1", 0))
    port = s.getsockname()[1]
    try:
        assert net.doors(["127.0.0.1"], ipaddress.ip_network("127.0.0.0/8"), which=[port]) == {"127.0.0.1": [port]}
        assert net.doors(["127.0.0.1"], ipaddress.ip_network("192.168.1.0/24"), which=[port]) == {}
    finally:
        s.close()


def test_the_private_network(tmp_path):
    """Keys fit together, a device's private key isn't kept, files are only yours, and a removed device is gone.

    Args:
        tmp_path: A folder.
    """
    import base64

    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
    v = Vpn(tmp_path / "vpn", run=lambda t: {}, system="linux")
    with pytest.raises(VpnError):
        v.add("phone")
    v.set_up("home.example.org")
    conf = v.add("OnePlus 13R")
    get = lambda k: re.search(rf"^{k} = (.+)$", conf, re.M)[1]  # noqa: E731
    k = X25519PrivateKey.from_private_bytes(base64.b64decode(get("PrivateKey")))
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    server = v.conf.read_text(encoding="utf-8")
    assert base64.b64encode(k.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode() in server and get("PresharedKey") in server
    assert get("PublicKey") == v.state()["public"] and get("Endpoint") == "home.example.org:51820" and get("AllowedIPs") == "10.77.0.1/32"
    assert get("PrivateKey") not in "".join(f.read_text(encoding="utf-8") for f in (tmp_path / "vpn").iterdir())
    if os.name == "posix":
        assert all(f.stat().st_mode & 0o77 == 0 for f in (tmp_path / "vpn").iterdir())
    assert "0.0.0.0/0" in v.add("tablet", "all")
    with pytest.raises(VpnError):
        v.add("oneplus 13r")
    assert v.remove("oneplus 13r") == "OnePlus 13R" and "OnePlus" not in v.conf.read_text(encoding="utf-8")
    assert v.set_up("other.example")["public"] == v.state()["public"], "setting it up again keeps the keys"


def test_what_starts_by_itself_is_judged():
    """Normal programs pass; the usual tricks don't."""
    ok = {"where": "sign-in", "name": "OneDrive", "command": "\"C:\\Users\\a\\AppData\\Local\\Microsoft\\OneDrive\\OneDrive.exe\" /background", "path": "C:\\Users\\a\\AppData\\Local\\Microsoft\\OneDrive\\OneDrive.exe", "there": True, "signed": "Valid"}
    assert malware.judge(ok) == [] and malware.judge({**ok, "signed": "NotSigned"}) == []
    assert malware.judge({**ok, "command": "powershell -w hidden -enc " + "A" * 60, "path": "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe"})
    assert malware.judge({**ok, "path": "C:\\Users\\a\\AppData\\Local\\Temp\\x.exe", "signed": "NotSigned"})[-1] == "nobody signed it"
    assert malware.judge({**ok, "where": "hidden WMI start"}) and malware.judge({**ok, "signed": "HashMismatch"})
    assert malware.mark({**ok, "command": "x 1.2.3"}) == malware.mark({**ok, "command": "x 1.2.4"}) != malware.mark({**ok, "command": "y"})


def test_files_and_quarantine(tmp_path):
    """A program that calls itself a document is noticed; quarantine changes every byte and gives the file back unchanged.

    Args:
        tmp_path: A folder.
    """
    f = tmp_path / "invoice.pdf"
    f.write_bytes(b"MZ" + os.urandom(3000))
    assert "calls itself .pdf" in malware.look_at(f, system="linux")["odd"][0]
    seen = malware.look_at(f, run=lambda t: {"signed": "NotSigned", "by": "", "from": "http://x", "scan": 2}, system="windows")
    assert seen["bad"]
    box, was = malware.Quarantine(tmp_path / "q"), f.read_bytes()
    note = box.put(f)
    held = (tmp_path / "q" / "1.held").read_bytes()
    assert not f.exists() and held[:2] != b"MZ" and len(held) == len(was) and box.files()[0]["path"] == str(f)
    f.write_text("another", encoding="utf-8")
    with pytest.raises(ValueError):
        box.back(note["id"])
    f.unlink()
    box.back(note["id"])
    assert f.read_bytes() == was and not box.files()
    with pytest.raises(ValueError):
        box.put(ROOT / "main.py")
    with pytest.raises(ValueError):
        box.put(Path("/etc/passwd"))


# -- the module ----------------------------------------------------------------------------------------------------------
class Hub:
    """A device hub with a computer and a phone."""

    def __init__(self, companion=None):
        """Create it.

        Args:
            companion: Carries out ``security`` errands. Optional.
        """
        D = lambda **k: SimpleNamespace(online=lambda now: True, **k)  # noqa: E731
        self.rows = [D(id="pc1", name="Work desktop", kind="desktop", platform="Windows", companion=True, info={"actions": ["security"]}), D(id="ph1", name="OnePlus 13R", kind="phone", platform="Android", companion=False, info={})]
        self.companion, self.asked = companion, []

    def devices(self):
        """All devices.

        Returns:
            list: The devices.
        """
        return self.rows

    def get(self, id):
        """One device.

        Args:
            id: Its id.

        Returns:
            Any: The device.
        """
        return next((d for d in self.rows if d.id == id), None)

    def match(self, words, companion=False):
        """Find devices.

        Args:
            words: The words.
            companion: Unused.

        Returns:
            list: The hits.
        """
        w = words.lower()
        return [d for d in self.rows if w in d.name.lower() or w == d.kind]

    def ask(self, device, action, args=None, wait=20.0, keep=120.0):
        """Give an errand.

        Args:
            device: The device.
            action: What.
            args: Details.
            wait: Unused.
            keep: Unused.

        Returns:
            dict: The result.
        """
        self.asked.append((device.id, action, args))
        try:
            return {"state": "done", "result": self.companion(args)}
        except OSError as exc:
            return {"state": "failed", "result": {"text": str(exc)}}


@pytest.fixture
def soteria(tmp_path, linux, filt, monkeypatch):
    """Soteria with the harmless list, a pretended network and no outside.

    Args:
        tmp_path: A folder.
        linux: The harmless list.
        filt: The filter.
        monkeypatch: Swaps the network.

    Returns:
        SoteriaEngine: The module; ``said`` lists its alerts and ``home`` is the network.
    """
    e = SoteriaEngine({"data_dir": str(tmp_path / "d"), "filter": {"port": 0}}, Book(str(tmp_path / "book.db")), linux.shield, filt, Vpn(tmp_path / "vpn", run=lambda t: {}, system="linux"))
    filt._who = e.lasting
    e.said, e.home = [], {"192.168.1.1": "a4:b1:c2:d3:e4:01", "192.168.1.10": "a4:b1:c2:d3:e4:10"}
    e.events = SimpleNamespace(publish=lambda name, p: e.said.append((p["urgency"], p["text"])))
    monkeypatch.setattr(net, "neighbours", lambda n=None, sweep=True: dict(e.home))
    monkeypatch.setattr(net, "gateway", lambda: "192.168.1.1")
    monkeypatch.setattr(net, "address", lambda: "192.168.1.10")
    import ipaddress
    monkeypatch.setattr(net, "network", lambda own="": ipaddress.ip_network("192.168.1.0/24"))
    monkeypatch.setattr(net, "wifi", lambda: {"name": "Home", "lock": "WPA2-Personal", "good": True})
    monkeypatch.setattr(net, "upnp", lambda wait=2.0: [])
    monkeypatch.setattr(net, "doors", lambda a, n=None, **k: {})
    monkeypatch.setattr(e, "addresses", lambda: ["127.0.0.1"])
    e.devices = Hub()
    yield e
    e.stop()


def ask(e, text, **more):
    """Say something to Soteria.

    Args:
        e: The module.
        text: The words.
        **more: Entities, for a confirmed request.

    Returns:
        dict: The reply.
    """
    hit = SKILLS.match(text)
    assert hit, text
    return e.handle(hit[0].intent.removeprefix("soteria_"), {"raw_query": text, **more}, {})


def yes(e, reply):
    """Say yes to a question.

    Args:
        e: The module.
        reply: The question.

    Returns:
        dict: The next reply.
    """
    assert reply.get("needs_confirmation"), reply
    return e.handle(reply["confirm_intent"].removeprefix("soteria_"), {"raw_query": "yes", **reply["confirm_entities"]}, {})


def test_nothing_changes_before_a_yes(soteria, linux):
    """Checking and planning change nothing, a made-up yes doesn't count, the real one works once, and it can be undone.

    Args:
        soteria: The module.
        linux: The harmless list.
    """
    r = ask(soteria, "check the security of my laptop")
    assert "The easy one is on" in r["response"] and "Turn the knob" in r["response"] and r["data"]["score"] == 0
    plan = ask(soteria, "secure my laptop")
    assert "The easy one is on (It hums)" in plan["response"] and "strict" not in plan["response"].lower() and linux.at.read_text(encoding="utf-8") == "off"
    assert "The strict one" in ask(soteria, "secure my laptop to the maximum")["response"]
    forged = soteria.handle("secure", {"raw_query": "secure my laptop", "id": HERE, "ids": "t.easy", "sure": "abc"}, {})
    assert forged.get("needs_confirmation") and linux.at.read_text(encoding="utf-8") == "off"
    done = yes(soteria, plan)
    assert "1 setting on this computer is safer now" in done["response"] and linux.at.read_text(encoding="utf-8") == "on"
    assert yes(soteria, plan).get("needs_confirmation") or "nothing left" in yes(soteria, plan)["response"]
    assert "The easy one is on" in ask(soteria, "show security changes")["response"]
    assert "put back" in yes(soteria, ask(soteria, "undo soteria's changes"))["response"] and linux.at.read_text(encoding="utf-8") == "off"
    with_not = ask(soteria, "secure my laptop to the maximum except the easy one")
    assert with_not["confirm_entities"]["ids"] == "t.strict"
    assert "haven't changed anything" in ask(soteria, "secure my laptop except the moon")["response"]


@pytest.mark.parametrize("text", ["secure my laptop", "undo security change 1", "block ads on my wifi", "turn off the ad blocker", "set up my vpn", "add my phone to the vpn", "watch my network", "cut off the TV from the internet", "quarantine setup.exe"])
def test_a_lost_phone_cant_switch_protection_off(soteria, text):
    """From another device or Telegram nothing is changed; looking works.

    Args:
        soteria: The module.
        text: The request.
    """
    for origin in ("web", "telegram"):
        with request_from(origin):
            r = ask(soteria, text)
            assert not r.get("needs_confirmation") and "at the computer I run on" in r["response"]
            assert "The easy one" in ask(soteria, "check the security of my laptop")["response"]


def test_another_computer_is_asked_there_too(soteria, tmp_path, monkeypatch, sh):
    """The real companion carries it out with its own list, only after the person there said yes, and undoes it from its own record.

    Args:
        soteria: The module.
        tmp_path: A folder.
        monkeypatch: Swaps the question on the screen.
        sh: The shell.
    """
    sys.path.insert(0, str(ROOT / "companion"))
    import hestia_companion as c
    home, target = tmp_path / "other", tmp_path / "remote"
    p = target.as_posix()
    home.mkdir()
    target.write_text("off", encoding="utf-8")
    monkeypatch.setattr(c, "HOME", home)
    monkeypatch.setattr(c, "TERMUX", False)
    soteria.devices = Hub(c.security)
    from core import device_words
    monkeypatch.setattr(device_words, "_names", [("work desktop", "desktop", True)])
    assert "allow security" in ask(soteria, "check the security of my work desktop")["response"]
    text = (ROOT / "core" / "shield.py").read_text(encoding="utf-8")
    fake = f"\nLINUX = (Check('t.easy', 'The screen locks by itself', 'software', 'w', 'cat \"{p}\"', '^on$', 'printf on > \"{p}\"', 'printf off > \"{p}\"', admin=False),)\n"
    text = text.replace("\ndef _sh(", fake + "\ndef _sh(", 1).replace('self.system = system or {', 'self.system = "linux" or {')

    class Net:
        """The hub as the companion sees it."""

        def call(self, path):
            """Fetch the list.

            Args:
                path: Where from.

            Returns:
                Any: The open file.
            """
            import io
            assert path == "/api/device/shield.py"
            return io.BytesIO(text.encode())
    assert "asked here before every change" in c.get_shield(Net())
    asked = []
    monkeypatch.setattr(c, "permitted", lambda what: asked.append(what) or len(asked) > 1)
    plan = ask(soteria, "secure my work desktop")
    assert "The person at Work desktop is asked too" in plan["response"]
    assert "said no" in yes(soteria, plan)["response"] and target.read_text(encoding="utf-8") == "off" and "The screen locks" in asked[0]
    r = yes(soteria, ask(soteria, "secure my work desktop"))
    assert target.read_text(encoding="utf-8") == "on", r
    assert yes(soteria, ask(soteria, "undo soteria's changes on my work desktop")) and target.read_text(encoding="utf-8") == "off" and len(asked) == 3
    with pytest.raises(OSError):
        c.security({"do": "fix", "ids": ["rm -rf /"]})


def test_a_phone_is_guided_and_ticked_off(soteria):
    """No setting is promised for a phone; ticking a point counts, and a new finding takes the tick away.

    Args:
        soteria: The module.
    """
    r = ask(soteria, "secure my phone")
    assert "No program may change these settings on OnePlus 13R" in r["response"] and not r.get("needs_confirmation")
    assert soteria.report("ph1")["score"] is None
    soteria.tick("ph1", "lock")
    assert soteria.report("ph1")["score"] > 0
    ph = soteria.devices.rows[1]
    ph.companion, ph.info = True, {"actions": ["security"]}
    found = ["Teleprompter"]
    soteria.devices.companion = lambda a: {"system": "android", "checks": [{"id": "lock", "state": "ok", "value": ""}, {"id": "access", "state": "open", "value": found[0]}, {"id": "bogus", "state": "ok"}]}
    row = lambda: next(x for x in soteria.look("ph1")["rows"] if x["id"] == "access")  # noqa: E731
    assert row()["state"] == "open"
    soteria.tick("ph1", "access")
    assert row()["state"] == "ok"
    found[0] = "Teleprompter, Flash Player"
    assert row()["state"] == "open"
    assert guide.points("tablet", "iPadOS")[0] == "apple" and guide.points("tv")[0] == "tv"


def test_the_filter_in_words(soteria, monkeypatch):
    """Switching it on asks first; then rules, pausing, numbers and switching off work.

    Args:
        soteria: The module.
        monkeypatch: Swaps the download.
    """
    f = soteria.filter
    monkeypatch.setattr(dns, "_download", lambda url: "\n".join(f"a{i}.tracker.example" for i in range(30)).encode())
    q1 = ask(soteria, "block ads on my wifi")
    assert "download" in q1["response"] and "YouTube" in q1["response"] and not f.where
    port = {"n": 0}
    real = f.start
    monkeypatch.setattr(f, "start", lambda a, p=53: real(a, port["n"]))
    on = yes(soteria, q1)
    assert f.where and "192.168.1.10" in on["response"] and "http://192.168.1.1" in on["response"], on
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.settimeout(5)
        s.sendto(q("a1.tracker.example"), f.where[0])
        assert ips(s.recv(999)) == ["0.0.0.0"]
    n = ask(soteria, "what have you blocked today")
    assert n["data"]["blocked"] == 1 and "a1.tracker.example" in n["response"]
    assert "Yes." in ask(soteria, "why is a1.tracker.example blocked")["response"]
    ask(soteria, "unblock a1.tracker.example")
    assert f.verdict("a1.tracker.example") == ("", "") and soteria.store.all("allow")
    assert "10 minutes" in ask(soteria, "pause the ad blocker for 10 minutes")["response"] and f.paused > time.time()
    assert "blocks again" in ask(soteria, "resume the ad blocker")["response"]
    soteria.see_network()
    soteria.home["192.168.1.7"] = "a4:b1:c2:d3:e4:07"
    soteria.see_network()
    assert "TV" in ask(soteria, "192.168.1.7 is the TV")["response"]
    yes(soteria, ask(soteria, "cut off the TV from the internet"))
    assert f.cut == {"a4:b1:c2:d3:e4:07"}
    ask(soteria, "let the TV back on the internet")
    assert not f.cut
    assert "whole home" in ask(soteria, "cut off 192.168.1.1 from the internet")["response"]
    off = ask(soteria, "turn off the ad blocker")
    assert f.where and "back to automatic" in yes(soteria, off)["response"] and not f.where and soteria.setting("filter") is False


def test_the_private_network_in_words(soteria, monkeypatch):
    """It says when WireGuard is missing, asks before everything, and shows a new key only for a while.

    Args:
        soteria: The module.
        monkeypatch: Swaps WireGuard.
    """
    monkeypatch.setattr(Vpn, "program", staticmethod(lambda windows: ""))
    assert "isn't installed" in ask(soteria, "set up my vpn")["response"]
    monkeypatch.setattr(Vpn, "program", staticmethod(lambda windows: "wg-quick"))
    monkeypatch.setattr(net, "outside", lambda get=None: "203.0.113.5")
    r = ask(soteria, "set up my vpn")
    assert "api.ipify.org" in r["response"] and not soteria.vpn.state()
    r = yes(soteria, r)
    assert "203.0.113.5" in r["response"] and "CGNAT" in r["response"] and soteria.vpn.state()["on"]
    r = yes(soteria, ask(soteria, "add my phone to the vpn"))
    assert soteria.shown["name"] == "phone" and "PrivateKey" in soteria.shown["conf"] and "PrivateKey" not in json.dumps(r)
    soteria.shown["until"] = 0
    soteria.background()
    assert soteria.shown == {}
    assert "phone" in ask(soteria, "vpn status")["response"]
    yes(soteria, ask(soteria, "remove my phone from the vpn"))
    assert not soteria.vpn.state()["peers"]


def test_the_watch_speaks_up(soteria, linux, monkeypatch):
    """A new device, a swapped router, weaker protection and a new autostart are reported; a quiet home isn't.

    Args:
        soteria: The module.
        linux: The harmless list.
        monkeypatch: Swaps the autostarts.
    """
    soteria.watch()
    soteria.watch()
    assert soteria.said == []
    soteria.home["192.168.1.66"] = "02:00:00:00:00:66"
    soteria.watch()
    assert "192.168.1.66" in soteria.said[-1][1] and "hides its real address" in soteria.said[-1][1]
    soteria.home["192.168.1.1"] = "de:ad:be:ef:00:01"
    soteria.watch()
    assert soteria.said[-1][0] == "urgent" and "posing as your router" in soteria.said[-1][1]
    linux.at.write_text("on", encoding="utf-8")
    soteria.look(HERE)
    linux.at.write_text("off", encoding="utf-8")
    n = len(soteria.said)
    soteria._compare()
    soteria._compare()
    assert len(soteria.said) == n + 1 and "The easy one is on" in soteria.said[-1][1]
    rows = [{"where": "sign-in", "name": "A", "command": "a", "path": "/a", "by": "", "odd": []}]
    monkeypatch.setattr(malware, "autostarts", lambda *a: rows)
    soteria._new_starts()
    rows.append({"where": "sign-in", "name": "B", "command": "b", "path": "/tmp/b", "by": "", "odd": ["it lies in a folder for temporary or downloaded files"]})
    soteria._new_starts()
    soteria._new_starts()
    assert len(soteria.said) == n + 2 and soteria.said[-1][0] == "urgent"


def test_a_new_device_is_offered_a_check(soteria):
    """Joining offers a look and does nothing else.

    Args:
        soteria: The module.
    """
    soteria.joined(SimpleNamespace(name="iPad", kind="tablet"))
    assert "check the security of iPad" in soteria.said[-1][1] and soteria.devices.asked == []


def test_slow_changes_report_later(soteria):
    """Work that waits for a question on the screen goes on, and its result is told once.

    Args:
        soteria: The module.
    """
    go = threading.Event()
    assert soteria.in_time(lambda: go.wait(5), lambda r: "Finished.", wait=0.05) is None
    go.set()
    for _ in range(100):
        if soteria.said:
            break
        time.sleep(0.02)
    assert soteria.said == [("normal", "Finished.")]
    with pytest.raises(ValueError):
        soteria.in_time(lambda: 1 / 0, str)


def test_the_home_network_has_a_score(soteria):
    """What can be measured is, the rest is ticked.

    Args:
        soteria: The module.
    """
    r = soteria.look(HOME)
    s = {x["id"]: x["state"] for x in r["rows"]}
    assert s["wifi"] == s["upnp"] == s["doors"] == "ok" and s["filter"] == "open" and s["password"] == "ask" and 0 < r["score"] < 100


def test_phrases_find_their_ability():
    """Everyday sentences reach the right ability, and others don't."""
    for text, want in {"how secure is my phone": "check", "am i safe": "status", "make my laptop unhackable": "secure", "stop windows from spying on me": "secure", "turn off windows telemetry": "secure", "who is on my wifi": "network", "scan my network": "network",
                       "how do i set up my router": "router", "is setup.exe safe": "file", "do i have a virus": "malware", "who is tracking me": "blocked", "enable the ad blocker": "filter", "block facebook.com": "site", "is my vpn on": "vpn"}.items():
        hit = SKILLS.match(text)
        assert hit and hit[0].intent == f"soteria_{want}", (text, hit)
    for text in ("protect my essay", "secure the contract", "check how safe the bridge design is", "make dinner safe", "block out friday for the thesis", "is paris safe", "remove ads from the magazine plan"):
        assert SKILLS.match(text) is None, text


# -- the page ------------------------------------------------------------------------------------------------------------
@pytest.fixture
def page(soteria, tmp_path):
    """The page's addresses.

    Args:
        soteria: The module.
        tmp_path: A folder.

    Returns:
        SimpleNamespace: ``client`` and the module.
    """
    from flask import Flask

    from core.soteria_web import register
    ui = SimpleNamespace(app=Flask("t", template_folder=str(ROOT / "templates")), devices=None, soteria=soteria, host="127.0.0.1")
    register(ui)
    return SimpleNamespace(client=ui.app.test_client(), ui=ui, soteria=soteria)


def test_the_page_changes_only_from_this_computer(page, linux):
    """Here a button works; from another address looking works, changing doesn't, and a private key is never sent.

    Args:
        page: The page.
        linux: The harmless list.
    """
    c, far = page.client, {"REMOTE_ADDR": "192.168.1.50"}
    assert c.get("/soteria").status_code == 200
    assert c.post("/api/soteria", json={"do": "look", "device": "here"}).get_json()["report"]["score"] == 0
    r = c.post("/api/soteria", json={"do": "fix", "device": "here", "ids": ["t.easy"]}, environ_base=far)
    assert r.status_code == 400 and linux.at.read_text(encoding="utf-8") == "off"
    assert c.post("/api/soteria", json={"do": "look", "device": "here"}, environ_base=far).status_code == 200
    assert c.post("/api/soteria", json={"do": "fix", "device": "here", "ids": ["t.easy"]}).get_json()["result"][0]["ok"] and linux.at.read_text(encoding="utf-8") == "on"
    n = c.get("/api/soteria").get_json()["changes"][0]["id"]
    assert c.post("/api/soteria", json={"do": "undo", "numbers": [n]}).get_json()["result"][0]["done"] and linux.at.read_text(encoding="utf-8") == "off"
    page.soteria.shown = {"name": "phone", "conf": "[Interface]\nPrivateKey = secret", "until": time.time() + 60}
    assert "secret" in c.get("/api/soteria").get_data(as_text=True) and "secret" not in c.get("/api/soteria", environ_base=far).get_data(as_text=True)
    for bad in ({"do": "nonsense"}, {"do": "fix"}, {"do": "tick", "device": "here", "id": "t.easy"}, {"do": "site", "rule": "allow", "site": "x"}, {"do": "undo", "numbers": ["a"]}, {"do": "release", "id": 9}):
        assert c.post("/api/soteria", json=bad).status_code == 400, bad
    assert c.post("/api/soteria", data="x").status_code == 415
    page.ui.soteria = None
    assert c.get("/api/soteria").status_code == 404


def test_what_it_tells_you_to_say_is_understood():
    """Every phrase that Soteria suggests, for itself or for Tethys, does something."""
    from core import device_words
    from modules.tethys.route import understand
    n, old = 0, device_words._names
    device_words._names = [("sample", "laptop", True)]
    try:
        for f in ("core/shield.py", "core/soteria_web.py", "modules/soteria/skills.py", "modules/soteria/engine.py", "modules/soteria/vpn.py", "modules/soteria/guide.py", "modules/soteria/fortress.py", "modules/soteria/fortress_skills.py", "modules/soteria/identity.py", "modules/soteria/care.py", "modules/soteria/bubble.py"):
            text = (ROOT / f).read_text(encoding="utf-8")
            for m in re.finditer(r'(?:[Ss]ay|name with|who with|ask|then|to me:|started? with) \\"([^"]+?)\\"(?= ?(to Tethys)?)', text):
                say = m[1].replace("\\\\", "\\")
                if "{'" in say or say != say.strip() or say.endswith(" is") or say in ("{r['say']}", "quarantine", "except", "to the maximum", "undo security change", "check the security of"):
                    continue
                say = re.sub(r"\{nameless\[0\]\}|\{r\['ip'\]\}", "192.168.1.7", say)
                say = re.sub(r"\{[^}]*\}", "lockdown" if "{words}" in say else "sample.example" if re.search("block|shred|link", say) else "sample", say)
                hit = understand(say) if m[2] else SKILLS.match(say)
                assert hit is not None, (f, say, m[2])
                n += 1
    finally:
        device_words._names = old
    assert n > 25


# -- the web pages -------------------------------------------------------------------------------------------------------
def test_no_page_loads_anything_from_outside():
    """Fonts, charts and pictures come from this computer, and every file a page names is there."""
    for f in [*(ROOT / "templates").glob("*.html"), *(ROOT / "static").glob("*.css"), *(ROOT / "static").glob("*.js")]:
        text = f.read_text(encoding="utf-8")
        assert not re.search(r"""(?:src|href)\s*=\s*['"]https?://|url\(['"]?https?://|@import|\.src = ['"]https?://""", text), f.name
        for path in re.findall(r"""['"(](/static/[\w./-]+\.\w+)""", text):
            assert (ROOT / path.lstrip("/")).is_file(), (f.name, path)


def test_every_section_can_be_reached():
    """The sidebar and the jump list know the same places, and each section and page exists."""
    text = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")
    nav = text[text.index('<nav class="nav"'):text.index("</nav>")]
    side = re.findall(r'data-section="(\w+)"', nav) + re.findall(r'href="(/\w+)"', nav)
    jump = text[text.index("const CMDK_ITEMS"):]
    jump = re.findall(r"(?:section|href): '([/\w]+)'", jump[:jump.index("];")])
    assert set(side) == set(jump) and len(side) == len(jump) and len(set(side)) == len(side)
    sections = set(re.findall(r'<section id="(\w+)"', text))
    assert {s for s in side if s[0] != "/"} == sections
    assert all((ROOT / "templates" / f"{s[1:]}.html").is_file() for s in side if s[0] == "/")


def test_the_abilities_page_is_complete():
    """Every module is there with sentences, and one that doesn't run says so."""
    from core.abilities import catalogue
    from modules.hecate.intent_registry import INTENT_MODULE_MAP
    rows = catalogue({"core", "soteria"})
    assert {r["key"] for r in rows} == set(INTENT_MODULE_MAP.values()) and all(r["about"] and r["abilities"] for r in rows)
    assert [r["key"] for r in rows if r["on"]] == ["core", "soteria"]
    say = {a["id"]: a for r in rows for a in r["abilities"]}
    assert say["soteria_secure"]["asks"] == "changes" and say["soteria_status"]["asks"] == ""


def test_today_shows_safety_devices_house_trip_and_work(soteria):
    """Each new card has its data; a house without an address isn't shown and a slow one doesn't hold up the page.

    Args:
        soteria: The module.
    """
    from datetime import date

    from core import web_dashboard as w
    ui = SimpleNamespace(soteria=soteria)
    assert w._protection(ui) == {"scores": [], "filter": "off", "blocked": 0}
    soteria.look(HERE)
    soteria.set("filter", True)
    p = w._protection(ui)
    assert p["scores"] == [{"name": "This computer", "score": 0}] and p["filter"] == "broken"
    now = time.time()
    D = lambda n, on, **i: SimpleNamespace(name=n, online=lambda t: on, info=i, seen=now)  # noqa: E731
    ui.devices = SimpleNamespace(devices=lambda: [D("TV", False), D("Phone", True, battery=15, charging=0)])
    assert [d["name"] for d in w._devices(ui)] == ["Phone", "TV"] and w._devices(ui)[0]["battery"] == 15
    house = {"rooms": {"Hall": [{"on": True}, {"on": False}]}, "energy": {"today": 3.2}, "offline": ["Fan"]}
    ui.aeolus = SimpleNamespace(hubs={"home": SimpleNamespace(urls=[])}, dashboard_data=lambda: house)
    assert w._house(ui) is None
    ui.aeolus.hubs["home"].urls = ["http://ha"]
    assert w._house(ui) == {"on": 1, "kwh": 3.2, "offline": 1}
    ui.aeolus.dashboard_data = lambda: time.sleep(6)
    began = time.time()
    assert "didn't answer" in w._house(ui)["error"] and time.time() - began < 4.5
    T = lambda n, a, b, s="planned": {"name": n, "starts": a, "ends": b, "status": s}  # noqa: E731
    ui.charon = SimpleNamespace(store=SimpleNamespace(rows=lambda *a, **k: [T("Old", "2026-01-01", "2026-01-05"), T("Off", "2026-12-28", "", "cancelled"), T("Goa", "2027-01-05", "2027-01-09"), T("Someday", "", "")]))
    assert w._trip(ui, date(2026, 12, 26)) == {"name": "Goa", "days": 10, "ends": "2027-01-09"}


def test_a_port_reserved_on_tcp_is_passed_over(filt, monkeypatch):
    """Windows reserves some ports for TCP only; when the free UDP port is one, another is picked."""
    tries = []

    class Reserved(socket.socket):
        def bind(self, address):
            if self.type == socket.SOCK_STREAM:
                tries.append(address)
                if len(tries) == 1:
                    raise PermissionError(10013, "reserved")
            return super().bind(address)

    monkeypatch.setattr(dns.socket, "socket", Reserved)
    try:
        where = filt.start(["127.0.0.1"], 0)
        assert len(tries) == 2 and where == [("127.0.0.1", tries[1][1])]
    finally:
        filt.stop()
