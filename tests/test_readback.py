"""Step 9: every changing Windows operation has a read-back or a manual step, and the read-backs tell right from wrong in a real PowerShell."""
import base64
import json
import os
import shutil
import subprocess

import pytest

from modules.tethys import readback
from modules.tethys.catalog import CATALOG, READ, Op, Step
from modules.tethys.engine import TethysEngine
from modules.tethys.runner import build
from modules.tethys.store import TethysStore

CHANGES = [o for o in CATALOG.values() if o.risk != READ]
PWSH = os.environ.get("HESTIA_PWSH") or shutil.which("pwsh") or shutil.which("powershell")
real = pytest.mark.skipif(not PWSH, reason="needs PowerShell")
NO_WAIT = (0,)

#: Stands in for the registry on every system, so nothing real is touched.
FAKE_REGISTRY = r"""
$global:World = @{}
function RegKey($p, $n) { ("$p|$(RegName $n)" -replace '^HKCU\\', 'HKEY_CURRENT_USER\' -replace '^HKLM\\', 'HKEY_LOCAL_MACHINE\').ToLower() }
function RegGet($p, $n) { $k = RegKey $p $n; if ($global:World.ContainsKey($k)) { [pscustomobject]@{ path = $p; name = $n; exists = $true; value = $global:World[$k][0]; kind = $global:World[$k][1] } } else { [pscustomobject]@{ path = $p; name = $n; exists = $false; value = $null; kind = '' } } }
function RegSet($p, $n, $v, $kind) { if (-not $global:Deaf) { $global:World[(RegKey $p $n)] = @($v, $kind) }; $global:RegDone += , [pscustomobject]@{ path = $p; name = $n; value = $v } }
"""


def run(script, params=None, setup="", **kw):
    """Run the complete program for an operation in a real PowerShell.

    Args:
        script: The operation's script.
        params: Its values.
        setup: PowerShell put after the helpers, such as stand-ins for Windows commands.
        **kw: As for ``build``.

    Returns:
        dict: The result, as Tethys gets it.
    """
    full = build(script, params or {}, waits=NO_WAIT, **kw)
    mark = "$P = [Text.Encoding]"
    assert mark in full
    full = full.replace(mark, setup + "\n" + mark, 1) + "\n$J"
    code = base64.b64encode(full.encode("utf-16-le")).decode()
    if len(code) < 30000:
        args = [PWSH, "-NoProfile", "-NonInteractive", "-EncodedCommand", code]
        done = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", timeout=120)
    else:
        done = subprocess.run([PWSH, "-NoProfile", "-NonInteractive", "-Command", "-"], input=full, capture_output=True, text=True, encoding="utf-8", timeout=120)
    lines = [x for x in done.stdout.splitlines() if x.startswith("{")]
    assert lines, done.stdout[-500:] + done.stderr[-1500:]
    return json.loads(lines[-1])


def test_every_change_has_a_check_or_a_manual_step():
    """None of the changing operations is left without an answer to "did it work"."""
    assert len(CATALOG) == 439 and len(CHANGES) == 315
    assert not [o.id for o in CHANGES if not readback.kind(o)]
    assert not (set(readback.CHECKS) | set(readback.MANUAL)) - set(CATALOG)
    assert not set(readback.CHECKS) & set(readback.MANUAL)
    got = readback.summary()
    assert got["read"] == 124 and got["manual"] < 25 and got["check"] + got["registry"] > 290


@real
def test_every_check_is_valid_powershell(tmp_path):
    """All checks, also those after an undo, are read by PowerShell's own parser."""
    rows = [{"id": f"{o.id} {n}", "code": build(o.script, {}, o.before, o.verify, None, c)} for o in CHANGES for n, c in (("change", readback.check(o)), ("undo", readback.after_undo(o))) if c]
    data = tmp_path / "rows.json"
    data.write_text(json.dumps(rows), encoding="utf-8")
    ps = tmp_path / "parse.ps1"
    ps.write_text("param($f)\n$rows = Get-Content -LiteralPath $f -Raw | ConvertFrom-Json\nforeach ($r in $rows) { $e = $null; [void][Management.Automation.Language.Parser]::ParseInput($r.code, [ref]$null, [ref]$e); if ($e.Count) { \"$($r.id): $($e[0].Message)\" } }\n\"parsed $($rows.Count)\"\n", encoding="utf-8")
    done = subprocess.run([PWSH, "-NoProfile", "-File", str(ps), str(data)], capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert done.stdout.strip() == f"parsed {len(rows)}", done.stdout[-2000:] + done.stderr[-500:]


REGISTRY = [
    ("settings.dark_mode", {"do": "enable"}), ("hw.camera_access", {"do": "block"}), ("proxy.set", {"server": "10.0.0.1", "port": 8080}), ("uac.level", {"level": "default"}), ("uac.off", {}),
    ("crash.keep", {"n": 5}), ("storage.usb_write", {"do": "block"}), ("time.auto", {"do": "disable"}), ("shell.extensions", {"do": "show"}), ("gpu.prefer", {"gpu": "high performance", "program": "C:\\a.exe"}),
    ("apps.block", {"name": "game"}), ("apps.compat", {"mode": "windows 7", "program": "C:\\a.exe"}), ("registry.set", {"key": "HKEY_CURRENT_USER\\Software\\Demo", "name": "x", "value": "7", "kind": "dword"}), ("smartscreen.apps", {"do": "disable"}), ("notifications.all", {"do": "disable"})]


@real
@pytest.mark.parametrize("op,params", REGISTRY)
def test_registry_changes_are_read_back(op, params):
    """A value that was written counts; a write that did nothing is noticed."""
    o = CATALOG[op]
    good = run(o.script, params, FAKE_REGISTRY, before=o.before, check=readback.check(o))
    assert good["ok"] and good["held"] is True, good
    deaf = run(o.script, params, FAKE_REGISTRY + "$global:Deaf = $true\n", before=o.before, check=readback.check(o))
    assert deaf["ok"] and deaf["held"] is False, deaf


@real
@pytest.mark.parametrize("op,do", [("settings.dark_mode", "enable"), ("shell.widgets", "hide"), ("crash.auto_restart", "disable")])
def test_an_undo_is_compared_with_the_saved_state(op, do):
    """The old state counts as back only when it is."""
    o, setup = CATALOG[op], FAKE_REGISTRY
    change = run(o.script, {"do": do}, setup, before=o.before, check=readback.check(o))
    restore = "function RegRestore($b) { foreach ($x in @($b)) { if ($x.exists) { RegSet $x.path $x.name $x.value $x.kind } else { $global:World.Remove((RegKey $x.path $x.name)) } } }\n"
    put = "RegSet '" + change["before"]["path"] + "' '" + change["before"]["name"] + "' 77 'DWord'; $global:RegDone = @()\n"
    good = run(o.undo, {"do": do}, setup + restore + put, state=change["before"], check=readback.after_undo(o))
    assert good["held"] is True, good
    bad = run("'nothing'", {"do": do}, setup + put, state=change["before"], check=readback.after_undo(o))
    assert bad["held"] is False, bad


# id, values, what the world looks like when it worked, and when it didn't: only the reading commands are pretended
WORLD = [
    ("services.start", {"name": "Spooler"}, "function Get-Service { [pscustomobject]@{ Name = 'Spooler'; Status = 'Running' } }", "function Get-Service { [pscustomobject]@{ Name = 'Spooler'; Status = 'Stopped' } }"),
    ("services.stop", {"name": "Spooler"}, "function Get-Service { [pscustomobject]@{ Name = 'Spooler'; Status = 'Stopped' } }", "function Get-Service { [pscustomobject]@{ Name = 'Spooler'; Status = 'Running' } }"),
    ("services.startup", {"name": "Spooler", "mode": "manual"}, "function Get-Service { [pscustomobject]@{ Name = 'Spooler'; StartType = 'Manual' } }", "function Get-Service { [pscustomobject]@{ Name = 'Spooler'; StartType = 'Automatic' } }"),
    ("accounts.disable", {"name": "riya"}, "function Get-LocalUser { [pscustomobject]@{ Enabled = $false } }", "function Get-LocalUser { [pscustomobject]@{ Enabled = $true } }"),
    ("accounts.remove", {"name": "riya"}, "function Get-LocalUser { }", "function Get-LocalUser { [pscustomobject]@{ Name = 'riya' } }"),
    ("accounts.make_admin", {"name": "riya"}, "function Get-LocalGroupMember { [pscustomobject]@{ Name = 'PC\\riya' } }", "function Get-LocalGroupMember { [pscustomobject]@{ Name = 'PC\\other' } }"),
    ("printers.add", {"name": "Lab", "ip": "10.0.0.9"}, "function Get-Printer { [pscustomobject]@{ PortName = 'IP_10.0.0.9' } }", "function Get-Printer { }"),
    ("printers.default", {"name": "Lab"}, "function Get-CimInstance { [pscustomobject]@{ Name = 'Lab' } }", "function Get-CimInstance { [pscustomobject]@{ Name = 'Office' } }"),
    ("defender.on", {}, "function Get-MpComputerStatus { [pscustomobject]@{ RealTimeProtectionEnabled = $true } }", "function Get-MpComputerStatus { [pscustomobject]@{ RealTimeProtectionEnabled = $false } }"),
    ("defender.off", {}, "function Get-MpComputerStatus { [pscustomobject]@{ RealTimeProtectionEnabled = $false } }", "function Get-MpComputerStatus { [pscustomobject]@{ RealTimeProtectionEnabled = $true } }"),
    ("defender.exclude", {"path": "C:\\lab"}, "function Get-MpPreference { [pscustomobject]@{ ExclusionPath = @('C:\\lab') } }", "function Get-MpPreference { [pscustomobject]@{ ExclusionPath = $null } }"),
    ("defender.folders", {"do": "enable"}, "function Get-MpPreference { [pscustomobject]@{ EnableControlledFolderAccess = 1 } }", "function Get-MpPreference { [pscustomobject]@{ EnableControlledFolderAccess = 0 } }"),
    ("defender.scan", {"kind": "quick"}, "function Get-MpComputerStatus { [pscustomobject]@{ QuickScanEndTime = (Get-Date) } }", "function Get-MpComputerStatus { [pscustomobject]@{ QuickScanEndTime = (Get-Date).AddDays(-2) } }"),
    ("firewall.on", {}, "function Get-NetFirewallProfile { 1..3 | ForEach-Object { [pscustomobject]@{ Enabled = 'True' } } }", "function Get-NetFirewallProfile { [pscustomobject]@{ Enabled = 'True' }; [pscustomobject]@{ Enabled = 'False' } }"),
    ("firewall.off_all", {}, "function Get-NetFirewallProfile { [pscustomobject]@{ Enabled = 'False' } }", "function Get-NetFirewallProfile { [pscustomobject]@{ Enabled = 'True' }; [pscustomobject]@{ Enabled = 'False' } }"),
    ("firewall.port", {"do": "allow", "proto": "tcp", "port": "8080"}, "function Get-NetFirewallRule { [pscustomobject]@{ Enabled = 'True'; Action = 'Allow' } }", "function Get-NetFirewallRule { [pscustomobject]@{ Enabled = 'True'; Action = 'Block' } }"),
    ("firewall.rule_delete", {"name": "x"}, "function Get-NetFirewallRule { }", "function Get-NetFirewallRule { [pscustomobject]@{ Enabled = 'True' } }"),
    ("net.dns", {"nic": "Wi-Fi", "servers": ["1.1.1.1", "8.8.8.8"]}, "{NIC} function Get-DnsClientServerAddress { [pscustomobject]@{ ServerAddresses = @('1.1.1.1', '8.8.8.8') } }", "{NIC} function Get-DnsClientServerAddress { [pscustomobject]@{ ServerAddresses = @('192.168.1.1') } }"),
    ("net.static", {"nic": "Wi-Fi", "ip": "10.0.0.5", "prefix": 24, "gw": "10.0.0.1"}, "{NIC} function Get-NetIPAddress { [pscustomobject]@{ IPAddress = '10.0.0.5'; PrefixLength = 24 } }; function Get-NetIPInterface { [pscustomobject]@{ Dhcp = 'Disabled' } }",
     "{NIC} function Get-NetIPAddress { [pscustomobject]@{ IPAddress = '10.0.0.5'; PrefixLength = 16 } }; function Get-NetIPInterface { [pscustomobject]@{ Dhcp = 'Disabled' } }"),
    ("net.mask", {"nic": "Wi-Fi", "ip": "10.0.0.5", "mask": "255.255.254.0", "gw": "10.0.0.1"}, "{NIC} function Get-NetIPAddress { [pscustomobject]@{ IPAddress = '10.0.0.5'; PrefixLength = 23 } }; function Get-NetIPInterface { [pscustomobject]@{ Dhcp = 'Disabled' } }",
     "{NIC} function Get-NetIPAddress { [pscustomobject]@{ IPAddress = '10.0.0.5'; PrefixLength = 24 } }; function Get-NetIPInterface { [pscustomobject]@{ Dhcp = 'Disabled' } }"),
    ("net.dhcp", {"nic": "Wi-Fi"}, "{NIC} function Get-NetIPInterface { [pscustomobject]@{ Dhcp = 'Enabled' } }", "{NIC} function Get-NetIPInterface { [pscustomobject]@{ Dhcp = 'Disabled' } }"),
    ("net.disable", {"nic": "Wi-Fi"}, "function Get-NetAdapter { [pscustomobject]@{ Name = 'Wi-Fi'; Status = 'Disabled' } }", "function Get-NetAdapter { [pscustomobject]@{ Name = 'Wi-Fi'; Status = 'Up' } }"),
    ("net.profile", {"name": "Lab", "kind": "private"}, "function Get-NetConnectionProfile { [pscustomobject]@{ NetworkCategory = 'Private' } }", "function Get-NetConnectionProfile { [pscustomobject]@{ NetworkCategory = 'Public' } }"),
    ("net.binding", {"nic": "Wi-Fi", "part": "ipv6", "do": "disable"}, "{NIC} function Get-NetAdapterBinding { [pscustomobject]@{ Enabled = $false } }", "{NIC} function Get-NetAdapterBinding { [pscustomobject]@{ Enabled = $true } }"),
    ("smb.option", {"do": "enable", "what": "signing"}, "function Get-SmbServerConfiguration { [pscustomobject]@{ RequireSecuritySignature = $true; EncryptData = $false } }", "function Get-SmbServerConfiguration { [pscustomobject]@{ RequireSecuritySignature = $false; EncryptData = $true } }"),
    ("shares.add", {"name": "lab", "path": "C:\\lab"}, "function Get-SmbShare { [pscustomobject]@{ Path = 'C:\\lab' } }", "function Get-SmbShare { }"),
    ("disks.format", {"letter": "E", "fs": "exfat"}, "function Get-Volume { [pscustomobject]@{ FileSystem = 'exFAT' } }", "function Get-Volume { [pscustomobject]@{ FileSystem = 'NTFS' } }"),
    ("disks.letter", {"letter": "E", "new": "F"}, "function Get-Partition { param($DriveLetter) if ($DriveLetter -eq 'F') { 1 } }", "function Get-Partition { param($DriveLetter) if ($DriveLetter -eq 'E') { 1 } }"),
    ("disks.resize", {"letter": "E", "size": 53687091200}, "function Get-Partition { [pscustomobject]@{ Size = 53687091200 } }", "function Get-Partition { [pscustomobject]@{ Size = 107374182400 } }"),
    ("bitlocker.off", {"letter": "E"}, "function Get-BitLockerVolume { [pscustomobject]@{ VolumeStatus = 'DecryptionInProgress' } }", "function Get-BitLockerVolume { [pscustomobject]@{ VolumeStatus = 'FullyEncrypted' } }"),
    ("quota.track", {"letter": "E"}, "function Get-CimInstance { [pscustomobject]@{ VolumePath = 'E:\\'; State = 1 } }", "function Get-CimInstance { [pscustomobject]@{ VolumePath = 'E:\\'; State = 0 } }"),
    ("virt.hyperv_on", {}, "function Get-WindowsOptionalFeature { [pscustomobject]@{ State = 'EnablePending' } }", "function Get-WindowsOptionalFeature { [pscustomobject]@{ State = 'Disabled' } }"),
    ("features.disable", {"name": "TelnetClient"}, "function Get-WindowsOptionalFeature { [pscustomobject]@{ State = 'Disabled' } }", "function Get-WindowsOptionalFeature { [pscustomobject]@{ State = 'Enabled' } }"),
    ("capabilities.add", {"name": "OpenSSH"}, "function Get-WindowsCapability { [pscustomobject]@{ State = 'Installed' } }", "function Get-WindowsCapability { [pscustomobject]@{ State = 'NotPresent' } }"),
    ("vm.stop", {"name": "lab"}, "function Get-VM { [pscustomobject]@{ State = 'Off' } }", "function Get-VM { [pscustomobject]@{ State = 'Running' } }"),
    ("vm.resources", {"name": "lab", "memory": 4294967296, "n": 4}, "function Get-VM { [pscustomobject]@{ MemoryStartup = 4294967296; ProcessorCount = 4 } }", "function Get-VM { [pscustomobject]@{ MemoryStartup = 4294967296; ProcessorCount = 2 } }"),
    ("tasks.disable", {"name": "x"}, "function Get-ScheduledTask { [pscustomobject]@{ State = 'Disabled' } }", "function Get-ScheduledTask { [pscustomobject]@{ State = 'Ready' } }"),
    ("tasks.delete", {"name": "x"}, "function Get-ScheduledTask { }", "function Get-ScheduledTask { [pscustomobject]@{ State = 'Ready' } }"),
    ("time.zone", {"zone": "India Standard Time"}, "function Get-TimeZone { [pscustomobject]@{ Id = 'India Standard Time' } }", "function Get-TimeZone { [pscustomobject]@{ Id = 'UTC'; DisplayName = 'UTC' } }"),
    ("hw.disable", {"name": "Webcam"}, "function Get-PnpDevice { [pscustomobject]@{ FriendlyName = 'Webcam'; Status = 'Error' } }", "function Get-PnpDevice { [pscustomobject]@{ FriendlyName = 'Webcam'; Status = 'OK' } }"),
    # programs that answer in text
    ("policy.password_length", {"n": 10}, "function Look { 'Force user logoff:   Never', 'Minimum age (days):   0', 'Maximum age (days):   42', 'Minimum length:   10', 'History:   None', 'Threshold:   5', 'Duration:   30', 'Window:   30' }", "function Look { 'Force user logoff:   Never', 'Minimum age (days):   0', 'Maximum age (days):   42', 'Minimum length:   0', 'History:   None', 'Threshold:   5', 'Duration:   30', 'Window:   30' }"),
    ("policy.lockout", {"n": 0}, "function Look { 1..5 | ForEach-Object { \"a:   $_\" }; 'Threshold:   Never', 'b:   30', 'c:   30' }", "function Look { 1..5 | ForEach-Object { \"a:   $_\" }; 'Threshold:   10', 'b:   30', 'c:   30' }"),
    ("boot.timeout", {"n": 10}, "function Look { 'default                 {current}', 'timeout                 10' }", "function Look { 'timeout                 30' }"),
    ("boot.safe", {}, "function Look { 'safeboot                Minimal' }", "function Look { 'path   \\Windows' }"), ("boot.normal", {}, "function Look { 'path   \\Windows' }", "function Look { 'safeboot                Minimal' }"),
    ("wsl.default", {"name": "Ubuntu"}, "function Look { '  NAME      STATE     VERSION', '* Ubuntu    Stopped   2', '  Debian    Stopped   2' }", "function Look { '  NAME      STATE     VERSION', '* Debian    Stopped   2', '  Ubuntu    Stopped   2' }"),
    ("wsl.stop", {}, "function Look { '* Ubuntu    Stopped   2' }", "function Look { '* Ubuntu    Running   2' }"),
    ("power.use", {"plan": "Balanced"}, "function Look { 'Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)' }", "function Look { 'Power Scheme GUID: a1841308-3541-4fab-bc81-f71556f20b4a  (Power saver)' }"),
    ("power.create", {"name": "Solve"}, "function Look { '(Balanced) *', 'GUID (Solve)' }", "function Look { '(Balanced) *' }"),
    ("gpu.limit", {"n": 80}, "function Look { '80.00' }", "function Look { '115.00' }"), ("credentials.delete", {"target": "nas"}, "function Look { 'Target: Domain:target=other' }", "function Look { 'Target: Domain:target=nas' }"),
    ("drivers.remove", {"name": "oem12.inf"}, "function Look { 'Published Name: oem1.inf' }", "function Look { 'Published Name: oem12.inf' }"),
    ("apps.install", {"name": "vlc"}, "function Get-Command { [pscustomobject]@{ Source = 'winget' } }; function Look { $global:LASTEXITCODE = 0; 'VLC' }", "function Get-Command { [pscustomobject]@{ Source = 'winget' } }; function Look { $global:LASTEXITCODE = 20 }"),
    ("apps.uninstall", {"name": "vlc"}, "function Get-Command { [pscustomobject]@{ Source = 'winget' } }; function Look { $global:LASTEXITCODE = 20 }", "function Get-Command { [pscustomobject]@{ Source = 'winget' } }; function Look { $global:LASTEXITCODE = 0; 'VLC' }"),
    ("dev.install_node", {}, "function Get-Command { [pscustomobject]@{ Source = 'winget' } }; function Look { $global:LASTEXITCODE = 0; 'Node' }", "function Get-Command { [pscustomobject]@{ Source = 'winget' } }; function Look { $global:LASTEXITCODE = 20 }"),
]
NIC = "function Get-NetAdapter { [pscustomobject]@{ Name = 'Wi-Fi'; ifIndex = 7; InterfaceGuid = '{1}'; Status = 'Up' } };"


@real
@pytest.mark.parametrize("op,params,good,bad", WORLD, ids=[w[0] for w in WORLD])
def test_checks_tell_right_from_wrong(op, params, good, bad):
    """The script "succeeds" both times; only the state differs, and only the check can see it."""
    c = readback.check(CATALOG[op])
    a = run("'done'", params, good.replace("{NIC}", NIC), check=c)
    b = run("'done'", params, bad.replace("{NIC}", NIC), check=c)
    assert (a["ok"], a["held"], b["ok"], b["held"]) == (True, True, True, False), (a, b)


@real
@pytest.mark.parametrize("op,params,ac,dc", [("power.lid", {"act": "nothing", "when": "when plugged in"}, 0, 1), ("power.cpu_max", {"n": 80, "when": ""}, 80, 80), ("power.usb", {"do": "disable", "when": "on battery"}, 1, 0), ("power.screen_after", {"n": 10, "when": ""}, 600, 600)])
def test_power_settings_are_read_back(op, params, ac, dc):
    """The side you named has the new value and the other one the old value (1 before in both)."""
    c = readback.check(CATALOG[op])

    def world(x, y):
        """A powercfg that reports two values.

        Args:
            x: On mains.
            y: On battery.

        Returns:
            str: PowerShell.
        """
        return f"function Look {{ 'Current AC Power Setting Index: 0x{x:08x}', 'Current DC Power Setting Index: 0x{y:08x}' }}\n"
    state = "$B = [pscustomobject]@{ ac = 1; dc = 1 }; "
    assert run("'done'", params, world(ac, dc), check=state + c)["held"] is True
    assert run("'done'", params, world(ac + 5, dc), check=state + c)["held"] is False


@real
def test_files_are_really_checked(tmp_path):
    """Real files on this computer: made, copied, moved and deleted, and each time a script that did nothing is caught."""
    a, new = tmp_path / "a.txt", tmp_path / "new"
    a.write_text("hello", encoding="utf-8")
    for op, params in (("files.new_folder", {"path": str(new)}), ("files.new_file", {"path": str(tmp_path / "b.txt")}), ("files.move", {"path": str(a), "dst": str(new)}), ("files.copy", {"path": str(new / "a.txt"), "dst": str(tmp_path / "c.txt")}),
                       ("files.delete_forever", {"path": str(tmp_path / "c.txt")}), ("files.batch_rename", {"path": str(new), "old": "a", "new": "z"})):
        o = CATALOG[op]
        home = "$env:USERPROFILE = '/nowhere/me'; $env:SystemRoot = '/nowhere/windows'; $env:ProgramFiles = '/nowhere/p'; $env:ProgramData = '/nowhere/d'\n"
        idle = run("'done'", params, before=o.before, check=readback.check(o).replace("@($R.output)[-1]", f"'{tmp_path / 'c.txt'}'"))
        assert idle["held"] is not True, (op, idle)
        good = run(o.script, params, "" if os.name == "nt" else home, before=o.before, check=readback.check(o))
        assert good["ok"] and good["held"] is True, (op, good)
    assert (new / "z.txt").read_text(encoding="utf-8") == "hello" and not a.exists()


@real
def test_a_check_that_cannot_run_is_not_an_answer():
    """An error in the check itself means "couldn't tell", not "didn't work"."""
    r = run("'done'", {}, check="Get-NoSuchThing")
    assert r["ok"] and r["held"] is None and "could not check" in r["after"]


class Runner:
    """Gives one prepared result."""

    def __init__(self, held):
        """Prepare it.

        Args:
            held: What the check says.
        """
        self.held, self.calls = held, []

    def run(self, script, params, **kw):
        """Pretend to run.

        Args:
            script: The script.
            params: Its values.
            **kw: The rest.

        Returns:
            dict: The result.
        """
        self.calls.append(kw)
        return {"ok": True, "before": {"old": 1}, "output": [], "after": None, "error": "", "held": self.held}


@pytest.mark.parametrize("held,word,status", [(True, "Done and checked", "done"), (False, "it wasn't so", "unknown"), (None, "not checked", "done")])
def test_what_you_are_told_matches_what_was_seen(tmp_path, held, word, status):
    """A mismatch is never called done, and stays undoable."""
    runner = Runner(held)
    t = TethysEngine(store=TethysStore(str(tmp_path / "t.db")), runner=runner, windows=lambda: True)
    r = t.handle("change", {"raw_query": "enable dark mode"}, {})
    r = t.handle("change", {**r["confirm_entities"], "_confirmed": True}, {})
    assert word in r["response"] and r["data"]["status"] == status and "check" in runner.calls[-1]
    if held is False:
        assert "undo" in t.handle("undo", {"raw_query": "undo the last laptop change"}, {})["response"].lower()


def test_a_manual_step_is_said(tmp_path):
    """Where Windows has no answer, you are told what to look at."""
    t = TethysEngine(store=TethysStore(str(tmp_path / "t.db")), runner=Runner(None), windows=lambda: True)
    ok, line, _ = t._step(Step(CATALOG["net.reset"], {}), "g", "x")
    assert ok and "Restart the laptop" in line
    assert readback.kind(Op("x.y", "x", (), "'a'")) == ""
