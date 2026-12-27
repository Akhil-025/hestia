"""
modules/tethys/inventory.py

A picture of the laptop's setup that can be compared with a later one: hardware, drivers, services, partitions,
Windows features, programs, accounts, permissions, policies, firewall, network and every registry setting Tethys
knows how to change. Taking it changes nothing and needs no administrator rights.
"""
from __future__ import annotations

import re
from typing import Any

from modules.tethys.catalog import CATALOG

SECTIONS = {
    "configuration": "Settings", "hardware": "Hardware", "drivers": "Drivers", "services": "Services", "partitions": "Partitions", "components": "Windows features",
    "programs": "Programs", "startup": "Start-up programs", "tasks": "Scheduled tasks", "administrators": "Administrators",
    "accounts": "Accounts", "permissions": "Folder permissions", "policies": "Policies", "registry": "Registry settings",
    "firewall": "Firewall rules", "network": "Network", "shares": "Shared folders", "environment": "Environment variables",
}

SCRIPT = r"""
$z = [ordered]@{}
function Part($n, $code) { $h = [ordered]@{}; try { & $code | ForEach-Object { if ($_ -and "$($_[0])") { $h["$($_[0])"] = "$($_[1])" } } } catch { $h['(could not read)'] = "$($_.Exception.Message)" }; $z[$n] = $h }
Part 'configuration' { $o = Get-CimInstance Win32_OperatingSystem; $s = Get-CimInstance Win32_ComputerSystem; , @('windows', "$($o.Caption) $($o.Version)"); , @('computer name', $s.Name); , @('time zone', (Get-TimeZone).Id); , @('language', (Get-Culture).Name); , @('power plan', (Look powercfg.exe /getactivescheme) -join ''); , @('restart pending', (Test-Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\WindowsUpdate\Auto Update\RebootRequired')) }
Part 'hardware' { Get-PnpDevice -PresentOnly | ForEach-Object { , @($_.InstanceId, "$($_.FriendlyName) [$($_.Class)] $($_.Status)") } }
Part 'drivers' { Get-CimInstance Win32_PnPSignedDriver | Where-Object DeviceName | ForEach-Object { , @("$($_.DeviceName) ($($_.DeviceID))", "$($_.DriverProviderName) $($_.DriverVersion) $($_.InfName)") } }
Part 'services' { Get-CimInstance Win32_Service | ForEach-Object { , @(($_.Name -replace '_[0-9a-f]{4,8}$', '_user'), "$($_.StartMode), as $($_.StartName), $($_.PathName -replace '_[0-9a-f]{4,8}$', '_user')") } }
Part 'partitions' { Get-Partition | ForEach-Object { , @("disk $($_.DiskNumber) partition $($_.PartitionNumber)", "$($_.DriveLetter) $($_.Type) $($_.Size)") } }
Part 'components' { Get-CimInstance Win32_OptionalFeature | ForEach-Object { , @($_.Name, @('unknown', 'on', 'off', 'absent', 'unknown')[[int]$_.InstallState]) } }
Part 'programs' { Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*', 'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*', 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*' -ErrorAction SilentlyContinue | Where-Object DisplayName | ForEach-Object { , @($_.DisplayName, $_.DisplayVersion) } }
Part 'startup' { Get-CimInstance Win32_StartupCommand | ForEach-Object { , @("$($_.Name) ($($_.Location))", $_.Command) } }
Part 'tasks' { Get-ScheduledTask | ForEach-Object { , @("$($_.TaskPath)$($_.TaskName)", "$(if ("$($_.State)" -eq 'Disabled') { 'off' } else { 'on' }): $(($_.Actions | ForEach-Object { "$($_.Execute) $($_.Arguments)" }) -join '; ')") } }
Part 'administrators' { Get-LocalGroupMember -SID 'S-1-5-32-544' | ForEach-Object { , @($_.Name, $_.ObjectClass) } }
Part 'accounts' { Get-LocalUser | ForEach-Object { , @($_.Name, $(if ($_.Enabled) { 'on' } else { 'off' })) } }
Part 'permissions' { foreach ($f in "$env:SystemDrive\", $env:SystemRoot, "$env:SystemRoot\System32", $env:ProgramFiles, ${env:ProgramFiles(x86)}, $env:ProgramData, $env:USERPROFILE, "$env:USERPROFILE\Documents") { if ($f -and (Test-Path -LiteralPath $f)) { , @($f, (Get-Acl -LiteralPath $f).Sddl) } } }
Part 'policies' { foreach ($r in 'HKLM:\SOFTWARE\Policies', 'HKCU:\Software\Policies', 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Policies', 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Policies') { Get-ChildItem -LiteralPath $r -Recurse -ErrorAction SilentlyContinue | Where-Object { $_.Name -notmatch 'SystemCertificates' } | ForEach-Object { $k = $_; foreach ($v in $k.GetValueNames()) { , @("$($k.Name)\$v", "$($k.GetValue($v))") } } } }
Part 'registry' { foreach ($w in $P.watch) { $g = RegGet $w[0] $w[1]; , @("$($w[0])\$($w[1])", $(if ($g.exists) { "$($g.value)" } else { '(not set)' })) } }
Part 'firewall' { Get-NetFirewallProfile | ForEach-Object { , @("profile $($_.Name)", "on: $($_.Enabled)") }; Get-NetFirewallRule -Enabled True | ForEach-Object { , @("$($_.DisplayName) ($($_.Name))", "$($_.Direction) $($_.Action) $($_.Profile)") } }
Part 'network' { Get-NetIPConfiguration | ForEach-Object { , @($_.InterfaceAlias, "dns $((($_.DNSServer | Where-Object AddressFamily -eq 2).ServerAddresses) -join ','), dhcp $($_.NetIPv4Interface.Dhcp)") }; $i = Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings'; , @('proxy', "$($i.ProxyEnable) $($i.ProxyServer)"); , @('hosts file', ((Get-Content "$env:SystemRoot\System32\drivers\etc\hosts" | Where-Object { $_ -match '^\s*[^#\s]' }) -join '; ')) }
Part 'shares' { Get-CimInstance Win32_Share | ForEach-Object { , @($_.Name, $_.Path) } }
Part 'environment' { foreach ($s in 'Machine', 'User') { $e = [Environment]::GetEnvironmentVariables($s); foreach ($k in $e.Keys) { $v = "$($e[$k])"; if ($k -match 'key|token|secret|pass|pwd|credential') { $v = 'set, not shown: ' + [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($v))).Substring(0, 11) }; , @("$s $k", $v) } } }
$z
"""

_SETTING = re.compile(r"RegGet '(HK[^']+)' '([^']+)'")


def watched() -> list[list[str]]:
    """The registry values Tethys can change, read from the operations themselves.

    Returns:
        list[list[str]]: ``[key, name]`` pairs.
    """
    return [list(x) for x in sorted({m for o in CATALOG.values() for t in (o.before, o.verify) for m in _SETTING.findall(t)})]


def compare(old: dict, new: dict) -> dict[str, dict]:
    """What differs between two snapshots.

    A section either snapshot couldn't read is left out, so a failed read never looks like everything being removed.

    Args:
        old (dict): The earlier snapshot's data.
        new (dict): The later one's.

    Returns:
        dict[str, dict]: Section -> item -> ``(old, new)``; None means absent.
    """
    out: dict[str, dict] = {}
    for s in SECTIONS:
        a, b = old.get(s) or {}, new.get(s) or {}
        if not a or not b or "(could not read)" in a or "(could not read)" in b:
            # Nothing in a section is normal only for the ones that can be empty.
            if s not in ("policies", "startup", "shares") or "(could not read)" in a or "(could not read)" in b:
                continue
        d = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
        if d:
            out[s] = d
    return out


def explained(section: str, item: str, changes: list[dict]) -> bool:
    """Whether one of Tethys's own changes accounts for a difference.

    Args:
        section (str): The section it is in.
        item (str): What differs.
        changes (list[dict]): Tethys's changes since the earlier snapshot.

    Returns:
        bool: True when a change names the item, or saved its earlier value.
    """
    low = item.lower()
    for c in changes:
        for b in c["before"] if isinstance(c["before"], list) else [c["before"]]:
            if isinstance(b, dict) and b.get("path") and f"{b['path']}\\{b.get('name', '')}".lower() == low:
                return True
        words: list[Any] = [w for v in (c["params"] or {}).values() for w in (v if isinstance(v, list) else [v])]
        if any(isinstance(w, str) and len(w) > 3 and w.lower() in low for w in words) or f"tethys {c['params'].get('do', '~')}" in low:
            return True
    return False
