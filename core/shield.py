"""
core/shield.py

What makes a computer hard to attack: a fixed list of checks, and for most of them a change that can be undone.

The hub uses this file for its own computer and the companion uses the same file on yours (``/shield.py``), so it needs
nothing but Python. Another device can only name a check from this list; it can't send a command. Whoever calls
``apply`` has asked first. Every change is written down with the state it replaced before the next one starts.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

VERSION = 1
AREAS = ("malware", "software", "hardware", "network", "privacy")


class ShieldError(OSError):
    """Nothing could be checked or changed. The message is shown to you."""


@dataclass(frozen=True)
class Check:
    """One thing to look at, and how to put it right."""

    id: str
    title: str
    area: str
    why: str
    get: str                                # reads the state
    ok: str = ""                            # PowerShell on $v, or a regular expression on the text
    fix: str = ""                           # makes the change; empty when only you can
    undo: str = ""                          # puts back $b, the state from before
    how: str = ""                           # what to do by hand
    note: str = ""                          # a side effect you should know before saying yes
    weight: int = 2
    admin: bool = True                      # the change needs administrator rights
    strict: bool = False                    # belongs to "maximum": safer, but it can get in the way
    restart: bool = False


# -- Windows -------------------------------------------------------------------------------------------------------------
def _reg(id: str, title: str, area: str, why: str, values: tuple, **more: Any) -> Check:
    """A check of registry values.

    Args:
        id (str): Its id.
        title (str): Its title.
        area (str): Its area.
        why (str): Why it matters.
        values (tuple): ``(key, name, wanted, accepted PowerShell list, fine when missing)`` each.
        **more (Any): Other fields of ``Check``.

    Returns:
        Check: The check.
    """
    get = "@(" + "; ".join(f"RegGet '{k}' '{n}'" for k, n, *_ in values) + ")"
    ok = " -and ".join(f"(({'-not' if absent else ''} @($v)[{i}].exists){' -or ' if absent else ' -and '}(@($v)[{i}].value -in @({accepted})))" for i, (_, _, _, accepted, absent) in enumerate(values))
    fix = "; ".join(f"RegSet '{k}' '{n}' {want!r} '{'String' if isinstance(want, str) else 'DWord'}'" for k, n, want, *_ in values)
    undo = "; ".join(f"RegBack '{k}' '{n}' @($b)[{i}]" for i, (k, n, *_) in enumerate(values))
    return Check(id, title, area, why, get, ok, fix, undo, admin=any(k.startswith("HKLM") for k, *_ in values), **more)


def _service(id: str, title: str, area: str, why: str, name: str, **more: Any) -> Check:
    """A check that a Windows service is off.

    Args:
        id (str): Its id.
        title (str): Its title.
        area (str): Its area.
        why (str): Why it matters.
        name (str): The service.
        **more (Any): Other fields of ``Check``.

    Returns:
        Check: The check.
    """
    return Check(id, title, area, why, f"$s = Get-Service -Name '{name}' -ErrorAction SilentlyContinue; if ($s) {{ [pscustomobject]@{{ start = \"$($s.StartType)\"; status = \"$($s.Status)\" }} }} else {{ [pscustomobject]@{{ start = 'Disabled'; status = 'Stopped' }} }}",
                 "$v.start -eq 'Disabled' -and $v.status -ne 'Running'", f"Set-Service -Name '{name}' -StartupType Disabled; Stop-Service -Name '{name}' -Force -ErrorAction SilentlyContinue",
                 f"if ($b.start -in 'Automatic','Manual','Disabled') {{ Set-Service -Name '{name}' -StartupType $b.start }}; if ($b.status -eq 'Running') {{ Start-Service -Name '{name}' }}", **more)


def _defender(id: str, title: str, why: str, field: str, accepted: str, want: str, **more: Any) -> Check:
    """A check of one Defender preference.

    Args:
        id (str): Its id.
        title (str): Its title.
        why (str): Why it matters.
        field (str): The preference.
        accepted (str): The values that are fine, as a PowerShell list.
        want (str): The value to set.
        **more (Any): Other fields of ``Check``.

    Returns:
        Check: The check.
    """
    back = "[bool]$b" if want.startswith("$") else "[int]$b"
    return Check(id, title, "malware", why, f"Ours; $x = (DefenderSet).{field}; if ($x -is [bool]) {{ $x }} else {{ [int]$x }}", f"$v -in @({accepted})", f"Set-MpPreference -{field} {want}", f"Set-MpPreference -{field} ({back})", **more)


_POLICY = r"HKLM\SOFTWARE\Policies\Microsoft\Windows"
_USER = r"HKCU\Software\Microsoft\Windows\CurrentVersion"
_LSA = r"HKLM\SYSTEM\CurrentControlSet\Control\Lsa"
_ASR = {"56a863a9-875e-4185-98a7-b882c64b5ce5": "vulnerable drivers", "9e6c4e1f-7d60-472f-ba1a-a39ef669e4b2": "password theft from memory", "e6db77e5-3df2-4cf1-b95a-636979351e5b": "hidden restarts through WMI",
        "7674ba52-37eb-4a4f-a9a1-f0f9a1619a2c": "Adobe Reader starting programs", "d4f940ab-401b-4efc-aadc-ad5f3c50688a": "Office starting programs", "be9ba2d9-53ea-4cdc-84e5-9b1eeee46550": "programs from email",
        "d3e037e1-3eb8-44c8-a917-57927947596d": "scripts starting downloads", "3b576869-a4ec-4529-8536-b80a7769e899": "Office writing programs", "75668c1f-73b5-4cf0-bb93-3ecf5cb7cc84": "Office changing other programs",
        "26190899-1602-49e8-8b27-eb1d0a1ce869": "Outlook starting programs", "92e97fa1-2edf-4476-bdd6-9dd0b4dddc7b": "Windows calls from macros", "b2b3f03d-6a65-4f7b-a9c7-1c7ef74a9ba4": "unsigned programs from USB"}
_ASR_STRICT = {"5beb7efe-fd9a-4556-801d-275e5ffc04cc": "disguised scripts", "c1db55ab-c21a-4637-bb3f-a12568109d35": "ransomware-like behaviour"}


def _asr(id: str, title: str, why: str, rules: dict, **more: Any) -> Check:
    """A check of Defender's attack surface rules.

    Args:
        id (str): Its id.
        title (str): Its title.
        why (str): Why it matters.
        rules (dict): Rule id to what it stops.
        **more (Any): Other fields of ``Check``.

    Returns:
        Check: The check.
    """
    ids = ",".join(f"'{k}'" for k in rules)
    get = (f"Ours; $p = DefenderSet; $have = @{{}}; $n = @($p.AttackSurfaceReductionRules_Ids); $a = @($p.AttackSurfaceReductionRules_Actions); for ($i = 0; $i -lt $n.Count; $i++) {{ if ($n[$i]) {{ $have[\"$($n[$i])\".ToLower()] = [int]$a[$i] }} }}; "
           f"@(foreach ($r in {ids}) {{ [int]$have[$r] }})")
    return Check(id, title, "malware", why, get, "@($v | Where-Object { $_ -notin 1,6 }).Count -eq 0", f"foreach ($r in {ids}) {{ Add-MpPreference -AttackSurfaceReductionRules_Ids $r -AttackSurfaceReductionRules_Actions Enabled }}",
                 f"$i = 0; foreach ($r in {ids}) {{ $w = [int]@($b)[$i]; $i++; if ($w -in 1,2,6) {{ Add-MpPreference -AttackSurfaceReductionRules_Ids $r -AttackSurfaceReductionRules_Actions $w }} else {{ Remove-MpPreference -AttackSurfaceReductionRules_Ids $r -ErrorAction SilentlyContinue }} }}", **more)


_CDM = _USER + r"\ContentDeliveryManager"
WINDOWS: tuple[Check, ...] = (
    # malware
    _defender("defender.realtime", "Defender checks files as they open", "Without it, malware runs unseen.", "DisableRealtimeMonitoring", "$false", "$false", weight=3),
    Check("defender.tamper", "Defender can't be switched off by a program", "malware", "Malware first tries to switch the antivirus off.", "Ours; [bool](DefenderNow).IsTamperProtected", "$v -eq $true", how="Windows lets only you do this: Windows Security, Virus & threat protection, Manage settings, Tamper Protection: On.", weight=3),
    Check("defender.fresh", "Defender knows this week's malware", "malware", "Old definitions miss new malware.", "Ours; [int](DefenderNow).AntivirusSignatureAge", "$v -le 3", "Update-MpSignature", "$null = $b", note="An update isn't undone.", weight=3, admin=False),
    _defender("defender.cloud", "Defender asks Microsoft about unknown files", "New malware is recognised within seconds.", "MAPSReporting", "1,2", "2", note="Details of suspicious files go to Microsoft."),
    _defender("defender.first", "Unknown programs wait for that answer", "Stops malware on the first computer that meets it.", "DisableBlockAtFirstSeen", "$false", "$false", weight=1),
    _defender("defender.unwanted", "Unwanted programs are blocked", "Stops adware and bundled junk.", "PUAProtection", "1", "1"),
    _defender("defender.network", "Every program is kept away from known bad sites", "Browsers have this; other programs don't.", "EnableNetworkProtection", "1", "1"),
    _asr("defender.rules", "The usual ways in are closed", "Blocks twelve tricks malware relies on, such as " + ", ".join(list(_ASR.values())[:3]) + " and programs from email.", _ASR, note="An Office macro that starts other programs stops working.", weight=3),
    _asr("defender.rules_strict", "Disguised scripts and ransomware-like programs are blocked", "Stops script attacks and many kinds of ransomware.", _ASR_STRICT, note="It can stop your own packed scripts, new and rarely used programs, and perhaps the commands Tethys and Soteria run themselves. If they stop working, open Windows Security, Protection history, and allow them there.", strict=True),
    _defender("defender.folders", "Only trusted programs may change your documents", "Ransomware can't encrypt Documents, Pictures and Desktop.", "EnableControlledFolderAccess", "1", "1", note="Programs Windows doesn't know, Hestia, Python and CAD tools among them, must be allowed one by one before they can save there. Say \"allow C:\\Python\\python.exe through controlled folder access\" to Tethys, with the program's own path.", strict=True),
    Check("defender.exclusions", "Defender skips nothing", "malware", "Malware likes to add its own folder to the list Defender skips.", "Ours; $p = DefenderSet; $x = @(@($p.ExclusionPath) + @($p.ExclusionProcess) + @($p.ExclusionExtension) | Where-Object { $_ }); if (\"$x\" -match 'administrator') { throw 'ADMIN' }; $x", "@($v).Count -eq 0", how="Check that you know every entry: Windows Security, Virus & threat protection, Manage settings, Exclusions. Remove what you didn't add.", weight=1),
    # software
    Check("windows.updates", "Windows has this month's fixes", "software", "Most attacks use holes that are already fixed.", "$h = Get-HotFix | Where-Object { $_.InstalledOn } | Sort-Object InstalledOn | Select-Object -Last 1; if ($h) { [int]((Get-Date) - $h.InstalledOn).TotalDays } else { 999 }", "$v -le 40", how="Settings, Windows Update, Check for updates, then restart. Turn on \"Receive updates for other Microsoft products\" under Advanced options.", weight=3),
    _reg("windows.updates_on", "Windows updates itself", "software", "Fixes should arrive without you.", ((_POLICY + r"\WindowsUpdate\AU", "NoAutoUpdate", 0, "0", True),), weight=3),
    _reg("windows.uac", "A program must ask before it changes Windows", "software", "Without this, any program you open can change everything.", ((r"HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System", "EnableLUA", 1, "1", False), (r"HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System", "ConsentPromptBehaviorAdmin", 5, "1,2,3,4,5", True), (r"HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System", "PromptOnSecureDesktop", 1, "1", True)), restart=True, weight=3),
    _reg("windows.smartscreen", "Windows warns about unknown downloads", "software", "Stops the usual fake installer.", ((_POLICY + r"\System", "EnableSmartScreen", 1, "1", False), (_POLICY + r"\System", "ShellSmartScreenLevel", "Warn", "'Warn','Block'", False)), note="Names of programs you download are checked with Microsoft."),
    _reg("windows.autorun", "Nothing starts by itself from a USB stick", "software", "An infected stick can't start on its own.", ((r"HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\Explorer", "NoDriveTypeAutoRun", 255, "255", False),)),
    _reg("windows.passwords", "Other programs can't read passwords from memory", "software", "Stops the tool attackers use to move from one computer to the next.", ((_LSA, "RunAsPPL", 2, "1,2", False), (r"HKLM\SYSTEM\CurrentControlSet\Control\SecurityProviders\WDigest", "UseLogonCredential", 0, "0", True)), restart=True, note="An old smart card or VPN add-on may stop loading."),
    _reg("windows.autologon", "Nobody gets in without a password", "software", "With automatic sign-in your password lies readable in the registry.", ((r"HKLM\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon", "AutoAdminLogon", "0", "'0'", True),), note="You sign in after a restart; until then Hestia waits.", weight=3),
    _reg("windows.lock", "The screen locks after 10 minutes", "software", "Someone at your desk can't use your open session.", ((r"HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System", "InactivityTimeoutSecs", 600, "@(1..900)", False),), note="Programs and Hestia go on running behind the lock."),
    Check("windows.guest", "The guest account is off", "software", "A way in without a password.", "$g = Get-LocalUser | Where-Object { \"$($_.SID)\" -like '*-501' } | Select-Object -First 1; [bool]($g -and $g.Enabled)", "$v -eq $false", "Get-LocalUser | Where-Object { \"$($_.SID)\" -like '*-501' } | Disable-LocalUser", "if ($b) { Get-LocalUser | Where-Object { \"$($_.SID)\" -like '*-501' } | Enable-LocalUser }"),
    _reg("windows.extensions", "You see what kind of file it is", "software", "\"invoice.pdf.exe\" no longer looks like a PDF.", ((_USER + r"\Explorer\Advanced", "HideFileExt", 0, "0", False),), weight=1),
    Check("windows.account", "Your everyday account isn't an administrator", "software", "Malware then can't change Windows even when you open it.", "$me = [Security.Principal.WindowsIdentity]::GetCurrent(); [bool]@($me.Claims | Where-Object { $_.Value -eq 'S-1-5-32-544' }).Count", "$v -eq $false", how="Settings, Accounts, Other users: add a second account, make it Administrator, sign in there once, then change your own account to Standard user. Windows then asks for that account's password when something needs rights.", strict=True),
    # hardware
    Check("hardware.disk", "The disk is encrypted", "hardware", "A thief who takes the laptop reads nothing.", "[int](New-Object -ComObject Shell.Application).NameSpace($env:SystemDrive).Self.ExtendedProperty('System.Volume.BitLockerProtection')", "$v -in 1,3", how="Say \"turn on BitLocker on C\" to Tethys, or Settings, Privacy & security, Device encryption. Save the recovery key somewhere other than this laptop first; without it a failed start loses everything.", weight=3),
    Check("hardware.secureboot", "Only a signed Windows can start", "hardware", "Malware that starts before Windows is refused.", "(RegGet 'HKLM\\SYSTEM\\CurrentControlSet\\Control\\SecureBoot\\State' 'UEFISecureBootEnabled').value", "$v -eq 1", how="In the BIOS (F2 while an ASUS laptop starts): Security, Secure Boot: Enabled. Suspend BitLocker first, so it doesn't ask for the recovery key.", weight=3),
    Check("hardware.tpm", "The security chip works", "hardware", "It keeps the disk's key and your fingerprint or PIN.", "@(Get-PnpDevice -Class SecurityDevices -Status OK -ErrorAction SilentlyContinue | Where-Object { $_.FriendlyName -match 'Trusted Platform|TPM|Pluton' }).Count", "$v -ge 1", how="In the BIOS, turn on fTPM (AMD) or PTT (Intel), usually under Advanced or Security."),
    _reg("hardware.memory", "Windows' core is walled off", "hardware", "Even a driver with a hole can't change the core of Windows.", ((r"HKLM\SYSTEM\CurrentControlSet\Control\DeviceGuard\Scenarios\HypervisorEnforcedCodeIntegrity", "Enabled", 1, "1", False),), restart=True, strict=True, note="Games can run a few percent slower, and an old driver may stop working. Windows Security, Device security, Core isolation lists such drivers."),
    _reg("hardware.drivers", "Drivers with known holes are refused", "hardware", "Attackers bring such drivers along to get deep into Windows.", ((r"HKLM\SYSTEM\CurrentControlSet\Control\CI\Config", "VulnerableDriverBlocklistEnable", 1, "1", False),), restart=True),
    Check("hardware.firmware", "The BIOS is less than two years old", "hardware", "Firmware has holes too, and they outlive a new Windows.", "$d = (Get-CimInstance Win32_BIOS).ReleaseDate; [int]((Get-Date) - $d).TotalDays", "$v -le 730", how="Open MyASUS (or your maker's update tool), System update, and install the BIOS update with the charger connected. Suspend BitLocker first.", weight=1),
    # network
    Check("firewall.on", "The firewall is on everywhere", "network", "Other devices on a Wi-Fi can't reach into this computer.", "@(Get-NetFirewallProfile | Sort-Object Name | ForEach-Object { [pscustomobject]@{ name = \"$($_.Name)\"; on = \"$($_.Enabled)\"; inbound = \"$($_.DefaultInboundAction)\" } })", "@($v | Where-Object { $_.on -ne 'True' -or $_.inbound -eq 'Allow' }).Count -eq 0", "Set-NetFirewallProfile -Profile Domain,Private,Public -Enabled True -DefaultInboundAction Block", "foreach ($p in @($b)) { if ($p.name -in 'Domain','Private','Public') { Set-NetFirewallProfile -Profile $p.name -Enabled $(if ($p.on -eq 'True') { 'True' } else { 'False' }) -DefaultInboundAction $(if ($p.inbound -in 'Allow','Block') { $p.inbound } else { 'NotConfigured' }) } }", weight=3),
    Check("network.smb1", "The old file sharing (SMB 1) is gone", "network", "WannaCry spread through it.", "$c = RegGet 'HKLM\\SYSTEM\\CurrentControlSet\\Services\\mrxsmb10' 'Start'; $s = RegGet 'HKLM\\SYSTEM\\CurrentControlSet\\Services\\LanmanServer\\Parameters' 'SMB1'; [pscustomobject]@{ client = $c; server = $s }", "((-not $v.client.exists) -or $v.client.value -eq 4) -and ((-not $v.client.exists) -or $v.server.value -eq 0)", "RegSet 'HKLM\\SYSTEM\\CurrentControlSet\\Services\\LanmanServer\\Parameters' 'SMB1' 0 'DWord'; if ((RegGet 'HKLM\\SYSTEM\\CurrentControlSet\\Services\\mrxsmb10' 'Start').exists) { RegSet 'HKLM\\SYSTEM\\CurrentControlSet\\Services\\mrxsmb10' 'Start' 4 'DWord' }", "RegBack 'HKLM\\SYSTEM\\CurrentControlSet\\Services\\LanmanServer\\Parameters' 'SMB1' $b.server; if ($b.client.exists) { RegBack 'HKLM\\SYSTEM\\CurrentControlSet\\Services\\mrxsmb10' 'Start' $b.client }", restart=True, note="A very old network disk or printer may no longer connect.", weight=3),
    _reg("network.smbsign", "Shared files can't be tampered with on the way", "network", "Stops someone on the Wi-Fi from posing as your shared folder.", ((r"HKLM\SYSTEM\CurrentControlSet\Services\LanmanWorkstation\Parameters", "RequireSecuritySignature", 1, "1", False), (r"HKLM\SYSTEM\CurrentControlSet\Services\LanmanServer\Parameters", "RequireSecuritySignature", 1, "1", False)), restart=True, strict=True, note="Some older TVs and network disks can't do this."),
    _reg("network.rdp", "Remote Desktop is off", "network", "The door most ransomware gangs try first.", ((r"HKLM\SYSTEM\CurrentControlSet\Control\Terminal Server", "fDenyTSConnections", 1, "1", False), (r"HKLM\SYSTEM\CurrentControlSet\Control\Remote Assistance", "fAllowToGetHelp", 0, "0", True)), note="Leave this one out if you use Remote Desktop to reach this computer.", weight=3),
    _reg("network.llmnr", "This computer doesn't ask strangers for addresses", "network", "On a shared Wi-Fi, anyone can answer such a question and catch your password.", ((r"HKLM\SOFTWARE\Policies\Microsoft\Windows NT\DNSClient", "EnableMulticast", 0, "0", False),)),
    _service("network.registry", "Nobody can edit the registry from another computer", "network", "Home computers never need it.", "RemoteRegistry", weight=1),
    Check("network.winrm", "Nobody can run commands from another computer", "network", "Home computers never need it.", "\"$((Get-Service WinRM -ErrorAction SilentlyContinue).Status)\"", "$v -ne 'Running'", "Stop-Service WinRM -Force; Set-Service WinRM -StartupType Manual", "if ($b -eq 'Running') { Set-Service WinRM -StartupType Automatic; Start-Service WinRM }"),
    # privacy
    _reg("privacy.telemetry", "Windows sends as little as it can", "privacy", "Stops reports about how you use the computer. On Windows Home and Pro a small required part remains; the filter for your Wi-Fi can block that.", ((_POLICY + r"\DataCollection", "AllowTelemetry", 0, "0,1", False), (_POLICY + r"\DataCollection", "DoNotShowFeedbackNotifications", 1, "1", False))),
    _service("privacy.tracker", "The usage tracking service is off", "privacy", "It collects and sends usage data.", "DiagTrack"),
    _reg("privacy.adid", "Apps don't get an advertising number", "privacy", "It links what you do in different apps.", ((_USER + r"\AdvertisingInfo", "Enabled", 0, "0", False),)),
    _reg("privacy.tailored", "Your data isn't used for tips and ads", "privacy", "Turns off \"tailored experiences\".", ((_USER + r"\Privacy", "TailoredExperiencesWithDiagnosticDataEnabled", 0, "0", False), (r"HKCU\Software\Microsoft\Siuf\Rules", "NumberOfSIUFInPeriod", 0, "0", False)), weight=1),
    _reg("privacy.ads", "Windows shows no ads", "privacy", "Start, the lock screen and Settings stop suggesting apps, and none install themselves.", tuple((_CDM, n, 0, "0", False) for n in ("SilentInstalledAppsEnabled", "SystemPaneSuggestionsEnabled", "SoftLandingEnabled", "SubscribedContent-338388Enabled", "SubscribedContent-338389Enabled", "SubscribedContent-338393Enabled", "SubscribedContent-353694Enabled", "SubscribedContent-353696Enabled"))),
    _reg("privacy.search", "What you type in Start stays here", "privacy", "Otherwise every letter goes to Bing.", ((_USER + r"\Search", "BingSearchEnabled", 0, "0", False),), weight=1),
    _reg("privacy.history", "Your activity isn't sent to Microsoft", "privacy", "Which apps and files you open stays here.", ((_POLICY + r"\System", "PublishUserActivities", 0, "0", False), (_POLICY + r"\System", "UploadUserActivities", 0, "0", False))),
    _reg("privacy.typing", "Your typing isn't collected", "privacy", "Windows keeps no dictionary of what you type and write.", ((r"HKCU\Software\Microsoft\InputPersonalization", "RestrictImplicitTextCollection", 1, "1", False), (r"HKCU\Software\Microsoft\InputPersonalization", "RestrictImplicitInkCollection", 1, "1", False)), weight=1),
    _reg("privacy.speech", "Your voice doesn't go to Microsoft", "privacy", "Hestia understands speech on this computer.", ((r"HKCU\Software\Microsoft\Speech_OneCore\Settings\OnlineSpeechPrivacy", "HasAccepted", 0, "0", True),), note="Windows' own dictation (Win+H) stops working.", weight=1),
    _reg("privacy.recall", "Windows takes no pictures of your screen", "privacy", "Turns off Recall, which stores what you see.", ((_POLICY + r"\WindowsAI", "DisableAIDataAnalysis", 1, "1", False),)),
)

_PROLOGUE = r"""
$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'
$Hives = @{ HKLM = [Microsoft.Win32.Registry]::LocalMachine; HKCU = [Microsoft.Win32.Registry]::CurrentUser }
function RegGet($p, $n) {
  $h, $s = $p -split '\\', 2; $k = $Hives[$h].OpenSubKey($s)
  if (-not $k) { return [pscustomobject]@{ exists = $false; value = $null; kind = '' } }
  try { if ($k.GetValueNames() -contains $n) { [pscustomobject]@{ exists = $true; value = $k.GetValue($n); kind = "$($k.GetValueKind($n))" } } else { [pscustomobject]@{ exists = $false; value = $null; kind = '' } } } finally { $k.Close() }
}
function RegSet($p, $n, $v, $kind) { $h, $s = $p -split '\\', 2; $k = $Hives[$h].CreateSubKey($s); try { $k.SetValue($n, $v, [Microsoft.Win32.RegistryValueKind]$kind) } finally { $k.Close() } }
function RegBack($p, $n, $b) {
  if ($b.exists) { RegSet $p $n $b.value $b.kind; return }
  $h, $s = $p -split '\\', 2; $k = $Hives[$h].OpenSubKey($s, $true); if ($k) { try { $k.DeleteValue($n, $false) } finally { $k.Close() } }
}
"""
_CACHE = r"""
$Seen = @{}
function DefenderNow { if (-not $Seen.mp) { $Seen.mp = Get-MpComputerStatus }; $Seen.mp }
function DefenderSet { if (-not $Seen.pref) { $Seen.pref = Get-MpPreference }; $Seen.pref }
function Ours {
  if ("$((DefenderNow).AMRunningMode)" -in 'Normal', 'EDR Block Mode', '') { return }
  $o = @(Get-CimInstance -Namespace root/SecurityCenter2 -ClassName AntiVirusProduct -ErrorAction SilentlyContinue | Where-Object { $_.displayName -notmatch 'Defender' } | ForEach-Object { $_.displayName })
  if ($o.Count) { throw "SKIP Another antivirus is in charge here: $($o -join ', ')" }
}
$Out = [ordered]@{}
"""


def _win(c: Check, mode: str) -> str:
    """The PowerShell for one check.

    Args:
        c (Check): The check.
        mode (str): ``look``, ``fix`` or ``undo``.

    Returns:
        str: The lines; they leave their result in ``$Out``.
    """
    look = f"$v = & {{ {c.get} }}"
    if mode == "look":
        return f"try {{ {look}; $Out['{c.id}'] = [ordered]@{{ ok = [bool]({c.ok}); value = $v }} }} catch {{ $Out['{c.id}'] = [ordered]@{{ error = \"$($_.Exception.Message)\" }} }}\n"
    if mode == "fix":
        return (f"$r = [ordered]@{{ done = $false }}; try {{ {look}; $r.before = $v; & {{ {c.fix} }} | Out-Null; $r.done = $true; $Seen.Clear(); {look}; $r.after = $v; $r.ok = [bool]({c.ok}) }} catch {{ $r.error = \"$($_.Exception.Message)\" }}; $Out['{c.id}'] = $r\n")
    return f"$r = [ordered]@{{ done = $false }}; try {{ $b = $Was.'{c.id}'; & {{ {c.undo} }} | Out-Null; $r.done = $true }} catch {{ $r.error = \"$($_.Exception.Message)\" }}; $Out['{c.id}'] = $r\n"


def script(checks: list[Check], mode: str, was: Optional[dict] = None) -> str:
    """The whole PowerShell script for some checks.

    Args:
        checks (list[Check]): The checks to run.
        mode (str): ``look``, ``fix`` or ``undo``.
        was (Optional[dict]): For an undo, the states from before by check. Carried as base64, so it can't be read as code. Optional.

    Returns:
        str: The script; it leaves JSON in ``$J``.
    """
    data = base64.b64encode(json.dumps(was or {}).encode("utf-8")).decode("ascii")
    return _PROLOGUE + _CACHE + f"$Was = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{data}')) | ConvertFrom-Json\n" + "".join(_win(c, mode) for c in checks) + "$J = ConvertTo-Json -InputObject $Out -Depth 6 -Compress\n"


def run_windows(text: str, admin: bool = False, seconds: int = 240) -> dict:
    """Run a script in Windows PowerShell. With *admin* Windows shows its own question first.

    The process that has the rights reads the file again and checks that it is still the one that was written.

    Args:
        text (str): The script.
        admin (bool): Whether it needs administrator rights. Defaults to ``False``.
        seconds (int): How long it may take. Defaults to ``240``.

    Returns:
        dict: What it left in ``$J``.

    Raises:
        ShieldError: When it couldn't run or was refused.
    """
    exe = str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe")
    folder = Path(tempfile.mkdtemp(prefix="soteria_"))

    def coded(s: str) -> str:
        """A command in the form PowerShell takes on its command line.

        Args:
            s (str): The command.

        Returns:
            str: Base64.
        """
        return base64.b64encode(s.encode("utf-16-le")).decode("ascii")
    try:
        f, out = folder / "run.ps1", folder / "out.json"
        f.write_bytes(text.encode("utf-8"))
        a, b = (str(p).replace("'", "''") for p in (f, out))
        boot = (f"$b=[IO.File]::ReadAllBytes('{a}');$h=-join([Security.Cryptography.SHA256]::Create().ComputeHash($b)|ForEach-Object{{$_.ToString('x2')}});if($h -ne '{hashlib.sha256(text.encode('utf-8')).hexdigest()}'){{exit 77}};"
                f". ([ScriptBlock]::Create([Text.Encoding]::UTF8.GetString($b)));[IO.File]::WriteAllText('{b}',$J,(New-Object Text.UTF8Encoding $false))")
        inner = ["-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", coded(boot)]
        args = [exe, *inner]
        if admin:
            args = [exe, "-NoLogo", "-NoProfile", "-EncodedCommand", coded(f"$ErrorActionPreference='Stop';try{{$p=Start-Process -FilePath '{exe}' -Verb RunAs -WindowStyle Hidden -PassThru -ArgumentList '{' '.join(inner)}';if(-not $p.WaitForExit({seconds * 1000})){{exit 75}};exit $p.ExitCode}}catch{{exit 76}}")]
        try:
            code = subprocess.run(args, capture_output=True, timeout=seconds + 60, stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode
        except FileNotFoundError as exc:
            raise ShieldError("Windows PowerShell isn't where I expect it") from exc
        except subprocess.TimeoutExpired as exc:
            raise ShieldError("That took too long, so I stopped waiting") from exc
        if code == 76:
            raise ShieldError("Windows asked for permission and didn't get it, so nothing was changed")
        if code == 75:
            raise ShieldError("That took too long, so I stopped waiting. It may still finish")
        if not out.exists():
            raise ShieldError("PowerShell gave no answer" + (". The script changed on the way, so I didn't run it" if code == 77 else ""))
        return json.loads(out.read_text(encoding="utf-8") or "{}")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# -- Linux and macOS -----------------------------------------------------------------------------------------------------
_SYSCTL = {"kernel/kptr_restrict": 1, "kernel/dmesg_restrict": 1, "kernel/yama/ptrace_scope": 1, "net/ipv4/tcp_syncookies": 1, "net/ipv4/conf/all/accept_redirects": 0, "net/ipv4/conf/all/send_redirects": 0, "net/ipv6/conf/all/accept_redirects": 0}
_KEEP = "10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 100.64.0.0/10"
LINUX: tuple[Check, ...] = (
    Check("linux.firewall", "The firewall is on", "network", "Only your own networks can reach into this computer.", "command -v ufw >/dev/null || { echo SKIP ufw is not installed; exit; }; grep -i '^ENABLED=' /etc/ufw/ufw.conf", r"(?i)enabled=yes", f"ufw default deny incoming; ufw default allow outgoing; for n in {_KEEP}; do ufw allow from $n; done; ufw --force enable", "ufw --force disable", note="Devices on your home network can still connect.", weight=3),
    Check("linux.updates", "Security fixes install themselves", "software", "Most attacks use holes that are already fixed.", "command -v apt-get >/dev/null || { echo SKIP only for Debian and Ubuntu; exit; }; cat /etc/apt/apt.conf.d/20auto-upgrades 2>/dev/null || echo none", r'Unattended-Upgrade "1"', "DEBIAN_FRONTEND=noninteractive apt-get install -y unattended-upgrades && printf 'APT::Periodic::Update-Package-Lists \"1\";\\nAPT::Periodic::Unattended-Upgrade \"1\";\\n' > /etc/apt/apt.conf.d/20auto-upgrades", "printf 'APT::Periodic::Update-Package-Lists \"1\";\\nAPT::Periodic::Unattended-Upgrade \"0\";\\n' > /etc/apt/apt.conf.d/20auto-upgrades", weight=3),
    Check("linux.ssh", "Nobody signs in as root from outside", "network", "Robots try this all day.", "[ -f /etc/ssh/sshd_config ] || { echo SKIP no SSH server; exit; }; cat /etc/ssh/sshd_config.d/*.conf /etc/ssh/sshd_config 2>/dev/null | grep -iE '^[[:space:]]*PermitRootLogin' | head -1", r"(?i)permitrootlogin\s+no", "mkdir -p /etc/ssh/sshd_config.d; echo 'PermitRootLogin no' > /etc/ssh/sshd_config.d/00-soteria.conf; sshd -t || { rm /etc/ssh/sshd_config.d/00-soteria.conf; exit 1; }; systemctl reload ssh 2>/dev/null || systemctl reload sshd", "rm -f /etc/ssh/sshd_config.d/00-soteria.conf; systemctl reload ssh 2>/dev/null || systemctl reload sshd", note="Your own account still signs in.", weight=3),
    Check("linux.kernel", "The kernel gives nothing away", "software", "Closes small holes that attackers combine.", "for f in " + " ".join(_SYSCTL) + "; do echo \"$f=$(cat /proc/sys/$f 2>/dev/null)\"; done", "KERNEL", "printf '" + "".join(f"{k.replace('/', '.')} = {v}\\n" for k, v in _SYSCTL.items()) + "' > /etc/sysctl.d/60-soteria.conf; sysctl -q -p /etc/sysctl.d/60-soteria.conf", "rm -f /etc/sysctl.d/60-soteria.conf; sysctl -q --system", note="After undoing, the old values return with the next restart."),
    Check("linux.lock", "The screen locks by itself", "software", "Someone at your desk can't use your open session.", "gsettings get org.gnome.desktop.screensaver lock-enabled 2>/dev/null || echo SKIP not a GNOME desktop", "true", "gsettings set org.gnome.desktop.screensaver lock-enabled true", "gsettings set org.gnome.desktop.screensaver lock-enabled false", admin=False),
    Check("linux.reports", "Problem reports aren't sent", "privacy", "They can hold pieces of what you were working on.", "gsettings get org.gnome.desktop.privacy report-technical-problems 2>/dev/null || echo SKIP not a GNOME desktop", "false", "gsettings set org.gnome.desktop.privacy report-technical-problems false", "gsettings set org.gnome.desktop.privacy report-technical-problems true", admin=False, weight=1),
    Check("linux.disk", "The disk is encrypted", "hardware", "A thief reads nothing.", "lsblk -rno TYPE 2>/dev/null | sort -u | tr '\\n' ' '", "crypt", how="Linux can only do this while it is installed: back up, install again and tick \"Encrypt the disk\".", weight=3),
    Check("linux.secureboot", "Only a signed system can start", "hardware", "Malware that starts before Linux is refused.", "f=$(ls /sys/firmware/efi/efivars/SecureBoot-* 2>/dev/null | head -1); [ -n \"$f\" ] && od -An -tu1 -j4 -N1 \"$f\" || echo SKIP this computer has no Secure Boot", r"^\s*1\s*$", how="Turn on Secure Boot in the BIOS."),
    Check("linux.cpu", "The processor's known holes are closed", "hardware", "Meltdown, Spectre and their successors.", "grep -L -e 'Not affected' -e Mitigation /sys/devices/system/cpu/vulnerabilities/* 2>/dev/null | xargs -r -n1 basename; echo end", r"^end$", how="Install the package intel-microcode or amd64-microcode and all updates, then restart.", weight=1),
)
MAC: tuple[Check, ...] = (
    Check("mac.firewall", "The firewall is on", "network", "Other devices on a Wi-Fi can't reach into this Mac.", "/usr/libexec/ApplicationFirewall/socketfilterfw --getglobalstate", "(?i)enabled", "/usr/libexec/ApplicationFirewall/socketfilterfw --setglobalstate on; /usr/libexec/ApplicationFirewall/socketfilterfw --setstealthmode on", "/usr/libexec/ApplicationFirewall/socketfilterfw --setstealthmode off; /usr/libexec/ApplicationFirewall/socketfilterfw --setglobalstate off", weight=3),
    Check("mac.disk", "The disk is encrypted", "hardware", "A thief reads nothing.", "fdesetup status", "FileVault is On", how="System Settings, Privacy & Security, FileVault: turn it on and keep the recovery key somewhere else.", weight=3),
    Check("mac.sip", "The system protects itself", "software", "Even an administrator's program can't change macOS.", "csrutil status", "(?i)status: enabled", how="Start in Recovery, open Terminal and run: csrutil enable", weight=3),
    Check("mac.gatekeeper", "Unknown apps are stopped", "malware", "Only apps Apple has checked open without a question.", "spctl --status 2>&1", "(?i)assessments enabled", how="System Settings, Privacy & Security, Allow applications from: App Store & Known Developers.", weight=3),
    Check("mac.updates", "Security fixes install themselves", "software", "Most attacks use holes that are already fixed.", "defaults read /Library/Preferences/com.apple.SoftwareUpdate CriticalUpdateInstall 2>/dev/null || echo 1", r"^1", "for k in AutomaticCheckEnabled AutomaticDownload CriticalUpdateInstall ConfigDataInstall; do defaults write /Library/Preferences/com.apple.SoftwareUpdate $k -bool true; done", "defaults write /Library/Preferences/com.apple.SoftwareUpdate CriticalUpdateInstall -bool false", weight=3),
    Check("mac.guest", "The guest account is off", "software", "A way in without a password.", "defaults read /Library/Preferences/com.apple.loginwindow GuestEnabled 2>/dev/null || echo 0", r"^0", "defaults write /Library/Preferences/com.apple.loginwindow GuestEnabled -bool false", "defaults write /Library/Preferences/com.apple.loginwindow GuestEnabled -bool true"),
    Check("mac.ads", "Apple's ads don't follow you", "privacy", "Turns off personalised ads.", "defaults read com.apple.AdLib allowApplePersonalizedAdvertising 2>/dev/null || echo 1", r"^0", "defaults write com.apple.AdLib allowApplePersonalizedAdvertising -bool false", "defaults write com.apple.AdLib allowApplePersonalizedAdvertising -bool true", admin=False, weight=1),
    Check("mac.reports", "Usage reports aren't sent to Apple", "privacy", "What you do stays on this Mac.", "defaults read '/Library/Application Support/CrashReporter/DiagnosticMessagesHistory.plist' AutoSubmit 2>/dev/null || echo 0", r"^0", "defaults write '/Library/Application Support/CrashReporter/DiagnosticMessagesHistory.plist' AutoSubmit -bool false", "defaults write '/Library/Application Support/CrashReporter/DiagnosticMessagesHistory.plist' AutoSubmit -bool true", weight=1),
)


def _sh(text: str, seconds: int = 60) -> tuple[int, str]:
    """Run a fixed shell script.

    Args:
        text (str): The script.
        seconds (int): How long it may take. Defaults to ``60``.

    Returns:
        tuple[int, str]: The exit status and what it printed.
    """
    r = subprocess.run(["sh", "-c", text], capture_output=True, text=True, timeout=seconds, stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout or r.stderr).strip()[:4000]


def _root(text: str, seconds: int = 600) -> None:
    """Run a fixed shell script as administrator; the system asks for the password itself.

    Args:
        text (str): The script.
        seconds (int): How long it may take. Defaults to ``600``.

    Raises:
        ShieldError: When it was refused or failed.
    """
    if os.geteuid() == 0:
        args = ["sh", "-c", text]
    elif sys.platform == "darwin":
        args = ["osascript", "-e", "on run argv", "-e", "do shell script (item 1 of argv) with administrator privileges", "-e", "end run", text]
    elif shutil.which("pkexec"):
        args = ["pkexec", "sh", "-c", text]
    else:
        raise ShieldError("This needs administrator rights, and there is no pkexec here to ask for them")
    r = subprocess.run(args, capture_output=True, text=True, timeout=seconds, stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace")
    if r.returncode in (126, 127) or "User canceled" in r.stderr:
        raise ShieldError("The system asked for permission and didn't get it, so nothing was changed")
    if r.returncode:
        raise ShieldError((r.stderr or r.stdout).strip()[-300:] or f"Error {r.returncode}")


def _fine(c: Check, text: str) -> bool:
    """Whether a Linux or macOS check is in order.

    Args:
        c (Check): The check.
        text (str): What was read.

    Returns:
        bool: True if so.
    """
    import re
    if c.ok == "KERNEL":
        have = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
        return all(not have.get(k) or (int(have[k]) >= v if v else int(have[k]) == 0) for k, v in _SYSCTL.items() if have.get(k, "0").lstrip("-").isdigit())
    return re.search(c.ok, text) is not None


# -- one door for all three ----------------------------------------------------------------------------------------------
class Shield:
    """The checks for the computer this runs on, with a record of every change."""

    def __init__(self, folder: Any, system: str = "") -> None:
        """Choose the list for this system.

        Args:
            folder (Any): Where the record is kept.
            system (str): ``windows``, ``linux`` or ``mac``; found out when empty. Defaults to ``''``.
        """
        self.system = system or {"win32": "windows", "darwin": "mac"}.get(sys.platform, "linux")
        self.checks = {c.id: c for c in {"windows": WINDOWS, "mac": MAC}.get(self.system, LINUX)}
        self._file, self._lock = Path(folder) / "shield.json", threading.RLock()

    # -- the record ------------------------------------------------------------------------------------------------
    def journal(self) -> list[dict]:
        """What was changed, oldest first.

        Returns:
            list[dict]: ``number``, ``id``, ``at``, ``before`` and ``undone``.
        """
        try:
            return json.loads(self._file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

    def _write(self, rows: list[dict]) -> None:
        """Replace the record in one step, so a crash never leaves half of it.

        Args:
            rows (list[dict]): All of it.
        """
        self._file.parent.mkdir(parents=True, exist_ok=True)
        part = self._file.with_suffix(".part")
        part.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        os.replace(part, self._file)

    def _note(self, id: str, before: Any) -> int:
        """Write a change down.

        Args:
            id (str): The check.
            before (Any): The state it replaced.

        Returns:
            int: Its number.
        """
        rows = self.journal()
        n = max((r["number"] for r in rows), default=0) + 1
        self._write([*rows, {"number": n, "id": id, "at": time.time(), "before": before, "undone": False}])
        return n

    # -- looking ---------------------------------------------------------------------------------------------------
    def _read(self, ids: list[str], admin: bool) -> dict:
        """Read the state of some checks.

        Args:
            ids (list[str]): Which.
            admin (bool): Ask for administrator rights, to see everything.

        Returns:
            dict: By check, ``ok`` and ``value``, or ``error``.
        """
        if self.system == "windows":
            return run_windows(script([self.checks[i] for i in ids], "look"), admin)
        out = {}
        for i in ids:
            try:
                text = _sh(self.checks[i].get)[1]
                out[i] = {"error": text} if text.startswith("SKIP") else {"ok": _fine(self.checks[i], text), "value": text}
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                out[i] = {"error": str(exc)}
        return out

    def audit(self, admin: bool = False) -> dict:
        """Look at everything. Nothing is changed.

        Args:
            admin (bool): Ask for administrator rights, to see the few things Windows hides. Defaults to ``False``.

        Returns:
            dict: ``system``, ``name``, ``version`` and ``checks``.
        """
        with self._lock:
            seen = self._read(list(self.checks), admin)
        rows = []
        for c in self.checks.values():
            r = seen.get(c.id) or {"error": "no answer"}
            why = str(r.get("error") or "")
            state = "skip" if why.startswith("SKIP") else "unknown" if why else "ok" if r.get("ok") else "open"
            rows.append({"id": c.id, "state": state, "value": why[5:] if state == "skip" else ("Only an administrator can see this" if "ADMIN" in why else why) if why else r.get("value")})
        return {"system": self.system, "name": f"{platform.system()} {platform.release()}", "version": VERSION, "at": time.time(), "checks": rows}

    # -- changing --------------------------------------------------------------------------------------------------
    def apply(self, ids: list[str]) -> list[dict]:
        """Make some changes. Whoever calls this has asked first.

        Args:
            ids (list[str]): The checks to put right.

        Returns:
            list[dict]: For each: ``id``, ``done``, ``ok``, ``number`` in the record and ``error``.

        Raises:
            ShieldError: For something that isn't on the list.
        """
        want = [self._known(i) for i in dict.fromkeys(ids)]
        out: list[dict] = []
        with self._lock:
            for admin in (False, True):                        # your own settings without extra rights, the rest with one question
                group = [c for c in want if c.admin == admin]
                if not group:
                    continue
                try:
                    got = run_windows(script(group, "fix"), admin, 900) if self.system == "windows" else self._change(group, admin)
                except ShieldError as exc:
                    out += [{"id": c.id, "done": False, "ok": False, "error": str(exc)} for c in group]
                    continue
                for c in group:
                    r = got.get(c.id) or {"error": "no answer"}
                    # a change that broke off half way is written down too, so that what it did can be put back
                    n = self._note(c.id, r["before"]) if "before" in r else 0
                    out.append({"id": c.id, "done": bool(r.get("done")), "ok": bool(r.get("ok")), "number": n, "error": str(r.get("error") or "")})
        return out

    def _change(self, group: list[Check], admin: bool) -> dict:
        """The same for Linux and macOS.

        Args:
            group (list[Check]): The checks.
            admin (bool): Whether they need administrator rights.

        Returns:
            dict: By check, ``before``, ``done``, ``ok`` and ``error``.
        """
        out = {}
        for c in group:
            r: dict = {"before": _sh(c.get)[1], "done": False}
            try:
                if admin:
                    _root(c.fix)
                else:
                    code, said = _sh(c.fix)
                    if code:
                        raise ShieldError(said or f"Error {code}")
                r["done"], r["ok"] = True, _fine(c, _sh(c.get)[1])
            except (OSError, subprocess.SubprocessError) as exc:
                r["error"] = str(exc)
                if "didn't get it" in str(exc):
                    r.pop("before")
            out[c.id] = r
        return out

    def undo(self, numbers: list[int]) -> list[dict]:
        """Put changes back, the newest first, from this computer's own record.

        Args:
            numbers (list[int]): Their numbers.

        Returns:
            list[dict]: For each: ``id``, ``number``, ``done`` and ``error``.

        Raises:
            ShieldError: When there is nothing to undo.
        """
        with self._lock:
            rows = sorted((r for r in self.journal() if r["number"] in numbers and not r["undone"]), key=lambda r: -r["number"])
            if not rows:
                raise ShieldError("There is no such change to undo")
            out = []
            for admin in (False, True):
                group = {}
                for r in rows:
                    if self._known(r["id"], undo=True).admin == admin:
                        group[r["id"]] = r                                 # of two changes to one setting the oldest state counts
                if not group:
                    continue
                try:
                    got = self._back(group, admin)
                except ShieldError as exc:
                    got = {i: {"done": False, "error": str(exc)} for i in group}
                gone = {r["number"] for r in rows if (got.get(r["id"]) or {}).get("done")}
                self._write([{**r, "undone": r["undone"] or r["number"] in gone} for r in self.journal()])
                out += [{"id": i, "number": r["number"], "done": bool((got.get(i) or {}).get("done")), "error": str((got.get(i) or {"error": "no answer"}).get("error") or "")} for i, r in group.items()]
            return out

    def _back(self, group: dict, admin: bool) -> dict:
        """Undo a group that needs the same rights.

        Args:
            group (dict): Check to its line in the record.
            admin (bool): Whether they need administrator rights.

        Returns:
            dict: By check, ``done`` and ``error``.
        """
        if self.system == "windows":
            return run_windows(script([self.checks[i] for i in group], "undo", {i: r["before"] for i, r in group.items()}), admin, 900)
        out = {}
        for i, r in group.items():
            c = self.checks[i]
            try:
                if not _fine(c, str(r["before"])):                         # it was fine before: nothing to put back
                    if admin:
                        _root(c.undo)
                    elif _sh(c.undo)[0]:
                        raise ShieldError("The setting couldn't be put back")
                out[i] = {"done": True}
            except (OSError, subprocess.SubprocessError) as exc:
                out[i] = {"done": False, "error": str(exc)}
        return out

    def _known(self, id: str, undo: bool = False) -> Check:
        """A check from the list.

        Args:
            id (str): Its id.
            undo (bool): Whether it is to be undone. Defaults to ``False``.

        Returns:
            Check: The check.

        Raises:
            ShieldError: When it isn't on the list, or only you can do it.
        """
        c = self.checks.get(str(id))
        if c is None:
            raise ShieldError(f"\"{str(id)[:40]}\" isn't on this computer's list")
        if not c.fix:
            raise ShieldError(f"{c.title}: only you can do this. {c.how}")
        return c


def describe(system: str) -> dict:
    """The list for a system, to show next to what a device reported.

    Args:
        system (str): ``windows``, ``linux`` or ``mac``.

    Returns:
        dict: Check id to its texts.
    """
    return {c.id: {"title": c.title, "area": c.area, "why": c.why, "how": c.how, "note": c.note, "weight": c.weight, "admin": c.admin, "strict": c.strict, "restart": c.restart, "auto": bool(c.fix)} for c in {"windows": WINDOWS, "mac": MAC, "linux": LINUX}.get(system, ())}
