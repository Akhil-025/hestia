"""
modules/tethys/readback.py

How Tethys finds out whether a change really happened.

A command can end without an error and still have changed nothing. So after every change the state is read again, in the same process, and
compared with what was asked. Each changing operation has one of these:

* ``CHECKS``: PowerShell that gives true when the wanted state is there. It sees ``$P``, ``$On``, ``$B`` (the state before) and ``$R.output``.
* registry writes: ``RegSet`` notes what it wrote and every value is read back; nothing has to be listed here.
* ``MANUAL``: what to look at yourself, where Windows has no answer that could be trusted.

``kind`` tells which one an operation has. tests/test_readback.py fails when an operation has none, and runs the checks in PowerShell
against a state that is right and one that is wrong.
"""
from __future__ import annotations

import re
from typing import Optional

from modules.tethys.catalog import CATALOG, READ, Op

_A = "$a = @(Get-NetAdapter | Where-Object { $_.Name -eq $P.nic -or $_.InterfaceDescription -eq $P.nic })[0]; "
_HERE = "$r = Get-NetRoute -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue | Sort-Object { $_.RouteMetric + $_.InterfaceMetric } | Select-Object -First 1; $a = Get-NetAdapter -InterfaceIndex $r.ifIndex; "
_D = "$d = @(Get-PnpDevice -ErrorAction SilentlyContinue | Where-Object { $_.InstanceId -eq $P.name -or $_.FriendlyName -eq $P.name }); if (-not $d.Count) { $d = @(Get-PnpDevice | Where-Object { $_.FriendlyName -and $_.FriendlyName.ToLower().Contains($P.name.ToLower()) }) }; "
_S = "$s = Get-Service -Name $P.name -ErrorAction SilentlyContinue; if (-not $s) { $s = @(Get-Service -DisplayName $P.name -ErrorAction SilentlyContinue)[0] }; "
_PROC = "$n = $P.name -replace '\\.exe$', ''; $p0 = if ($n -match '^\\d+$') { @(Get-Process -Id ([int]$n) -ErrorAction SilentlyContinue) } else { @(Get-Process -Name $n -ErrorAction SilentlyContinue) }; "
_AUTO_DNS = "-not (RegGet \"HKLM\\SYSTEM\\CurrentControlSet\\Services\\Tcpip\\Parameters\\Interfaces\\$($a.InterfaceGuid)\" 'NameServer').value"
_DNS = "$have = @((Get-DnsClientServerAddress -InterfaceIndex $a.ifIndex -AddressFamily IPv4).ServerAddresses); ($have -join ',') -eq (@($P.servers) -join ',')"
_IP = "$i = @(Get-NetIPAddress -InterfaceIndex $a.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object { $_.IPAddress -eq $P.ip -and [int]$_.PrefixLength -eq [int]$n }); $i.Count -eq 1 -and \"$((Get-NetIPInterface -InterfaceIndex $a.ifIndex -AddressFamily IPv4).Dhcp)\" -eq 'Disabled'"
_WINGET = "$w = (Get-Command winget.exe -ErrorAction SilentlyContinue).Source; "
_LISTED = _WINGET + "Look $w list {what} --exact --accept-source-agreements --disable-interactivity | Out-Null; $LASTEXITCODE -eq 0"
_UNINSTALL = "@(Get-ItemProperty @('HKLM:\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\*', 'HKLM:\\SOFTWARE\\WOW6432Node\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\*', 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\*') -ErrorAction SilentlyContinue | Where-Object DisplayName -eq $P.name).Count"
_TASK = "$t = @(Get-ScheduledTask -TaskName $P.name -ErrorAction SilentlyContinue); "
_BOOT = "@(Look bcdedit.exe /enum '{0}') -match '{1}'"
_SHUTDOWN = "[bool]@(Get-WinEvent -FilterHashtable @{{ LogName = 'System'; Id = {0}; StartTime = (Get-Date).AddMinutes(-3) }} -ErrorAction SilentlyContinue).Count"
_QUOTA = "[int]@(Get-CimInstance Win32_QuotaSetting | Where-Object { \"$($_.VolumePath)\" -like \"$($P.letter):*\" })[0].State"
_ACL = "$rules = @((Get-Acl -LiteralPath $P.path).Access | Where-Object { \"$($_.IdentityReference)\" -eq $P.who -or \"$($_.IdentityReference)\" -like \"*\\$($P.who)\" }); "
_PLANS = "@(Look powercfg.exe /list | Where-Object { $_ -match [regex]::Escape(\"($($P.name))\") }).Count"
_ENV = "$v = RegGet '{0}' {1}; "
_MACHINE = r"HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment"
_BIT = "[bool]((Get-Item -LiteralPath $P.path -Force).Attributes -band [IO.FileAttributes]::{0})"
_JOBS = "Look at the program in Task Manager under load; Windows doesn't tell other programs about such a limit"

CHECKS: dict[str, str] = {
    # hardware and drivers
    "hw.enable": _D + "$d.Count -eq 1 -and \"$($d[0].Status)\" -eq 'OK'",
    "hw.disable": _D + "$d.Count -eq 1 -and \"$($d[0].Status)\" -ne 'OK'",
    "hw.bluetooth_remove": _D + "-not @($d | Where-Object Class -eq 'Bluetooth').Count",
    "hw.usb_sleep": _D + "$x = @(Get-CimInstance -Namespace root\\wmi -ClassName MSPower_DeviceEnable | Where-Object { $_.InstanceName -like \"$($d[0].InstanceId)*\" }); $x.Count -and -not @($x | Where-Object { $_.Enable -ne ($P.do -eq 'allow') }).Count",
    "drivers.install": "[bool](@(Look pnputil.exe /enum-drivers) -match [regex]::Escape((Split-Path $P.file -Leaf))).Count",
    "drivers.remove": "-not (@(Look pnputil.exe /enum-drivers) -match [regex]::Escape($P.name)).Count",
    "drivers.rollback": _D + "$d.Count -eq 1 -and \"$($d[0].Status)\" -eq 'OK' -and [bool](Get-PnpDeviceProperty -InstanceId $d[0].InstanceId -KeyName DEVPKEY_Device_DriverInfPath).Data",
    "drivers.backup": "@(Get-ChildItem -LiteralPath $P.folder -Filter *.inf -Recurse).Count -ge 1",
    "printers.clear": "\"$((Get-Service Spooler).Status)\" -eq 'Running' -and -not @(Get-ChildItem \"$env:SystemRoot\\System32\\spool\\PRINTERS\" -File).Count",
    "printers.default": "(Get-CimInstance Win32_Printer -Filter 'Default=TRUE').Name -eq $P.name",
    "printers.add": "(Get-Printer -Name $P.name -ErrorAction SilentlyContinue).PortName -eq \"IP_$($P.ip)\"",
    "printers.remove": "-not (Get-Printer -Name $P.name -ErrorAction SilentlyContinue)",
    # programs
    "process.start": "[bool](Get-Process -Id ([int]@($R.output)[-1]) -ErrorAction SilentlyContinue)",
    "process.start_admin": "[bool]@(Get-Process -Name ([IO.Path]::GetFileNameWithoutExtension($P.program)) -ErrorAction SilentlyContinue).Count",
    "process.stop": _PROC + "-not $p0.Count",
    "process.suspend": _PROC + "$p0.Count -and -not @($p0 | ForEach-Object Threads | Where-Object { \"$($_.WaitReason)\" -ne 'Suspended' }).Count",
    "process.resume": _PROC + "$p0.Count -and [bool]@($p0 | ForEach-Object Threads | Where-Object { \"$($_.WaitReason)\" -ne 'Suspended' }).Count",
    "process.priority": _PROC + "$l = @{ 'low' = 'Idle'; 'below normal' = 'BelowNormal'; 'normal' = 'Normal'; 'above normal' = 'AboveNormal'; 'high' = 'High' }[\"$($P.level)\"]; $p0.Count -and -not @($p0 | Where-Object { \"$($_.PriorityClass)\" -ne $l }).Count",
    "process.affinity": _PROC + "$m = [long][Math]::Pow(2, $P.n) - 1; $p0.Count -and -not @($p0 | Where-Object { [long]$_.ProcessorAffinity -ne $m }).Count",
    "process.set_execution_policy": "\"$(Get-ExecutionPolicy -Scope CurrentUser)\" -eq $P.policy",
    "apps.install": _LISTED.replace("{what}", "$P.name"), "apps.install_to": _LISTED.replace("{what}", "$P.name"),
    "apps.uninstall": _LISTED.replace("{what}", "$P.name").replace("$LASTEXITCODE -eq 0", "$LASTEXITCODE -ne 0"),
    "apps.update": _WINGET + "$was = @(Look $w list $P.name --exact --upgrade-available --accept-source-agreements --disable-interactivity); $LASTEXITCODE -ne 0 -or -not ($was -match [regex]::Escape($P.name)).Count",
    "apps.export": "(Test-Path -LiteralPath $P.file) -and [bool](Get-Content -LiteralPath $P.file -Raw | ConvertFrom-Json).Sources",
    "apps.msi": "$i = New-Object -ComObject WindowsInstaller.Installer; $get = [Reflection.BindingFlags]::GetProperty; $do = [Reflection.BindingFlags]::InvokeMethod; $db = $i.GetType().InvokeMember('OpenDatabase', $do, $null, $i, @($P.file, 0)); $q = $db.GetType().InvokeMember('OpenView', $do, $null, $db, @(\"SELECT Value FROM Property WHERE Property='ProductCode'\")); "
                "$q.GetType().InvokeMember('Execute', $do, $null, $q, $null) | Out-Null; $row = $q.GetType().InvokeMember('Fetch', $do, $null, $q, $null); $code = $row.GetType().InvokeMember('StringData', $get, $null, $row, 1); "
                "[bool]@('HKLM:\\SOFTWARE', 'HKLM:\\SOFTWARE\\WOW6432Node', 'HKCU:\\Software' | Where-Object { Test-Path -LiteralPath \"$_\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\$code\" }).Count",
    "apps.msi_remove": f"{_UNINSTALL} -eq 0", "apps.msi_repair": f"{_UNINSTALL} -ge 1", "apps.msi_service": "[bool](Get-Service msiserver -ErrorAction SilentlyContinue)",
    "apps.msix": "Add-Type -AssemblyName System.IO.Compression.FileSystem; $z = [IO.Compression.ZipFile]::OpenRead($P.file); try { $e = $z.Entries | Where-Object { $_.FullName -in 'AppxManifest.xml', 'AppxMetadata/AppxBundleManifest.xml' } | Select-Object -First 1; $sr = New-Object IO.StreamReader $e.Open(); [xml]$x = $sr.ReadToEnd(); $sr.Close() } finally { $z.Dispose() }; $id = $x.DocumentElement.Identity.Name; [bool]@(Get-AppxPackage -Name $id).Count",
    "apps.store_remove": "-not @(Get-AppxPackage -Name $P.name).Count", "apps.store_reset": "$a = @(Get-AppxPackage -Name $P.name); $a.Count -eq 1 -and \"$($a[0].Status)\" -eq 'Ok'",
    "apps.default_folder": "((Get-Content -LiteralPath (Join-Path $env:LOCALAPPDATA 'Packages\\Microsoft.DesktopAppInstaller_8wekyb3d8bbwe\\LocalState\\settings.json') -Raw) | ConvertFrom-Json).installBehavior.defaultInstallRoot -eq $P.folder",
    "apps.compat_clear": "-not (RegGet 'HKCU\\Software\\Microsoft\\Windows NT\\CurrentVersion\\AppCompatFlags\\Layers' $P.program).exists",
    # protection
    "defender.scan": "$x = Get-MpComputerStatus; $t = if ($P.kind -eq 'full') { $x.FullScanEndTime } else { $x.QuickScanEndTime }; $t -and $t -gt (Get-Date).AddMinutes(-15)",
    "defender.update": "(Get-MpComputerStatus).AntivirusSignatureAge -le 1", "defender.on": "[bool](Get-MpComputerStatus).RealTimeProtectionEnabled", "defender.off": "-not (Get-MpComputerStatus).RealTimeProtectionEnabled",
    "defender.exclude": "@((Get-MpPreference).ExclusionPath) -contains $P.path", "defender.include": "@((Get-MpPreference).ExclusionPath) -notcontains $P.path",
    "defender.folders": "([int](Get-MpPreference).EnableControlledFolderAccess -eq 1) -eq $On", "defender.folder_allow": "@((Get-MpPreference).ControlledFolderAccessAllowedApplications) -contains $P.program",
    "firewall.on": "-not @(Get-NetFirewallProfile | Where-Object { \"$($_.Enabled)\" -ne 'True' }).Count", "firewall.off_all": "-not @(Get-NetFirewallProfile | Where-Object { \"$($_.Enabled)\" -ne 'False' }).Count",
    "firewall.off": "\"$((Get-NetFirewallProfile -Name $P.which).Enabled)\" -eq 'False'",
    "firewall.port": "[bool]@(Get-NetFirewallRule -DisplayName \"Tethys $($P.do) $($P.proto) $($P.port)\" -ErrorAction SilentlyContinue | Where-Object { \"$($_.Enabled)\" -eq 'True' -and \"$($_.Action)\" -eq $P.do }).Count",
    "firewall.program": "[bool]@(Get-NetFirewallRule -DisplayName \"Tethys $($P.do) $(Split-Path $P.program -Leaf)\" -ErrorAction SilentlyContinue | Where-Object { \"$($_.Enabled)\" -eq 'True' -and \"$($_.Action)\" -eq $P.do }).Count",
    "firewall.rule_enable": "$f = @(Get-NetFirewallRule -DisplayName $P.name); $f.Count -and -not @($f | Where-Object { \"$($_.Enabled)\" -ne 'True' }).Count",
    "firewall.rule_disable": "$f = @(Get-NetFirewallRule -DisplayName $P.name); $f.Count -and -not @($f | Where-Object { \"$($_.Enabled)\" -ne 'False' }).Count",
    "firewall.rule_delete": "-not @(Get-NetFirewallRule -DisplayName $P.name -ErrorAction SilentlyContinue).Count",
    "credentials.add": "[bool](@(Look cmdkey.exe /list) -match [regex]::Escape($P.target)).Count", "credentials.delete": "-not (@(Look cmdkey.exe /list) -match \"=$([regex]::Escape($P.target))\\s*$\").Count",
    "certs.import": "Test-Path -LiteralPath \"Cert:\\LocalMachine\\Root\\$(@($R.output)[-1])\"", "certs.delete": "-not (Test-Path -LiteralPath \"Cert:\\CurrentUser\\My\\$($P.thumb)\")",
    "efs.encrypt": _BIT.format("Encrypted") + " -eq ($P.act -eq 'encrypt')",
    "policy.password_length": "$t = @((Look net.exe accounts) | Where-Object { $_ -match ':\\s+\\S+' } | ForEach-Object { ($_ -split ':\\s+')[-1].Trim() }); [int]$t[3] -eq [int]$P.n",
    "policy.password_age": "$t = @((Look net.exe accounts) | Where-Object { $_ -match ':\\s+\\S+' } | ForEach-Object { ($_ -split ':\\s+')[-1].Trim() }); $t[2] -eq \"$($P.n)\"",
    "policy.password_forever": "$t = @((Look net.exe accounts) | Where-Object { $_ -match ':\\s+\\S+' } | ForEach-Object { ($_ -split ':\\s+')[-1].Trim() }); $t.Count -ge 8 -and $t[2] -notmatch '^\\d+$'",
    "policy.lockout": "$t = @((Look net.exe accounts) | Where-Object { $_ -match ':\\s+\\S+' } | ForEach-Object { ($_ -split ':\\s+')[-1].Trim() }); if ([int]$P.n) { $t[5] -eq \"$($P.n)\" } else { $t.Count -ge 8 -and $t[5] -notmatch '^[1-9]' }",
    "policy.clear": "-not (RegGet $P.key $P.name).exists",
    "sandbox.open": "[bool]@(Get-Process -Name WindowsSandbox* -ErrorAction SilentlyContinue).Count",
    # network
    "net.static": _A + "$n = $P.prefix; " + _IP, "net.mask": _A + "$n = (-join (($P.mask -split '\\.') | ForEach-Object { [Convert]::ToString([int]$_, 2).PadLeft(8, '0') })).TrimEnd('0').Length; " + _IP,
    "net.dhcp": _A + "\"$((Get-NetIPInterface -InterfaceIndex $a.ifIndex -AddressFamily IPv4).Dhcp)\" -eq 'Enabled'",
    "net.dns": _A + _DNS, "net.dns_here": _HERE + _DNS, "net.dns_auto": _A + _AUTO_DNS, "net.dns_auto_here": _HERE + _AUTO_DNS,
    "net.renew": "[bool]@(Get-NetIPConfiguration | Where-Object IPv4DefaultGateway).Count",
    "net.enable": _A + "$a -and \"$($a.Status)\" -ne 'Disabled'", "net.disable": _A + "$a -and \"$($a.Status)\" -eq 'Disabled'", "net.restart": _A + "$a -and \"$($a.Status)\" -ne 'Disabled'",
    "net.profile": "\"$((Get-NetConnectionProfile -Name $P.name).NetworkCategory)\" -eq $P.kind",
    "net.route_add": "[bool]@(Get-NetRoute -DestinationPrefix $P.dest -ErrorAction SilentlyContinue | Where-Object NextHop -eq $P.gw).Count", "net.route_remove": "-not @(Get-NetRoute -DestinationPrefix $P.dest -ErrorAction SilentlyContinue).Count",
    "net.bridge": "[bool]@(Get-NetAdapter -IncludeHidden | Where-Object { $_.InterfaceDescription -match 'Bridge' -and \"$($_.Status)\" -ne 'Not Present' }).Count", "net.unbridge": "-not @(Get-NetAdapter -IncludeHidden | Where-Object { $_.InterfaceDescription -match 'Bridge' -and \"$($_.Status)\" -ne 'Not Present' }).Count",
    "net.binding": _A + "$c = @{ 'ipv6' = 'ms_tcpip6'; 'ipv4' = 'ms_tcpip'; 'file sharing' = 'ms_server'; 'microsoft client' = 'ms_msclient' }[$P.part]; [bool](Get-NetAdapterBinding -Name $a.Name -ComponentID $c).Enabled -eq $On",
    "net.discovery": "$f = @(Get-NetFirewallRule -Group '@FirewallAPI.dll,-32752' | Where-Object { \"$($_.Profile)\" -match 'Private' }); $f.Count -and -not @($f | Where-Object { (\"$($_.Enabled)\" -eq 'True') -ne $On }).Count",
    "hosts.add": "[bool]@(Get-Content -LiteralPath \"$env:SystemRoot\\System32\\drivers\\etc\\hosts\" | Where-Object { $_ -notmatch '^\\s*#' -and ($_ -split '\\s+')[0] -eq $P.ip -and ($_ -split '\\s+') -contains $P.host }).Count",
    "hosts.remove": "-not @(Get-Content -LiteralPath \"$env:SystemRoot\\System32\\drivers\\etc\\hosts\" | Where-Object { $_ -notmatch '^\\s*#' -and ($_ -split '\\s+') -contains $P.host }).Count",
    "smb.v1_off": "-not (Get-SmbServerConfiguration).EnableSMB1Protocol", "smb.option": "$x = Get-SmbServerConfiguration; [bool]$(if ($P.what -eq 'signing') { $x.RequireSecuritySignature } else { $x.EncryptData }) -eq $On",
    "shares.add": "(Get-SmbShare -Name $P.name -ErrorAction SilentlyContinue).Path -eq $P.path", "shares.remove": "-not (Get-SmbShare -Name $P.name -ErrorAction SilentlyContinue)",
    "qos.limit": "[uint64](Get-NetQosPolicy -Name \"Tethys $($P.program)\" -ErrorAction SilentlyContinue).ThrottleRateAction -gt 0", "qos.remove": "-not (Get-NetQosPolicy -Name \"Tethys $($P.program)\" -ErrorAction SilentlyContinue)",
    # files
    "files.new_folder": "Test-Path -LiteralPath $P.path -PathType Container", "files.new_file": "Test-Path -LiteralPath $P.path -PathType Leaf", "files.delete": "-not (Test-Path -LiteralPath $P.path)", "files.delete_forever": "-not (Test-Path -LiteralPath $P.path)",
    "files.rename": "(Test-Path -LiteralPath (Join-Path (Split-Path $P.path) $P.name)) -and (($P.name -eq (Split-Path $P.path -Leaf)) -or -not (Test-Path -LiteralPath $P.path))",
    "files.move": "(Test-Path -LiteralPath \"$B\") -and -not (Test-Path -LiteralPath $P.path)",
    "files.copy": "$t = @($R.output)[-1]; $size = { param($d) $f = @(Get-ChildItem -LiteralPath $d -Recurse -File -Force); \"$($f.Count) $([long]($f | Measure-Object Length -Sum).Sum)\" }; (Test-Path -LiteralPath $t) -and (& $size $P.path) -eq (& $size $t)",
    "files.migrate": "$size = { param($d) $f = @(Get-ChildItem -LiteralPath $d -Recurse -File -Force); \"$($f.Count) $([long]($f | Measure-Object Length -Sum).Sum)\" }; (Test-Path -LiteralPath $P.dst) -and (& $size $P.path) -eq (& $size $P.dst)",
    "files.batch_move": "-not @(@($B) | Where-Object { $_ } | Where-Object { (Test-Path -LiteralPath (Join-Path $P.path $_)) -or -not (Test-Path -LiteralPath (Join-Path $P.dst $_)) }).Count",
    "files.batch_delete": "-not @(Get-ChildItem -LiteralPath $P.path -File | Where-Object Extension -eq $P.ext).Count",
    "files.batch_rename": "-not @(@($B) | Where-Object { $_ } | Where-Object { -not (Test-Path -LiteralPath (Join-Path $P.path $_.Replace($P.old, $P.new))) -or ($P.old -ne $P.new) -and (Test-Path -LiteralPath (Join-Path $P.path $_)) }).Count",
    "files.hide": _BIT.format("Hidden") + " -eq ($P.act -ne 'unhide')", "attr.hidden": _BIT.format("Hidden") + " -eq ($P.state -notlike 'not *')", "attr.readonly": _BIT.format("ReadOnly") + " -eq ($P.state -notlike 'not *')", "attr.system": _BIT.format("System") + " -eq ($P.state -notlike 'not *')",
    "acl.grant": _ACL + "$w = @{ 'read' = 'ReadAndExecute'; 'write' = 'Modify'; 'full' = 'FullControl' }[($P.level -split ' ')[0]]; if (-not $w) { $w = 'ReadAndExecute' }; [bool]@($rules | Where-Object { \"$($_.AccessControlType)\" -eq 'Allow' -and ($_.FileSystemRights -band [Security.AccessControl.FileSystemRights]$w) -eq [Security.AccessControl.FileSystemRights]$w }).Count",
    "acl.revoke": _ACL + "-not @($rules | Where-Object { -not $_.IsInherited -and \"$($_.AccessControlType)\" -eq 'Allow' }).Count", "acl.own": "(Get-Acl -LiteralPath $P.path).Owner -like \"*\\$env:USERNAME\"",
    "acl.reset": "-not @((Get-Acl -LiteralPath $P.path).Access | Where-Object { -not $_.IsInherited }).Count",
    "links.symlink": "(Get-Item -LiteralPath $P.path -Force).LinkType -eq 'SymbolicLink'", "links.junction": "(Get-Item -LiteralPath $P.path -Force).LinkType -eq 'Junction'", "links.remove": "-not (Get-Item -LiteralPath $P.path -Force -ErrorAction SilentlyContinue)",
    "mounts.add": "[bool]@(@((Get-Partition -DiskNumber $P.disk -PartitionNumber $P.part).AccessPaths) | Where-Object { \"$_\".TrimEnd('\\') -eq $P.path.TrimEnd('\\') }).Count",
    "mounts.remove": "-not @(@((Get-Partition -DiskNumber $P.disk -PartitionNumber $P.part).AccessPaths) | Where-Object { \"$_\".TrimEnd('\\') -eq $P.path.TrimEnd('\\') }).Count",
    # drives
    "quota.track": _QUOTA + " -eq 1", "quota.enforce": _QUOTA + " -eq 2", "quota.off": _QUOTA + " -eq 0",
    "quota.set": "[bool]@(Get-CimInstance Win32_DiskQuota | Where-Object { $_.QuotaVolume.DeviceID -eq \"$($P.letter):\" -and $_.User.Name -eq ($P.who -split '\\\\')[-1] -and [uint64]$_.Limit -eq [uint64]$P.limit }).Count",
    "disks.repair": "\"$((Get-Volume -DriveLetter $P.letter).HealthStatus)\" -eq 'Healthy'",
    "disks.create": "[bool]@(Get-Partition -DiskNumber $P.disk | Where-Object { [Math]::Abs([long]$_.Size - [long]$P.size) -lt 2MB }).Count",
    "disks.delete": "-not (Get-Partition -DriveLetter $P.letter -ErrorAction SilentlyContinue)", "disks.dismount": "-not (Get-Partition -DriveLetter $P.letter -ErrorAction SilentlyContinue)",
    "disks.resize": "[Math]::Abs([long](Get-Partition -DriveLetter $P.letter).Size - [long]$P.size) -lt 2MB", "disks.format": "(Get-Volume -DriveLetter $P.letter).FileSystem -eq $P.fs",
    "disks.letter": "[bool](Get-Partition -DriveLetter $P.new -ErrorAction SilentlyContinue) -and -not (Get-Partition -DriveLetter $P.letter -ErrorAction SilentlyContinue)",
    "disks.letter_assign": "\"$((Get-Partition -DiskNumber $P.disk -PartitionNumber $P.part).DriveLetter)\" -eq $P.letter", "disks.label": "(Get-Volume -DriveLetter $P.letter).FileSystemLabel -eq $P.name",
    "disks.eject": "-not (Test-Path \"$($P.letter):\\\")",
    "spaces.pool": "[bool](Get-StoragePool -FriendlyName $P.name -ErrorAction SilentlyContinue)", "spaces.disk": "[bool](Get-VirtualDisk -FriendlyName $P.name -ErrorAction SilentlyContinue)",
    "ntfs.compress": _BIT.format("Compressed") + " -eq ($P.act -eq 'compress')",
    "ntfs.last_access": "(([long](RegGet 'HKLM\\SYSTEM\\CurrentControlSet\\Control\\FileSystem' 'NtfsDisableLastAccessUpdate').value -band 1) -eq 0) -eq $On",
    "bitlocker.on": "\"$((Get-BitLockerVolume -MountPoint \"$($P.letter):\").VolumeStatus)\" -in 'EncryptionInProgress', 'FullyEncrypted'",
    "bitlocker.off": "\"$((Get-BitLockerVolume -MountPoint \"$($P.letter):\").VolumeStatus)\" -in 'DecryptionInProgress', 'FullyDecrypted'", "bitlocker.pause": "\"$((Get-BitLockerVolume -MountPoint \"$($P.letter):\").ProtectionStatus)\" -eq 'Off'",
    # starting and recovery
    "recovery.enable": "[bool](@(Look reagentc.exe /info) -match 'Enabled').Count", "recovery.disable": "[bool](@(Look reagentc.exe /info) -match 'Disabled').Count", "recovery.restart": _SHUTDOWN.format(1074), "recovery.drive": "[bool]@(Get-Process -Name RecoveryDrive -ErrorAction SilentlyContinue).Count",
    "boot.timeout": "[bool](@(Look bcdedit.exe /enum '{bootmgr}') -match \"^timeout\\s+$($P.n)\\s*$\").Count",
    "boot.default": "[bool](@(Look bcdedit.exe /enum '{bootmgr}' /v) -match \"^default\\s+\").Count -and ($P.id -eq '{current}' -or [bool](@(Look bcdedit.exe /enum '{bootmgr}') -match \"^default\\s+$([regex]::Escape($P.id))\").Count)",
    "boot.delete": "-not (@(Look bcdedit.exe /enum all) -match [regex]::Escape($P.id)).Count", "boot.safe": "[bool](" + _BOOT.replace("{0}", "{current}").replace("{1}", "^safeboot\\s+Minimal") + ").Count",
    "boot.normal": "-not (" + _BOOT.replace("{0}", "{current}").replace("{1}", "^safeboot") + ").Count", "boot.log": "[bool](" + _BOOT.replace("{0}", "{current}").replace("{1}", "^bootlog\\s+Yes") + ").Count -eq $On",
    "restore.create": "[bool]@(Get-ComputerRestorePoint | Where-Object Description -like \"Tethys $(Get-Date -Format 'yyyy-MM-dd')*\").Count",
    "restore.space": "$v = @(Get-CimInstance Win32_Volume -Filter \"DriveLetter='$($P.letter):'\")[0]; $x = @(Get-CimInstance Win32_ShadowStorage | Where-Object { $_.Volume.DeviceID -eq $v.DeviceID })[0]; $x -and [Math]::Abs(100 * [double]$x.MaxSpace / [double]$v.Capacity - $P.n) -lt 1",
    "repair.store": "\"$((Repair-WindowsImage -Online -CheckHealth -NoRestart).ImageHealthState)\" -eq 'Healthy'",
    "crash.clear": "-not @(Get-ChildItem \"$env:SystemRoot\\Minidump\\*.dmp\", \"$env:SystemRoot\\MEMORY.DMP\" -ErrorAction SilentlyContinue).Count",
    # tools for development
    "dev.flutter": "Test-Path -LiteralPath (Join-Path (Join-Path $P.folder 'flutter') 'bin\\flutter.bat')", "dev.java_home": "(RegGet 'HKCU\\Environment' 'JAVA_HOME').value -eq $P.folder", "dev.android_home": "(RegGet 'HKCU\\Environment' 'ANDROID_HOME').value -eq $P.folder", "dev.python_default": "(RegGet 'HKCU\\Environment' 'PY_PYTHON').value -eq $P.version",
    "wsl.install": "[bool](@(Look wsl.exe --list --quiet) -contains $P.name)", "wsl.remove": "@(Look wsl.exe --list --quiet) -notcontains $P.name", "wsl.backup": "(Test-Path -LiteralPath $P.file) -and (Get-Item -LiteralPath $P.file).Length -gt 1MB",
    "wsl.default": "@((Look wsl.exe --list --verbose) | Where-Object { $_ -match '^\\s*\\*' } | ForEach-Object { ($_ -replace '^\\s*\\*\\s*', '' -split '\\s+')[0] })[0] -eq $P.name", "wsl.stop": "-not (@(Look wsl.exe --list --verbose) -match '\\sRunning\\s').Count",
    "wsl.resources": "$l = @(Get-Content -LiteralPath (Join-Path $env:USERPROFILE '.wslconfig')); $l -contains \"memory=$([int]($P.memory / 1MB))MB\" -and $l -contains \"processors=$($P.n)\"",
    "vm.create": "[bool](Get-VM -Name $P.name -ErrorAction SilentlyContinue)", "vm.start": "\"$((Get-VM -Name $P.name).State)\" -in 'Running', 'Starting'", "vm.stop": "\"$((Get-VM -Name $P.name).State)\" -eq 'Off'", "vm.save": "\"$((Get-VM -Name $P.name).State)\" -eq 'Saved'", "vm.delete": "-not (Get-VM -Name $P.name -ErrorAction SilentlyContinue)",
    "vm.resources": "$x = Get-VM -Name $P.name; [long]$x.MemoryStartup -eq [long]$P.memory -and [int]$x.ProcessorCount -eq [int]$P.n", "vm.checkpoint": "[bool]@(Get-VMSnapshot -VMName $P.name | Where-Object { $_.CreationTime -gt (Get-Date).AddMinutes(-10) }).Count",
    "vm.switch_add": "\"$((Get-VMSwitch -Name $P.name -ErrorAction SilentlyContinue).SwitchType)\" -eq $P.kind", "vm.switch_external": "\"$((Get-VMSwitch -Name $P.name -ErrorAction SilentlyContinue).SwitchType)\" -eq 'External'", "vm.switch_remove": "-not (Get-VMSwitch -Name $P.name -ErrorAction SilentlyContinue)",
    "vm.connect": "[bool]@(Get-VMNetworkAdapter -VMName $P.name | Where-Object SwitchName -eq $P.switch).Count",
    "vhd.create": "[long](Get-VHD -Path $P.file).Size -eq [long]$P.size", "vhd.mount": "[bool](Get-DiskImage -ImagePath $P.file).Attached -eq ($P.act -eq 'mount')", "vhd.resize": "[long](Get-VHD -Path $P.file).Size -eq [long]$P.size",
    "docker.service": "\"$((Get-Service 'com.docker.service').Status)\" -eq $(if ($P.act -eq 'stop') { 'Stopped' } else { 'Running' })",
    "docker.engine": "$v = $P.value; try { $v = $P.value | ConvertFrom-Json } catch { }; $j = Get-Content -LiteralPath (Join-Path $env:USERPROFILE '.docker\\daemon.json') -Raw | ConvertFrom-Json; (ConvertTo-Json -InputObject $j.($P.name) -Depth 10 -Compress) -eq (ConvertTo-Json -InputObject $v -Depth 10 -Compress)",
    "docker.prune": "-not @(Look docker.exe ps --all --quiet --filter status=exited | Where-Object { $_ }).Count",
    # cleaning
    "clean.recycle": "-not (New-Object -ComObject Shell.Application).Namespace(10).Items().Count", "clean.updates": "-not @(Get-ChildItem -LiteralPath \"$env:SystemRoot\\SoftwareDistribution\\Download\" -Force).Count", "clean.old_windows": "-not (Test-Path \"$env:SystemDrive\\Windows.old\")",
    "clean.diagnostics": "-not @(\"$env:ProgramData\\Microsoft\\Windows\\WER\\ReportArchive\", \"$env:ProgramData\\Microsoft\\Windows\\WER\\ReportQueue\", \"$env:LOCALAPPDATA\\Microsoft\\Windows\\WER\\ReportArchive\" | Where-Object { Test-Path -LiteralPath $_ } | ForEach-Object { Get-ChildItem -LiteralPath $_ -Force }).Count",
    "clean.log_size": "[Math]::Abs([long](Get-WinEvent -ListLog $P.log).MaximumSizeInBytes - [long]$P.size) -le 65536",
    # power
    "power.hibernation": "([int](RegGet 'HKLM\\SYSTEM\\CurrentControlSet\\Control\\Power' 'HibernateEnabled').value -eq 1) -eq $On",
    "power.use": "$g = @{ 'balanced' = '381b4222-f694-41f0-9685-ff5bb260df2e'; 'high performance' = '8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c'; 'power saver' = 'a1841308-3541-4fab-bc81-f71556f20b4a' }[$P.plan.ToLower()]; if (-not $g) { $g = \"($($P.plan))\" }; ((Look powercfg.exe /getactivescheme) -join '') -match [regex]::Escape($g)",
    "power.create": f"{_PLANS} -ge 1", "power.delete": f"{_PLANS} -eq 0", "power.keep_on": _SHUTDOWN.format(1075),
    "power.restart": _SHUTDOWN.format(1074), "power.restart_in": _SHUTDOWN.format(1074), "power.shutdown": _SHUTDOWN.format(1074), "power.shutdown_in": _SHUTDOWN.format(1074),
    "gpu.limit": "[Math]::Abs([double]((Look nvidia-smi.exe '--query-gpu=power.limit' '--format=csv,noheader,nounits') -join '') - $P.n) -lt 1",
    # Windows itself
    "settings.open": "[bool]@(Get-Process -Name SystemSettings -ErrorAction SilentlyContinue).Count",
    "capabilities.add": "-not @(Get-WindowsCapability -Online -Name \"$($P.name)*\" | Where-Object { \"$($_.State)\" -notin 'Installed', 'InstallPending' }).Count",
    "capabilities.remove": "-not @(Get-WindowsCapability -Online -Name \"$($P.name)*\" | Where-Object { \"$($_.State)\" -eq 'Installed' }).Count",
    "services.start": _S + "\"$($s.Status)\" -eq 'Running'", "services.stop": _S + "\"$($s.Status)\" -eq 'Stopped'", "services.restart": _S + "\"$($s.Status)\" -eq 'Running'",
    "services.startup": _S + "\"$($s.StartType)\" -eq $P.mode",
    "accounts.add": "[bool](Get-LocalUser -Name $P.name -ErrorAction SilentlyContinue)", "accounts.password": "(Get-LocalUser -Name $P.name).PasswordLastSet -gt (Get-Date).AddMinutes(-5)", "accounts.enable": "[bool](Get-LocalUser -Name $P.name).Enabled", "accounts.disable": "-not (Get-LocalUser -Name $P.name).Enabled",
    "accounts.remove": "-not (Get-LocalUser -Name $P.name -ErrorAction SilentlyContinue)", "accounts.make_admin": "[bool]@(Get-LocalGroupMember -SID 'S-1-5-32-544' | Where-Object { $_.Name -like \"*\\$($P.name)\" }).Count", "accounts.make_standard": "-not @(Get-LocalGroupMember -SID 'S-1-5-32-544' | Where-Object { $_.Name -like \"*\\$($P.name)\" }).Count",
    "env.set_user": "(RegGet 'HKCU\\Environment' $P.name).value -eq $P.value", "env.delete_user": "-not (RegGet 'HKCU\\Environment' $P.name).exists", "env.set_machine": f"(RegGet '{_MACHINE}' $P.name).value -eq $P.value", "env.delete_machine": f"-not (RegGet '{_MACHINE}' $P.name).exists",
    "env.path_add_user": "@((RegGet 'HKCU\\Environment' 'Path').value -split ';') -contains $P.folder", "env.path_add_machine": f"@((RegGet '{_MACHINE}' 'Path').value -split ';') -contains $P.folder",
    "region.format": "(RegGet 'HKCU\\Control Panel\\International' 'LocaleName').value -eq $P.tag", "region.language_add": "@((Get-WinUserLanguageList).LanguageTag | Where-Object { $_ -eq $P.tag -or $_ -like \"$($P.tag)-*\" }).Count -ge 1", "region.language_remove": "@((Get-WinUserLanguageList).LanguageTag) -notcontains $P.tag",
    "time.zone": "$z = Get-TimeZone; $z.Id -eq $P.zone -or $z.StandardName -eq $P.zone -or $z.DisplayName -like \"*$($P.zone)*\"", "time.sync": "\"$((Get-Service w32time).Status)\" -eq 'Running' -and ((Look w32tm.exe /query /source) -join '') -notmatch 'Local CMOS|Free-running|0x8'",
    "activation.retry": "[bool]@(Get-CimInstance SoftwareLicensingProduct -Filter \"ApplicationID='55c92734-d682-4d71-983e-d6ec3f16059f' and PartialProductKey is not null\" | Where-Object LicenseStatus -eq 1).Count",
    "startup.remove": "-not (RegGet 'HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run' $P.name).exists",
    "tasks.run": _TASK + "$t.Count -eq 1 -and (\"$($t[0].State)\" -eq 'Running' -or ($t[0] | Get-ScheduledTaskInfo).LastRunTime -gt (Get-Date).AddMinutes(-3))", "tasks.enable": _TASK + "$t.Count -eq 1 -and \"$($t[0].State)\" -ne 'Disabled'", "tasks.disable": _TASK + "$t.Count -eq 1 -and \"$($t[0].State)\" -eq 'Disabled'",
    "tasks.delete": _TASK + "-not $t.Count", "tasks.daily": "[bool](Get-ScheduledTask -TaskName ('Tethys ' + [IO.Path]::GetFileNameWithoutExtension($P.program)) -ErrorAction SilentlyContinue)",
    "registry.create": "Test-Path -LiteralPath (RegPath $P.key)", "registry.delete_key": "-not (Test-Path -LiteralPath (RegPath $P.key))", "registry.delete_value": "-not (RegGet $P.key $P.name).exists", "registry.export": "(Test-Path -LiteralPath $P.file) -and (Get-Item -LiteralPath $P.file).Length -gt 0",
    "shell.restart_explorer": "[bool]@(Get-Process -Name explorer -ErrorAction SilentlyContinue).Count", "shell.classic_menu": "(Test-Path -LiteralPath 'Registry::HKEY_CURRENT_USER\\Software\\Classes\\CLSID\\{86ca1aa0-34aa-4e8b-a509-50c905bae2a2}\\InprocServer32') -eq $On",
    "shell.menu_remove": "-not (Test-Path -LiteralPath \"Registry::HKEY_CURRENT_USER\\Software\\Classes\\*\\shell\\$($P.name)\")",
}

MANUAL: dict[str, str] = {
    "hw.project": "Look at your screens", "hw.rescan": "Say \"list devices with problems\" to see whether the device appeared", "process.limit_memory": _JOBS, "process.limit_cpu": _JOBS,
    "apps.update_all": "Say \"list program updates\" to see what is left; some programs update only when they are closed", "apps.import": "Say \"list installed programs\" and compare it with your list", "apps.exe": "The installer goes on by itself. Finish it in its window",
    "defender.scan_path": "The result is above; Windows Security keeps it under Protection history", "drivers.update": "Say \"look for driver updates\" again after a restart", "net.flush": "Open the page again that didn't work", "net.reset": "Restart the laptop, then say \"show my ip address\"",
    "locks.release": "Say \"what is using\" and the path to see whether something still holds it", "disks.optimize": "Windows shows the date under Defragment and Optimise Drives", "restore.go": "After the restart Windows says whether it worked", "restore.protect": "Look under System Protection in the Control Panel",
    "repair.sfc": "The result is above. Say \"check windows system files\" for a second look", "clean.temp": "Files in use stay, so this never reaches zero", "clean.components": "The result is above", "clean.maintenance_run": "It works in the background; Windows shows it in Security and Maintenance",
    "repair.dll": "Start the program that needed the file", "repair.icons": "Look at your desktop icons; some change only after you sign in again", "policy.refresh": "Say \"show windows policies\"", "registry.import": "Say \"read registry key\" and one of the keys in the file",
}

#: Reading the state before makes a new file each time (a backup), so it can't be used to compare after an undo.
_EXPORTS = frozenset({"drivers.remove", "drivers.rollback", "firewall.rule_delete", "boot.timeout", "boot.default", "boot.delete", "boot.log", "registry.delete_key", "registry.import", "certs.import", "certs.delete", "files.move", "restore.create"})
_POWER = re.compile(r"\$c = PGet ('[\w-]+') ('[\w-]+');(?P<mid>.*?)PSet \1 \2 (?P<ac>\$\(if .*?\}\)) (?P<dc>\$\(if .*?\}\))\s*$", re.S)


def _derive(o: Op) -> str:
    """A check that follows from the operation's own script: Windows features, packages by their exact id, and power settings.

    Args:
        o (Op): The operation.

    Returns:
        str: PowerShell, or empty.
    """
    if m := re.search(r"(Enable|Disable)-WindowsOptionalFeature -Online -FeatureName (\S+)", o.script):
        good = "'Enabled', 'EnablePending'" if m[1] == "Enable" else "'Disabled', 'DisablePending', 'DisabledWithPayloadRemoved'"
        return f"\"$((Get-WindowsOptionalFeature -Online -FeatureName {m[2]}).State)\" -in {good}"
    if m := re.search(r"install --id (\S+) --exact", o.script):
        return _LISTED.replace("{what}", f"--id {m[1]}")
    if m := _POWER.search(o.script):
        return o.script[:m.start()] + f"$c = $B;{m['mid']}$z = PGet {m[1]} {m[2]}; [long]$z.ac -eq [long]{m['ac']} -and [long]$z.dc -eq [long]{m['dc']}"
    if o.id == "hw.bluetooth_radio":
        return re.sub(r"Wait \(\$r\.SetStateAsync.*$", "\"$(@($r)[0].State)\" -eq $(if ($On) { 'On' } else { 'Off' })", o.script, flags=re.S)
    return ""


def check(o: Op) -> str:
    """The PowerShell that says whether an operation's change is there.

    Args:
        o (Op): The operation.

    Returns:
        str: The check; empty when only registry writes are read back, or when you have to look yourself.
    """
    return CHECKS.get(o.id) or _derive(o)


def kind(o: Op) -> str:
    """How an operation is verified.

    Args:
        o (Op): The operation.

    Returns:
        str: ``read``, ``check``, ``registry``, ``manual``, or empty when nothing is known.
    """
    if o.risk == READ:
        return "read"
    if check(o):
        return "check"
    if o.id in MANUAL:
        return "manual"
    return "registry" if "RegSet " in o.script else ""


def after_undo(o: Op) -> str:
    """The PowerShell that says whether an undo put the old state back.

    Args:
        o (Op): The operation that was undone.

    Returns:
        str: It compares with the saved state, or asks whether the change is gone; empty when neither can be told.
    """
    if o.before and o.id not in _EXPORTS:
        return "(ConvertTo-Json -InputObject (Flat (& { " + o.before + " })) -Depth 8 -Compress) -eq (ConvertTo-Json -InputObject (Flat $SavedState) -Depth 8 -Compress)"
    return f"-not (& {{ {check(o)} }})" if check(o) else ""


def summary() -> dict[str, int]:
    """How many operations are verified in which way.

    Returns:
        dict[str, int]: Kind to number.
    """
    out: dict[str, int] = {}
    for o in CATALOG.values():
        k = kind(o) or "none"
        out[k] = out.get(k, 0) + 1
    return out


def manual(op: str) -> Optional[str]:
    """What to look at yourself after an operation.

    Args:
        op (str): Its id.

    Returns:
        Optional[str]: The sentence, or None.
    """
    return MANUAL.get(op)
