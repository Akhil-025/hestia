"""Windows itself: settings, features, services, accounts, UAC, policy, registry, shell, power (sections 1, 9 and 11)."""
from modules.tethys.catalog import RISKY, op, read, toggle

_SVC = "$s = Get-Service -Name $P.name -ErrorAction SilentlyContinue; if (-not $s) { $s = @(Get-Service -DisplayName $P.name -ErrorAction SilentlyContinue) }; if (@($s).Count -ne 1) { throw \"There isn't exactly one service called $($P.name).\" }; $s = @($s)[0]; "
_SVC_STATE = _SVC + "[pscustomobject]@{ name = $s.Name; status = $s.Status; start = $s.StartType }"
_EXPLORER = "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\Advanced"
_POLICY = "HKLM\\SOFTWARE\\Policies\\Microsoft\\Windows"

# ------------------------------------------------------------------ settings, features
read("settings.summary", "Show the main Windows settings", ["show [my] windows settings", "windows settings summary"],
     "$c = Get-CimInstance Win32_OperatingSystem; [pscustomobject]@{ windows = $c.Caption; build = $c.BuildNumber; installed = $c.InstallDate; "
     "started = $c.LastBootUpTime; timezone = (Get-TimeZone).Id; language = (Get-Culture).Name; uac = (RegGet 'HKLM\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Policies\\System' 'EnableLUA').value }", covers="1.1 18.1")
op("settings.open", "Open the {page} page in Windows Settings",
   ["open [the] {page:display|sound|notifications|power|storage|bluetooth|printers|mouse|network|wifi|vpn|proxy|personalization|taskbar|apps|default apps|startup apps|accounts|date and time|language|privacy|windows update|recovery|activation|developers|about|optional features} settings"],
   "$u = @{ 'display'='display'; 'sound'='sound'; 'notifications'='notifications'; 'power'='powersleep'; 'storage'='storagesense'; 'bluetooth'='bluetooth'; 'printers'='printers'; 'mouse'='mousetouchpad'; 'network'='network-status'; "
   "'wifi'='network-wifi'; 'vpn'='network-vpn'; 'proxy'='network-proxy'; 'personalization'='personalization'; 'taskbar'='taskbar'; 'apps'='appsfeatures'; 'default apps'='defaultapps'; 'startup apps'='startupapps'; 'accounts'='yourinfo'; "
   "'date and time'='dateandtime'; 'language'='regionlanguage'; 'privacy'='privacy'; 'windows update'='windowsupdate'; 'recovery'='recovery'; 'activation'='activation'; 'developers'='developers'; 'about'='about'; 'optional features'='optionalfeatures' }; "
   "Start-Process \"ms-settings:$($u[$P.page])\"; 'Opened.'", covers="1.1 6.14")
toggle("settings.dark_mode", "dark mode for apps", "dark mode", "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize", "AppsUseLightTheme", 0, 1, covers="1.1")
toggle("settings.transparency", "transparency effects", "transparency [effects]", "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize", "EnableTransparency", covers="1.1")
toggle("settings.clipboard_history", "clipboard history", "clipboard history", "HKCU\\Software\\Microsoft\\Clipboard", "EnableClipboardHistory", covers="1.1")
toggle("settings.long_paths", "long file paths", "long [file] paths", "HKLM\\SYSTEM\\CurrentControlSet\\Control\\FileSystem", "LongPathsEnabled", covers="1.1 11.14", note="Restart apps to pick it up.")
read("features.list", "List Windows features", ["(list|show) [windows] features", "(which|what) windows features are on"],
     "Get-WindowsOptionalFeature -Online | Sort-Object State -Descending | Select-Object FeatureName, State", admin=True, covers="1.2 15.9 18.6")
for _do, _cmd, _back in (("enable|turn on|install", "Enable", "Disable"), ("disable|turn off|remove", "Disable", "Enable")):
    op(f"features.{_cmd.lower()}", f"{_cmd} the Windows feature {{name}}", f"({_do}) [the] windows feature {{name}}",
       f"$r = {_cmd}-WindowsOptionalFeature -Online -FeatureName $P.name -NoRestart{' -All' if _cmd == 'Enable' else ''}; \"Restart needed: $($r.RestartNeeded)\"",
       admin=True, timeout=900, covers="1.2", before="Get-WindowsOptionalFeature -Online -FeatureName $P.name | Select-Object FeatureName, State",
       undo=f"if (\"$($B.State)\" -notmatch '^{_cmd}') {{ {_back}-WindowsOptionalFeature -Online -FeatureName $B.FeatureName -NoRestart | Out-Null }}")
read("capabilities.list", "List optional components", "(list|show) [windows] optional (components|capabilities)",
     "Get-WindowsCapability -Online | Where-Object State -eq 'Installed' | Select-Object Name, State", admin=True, timeout=300, covers="1.4 18.6")
op("capabilities.add", "Install the optional component {name}", "(install|add) [the] optional (component|capability) {name}",
   "$c = @(Get-WindowsCapability -Online -Name \"$($P.name)*\"); if ($c.Count -ne 1) { throw \"$($c.Count) components match $($P.name).\" }; Add-WindowsCapability -Online -Name $c[0].Name | Out-Null; $c[0].Name",
   admin=True, timeout=1800, covers="1.4", undo="Get-WindowsCapability -Online -Name \"$($P.name)*\" | Where-Object State -eq 'Installed' | Remove-WindowsCapability -Online | Out-Null")
op("capabilities.remove", "Remove the optional component {name}", "(remove|uninstall) [the] optional (component|capability) {name}",
   "$c = @(Get-WindowsCapability -Online -Name \"$($P.name)*\" | Where-Object State -eq 'Installed'); if ($c.Count -ne 1) { throw \"$($c.Count) installed components match $($P.name).\" }; Remove-WindowsCapability -Online -Name $c[0].Name | Out-Null; $c[0].Name",
   admin=True, timeout=900, covers="1.4", undo="Get-WindowsCapability -Online -Name \"$($P.name)*\" | Add-WindowsCapability -Online | Out-Null")

# ------------------------------------------------------------------ services
read("services.list", "List {which} services", ["(list|show) {which:running|stopped|all} services"],
     "Get-Service | Where-Object { $P.which -eq 'all' -or \"$($_.Status)\" -eq $P.which } | Select-Object Name, DisplayName, Status, StartType", covers="1.3 5.11 18.4")
read("services.show", "Show the {name} service", ["show [the] {name} service", "[what is the] status of [the] {name} service"],
     _SVC + "$w = Get-CimInstance Win32_Service | Where-Object Name -eq $s.Name; [pscustomobject]@{ name = $s.Name; display = $s.DisplayName; status = $s.Status; start = $s.StartType; account = $w.StartName; program = $w.PathName; "
     "needs = ($s.ServicesDependedOn.Name -join ', '); needed_by = ($s.DependentServices.Name -join ', ') }", covers="1.3 5.12")
for _v, _c, _u in (("start", "Start-Service -InputObject $s", "Stop-Service -Name $B.name -Force"), ("stop", "Stop-Service -InputObject $s -Force", "Start-Service -Name $B.name"),
                   ("restart", "Restart-Service -InputObject $s -Force", "")):
    op(f"services.{_v}", f"{_v.capitalize()} the {{name}} service", f"{_v} [the] {{name}} service", _SVC + _c + "; $s.Refresh(); \"$($s.DisplayName): $($s.Status)\"",
       admin=True, covers="1.3 5.11 8.18", before=_SVC_STATE, undo=_u)
op("services.startup", "Set the {name} service to start {mode}", ["set [the] {name} service to {mode:automatic|manual|disabled}", "set [the] startup type of [the] {name} service to {mode:automatic|manual|disabled}"],
   _SVC + "Set-Service -Name $s.Name -StartupType $P.mode", admin=True, covers="1.3 5.11", before=_SVC_STATE, verify=_SVC_STATE, undo="Set-Service -Name $B.name -StartupType $B.start")
op("services.depend", "Make the {name} service depend on {other:word}".replace(":word", ""), "make [the] {name} service depend on {other:word}",
   _SVC + "Get-Service -Name $P.other | Out-Null; RegSet \"HKLM\\SYSTEM\\CurrentControlSet\\Services\\$($s.Name)\" 'DependOnService' @($P.other) 'MultiString'",
   admin=True, covers="5.12", before=_SVC + "RegGet \"HKLM\\SYSTEM\\CurrentControlSet\\Services\\$($s.Name)\" 'DependOnService'", undo="RegRestore $B", note="Takes effect after a restart.")

# ------------------------------------------------------------------ accounts, UAC, policy
read("accounts.list", "List Windows accounts", ["(list|show) [windows] (accounts|users)", "(who|which users) (are|is) on this (pc|laptop)"],
     "$a = @(Get-LocalGroupMember -SID 'S-1-5-32-544' | ForEach-Object { $_.Name.Split('\\')[-1] }); Get-LocalUser | Select-Object Name, Enabled, LastLogon, PasswordRequired, @{ n = 'Administrator'; e = { $a -contains $_.Name } }", covers="1.7 7.16")
op("accounts.add", "Create the Windows account {name}", "(create|add) [a] [new] windows (account|user) [called|named] {name:word}",
   "Write-Host \"Choose a password for $($P.name). Hestia never sees it.\"; $w = Read-Host 'Password' -AsSecureString; New-LocalUser -Name $P.name -Password $w | Out-Null; Add-LocalGroupMember -SID 'S-1-5-32-545' -Member $P.name; 'Created as a standard user.'",
   admin=True, window=True, timeout=600, covers="1.7", undo="Remove-LocalUser -Name $P.name")
op("accounts.password", "Change the password of the account {name}", "change [the] password (of|for) [the] [windows] (account|user) {name:word}",
   "Write-Host \"Type a new password for $($P.name). Hestia never sees it.\"; $w = Read-Host 'New password' -AsSecureString; Set-LocalUser -Name $P.name -Password $w; 'Password changed.'",
   admin=True, window=True, timeout=600, covers="1.7", note="Files that account encrypted with Windows (EFS) and its saved credentials may be lost if someone else sets its password.")
for _do, _cmd, _back in (("enable", "Enable", "Disable"), ("disable", "Disable", "Enable")):
    op(f"accounts.{_do}", f"{_cmd} the account {{name}}", f"{_do} [the] windows (account|user) {{name:word}}",
       ("if ($P.name -eq $env:USERNAME) { throw 'That is the account you are using.' }; " if _do == "disable" else "") + f"{_cmd}-LocalUser -Name $P.name", admin=True, covers="1.7",
       before="Get-LocalUser -Name $P.name | Select-Object Name, Enabled", undo=f"if ($B.Enabled -{'not' if _do == 'enable' else ''}{'eq' if _do == 'disable' else ''} $true) {{ {_back}-LocalUser -Name $B.Name }}".replace("-not $true", "-ne $true"))
op("accounts.remove", "Delete the account {name}", "(delete|remove) [the] windows (account|user) {name:word}", "if ($P.name -eq $env:USERNAME) { throw 'That is the account you are using.' }; Remove-LocalUser -Name $P.name",
   risk=RISKY, typed="DELETE {name}", admin=True, covers="1.7", note="The person's files stay in C:\\Users until you delete them.")
op("accounts.make_admin", "Make {name} an administrator", ["make {name:word} an (administrator|admin)", "give {name:word} (administrator|admin) rights"], "Add-LocalGroupMember -SID 'S-1-5-32-544' -Member $P.name",
   admin=True, covers="1.8 7.16", undo="Remove-LocalGroupMember -SID 'S-1-5-32-544' -Member $P.name")
op("accounts.make_standard", "Remove administrator rights from {name}", ["(remove|take away) (administrator|admin) rights from {name:word}", "make {name:word} a standard user"],
   "$m = @(Get-LocalGroupMember -SID 'S-1-5-32-544' | Where-Object ObjectClass -eq 'User'); if ($m.Count -lt 2) { throw 'That would leave no administrator.' }; Remove-LocalGroupMember -SID 'S-1-5-32-544' -Member $P.name",
   admin=True, covers="1.8", undo="Add-LocalGroupMember -SID 'S-1-5-32-544' -Member $P.name")
_UAC = "HKLM\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Policies\\System"
read("uac.show", "Show the UAC setting", ["show [the] uac [settings|level]", "is uac on"], f"RegGet '{_UAC}' 'EnableLUA'; RegGet '{_UAC}' 'ConsentPromptBehaviorAdmin'; RegGet '{_UAC}' 'PromptOnSecureDesktop'", covers="1.9")
op("uac.level", "Set UAC to {level}", "set uac to {level:always notify|default|no dimming}",
   "$v = @{ 'always notify' = @(2, 1); 'default' = @(5, 1); 'no dimming' = @(5, 0) }[$P.level]; " f"RegSet '{_UAC}' 'EnableLUA' 1 'DWord'; RegSet '{_UAC}' 'ConsentPromptBehaviorAdmin' $v[0] 'DWord'; RegSet '{_UAC}' 'PromptOnSecureDesktop' $v[1] 'DWord'",
   admin=True, covers="1.9", before=f"RegGet '{_UAC}' 'EnableLUA'; RegGet '{_UAC}' 'ConsentPromptBehaviorAdmin'; RegGet '{_UAC}' 'PromptOnSecureDesktop'", undo="RegRestore $B")
op("uac.off", "Turn UAC off completely", ["(turn off|disable) uac"], f"RegSet '{_UAC}' 'EnableLUA' 0 'DWord'", risk=RISKY, typed="TURN OFF UAC", admin=True, covers="1.9", before=f"RegGet '{_UAC}' 'EnableLUA'", undo="RegRestore $B",
   note="Any program can now change Windows without asking. Restart to apply; say \"undo the last laptop change\" to turn UAC back on.")
read("policy.show", "Show the Windows policies that are set", ["(show|list) [windows|group|system] policies", "(show|what) group policy"],
     "foreach ($h in 'HKLM:\\SOFTWARE\\Policies', 'HKCU:\\SOFTWARE\\Policies') { Get-ChildItem $h -Recurse -ErrorAction SilentlyContinue | ForEach-Object { $k = $_; $k.GetValueNames() | Where-Object { $_ } | ForEach-Object { [pscustomobject]@{ key = $k.Name; name = $_; value = $k.GetValue($_) } } } }", covers="1.6 7.5 11.9 18.11")
op("policy.set", "Set the policy {name} under {key} to {value}", "set [the] policy {name:word} (under|in) {key:reg} to {value:int}",
   "if ($P.key -notmatch '\\\\Policies(\\\\|$)') { throw 'A policy key has \"Policies\" in it. Use \"set registry value\" for other keys.' }; RegSet $P.key $P.name $P.value 'DWord'; Look gpupdate.exe /target:computer /force | Out-Null",
   admin=True, covers="1.6 11.9", before="RegGet $P.key $P.name", undo="RegRestore $B", verify="RegGet $P.key $P.name")
op("policy.clear", "Clear the policy {name} under {key}", "(clear|remove) [the] policy {name:word} (under|in|from) {key:reg}",
   "if ($P.key -notmatch '\\\\Policies(\\\\|$)') { throw 'That is not a policy key.' }; Remove-ItemProperty -LiteralPath (RegPath $P.key) -Name $P.name; Look gpupdate.exe /target:computer /force | Out-Null",
   admin=True, covers="1.6 11.9", before="RegGet $P.key $P.name", undo="RegRestore $B")
op("policy.refresh", "Refresh Group Policy", ["(refresh|update) group policy", "run gpupdate"], "Look gpupdate.exe /force", covers="1.6", timeout=300)

# ------------------------------------------------------------------ environment, region, time, activation
read("env.list", "List environment variables", ["(list|show) [all|my] environment variables"],
     "foreach ($s in 'User', 'Machine') { [Environment]::GetEnvironmentVariables($s).GetEnumerator() | Sort-Object Key | ForEach-Object { [pscustomobject]@{ scope = $s; name = $_.Key; value = $_.Value } } }", covers="1.10 14.13")
for _scope, _word, _adm in (("User", "[my] [user]", False), ("Machine", "[the] system", True)):
    _rk = "HKCU\\Environment" if _scope == "User" else "HKLM\\SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment"
    op(f"env.set_{_scope.lower()}", f"Set the {'system' if _adm else 'user'} environment variable {{name}} to {{value}}", f"set {_word} environment variable {{name:word}} (to|=) {{value:rest}}",
       "if ($P.name -eq 'Path') { throw 'Use \"add ... to my path\" so nothing already there is lost.' }; " f"[Environment]::SetEnvironmentVariable($P.name, $P.value, '{_scope}')",
       admin=_adm, covers="1.10 14.13", before=f"RegGet '{_rk}' $P.name", undo=f"[Environment]::SetEnvironmentVariable($B.name, $B.value, '{_scope}'); RegRestore $B", note="New windows see the change; open ones don't.")
    op(f"env.delete_{_scope.lower()}", f"Delete the {'system' if _adm else 'user'} environment variable {{name}}", f"(delete|remove) {_word} environment variable {{name:word}}",
       "if ($P.name -match '^(Path|PATHEXT|ComSpec|SystemRoot|windir|TEMP|TMP|OS)$') { throw 'Windows needs that one.' }; " f"[Environment]::SetEnvironmentVariable($P.name, $null, '{_scope}')",
       admin=_adm, covers="1.10 14.13", before=f"RegGet '{_rk}' $P.name", undo="RegRestore $B")
    _pw = "[my] [user]" if not _adm else "[the] system"
    op(f"env.path_add_{_scope.lower()}", f"Add {{folder}} to the {'system' if _adm else 'user'} PATH", f"add {{folder:path}} to {_pw} path",
       f"if (-not (Test-Path -LiteralPath $P.folder -PathType Container)) {{ throw \"There is no folder $($P.folder).\" }}; $k = '{_rk}'; $o = (RegGet $k 'Path').value; $i = @($o -split ';' | Where-Object {{ $_ }}); "
       "if ($i -contains $P.folder) { 'It was already there.' } else { RegSet $k 'Path' (($i + $P.folder) -join ';') 'ExpandString'; " f"[Environment]::SetEnvironmentVariable('TETHYS_REFRESH', $null, '{_scope}'); 'Added.' }}",
       admin=_adm, covers=f"{'14.11' if _adm else '14.12'} 14.9 14.10", before=f"RegGet '{_rk}' 'Path'", undo="RegRestore $B", note="Open a new terminal to use it.")
    op(f"env.path_remove_{_scope.lower()}", f"Remove {{folder}} from the {'system' if _adm else 'user'} PATH", f"remove {{folder:path}} from {_pw} path",
       f"$k = '{_rk}'; $i = @((RegGet $k 'Path').value -split ';' | Where-Object {{ $_ }}); $n = @($i | Where-Object {{ $_.TrimEnd('\\') -ne $P.folder.TrimEnd('\\') }}); if ($n.Count -eq $i.Count) {{ throw \"$($P.folder) isn't on it.\" }}; RegSet $k 'Path' ($n -join ';') 'ExpandString'",
       admin=_adm, covers="14.11" if _adm else "14.12", before=f"RegGet '{_rk}' 'Path'", undo="RegRestore $B")
read("env.path_show", "Show PATH, and folders on it that don't exist", ["show [my|the] [system|user] path", "check [my|the] path"],
     "foreach ($s in 'User', 'Machine') { [Environment]::GetEnvironmentVariable('Path', $s) -split ';' | Where-Object { $_ } | ForEach-Object { [pscustomobject]@{ scope = $s; folder = $_; exists = (Test-Path -LiteralPath $_) } } }", covers="14.11 14.12")
read("region.show", "Show region and language settings", "show [my] (region|regional|language) [and language] settings",
     "[pscustomobject]@{ format = (Get-Culture).Name; system = (Get-WinSystemLocale).Name; region = (Get-WinHomeLocation).HomeLocation; languages = ((Get-WinUserLanguageList).LanguageTag -join ', ') }", covers="1.11")
op("region.format", "Use {tag} formats for dates and numbers", ["set [the|my] (region|regional) format to {tag:word}"], "Set-Culture -CultureInfo $P.tag", covers="1.11", before="(Get-Culture).Name", undo="Set-Culture -CultureInfo \"$B\"", note="Open apps change after you sign in again.")
op("region.language_add", "Add the language {tag}", "add [the] [keyboard|display] language {tag:word}", "$l = Get-WinUserLanguageList; $l.Add($P.tag); Set-WinUserLanguageList $l -Force", covers="1.11",
   before="@((Get-WinUserLanguageList).LanguageTag)", undo="Set-WinUserLanguageList -LanguageList @($B) -Force")
op("region.language_remove", "Remove the language {tag}", "remove [the] [keyboard|display] language {tag:word}",
   "$l = Get-WinUserLanguageList; $n = @($l | Where-Object LanguageTag -ne $P.tag); if (-not $n.Count) { throw 'That is your only language.' }; Set-WinUserLanguageList -LanguageList $n -Force", covers="1.11",
   before="@((Get-WinUserLanguageList).LanguageTag)", undo="Set-WinUserLanguageList -LanguageList @($B) -Force")
op("time.zone", "Set the time zone to {zone}", "(set|change) [the|my] (time zone|timezone) to {zone}", "$z = @(Get-TimeZone -ListAvailable | Where-Object { $_.Id -eq $P.zone -or $_.StandardName -eq $P.zone -or $_.DisplayName -like \"*$($P.zone)*\" }); if ($z.Count -ne 1) { throw \"$($z.Count) time zones match $($P.zone).\" }; Set-TimeZone -Id $z[0].Id; $z[0].DisplayName",
   admin=True, covers="1.12", before="(Get-TimeZone).Id", undo="Set-TimeZone -Id \"$B\"")
op("time.sync", "Set the clock from the internet", ["(sync|synchronise|synchronize) [the|my] (clock|time)"], "Start-Service w32time; Run w32tm.exe /resync /force", admin=True, covers="1.12")
op("time.auto", "{do} setting the clock automatically", "{do:enable|disable|turn on|turn off} automatic (time|clock)", "RegSet 'HKLM\\SYSTEM\\CurrentControlSet\\Services\\W32Time\\Parameters' 'Type' $(if ($On) { 'NTP' } else { 'NoSync' }) 'String'",
   admin=True, covers="1.12", before="RegGet 'HKLM\\SYSTEM\\CurrentControlSet\\Services\\W32Time\\Parameters' 'Type'", undo="RegRestore $B")
read("activation.show", "Show whether Windows is activated", ["(is windows activated|show windows activation [status]|windows activation status)"],
     "Get-CimInstance SoftwareLicensingProduct -Filter \"ApplicationID='55c92734-d682-4d71-983e-d6ec3f16059f' AND PartialProductKey IS NOT NULL\" | Select-Object Name, PartialProductKey, @{ n = 'Status'; e = { @('Unlicensed', 'Licensed', 'Grace period', 'Grace period', 'Not genuine', 'Notification', 'Extended grace')[$_.LicenseStatus] } }", covers="1.13")
op("activation.retry", "Ask Windows to activate online", ["(activate windows|retry windows activation)"], "Look cscript.exe //nologo \"$env:SystemRoot\\System32\\slmgr.vbs\" /ato", admin=True, covers="1.13", note="It uses the licence already on this laptop. Enter a new key in Settings > Activation.")

# ------------------------------------------------------------------ startup, notifications, tasks
_RUN = "@(@('User', 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Run'), @('Machine', 'HKLM:\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Run'))"
read("startup.list", "List programs that start with Windows", ["(list|show) [my] startup (programs|apps|items)", "what starts with windows"],
     "Get-CimInstance Win32_StartupCommand | Select-Object Name, Command, Location, User", covers="1.15 18.1")
op("startup.add", "Start {program} when you sign in", ["add {program:path} to startup", "(start|run) {program:path} (at startup|when i sign in)"], "if (-not (Test-Path -LiteralPath $P.program)) { throw 'There is no such file.' }; RegSet 'HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run' ([IO.Path]::GetFileNameWithoutExtension($P.program)) \"`\"$($P.program)`\"\" 'String'",
   covers="1.15", before="RegGet 'HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run' ([IO.Path]::GetFileNameWithoutExtension($P.program))", undo="RegRestore $B")
op("startup.remove", "Stop {name} starting with Windows", ["remove {name} from startup", "(stop|prevent) {name} (from starting|starting) with windows"], "Remove-ItemProperty -LiteralPath 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Run' -Name $P.name",
   covers="1.15", before="$v = RegGet 'HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run' $P.name; if (-not $v.exists) { throw \"$($P.name) isn't in your startup list. Say list startup programs to see the names.\" }; $v", undo="RegRestore $B")
toggle("notifications.all", "notifications from all apps", "[windows|all] notifications", "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\PushNotifications", "ToastEnabled", covers="1.16", note="Sign in again if it doesn't take effect at once.")
toggle("notifications.lock_screen", "notifications on the lock screen", "notifications on the lock screen", "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Notifications\\Settings", "NOC_GLOBAL_SETTING_ALLOW_TOASTS_ABOVE_LOCK", covers="1.16")
_TASK = "$t = @(Get-ScheduledTask -TaskName $P.name -ErrorAction SilentlyContinue); if ($t.Count -ne 1) { throw \"$($t.Count) scheduled tasks are called $($P.name).\" }; "
read("tasks.list", "List scheduled tasks", ["(list|show) [my|windows] scheduled tasks"], "Get-ScheduledTask | Where-Object { $_.TaskPath -notlike '\\Microsoft\\*' } | ForEach-Object { $i = $_ | Get-ScheduledTaskInfo; [pscustomobject]@{ name = $_.TaskName; state = $_.State; last = $i.LastRunTime; result = $i.LastTaskResult; next = $i.NextRunTime } }", covers="1.17 16.7")
op("tasks.run", "Run the scheduled task {name} now", "run [the] scheduled task {name} [now]", _TASK + "$t | Start-ScheduledTask", admin=True, covers="1.17 16.7")
for _do, _cmd, _b in (("enable", "Enable", "Disable"), ("disable", "Disable", "Enable")):
    op(f"tasks.{_do}", f"{_cmd} the scheduled task {{name}}", f"{_do} [the] scheduled task {{name}}", _TASK + f"$t | {_cmd}-ScheduledTask | Out-Null", admin=True, covers="1.17 16.7", undo=_TASK + f"$t | {_b}-ScheduledTask | Out-Null")
op("tasks.delete", "Delete the scheduled task {name}", "(delete|remove) [the] scheduled task {name}", _TASK + "if ($t[0].TaskPath -like '\\Microsoft\\*') { throw 'Windows uses that task. Disable it instead.' }; $t | Unregister-ScheduledTask -Confirm:$false", admin=True, covers="1.17",
   before=_TASK + "[pscustomobject]@{ name = $t[0].TaskName; path = $t[0].TaskPath; xml = ($t[0] | Export-ScheduledTask) }", undo="Register-ScheduledTask -TaskName $B.name -TaskPath $B.path -Xml $B.xml | Out-Null")
op("tasks.daily", "Run {program} every day at {time}", "(schedule|run) {program:path} (daily|every day) at {time:time}",
   "if (-not (Test-Path -LiteralPath $P.program)) { throw 'There is no such file.' }; $n = 'Tethys ' + [IO.Path]::GetFileNameWithoutExtension($P.program); $a = if ($P.program -like '*.ps1') { New-ScheduledTaskAction -Execute 'powershell.exe' -Argument \"-NoProfile -ExecutionPolicy Bypass -File `\"$($P.program)`\"\" } else { New-ScheduledTaskAction -Execute $P.program }; "
   "Register-ScheduledTask -TaskName $n -Action $a -Trigger (New-ScheduledTaskTrigger -Daily -At $P.time) -Settings (New-ScheduledTaskSettingsSet -StartWhenAvailable) | Out-Null; \"Scheduled as '$n'.\"",
   covers="1.17 16.7 17.6 17.7", undo="Unregister-ScheduledTask -TaskName ('Tethys ' + [IO.Path]::GetFileNameWithoutExtension($P.program)) -Confirm:$false")

# ------------------------------------------------------------------ registry
read("registry.read", "Read the registry key {key}", ["(read|show) [the] registry key {key:reg}"], "$k = Get-Item -LiteralPath (RegPath $P.key); $k.GetValueNames() | ForEach-Object { [pscustomobject]@{ name = $(if ($_) { $_ } else { '(Default)' }); kind = $k.GetValueKind($_); value = $k.GetValue($_) } }; $k.GetSubKeyNames() | ForEach-Object { [pscustomobject]@{ name = $_; kind = 'key'; value = '' } }", covers="1.5 11.1")
read("registry.value", "Read {name} in {key}", "(read|show) [the] registry value {name} (in|under) {key:reg}", "RegGet $P.key $P.name", covers="11.1")
op("registry.create", "Create the registry key {key}", "create [the|a] registry key {key:reg}", "if (Test-Path -LiteralPath (RegPath $P.key)) { throw 'That key already exists.' }; New-Item -Path (RegPath $P.key) -Force | Out-Null", admin=True, covers="1.5 11.2", undo="Remove-Item -LiteralPath (RegPath $P.key)")
_GUARD = "if ($P.key -match '^HKEY_LOCAL_MACHINE\\\\(SAM|SECURITY|BCD)|^HKEY_[A-Z_]+\\\\(SYSTEM|SOFTWARE)$') { throw 'I leave that part of the registry alone.' }; "
op("registry.set", "Set {name} in {key} to {value} ({kind})", ["set [the] registry value {name} (in|under) {key:reg} to {kind:dword|qword|string|expandstring} {value:rest}"],
   _GUARD + "$v = if ($P.kind -eq 'dword') { [int]$P.value } elseif ($P.kind -eq 'qword') { [long]$P.value } else { \"$($P.value)\" }; RegSet $P.key $P.name $v $P.kind", admin=True, covers="1.1 1.5 11.3 11.10 11.14", before="RegGet $P.key $P.name", undo="RegRestore $B", verify="RegGet $P.key $P.name")
op("registry.delete_value", "Delete the registry value {name} in {key}", "delete [the] registry value {name} (in|under|from) {key:reg}", _GUARD + "Remove-ItemProperty -LiteralPath (RegPath $P.key) -Name $P.name", admin=True, covers="1.5 11.4", before="RegGet $P.key $P.name", undo="RegRestore $B")
op("registry.delete_key", "Delete the registry key {key} and everything in it", "delete [the] registry key {key:reg}",
   _GUARD + "if (($P.key -split '\\\\').Count -lt 4) { throw 'That key is too close to the top to delete.' }; Remove-Item -LiteralPath (RegPath $P.key) -Recurse", risk=RISKY, typed="DELETE KEY", admin=True, covers="1.5 11.4",
   before="$f = Join-Path $env:USERPROFILE (\"Documents\\tethys-registry-{0:yyyyMMdd-HHmmss}.reg\" -f (Get-Date)); Run reg.exe export $P.key $f /y | Out-Null; $f", undo="Run reg.exe import \"$B\"")
op("registry.export", "Export {key} to {file}", ["(export|back up) [the] registry key {key:reg} to {file:path}"], "if (Test-Path -LiteralPath $P.file) { throw 'That file already exists.' }; Run reg.exe export $P.key $P.file; $P.file", covers="1.5 11.5")
op("registry.import", "Import the registry file {file}", "import [the] registry file {file:path}", "if ($P.file -notlike '*.reg') { throw 'That is not a .reg file.' }; Run reg.exe import $P.file", risk=RISKY, typed="IMPORT", admin=True, covers="1.5 11.6",
   before="$f = Join-Path $env:USERPROFILE (\"Documents\\tethys-before-import-{0:yyyyMMdd-HHmmss}.txt\" -f (Get-Date)); Copy-Item -LiteralPath $P.file -Destination $f; $f", note="I can't undo this one: export the keys it changes first if you may want them back.")

# ------------------------------------------------------------------ shell and defaults
toggle("shell.hidden_files", "hidden files in File Explorer", "hidden files", _EXPLORER, "Hidden", 1, 2, covers="2.6 11.11", note="Press F5 in File Explorer.")
toggle("shell.extensions", "file extensions in File Explorer", "file [name] extensions", _EXPLORER, "HideFileExt", 0, 1, covers="11.11", note="Press F5 in File Explorer.")
toggle("shell.protected_files", "protected system files in File Explorer", "protected [system|operating system] files", _EXPLORER, "ShowSuperHidden", covers="2.6 11.11", note="Press F5 in File Explorer.")
toggle("shell.widgets", "the widgets button", "[the] widgets [button]", _EXPLORER, "TaskbarDa", covers="11.11")
toggle("shell.seconds", "seconds in the taskbar clock", "[taskbar] clock seconds", _EXPLORER, "ShowSecondsInSystemClock", covers="11.11")
op("shell.restart_explorer", "Restart File Explorer", ["restart [file|windows] explorer", "restart [the] taskbar"], "Stop-Process -Name explorer -Force; Start-Sleep 2; if (-not (Get-Process explorer -ErrorAction SilentlyContinue)) { Start-Process explorer.exe }", covers="11.11")
op("shell.classic_menu", "{do} the classic right-click menu", "{do:enable|disable} [the] classic (context|right-click) menu",
   "$k = 'Registry::HKEY_CURRENT_USER\\Software\\Classes\\CLSID\\{86ca1aa0-34aa-4e8b-a509-50c905bae2a2}'; if ($On) { New-Item -Path \"$k\\InprocServer32\" -Force -Value '' | Out-Null } elseif (Test-Path -LiteralPath $k) { Remove-Item -LiteralPath $k -Recurse }",
   covers="11.12", note="For Windows 11. Say \"restart explorer\" to apply it.", before="Test-Path -LiteralPath 'Registry::HKEY_CURRENT_USER\\Software\\Classes\\CLSID\\{86ca1aa0-34aa-4e8b-a509-50c905bae2a2}'",
   undo="$k = 'Registry::HKEY_CURRENT_USER\\Software\\Classes\\CLSID\\{86ca1aa0-34aa-4e8b-a509-50c905bae2a2}'; if ($B) { New-Item -Path \"$k\\InprocServer32\" -Force -Value '' | Out-Null } elseif (Test-Path -LiteralPath $k) { Remove-Item -LiteralPath $k -Recurse }")
op("shell.menu_add", "Add \"{name}\" to the right-click menu, running {program}", "add {name} to the (right-click|context) menu running {program:path}",
   "if (-not (Test-Path -LiteralPath $P.program)) { throw 'There is no such program.' }; $k = \"HKCU\\Software\\Classes\\*\\shell\\$($P.name)\"; RegSet \"$k\\command\" '(default)' \"`\"$($P.program)`\" `\"%1`\"\" 'String'",
   covers="11.12", undo="Remove-Item -LiteralPath \"Registry::HKEY_CURRENT_USER\\Software\\Classes\\*\\shell\\$($P.name)\" -Recurse")
op("shell.menu_remove", "Remove \"{name}\" from the right-click menu", "remove {name} from the (right-click|context) menu", "Remove-Item -LiteralPath \"Registry::HKEY_CURRENT_USER\\Software\\Classes\\*\\shell\\$($P.name)\" -Recurse", covers="11.12",
   before="(Get-Item -LiteralPath \"Registry::HKEY_CURRENT_USER\\Software\\Classes\\*\\shell\\$($P.name)\\command\").GetValue('')", undo="RegSet \"HKCU\\Software\\Classes\\*\\shell\\$($P.name)\\command\" '(default)' \"$B\" 'String'")
read("assoc.show", "Show what opens {ext} files", ["what opens {ext:ext} files", "show [the] file association (for|of) {ext:ext}"],
     "[pscustomobject]@{ extension = $P.ext; chosen = (Get-ItemProperty -LiteralPath \"HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\FileExts\\$($P.ext)\\UserChoice\" -ErrorAction SilentlyContinue).ProgId; system = ((Look cmd.exe /c assoc $P.ext) -join '') }", covers="6.13 11.13")
op("assoc.set", "Let {program} open {ext} files", ["(let|make) {program:path} open {ext:ext} files"],
   "if (-not (Test-Path -LiteralPath $P.program)) { throw 'There is no such program.' }; $id = 'Tethys' + $P.ext; RegSet \"HKCU\\Software\\Classes\\$id\\shell\\open\\command\" '(default)' \"`\"$($P.program)`\" `\"%1`\"\" 'String'; RegSet \"HKCU\\Software\\Classes\\$($P.ext)\\OpenWithProgids\" $id '' 'String'; Start-Process 'ms-settings:defaultapps'; \"It's now in the Open with list for $($P.ext).\"",
   covers="6.13 6.14 11.13", undo="Remove-Item -LiteralPath \"Registry::HKEY_CURRENT_USER\\Software\\Classes\\Tethys$($P.ext)\" -Recurse; Remove-ItemProperty -LiteralPath \"Registry::HKEY_CURRENT_USER\\Software\\Classes\\$($P.ext)\\OpenWithProgids\" -Name \"Tethys$($P.ext)\"",
   note="Windows only lets you choose the default yourself: pick it in the Settings page I opened.")

# ------------------------------------------------------------------ power (section 9)
_SUB = {"screen": ("SUB_VIDEO", "VIDEOIDLE"), "sleep": ("SUB_SLEEP", "STANDBYIDLE")}
_PWR = ("function PGet($s, $v) { $q = Look powercfg.exe /q SCHEME_CURRENT $s $v; $h = @($q | Select-String '0x([0-9a-f]{8})\\s*$' | ForEach-Object { [Convert]::ToInt64($_.Matches[0].Groups[1].Value, 16) }); if ($h.Count -lt 2) { throw 'This laptop does not have that power setting.' }; [pscustomobject]@{ sub = $s; name = $v; ac = $h[-2]; dc = $h[-1] } }; "
        "function PSet($s, $v, $ac, $dc) { Run powercfg.exe /setacvalueindex SCHEME_CURRENT $s $v $ac | Out-Null; Run powercfg.exe /setdcvalueindex SCHEME_CURRENT $s $v $dc | Out-Null; Run powercfg.exe /setactive SCHEME_CURRENT | Out-Null }; ")


def _power(id: str, title: str, phrases: "str | list[str]", sub: str, setting: str, value: str, covers: str, note: str = "") -> None:
    """Add a setting of the current power plan. Undo puts back both values.

    Args:
        id (str): Operation id.
        title (str): What it does.
        phrases ('str | list[str]'): What you can say.
        sub (str): The powercfg group.
        setting (str): The powercfg setting.
        value (str): PowerShell that gives the new value.
        covers (str): Feature numbers.
        note (str): Said afterwards. Defaults to ``''``.
    """
    op(id, title, phrases, _PWR + f"$c = PGet '{sub}' '{setting}'; $v = {value}; $w = \"$($P.when)\"; PSet '{sub}' '{setting}' $(if ($w -match 'battery') {{ $c.ac }} else {{ $v }}) $(if ($w -match 'plugged') {{ $c.dc }} else {{ $v }})",
       covers=covers, before=_PWR + f"PGet '{sub}' '{setting}'", undo=_PWR + "PSet $B.sub $B.name $B.ac $B.dc", verify=_PWR + f"PGet '{sub}' '{setting}'", note=note)


_WHEN = "[{when:on battery|when plugged in}]"
read("power.plans", "List power plans", ["(list|show) [my] power plans", "(what|which) power plan (is on|am i using)"], "Look powercfg.exe /list | Where-Object { $_ -match 'GUID' }", covers="1.14 9.1")
op("power.use", "Switch to the {plan} power plan", ["(use|switch to|set) [the] {plan} power plan"],
   "$k = @{ 'balanced' = 'SCHEME_BALANCED'; 'high performance' = 'SCHEME_MIN'; 'power saver' = 'SCHEME_MAX' }[$P.plan.ToLower()]; if (-not $k) { $l = @(Look powercfg.exe /list | Where-Object { $_ -match [regex]::Escape(\"($($P.plan))\") }); if ($l.Count -ne 1) { throw \"There isn't exactly one plan called $($P.plan).\" }; $k = [regex]::Match($l[0], '[0-9a-f-]{36}').Value }; Run powercfg.exe /setactive $k",
   covers="1.14 9.1", before="[regex]::Match((Look powercfg.exe /getactivescheme) -join '', '[0-9a-f-]{36}').Value", undo="Run powercfg.exe /setactive \"$B\"", verify="(Look powercfg.exe /getactivescheme) -join ''")
op("power.create", "Create the power plan {name}, copied from the current one", "create [a] power plan (called|named) {name}",
   "$c = [regex]::Match((Look powercfg.exe /getactivescheme) -join '', '[0-9a-f-]{36}').Value; $o = (Run powercfg.exe /duplicatescheme $c) -join ''; $n = [regex]::Match($o, '[0-9a-f-]{36}').Value; Run powercfg.exe /changename $n $P.name | Out-Null; $n", covers="9.2",
   undo="$l = @(Look powercfg.exe /list | Where-Object { $_ -match [regex]::Escape(\"($($P.name))\") }); if ($l.Count -eq 1) { Run powercfg.exe /delete ([regex]::Match($l[0], '[0-9a-f-]{36}').Value) }")
op("power.delete", "Delete the power plan {name}", "delete [the] power plan {name}", "$l = @(Look powercfg.exe /list | Where-Object { $_ -match [regex]::Escape(\"($($P.name))\") }); if ($l.Count -ne 1) { throw \"There isn't exactly one plan called $($P.name).\" }; Run powercfg.exe /delete ([regex]::Match($l[0], '[0-9a-f-]{36}').Value)", covers="9.2", note="A deleted plan can't be brought back.")
for _t, (_s, _n) in _SUB.items():
    _power(f"power.{_t}_after", f"{'Turn the screen off' if _t == 'screen' else 'Sleep'} after {{n}} minutes {{when}}",
           [f"{'turn [the] screen off' if _t == 'screen' else '(sleep|put [the] (laptop|pc) to sleep)'} after {{n:int}} minutes {_WHEN}"], _s, _n, "$P.n * 60", "9.7" if _t == "sleep" else "1.14")
_ACT = "@{ 'nothing' = 0; 'do nothing' = 0; 'sleep' = 1; 'hibernate' = 2; 'shut down' = 3 }[$P.act]"
_power("power.lid", "When the lid closes: {act} {when}", [f"when [i close] the lid [is closed|closes] {{act:do nothing|sleep|hibernate|shut down}} {_WHEN}", f"set [the] lid [close] action to {{act:nothing|sleep|hibernate|shut down}} {_WHEN}"], "SUB_BUTTONS", "LIDACTION", _ACT, "9.8")
_power("power.button", "When the power button is pressed: {act} {when}", [f"set [the] power button [action] to {{act:nothing|sleep|hibernate|shut down}} {_WHEN}"], "SUB_BUTTONS", "PBUTTONACTION", _ACT, "9.9")
_power("power.cpu_max", "Limit the processor to {n}% {when}", [f"(limit|set) [the] [maximum] (cpu|processor) [speed|state] to {{n:int}}% {_WHEN}", f"(limit|set) [the] [maximum] (cpu|processor) [speed|state] to {{n:int}} percent {_WHEN}"], "SUB_PROCESSOR", "PROCTHROTTLEMAX",
       "$(if ($P.n -lt 20 -or $P.n -gt 100) { throw 'Give 20 to 100 percent.' } else { $P.n })", "9.3 9.4")
_power("power.cpu_min", "Keep the processor at {n}% or more {when}", f"set [the] minimum (cpu|processor) [speed|state] to {{n:int}}% {_WHEN}", "SUB_PROCESSOR", "PROCTHROTTLEMIN", "$(if ($P.n -gt 100) { throw 'Give 0 to 100 percent.' } else { $P.n })", "9.3 9.4")
_power("power.boost", "{do} processor boost {when}", f"{{do:enable|disable|turn on|turn off}} (cpu|processor|turbo) boost {_WHEN}", "SUB_PROCESSOR", "PERFBOOSTMODE", "$(if ($On) { 2 } else { 0 })", "9.4", "Turning boost off keeps the laptop cooler and quieter, and slower.")
_power("power.saver_at", "Turn battery saver on at {n}%", ["(turn on battery saver|start battery saver|battery saver on) at {n:int}%", "(turn on battery saver|start battery saver) at {n:int} percent"], "SUB_ENERGYSAVER", "ESBATTTHRESHOLD", "$(if ($P.n -gt 100) { throw 'Give 0 to 100 percent.' } else { $P.n })", "9.5")
_power("power.usb", "{do} USB selective suspend {when}", f"{{do:enable|disable|turn on|turn off}} usb (selective suspend|power saving) {_WHEN}", "2a737441-1930-4402-8d77-b2bebba308a3", "48e6b7a6-50f5-4782-a5d4-53bb8f07e226", "$(if ($On) { 1 } else { 0 })", "9.10")
_power("power.pcie", "Set PCI Express power saving to {level} {when}", f"set (pcie|pci express) power (saving|management) to {{level:off|moderate|maximum}} {_WHEN}", "SUB_PCIEXPRESS", "ASPM", "@{ 'off' = 0; 'moderate' = 1; 'maximum' = 2 }[$P.level]", "9.11")
op("power.hibernation", "{do} hibernation", "{do:enable|disable|turn on|turn off} hibernation", "Run powercfg.exe /hibernate $(if ($On) { 'on' } else { 'off' })", admin=True, covers="9.6",
   before="(RegGet 'HKLM\\SYSTEM\\CurrentControlSet\\Control\\Power' 'HibernateEnabled').value", undo="Run powercfg.exe /hibernate $(if ($B) { 'on' } else { 'off' })", note="Turning it off also turns off fast startup and frees disk space.")
read("power.sleep_states", "Show which sleep states work", ["show [available|supported] sleep states"], "Look powercfg.exe /a", covers="9.7")
read("power.battery", "Report on the battery", ["(battery report|show [my] battery (health|report))"], "$b = Get-CimInstance Win32_Battery; $f = Join-Path $env:TEMP 'tethys-battery.xml'; Look powercfg.exe /batteryreport /xml /output $f | Out-Null; [xml]$x = Get-Content -LiteralPath $f -Raw; Remove-Item -LiteralPath $f; "
     "foreach ($c in @($x.BatteryReport.Batteries.Battery)) { [pscustomobject]@{ charge = \"$($b.EstimatedChargeRemaining)%\"; design_mwh = $c.DesignCapacity; full_now_mwh = $c.FullChargeCapacity; health = \"{0:P0}\" -f ([double]$c.FullChargeCapacity / [double]$c.DesignCapacity); cycles = $c.CycleCount } }", covers="9.5")
read("thermal.show", "Check temperature and throttling", ["(is my (cpu|laptop) (throttling|overheating)|check thermal throttling|show temperatures)"],
     "$p = Get-CimInstance Win32_PerfFormattedData_Counters_ProcessorInformation -Filter \"Name='_Total'\"; [pscustomobject]@{ speed = \"$($p.PercentProcessorPerformance)% of base speed\"; limited_to = \"$($p.PercentPerformanceLimit)%\"; throttled = ($p.PercentPerformanceLimit -lt 100) }; "
     "Get-CimInstance Win32_PerfFormattedData_Counters_ThermalZoneInformation -ErrorAction SilentlyContinue | ForEach-Object { [pscustomobject]@{ zone = $_.Name; celsius = $_.Temperature - 273 } }", covers="9.12")
read("thermal.fans", "Look for fans that Windows can see", ["show [my] fans", "(check|inspect) fan control"], "$f = @(Get-CimInstance Win32_Fan -ErrorAction SilentlyContinue); if ($f.Count) { $f | Select-Object Name, Status, ActiveCooling, DesiredSpeed } else { \"This laptop doesn't let Windows see or control its fans. Use the maker's own tool or the BIOS.\" }", covers="9.13")
read("gpu.power", "Show graphics power use", ["show [my] gpu power [settings|limit]"], "$n = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue; if (-not $n) { 'No NVIDIA tools here; other graphics cards are set in their own app.' } else { Look nvidia-smi.exe '--query-gpu=name,power.draw,power.limit,power.min_limit,power.max_limit,temperature.gpu' '--format=csv' }", covers="9.14")
op("gpu.limit", "Limit graphics power to {n} watts", "limit [the|my] gpu [power] to {n:int} watts", "Run nvidia-smi.exe -pl $P.n", admin=True, covers="9.14", before="(Run nvidia-smi.exe '--query-gpu=power.limit' '--format=csv,noheader,nounits') -join ''", undo="Run nvidia-smi.exe -pl ([int][double]\"$B\")", note="NVIDIA cards only, and many laptops lock this. It resets when you restart.")
op("gpu.prefer", "Use the {gpu} graphics for {program}", "use [the] {gpu:power saving|high performance} (gpu|graphics) for {program:path}", "RegSet 'HKCU\\Software\\Microsoft\\DirectX\\UserGpuPreferences' $P.program $(if ($P.gpu -eq 'power saving') { 'GpuPreference=1;' } else { 'GpuPreference=2;' }) 'String'", covers="9.14",
   before="RegGet 'HKCU\\Software\\Microsoft\\DirectX\\UserGpuPreferences' $P.program", undo="RegRestore $B")
