"""
modules/tethys/runner.py

Runs one catalogue operation in Windows PowerShell and returns what it said.

* Values are passed as base64 JSON and read as ``$P``; nothing you typed is ever part of the script.
* An operation that needs administrator rights starts its own elevated PowerShell, so Windows shows its usual
  permission prompt every time. Hestia itself never runs elevated and never sees a password.
* State before, the change and the check afterwards run in that one process, so there is one prompt per change.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

PROLOGUE = r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
function RegPath($p) { "Registry::$($p -replace '^HKLM\\', 'HKEY_LOCAL_MACHINE\' -replace '^HKCU\\', 'HKEY_CURRENT_USER\')" }
function RegName($n) { if ("$n" -eq '(default)') { '' } else { "$n" } }
function RegGet($p, $n) {
  $k = Get-Item -LiteralPath (RegPath $p) -ErrorAction SilentlyContinue
  if ($k -and ($k.GetValueNames() -contains (RegName $n))) {
    [pscustomobject]@{ path = $p; name = $n; exists = $true; value = $k.GetValue((RegName $n), $null, 'DoNotExpandEnvironmentNames'); kind = "$($k.GetValueKind((RegName $n)))" }
  } else { [pscustomobject]@{ path = $p; name = $n; exists = $false; value = $null; kind = '' } }
}
$global:RegDone = @()
function RegSet($p, $n, $v, $kind) {
  $full = (RegPath $p) -replace '^Registry::', ''
  $hive, $sub = $full -split '\\', 2
  $root = @{ HKEY_LOCAL_MACHINE = [Microsoft.Win32.Registry]::LocalMachine; HKEY_CURRENT_USER = [Microsoft.Win32.Registry]::CurrentUser; HKEY_CLASSES_ROOT = [Microsoft.Win32.Registry]::ClassesRoot; HKEY_USERS = [Microsoft.Win32.Registry]::Users }[$hive]
  if (-not $root) { throw "I don't know the registry hive $hive." }
  if ($kind -eq 'Binary') { $v = [byte[]]$v } elseif ($kind -eq 'MultiString') { $v = [string[]]$v }
  $key = $root.CreateSubKey($sub)
  try { $key.SetValue((RegName $n), $v, [Microsoft.Win32.RegistryValueKind]$kind) } finally { $key.Close() }
  $global:RegDone += , [pscustomobject]@{ path = $p; name = $n; value = $v }
}
function RegHeld {
  # A later write to the same value replaces an earlier one.
  $last = @{}; foreach ($x in $global:RegDone) { $last["$($x.path)|$($x.name)"] = $x }
  foreach ($x in $last.Values) { $now = RegGet $x.path $x.name; if (-not $now.exists -or (@($now.value) -join "`n") -ne (@($x.value) -join "`n")) { return $false } }
  $true
}
function RegRestore($b) {
  foreach ($x in @($b)) {
    if ($x.exists) { RegSet $x.path $x.name $x.value $x.kind }
    elseif (Test-Path -LiteralPath (RegPath $x.path)) { Remove-ItemProperty -LiteralPath (RegPath $x.path) -Name $x.name -ErrorAction SilentlyContinue }
  }
}
function Run {
  $ErrorActionPreference = 'Continue'
  $exe = $args[0]; $rest = @($args | Select-Object -Skip 1)
  $o = & $exe @rest 2>&1 | ForEach-Object { "$_" -replace "`0", '' }
  if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 3010) { throw "$exe reported error ${LASTEXITCODE}: $(($o | Where-Object { $_ } | Select-Object -Last 4) -join ' ')" }
  $o
}
function Look {
  $ErrorActionPreference = 'Continue'
  $exe = $args[0]; $rest = @($args | Select-Object -Skip 1)
  & $exe @rest 2>&1 | ForEach-Object { "$_" -replace "`0", '' }
}
function Flat($o) {
  if ($null -eq $o) { return $null }
  if ($o -is [string] -or $o -is [bool] -or $o -is [int] -or $o -is [long] -or $o -is [double] -or $o -is [uint32] -or $o -is [uint64]) { return $o }
  if ($o -is [datetime]) { return $o.ToString('yyyy-MM-dd HH:mm') }
  if ($o -is [enum] -or $o -is [guid] -or $o -is [version] -or $o -is [timespan] -or $o -is [decimal] -or $o -is [char]) { return "$o" }
  if ($o -is [byte[]]) { return [int[]]$o }
  if ($o -is [System.Collections.IDictionary]) { $h = [ordered]@{}; foreach ($k in $o.Keys) { $h["$k"] = Flat $o[$k] }; return $h }
  if ($o -is [System.Collections.IEnumerable]) { return , @($o | ForEach-Object { Flat $_ }) }
  if ($o -is [System.Management.Automation.PSCustomObject]) { $h = [ordered]@{}; foreach ($q in $o.PSObject.Properties) { $h[$q.Name] = Flat $q.Value }; return $h }
  "$o"
}
"""

_BODY = r"""
$On = "$($P.do)$($P.state)" -match '^(enable|turn on|on|show|allow|block)$'
$R = [ordered]@{ ok = $false; before = $null; output = @(); after = $null; held = $null; error = '' }
$HasCheck = $@HASCHECK@
try {
  $R.before = Flat (& { @BEFORE@ })
  $B = $R.before
  $R.output = @(& { @SCRIPT@ } | ForEach-Object { Flat $_ })
  $R.ok = $true
  try { $R.after = Flat (& { @VERIFY@ }) } catch { $R.after = "could not check: $($_.Exception.Message)" }
  if ($HasCheck -or $global:RegDone.Count) {
    # Windows is sometimes slow to show a change, so a first "no" isn't the last word.
    foreach ($pause in @WAITS@) {
      if ($pause) { Start-Sleep -Milliseconds $pause }
      try { $R.held = [bool]((RegHeld) -and (-not $HasCheck -or [bool](@(& { @CHECK@ })[-1]))) } catch { $R.held = $null; $R.after = "could not check: $($_.Exception.Message)" }
      if ($R.held) { break }
    }
  }
} catch { $R.error = "$($_.Exception.Message)" }
$J = ConvertTo-Json -InputObject $R -Depth 8 -Compress
"""


class RunnerError(RuntimeError):
    """The command couldn't be run at all. The message is shown to the user."""


def on_windows() -> bool:
    """Whether this computer runs Windows.

    Returns:
        bool: True if so.
    """
    return sys.platform == "win32"


def powershell() -> str:
    """Windows PowerShell's full path, so a planted ``powershell.exe`` on PATH is never used.

    Returns:
        str: The path.
    """
    return str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe")


def _data(name: str, value: Any) -> str:
    """A PowerShell line that sets ``$name`` to *value*, carried as base64 so it can't be read as code.

    Args:
        name (str): Variable name.
        value (Any): JSON-serialisable value.

    Returns:
        str: The line.
    """
    b64 = base64.b64encode(json.dumps(value).encode("utf-8")).decode("ascii")
    return f"${name} = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{b64}')) | ConvertFrom-Json\n"


def build(script: str, params: dict, before: str = "", verify: str = "", state: Any = None, check: str = "", waits: tuple = (0, 700, 1500, 3000)) -> str:
    """The complete PowerShell for one operation.

    Args:
        script (str): The operation's template.
        params (dict): Its values (``$P``).
        before (str): Reads the state first. Defaults to ``''``.
        verify (str): Reads the result afterwards. Defaults to ``''``.
        state (Any): For an undo, the saved state (``$B``). Optional.
        check (str): Gives true when the wanted state is there; its answer becomes ``held``. Defaults to ``''``.
        waits (tuple): Milliseconds to wait before each look. Defaults to four looks within about five seconds.

    Returns:
        str: PowerShell that leaves its JSON result in ``$J``.
    """
    body = _BODY.replace("@BEFORE@", "$SavedState" if state is not None else before)
    body = body.replace("@VERIFY@", verify).replace("@SCRIPT@", script)
    body = body.replace("@HASCHECK@", "true" if check else "false").replace("@WAITS@", ", ".join(map(str, waits))).replace("@CHECK@", check or "$true")
    return PROLOGUE + _data("P", params or {}) + (_data("SavedState", state) if state is not None else "") + body


def readable(script: str, params: dict) -> str:
    """The command as shown for approval, with its values written in.

    Args:
        script (str): The template.
        params (dict): Its values.

    Returns:
        str: PowerShell to read, not to run.
    """
    import re

    def show(m: "re.Match[str]") -> str:
        """Write one value.

        Args:
            m ('re.Match[str]'): A ``$P.name`` or ``$($P.name)``.

        Returns:
            str: One value.
        """
        name = m.group(1) or m.group(2)
        v = params.get(name, "")
        if isinstance(v, list):
            return ", ".join(map(str, v))
        return str(v) if m.group(1) or isinstance(v, int) else "'" + str(v).replace("'", "''") + "'"
    return re.sub(r"\$\(\$P\.(\w+)\)|\$P\.(\w+)", show, script)


class PowerShellRunner:
    """Runs operations on this computer."""

    def __init__(self, exe: Optional[str] = None) -> None:
        """Create the runner.

        Args:
            exe (Optional[str]): PowerShell to use; Windows PowerShell when omitted. Optional.
        """
        self.exe = exe or powershell()

    def run(self, script: str, params: dict, *, before: str = "", verify: str = "", state: Any = None, admin: bool = False,
            window: bool = False, timeout: int = 120, check: str = "") -> dict:
        """Run one operation and wait for it.

        Args:
            script (str): The template.
            params (dict): Its values.
            before (str): Reads the state first. Defaults to ``''``.
            verify (str): Reads the result afterwards. Defaults to ``''``.
            state (Any): The saved state, for an undo. Optional.
            admin (bool): Ask Windows for administrator rights. Defaults to ``False``.
            window (bool): Show the console, for commands that ask you something. Defaults to ``False``.
            timeout (int): Seconds to wait. Defaults to ``120``.
            check (str): Gives true when the wanted state is there. Defaults to ``''``.

        Returns:
            dict: ``ok``, ``before``, ``output``, ``after``, ``error`` and ``held``: whether the state was seen, None when it couldn't be told.

        Raises:
            RunnerError: When it couldn't start, was refused at the prompt or took too long.
        """
        full = build(script, params, before, verify, state, check)
        folder = Path(tempfile.mkdtemp(prefix="tethys_"))
        try:
            return self._run(full, folder, admin, window, timeout)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def _run(self, full: str, folder: Path, admin: bool, window: bool, timeout: int) -> dict:
        """Write the script, start it and read the result.

        The elevated process re-reads the file, so it checks the file's hash first: if anything changed it between
        your yes and the prompt, nothing runs.

        Args:
            full (str): The complete script.
            folder (Path): A new, private folder.
            admin (bool): Elevate.
            window (bool): Show the console.
            timeout (int): Seconds to wait.

        Returns:
            dict: The operation's result.

        Raises:
            RunnerError: When it couldn't start, was refused or took too long.
        """
        import hashlib
        script, result = folder / "op.ps1", folder / "result.json"
        data = full.encode("utf-8")
        script.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        q = lambda p: str(p).replace("'", "''")                                          # noqa: E731
        boot = (f"$b=[IO.File]::ReadAllBytes('{q(script)}');"
                "$h=-join([Security.Cryptography.SHA256]::Create().ComputeHash($b)|ForEach-Object{$_.ToString('x2')});"
                f"if($h -ne '{digest}'){{exit 77}};"
                ". ([ScriptBlock]::Create([Text.Encoding]::UTF8.GetString($b)));"
                f"[IO.File]::WriteAllText('{q(result)}',$J,(New-Object Text.UTF8Encoding $false))")
        enc = base64.b64encode(boot.encode("utf-16-le")).decode("ascii")
        inner = ["-NoLogo", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", enc]
        if admin or window:
            verb = "-Verb RunAs " if admin else ""
            style = "Normal" if window else "Hidden"
            outer = ("$ErrorActionPreference='Stop';try{"
                     f"$p=Start-Process -FilePath '{q(self.exe)}' {verb}-WindowStyle {style} -PassThru "
                     f"-ArgumentList '{' '.join(inner)}';"
                     f"if(-not $p.WaitForExit({int(timeout) * 1000})){{exit 75}};exit $p.ExitCode}}catch{{exit 76}}")
            args = [self.exe, "-NoLogo", "-NoProfile", "-EncodedCommand", base64.b64encode(outer.encode("utf-16-le")).decode("ascii")]
        else:
            args = [self.exe, *inner]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            done = subprocess.run(args, capture_output=True, timeout=timeout + 60, creationflags=flags, stdin=subprocess.DEVNULL)
        except FileNotFoundError as exc:
            raise RunnerError("Windows PowerShell isn't where I expect it, so I can't run that.") from exc
        except subprocess.TimeoutExpired as exc:
            raise RunnerError("That took too long, so I stopped waiting. It may still finish on its own.") from exc
        if done.returncode == 75:
            raise RunnerError("That is still running; I stopped waiting for it. Check the result before trying again.")
        if done.returncode == 76:
            raise RunnerError("Windows didn't give permission (the administrator prompt was closed or refused), so nothing was changed.")
        if done.returncode == 77:
            raise RunnerError("The command file changed after you approved it, so I didn't run it.")
        try:
            return json.loads(result.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            detail = done.stderr.decode("utf-8", "replace").strip()[-300:]
            logger.warning("Tethys: no result (exit %s): %s", done.returncode, detail)
            raise RunnerError("PowerShell stopped without giving a result, so I can't say whether anything changed.") from exc
