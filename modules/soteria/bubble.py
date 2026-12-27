"""
modules/soteria/bubble.py

A wall round this computer, in four strengths, made of the firewall that the system has already (Windows Firewall, or nftables
on Linux). Nothing of yours is changed for good: all rules carry one name, the state from before is kept, and "open the bubble"
puts it back.

* ``guard``: nobody gets in but your own devices to Hestia, and the ways worms and spies use are shut in both directions.
* ``tunnel``: nothing leaves except through an encrypted tunnel. When the tunnel breaks, the internet stops instead of leaking.
* ``lockdown``: everything is shut. Only programs you let through reach the internet.
* ``isolation``: no traffic at all, in or out, for a while.

The last three come on trial or for a time. The system itself takes them back when that is over, also if Hestia isn't running.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from core import shield

LEVELS = {
    "guard": ("the bubble", "Nobody gets in except your own devices to Hestia. File sharing, remote control and other ways that worms use are shut in both directions. You notice nothing."),
    "tunnel": ("tunnel only", "Nothing leaves this computer except through the encrypted tunnel. If the tunnel breaks, the internet stops instead of leaking."),
    "lockdown": ("lockdown", "Everything is shut. Only the programs on your list reach the internet; everything else, also what hides, gets nowhere."),
    "isolation": ("isolation", "No traffic at all, in or out. Hestia still works on this computer itself, but not from your phone.")}
GROUP = "Hestia bubble"
TABLE = "hestia_bubble"
#: Old or dangerous services: nobody outside your home should reach them, and nothing here should call them out there.
_IN = "21,22,23,69,111,135,137,138,139,445,512,513,514,1433,2049,2323,3306,3389,5432,5555,5800,5900,5985,5986,6379,9200,11211,27017"
_OUT = "23,69,111,135,137,138,139,445,512,513,514,1900,2049,2323,3389,3702,5355,5900,5985,5986"
_HOME = "10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 100.64.0.0/10 169.254.0.0/16".split()
#: Programs that lead a tunnel: where they are, and what their adapter is called.
TUNNELS = {"warp": ("Cloudflare WARP", r"Cloudflare\Cloudflare WARP", "CloudflareWARP"), "proton": ("Proton VPN", r"Proton\VPN", "ProtonVPN*")}
_BROWSERS = (r"Google\Chrome\Application\chrome.exe", r"Microsoft\Edge\Application\msedge.exe", r"Mozilla Firefox\firefox.exe", r"BraveSoftware\Brave-Browser\Application\brave.exe", r"Microsoft\EdgeWebView\Application\*\msedgewebview2.exe")

_RETURN = r"""
Get-NetFirewallRule -Group 'Hestia bubble' -ErrorAction SilentlyContinue | Remove-NetFirewallRule
foreach ($p in @($B)) { if ($p.name -in 'Domain','Private','Public') { Set-NetFirewallProfile -Profile $p.name -Enabled $(if ($p.on -eq 'True') { 'True' } else { 'False' }) -DefaultInboundAction $(if ($p.inbound -in 'Allow','Block') { $p.inbound } else { 'NotConfigured' }) -DefaultOutboundAction $(if ($p.outbound -in 'Allow','Block') { $p.outbound } else { 'NotConfigured' }) } }
Unregister-ScheduledTask -TaskName 'Hestia bubble' -Confirm:$false -ErrorAction SilentlyContinue
"""
_LOOK = "@(Get-NetFirewallProfile | Sort-Object Name | ForEach-Object { [pscustomobject]@{ name = \"$($_.Name)\"; on = \"$($_.Enabled)\"; inbound = \"$($_.DefaultInboundAction)\"; outbound = \"$($_.DefaultOutboundAction)\" } })"


def _coded(d: Any) -> str:
    """Data for PowerShell that can't be read as code.

    Args:
        d (Any): It.

    Returns:
        str: An expression that gives the data back.
    """
    b = base64.b64encode(json.dumps(d).encode()).decode()
    return f"([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{b}')) | ConvertFrom-Json)"


def own() -> list[str]:
    """The programs that Hestia runs as: Python, and the one behind it when it lives in an environment of its own.

    Returns:
        list[str]: Full paths.
    """
    return list(dict.fromkeys(p for p in (sys.executable, getattr(sys, "_base_executable", "")) if p))


def windows(level: str, before: list[dict], port: int, programs: Iterable[str] = (), tunnel: str = "", adapter: str = "", dns: bool = False, until: float = 0.0) -> str:
    """The PowerShell that raises a level, or takes the bubble away.

    Args:
        level (str): Of ``LEVELS``; "" opens the bubble.
        before (list[dict]): The firewall as it was before the first level; empty to read it now.
        port (int): Hestia's own port, which your home may reach.
        programs (Iterable[str]): Full paths that may go out in a lockdown. Defaults to none.
        tunnel (str): The folder of the tunnel's program. Defaults to ``''``.
        adapter (str): The name of its adapter. Defaults to ``''``.
        dns (bool): Whether questions for addresses may only go to your own network. Defaults to ``False``.
        until (float): When the system takes it back, in seconds since 1970; 0 for never. Defaults to ``0.0``.

    Returns:
        str: The script; it leaves ``before`` and ``error`` in ``$J``.
    """
    home = ",".join(f"'{h}'" for h in _HOME)
    body = f"$B = {_coded(before)}; if (-not @($B).Count) {{ $B = {_LOOK} }}\n$Out.before = @($B)\n"
    if not level:
        body += _RETURN
    else:
        rule = lambda name, rest: f"New-NetFirewallRule -DisplayName 'Hestia: {name}' -Group '{GROUP}' {rest} | Out-Null\n"        # noqa: E731
        body += "Get-NetFirewallRule -Group 'Hestia bubble' -ErrorAction SilentlyContinue | Remove-NetFirewallRule\n"
        for proto in ("TCP", "UDP"):
            body += rule(f"old doors {proto}", f"-Direction Inbound -Protocol {proto} -LocalPort {_IN} -Action Block")
            body += rule(f"old ways out {proto}", f"-Direction Outbound -Protocol {proto} -RemotePort {_OUT} -RemoteAddress Internet -Action Block")
            if dns:
                body += rule(f"addresses only from home {proto}", f"-Direction Outbound -Protocol {proto} -RemotePort 53,853 -RemoteAddress Internet -Action Block")
        if level != "isolation":
            body += f"foreach ($me in @({_coded(own())})) {{ " + rule("your devices", f"-Direction Inbound -Protocol TCP -LocalPort {int(port)} -RemoteAddress {home} -Program $me -Action Allow").strip() + " }\n"
        if level == "isolation":
            body += rule("nothing in", "-Direction Inbound -Action Block") + rule("nothing out", "-Direction Outbound -Action Block")
        if level in ("tunnel", "lockdown"):
            body += rule("network address", "-Direction Outbound -Protocol UDP -LocalPort 68 -RemotePort 67 -Action Allow")
            body += f"foreach ($me in @({_coded(own())})) {{ " + rule("Hestia at home", f"-Direction Outbound -RemoteAddress {home} -Program $me -Action Allow").strip() + " }\n"
        if level == "tunnel":
            body += f"$A = {_coded(adapter)}; $T = {_coded(tunnel)}\n$N = @(Get-NetAdapter -Name $A -IncludeHidden -ErrorAction SilentlyContinue | Where-Object {{ $_.Status -eq 'Up' }} | ForEach-Object {{ \"$($_.Name)\" }})\nif (-not $N.Count) {{ throw 'the tunnel is not connected' }}\n"
            body += rule("through the tunnel", "-Direction Outbound -InterfaceAlias $N -Action Allow")
            body += "foreach ($f in Get-ChildItem -LiteralPath $T -Recurse -Filter *.exe) { " + rule("the tunnel itself", "-Direction Outbound -Program $f.FullName -Action Allow").strip() + " }\n"
        if level == "lockdown":
            for proto in ("UDP", "TCP"):
                body += rule(f"addresses {proto}", f"-Direction Outbound -Protocol {proto} -RemotePort 53,853{',443' if proto == 'TCP' else ''} -Service Dnscache -Action Allow")
            for s in ("wuauserv", "BITS", "DoSvc", "CryptSvc", "WinDefend"):
                body += rule(f"Windows updates {s}", f"-Direction Outbound -Protocol TCP -RemotePort 80,443 -Service {s} -Action Allow")
            body += rule("time", "-Direction Outbound -Protocol UDP -RemotePort 123 -Service W32Time -Action Allow")
            body += f"foreach ($f in @({_coded(list(programs))})) {{ if ($f) {{ " + rule("let through", "-Direction Outbound -Program $f -Action Allow").strip() + " } }\n"
        out = "Block" if level in ("tunnel", "lockdown", "isolation") else "$(if ($p.outbound -in 'Allow','Block') { $p.outbound } else { 'NotConfigured' })"
        body += f"foreach ($p in @($B)) {{ Set-NetFirewallProfile -Profile $p.name -Enabled True -DefaultInboundAction Block -DefaultOutboundAction {out} }}\n"
        body += "Unregister-ScheduledTask -TaskName 'Hestia bubble' -Confirm:$false -ErrorAction SilentlyContinue\n"
        if until:
            body += ("$Back = '$B = (''' + (ConvertTo-Json -InputObject @($B) -Compress).Replace(\"'\", \"''\") + ''' | ConvertFrom-Json)' + @'\n" + _RETURN + "'@\n"
                     "$E = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($Back))\n"
                     f"$When = [DateTimeOffset]::FromUnixTimeSeconds({int(until)}).LocalDateTime\n"
                     "$Act = New-ScheduledTaskAction -Execute \"$env:SystemRoot\\System32\\WindowsPowerShell\\v1.0\\powershell.exe\" -Argument \"-NoProfile -WindowStyle Hidden -EncodedCommand $E\"\n"
                     "$Set = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries\n"
                     "Register-ScheduledTask -TaskName 'Hestia bubble' -Action $Act -Trigger (New-ScheduledTaskTrigger -Once -At $When) -Settings $Set -User 'SYSTEM' -RunLevel Highest -Force | Out-Null\n")
    # The way back is registered before the wall goes up only if something fails: then everything is taken away again.
    return ("$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'\n$Out = @{ error = ''; before = @() }\ntry {\n" + body
            + "} catch { $Out.error = \"$($_.Exception.Message)\"; if ($B) { try {" + _RETURN.replace("\n", "; ").strip("; ") + "} catch { } } }\n$J = ConvertTo-Json -InputObject $Out -Depth 4 -Compress\n")


def linux(level: str, port: int, adapter: str = "", endpoint: str = "", dns: bool = False, until: float = 0.0) -> str:
    """The same as a shell script for nftables. A program can't be told apart there, so a lockdown lets the web and names through.

    Args:
        level (str): Of ``LEVELS``; "" opens the bubble.
        port (int): Hestia's own port.
        adapter (str): The tunnel's interface. Defaults to ``''``.
        endpoint (str): Address and port of the tunnel's other end, such as "1.2.3.4:51820". Defaults to ``''``.
        dns (bool): Whether questions for addresses stay at home. Defaults to ``False``.
        until (float): When the system takes it back; 0 for never. Defaults to ``0.0``.

    Returns:
        str: The script.
    """
    gone = f"nft delete table inet {TABLE} 2>/dev/null; true"
    if not level:
        return f"systemctl stop hestia-bubble.timer 2>/dev/null; {gone}"
    home = "{ " + ", ".join(_HOME) + " }"
    six = "{ fe80::/10, fc00::/7 }"
    rin, rout, find = ["iif lo accept"], ["oif lo accept"], ""
    if level != "isolation":
        rin += ["ct state established,related accept", "meta l4proto ipv6-icmp accept", "ip protocol icmp accept", "udp dport 68 accept", f"ip saddr {home} tcp dport {int(port)} accept"]
        rout += [f"ip daddr != {home} meta l4proto {{ tcp, udp }} th dport {{ {_OUT} }} drop"]
        if dns:
            rout.append(f"ip daddr != {home} meta l4proto {{ tcp, udp }} th dport {{ 53, 853 }} drop")
    if level == "guard":
        rout.append("accept")
    if level in ("tunnel", "lockdown"):
        rout += ["meta l4proto ipv6-icmp accept", "udp dport 67 accept", f"ip daddr {home} accept", f"ip6 daddr {six} accept"]
    if level == "tunnel":
        if not re.fullmatch(r"[\w.-]{1,15}", adapter) or endpoint and not re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}:\d{1,5}", endpoint):
            raise ValueError("I can't see an open tunnel. Connect it first")
        ip, p = endpoint.split(":") if endpoint else ("$IP", "$PORT")
        find = "" if endpoint else f"EP=$(wg show '{adapter}' endpoints | awk 'NR==1 {{ print $2 }}'); IP=${{EP%:*}}; PORT=${{EP##*:}}; [ -n \"$EP\" ] || {{ echo 'WireGuard names no other end' >&2; exit 1; }}\n"
        rout += [f'oifname "{adapter}" accept', f"ip daddr {ip} udp dport {p} accept"]
    if level == "lockdown":
        rout += ["meta l4proto { tcp, udp } th dport { 53, 80, 123, 443, 853 } accept"]
    text = (f"table inet {TABLE}\ndelete table inet {TABLE}\ntable inet {TABLE} {{\n chain input {{ type filter hook input priority -10; policy drop;\n  " + "\n  ".join(rin) + "\n }\n"
            " chain output { type filter hook output priority -10; policy drop;\n  " + "\n  ".join(rout) + "\n }\n}\n")
    wait = int(until - time.time()) if until else 0
    timer = f"systemctl stop hestia-bubble.timer 2>/dev/null; systemd-run --quiet --unit=hestia-bubble --on-active={wait}s --timer-property=AccuracySec=1s nft delete table inet {TABLE} || {{ {gone}; echo 'no timer, so nothing was changed' >&2; exit 1; }}" if wait > 0 else "systemctl stop hestia-bubble.timer 2>/dev/null; true"
    return f"command -v nft >/dev/null || {{ echo 'nftables is not installed' >&2; exit 1; }}\n{find}nft -f - <<END || exit 1\n{text}END\n{timer}\n"


class Bubble:
    """Raises the wall, remembers how it was before, and opens it again."""

    def __init__(self, folder: Any, port: int = 5000, system: str = "", run: Optional[Callable[[str], dict]] = None, clock: Callable[[], float] = time.time) -> None:
        """Open its record.

        Args:
            folder (Any): Where it is kept.
            port (int): Hestia's own port. Defaults to ``5000``.
            system (str): ``windows``, ``linux`` or ``mac``; found out when empty. Defaults to ``''``.
            run (Optional[Callable[[str], dict]]): Runs a script with administrator rights; for tests. Optional.
            clock (Callable[[], float]): The time; for tests. Defaults to ``time.time``.
        """
        self._file, self.port, self._clock = Path(folder) / "bubble.json", port, clock
        self.system = system or {"win32": "windows", "darwin": "mac"}.get(sys.platform, "linux")
        self._run = run or (lambda t: shield.run_windows(t, admin=True) if self.system == "windows" else shield._root(t) or {})

    def state(self) -> dict:
        """The level and since when. A level whose time is over counts as gone, for the system has taken it back.

        Returns:
            dict: ``level`` ("" when open), ``at``, ``until``, ``trial``, ``before`` and ``programs``.
        """
        try:
            s = json.loads(self._file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            s = {}
        if s.get("until") and s["until"] <= self._clock():
            s.update(level="", until=0, trial=False)
        return {"level": "", "at": 0, "until": 0, "trial": False, "before": [], "programs": [], **s}

    def _save(self, s: dict) -> None:
        """Keep the record.

        Args:
            s (dict): It.
        """
        self._file.parent.mkdir(parents=True, exist_ok=True)
        part = self._file.with_suffix(".part")
        part.write_text(json.dumps(s, indent=1), encoding="utf-8")
        part.replace(self._file)

    def programs(self) -> list[str]:
        """What may go out in a lockdown: Hestia, Ollama, the browsers here and what you added.

        Returns:
            list[str]: Full paths.
        """
        found = [*own(), shutil.which("ollama") or ""]
        for root in {os.environ.get(k, "") for k in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")} - {""}:
            for b in _BROWSERS:
                found += [str(p) for p in sorted(Path(root).glob(b.replace("\\", "/")))]
        return list(dict.fromkeys(p for p in [*found, *self.state()["programs"]] if p))

    def let(self, program: str, out: bool = True) -> str:
        """Put a program on the list for a lockdown, or take it off.

        Args:
            program (str): Its full path.
            out (bool): False takes it off. Defaults to ``True``.

        Returns:
            str: The path.

        Raises:
            ValueError: When it isn't a program.
        """
        p = Path(program.strip().strip("\"'")).expanduser()
        if out and not p.is_file():
            raise ValueError(f"I can't find {program}. Give the full path of the program in quotes")
        s = self.state()
        s["programs"] = [x for x in s["programs"] if x.lower() != str(p).lower()] + ([str(p)] if out else [])
        self._save(s)
        return str(p)

    def tunnel(self) -> tuple[str, str, str]:
        """The tunnel that is there.

        Returns:
            tuple[str, str, str]: Its name, the folder of its program (or the other end, on Linux) and its adapter; empty when there is none.
        """
        import psutil
        if self.system == "windows":
            for name, folder, adapter in TUNNELS.values():
                p = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / folder.replace("\\", "/")
                if p.is_dir():
                    return name, str(p), adapter
            return "", "", ""
        up = [n for n, s in psutil.net_if_stats().items() if s.isup and re.match(r"(?:wg|tun|proton|CloudflareWARP|tailscale)", n)]
        return (up[0], "", up[0]) if up else ("", "", "")

    def raise_to(self, level: str, minutes: float = 0, trial: bool = False, dns: bool = False) -> dict:
        """Raise a level. You said yes to this.

        Args:
            level (str): Of ``LEVELS``.
            minutes (float): How long; 0 for as long as you want. Defaults to ``0``.
            trial (bool): Whether it goes unless you say "keep it". Defaults to ``False``.
            dns (bool): Whether questions for addresses stay at home. Defaults to ``False``.

        Returns:
            dict: The state.

        Raises:
            ValueError: When it can't be done here; nothing is changed then.
        """
        if level not in LEVELS:
            raise ValueError("I know the bubble, tunnel only, lockdown and isolation")
        if self.system == "mac":
            raise ValueError("On a Mac I can't raise the bubble yet. \"Secure my laptop\" switches its firewall and stealth mode on")
        s, now = self.state(), self._clock()
        until = now + 60 * minutes if minutes else 0
        name, folder, adapter = self.tunnel() if level == "tunnel" else ("", "", "")
        if level == "tunnel" and not name:
            raise ValueError("There is no tunnel here that I could lock you to. Say \"set up a tunnel\" first")
        text = windows(level, s["before"] if s["level"] else [], self.port, self.programs(), folder, adapter, dns, until) if self.system == "windows" else linux(level, self.port, adapter, "", dns, until)
        got = self._do(text)
        s.update(level=level, at=now, until=until, trial=trial and bool(until), before=got.get("before") or s["before"], dns=dns)
        self._save(s)
        return s

    def keep(self) -> dict:
        """Keep a level that was on trial.

        Returns:
            dict: The state.

        Raises:
            ValueError: When none is.
        """
        s = self.state()
        if not s["level"] or not s["trial"]:
            raise ValueError("Nothing is on trial")
        return self.raise_to(s["level"], 0, dns=bool(s.get("dns")))

    def open(self) -> None:
        """Take the bubble away and put the firewall back as it was.

        Raises:
            ValueError: When the system refuses.
        """
        s = self.state()
        self._do(windows("", s["before"], self.port) if self.system == "windows" else linux("", self.port))
        s.update(level="", until=0, trial=False, before=[])
        self._save(s)

    def _do(self, text: str) -> dict:
        """Run a script.

        Args:
            text (str): It.

        Returns:
            dict: What it said.

        Raises:
            ValueError: When it failed.
        """
        try:
            got = self._run(text) or {}
        except OSError as exc:
            raise ValueError(str(exc)) from exc
        if got.get("error"):
            raise ValueError(f"The firewall said: {got['error']}. I put everything back as it was")
        return got


#: Where the raised level can be undone by hand, should everything else fail.
BY_HAND = {"windows": "Windows Security, Firewall & network protection, Restore firewalls to default", "linux": f"sudo nft delete table inet {TABLE}"}
