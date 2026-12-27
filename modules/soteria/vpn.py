"""
modules/soteria/vpn.py

Your own private network with WireGuard. The computer Hestia runs on is its centre; each device gets its own key, which
you can take away. Nothing goes through a company.

* ``home``: only what is meant for Hestia, and the questions for site addresses, go through it. Ads and telemetry are then
  blocked on mobile data too, and nothing gets slower.
* ``all``: everything goes through your home. Use it on a hotel's or café's Wi-Fi.

A device's private key is shown once, as a QR code or a file, and is not kept.
"""
from __future__ import annotations

import base64
import ipaddress
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

from core import shield

NET = ipaddress.ip_network("10.77.0.0/24")
HUB = "10.77.0.1"
NAME = "hestia"


class VpnError(RuntimeError):
    """It couldn't be done. The message is shown to you."""


def keys() -> tuple[str, str]:
    """A new pair of keys.

    Returns:
        tuple[str, str]: The private and the public key, as WireGuard writes them.
    """
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat
    k = X25519PrivateKey.generate()
    return (base64.b64encode(k.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())).decode(),
            base64.b64encode(k.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode())


def _root_sh(text: str) -> dict:
    """Run a fixed script as administrator on Linux or macOS.

    Args:
        text (str): The script.

    Returns:
        dict: Nothing in particular.
    """
    shield._root(text)
    return {}


class Vpn:
    """The network's settings and devices, in one file that only you can read."""

    def __init__(self, folder: Any, port: int = 51820, run: Optional[Callable[[str], dict]] = None, system: str = "") -> None:
        """Open it.

        Args:
            folder (Any): Where it is kept.
            port (int): The port others reach it at. Defaults to ``51820``.
            run (Optional[Callable[[str], dict]]): Runs a script with administrator rights; for tests. Optional.
            system (str): ``windows`` or another; found out when empty. Defaults to ``''``.
        """
        self.folder, self.port = Path(folder), int(port)
        self.windows = (system or ("windows" if sys.platform == "win32" else "linux")) == "windows"
        self._run = run or ((lambda t: shield.run_windows(t, admin=True, seconds=180)) if self.windows else _root_sh)
        self._file, self.conf = self.folder / "vpn.json", self.folder / f"{NAME}.conf"

    # -- its file --------------------------------------------------------------------------------------------------
    def state(self) -> dict:
        """Everything about it.

        Returns:
            dict: ``private``, ``public``, ``peers``, ``address`` and ``on``; empty before it is set up.
        """
        try:
            return json.loads(self._file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _write(self, path: Path, text: str) -> None:
        """Write a file only you can read.

        Args:
            path (Path): The file.
            text (str): Its text.
        """
        self.folder.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.unlink(missing_ok=True)
        with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        if sys.platform == "win32":                              # the rights of the folder would let other accounts read it
            me = f"{os.environ.get('USERDOMAIN', '.')}\\{os.environ.get('USERNAME', '')}"
            subprocess.run(["icacls", str(part), "/inheritance:r", "/grant:r", f"{me}:F", "*S-1-5-18:F", "*S-1-5-32-544:F"], capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        os.replace(part, path)

    def _save(self, s: dict) -> None:
        """Keep the settings and write what WireGuard reads.

        Args:
            s (dict): The settings.
        """
        self._write(self._file, json.dumps(s, indent=1))
        self._write(self.conf, self.server(s))

    def server(self, s: dict) -> str:
        """WireGuard's file for this computer.

        Args:
            s (dict): The settings.

        Returns:
            str: The file.
        """
        out = [f"[Interface]\nPrivateKey = {s['private']}\nAddress = {HUB}/{NET.prefixlen}\nListenPort = {self.port}\n"]
        out += [f"[Peer]\n# {p['name']}\nPublicKey = {p['public']}\nPresharedKey = {p['shared']}\nAllowedIPs = {p['ip']}/32\n" for p in s["peers"]]
        return "\n".join(out)

    # -- setting it up ---------------------------------------------------------------------------------------------
    @staticmethod
    def program(windows: bool) -> str:
        """Where WireGuard is.

        Args:
            windows (bool): On Windows.

        Returns:
            str: The program; empty when it isn't installed.
        """
        if windows:
            p = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "WireGuard" / "wireguard.exe"
            return str(p) if p.exists() else ""
        return shutil.which("wg-quick") or ""

    def set_up(self, address: str) -> dict:
        """Make the keys, once, and note how devices reach this computer.

        Args:
            address (str): An address or a name.

        Returns:
            dict: The settings.
        """
        s = self.state()
        if not s:
            private, public = keys()
            s = {"private": private, "public": public, "peers": [], "on": False, "made": time.time()}
        s["address"] = address
        self._save(s)
        return s

    def switch(self, on: bool) -> None:
        """Start it with Windows from now on, or stop it. The system asks for permission.

        Args:
            on (bool): On or off.

        Raises:
            VpnError: When WireGuard is missing or it didn't work.
        """
        s, exe = self.state(), self.program(self.windows)
        if not s:
            raise VpnError("The private network isn't set up yet. Say \"set up my vpn\".")
        if not exe:
            raise VpnError("WireGuard isn't installed. Get it from wireguard.com/install" + (" or say \"install the program WireGuard.WireGuard\" to Tethys" if self.windows else " or your package manager") + ", then ask again.")
        try:
            got = self._run(self.script(on, exe))
        except OSError as exc:
            raise VpnError(str(exc)) from exc
        if got.get("error"):
            raise VpnError(f"WireGuard said: {got['error']}")
        s["on"] = on
        self._save(s)

    def script(self, on: bool, exe: str) -> str:
        """What is run with administrator rights.

        Args:
            on (bool): On or off.
            exe (str): WireGuard.

        Returns:
            str: PowerShell on Windows, otherwise a shell script.
        """
        if not self.windows:
            import shlex
            f = shlex.quote(str(self.conf.resolve()))
            return f"wg-quick down {f} 2>/dev/null; " + (f"sysctl -qw net.ipv4.ip_forward=1; wg-quick up {f}" if on else "true")
        data = base64.b64encode(json.dumps({"exe": exe, "conf": str(self.conf.resolve()), "port": self.port, "net": str(NET), "full": any(p["way"] == "all" for p in self.state().get("peers", []))}).encode()).decode()
        off = ("$svc = 'WireGuardTunnel$" + NAME + "'; if (Get-Service $svc -ErrorAction SilentlyContinue) { & $P.exe /uninstalltunnelservice '" + NAME + "' | Out-Null; for ($i = 0; $i -lt 40 -and (Get-Service $svc -ErrorAction SilentlyContinue); $i++) { Start-Sleep -Milliseconds 250 } }; "
               "Get-NetFirewallRule -Group 'Hestia Soteria VPN' -ErrorAction SilentlyContinue | Remove-NetFirewallRule; Get-NetNat -Name 'HestiaVPN' -ErrorAction SilentlyContinue | Remove-NetNat -Confirm:$false; ")
        go = ("& $P.exe /installtunnelservice $P.conf | Out-Null; for ($i = 0; $i -lt 40 -and \"$((Get-Service $svc -ErrorAction SilentlyContinue).Status)\" -ne 'Running'; $i++) { Start-Sleep -Milliseconds 250 }; "
              "if (\"$((Get-Service $svc -ErrorAction SilentlyContinue).Status)\" -ne 'Running') { throw 'the tunnel did not start' }; "
              "New-NetFirewallRule -DisplayName 'Hestia private network' -Group 'Hestia Soteria VPN' -Direction Inbound -Protocol UDP -LocalPort $P.port -Action Allow | Out-Null; "
              "foreach ($x in 'UDP','TCP') { New-NetFirewallRule -DisplayName \"Hestia private network DNS $x\" -Group 'Hestia Soteria VPN' -Direction Inbound -Protocol $x -LocalPort 53 -RemoteAddress $P.net -Action Allow | Out-Null }; "
              "if ($P.full) { New-NetNat -Name 'HestiaVPN' -InternalIPInterfaceAddressPrefix $P.net | Out-Null; Set-NetIPInterface -InterfaceAlias '" + NAME + "' -AddressFamily IPv4 -Forwarding Enabled } ") if on else ""
        return ("$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'\n"
                f"$P = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{data}')) | ConvertFrom-Json\n"
                f"$Out = @{{ error = '' }}; try {{ {off}{go}}} catch {{ $Out.error = \"$($_.Exception.Message)\" }}\n$J = ConvertTo-Json -InputObject $Out -Compress\n")

    # -- devices ---------------------------------------------------------------------------------------------------
    def add(self, name: str, way: str = "home") -> str:
        """Let a device in.

        Args:
            name (str): What you call it.
            way (str): ``home`` or ``all``. Defaults to ``'home'``.

        Returns:
            str: The file for the device, with its private key. It isn't kept.

        Raises:
            VpnError: When the network isn't set up, is full or has that device already.
        """
        s = self.state()
        if not s:
            raise VpnError("The private network isn't set up yet. Say \"set up my vpn\".")
        name = " ".join(re.sub(r"[^\w .-]", " ", name).split())[:40] or "device"
        if any(p["name"].lower() == name.lower() for p in s["peers"]):
            raise VpnError(f"{name} is in it already. To get a new code, first say \"remove {name} from the vpn\".")
        used = {p["ip"] for p in s["peers"]} | {HUB}
        ip = next((str(i) for i in NET.hosts() if str(i) not in used), "")
        if not ip:
            raise VpnError("The private network is full.")
        private, public = keys()
        shared = base64.b64encode(secrets.token_bytes(32)).decode()
        s["peers"].append({"name": name, "public": public, "shared": shared, "ip": ip, "way": way, "added": time.time()})
        self._save(s)
        host = f"[{s['address']}]" if ":" in s["address"] else s["address"]
        through = "0.0.0.0/0, ::/0" if way == "all" else f"{HUB}/32"
        return (f"[Interface]\nPrivateKey = {private}\nAddress = {ip}/32\nDNS = {HUB}\n\n[Peer]\nPublicKey = {s['public']}\nPresharedKey = {shared}\n"
                f"Endpoint = {host}:{self.port}\nAllowedIPs = {through}\nPersistentKeepalive = 25\n")

    def remove(self, name: str) -> str:
        """Take a device's key away.

        Args:
            name (str): What you call it.

        Returns:
            str: Its name.

        Raises:
            VpnError: When there is no such device.
        """
        s = self.state()
        hit = [p for p in s.get("peers", []) if p["name"].lower() == name.strip().lower()]
        if not hit:
            raise VpnError(f"No device called \"{name}\" is in the private network." + (f" In it: {', '.join(p['name'] for p in s['peers'])}." if s.get("peers") else ""))
        s["peers"].remove(hit[0])
        self._save(s)
        return str(hit[0]["name"])
