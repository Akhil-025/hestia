"""
modules/soteria/net.py

Who is on the home network, and what is open to it. Everything here only looks: it reads this computer's own tables, sends
one harmless packet to each address so that they fill, and tries a few well-known doors on devices in the same network.
"""
from __future__ import annotations

import ipaddress
import logging
import re
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)
#: Doors that shouldn't be open on a home device, and why.
DOORS = {21: "file transfer without encryption (FTP)", 23: "remote control without encryption (Telnet), the way most home devices are taken over", 135: "Windows remote calls", 445: "Windows file sharing", 1433: "a database", 3306: "a database", 3389: "Remote Desktop", 5555: "Android debugging, full control without a password", 5900: "screen sharing (VNC)", 6379: "a database without a password", 7547: "remote management by the internet provider", 8291: "router administration", 9200: "a database", 27017: "a database"}
_BAD = {21, 23, 5555, 6379, 7547, 27017, 9200}


def _run(*args: str, seconds: int = 15) -> str:
    """What a program of the system prints.

    Args:
        *args (str): The program and its arguments.
        seconds (int): How long it may take. Defaults to ``15``.

    Returns:
        str: Its output; empty when it can't run.
    """
    try:
        r = subprocess.run(args, capture_output=True, timeout=seconds, stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return r.stdout.decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError):
        logger.debug("%s couldn't run.", args[0], exc_info=True)
        return ""


def address() -> str:
    """This computer's address in the home network.

    Returns:
        str: The address; empty when there is no network.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))                          # nothing is sent; the system only picks the way
            return str(s.getsockname()[0])
        except OSError:
            return ""


def network(own: str = "") -> Optional[ipaddress.IPv4Network]:
    """The home network this computer is in.

    Say, for example: "who is on my wifi".

    Args:
        own (str): Its address; found out when empty. Defaults to ``''``.

    Returns:
        Optional[ipaddress.IPv4Network]: The network, at most 1,024 addresses; None when there is none that is private.
    """
    import psutil
    own = own or address()
    for rows in psutil.net_if_addrs().values():
        for a in rows:
            if a.family == socket.AF_INET and a.address == own and a.netmask:
                n = ipaddress.ip_network(f"{own}/{a.netmask}", strict=False)
                if isinstance(n, ipaddress.IPv4Network) and n.is_private and not n.is_loopback:
                    return n if n.prefixlen >= 22 else ipaddress.IPv4Network(f"{own}/24", strict=False)
    return None


def parse_neighbours(text: str) -> dict[str, str]:
    """Addresses and hardware addresses from ``arp -a``, ``ip neigh`` or ``/proc/net/arp``.

    Args:
        text (str): The output.

    Returns:
        dict[str, str]: Address to hardware address, in small letters with colons.
    """
    out = {}
    for line in text.splitlines():
        ip, mac = re.search(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b", line), re.search(r"\b([0-9a-f]{1,2}(?:[:-][0-9a-f]{1,2}){5})\b", line, re.I)
        if not ip or not mac or re.search(r"\b(FAILED|INCOMPLETE)\b", line):
            continue
        m = ":".join(p.zfill(2) for p in re.split("[:-]", mac[1].lower()))
        if m not in ("ff:ff:ff:ff:ff:ff", "00:00:00:00:00:00") and not int(m[:2], 16) & 1:                # groups aren't devices
            out[ip[1]] = m
    return out


def neighbours(net: Optional[ipaddress.IPv4Network] = None, sweep: bool = True) -> dict[str, str]:
    """The devices on the home network now.

    Args:
        net (Optional[ipaddress.IPv4Network]): The network; found out when omitted. Optional.
        sweep (bool): Say hello to every address first, so that quiet ones show up. Defaults to ``True``.

    Returns:
        dict[str, str]: Address to hardware address.
    """
    import time
    net = net or network()
    if net is None:
        return {}
    if sweep:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            for n, ip in enumerate(net.hosts()):
                try:
                    s.sendto(b"", (str(ip), 9))
                except OSError:
                    continue
                if n % 64 == 63:
                    time.sleep(0.1)
        time.sleep(2)
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/net/arp", encoding="ascii") as f:
                text = f.read()
        except OSError:
            text = _run("ip", "neigh")
    else:
        text = _run("arp", "-a" if sys.platform == "win32" else "-an")
    return {ip: mac for ip, mac in parse_neighbours(text).items() if ipaddress.ip_address(ip) in net}


def gateway() -> str:
    """The router's address.

    Returns:
        str: The address; empty when it can't be found.
    """
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/net/route", encoding="ascii") as f:
                for line in f.read().splitlines()[1:]:
                    w = line.split()
                    if w[1] == "00000000" and int(w[3], 16) & 2:
                        return socket.inet_ntoa(bytes.fromhex(w[2])[::-1])
        except (OSError, ValueError, IndexError):
            logger.debug("The route table can't be read.", exc_info=True)
        return ""
    if sys.platform == "win32":
        m = re.search(r"^\s*0\.0\.0\.0\s+0\.0\.0\.0\s+(\d+(?:\.\d+){3})\s", _run("route", "print", "-4", "0.0.0.0"), re.M)
    else:
        m = re.search(r"gateway:\s*(\d+(?:\.\d+){3})", _run("route", "-n", "get", "default"))
    return m[1] if m else ""


def parse_wifi(text: str) -> dict:
    """The Wi-Fi from ``netsh wlan show interfaces`` or ``nmcli``.

    Args:
        text (str): The output.

    Returns:
        dict: ``name``, ``lock`` (how it is protected) and ``good``; empty without Wi-Fi.
    """
    if re.search(r"^\s*SSID\s*:", text, re.M):
        name = re.search(r"^\s*SSID\s*:\s*(.*?)\s*$", text, re.M)
        lock = re.search(r"^\s*(?:Authentication|Authentifizierung|Authentification|Autenticación)\s*:\s*(.*?)\s*$", text, re.M)
        lock_ = lock[1] if lock else ""
    else:
        m = re.search(r"^yes:(.*):([^:]*)$", text, re.M)
        if not m:
            return {}
        return {"name": m[1].replace("\\:", ":"), "lock": m[2] or "Open", "good": "WPA3" in m[2] or "WPA2" in m[2]}
    return {"name": name[1] if name else "", "lock": lock_, "good": bool(re.search(r"WPA[23]", lock_))} if lock_ else {"name": name[1] if name else "", "lock": "", "good": None}


def wifi() -> dict:
    """The Wi-Fi this computer is on.

    Returns:
        dict: See ``parse_wifi``.
    """
    if sys.platform == "win32":
        return parse_wifi(_run("netsh", "wlan", "show", "interfaces"))
    return parse_wifi(_run("nmcli", "-t", "-f", "ACTIVE,SSID,SECURITY", "dev", "wifi")) if sys.platform.startswith("linux") else {}


def doors(addresses: Iterable[str], net: Optional[ipaddress.IPv4Network] = None, wait: float = 0.6, which: Optional[Iterable[int]] = None) -> dict[str, list[int]]:
    """Which well-known doors are open on devices in the home network. Nothing is tried once a door opens.

    Args:
        addresses (Iterable[str]): The devices.
        net (Optional[ipaddress.IPv4Network]): The home network; others are refused. Optional.
        wait (float): Seconds for each door. Defaults to ``0.6``.
        which (Optional[Iterable[int]]): The doors; ``DOORS`` when omitted. Optional.

    Returns:
        dict[str, list[int]]: Address to open doors, for the devices that have any.
    """
    net = net or network()
    todo = [(a, p) for a in addresses if net is not None and ipaddress.ip_address(a) in net for p in (which or DOORS)]

    def one(x: tuple[str, int]) -> Optional[tuple[str, int]]:
        """Try one door.

        Args:
            x (tuple[str, int]): Address and port.

        Returns:
            Optional[tuple[str, int]]: The same when it is open.
        """
        try:
            socket.create_connection(x, wait).close()
            return x
        except OSError:
            return None
    out: dict[str, list[int]] = {}
    with ThreadPoolExecutor(64) as pool:
        for hit in pool.map(one, todo):
            if hit:
                out.setdefault(hit[0], []).append(hit[1])
    return out


def upnp(wait: float = 2.0) -> list[str]:
    """Routers that let any program in the house open them to the internet (UPnP).

    Args:
        wait (float): Seconds to listen. Defaults to ``2.0``.

    Returns:
        list[str]: Their addresses.
    """
    ask = "M-SEARCH * HTTP/1.1\r\nHOST: 239.255.255.250:1900\r\nMAN: \"ssdp:discover\"\r\nMX: 1\r\nST: urn:schemas-upnp-org:device:InternetGatewayDevice:1\r\n\r\n"
    out = set()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.settimeout(wait)
        try:
            s.sendto(ask.encode(), ("239.255.255.250", 1900))
            while True:
                data, who = s.recvfrom(2048)
                if b"InternetGatewayDevice" in data:
                    out.add(who[0])
        except OSError:
            pass                                                 # nobody else answers
    return sorted(out)


def listening() -> list[dict]:
    """Programs on this computer that other devices can reach, if the firewall lets them.

    Returns:
        list[dict]: ``port`` and ``program``, one line for each pair.
    """
    import psutil
    out = {}
    try:
        for c in psutil.net_connections("tcp"):
            if c.status == psutil.CONN_LISTEN and not str(c.laddr.ip).startswith("127.") and c.laddr.ip != "::1":
                try:
                    name = psutil.Process(c.pid).name() if c.pid else "the system"
                except psutil.Error:
                    name = "the system"
                out[(c.laddr.port, name)] = {"port": c.laddr.port, "program": name}
    except (psutil.Error, OSError):
        logger.debug("The connections can't be read.", exc_info=True)
    return [out[k] for k in sorted(out)]


def random_address(mac: str) -> bool:
    """Whether a device hides its real hardware address, as phones do.

    Args:
        mac (str): The address.

    Returns:
        bool: True if so.
    """
    return bool(int(mac[:2], 16) & 2)


def worst(open_doors: dict[str, list[int]]) -> list[tuple[str, int]]:
    """The doors that are dangerous wherever they are open.

    Args:
        open_doors (dict[str, list[int]]): From ``doors``.

    Returns:
        list[tuple[str, int]]: Address and door.
    """
    return [(a, p) for a, ps in open_doors.items() for p in ps if p in _BAD]


def outside(get: Any = None) -> str:
    """The address the internet sees, asked from api.ipify.org.

    Args:
        get (Any): Fetches an address; for tests. Optional.

    Returns:
        str: The address.

    Raises:
        OSError: When it can't be found out.
    """
    import urllib.request
    if get is None:
        with urllib.request.urlopen("https://api.ipify.org", timeout=10) as r:   # nosec B310 - a fixed https address
            text = r.read(100).decode("ascii", "replace")
    else:
        text = get("https://api.ipify.org")
    try:
        return str(ipaddress.ip_address(text.strip()))
    except ValueError as exc:
        raise OSError("The answer wasn't an address") from exc
