"""
modules/soteria/dns.py

The filter for the home Wi-Fi. Every device asks for a site's address before it can reach it. When the router sends those
questions here, ads, trackers, telemetry and known malware sites get no address, on every device at once.

* Only devices in private networks get answers, so this can never become an open resolver on the internet.
* Questions go out encrypted (DNS over TLS, or HTTPS when a network blocks that). They never go out in plain text.
* Which sites you visit isn't written down. Kept are the numbers per day and the names that were blocked.
"""
from __future__ import annotations

import ipaddress
import logging
import re
import socket
import ssl
import struct
import threading
import time
import urllib.request
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

_FROM = "https://raw.githubusercontent.com/hagezi/dns-blocklists/main/wildcard/"
#: What is blocked: the group, where the list comes from, and what it holds.
LISTS: dict[str, tuple[str, str, str]] = {
    "ads": ("ads and trackers", _FROM + "pro-onlydomains.txt", "ads, trackers and their relatives"),
    "threats": ("malware and phishing", _FROM + "tif.medium-onlydomains.txt", "malware, phishing and scams"),
    "windows": ("telemetry", _FROM + "native.winoffice-onlydomains.txt", "Windows and Office telemetry"),
    "oneplus": ("telemetry", _FROM + "native.oppo-realme-onlydomains.txt", "OnePlus, Oppo and Realme telemetry"),
    "apple": ("telemetry", _FROM + "native.apple-onlydomains.txt", "Apple telemetry"),
    "samsung": ("telemetry", _FROM + "native.samsung-onlydomains.txt", "Samsung telemetry"),
    "lg": ("telemetry", _FROM + "native.lgwebos-onlydomains.txt", "LG TV telemetry"),
    "amazon": ("telemetry", _FROM + "native.amazon-onlydomains.txt", "Amazon and Fire TV telemetry"),
}
#: Lists for a child's device, or for whoever wants them; fetched only when a family rule uses them.
FAMILY: dict[str, tuple[str, str, str]] = {
    "adult": ("not for children", _FROM + "nsfw-onlydomains.txt", "adult sites"),
    "gambling": ("gambling", _FROM + "gambling.medium-onlydomains.txt", "betting and casinos"),
    "social": ("social networks", _FROM + "social-onlydomains.txt", "social networks"),
    "bypass": ("ways around the filter", _FROM + "doh-vpn-proxy-bypass-onlydomains.txt", "VPNs and proxies that lead around the filter"),
}
#: Search engines have an address that always leaves adult results out.
_SAFE = ((re.compile(r"(?:www\.)?google\.(?:com|co\.in|[a-z]{2}|co\.[a-z]{2}|com\.[a-z]{2})"), "forcesafesearch.google.com"), (re.compile(r"(?:www|m|youtubei)\.(?:youtube|googleapis)\.com|youtube\.com|youtube\.googleapis\.com|www\.youtube-nocookie\.com"), "restrict.youtube.com"),
         (re.compile(r"(?:www\.)?bing\.com"), "strict.bing.com"), (re.compile(r"(?:www\.)?duckduckgo\.com"), "safe.duckduckgo.com"))
#: Works before the first download.
_SMALL = {"ads and trackers": "doubleclick.net googlesyndication.com googleadservices.com google-analytics.com app-measurement.com adnxs.com criteo.com taboola.com outbrain.com scorecardresearch.com ads.linkedin.com ads.twitter.com an.facebook.com adcolony.com applovin.com moatads.com pubmatic.com rubiconproject.com hotjar.com mixpanel.com appsflyer.com adjust.com",
          "telemetry": "vortex.data.microsoft.com v10.events.data.microsoft.com v20.events.data.microsoft.com self.events.data.microsoft.com watson.telemetry.microsoft.com settings-win.data.microsoft.com telemetry.microsoft.com metrics.icloud.com samsungads.com device-metrics-us.amazon.com"}
#: Never blocked, whatever a list says: security updates, and the answer itself.
_NEVER = frozenset("windowsupdate.com update.microsoft.com delivery.mp.microsoft.com wdcp.microsoft.com wdcpalt.microsoft.com smartscreen.microsoft.com dns.quad9.net security.cloudflare-dns.com raw.githubusercontent.com swcdn.apple.com".split())
#: Browsers and iPhones use their own servers unless these don't exist.
_CANARY = frozenset({"use-application-dns.net", "mask.icloud.com", "mask-h2.icloud.com"})
#: How to reach a resolver: protocol, address, port, the name on its certificate.
UPSTREAMS = (("tls", "9.9.9.9", 853, "dns.quad9.net"), ("tls", "149.112.112.112", 853, "dns.quad9.net"), ("tls", "1.1.1.2", 853, "security.cloudflare-dns.com"), ("https", "1.1.1.2", 443, "security.cloudflare-dns.com"))
_NAME = re.compile(r"(?=.{1,253}$)(?:[a-z0-9_](?:[a-z0-9_-]{0,61}[a-z0-9_])?\.)+[a-z0-9-]{2,63}")
_A, _CNAME, _AAAA = 1, 5, 28
_BIG = 40 << 20


class Bad(ValueError):
    """Not a DNS message."""


def read_name(data: bytes, at: int) -> tuple[str, int]:
    """Read a name, following pointers.

    Args:
        data (bytes): The message.
        at (int): Where it starts.

    Returns:
        tuple[str, int]: The name in small letters and where the message goes on.

    Raises:
        Bad: For a broken name.
    """
    parts, end, hops, size = [], -1, 0, 0
    while True:
        if at >= len(data):
            raise Bad("cut off")
        n = data[at]
        if n >= 0xC0:
            if at + 1 >= len(data) or hops > 20:
                raise Bad("bad pointer")
            end = at + 2 if end < 0 else end
            at, hops = (n & 0x3F) << 8 | data[at + 1], hops + 1
        elif n > 63:
            raise Bad("bad label")
        elif n == 0:
            return ".".join(parts).lower(), at + 1 if end < 0 else end
        else:
            size += n + 1
            if size > 255 or at + 1 + n > len(data):
                raise Bad("too long")
            parts.append(data[at + 1:at + 1 + n].decode("latin-1"))
            at += 1 + n


def question(data: bytes) -> tuple[int, str, int, int]:
    """What a message asks.

    Args:
        data (bytes): The message.

    Returns:
        tuple[int, str, int, int]: Its number, the name, the type, and where the question ends.

    Raises:
        Bad: When it isn't one plain question.
    """
    if len(data) < 17:
        raise Bad("too short")
    num, flags, asked = struct.unpack("!HHH", data[:6])
    if flags & 0xF800 or asked != 1:
        raise Bad("not a question")
    name, at = read_name(data, 12)
    if at + 4 > len(data):
        raise Bad("cut off")
    return num, name, struct.unpack("!H", data[at:at + 2])[0], at + 4


def records(data: bytes) -> list[tuple[int, int, int, Any]]:
    """The answers in a message.

    Args:
        data (bytes): The message.

    Returns:
        list[tuple[int, int, int, Any]]: Type, where its lifetime stands, the lifetime, and the address or name for the types that matter here.

    Raises:
        Bad: For a broken message.
    """
    try:
        asked, count = struct.unpack("!HH", data[4:8])
        at, out = 12, []
        for _ in range(asked):
            at = read_name(data, at)[1] + 4
        for _ in range(count):
            at = read_name(data, at)[1]
            kind, _cls, ttl, size = struct.unpack("!HHIH", data[at:at + 10])
            body = data[at + 10:at + 10 + size]
            value: Any = str(ipaddress.ip_address(body)) if kind in (_A, _AAAA) else read_name(data, at + 10)[0] if kind == _CNAME else None
            out.append((kind, at + 4, ttl, value))
            at += 10 + size
        return out
    except (struct.error, ValueError) as exc:
        raise Bad(str(exc)) from exc


def reply(asked: bytes, end: int, address: str = "", code: int = 0, ttl: int = 60) -> bytes:
    """Write an answer.

    Args:
        asked (bytes): The question.
        end (int): Where it ends.
        address (str): The address to give; none when empty. Defaults to ``''``.
        code (int): 0 fine, 2 failed, 3 no such name, 5 refused. Defaults to ``0``.
        ttl (int): How many seconds it may be kept. Defaults to ``60``.

    Returns:
        bytes: The message.
    """
    head = asked[:2] + struct.pack("!HHHHH", 0x8080 | (asked[2] & 1) << 8 | code, 1, 1 if address else 0, 0, 0) + asked[12:end]
    if not address:
        return head
    raw = ipaddress.ip_address(address).packed
    return head + b"\xc0\x0c" + struct.pack("!HHIH", _A if len(raw) == 4 else _AAAA, 1, ttl, len(raw)) + raw


def parse_list(text: str) -> set[str]:
    """The names in a block list: one per line, a hosts file, or the ``||name^`` form.

    Args:
        text (str): The list.

    Returns:
        set[str]: The names.
    """
    out = set()
    for line in text.splitlines():
        s = line.split("#", 1)[0].strip().lower()
        if not s or s[0] in "!@[":
            continue
        if s.startswith("||"):
            s = s[2:].split("^", 1)[0]
        else:
            w = s.split()
            s = w[1] if len(w) > 1 and w[0] in ("0.0.0.0", "127.0.0.1", "::", "::1") else w[0]
        s = s.removeprefix("*.").strip(".")
        if _NAME.fullmatch(s) and s not in ("localhost.localdomain", "0.0.0.0"):
            out.add(s)
    return out


def ask_for(name: str, number: int = 1) -> bytes:
    """A question for the address of a name.

    Args:
        name (str): The name.
        number (int): Its number. Defaults to ``1``.

    Returns:
        bytes: The message.
    """
    return struct.pack(">HHHHHH", number, 0x0100, 1, 0, 0, 0) + b"".join(bytes([len(x)]) + x.encode("ascii") for x in name.split(".")) + b"\0" + struct.pack(">HH", _A, 1)


def ours(address: str) -> bool:
    """Whether an address belongs to a home network, this computer, or a private network such as Tailscale.

    Args:
        address (str): The address to look at.

    Returns:
        bool: True if so.
    """
    try:
        ip = ipaddress.ip_address(str(address).split("%")[0])
    except ValueError:
        return False
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_loopback or ip.is_link_local or (ip in ipaddress.ip_network("100.64.0.0/10") if ip.version == 4 else False) or any(ip.version == n.version and ip in n for n in _PRIVATE)


_PRIVATE = tuple(ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7"))


class Upstream:
    """Asks the resolvers outside, encrypted, and keeps a connection open in every thread."""

    def __init__(self, servers: Iterable[tuple] = UPSTREAMS, context: Optional[ssl.SSLContext] = None, wait: float = 4.0) -> None:
        """Set up.

        Args:
            servers (Iterable[tuple]): Protocol, address, port and certificate name. Defaults to ``UPSTREAMS``.
            context (Optional[ssl.SSLContext]): Certificates to trust; the system's when omitted. Optional.
            wait (float): Seconds for each. Defaults to ``4.0``.
        """
        self.servers, self._ssl, self._wait, self._mine = tuple(tuple(s) for s in servers), context or ssl.create_default_context(), wait, threading.local()
        self._down: dict[tuple, float] = {}

    def __call__(self, asked: bytes) -> bytes:
        """Get an answer from the first server that works.

        Args:
            asked (bytes): The question.

        Returns:
            bytes: The answer.

        Raises:
            OSError: When none answers.
        """
        now, last = time.monotonic(), OSError("no server")
        for s in sorted(self.servers, key=lambda s: self._down.get(s, 0) > now):     # one that just failed comes last
            for fresh in (False, True):
                if not fresh and s not in vars(self._mine).setdefault("open", {}):
                    continue
                try:
                    got = self._ask(s, asked, fresh)
                    if len(got) < 12 or got[:2] != asked[:2] or not got[2] & 0x80:
                        raise OSError("an answer to something else")
                    self._down.pop(s, None)
                    return got
                except (OSError, ValueError) as exc:
                    last = exc if isinstance(exc, OSError) else OSError(str(exc))
                    self._close(s)
            self._down[s] = now + 30
        raise last

    def _close(self, s: tuple) -> None:
        """Forget this thread's connection to a server.

        Args:
            s (tuple): The server.
        """
        c = vars(self._mine).setdefault("open", {}).pop(s, None)
        if c is not None:
            c.close()

    def _ask(self, s: tuple, asked: bytes, fresh: bool) -> bytes:
        """Ask one server.

        Args:
            s (tuple): The server.
            asked (bytes): The question.
            fresh (bool): Open a new connection.

        Returns:
            bytes: Its answer.

        Raises:
            OSError: When it doesn't answer.
        """
        kind, address, port, name = s
        if fresh:
            raw = socket.create_connection((address, int(port)), self._wait)
            try:
                raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._mine.open[s] = self._ssl.wrap_socket(raw, server_hostname=name)
            except OSError:
                raw.close()
                raise
        c = self._mine.open[s]
        if kind == "tls":
            c.sendall(struct.pack("!H", len(asked)) + asked)
            return _exact(c, struct.unpack("!H", _exact(c, 2))[0])
        c.sendall(f"POST /dns-query HTTP/1.1\r\nHost: {name}\r\nContent-Type: application/dns-message\r\nAccept: application/dns-message\r\nContent-Length: {len(asked)}\r\n\r\n".encode() + asked)
        head = b""
        while not head.endswith(b"\r\n\r\n"):
            head += _exact(c, 1)
            if len(head) > 16000:
                raise OSError("a strange answer")
        size = re.search(rb"(?i)\r\ncontent-length: *(\d+)", head)
        if not head.startswith(b"HTTP/1.1 200") or not size or int(size[1]) > 65535:
            raise OSError("a strange answer")
        return _exact(c, int(size[1]))


def _exact(c: Any, n: int) -> bytes:
    """Read exactly so many bytes.

    Args:
        c (Any): The connection.
        n (int): How many.

    Returns:
        bytes: The bytes.

    Raises:
        OSError: When the other side stops early.
    """
    out = b""
    while len(out) < n:
        part = c.recv(n - len(out))
        if not part:
            raise OSError("the connection closed")
        out += part
    return out


class Filter:
    """Decides about every question, answers it, and counts."""

    def __init__(self, folder: Any, ask: Optional[Callable[[bytes], bytes]] = None, who: Callable[[str], str] = lambda ip: ip, clock: Callable[[], float] = time.time) -> None:
        """Set up; nothing listens yet.

        Args:
            folder (Any): Where the lists are kept.
            ask (Optional[Callable[[bytes], bytes]]): Asks the outside; ``Upstream`` when omitted. Optional.
            who (Callable[[str], str]): A lasting name for an address, such as the device's hardware address.
            clock (Callable[[], float]): The time; for tests. Defaults to ``time.time``.
        """
        self.folder, self._ask, self._who, self._clock = Path(folder), ask or Upstream(), who, clock
        self.groups: dict[str, set[str]] = {k: set(v.split()) for k, v in _SMALL.items()}
        self.allow: set[str] = set()
        self.block: set[str] = set()
        self.free: set[str] = set()                              # devices the filter leaves alone
        self.cut: set[str] = set()                               # devices that get no addresses at all
        self.family: dict[str, dict] = {}                        # device ("*" for all) to what it may not do
        self.special: dict[str, set[str]] = {}
        self.paused = 0.0
        self.local: dict[str, str] = {}                          # names in your home, such as hestia.lan
        self.count: Counter = Counter()
        self.names: Counter = Counter()
        self.by: dict[str, Counter] = {}
        self.last: dict[str, float] = {}
        self._kept: OrderedDict[tuple, tuple[float, float, bytes]] = OrderedDict()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._socks: list[socket.socket] = []
        self.where: list[tuple[str, int]] = []

    # -- the lists -------------------------------------------------------------------------------------------------
    def load(self, which: Iterable[str]) -> int:
        """Read the lists that were downloaded before.

        Args:
            which (Iterable[str]): Their short names.

        Returns:
            int: How many names are blocked now.
        """
        groups = {k: set(v.split()) for k, v in _SMALL.items()}
        for w in which:
            f = self.folder / f"{w}.txt"
            if w in LISTS and f.is_file():
                groups.setdefault(LISTS[w][0], set()).update(f.read_text(encoding="utf-8").split())
        self.groups = groups
        self._forget()
        return self.size()

    def size(self) -> int:
        """How many names are blocked.

        Returns:
            int: The number.
        """
        return sum(map(len, self.groups.values()))

    def refresh(self, which: Iterable[str], get: Optional[Callable[[str], bytes]] = None) -> dict[str, str]:
        """Download the lists. One that comes back empty or much shorter is not used.

        Args:
            which (Iterable[str]): Their short names.
            get (Optional[Callable[[str], bytes]]): Fetches an address; for tests. Optional.

        Returns:
            dict[str, str]: What went wrong, by list; empty when all is well.
        """
        self.folder.mkdir(parents=True, exist_ok=True)
        which, bad = list(which), {}
        for w in which:
            if w not in LISTS and w not in FAMILY:
                bad[w] = "unknown list"
                continue
            try:
                raw = (get or _download)((LISTS.get(w) or FAMILY[w])[1])
                names = parse_list(raw.decode("utf-8", "replace"))
                f = self.folder / f"{w}.txt"
                had = len(f.read_text(encoding="utf-8").split()) if f.is_file() else 0
                if len(names) < max(5, had // 2):
                    raise OSError(f"it holds only {len(names)} names")
                part = f.with_suffix(".part")
                part.write_text("\n".join(sorted(names)), encoding="utf-8")
                part.replace(f)
            except (OSError, ValueError) as exc:
                bad[w] = str(exc) or type(exc).__name__
        if mine := [w for w in which if w in LISTS]:
            self.load(mine)
        self.load_family()
        return bad

    def load_family(self) -> list[str]:
        """Read the lists that the family rules need.

        Returns:
            list[str]: Those that aren't there yet.
        """
        need = sorted({k for r in self.family.values() for k in FAMILY if r.get(k)})
        got = {}
        for w in need:
            f = self.folder / f"{w}.txt"
            if f.is_file():
                got[w] = set(f.read_text(encoding="utf-8").split())
        self.special = got
        self._forget()
        return [w for w in need if w not in got]

    def _rules_for(self, device: str) -> dict:
        """The family rules of a device.

        Args:
            device (str): Its lasting name.

        Returns:
            dict: They; empty when it has none.
        """
        return self.family.get(device) or self.family.get("*") or {}

    def bedtime(self, device: str) -> bool:
        """Whether it is time to sleep for a device.

        Args:
            device (str): Its lasting name.

        Returns:
            bool: True if so.
        """
        r = self._rules_for(device)
        a, b = str(r.get("from") or ""), str(r.get("to") or "")
        if not a or not b or a == b:
            return False
        now = time.strftime("%H:%M", time.localtime(self._clock()))
        return a <= now < b if a < b else now >= a or now < b

    def _safe_for(self, name: str, device: str) -> str:
        """The strict address of a search engine, for a device that shall get it.

        Args:
            name (str): The name that was asked for.
            device (str): Who asks.

        Returns:
            str: The name to ask for instead; "" when nothing changes.
        """
        return next((to for rx, to in _SAFE if rx.fullmatch(name)), "") if self._rules_for(device).get("safe") else ""

    def _forget(self) -> None:
        """Drop the kept answers, after a rule changed."""
        with self._lock:
            self._kept.clear()

    # -- the rules -------------------------------------------------------------------------------------------------
    @staticmethod
    def _in(name: str, names: Iterable[str]) -> str:
        """The entry that covers a name: itself or a parent.

        Args:
            name (str): The name.
            names (Iterable[str]): A set of names.

        Returns:
            str: The entry; empty when there is none.
        """
        while name:
            if name in names:
                return name
            name = name.partition(".")[2]
        return ""

    def verdict(self, name: str, device: str = "") -> tuple[str, str]:
        """Why a name would be blocked for a device.

        Args:
            name (str): The name.
            device (str): The device's lasting name. Defaults to ``''``.

        Returns:
            tuple[str, str]: The group and the entry that covers it; both empty when it is let through.
        """
        if device in self.cut:
            return "cut off", device
        hit = self._in(name, self.block)
        ok = self._in(name, self.allow)
        if hit and len(hit) >= len(ok):                          # the more exact of your own rules counts
            return "your own list", hit
        if ok:
            return "", ""
        if self.bedtime(device):
            return "bedtime", device
        rules = self._rules_for(device)
        for w, names in self.special.items():
            if rules.get(w) and (hit := self._in(name, names)):
                return FAMILY[w][0], hit
        if device in self.free or self._clock() < self.paused or self._in(name, _NEVER):
            return "", ""
        for group, names in self.groups.items():
            hit = self._in(name, names)
            if hit:
                return group, hit
        return "", ""

    def rule(self, what: str, name: str) -> str:
        """Add one of your own rules.

        Args:
            what (str): ``allow``, ``block`` or ``forget``.
            name (str): A site, also as an address with ``https://``.

        Returns:
            str: The site as it was understood.

        Raises:
            ValueError: When it isn't a site.
        """
        s = re.sub(r"^\w+://", "", str(name).strip().lower()).split("/")[0].split(":")[0].strip(".").removeprefix("www.")
        if not _NAME.fullmatch(s):
            raise ValueError(f"\"{name}\" isn't a site such as example.com")
        self.allow.discard(s)
        self.block.discard(s)
        if what in ("allow", "block"):
            (self.allow if what == "allow" else self.block).add(s)
        self._forget()
        return s

    # -- answering -------------------------------------------------------------------------------------------------
    def answer(self, asked: bytes, client: str = "127.0.0.1", wait: bool = True) -> Optional[bytes]:
        """Answer one question.

        Args:
            asked (bytes): The message.
            client (str): Who asks. Defaults to this computer.
            wait (bool): Whether the outside may be asked. Defaults to ``True``.

        Returns:
            Optional[bytes]: The answer; empty bytes when there is none to give, None when only the outside knows.
        """
        if not ours(client):
            return b""                                           # not from here: silence, so nobody can use this for an attack
        try:
            num, name, kind, end = question(asked)
        except Bad:
            return b""
        device = self._who(client)
        group, _entry = self.verdict(name, device)
        if group:
            self._note(device, group, name)
            return reply(asked, end, "0.0.0.0" if kind == _A else "::" if kind == _AAAA else "")
        if name in _CANARY and device not in self.free:
            self._note(device)
            return reply(asked, end, code=3)
        if name in self.local:
            self._note(device)
            return reply(asked, end, self.local[name] if kind == _A else "")
        if "." not in name or name.endswith((".lan", ".local", ".home.arpa", ".internal")) or (name.endswith(".in-addr.arpa") and _own_reverse(name)):
            self._note(device)
            return reply(asked, end, code=3)                     # names in your home are nobody else's business
        strict = self._safe_for(name, device)
        if strict and kind != _A:
            self._note(device)
            return reply(asked, end)
        if strict:
            if not wait:
                return None
            self._note(device)
            try:
                to = next((v for k, _, _, v in records(self._ask(ask_for(strict, num or 1))) if k == _A), "")
            except (Bad, OSError):
                to = ""
            return reply(asked, end, to, code=0 if to else 2)
        key, now = (asked[12:end].lower(), asked[2] & 1, device in self.free, bool(self.family)), self._clock()
        with self._lock:
            hit = self._kept.get(key)
        if hit and hit[1] > now:
            self._note(device)
            return asked[:2] + _aged(hit[2], int(now - hit[0]))
        if not wait:
            return None
        self._note(device)
        try:
            got = self._ask(asked)
            rows = records(got)
        except Bad:
            return reply(asked, end, code=2)
        except OSError as exc:
            logger.debug("The resolvers can't be reached: %s", exc)
            if hit and now - hit[1] < 86400:                     # better yesterday's address than none
                return asked[:2] + _aged(hit[2], 10 ** 9)
            return reply(asked, end, code=2)
        for k, _, _, value in rows:
            if device in self.free or now < self.paused or self._in(name, self.allow):
                break
            if k == _CNAME:                                      # a tracker hiding behind the site's own name
                group, _entry = self.verdict(value, device)
                if group:
                    self._note(device, group, name, again=True)
                    return reply(asked, end, "0.0.0.0" if kind == _A else "::" if kind == _AAAA else "")
            elif k in (_A, _AAAA) and _inside(value):            # a site outside that points into your home is up to no good
                self._note(device, "attacks on your home", name, again=True)
                return reply(asked, end, code=3)
        if got[3] & 15 in (0, 3) and not got[2] & 2:
            life = min([r[2] for r in rows] or [60])
            with self._lock:
                self._kept[key] = (now, now + max(30, min(life, 3600)), got[2:])
                while len(self._kept) > 20000:
                    self._kept.popitem(last=False)
        return got

    def _note(self, device: str, group: str = "", name: str = "", again: bool = False) -> None:
        """Count a question.

        Args:
            device (str): Who asked.
            group (str): Why it was blocked; empty when it wasn't. Defaults to ``''``.
            name (str): What was blocked. Defaults to ``''``.
            again (bool): The question itself was counted already. Defaults to ``False``.
        """
        with self._lock:
            if not again:
                self.count["asked"] += 1
                self.by.setdefault(device, Counter())["asked"] += 1
                self.last[device] = self._clock()
            if group:
                self.count["blocked"] += 1
                self.count[group] += 1
                self.by.setdefault(device, Counter())["blocked"] += 1
                if group not in ("cut off", "bedtime", *(v[0] for v in FAMILY.values())):     # which sites a child tried is nobody's list
                    self.names[name] += 1
                    if len(self.names) > 5000:
                        self.names = Counter(dict(self.names.most_common(2000)))

    def take(self) -> dict:
        """The numbers since the last time, and start again from zero.

        Returns:
            dict: ``count``, ``names`` and ``by``.
        """
        with self._lock:
            out = {"count": dict(self.count), "names": dict(self.names.most_common(200)), "by": {k: dict(v) for k, v in self.by.items()}}
            self.count, self.names, self.by = Counter(), Counter(), {}
        return out

    # -- listening -------------------------------------------------------------------------------------------------
    def start(self, addresses: Iterable[str], port: int = 53) -> list[tuple[str, int]]:
        """Listen for questions.

        Args:
            addresses (Iterable[str]): This computer's addresses in your networks.
            port (int): The port; 0 picks one, for tests. Defaults to ``53``.

        Returns:
            list[tuple[str, int]]: Where it listens.

        Raises:
            OSError: When it can't listen anywhere.
        """
        self.stop()
        self._stop = stop = threading.Event()
        pool, room, why = ThreadPoolExecutor(32, thread_name_prefix="dns"), threading.BoundedSemaphore(400), None
        for a in dict.fromkeys(addresses):
            # A port picked for UDP may be reserved for others on TCP (Windows does this), so another is picked.
            for _ in range(20 if port == 0 else 1):
                u, t = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):       # Windows: no other program may slip in on the same port
                        for s in (u, t):
                            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                    else:
                        t.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    u.bind((a, port))
                    t.bind((a, u.getsockname()[1]))
                    t.listen(64)
                    break
                except OSError as exc:
                    why = exc
                    u.close()
                    t.close()
            else:
                continue
            self._socks += [u, t]
            self.where.append((a, u.getsockname()[1]))
            threading.Thread(target=self._udp, args=(u, pool, room, stop), daemon=True, name="soteria-dns").start()
            threading.Thread(target=self._tcp, args=(t, pool, room, stop), daemon=True, name="soteria-dns-tcp").start()
        if not self.where:
            pool.shutdown(wait=False)
            raise why or OSError("no address to listen on")
        return self.where

    def stop(self) -> None:
        """Stop listening."""
        self._stop.set()
        for s in self._socks:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            s.close()
        self._socks, self.where = [], []

    def _udp(self, sock: socket.socket, pool: ThreadPoolExecutor, room: threading.BoundedSemaphore, stop: threading.Event) -> None:
        """Take questions until told to stop. What is known here is answered at once; the rest goes to helpers.

        Args:
            sock (socket.socket): Where they arrive.
            pool (ThreadPoolExecutor): The helpers.
            room (threading.BoundedSemaphore): How many may wait.
            stop (threading.Event): Ends it.
        """
        def later(asked: bytes, who: tuple) -> None:
            """Ask the outside and answer.

            Args:
                asked (bytes): The question.
                who (tuple): Who asked.
            """
            try:
                self._send(sock, asked, self.answer(asked, who[0]), who)
            except Exception:
                logger.debug("A question went unanswered.", exc_info=True)
            finally:
                room.release()
        while not stop.is_set():
            try:
                asked, who = sock.recvfrom(4096)
            except ConnectionResetError:                         # Windows says so when an asker has gone away; the rest go on
                continue
            except OSError:
                if stop.is_set():
                    return
                time.sleep(0.05)
                continue
            try:
                got = self.answer(asked, who[0], wait=False)
                if got is None:
                    if room.acquire(blocking=False):
                        pool.submit(later, asked, who)
                else:
                    self._send(sock, asked, got, who)
            except Exception:
                logger.debug("A question went unanswered.", exc_info=True)

    @staticmethod
    def _send(sock: socket.socket, asked: bytes, got: Optional[bytes], who: tuple) -> None:
        """Send an answer; one too long for this way tells the asker to come back with TCP.

        Args:
            sock (socket.socket): The socket.
            asked (bytes): The question.
            got (Optional[bytes]): The answer.
            who (tuple): Who asked.
        """
        if not got:
            return
        most = 1232 if asked[10:12] != b"\0\0" else 512
        if len(got) > most:
            end = question(asked)[3]
            got = got[:2] + bytes([got[2] | 2]) + got[3:6] + b"\0" * 6 + asked[12:end]
        try:
            sock.sendto(got, who)
        except OSError:
            logger.debug("An answer couldn't be sent.")

    def _tcp(self, sock: socket.socket, pool: ThreadPoolExecutor, room: threading.BoundedSemaphore, stop: threading.Event) -> None:
        """The same for long answers.

        Args:
            sock (socket.socket): Where they connect.
            pool (ThreadPoolExecutor): The helpers.
            room (threading.BoundedSemaphore): How many may wait.
            stop (threading.Event): Ends it.
        """
        def talk(c: socket.socket, who: tuple) -> None:
            """Answer one connection.

            Args:
                c (socket.socket): The connection.
                who (tuple): Who it is.
            """
            try:
                with c:
                    c.settimeout(5)
                    for _ in range(50):
                        asked = _exact(c, struct.unpack("!H", _exact(c, 2))[0])
                        got = self.answer(asked, who[0])
                        if not got:
                            return
                        c.sendall(struct.pack("!H", len(got)) + got)
            except OSError:
                pass                                             # it hung up
            finally:
                room.release()
        while not stop.is_set():
            try:
                c, who = sock.accept()
            except OSError:
                if stop.is_set():
                    return
                time.sleep(0.05)
                continue
            if ours(who[0]) and room.acquire(blocking=False):
                pool.submit(talk, c, who)
            else:
                c.close()


def _inside(address: str) -> bool:
    """Whether an address points into a home network or this computer. 0.0.0.0 and Tailscale's own range don't count.

    Args:
        address (str): The address to look at.

    Returns:
        bool: True if so.
    """
    ip = ipaddress.ip_address(address)
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_loopback or ip.is_link_local or any(ip.version == n.version and ip in n for n in _PRIVATE)


def _own_reverse(name: str) -> bool:
    """Whether a reverse name asks about an address in your home.

    Args:
        name (str): Such as ``5.1.168.192.in-addr.arpa``.

    Returns:
        bool: True if so.
    """
    p = name.removesuffix(".in-addr.arpa").split(".")
    return ours(".".join(reversed(p))) if len(p) == 4 else False


def _aged(rest: bytes, seconds: int) -> bytes:
    """A kept answer with its lifetimes shortened by the time that passed.

    Args:
        rest (bytes): The answer without its number.
        seconds (int): How long ago it came.

    Returns:
        bytes: The answer.
    """
    data = bytearray(b"\0\0" + rest)
    for _, at, ttl, _ in records(bytes(data)):
        data[at:at + 4] = struct.pack("!I", max(5, ttl - seconds))
    return bytes(data[2:])


def _download(url: str) -> bytes:
    """Fetch a list.

    Args:
        url (str): Its address.

    Returns:
        bytes: The list.

    Raises:
        OSError: When it can't be fetched or is far too long.
    """
    if not url.startswith("https://"):
        raise OSError("only https addresses")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Hestia"}), timeout=60) as r:   # nosec B310 - https only, checked above
        raw = r.read(_BIG + 1)
    if len(raw) > _BIG:
        raise OSError("it is far too long")
    return raw
