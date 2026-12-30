"""
modules/soteria/engine.py

Soteria keeps your devices, your network and your privacy safe.

The rules it never breaks:

* Looking changes nothing. Every change is shown first and made only after your yes, and it is written down so that it can
  be undone. What needs administrator rights is asked once more by the system itself.
* On another computer it can only name a check from the fixed list in ``core/shield.py``. The person at that computer has
  to allow it once (``allow security``) and is asked again before each change.
* A request from Telegram or another device can look, but not change this computer, the filter's switch or the private network.
* It protects; it has no way to attack. It only looks at devices in your own network.
"""
from __future__ import annotations

from core.answers import OK, UNAVAILABLE, UNKNOWN, answer, inside_data
import logging
import threading
import time
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Callable, Optional

from core import shield
from core.book import Book, book
from core.request_origin import is_guest, remote_origin
from modules.base import BaseModule
from modules.soteria import dns, guide, malware, net
from modules.soteria.fortress import Fortress
from modules.soteria.vpn import HUB, Vpn, VpnError

logger = logging.getLogger(__name__)
HERE, HOME = "here", "home"                                       # this computer, and the home network
_LEVEL = {"standard": False, "maximum": True}
#: Lets the devices in your home ask the filter. Windows asks for permission.
_OPEN_53 = r"""
$ErrorActionPreference = 'Stop'; $Out = @{ error = '' }
try {
  Get-NetFirewallRule -Group 'Hestia Soteria filter' -ErrorAction SilentlyContinue | Remove-NetFirewallRule
  if (@DO@) { foreach ($x in 'UDP', 'TCP') { New-NetFirewallRule -DisplayName "Hestia filter $x" -Group 'Hestia Soteria filter' -Direction Inbound -Protocol $x -LocalPort 53 -RemoteAddress '10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', '100.64.0.0/10' -Action Allow | Out-Null } }
} catch { $Out.error = "$($_.Exception.Message)" }
$J = ConvertTo-Json -InputObject $Out -Compress
"""


class SoteriaEngine(Fortress, BaseModule):
    """The security module."""
    SKILLS = "modules.soteria.skills"

    name = "soteria"
    QUERIES = {"destination_review": "query_destination_review"}
    _INTENTS: frozenset = frozenset()

    def __init__(self, config: Optional[dict] = None, store: Optional[Book] = None, own: Optional[shield.Shield] = None, filter: Optional[dns.Filter] = None, vpn: Optional[Vpn] = None, clock: Callable[[], float] = time.time) -> None:
        """Create the module. Nothing listens and nothing is checked yet.

        Args:
            config (Optional[dict]): The ``soteria`` settings. Optional.
            store (Optional[Book]): Its records; ``data/soteria/book.db`` when omitted. Optional.
            own (Optional[shield.Shield]): The checks of this computer; for tests. Optional.
            filter (Optional[dns.Filter]): The filter; for tests. Optional.
            vpn (Optional[Vpn]): The private network; for tests. Optional.
            clock (Callable[[], float]): The time; for tests. Defaults to ``time.time``.
        """
        self.config = dict(config or {})
        folder = Path(str(self.config.get("data_dir") or "data/soteria"))
        self.store = store or book("soteria")
        self.shield = own or shield.Shield(folder)
        v = self.config.get("vpn") or {}
        self.vpn = vpn or Vpn(folder / "vpn", int(v.get("port") or 51820))
        self.filter = filter or dns.Filter(folder / "lists", self._upstream(), self.lasting)
        self.quarantine = malware.Quarantine(folder / "quarantine")
        self.devices: Any = None                                  # the device hub, set by main
        self.shown: dict = {}                                     # a new device's key for the private network, for ten minutes
        self._clock, self._stop, self._thread = clock, threading.Event(), None
        self._macs: dict[str, str] = {}
        self._did: dict[str, float] = {}
        self._busy = threading.Lock()
        self._loaded = False
        self._build(folder)

    def _upstream(self) -> dns.Upstream:
        """The resolvers from the config, or the built-in ones.

        Returns:
            dns.Upstream: What asks them.
        """
        own = [s for s in (self.config.get("filter") or {}).get("servers") or [] if isinstance(s, dict) and s.get("address") and s.get("name")]
        return dns.Upstream([("https" if s.get("kind") == "https" else "tls", str(s["address"]), int(s.get("port") or (443 if s.get("kind") == "https" else 853)), str(s["name"])) for s in own] or dns.UPSTREAMS)

    def can_handle(self, intent: str) -> bool:
        """Whether this module has an intent besides its skills.

        Args:
            intent (str): What the request is about, such as ``chronos_set_reminder``.

        Returns:
            bool: Always False; the skills are in ``skills.py``.
        """
        return False

    def query_destination_review(self, params: dict) -> dict:
        """Whether something of a given kind needs a look before it goes somewhere.

        Args:
            params (dict): What to ask about.

        Returns:
            dict: A state, the time and the values.
        """
        destination = str(params.get("destination") or "").lower()
        kind = str(params.get("data_class") or "").lower()
        if not destination or kind not in ("public", "private", "health", "financial", "secret"):
            return answer(UNKNOWN, "Give a destination and a data class", verdict="review")
        if kind == "secret" and destination != "local":
            return answer(verdict="do_not_send", warning="Secrets stay on this computer")
        if destination == "local" or kind == "public":
            return answer(verdict="no_concern", warning="")
        return answer(verdict="review", warning=f"Check who can see {destination} before {kind} information goes there")

    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Answer something that isn't a skill.

        Args:
            intent (str): What the request is about, such as ``chronos_set_reminder``.
            entities (dict): The request.
            context (dict): The conversation.

        Returns:
            dict: A reply that says what it can do.
        """
        return {"response": "Ask me to check a device, block ads on your Wi-Fi, see who is on it, or set up your VPN.", "data": {}, "confidence": 0.3}

    # -- small things ----------------------------------------------------------------------------------------------
    def setting(self, name: str, default: Any = None) -> Any:
        """Something that was switched.

        Say, for example: "set up a safe box" or "watch my network".

        Args:
            name (str): Its name.
            default (Any): When it was never set. Optional.

        Returns:
            Any: Its value.
        """
        r = self.store.one("setting", name)
        return default if r is None else r.get("value", default)

    def set(self, name: str, value: Any) -> None:
        """Remember something that was switched.

        Args:
            name (str): Its name.
            value (Any): Its value.
        """
        self.store.put("setting", name, value=value)

    def alert(self, text: str, urgency: str = "normal", kind: str = "security") -> None:
        """Tell you something without being asked.

        Args:
            text (str): The words.
            urgency (str): ``normal`` or ``urgent``. Defaults to ``'normal'``.
            kind (str): What it is about. Defaults to ``'security'``.
        """
        self.events.publish("alert.raised", {"text": text, "urgency": urgency, "kind": kind})

    def may_change(self) -> None:
        """Refuse a change that comes from elsewhere.

        Raises:
            ValueError: When the request doesn't come from this computer.
        """
        if is_guest():
            raise ValueError("Only the owner can change security settings")
        if remote_origin() and not self.config.get("allow_remote_changes"):
            raise ValueError("I only change this at the computer I run on, so that a lost phone can't switch your protection off. Ask me there, or mark this device as trusted on the Devices page")

    # -- devices and their state -----------------------------------------------------------------------------------
    def everyone(self) -> list[dict]:
        """This computer, the home network and every connected device.

        Returns:
            list[dict]: ``id``, ``name``, ``kind``, ``platform``, ``remote`` (the companion can check it) and ``online``.
        """
        import platform
        now = time.time()
        out = [{"id": HERE, "name": "This computer", "kind": "computer", "platform": platform.system(), "remote": False, "online": True},
               {"id": HOME, "name": "Home network", "kind": "router", "platform": "", "remote": False, "online": True}]
        for d in self.devices.devices() if self.devices is not None else []:
            out.append({"id": d.id, "name": d.name, "kind": d.kind, "platform": f"{d.platform} {d.info.get('os', '')} {d.info.get('model', '')}".strip(), "remote": d.companion and "security" in (d.info.get("actions") or []), "online": d.online(now)})
        return out

    def one(self, id: str) -> dict:
        """A device by its id.

        Args:
            id (str): The number of the finding.

        Returns:
            dict: See ``everyone``.

        Raises:
            ValueError: When there is none.
        """
        for d in self.everyone():
            if d["id"] == id:
                return d
        raise ValueError("There is no such device")

    def look(self, id: str, admin: bool = False) -> dict:
        """Check a device now.

        Args:
            id (str): The device.
            admin (bool): On this computer, ask Windows for administrator rights to see everything. Defaults to ``False``.

        Returns:
            dict: See ``report``.

        Raises:
            ValueError: When it doesn't answer.
        """
        d = self.one(id)
        if id == HERE:
            try:
                self._keep(id, self.shield.audit(admin))
            except shield.ShieldError as exc:
                raise ValueError(str(exc)) from exc
        elif id == HOME:
            self._keep(id, {"system": "router", "checks": self._home()})
        elif d["remote"]:
            got = self._errand(d, {"do": "look"}, 90)
            rows = got.get("checks")
            if not isinstance(rows, list):
                raise ValueError(f"{d['name']} gave no answer I understand. Update the companion there")
            self._keep(id, {"system": str(got.get("system") or "android"), "checks": [r for r in rows[:200] if isinstance(r, dict) and r.get("id")]})
        return self.report(id)

    def _keep(self, id: str, seen: dict) -> None:
        """Remember what a check found.

        Args:
            id (str): The device.
            seen (dict): ``system`` and ``checks``.
        """
        self.store.put("audit", id, system=seen["system"], at=self._clock(), checks=[{"id": str(c["id"])[:60], "state": c.get("state") if c.get("state") in ("ok", "open", "unknown", "skip") else "unknown", "value": c.get("value") if isinstance(c.get("value"), (int, float, bool)) else str(c.get("value") if c.get("value") is not None else "")[:300]} for c in seen["checks"]])

    def _errand(self, d: dict, args: dict, wait: float) -> dict:
        """Ask another computer's companion.

        Args:
            d (dict): The device.
            args (dict): What to do.
            wait (float): Seconds to wait.

        Returns:
            dict: Its answer.

        Raises:
            ValueError: When it refuses or doesn't answer.
        """
        r = self.devices.ask(self.devices.get(d["id"]), "security", args, wait=wait, keep=wait)
        if r["state"] == "waiting":
            raise ValueError(f"{d['name']} doesn't answer. Is it switched on and is the companion running?")
        if r["state"] == "failed":
            raise ValueError(f"{d['name']} says: {r['result'].get('text') or 'that did not work'}")
        return r["result"]

    def _home(self) -> list[dict]:
        """What can be measured about the home network.

        Returns:
            list[dict]: ``id``, ``state`` and ``value``.
        """
        w, out = net.wifi(), []
        if w.get("good") is not None and w:
            out.append({"id": "wifi", "state": "ok" if w["good"] else "open", "value": f"{w['name']}: {w['lock']}"})
        n = net.network()
        if n is not None:
            routers = net.upnp()
            out.append({"id": "upnp", "state": "open" if routers else "ok", "value": ", ".join(routers)})
            here = net.neighbours(n)
            self._macs.update(here)
            bad = net.worst(net.doors(here, n))
            out.append({"id": "doors", "state": "open" if bad else "ok", "value": "; ".join(f"{self.called(here.get(a, a), a)}: {net.DOORS[p]}" for a, p in bad)})
        around = self.around_filter()
        out.append({"id": "filter", "state": "ok" if self.filter.where and not around else "open", "value": "" if not self.filter.where else (f"Not using it: {', '.join(around)}" if around else "")})
        return out

    def report(self, id: str) -> dict:
        """What is known about a device: the last check, the guide and what you ticked off.

        Args:
            id (str): The device.

        Returns:
            dict: ``id``, ``name``, ``kind``, ``system``, ``at`` (0 when never checked), ``score`` (None when nothing is known), ``rows`` and ``can`` (Soteria can make changes there).
        """
        d = self.one(id)
        seen = self.store.one("audit", id) or {}
        have = {c["id"]: c for c in seen.get("checks") or []}
        system = str(seen.get("system") or "")
        if id == HERE:
            system = self.shield.system
        texts = shield.describe(system)
        by_hand = not texts
        if by_hand:
            system, pts = guide.points(d["kind"], d["platform"])
            texts = {p["id"]: p for p in pts}
        ticks = {t["name"]: t for t in self.store.all("tick") if t["name"].startswith(id + "/")}
        rows = []
        for cid, t in texts.items():
            c, tick = have.get(cid), ticks.get(f"{id}/{cid}")
            state, value = (c["state"], c.get("value")) if c else ("ask" if by_hand or not have else "unknown", "")
            ticked = bool(tick) and (c is None or state in ("unknown", "ask") or (state == "open" and not t["auto"] and str(tick.get("value")) == str(value)))
            rows.append({**{k: t[k] for k in ("title", "area", "why", "how", "note", "weight", "strict", "auto", "admin", "restart")}, "id": cid, "state": "ok" if ticked else state, "value": value, "ticked": ticked})
        known = [r for r in rows if r["state"] in ("ok", "open", "ask") and (not r["strict"] or r["state"] == "ok")]
        total = sum(r["weight"] for r in known)
        known_any = any(r["state"] in ("ok", "open") for r in rows)
        return {"id": id, "name": d["name"], "kind": d["kind"], "system": system, "online": d["online"], "at": float(seen.get("at") or 0), "score": round(100 * sum(r["weight"] for r in known if r["state"] == "ok") / total) if total and known_any else None, "rows": rows, "can": id == HERE or d["remote"]}

    def tick(self, id: str, check: str, done: bool = True) -> dict:
        """Note that you did something by hand, or that you know what was found and it is fine.

        Args:
            id (str): The device.
            check (str): The point.
            done (bool): False takes it back. Defaults to ``True``.

        Returns:
            dict: The point.

        Raises:
            ValueError: When there is no such point, or it is one Soteria measures and changes itself.
        """
        row = next((r for r in self.report(id)["rows"] if r["id"] == check), None)
        if row is None:
            raise ValueError("There is no such point")
        if done and row["auto"] and row["state"] == "open":
            raise ValueError(f"I can see for myself that this isn't so yet: {row['title']}")
        old = self.store.one("tick", f"{id}/{check}")
        if done:
            self.store.put("tick", f"{id}/{check}", value=str(row["value"]))
        elif old:
            self.store.drop(old["id"])
        return row

    # -- changes ---------------------------------------------------------------------------------------------------
    def plan(self, id: str, level: str = "standard", only: Optional[list[str]] = None, leave: Optional[list[str]] = None) -> list[dict]:
        """The changes that would make a device safer. Nothing is changed.

        Args:
            id (str): The device.
            level (str): ``standard`` or ``maximum``. Defaults to ``'standard'``.
            only (Optional[list[str]]): Just these checks. Optional.
            leave (Optional[list[str]]): Not these. Optional.

        Returns:
            list[dict]: Rows of ``report``.
        """
        rows = [r for r in self.report(id)["rows"] if r["state"] == "open" and r["auto"] and r["id"] not in (leave or [])]
        return [r for r in rows if r["id"] in only] if only else [r for r in rows if _LEVEL[level] or not r["strict"]]

    def change(self, id: str, ids: list[str]) -> list[dict]:
        """Make changes that you said yes to.

        Args:
            id (str): The device.
            ids (list[str]): The checks to put right.

        Returns:
            list[dict]: For each: ``id``, ``title``, ``done``, ``ok``, ``number`` and ``error``.

        Raises:
            ValueError: When it can't be done there.
        """
        d = self.one(id)
        titles = {r["id"]: r["title"] for r in self.report(id)["rows"]}
        ids = [i for i in ids if i in titles]
        if not ids:
            raise ValueError("There is nothing to change")
        with self._busy:
            try:
                rows = self.shield.apply(ids) if id == HERE else self._errand(d, {"do": "fix", "ids": ids}, 900).get("changes") or []
            except shield.ShieldError as exc:
                raise ValueError(str(exc)) from exc
        rows = [{**r, "title": titles.get(r.get("id"), str(r.get("id")))} for r in rows if isinstance(r, dict)]
        for r in rows:
            if r.get("number"):
                self.store.add("change", id, check=r["id"], title=r["title"], number=int(r["number"]), at=self._clock(), undone=False)
        try:
            self.look(id)
        except ValueError:
            logger.debug("The check after the change failed.", exc_info=True)
        return rows

    def changes(self, id: str = "") -> list[dict]:
        """What was changed and not undone, newest first.

        Say, for example: "show security changes".

        Args:
            id (str): One device; all when empty. Defaults to ``''``.

        Returns:
            list[dict]: ``id`` (the change's number for you), ``name`` (the device), ``check``, ``title``, ``number`` (on that device) and ``at``.
        """
        return sorted((c for c in self.store.all("change") if not c.get("undone") and (not id or c["name"] == id)), key=lambda c: -c["id"])

    def undo(self, numbers: list[int]) -> list[dict]:
        """Put changes back.

        Args:
            numbers (list[int]): The numbers from ``changes``.

        Returns:
            list[dict]: For each: ``title``, ``done`` and ``error``.

        Raises:
            ValueError: When there is no such change.
        """
        want = [c for c in self.changes() if c["id"] in numbers]
        if not want:
            raise ValueError("There is no such change to undo")
        out = []
        for dev in dict.fromkeys(c["name"] for c in want):
            mine = [c for c in want if c["name"] == dev]
            nums = [c["number"] for c in mine]
            with self._busy:
                try:
                    rows = self.shield.undo(nums) if dev == HERE else self._errand(self.one(dev), {"do": "undo", "numbers": nums}, 900).get("changes") or []
                except shield.ShieldError as exc:
                    raise ValueError(str(exc)) from exc
            back = {r["id"]: r for r in rows if isinstance(r, dict) and r.get("id")}
            for c in mine:
                r = back.get(c["check"]) or {"done": False, "error": "no answer"}
                if r.get("done"):
                    self.store.change(c["id"], undone=True)
                out.append({"title": c["title"], "done": bool(r.get("done")), "error": str(r.get("error") or "")})
            try:
                self.look(dev)
            except ValueError:
                logger.debug("The check after undoing failed.", exc_info=True)
        return out

    def in_time(self, work: Callable[[], Any], say: Callable[[Any], str], wait: float = 25.0) -> Optional[Any]:
        """Do something that may wait for a question on a screen. If it takes long, tell you when it is done.

        Args:
            work (Callable[[], Any]): What to do.
            say (Callable[[Any], str]): Turns its result into words.
            wait (float): Seconds to wait here. Defaults to ``25.0``.

        Returns:
            Optional[Any]: The result, or None when it goes on in the background.

        Raises:
            ValueError: When the work was refused.
        """
        box: dict = {}
        gate, late = threading.Lock(), threading.Event()

        def go() -> None:
            """Do it, and speak up if nobody waits any more."""
            try:
                box["out"] = work()
            except (ValueError, VpnError) as exc:
                box["no"] = exc
            except Exception as exc:
                logger.exception("A security change failed.")
                box["no"] = ValueError(f"That didn't work: {type(exc).__name__}. The log has the details")
            with gate:
                box["done"] = True
                if late.is_set():
                    self.alert(str(box["no"]) if "no" in box else say(box["out"]), kind="security_change")
        t = threading.Thread(target=go, daemon=True, name="soteria-change")
        t.start()
        t.join(wait)
        with gate:
            if not box.get("done"):
                late.set()
                return None
        if "no" in box:
            raise box["no"]
        return box["out"]

    # -- the filter ------------------------------------------------------------------------------------------------
    def lists(self) -> list[str]:
        """The block lists in use.

        Returns:
            list[str]: Their short names.
        """
        return [x for x in (self.config.get("filter") or {}).get("lists") or list(dns.LISTS) if x in dns.LISTS]

    def lasting(self, ip: str) -> str:
        """A name for an address that stays the same when the router gives out new ones.

        Args:
            ip (str): The address.

        Returns:
            str: The hardware address, or the address itself.
        """
        return self._macs.get(ip, ip)

    def called(self, mac: str, ip: str = "") -> str:
        """What a device in the network is called.

        Say, for example: "protect the tablet for my children" or "who is on my wifi".

        Args:
            mac (str): Its hardware address.
            ip (str): Its address. Defaults to ``''``.

        Returns:
            str: Your name for it, the connected device's name, or its address.
        """
        r = self.store.one("member", mac)
        if r and r.get("label"):
            return str(r["label"])
        for d in self.devices.devices() if self.devices is not None else []:
            if mac and str(d.info.get("mac") or "").lower() == mac or ip and d.info.get("ip") == ip:
                return str(d.name)
        if mac.startswith("127.") or ip and ip == net.address() or mac == net.address():
            return "This computer"
        peer = next((p["name"] for p in self.vpn.state().get("peers", []) if p["ip"] in (mac, ip)), "")
        return f"{peer} (VPN)" if peer else ip or next((i for i, m in self._macs.items() if m == mac), mac)

    def addresses(self) -> list[str]:
        """This computer's addresses that home devices can reach.

        Returns:
            list[str]: This computer's addresses that home devices can reach.
        """
        import socket

        import psutil
        return sorted({a.address for rows in psutil.net_if_addrs().values() for a in rows if a.family == socket.AF_INET and dns.ours(a.address) and not a.address.startswith("169.254.")}, key=lambda a: a != "127.0.0.1")

    def _rules(self) -> None:
        """Give the filter your rules and its lists."""
        f = self.filter
        f.allow, f.block = {r["name"] for r in self.store.all("allow")}, {r["name"] for r in self.store.all("block")}
        f.free, f.cut = {r["name"] for r in self.store.all("free")}, {r["name"] for r in self.store.all("cut")}
        self.family_rules()
        own = net.address()
        f.local = {n: own for n in ("hestia.lan", "hestia.home.arpa")} if own else {}
        if not self._loaded:
            f.load(self.lists())
            f.load_family()
            self._loaded = True

    def filter_on(self, port: int = 0) -> list[tuple[str, int]]:
        """Start the filter.

        Args:
            port (int): Another port; the config's when 0. Defaults to ``0``.

        Returns:
            list[tuple[str, int]]: Where it listens.

        Raises:
            ValueError: When another program has the port.
        """
        self._rules()
        try:
            at = self.filter.start(self.addresses(), port or int((self.config.get("filter") or {}).get("port") or 53))
        except OSError as exc:
            raise ValueError("The filter can't start, because another program on this computer answers questions for addresses already (port 53). On Windows that is usually Internet Connection Sharing, which the mobile hotspot, WSL or Docker switch on. On Linux it is often systemd-resolved, and the port needs administrator rights") from exc
        self.set("filter", True)
        return at

    def let_in(self, on: bool) -> None:
        """Let home devices through this computer's firewall to the filter, or not. Windows asks for permission.

        Args:
            on (bool): Let them in.

        Raises:
            ValueError: When it was refused.
        """
        if self.shield.system != "windows":
            return
        try:
            got = shield.run_windows(_OPEN_53.replace("@DO@", "$true" if on else "$false"), admin=True)
        except shield.ShieldError as exc:
            raise ValueError(str(exc)) from exc
        if got.get("error"):
            raise ValueError(f"Windows said: {got['error']}")

    def filter_off(self) -> None:
        """Stop the filter."""
        self.filter.stop()
        self.set("filter", False)

    def router_steps(self) -> str:
        """How to point the router at the filter.

        Returns:
            str: How to point the router at the filter.
        """
        own, router = net.address() or "this computer's address", net.gateway()
        return (f"Your router has to send all devices here, and only you can set that:\n1. Open http://{router or 'your router'} and sign in. The password is usually on the router's sticker.\n"
                f"2. Under LAN or DHCP, reserve the address {own} for this computer, so that it never changes.\n3. In the same place, set the DNS server to {own}. Leave the second one empty: devices would use it to go around the filter.\n"
                "4. If the router has IPv6, switch off its IPv6 DNS (RDNSS or DHCPv6 DNS); many Indian providers use IPv6 and devices would go around the filter there too.\n5. Switch each device's Wi-Fi off and on.\n"
                f"If your provider's router hides the DNS setting, set DNS {own} on each device instead (its Wi-Fi settings).\n"
                "While this computer is off or asleep, those devices have no internet; to go back, set the router's DNS to automatic.")

    def begin_filter(self) -> dict:
        """Fetch the lists, start the filter and let the home network in. You said yes to this.

        Returns:
            dict: ``bad``, the lists that couldn't be fetched, and ``size``.
        """
        bad = self.filter.refresh(self.lists())
        self._loaded = True
        self.filter_on()
        self._did["filter began"] = self._clock()
        self.set("filter_address", net.address())
        self.let_in(True)
        return {"bad": bad, "size": self.filter.size()}

    def begin_vpn(self, at: str = "") -> str:
        """Set the private network up and start it. You said yes to this.

        Args:
            at (str): How devices reach this computer from outside; from the config, as before, or found out when empty. Defaults to ``''``.

        Returns:
            str: The address in use.

        Raises:
            ValueError: When the address can't be found out.
        """
        at = at or str((self.config.get("vpn") or {}).get("address") or "") or str(self.vpn.state().get("address") or "")
        if not at:
            try:
                at = net.outside()
            except OSError as exc:
                raise ValueError("I can't find out the address of your internet connection. Give it to me: \"set up my vpn at my.address.example\"") from exc
        self.vpn.set_up(at)
        self.vpn.switch(True)
        return at

    def vpn_device(self, name: str, everything: bool = False, out: bool = False) -> bool:
        """Let a device into the private network or take its key away, and let WireGuard read that. You said yes to this.

        Args:
            name (str): The device.
            everything (bool): All its traffic goes through your home. Defaults to ``False``.
            out (bool): Take it out. Defaults to ``False``.

        Returns:
            bool: Always True.

        Raises:
            ValueError: When WireGuard hasn't read the change.
        """
        if out:
            self.vpn.remove(name)
        else:
            self.shown = {"name": name, "conf": self.vpn.add(name, "all" if everything else "home"), "until": self._clock() + 600}
        s = self.vpn.state()
        if s.get("on"):
            try:
                self.vpn.switch(True)
            except VpnError as exc:
                raise ValueError(f"{'The key is taken away' if out else 'The key is made'}, but WireGuard hasn't read it yet: {str(exc).rstrip('.')}. Say \"turn on my vpn at {s['address']}\" to try again") from exc
        return True

    def rule(self, what: str, site: str) -> str:
        """Allow or block a site from now on.

        Args:
            what (str): ``allow``, ``block`` or ``forget``.
            site (str): The site.

        Returns:
            str: The site as it was understood.
        """
        self._rules()
        s = self.filter.rule(what, site)
        for kind in ("allow", "block"):
            old = self.store.one(kind, s)
            if old:
                self.store.drop(old["id"])
        if what in ("allow", "block"):
            self.store.put(what, s)
        return s

    def device_rule(self, what: str, mac: str, on: bool) -> None:
        """Leave a device alone, or give it no addresses at all.

        Args:
            what (str): ``free`` or ``cut``.
            mac (str): The device.
            on (bool): On or off.
        """
        old = self.store.one(what, mac)
        if on and not old:
            self.store.put(what, mac)
        elif old and not on:
            self.store.drop(old["id"])
        self._rules()

    def flush(self) -> None:
        """Add the filter's numbers to today's record."""
        got = self.filter.take()
        if not got["count"]:
            return
        day = date.fromtimestamp(self._clock()).isoformat()
        old = self.store.one("day", day) or {}
        count, names = Counter(old.get("count") or {}), Counter(old.get("names") or {})
        count.update(got["count"])
        names.update(got["names"])
        by = {k: Counter(v) for k, v in (old.get("by") or {}).items()}
        for k, v in got["by"].items():
            by.setdefault(k, Counter()).update(v)
        self.store.put("day", day, count=dict(count), names=dict(names.most_common(200)), by={k: dict(v) for k, v in by.items()})
        for r in sorted(self.store.all("day"), key=lambda r: r["name"])[:-90]:
            self.store.drop(r["id"])

    def numbers(self, days: int = 1) -> dict:
        """What the filter did.

        Say, for example: "block ads on my wifi".

        Args:
            days (int): The last days, today included. Defaults to ``1``.

        Returns:
            dict: ``asked``, ``blocked``, ``groups``, ``names`` and ``by`` (device name to its numbers).
        """
        self.flush()
        since = date.fromordinal(date.fromtimestamp(self._clock()).toordinal() - days + 1).isoformat()
        count: Counter = Counter()
        names: Counter = Counter()
        by: dict[str, Counter] = {}
        for r in self.store.all("day"):
            if r["name"] >= since:
                count.update(r.get("count") or {})
                names.update(r.get("names") or {})
                for k, v in (r.get("by") or {}).items():
                    by.setdefault(self.called(k), Counter()).update(v)
        return {"asked": count.pop("asked", 0), "blocked": count.pop("blocked", 0), "groups": dict(count.most_common()), "names": names.most_common(10), "by": {k: dict(v) for k, v in sorted(by.items(), key=lambda x: -x[1]["blocked"])}}

    def around_filter(self) -> list[str]:
        """Devices that are on the network but haven't asked the filter for a day.

        Returns:
            list[str]: Their names; empty while the filter has run for less than an hour.
        """
        now = self._clock()
        if not self.filter.where or now - self._did.get("filter began", now) < 3600:
            return []
        skip = {net.gateway(), net.address()}
        return sorted({self.called(mac, ip) for ip, mac in self._macs.items() if ip not in skip and mac not in self.filter.free and now - self.filter.last.get(mac, 0) > 86400})

    # -- the home network ------------------------------------------------------------------------------------------
    def see_network(self, sweep: bool = True) -> tuple[list[dict], list[dict]]:
        """Look who is there, and remember them.

        Args:
            sweep (bool): Say hello to every address first. Defaults to ``True``.

        Returns:
            tuple[list[dict], list[dict]]: Everyone there now, and those seen for the first time. The first look makes everybody known.
        """
        now, first = self._clock(), not self.store.all("member")
        seen, fresh, router = net.neighbours(sweep=sweep), [], net.gateway()
        self._macs = {**{ip: m for ip, m in self._macs.items() if ip not in seen and m not in seen.values()}, **seen}
        out = []
        for ip, mac in sorted(seen.items(), key=lambda x: tuple(map(int, x[0].split(".")))):
            old = self.store.one("member", mac)
            self.store.put("member", mac, **{**{k: v for k, v in (old or {}).items() if k not in ("id", "name", "made", "changed")}, "ip": ip, "first": (old or {}).get("first", now), "last": now, "router": ip == router})
            row = {"ip": ip, "mac": mac, "name": self.called(mac, ip) if ip != router or (old or {}).get("label") else "Router", "router": ip == router, "named": bool((old or {}).get("label")), "first": (old or {}).get("first", now), "hides": net.random_address(mac), "cut": mac in self.filter.cut, "free": mac in self.filter.free}
            out.append(row)
            if old is None and not first:
                fresh.append(row)
        return out, fresh

    def find_member(self, words: str) -> dict:
        """The device in the network that some words mean.

        Args:
            words (str): An address, a hardware address or a name.

        Returns:
            dict: ``mac``, ``ip`` and ``name``.

        Raises:
            ValueError: When none or several fit.
        """
        w = words.strip().lower().removeprefix("the ").removeprefix("my ")
        rows = [{"mac": r["name"], "ip": r.get("ip", ""), "name": "Router" if r.get("router") and not r.get("label") else self.called(r["name"], r.get("ip", ""))} for r in self.store.all("member")]
        hit = [r for r in rows if w in (r["mac"], r["ip"], r["name"].lower())] or [r for r in rows if w and w in r["name"].lower()]
        if len(hit) != 1:
            raise ValueError(f"Which device do you mean by \"{words}\"? Say \"who is on my wifi\" to see their addresses, and give one a name with \"192.168.1.7 is the TV\"")
        return hit[0]

    def watch(self) -> None:
        """Look at the network for the background watch and speak up when something is new or wrong."""
        _all, fresh = self.see_network()
        for r in fresh[:5]:
            self.alert(f"A device I don't know joined your network: {r['ip']}" + (" (it hides its real address, as phones do; one of yours may do that after a reset)" if r["hides"] else "") + f". If it is yours, say \"{r['ip']} is\" and its name. If not, change the Wi-Fi password.", kind="network_new_device")
        router = net.gateway()
        mac, w = self._macs.get(router, ""), net.wifi()
        if not router or not mac:
            return
        place = str(w.get("name") or "cable")
        old = self.setting(f"router:{place}")
        if old and old != mac:
            self.alert(f"The router of {place} has a different hardware address than before. If you didn't replace it, someone may be posing as your router. Don't sign in anywhere on this network until you have checked.", "urgent", "network_router_changed")
        if old != mac:
            self.set(f"router:{place}", mac)
        if w.get("lock") and w.get("good") is False and self.setting(f"open:{place}") is None:
            self.set(f"open:{place}", True)
            self.alert(f"The Wi-Fi {place} isn't protected ({w['lock']}). Others nearby can read along. Use your private network with all traffic here.", kind="network_open")

    # -- in the background -----------------------------------------------------------------------------------------
    def joined(self, device: Any) -> None:
        """A device was connected to Hestia: offer to look at it.

        Args:
            device (Any): The device that joined.
        """
        if device.kind == "tv" or self.config.get("offer_check") is False:
            return
        self.alert(f"{device.name} is connected. Say \"check the security of {device.name}\" and I'll look how safe it is. I change nothing without asking.", kind="security_offer")

    def start(self) -> None:
        """Go on with what you switched on before. Main calls this in the one process that does background work.
        """
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()

        def loop() -> None:
            """Look at what is due until told to stop."""
            while not self._stop.wait(30):
                try:
                    self.background()
                except Exception:
                    logger.exception("Soteria's background work failed.")
        if self.setting("filter"):
            try:
                self.filter_on()
                self._did["filter began"] = self._clock()
            except ValueError as exc:
                logger.error("%s", exc)
                self.alert(f"The ad and telemetry filter isn't running. {exc}.", "urgent", "filter_down")
        self._stand()
        self._thread = threading.Thread(target=loop, daemon=True, name="soteria")
        self._thread.start()

    def stop(self) -> None:
        """Stop everything."""
        self._stop.set()
        self.doors.close()
        self.filter.stop()
        self.flush()

    def _due(self, what: str, every: float, first: float = 0.0) -> bool:
        """Whether something should be done again.

        Args:
            what (str): Its name.
            every (float): Seconds between two times.
            first (float): Seconds to wait after the start. Defaults to ``0.0``.

        Returns:
            bool: True if so; then it counts as done.
        """
        now = self._clock()
        if what not in self._did:
            self._did[what] = now - every + first
        if now - self._did[what] < every:
            return False
        self._did[what] = now
        return True

    def background(self) -> None:
        """Do what is due: the filter's lists and addresses, the network, this computer's state and new autostarts.
        """
        if self.shown and self._clock() > self.shown.get("until", 0):
            self.shown = {}
        if self.filter.where:
            if self._due("flush", 600, 600):
                self.flush()
            if self._due("addresses", 60, 60):
                now, was = self.addresses(), self.setting("filter_address", "")
                if self._loaded and set(now) != {a for a, _ in self.filter.where} and set(now) != set(getattr(self, "_tried", ())):
                    self._tried = now
                    self.filter_on()
                own = net.address()
                if own and was and own != was and own.rsplit(".", 1)[0] == was.rsplit(".", 1)[0]:
                    self.alert(f"This computer's address changed from {was} to {own}, so your router now points to the wrong place and your devices may lose the internet. Reserve {was} for this computer in the router, or enter {own} as DNS.", "urgent", "filter_address")
                    self.set("filter_address", own)
            if self._due("lists", 86400, 120):
                bad = self.filter.refresh(self.lists() + sorted({k for r in self.filter.family.values() for k in dns.FAMILY if r.get(k)}))
                if bad:
                    logger.warning("Some block lists couldn't be updated: %s", bad)
        if self.setting("watch"):
            if self._due("network", max(300.0, float(self.config.get("watch_minutes") or 10) * 60), 60):
                self.watch()
            if self._due("state", 6 * 3600, 300):
                self._compare()
            if self._due("autostarts", 86400, 900):
                self._new_starts()
        self.rounds()

    def _compare(self) -> None:
        """Check this computer and speak up when something that was fine isn't any more."""
        before = {r["id"]: r["state"] for r in self.report(HERE)["rows"]}
        try:
            after = self.look(HERE)["rows"]
        except ValueError:
            logger.debug("This computer couldn't be checked.", exc_info=True)
            return
        lost = [r for r in after if r["state"] == "open" and before.get(r["id"]) == "ok" and r["weight"] >= 2]
        if lost:
            self.alert("Your protection got weaker. This was fine before and isn't now: " + "; ".join(r["title"] for r in lost[:5]) + ". If that wasn't you, say \"check for malware\".", "urgent", "security_weaker")

    def _new_starts(self) -> None:
        """Speak up about programs that start by themselves since the last look."""
        rows = malware.autostarts()
        known = {r["name"] for r in self.store.all("start")}
        for r in rows:
            m = malware.mark(r)
            if m in known:
                continue
            self.store.put("start", m, what=r["name"])
            if known:
                self.alert(f"Something new starts by itself: {r['name']} ({r['where']}, {r['path']})" + (f". Be careful: {', '.join(r['odd'])}." if r["odd"] else f", signed by {r['by']}." if r["by"] else "."), "urgent" if r["odd"] else "normal", "new_autostart")

    # -- the page --------------------------------------------------------------------------------------------------
    def dashboard_data(self) -> dict:
        """Everything the page shows.

        Returns:
            dict: ``devices``, ``filter``, ``network``, ``vpn``, ``changes``, ``quarantine`` and ``watch``.
        """
        now = self._clock()
        s, names = self.vpn.state(), {d["id"]: d["name"] for d in self.everyone()}
        return {
            "devices": [self.report(d["id"]) for d in self.everyone()],
            "filter": {"on": bool(self.filter.where), "wanted": bool(self.setting("filter")), "address": net.address(), "router": net.gateway(), "size": self.filter.size(), "paused": max(0, round(self.filter.paused - now)), "today": self.numbers(1), "week": self.numbers(7), "allow": sorted(r["name"] for r in self.store.all("allow")), "block": sorted(r["name"] for r in self.store.all("block")), "around": self.around_filter()},
            "network": {"wifi": net.wifi(), "members": [{"ip": r.get("ip"), "mac": r["name"], "name": "Router" if r.get("router") and not r.get("label") else self.called(r["name"], r.get("ip", "")), "last": r.get("last"), "cut": r["name"] in self.filter.cut, "free": r["name"] in self.filter.free} for r in sorted(self.store.all("member"), key=lambda r: -float(r.get("last") or 0))[:80]]},
            "vpn": {"set_up": bool(s), "on": bool(s.get("on")), "address": s.get("address", ""), "port": self.vpn.port, "installed": bool(self.vpn.program(self.vpn.windows)), "peers": [{"name": p["name"], "way": p["way"], "ip": p["ip"], "seen": self.filter.last.get(p["ip"], 0)} for p in s.get("peers", [])]},
            "changes": [{**{k: c[k] for k in ("id", "title", "at")}, "device": names.get(c["name"], "A removed device")} for c in self.changes()[:60]],
            "quarantine": self.quarantine.files(), "watch": bool(self.setting("watch")), "hub_vpn": HUB, "fortress": self.fortress_data()}
