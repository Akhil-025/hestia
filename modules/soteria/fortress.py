"""
modules/soteria/fortress.py

The part of Soteria that stands guard: the bubble round this computer, the false doors and papers, the seal on sensitive places,
camera and microphone, leaked accounts, the safe box with copies of your documents, and rules for children's devices.

What needs your yes got it when you switched it on. A guard may only do by itself what you agreed to then: freeze a program that
encrypts files. It never deletes and never ends a program on its own.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from modules.soteria import care, dns, identity, net, sentry
from modules.soteria.bubble import LEVELS, Bubble
from modules.soteria.safebox import SafeBox

logger = logging.getLogger(__name__)
#: What the guards can be told to watch: name, words for you.
GUARDS = {"doors": "false doors on your network", "papers": "false papers against ransomware", "seal": "the seal on accounts, certificates, proxy and name servers", "eyes": "camera and microphone", "usb": "USB sticks, which are scanned when they are plugged in"}
#: What the four big suites sell that this doesn't have, said openly.
MISSING = ("a virus engine of my own: Windows' own Defender does that work, and it does well in the independent tests", "a look inside encrypted web pages: the filter blocks bad sites by name, and your browser warns about the rest",
           "a store for your passwords: use Bitwarden, which is free", "insurance and a hotline against identity theft")


class Fortress:
    """Mixed into ``SoteriaEngine``; uses its store, clock, alerts, filter and shield."""

    store: Any
    filter: Any
    shield: Any
    config: dict
    _clock: Callable[[], float]
    _macs: dict

    def _build(self, folder: Path) -> None:
        """Set up the guards; nothing starts yet.

        Args:
            folder (Path): Soteria's folder.
        """
        self.folder = folder
        self.bubble = Bubble(folder, int(self.config.get("web_port") or 5000), {"windows": "windows", "linux": "linux"}.get(self.shield.system, "mac"), clock=self._clock)
        self.doors = sentry.Doors(self._visitor, self._clock)
        self.papers = sentry.Papers(folder / "papers.json")
        self.writers = sentry.Writers()
        self.phrase: Optional[Callable[[], str]] = None                       # the recovery phrase, set by main
        self._night: Optional[threading.Thread] = None
        self._quiet_until = 0.0
        self._box_busy = threading.Lock()

    # -- alarms ----------------------------------------------------------------------------------------------------------------
    def alarm(self, text: str, urgent: bool = False, kind: str = "security") -> None:
        """Tell you, and keep it for the page.

        Args:
            text (str): The words.
            urgent (bool): Whether it can't wait. Defaults to ``False``.
            kind (str): What it is about. Defaults to ``'security'``.
        """
        self.store.add("alarm", kind, text=text[:600], urgent=urgent, at=self._clock())
        for old in sorted(self.store.all("alarm"), key=lambda r: r["id"])[:-60]:
            self.store.drop(old["id"])
        self.alert(text, "urgent" if urgent else "normal", kind)              # type: ignore[attr-defined]

    def _visitor(self, address: str, port: int, many: int) -> None:
        """Somebody knocked on a false door.

        Args:
            address (str): Who.
            port (int): Which door.
            many (int): How many it tried lately.
        """
        who = self.called(self._macs.get(address, address), address)          # type: ignore[attr-defined]
        what = sentry.DOORS.get(port, f"port {port}")
        self.alarm(f"{who} ({address}) tried {many} of my false doors within five minutes. Something on it is looking for a way in: it may be infected, or somebody else's. Say \"cut off {address} from the internet\" and take it off the Wi-Fi." if many >= 3 else
                   f"{who} ({address}) knocked on a false door ({what}). Nothing there needs that. If you didn't scan the network yourself, look at that device.", many >= 3, "false_door")

    # -- the guards ------------------------------------------------------------------------------------------------------------
    def guards(self) -> list[str]:
        """Which guards stand.

        Say, for example: "post the guards".

        Returns:
            list[str]: Which guards stand.
        """
        return [g for g in GUARDS if self.setting(f"guard:{g}")]              # type: ignore[attr-defined]

    def post(self, which: list[str], act: bool = True) -> list[str]:
        """Post guards. You said yes to this.

        Args:
            which (list[str]): Of ``GUARDS``.
            act (bool): Whether a program that encrypts files may be frozen. Defaults to ``True``.

        Returns:
            list[str]: What there is to know.
        """
        notes = []
        for g in which:
            if g not in GUARDS:
                continue
            self.set(f"guard:{g}", True)                                      # type: ignore[attr-defined]
            if g == "papers":
                self.set("freeze", act)                                       # type: ignore[attr-defined]
        if "seal" in which:
            self.store.put("seal", "now", places=sentry.seal(system=self.shield.system))
        if "eyes" in which:
            for r in sentry.eyes(system=self.shield.system):
                self.store.put("eye", f"{r['what']}|{r['path'] or r['app']}")
        if "usb" in which:
            self.set("sticks", sorted(care.sticks().values()))                # type: ignore[attr-defined]
        notes += self._stand()
        return notes

    def _stand(self) -> list[str]:
        """Let the guards that are posted take their places; also after a restart.

        Returns:
            list[str]: What there is to know.
        """
        have, notes = self.guards(), []
        if "doors" in have and not self.doors.where:
            here = [a for a in self.addresses() if not a.startswith("127.")]  # type: ignore[attr-defined]
            opened = self.doors.open(here)
            if not opened:
                notes.append("The false doors found no free place, because this computer isn't in a home network right now.")
        if "papers" in have:
            if not self.papers.lay(self._desks()):
                notes.append("I couldn't lay out the false papers.")
            if self._night is None or not self._night.is_alive():
                self._night = threading.Thread(target=self._nightwatch, daemon=True, name="soteria-papers")
                self._night.start()
        return notes

    def dismiss(self, which: list[str]) -> None:
        """Take guards away.

        Args:
            which (list[str]): Of ``GUARDS``.
        """
        for g in which:
            self.set(f"guard:{g}", False)                                     # type: ignore[attr-defined]
        if "doors" in which:
            self.doors.close()
        if "papers" in which:
            self.papers.remove()

    @staticmethod
    def _desks() -> list[Path]:
        """Where the false papers lie.

        Returns:
            list[Path]: Your folders.
        """
        h = Path.home()
        rows = [h / "Documents", h / "Desktop", h / "Pictures", h / "OneDrive" / "Documents", h / "OneDrive" / "Desktop", h / "OneDrive" / "Pictures"]
        return [p for p in rows if p.is_dir()]

    def _nightwatch(self) -> None:
        """Look at the papers every few seconds while that guard stands."""
        while not self._stop.wait(4.0) and self.setting("guard:papers"):      # type: ignore[attr-defined]
            try:
                self.writers.look()
                self.look_at_papers()
            except Exception:
                logger.exception("The guard of the false papers stumbled.")

    def look_at_papers(self) -> list[dict]:
        """Act when a false paper changed.

        Returns:
            list[dict]: The programs that were frozen.
        """
        now = self._clock()
        hit = self.papers.look()
        if not hit:
            if self._quiet_until and now > self._quiet_until:
                self._quiet_until = 0.0
                with self.papers.lock:                                        # not after a dismissal that came meanwhile
                    if self.setting("guard:papers"):                          # type: ignore[attr-defined]
                        self.papers.lay(self._desks())                        # new ones for those that were used up
            return []
        self.papers.forget(p for p, _ in hit)
        first = not self._quiet_until
        self._quiet_until = now + 600
        who = self.writers.suspects()
        frozen = [r for r in who if self.setting("freeze") and sentry.freeze(r)]          # type: ignore[attr-defined]
        for r in frozen:
            self.store.add("frozen", r["name"], pid=r["pid"], born=r["made"], path=r["path"], at=now)
        name = Path(hit[0][0]).name
        if frozen:
            self.alarm(f"Ransomware alarm: something changed my guard file {name}, and {', '.join(r['name'] for r in frozen)} was writing a lot at that moment, so I froze it ({frozen[0]['path']}). If you know it and it is fine, say \"let the frozen program go on\". If not, say \"end the frozen program\", then \"run a full virus scan\". Don't restart before that.", True, "ransomware")
        elif len(hit) > 1 or any(w == "changed" for _, w in hit):
            self.alarm(f"Something changed {len(hit)} of my guard files ({name} in {Path(hit[0][0]).parent}). That is how ransomware begins. " + (f"Busy right now: {', '.join(r['name'] for r in who)}. " if who else "") + "If it wasn't you, say \"phantom zone\" to cut every connection, then \"run a full virus scan\".", True, "ransomware")
        elif first:
            self.alarm(f"My guard file {name} is gone. If you deleted it yourself, all is well; I'll lay out a new one. If not, say \"check for malware\".", False, "guard_file")
        return frozen

    def frozen(self, end: Optional[bool] = None) -> list[str]:
        """The programs that stand frozen; let them go on or end them.

        Args:
            end (Optional[bool]): True ends them, False lets them go on, None only tells. Optional.

        Returns:
            list[str]: Their names.
        """
        rows, out = self.store.all("frozen"), []
        for r in rows:
            if end is not None:
                ok = sentry.thaw({"pid": r["pid"], "made": r["born"]}, end)
                self.store.drop(r["id"])
                if not ok:
                    out.append(f"{r['name']} (no longer there)")
                    continue
            out.append(r["name"])
        return out

    # -- in the background -----------------------------------------------------------------------------------------------------
    def rounds(self) -> None:
        """What is due: called every half minute by ``background``."""
        have = self.guards()
        due = self._due                                                       # type: ignore[attr-defined]
        if "doors" in have and due("doors", 300, 300) and {a for a, _ in self.doors.where} != {a for a in self.addresses() if not a.startswith("127.")}:       # type: ignore[attr-defined]
            self.doors.close()
            self._stand()
        if "seal" in have and due("seal", 900, 120):
            self.check_seal()
        if "seal" in have and due("remote", 60, 60):
            self.check_remote()
        if "eyes" in have and due("eyes", 60, 60):
            self.check_eyes()
        if "usb" in have and due("usb", 30, 0):
            self.check_sticks()
        if due("bubble", 60, 60):
            self.check_bubble()
        if self.store.all("mail") and due("leaks", 86400, 600):
            self.check_leaks()
        if (self.setting("safebox") or {}).get("folder") and due("safebox", 3600, 900):                  # type: ignore[attr-defined]
            self.box_if_due()

    def check_seal(self) -> list[str]:
        """Compare the sensitive places with before, and speak up about what was added.

        Returns:
            list[str]: What was.
        """
        old = (self.store.one("seal", "now") or {}).get("places") or {}
        now = sentry.seal(system=self.shield.system)
        rows = sentry.broken(old, now)
        self.store.put("seal", "now", places=now)
        if rows:
            text = "; ".join(t for t, _ in rows[:5])
            self.alarm(f"A sensitive setting of this computer changed: {text}. If that wasn't you or something you installed, say \"check for malware\".", any(u for _, u in rows), "seal_broken")
        return [t for t, _ in rows]

    def check_remote(self) -> list[str]:
        """Speak up once when a remote control program runs.

        Returns:
            list[str]: New ones.
        """
        on = sentry.remote_control()
        was = set(self.setting("remote", []))                                 # type: ignore[attr-defined]
        new = [x for x in on if x not in was]
        if set(on) != was:
            self.set("remote", on)                                            # type: ignore[attr-defined]
        if new:
            self.alarm(f"{', '.join(new)} is running: whoever is at the other end can see and use this computer. If somebody on the phone asked you to install it, hang up, close it and don't open your bank. It is a trick.", True, "remote_control")
        return new

    def check_eyes(self) -> list[dict]:
        """Speak up when a program uses the camera or microphone for the first time.

        Returns:
            list[dict]: The new ones.
        """
        out = []
        for r in sentry.eyes(system=self.shield.system):
            key = f"{r['what']}|{r['path'] or r['app']}"
            if self.store.one("eye", key):
                continue
            self.store.put("eye", key)
            out.append(r)
            self.alarm(f"{r['app']} {'is using' if r['now'] else 'used'} the {r['what'].replace('webcam', 'camera')} for the first time" + (f" ({r['path']})" if r["path"] else "") + f". If you didn't want that: Settings, Privacy & security, {'Camera' if r['what'] == 'webcam' else 'Microphone'}.", False, "camera")
        return out

    def check_sticks(self) -> list[str]:
        """Scan a stick that was plugged in.

        Returns:
            list[str]: The new ones.
        """
        now, was = care.sticks(), set(self.setting("sticks", []))             # type: ignore[attr-defined]
        new = [p for p, m in now.items() if m not in was]
        if set(now.values()) != was:
            self.set("sticks", sorted(now.values()))                          # type: ignore[attr-defined]
        for p in new:
            def go(p: str = p) -> None:
                """Scan it.

                Args:
                    p (str): Where it is.
                """
                try:
                    bad = care.scan("path", p, system=self.shield.system)["found"]
                except ValueError as exc:
                    logger.info("The stick at %s couldn't be scanned: %s", p, exc)
                    return
                self.alarm(f"The USB drive {p} holds malware: {'; '.join(bad[:3])}. Don't open anything on it." if bad else f"I scanned the USB drive {p}; nothing bad was found.", bool(bad), "usb")
            threading.Thread(target=go, daemon=True, name="soteria-usb").start()
        return new

    def check_bubble(self) -> None:
        """Say when a level that was up for a time is over."""
        s, was = self.bubble.state(), self.setting("bubble", "")              # type: ignore[attr-defined]
        if was and not s["level"]:
            self.set("bubble", "")                                            # type: ignore[attr-defined]
            self.alarm(f"The time is over: {LEVELS[was][0]} is gone and the firewall is as it was before.", False, "bubble")

    def check_leaks(self) -> list[tuple[str, dict]]:
        """Look whether an account of yours stands in a new leak.

        Returns:
            list[tuple[str, dict]]: Address and leak.
        """
        out = []
        for r in self.store.all("mail"):
            try:
                rows = identity.leaks(r["name"])
            except ValueError as exc:
                logger.info("The leaks can't be checked: %s", exc)
                return out
            known = set(r.get("known") or [])
            new = [x for x in rows if x["name"] not in known]
            if new:
                self.store.put("mail", r["name"], known=sorted({x["name"] for x in rows}))
                out += [(r["name"], x) for x in new]
                self.alarm(f"{r['name']} is in a new leak: {', '.join(x['name'] for x in new[:4])}. Lost: {', '.join(new[0]['what'][:5]) or 'unknown'}. Change the password there, and everywhere you used the same one.", any("password" in w.lower() for x in new for w in x["what"]), "leak")
            time.sleep(1.1)
        return out

    # -- the safe box ----------------------------------------------------------------------------------------------------------
    def box(self) -> SafeBox:
        """The safe box.

        Returns:
            SafeBox: It.

        Raises:
            ValueError: When none is set up, or the disk isn't there.
        """
        d = self.setting("safebox") or {}                                     # type: ignore[attr-defined]
        if not d.get("folder"):
            raise ValueError("There is no safe box yet. Say \"set up a safe box on E:\\\" or name a Google Drive or OneDrive folder in quotes")
        if self.phrase is None:
            raise ValueError("The safe box needs Hestia's recovery phrase, and her platform isn't running")
        return SafeBox(d["folder"], self.phrase(), self._clock)

    def box_folders(self) -> list[str]:
        """What goes into the safe box.

        Returns:
            list[str]: Your folders.
        """
        d = self.setting("safebox") or {}                                     # type: ignore[attr-defined]
        return list(d.get("what") or [str(p) for p in self._desks()])

    def box_copy(self) -> dict:
        """Make a copy now.

        Returns:
            dict: As from ``SafeBox.copy``.

        Raises:
            ValueError: When it can't be made.
        """
        if not self._box_busy.acquire(blocking=False):
            raise ValueError("A copy is being made already")
        try:
            b = self.box()
            r = b.copy(self.box_folders(), int((self.config.get("safebox") or {}).get("keep", 30)))
            b.prove()
        finally:
            self._box_busy.release()
        self.set("safebox_last", {**r, "at": self._clock()})                  # type: ignore[attr-defined]
        if r["alarm"]:
            self.alarm("Many of your files turned into noise or vanished since the last copy. That is what ransomware does. I threw no old copy away. If it wasn't you, say \"phantom zone\", then \"run a full virus scan\". \"Restore from my safe box\" brings the files back afterwards.", True, "ransomware")
        return r

    def box_if_due(self) -> None:
        """Make the copy of the day when the disk is there."""
        last = self.setting("safebox_last") or {}                             # type: ignore[attr-defined]
        if self._clock() - float(last.get("at") or 0) < 20 * 3600:
            return
        try:
            self.box_copy()
        except (ValueError, OSError) as exc:
            logger.info("No copy for the safe box today: %s", exc)
            if self._clock() - float(last.get("at") or 0) > 8 * 86400 and self._due("safebox_old", 3 * 86400):               # type: ignore[attr-defined]
                self.alarm(f"The safe box has no fresh copy for more than a week: {exc}.", False, "safebox")

    # -- family ----------------------------------------------------------------------------------------------------------------
    def family_rules(self) -> None:
        """Give the filter the rules for children's devices."""
        self.filter.family = {r["name"]: {k: r.get(k) for k in (*dns.FAMILY, "safe", "from", "to")} for r in self.store.all("family")}

    def family_set(self, device: str, rules: dict) -> list[str]:
        """Set the rules of a device; an empty set takes them away.

        Args:
            device (str): Its lasting name, or "*" for all.
            rules (dict): ``adult``, ``gambling``, ``social``, ``bypass``, ``safe``, ``from`` and ``to``.

        Returns:
            list[str]: Lists that couldn't be fetched.
        """
        old = self.store.one("family", device)
        if old:
            self.store.drop(old["id"])
        if any(rules.values()):
            self.store.put("family", device, **rules)
        self.family_rules()
        missing = self.filter.load_family()
        return list(self.filter.refresh(missing)) if missing else []

    # -- the whole picture -----------------------------------------------------------------------------------------------------
    def layers(self) -> list[dict]:
        """Every layer of protection, whether it is up, and how to raise it.

        Returns:
            list[dict]: ``id``, ``name``, ``up`` (None for a tool that you use when you need it), ``say`` and ``more``.
        """
        from modules.soteria.engine import HERE
        have = {c["id"]: c["state"] == "ok" for c in (self.store.one("audit", HERE) or {}).get("checks") or [] if c["state"] in ("ok", "open")}
        g, s = self.guards(), self.bubble.state()
        win = self.shield.system == "windows"
        first = have.get("defender.realtime") if win else have.get("linux.firewall", have.get("mac.gatekeeper"))
        vpn = self.vpn.state()                                                # type: ignore[attr-defined]
        rows = [
            ("virus", "Virus protection" if win else "System protection", bool(first) and have.get("defender.fresh", True), "secure my laptop", "Defender checks every file; its rules against tricks are part of it"),
            ("ransom", "Ransomware guard", "papers" in g, "post the guards", "False papers, a freeze for the culprit, and protected folders in the maximum level"),
            ("box", "Copies that survive ransomware", bool((self.setting("safebox") or {}).get("folder")), "set up a safe box", "Encrypted, in versions, on a disk or in a cloud folder"),             # type: ignore[attr-defined]
            ("bubble", "Smart firewall", bool(s["level"]), "raise the bubble", LEVELS[s["level"]][0].capitalize() if s["level"] else "Four levels, from the bubble to isolation"),
            ("doors", "Alarm for intruders in your network", "doors" in g, "post the guards", "False doors that only an attacker would try"),
            ("filter", "Filter for bad sites, ads and trackers", bool(self.filter.where), "block ads on my wifi", "For every device in the house"),
            ("vpn", "Private network (VPN)", bool(vpn.get("on")), "set up my vpn", "Your own; and a tunnel with a kill switch for foreign Wi-Fi"),
            ("seal", "Seal on the system", "seal" in g, "post the guards", "New administrators, certificates, proxies, name servers and remote control programs"),
            ("eyes", "Camera and microphone guard", "eyes" in g, "post the guards", "Tells you about every new program that uses them"),
            ("usb", "USB sticks are scanned", "usb" in g, "post the guards", "As soon as they are plugged in"),
            ("net", "Watch over the Wi-Fi", bool(self.setting("watch")), "watch my network", "New devices, a swapped router, and whether your protection still stands"),       # type: ignore[attr-defined]
            ("leaks", "Leaked accounts are reported", bool(self.store.all("mail")), "watch my email address for leaks", "Asks XposedOrNot once a day"),
            ("family", "Rules for children's devices", bool(self.store.all("family")), "protect the tablet for children", "Adult sites, safe search, social networks and bedtime"),
            ("disk", "A thief can't read the disk", have.get("hardware.disk", have.get("linux.disk", have.get("mac.disk", False))), "check the security of my laptop", "Disk encryption"),
            ("scam", "Scam check for messages and links", None, "is this a scam: and the message", "Works on your computer"), ("passwords", "Password check", None, "check the passwords in passwords.csv", "Leaked, weak and used twice"),
            ("scan", "Virus scan", None, "run a full virus scan", "Quick, full, or one folder"), ("bank", "Clean browser for banking", None, "open a safe browser", "No add-ons, no traces"),
            ("room", "Sealed room for suspicious files", None, "open setup.exe in the phantom zone", "Windows Sandbox, without network"), ("shred", "Shredder", None, "shred old.pdf", "Overwrites before it deletes"),
            ("behind", "Programs with holes", None, "which programs are out of date", "Finds waiting updates")]
        return [{"id": i, "name": n, "up": None if up is None else bool(up), "say": say, "more": more} for i, n, up, say, more in rows]

    def fortress_data(self) -> dict:
        """What the page shows of all this.

        Say, for example: "raise the shields".

        Returns:
            dict: ``layers``, ``bubble``, ``guards``, ``alarms``, ``frozen``, ``mails``, ``safebox``, ``family`` and ``eyes``.
        """
        s, last = self.bubble.state(), self.setting("safebox_last") or {}     # type: ignore[attr-defined]
        return {"layers": self.layers(), "missing": list(MISSING), "bubble": {k: s[k] for k in ("level", "until", "trial", "at", "programs")}, "levels": [[k, *v] for k, v in LEVELS.items()],
                "guards": [{"id": k, "name": v, "on": k in self.guards()} for k, v in GUARDS.items()], "alarms": [{k: r.get(k) for k in ("text", "urgent", "at")} for r in sorted(self.store.all("alarm"), key=lambda r: -r["id"])[:12]],
                "frozen": self.frozen(), "mails": [{"mail": r["name"], "leaks": len(r.get("known") or [])} for r in self.store.all("mail")],
                "safebox": {"folder": (self.setting("safebox") or {}).get("folder", ""), "last": last.get("at", 0), "files": last.get("files", 0), "alarm": bool(last.get("alarm"))},                    # type: ignore[attr-defined]
                "family": [{"mac": r["name"], "name": "Every device" if r["name"] == "*" else self.called(r["name"]), **{k: r.get(k) for k in (*dns.FAMILY, "safe", "from", "to")}} for r in self.store.all("family")]}      # type: ignore[attr-defined]

    def local_dns(self) -> bool:
        """Whether this computer asks its own network for addresses, so that asking outside can be shut.

        Returns:
            bool: True if so.
        """
        rows = sentry.seal(system=self.shield.system).get("dns") or []
        return bool(rows) and all(dns.ours(a) for a in rows) and bool(net.address())
