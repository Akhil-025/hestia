"""
core/command.py

The command centre (``/command``): every device and how it is, what the phone measured, this computer, protection, the network,
the house, what Hestia is working on, your day and what needs your attention, on one page that keeps itself up to date.

It only gathers what the modules know already. A part that fails is left out and named; it never takes the page down.
"""
from __future__ import annotations

import logging
import platform
import re
import threading
import time
from datetime import date, timedelta
from typing import Any, Callable, Optional

from flask import jsonify, render_template, request

from core import api_hub
from core.api_catalogue import GROUPS
from core.device_web import origin

logger = logging.getLogger(__name__)
_STARTED = time.time()
_NAMES = {"steps": "steps", "screen": "screen time", "health": "Health Connect", "traffic": "data use", "place": "location"}


class Centre:
    """Gathers the page, and keeps the slow parts for a while."""

    def __init__(self, ui: Any) -> None:
        """Set up.

        Args:
            ui (Any): The web UI.
        """
        self.ui, self._kept, self._busy = ui, {}, set()

    def _slow(self, name: str, seconds: float, fn: Callable[[], Any], first: Any = None) -> Any:
        """Something that takes long: give the last answer and get a new one in the background.

        Args:
            name (str): Its name.
            seconds (float): How long an answer is good.
            fn (Callable[[], Any]): Gets it.
            first (Any): What to give before there is an answer. Optional.

        Returns:
            Any: The last answer.
        """
        at, value = self._kept.get(name, (0.0, first))
        if time.monotonic() - at > seconds and name not in self._busy or name not in self._kept and name not in self._busy:
            self._busy.add(name)

            def go() -> None:
                """Get it and keep it."""
                try:
                    self._kept[name] = (time.monotonic(), fn())
                except Exception:
                    logger.exception("The command centre couldn't read %s.", name)
                    self._kept[name] = (time.monotonic(), value)
                finally:
                    self._busy.discard(name)
            t = threading.Thread(target=go, daemon=True, name=f"command-{name}")
            t.start()
            t.join(0.4)                                          # often it is quick after all
        return self._kept.get(name, (0.0, value))[1]

    def computer(self) -> dict:
        """The computer Hestia runs on.

        Returns:
            dict: Processor, memory, disk, battery, temperature, graphics card and how long it has been on.
        """
        import shutil

        import psutil
        mem, disk = psutil.virtual_memory(), shutil.disk_usage(".")
        p = getattr(self.ui, "platform", None)
        now = p.resources.now() if p is not None else {"cpu": psutil.cpu_percent(None)}
        return {"name": platform.node() or "This computer", "os": f"{platform.system()} {platform.release()}", "cpu": now.get("cpu"), "ram_used": round(mem.percent), "ram_gb": round(mem.total / 1e9, 1), "disk_free_gb": round(disk.free / 1e9), "disk_total_gb": round(disk.total / 1e9),
                "battery": now.get("battery"), "plugged": now.get("plugged"), "celsius": now.get("celsius"), "gpu": now.get("gpu"), "on_hours": round((time.time() - psutil.boot_time()) / 3600, 1), "hestia_hours": round((time.time() - _STARTED) / 3600, 1)}

    def devices(self) -> list[dict]:
        """Every connected device with its state, its score and, for a phone, its day.

        Returns:
            list[dict]: Those in use first.
        """
        hub, s, now = self.ui.devices, getattr(self.ui, "soteria", None), time.time()
        if hub is None:
            return []
        week, today, out = (date.today() - timedelta(days=6)).isoformat(), date.today().isoformat(), []
        for d in hub.devices():
            row = d.public(now)
            days = hub.days(d.id, week)
            row.update(days=[{"day": k, **v} for k, v in days.items()], today=days.get(today, {}), apps=hub.apps(d.id, today)[:5] if days else [], score=None)
            row["missing"] = [_NAMES.get(x, str(x)) for x in d.info.get("missing") or []]
            if s is not None:
                row["score"] = s.report(d.id)["score"]
            out.append(row)
        return sorted(out, key=lambda r: (not r["online"], -r["seen"]))

    def modules(self) -> list[dict]:
        """Which modules run.

        Returns:
            list[dict]: ``name``, ``about`` and ``on``.
        """
        from core.abilities import catalogue
        return [{"name": m["name"], "on": m["on"], "about": m["about"]} for m in catalogue(self.ui.modules_on() if self.ui.modules_on else None)]

    def health(self) -> list[dict]:
        """Hestia's own checks that aren't fine.

        Returns:
            list[dict]: ``name``, ``status`` and ``detail``.
        """
        from core import status
        return [{"name": c.name, "status": c.status, "detail": c.detail} for c in status.collect() if c.status not in (status.OK, status.INFO)]

    def day(self) -> dict:
        """Today's overview, as on the Today page.

        Returns:
            dict: See ``core.web_dashboard.build_today``.
        """
        from core.web_dashboard import build_today
        d = build_today(self.ui)
        return {k: d.get(k) for k in ("top_priority", "agenda", "deadlines", "habits", "health", "finance", "study", "protection", "house", "trip")}

    def network(self) -> Optional[dict]:
        """The home network as Soteria last saw it. Nothing is scanned for this.

        Returns:
            Optional[dict]: How many devices were there lately and when, the filter's numbers and the private network.
        """
        s = getattr(self.ui, "soteria", None)
        if s is None:
            return None
        rows = s.store.all("member")
        last = max((float(r.get("last") or 0) for r in rows), default=0.0)
        v, n = s.vpn.state(), s.numbers(1)
        return {"members": sum(float(r.get("last") or 0) > last - 1800 for r in rows), "at": last, "watch": bool(s.setting("watch")), "filter": bool(s.filter.where), "asked": n["asked"], "blocked": n["blocked"], "vpn": bool(v.get("on")) if v else None}

    def work(self) -> Optional[dict]:
        """What runs in the background.

        Returns:
            Optional[dict]: Jobs, workflows and whether everything is stopped.
        """
        p = getattr(self.ui, "platform", None)
        if p is None:
            return None
        flows = p.workflows.all()
        return {"stopped": p.policy.stopped, "waiting": p._ready(), "jobs": [{k: j.get(k) for k in ("id", "title", "state", "error", "ended", "made")} for j in p.jobs.list(most=8)], "workflows": len(flows), "on": sum(bool(w.get("approved")) and not w.get("off") for w in flows.values())}

    def latest(self) -> list[dict]:
        """The last things that happened.

        Returns:
            list[dict]: ``text``, ``module`` and ``at``.
        """
        ui = self.ui
        out = [{"text": str(r.get("query") or "")[:160], "module": ui._module_of(r.get("intent") or "chat"), "at": ui._iso_utc(r.get("pushed_at"))} for r in ui.memory.db.get_recent_interactions(8)]
        out += [{"text": str(e.get("text") or "")[:160], "module": e.get("module") or "hestia", "at": e.get("ts")} for e in ui.live_hub.recent(8, ("reminder", "notification"))]
        return sorted(out, key=lambda r: str(r["at"] or ""), reverse=True)[:8]

    def attention(self, d: dict) -> list[dict]:
        """What you should look at, the worst first.

        Args:
            d (dict): The rest of the page.

        Returns:
            list[dict]: ``text``, ``level`` (``bad`` or ``look``) and ``href``.
        """
        out, now = [], time.time()

        def add(level: str, text: str, href: str) -> None:
            """One more.

            Args:
                level (str): ``bad`` or ``look``.
                text (str): The words.
                href (str): Where to go.
            """
            out.append({"level": level, "text": text, "href": href})
        w, day, c = d.get("work") or {}, d.get("day") or {}, d.get("computer") or {}
        if w.get("stopped"):
            add("bad", "Everything is stopped. Hestia changes nothing until you let it go on.", "/work")
        p = day.get("protection") or {}
        if p.get("filter") == "broken":
            add("bad", "The ad and telemetry filter should run but doesn't. Devices that depend on it may have no internet.", "/soteria")
        for r in p.get("scores") or []:
            if r["score"] < 50:
                add("look", f"{r['name']} is poorly protected: {r['score']} of 100.", "/soteria")
        for x in d.get("devices") or []:
            i = x["info"]
            if x["online"] and i.get("battery") is not None and i["battery"] < 20 and not i.get("charging"):
                add("look", f"{x['name']} is at {i['battery']:.0f}% and not charging.", "/command#" + x["id"])
            if i.get("days_at") and now - i["days_at"] > 6 * 3600:
                add("look", f"{x['name']} hasn't sent its data for {round((now - i['days_at']) / 3600)} hours. Open Hestia's app there once.", "/command#" + x["id"])
            if x["missing"]:
                add("look", f"{x['name']} may not send {' and '.join([', '.join(x['missing'][:-1]), x['missing'][-1]]) if len(x['missing']) > 1 else x['missing'][0]} yet. Allow it in Hestia's app there.", "/command#" + x["id"])
        if c.get("disk_free_gb") is not None and c["disk_free_gb"] < 10:
            add("bad", f"Only {c['disk_free_gb']} GB is free on this computer.", "/")
        if c.get("battery") is not None and c["battery"] < 20 and not c.get("plugged"):
            add("bad", f"This computer is at {c['battery']}% and not charging. When it goes off, so does Hestia.", "/")
        for j in w.get("jobs") or []:
            if j["state"] == "failed" and now - float(j.get("ended") or 0) < 86400:
                add("look", f"\"{j['title']}\" didn't work" + (f": {str(j['error'])[:120]}" if j.get("error") else "") + ".", "/work")
        if (day.get("house") or {}).get("error"):
            add("look", str(day["house"]["error"]), "/home")
        for h in d.get("checks") or []:
            add("bad" if h["status"] == "error" else "look", f"{h['name'][0].upper() + h['name'][1:]}: {h['detail']}.".replace("..", "."), "/")
        return sorted(out, key=lambda r: r["level"] != "bad")

    def everything(self) -> dict:
        """The whole page.

        Returns:
            dict: Its parts; ``errors`` names those that failed.
        """
        out: dict = {"at": time.time(), "errors": []}
        for name, fn in {"computer": self.computer, "devices": self.devices, "network": self.network, "work": self.work, "latest": self.latest, "modules": self.modules,
                         "day": lambda: self._slow("day", 25, self.day, {}), "checks": lambda: self._slow("checks", 300, self.health, [])}.items():
            try:
                out[name] = fn()
            except Exception:
                logger.exception("The command centre couldn't read %s.", name)
                out["errors"].append(name)
        out["attention"] = self.attention(out)
        return out


def register(ui: Any) -> None:
    """Add the page.

    Args:
        ui (Any): The web UI.
    """
    app, centre = ui.app, Centre(ui)

    @app.route("/command")
    def command_page() -> Any:
        """Serve the command centre page.

        Returns:
            Any: The page.
        """
        return render_template("command.html")

    @app.route("/api/command")
    def command_all() -> Any:
        """Everything on it.

        Returns:
            Any: The state.
        """
        return jsonify({**centre.everything(), "here": not origin(ui)})

    @app.route("/api/services")
    def command_services() -> Any:
        """The services on the internet and how they stand, without any key.

        Returns:
            Any: ``groups`` and ``services``.
        """
        return jsonify({"groups": list(GROUPS), "services": api_hub.overview()})

    @app.route("/api/services/test", methods=["POST"])
    def command_services_test() -> Any:
        """Ask one service a small thing.

        Returns:
            Any: ``ok`` and ``why``.
        """
        sid = str((request.get_json(silent=True) or {}).get("id") or "")
        if sid not in api_hub.BY_ID:
            return jsonify({"error": "No such service"}), 404
        ok, why = api_hub.test(sid)
        return jsonify({"ok": ok, "why": why})

    @app.route("/api/devices/<device>/data")
    def command_device(device: str) -> Any:
        """What a device measured.

        Args:
            device (str): Its id.

        Returns:
            Any: ``days``, ``apps`` over the span, and the battery over the last day.
        """
        if ui.devices is None or ui.devices.get(device) is None:
            return jsonify({"error": "No such device"}), 404
        n = max(1, min(400, int(request.args["days"]) if re.fullmatch(r"\d{1,3}", request.args.get("days", "")) else 30))
        since = (date.today() - timedelta(days=n - 1)).isoformat()
        rows = ui.devices.readings(device, "battery", time.time() - 86400)
        return jsonify({"days": [{"day": k, **v} for k, v in ui.devices.days(device, since).items()], "apps": ui.devices.apps(device, since)[:25], "battery": rows[::max(1, len(rows) // 150)]})
