"""
core/soteria_web.py

The Soteria page (``/soteria``) and what it asks for. A button on the page is your yes; the page shows what will happen
first. Changes follow the same rule as in chat: only from this computer or a device you marked as trusted.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from flask import jsonify, render_template, request

from core.device_web import _qr, origin
from core.request_origin import request_from

logger = logging.getLogger(__name__)
_WAIT = 20.0


def register(ui: Any) -> None:
    """Add the page.

    Args:
        ui (Any): The web UI; ``ui.soteria`` is the module.
    """
    app = ui.app

    @app.route("/soteria")
    def soteria_page() -> Any:
        """Serve the Soteria page.

        Returns:
            Any: The page.
        """
        return render_template("soteria.html")

    @app.route("/api/soteria")
    def soteria_all() -> Any:
        """Everything the page shows.

        Returns:
            Any: The state.
        """
        if ui.soteria is None:
            return jsonify({"error": "Soteria is switched off (soteria.enabled in the config)"}), 404
        data = ui.soteria.dashboard_data()
        here = not origin(ui)
        shown = ui.soteria.shown if here and ui.soteria.shown.get("until", 0) > time.time() else {}
        return jsonify({**data, "may_change": here or bool(ui.soteria.config.get("allow_remote_changes")), "steps": ui.soteria.router_steps(),
                        "shown": {"name": shown["name"], "conf": shown["conf"], "qr": _qr(shown["conf"]), "until": shown["until"]} if shown else None})

    @app.route("/api/soteria", methods=["POST"])
    def soteria_do() -> Any:
        """Do what a button says.

        Returns:
            Any: What came of it; ``waiting`` when a question on a screen has to be answered first.
        """
        s, b = ui.soteria, request.get_json(silent=True)
        if s is None:
            return jsonify({"error": "Soteria is switched off (soteria.enabled in the config)"}), 404
        if not isinstance(b, dict):
            return jsonify({"error": "Send JSON"}), 415
        try:
            with request_from(origin(ui)):
                return jsonify(_do(s, str(b.get("do") or ""), b, not origin(ui)))
        except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
            if not isinstance(exc, ValueError):
                logger.info("The Soteria page asked for something that didn't work.", exc_info=True)
            return jsonify({"error": f"{exc} is missing" if isinstance(exc, KeyError) else str(exc) or "That didn't work"}), 400


def _numbers(rows: Any) -> list[int]:
    """Whole numbers from a request.

    Args:
        rows (Any): What was sent.

    Returns:
        list[int]: Whole numbers from a request.
    """
    return [int(x) for x in rows][:200] if isinstance(rows, list) else []


def _do(s: Any, what: str, b: dict, here: bool) -> dict:
    """Carry out one button.

    Args:
        s (Any): Soteria.
        what (str): The button.
        b (dict): Its details.
        here (bool): Whether the request comes from this computer or a trusted device.

    Returns:
        dict: What came of it.

    Raises:
        ValueError: When it isn't allowed or unknown.
    """
    if what == "look":
        return {"report": s.look(str(b["device"]), admin=bool(b.get("full")) and here)}
    if what == "open":                                            # a page of the phone's own settings; you change it there
        d = s.one(str(b["device"]))
        if not d["remote"]:
            raise ValueError("Hestia's app isn't allowed to do that there")
        s._errand(d, {"do": "open", "id": str(b["id"])[:40]}, 20)
        return {"ok": True}
    if what == "network":
        return {"members": s.see_network()[0]}
    if what == "scam":                                            # judged here; nothing is sent and nothing is kept
        from modules.soteria import identity
        from modules.soteria.api_skills import _tricks
        return identity.scam(str(b.get("text") or "")[:5000], _tricks)
    if what == "password":
        from modules.soteria import identity
        if b.get("new"):
            return {"password": identity.invent(b.get("new") == "words")}
        p = str(b.get("password") or "")[:200]
        if not p:
            raise ValueError("Type a password first")
        bits, why = identity.strength(p)
        return {"bits": bits, "why": why, "seen": identity.pwned(p)}
    s.may_change()                                                # everything below changes something

    def slow(work: Any, say: Any) -> dict:
        """Something that may wait for a question on a screen.

        Args:
            work (Any): What to do.
            say (Any): Turns its result into words for later.

        Returns:
            dict: ``result``, or ``waiting``.
        """
        out = s.in_time(work, say, _WAIT)
        return {"waiting": True} if out is None else {"result": out}
    if what == "fix":
        ids = [str(i) for i in b["ids"]][:100] if isinstance(b.get("ids"), list) else []
        return slow(lambda: s.change(str(b["device"]), ids), lambda rows: f"{sum(bool(r.get('ok')) for r in rows)} of {len(rows)} security changes are in force.")
    if what == "undo":
        return slow(lambda: s.undo(_numbers(b.get("numbers"))), lambda rows: f"{sum(r['done'] for r in rows)} of {len(rows)} security changes are put back.")
    if what == "tick":
        return {"row": s.tick(str(b["device"]), str(b["id"]), bool(b.get("done", True)))}
    if what == "filter":
        if b.get("on"):
            return slow(s.begin_filter, lambda r: f"The filter runs and blocks {r['size']:,} sites. The Soteria page shows how to set the router.")
        s.filter_off()
        return {"ok": True}
    if what == "pause":
        s.filter.paused = time.time() + 60 * max(0, min(120, int(b.get("minutes") or 0)))
        s.filter._forget()
        return {"ok": True}
    if what == "site":
        if b.get("rule") not in ("allow", "block", "forget"):
            raise ValueError("Choose allow, block or forget")
        return {"site": s.rule(b["rule"], str(b["site"]))}
    if what == "member":
        d = s.find_member(str(b["mac"]))
        if "label" in b:
            old = s.store.one("member", d["mac"]) or {}
            s.store.put("member", d["mac"], **{**{k: v for k, v in old.items() if k not in ("id", "name", "made", "changed")}, "label": " ".join(str(b["label"]).split())[:40]})
        for k in ("cut", "free"):
            if k in b:
                s.device_rule(k, d["mac"], bool(b[k]))
        return {"ok": True}
    if what == "watch":
        s.set("watch", bool(b.get("on")))
        return {"ok": True}
    if what == "vpn":
        if b.get("on"):
            return slow(lambda: s.begin_vpn(str(b.get("address") or "").strip()), lambda at: f"Your private network runs at {at}.")
        return slow(lambda: s.vpn.switch(False) or True, lambda _: "Your private network is off.")
    if what == "vpn_device":
        return slow(lambda: s.vpn_device(str(b["name"]), bool(b.get("everything")), bool(b.get("out"))), lambda _: "The private network knows about the change.")
    if what == "bubble":
        from modules.soteria.fortress_skills import raise_level
        level, minutes = str(b.get("level") or ""), max(0.0, min(1440.0, float(b.get("minutes") or 0)))
        if b.get("keep"):
            return slow(lambda: bool(s.bubble.keep()), lambda _: "Kept until you open it.")
        if not level:
            return slow(lambda: (s.bubble.open(), s.set("bubble", ""), True)[-1], lambda _: "The firewall is as it was before.")
        trial = level in ("tunnel", "lockdown") and not minutes
        return slow(lambda: bool(raise_level(s, level, minutes or (5 if trial else 0), trial)), lambda _: "The level is up.")
    if what == "guard":
        ids = [str(i) for i in b["ids"]][:10] if isinstance(b.get("ids"), list) else []
        if b.get("on"):
            return {"notes": s.post(ids)}
        s.dismiss(ids)
        return {"ok": True}
    if what == "frozen":
        return {"names": s.frozen(bool(b.get("end")))}
    if what == "mail":
        from modules.soteria import identity
        mail = str(b.get("mail") or "").strip().lower()
        if b.get("off"):
            old = s.store.one("mail", mail)
            if old:
                s.store.drop(old["id"])
            return {"ok": True}
        rows = identity.leaks(mail)
        s.store.put("mail", mail, known=sorted({r["name"] for r in rows}))
        return {"leaks": rows[:40]}
    if what == "box":
        return slow(s.box_copy, lambda r: f"{r['new']} files copied into the safe box.")
    if what == "family":
        return {"bad": s.family_set(str(b["mac"]), {})}
    if what == "release":
        return {"file": s.quarantine.back(int(b["id"]))["path"]}
    raise ValueError("There is no such button")
