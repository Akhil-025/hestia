"""
core/health_web.py

Apollo's page (``/apollo``): first aid that also opens without the internet, a beat for CPR, guided breathing, your vital
signs with their course, today's medicines and how you are doing. It uses the same code as the spoken commands.
"""
from __future__ import annotations

import logging
from datetime import date
from typing import Any

from flask import jsonify, render_template, request

from core.device_web import origin
from core.request_origin import request_from

logger = logging.getLogger(__name__)


def register(ui: Any) -> None:
    """Add the page.

    Args:
        ui (Any): The web UI; ``ui.apollo`` is the module.
    """
    app = ui.app

    @app.route("/apollo")
    def apollo_page() -> Any:
        """The page, with the first aid inside it so that it works offline.

        Returns:
            Any: The page, with the first aid inside it so that it works offline.
        """
        from modules.apollo import aid, mind_skills
        return render_template("apollo.html", aid=[{"id": a[0], "title": a[1], "call": a[3], "steps": list(a[4]), "never": a[5]} for a in aid.AID],
                               breaths=[{"name": b[0], "seconds": list(b[2]), "rounds": b[3], "what": b[4]} for b in mind_skills.BREATHS], numbers={"emergency": aid.EMERGENCY, "ambulance": aid.AMBULANCE, "poison": aid.POISON, "mind": aid.MIND})

    @app.route("/api/apollo/room")
    def apollo_state() -> Any:
        """Everything the page shows.

        Returns:
            Any: Everything the page shows.
        """
        if ui.apollo is None:
            return jsonify({"error": "Apollo is switched off"}), 404
        with request_from(origin(ui)):
            return jsonify(state(ui.apollo))

    @app.route("/api/apollo/room", methods=["POST"])
    def apollo_do() -> Any:
        """One button: a measurement or a dose.

        Returns:
            Any: What to say, and the new state.
        """
        b = request.get_json(silent=True)
        if ui.apollo is None:
            return jsonify({"error": "Apollo is switched off"}), 404
        if not isinstance(b, dict):
            return jsonify({"error": "Send JSON"}), 415
        try:
            with request_from(origin(ui)):
                return jsonify({**_do(ui.apollo, str(b.get("do") or ""), b), "state": state(ui.apollo)})
        except (ValueError, KeyError, TypeError) as exc:
            if not isinstance(exc, ValueError):
                logger.info("The health page asked for something that didn't work.", exc_info=True)
            return jsonify({"error": f"{exc} is missing" if isinstance(exc, KeyError) else str(exc)}), 400


def state(ap: Any) -> dict:
    """What the page shows.

    Args:
        ap (Any): Apollo.

    Returns:
        dict: Areas, vital signs with 60 days, and today's medicines.
    """
    from modules.apollo import body
    from modules.apollo.care_skills import file_
    from modules.apollo.life_skills import overview
    f, today = file_(), date.today().isoformat()
    vitals = []
    for key, v in body.VITALS.items():
        rows = body.readings(key, days=60)
        if rows:
            last = rows[-1]
            vitals.append({"key": key, "title": v.title, "unit": v.unit, "last": last["value"], "low": last.get("low"), "day": last["day"], "level": body.judge(key, last)[0], "points": [[r["day"], r["value"], r.get("low")] for r in rows]})
    done = {(d["name"].lower(), d["at"]) for d in f.all("dose") if d["day"] == today}
    meds = [{"name": r["name"], "dose": r["dose"], "time": t, "taken": (r["name"].lower(), t) in done} for r in f.all("medicine") if r.get("on", True) for t in r["times"]]
    return {"areas": overview(ap), "vitals": vitals, "medicines": sorted(meds, key=lambda x: x["time"]), "can": [{"key": k, "title": v.title, "unit": v.unit} for k, v in body.VITALS.items()]}


def _do(ap: Any, what: str, b: dict) -> dict:
    """Carry out one button.

    Args:
        ap (Any): Apollo.
        what (str): The button.
        b (dict): Its details.

    Returns:
        dict: ``say`` and ``level``.

    Raises:
        ValueError: When it is unknown or a figure can't be right.
    """
    if what == "measure":
        from modules.apollo.body import VITALS
        from modules.apollo.vital_skills import vital_log
        v = VITALS[str(b["key"])]
        parts = {"k": v.title, "v": str(float(b["value"])), **({"v2": str(float(b["low"]))} if b.get("low") not in (None, "") else {}), **({"t": str(b["when"])[:30]} if b.get("when") else {})}
        words, data = vital_log(ap, "", parts)
        return {"say": words, "level": data["level"]}
    if what == "took":
        from modules.apollo.care_skills import file_
        name, at = str(b["name"]), str(b["time"])
        f, today = file_(), date.today().isoformat()
        r = next((r for r in f.all("medicine", name) if r.get("on", True) and at in r["times"]), None)
        if r is None:
            raise ValueError("I don't know that medicine")
        old = next((d for d in f.all("dose", r["name"]) if d["day"] == today and d["at"] == at), None)
        step = r.get("each") or 1
        if old:                                                   # a second press takes the tick back
            f.drop(old["id"])
        else:
            from datetime import datetime
            f.add("dose", r["name"], day=today, at=at, clock=f"{datetime.now():%H:%M}")
        if r.get("stock") is not None:
            f.change(r["id"], stock=max(0, r["stock"] + (step if old else -step)))
        return {"say": "Taken back." if old else "Noted.", "level": 0}
    raise ValueError("I don't know that button")
