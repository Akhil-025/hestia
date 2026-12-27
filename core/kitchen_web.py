"""
core/kitchen_web.py

The kitchen page (``/kitchen``) for a phone or tablet beside the stove: the open step in large letters, timers, the
ingredients to tick, the shopping list and what can be cooked. It does what the spoken commands do, through the same code.
"""
from __future__ import annotations

import logging
from typing import Any

from flask import jsonify, render_template, request

from core.device_web import origin
from core.request_origin import request_from

logger = logging.getLogger(__name__)


def register(ui: Any) -> None:
    """Add the page.

    Args:
        ui (Any): The web UI; ``ui.demeter`` is the module.
    """
    app = ui.app

    @app.route("/kitchen")
    def kitchen_page() -> Any:
        """Serve the kitchen page.

        Returns:
            Any: The page.
        """
        return render_template("kitchen.html")

    @app.route("/api/kitchen")
    def kitchen_state() -> Any:
        """Everything the page shows.

        Returns:
            Any: Everything the page shows.
        """
        if ui.demeter is None:
            return jsonify({"error": "Demeter is switched off (demeter.enabled in the config)"}), 404
        with request_from(origin(ui)):
            return jsonify(ui.demeter.state())

    @app.route("/api/kitchen", methods=["POST"])
    def kitchen_do() -> Any:
        """One button.

        Returns:
            Any: What to say, and the new state.
        """
        d, b = ui.demeter, request.get_json(silent=True)
        if d is None:
            return jsonify({"error": "Demeter is switched off (demeter.enabled in the config)"}), 404
        if not isinstance(b, dict):
            return jsonify({"error": "Send JSON"}), 415
        try:
            with request_from(origin(ui)), d.lock:
                say = _do(d, str(b.get("do") or ""), b)
                return jsonify({**say, "state": d.state()})
        except (ValueError, KeyError, TypeError) as exc:
            if not isinstance(exc, ValueError):
                logger.info("The kitchen page asked for something that didn't work.", exc_info=True)
            return jsonify({"error": f"{exc} is missing" if isinstance(exc, KeyError) else str(exc)}), 400


def _do(d: Any, what: str, b: dict) -> dict:
    """Carry out one button.

    Args:
        d (Any): Demeter.
        what (str): The button.
        b (dict): Its details.

    Returns:
        dict: ``say``; and ``confirm`` with the question whether Apollo may log the meal.

    Raises:
        ValueError: When it is unknown or can't be done.
    """
    def told(intent: str, words: str, **more: Any) -> dict:
        """Do what a spoken command would do.

        Args:
            intent (str): The ability.
            words (str): The command.
            **more (Any): Its parts.

        Returns:
            dict: The reply.

        Raises:
            ValueError: With the reply's sentence when it couldn't.
        """
        r = d.handle(intent, {"raw_query": words, **more}, {})
        if (r.get("data") or {}).get("status") in ("cannot", "error", "unreachable"):
            raise ValueError(r["response"])
        return r

    if what == "step":
        return {"say": d.stove.go(int(b["to"]))}
    if what == "timer":
        seconds = float(b["seconds"])
        if not 1 <= seconds <= 86400:
            raise ValueError("A timer runs between a second and a day")
        d.timers.start(seconds, str(b.get("label") or "kitchen")[:60])
        return {"say": "The timer runs."}
    if what == "stop_timer":
        for t in d.timers.list():
            if t.id == int(b["id"]):
                d.timers.cancel(t)
        return {"say": "Stopped."}
    if what == "cook":
        return {"say": told("cook_start", "", w=str(b["title"])[:120], **({"n": int(b["serves"])} if b.get("serves") else {}))["response"]}
    if what == "put_away":
        return {"say": told("cook_finish", "stop cooking", stop="1")["response"]}
    if what == "done":
        r = told("cook_finish", "")
        return {"say": r["response"], **({"confirm": r["confirm_entities"]} if r.get("needs_confirmation") else {})}
    if what == "log":                                             # your yes to the question that "done" asked
        c = b["confirm"]
        return {"say": told("cook_finish", "", **{k: c[k] for k in ("log", "kcal", "protein", "sure")})["response"]}
    if what == "want":
        return {"say": told("shopping_add", "", w=str(b["text"])[:300])["response"]}
    if what == "bought":
        from modules.demeter.pantry_skills import buy
        buy(d, [r for r in d.store.all("shopping") if r["id"] == int(b["id"])])
        return {"say": "In the pantry now."}
    if what == "have":
        return {"say": told("pantry_add", "", any=str(b["text"])[:300])["response"]}
    if what == "gone":
        d.store.drop(int(b["id"])) if any(r["id"] == int(b["id"]) for r in d.store.all("pantry")) else None
        return {"say": "Taken out."}
    if what == "ideas":
        r = told("what_to_cook", "", **({"w": str(b["with"])[:200]} if b.get("with") else {}))
        return {"say": r["response"], "recipes": r["data"].get("recipes") or []}
    raise ValueError("I don't know that button")
