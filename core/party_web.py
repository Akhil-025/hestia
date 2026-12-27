"""
core/party_web.py

The party on the web. ``/party`` is the host's page, ``/party/screen`` the big screen, and ``/play`` what guests open on their
phones. Guests have no key of Hestia: while the room is open, the code lets them reach ``/play`` and ``/api/play`` and nothing
else (``core/device_web.gate`` asks ``guest_may``). When the room is closed these addresses are closed too.

The rules, the secrets and the points are in ``modules/dionysus/arcade.py``.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from flask import jsonify, render_template, request

from core.device_web import _address, _qr, origin
from core.request_origin import request_from

logger = logging.getLogger(__name__)
_GUEST = {"/play": ("GET", "HEAD"), "/api/play": ("GET", "HEAD", "POST"), "/api/play/join": ("POST",)}
_BIG = 64 * 1024                                                 # the most a guest may send at once


def room_of(ui: Any) -> Optional[Any]:
    """The open room.

    Args:
        ui (Any): The web UI.

    Returns:
        Optional[Any]: The room, or None.
    """
    r = getattr(ui.dionysus, "room", None) if ui.dionysus is not None else None
    return None if r is None or r.over else r


def guest_may(ui: Any, path: str, method: str) -> bool:
    """Whether somebody without a key may open an address now.

    Args:
        ui (Any): The web UI.
        path (str): The address.
        method (str): What the guest wants to do.

    Returns:
        bool: Only for the guests' page and only while the room is open.
    """
    return method in _GUEST.get(path, ()) and room_of(ui) is not None


def _slim(state: dict) -> dict:
    """Leave out the lines of a drawing that the page has already.

    Args:
        state (dict): What somebody may see.

    Returns:
        dict: The same, with ``from`` when lines were left out.
    """
    g = state.get("game") or {}
    if "strokes" in g and request.args.get("canvas", type=int) == g["canvas"]:
        g["from"] = max(0, request.args.get("lines", 0, type=int))
        g["strokes"] = g["strokes"][g["from"]:]
    return state


def register(ui: Any) -> None:
    """Add the pages.

    Args:
        ui (Any): The web UI; ``ui.dionysus`` is the module.
    """
    app = ui.app

    @app.route("/play")
    def play_page() -> Any:
        """The guests' page.

        Returns:
            Any: The page; it can't be framed by another site.
        """
        return render_template("play.html"), 200, {"X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"}

    @app.route("/api/play/join", methods=["POST"])
    def play_join() -> Any:
        """Enter with the code and a name.

        Returns:
            Any: The player's key.
        """
        r, b = room_of(ui), request.get_json(silent=True)
        if r is None:
            return jsonify({"error": "The party room is closed"}), 404
        if not isinstance(b, dict) or (request.content_length or 0) > _BIG:
            return jsonify({"error": "Send JSON"}), 415
        try:
            _, key = r.join(str(b.get("code") or ""), str(b.get("name") or ""), request.remote_addr or "")
            return jsonify({"key": key})
        except PermissionError as exc:
            return jsonify({"error": str(exc)}), 403
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/play", methods=["GET", "POST"])
    def play() -> Any:
        """What a player sees, and what a player presses.

        Returns:
            Any: The state.
        """
        r = room_of(ui)
        if r is None:
            return jsonify({"error": "The party room is closed", "gone": True}), 404
        pid = r.who(request.headers.get("X-Play") or "")
        if not pid:
            return jsonify({"error": "Enter the code first", "gone": True}), 403
        if request.method == "POST":
            b = request.get_json(silent=True) if (request.content_length or 0) <= _BIG else None
            if not isinstance(b, dict):
                return jsonify({"error": "Send JSON"}), 415
            try:
                if b.get("do") == "leave":
                    r.leave(pid)
                    return jsonify({"gone": True})
                r.act(pid, b)
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400
        return jsonify(_slim(r.state(pid)))

    @app.route("/party")
    def party_page() -> Any:
        """The host's page.

        Returns:
            Any: The host's page.
        """
        return render_template("party.html")

    @app.route("/party/screen")
    def party_screen() -> Any:
        """The big screen.

        Returns:
            Any: The page.
        """
        return render_template("party_screen.html")

    @app.route("/api/party/screen")
    def party_screen_state() -> Any:
        """What the big screen shows: no secrets, for everybody looks at it.

        Returns:
            Any: The state, with the address and the QR code.
        """
        return jsonify(_open(ui, host=False))

    @app.route("/api/party", methods=["GET", "POST"])
    def party() -> Any:
        """What the host sees and presses.

        Returns:
            Any: The state.
        """
        d = ui.dionysus
        if d is None:
            return jsonify({"error": "Dionysus is switched off (dionysus.enabled in the config)"}), 404
        if request.method == "POST":
            b = request.get_json(silent=True)
            if not isinstance(b, dict):
                return jsonify({"error": "Send JSON"}), 415
            try:
                with request_from(origin(ui)):
                    _do(d, b)
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400
        return jsonify(_open(ui, host=True))


def _open(ui: Any, host: bool) -> dict:
    """The state of the room for the host or the big screen.

    Args:
        ui (Any): The web UI.
        host (bool): Whether the host asks.

    Returns:
        dict: ``open`` and what is in it.
    """
    r = room_of(ui)
    if r is None:
        return {"open": False}
    at = (_address(ui) if ui.devices is not None else request.host_url.rstrip("/")) + "/play"
    # A phone's camera opens the page with the code filled in; the part behind # is never sent over the net.
    more = {} if request.args.get("qr") == r.code else {"qr": _qr(f"{at}#{r.code}")}
    return {"open": True, "address": at, "reachable": not at.startswith(("http://127.", "http://localhost")), **more, **_slim(r.state(host=host))}


def _do(d: Any, b: dict) -> None:
    """Carry out a button of the host.

    Args:
        d (Any): Dionysus.
        b (dict): ``do`` and its details.

    Raises:
        ValueError: When it can't be done now.
    """
    what = b.get("do")
    if what == "open":
        if b.get("sure") is not True:
            raise ValueError("Opening the room lets guests in; the page has to ask you first")
        d.open_room()
        return
    r = d.room
    if r is None or r.over:
        raise ValueError("The party room is closed")
    if what == "close":
        d.room = None
    elif what == "play":
        d.begin_game(str(b.get("game") or ""), str(b.get("about") or ""))
    elif what == "tv":
        d.show_party()
    else:
        with r.lock:
            if what == "stop":
                r.stop()
            elif what == "lock":
                r.locked = bool(b.get("on"))
            elif what == "out":
                r.leave(str(b.get("player") or ""))
            elif what == "played":
                r.songs = [s for s in r.songs if s["id"] != b.get("song")]
            elif what == "next" and r.game:
                if not b.get("seq") or b["seq"] == r.seq or b.get("phase") == r.game.phase:    # not twice, when the time ran out in the same moment
                    r.game.next()
            elif what == "host" and r.game:
                r.game.host(b)
            r.touch()
