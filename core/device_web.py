"""
core/device_web.py

The web side of the device hub (``core/devices.py``): who may open what, the pages for joining, for managing devices and
for a TV, and the addresses the companion and phone automations talk to.

What each kind of key opens is decided in one place, ``gate``:

* no key            the pages for joining and the page a TV starts on
* ``tv``            ``/tv`` and ``/api/tv/...``
* ``sync``, ``ask`` ``/api/device/...`` (``ask`` may also put questions)
* ``owner``         everything
"""
from __future__ import annotations

import io
import logging
import re
import time
from pathlib import Path
from typing import Any, Optional

from flask import Response, g, jsonify, make_response, redirect, render_template, request, send_file, send_from_directory

from core.device_words import KINDS
from core.devices import ACTIONS, CODE_SECONDS, SCOPES, Device, DeviceHub, shown_code
from core.phone_actions import EVERYTHING, LINKS
from core.wake_phrase import woke
from core.request_origin import Asker, request_from, web_origin

logger = logging.getLogger(__name__)

COOKIE = "hestia_device"
#: Needs no key: nothing here says anything about you. Joining is limited by the hub.
_OPEN = frozenset({"/mcp", "/join", "/tv", "/sw.js", "/manifest.webmanifest", "/companion.py", "/hestia.apk", "/api/devices/join", "/api/tv/begin", "/api/tv/finish"})
#: Errands that lose unsaved work or stop a computer; the page asks first and Hestia asks in chat.
POWER = frozenset({"shutdown", "restart", "sleep"})


def is_local(ui: Any) -> bool:
    """Whether a request comes from a browser on this computer, not through a tunnel or a borrowed name.

    Args:
        ui (Any): The web UI.

    Returns:
        bool: True if so.
    """
    host = re.sub(r":\d+$", "", request.host or "").strip("[]").lower()
    return not web_origin(request.remote_addr, request.headers) and host in ("127.0.0.1", "localhost", "::1", str(ui.host).lower())


def who(ui: Any) -> Optional[Device]:
    """The device whose key came with this request.

    Args:
        ui (Any): The web UI.

    Returns:
        Optional[Device]: The device, or None.
    """
    if ui.devices is None:
        return None
    if "device" not in g:
        head = request.headers.get("Authorization", "")
        token = head[7:].strip() if head.lower().startswith("bearer ") else request.headers.get("X-Hestia-Device") or request.cookies.get(COOKIE) or ""
        g.device = ui.devices.authenticate(token)
        g.by_cookie = g.device is not None and not head and not request.headers.get("X-Hestia-Device")
    return g.device


def origin(ui: Any) -> str:
    """Where a request counts as coming from.

    Args:
        ui (Any): The web UI.

    Returns:
        str: ``web`` for another device; empty for this computer and for a device you trust like it.
    """
    d = who(ui)
    return "" if d is not None and d.trusted else "web" if d is not None and d.scope != "owner" else web_origin(request.remote_addr, request.headers)


def phone_of(ui: Any) -> Optional[Asker]:
    """The phone or tablet that asks, with what it can do by itself.

    Args:
        ui (Any): The web UI.

    Returns:
        Optional[Asker]: The phone; None for a computer.
    """
    d = who(ui)
    if d is not None and d.info.get("voice") == "android":
        return Asker(EVERYTHING, contacts=True, device=d.id)
    kind = d.kind if d is not None else guess(request.headers.get("User-Agent", ""))[0]
    return Asker(LINKS) if kind in ("phone", "tablet") else None


def gate(ui: Any) -> Any:
    """Decide what a request with a device's key, or with none, may open.

    Args:
        ui (Any): The web UI.

    Returns:
        Any: True to let it in, a response to refuse it, or None when the other ways to sign in decide.
    """
    path = request.path
    if ui.devices is None:
        return None
    if path in _OPEN:
        if request.method not in ("GET", "HEAD") and request.headers.get("Origin") and not ui._origin_ok():
            return jsonify({"error": "Cross-origin request refused"}), 403
        return True
    from core.party_web import guest_may
    if guest_may(ui, path, request.method):                       # guests of a party that is open; the code is checked there
        if request.method not in ("GET", "HEAD") and request.headers.get("Origin") and not ui._origin_ok():
            return jsonify({"error": "Cross-origin request refused"}), 403
        return True
    d = who(ui)
    if d is None:
        return None
    if g.by_cookie and request.method not in ui._SAFE_METHODS and not ui._origin_ok():
        return jsonify({"error": "Cross-origin request refused"}), 403
    if d.scope == "owner":
        return True
    if path.startswith("/api/tv/" if d.scope == "tv" else "/api/device/"):
        return True
    if d.scope == "tv" and path in ("/party/screen", "/api/party/screen"):
        return True
    if d.scope == "tv" and not path.startswith("/api/"):
        return redirect("/tv")
    return jsonify({"error": "This device may not do that"}), 403


def guess(agent: str) -> tuple[str, str, str]:
    """What a browser runs on.

    Args:
        agent (str): Its User-Agent.

    Returns:
        tuple[str, str, str]: Kind, system and a name to start with.
    """
    a = agent or ""
    for rx, kind, system, name in (
            (r"SMART-TV|SmartTV|Tizen|Web0S|webOS|BRAVIA|AFT\w|GoogleTV|Android TV|AppleTV|CrKey|Roku|HbbTV", "tv", "TV", "TV"), (r"iPhone|iPod", "phone", "iOS", "iPhone"), (r"iPad", "tablet", "iPadOS", "iPad"),
            (r"Android.*Mobile", "phone", "Android", "Phone"), (r"Android", "tablet", "Android", "Tablet"), (r"Windows", "laptop", "Windows", "Windows computer"),
            (r"Macintosh", "laptop", "macOS", "Mac"), (r"CrOS", "laptop", "ChromeOS", "Chromebook"), (r"Linux", "desktop", "Linux", "Linux computer")):
        if re.search(rx, a, re.I):
            return kind, system, name
    return "other", "", "Device"


def _address(ui: Any) -> str:
    """The address other devices should use.

    Args:
        ui (Any): The web UI.

    Returns:
        str: ``devices.address`` from the config, the name this request used, or this computer's address at home.
    """
    fixed = str(ui.devices.config.get("address") or "").rstrip("/")
    if fixed:
        return fixed
    if not is_local(ui):
        secure = request.is_secure or request.headers.get("X-Forwarded-Proto", "") == "https"
        return f"{'https' if secure else 'http'}://{request.host}"
    return f"http://{home_address()}:{ui.port}"


def home_address() -> str:
    """This computer's address in the home network.

    Returns:
        str: The address; 127.0.0.1 without a network.
    """
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))                    # sends nothing; it only picks the way out
            return str(s.getsockname()[0])
    except OSError:
        return "127.0.0.1"


def _qr(text: str) -> str:
    """A QR code as SVG.

    Args:
        text (str): What it holds.

    Returns:
        str: The picture; empty when ``segno`` isn't installed.
    """
    try:
        import segno
    except ImportError:
        return ""
    out = io.BytesIO()
    segno.make(text, error="m").save(out, kind="svg", scale=5, border=2, dark="#1f3b3d", light="#ffffff", xmldecl=False, svgns=True)
    return out.getvalue().decode()


def _let_in(ui: Any, d: Device, token: str) -> Response:
    """Give a browser its key as a cookie that scripts can't read.

    Args:
        ui (Any): The web UI.
        d (Device): The device.
        token (str): Its key.

    Returns:
        Response: The answer.
    """
    r = make_response(jsonify({"ok": True, "id": d.id, "name": d.name, "go": "/tv" if d.scope == "tv" else "/"}))
    secure = request.is_secure or request.headers.get("X-Forwarded-Proto", "") == "https"
    r.set_cookie(COOKIE, token, max_age=400 * 86400, httponly=True, samesite="Lax", secure=secure or ui._cookie_secure, path="/")
    return r


def _seconds(default: float) -> float:
    """How long a request is willing to wait.

    Args:
        default (float): When it doesn't say.

    Returns:
        float: Between 0 and 40 seconds.
    """
    try:
        return max(0.0, min(40.0, float(request.args.get("wait", default))))
    except ValueError:
        return default


def _register_install_assets(app: Any) -> None:
    """Serve the files a phone needs to install the page as an app.

    Args:
        app (Any): The Flask app.
    """
    @app.route("/sw.js")
    def device_sw() -> Any:
        """The service worker, from the root so that it covers every page.

        Returns:
            Any: The script.
        """
        r = send_from_directory(app.static_folder, "sw.js", mimetype="text/javascript")
        r.headers["Cache-Control"] = "no-cache"
        return r

    @app.route("/manifest.webmanifest")
    def device_manifest() -> Any:
        """What a phone needs to install the page as an app.

        Returns:
            Any: What a phone needs to install the page as an app.
        """
        return send_from_directory(app.static_folder, "manifest.json", mimetype="application/manifest+json")



def register(ui: Any) -> None:
    """Add every page and address to the web UI.

    Args:
        ui (Any): The web UI, with ``devices`` set.
    """
    app = ui.app
    _register_install_assets(app)
    @app.route("/companion.py")
    def device_companion() -> Any:
        """The program for another computer. It holds no secret.

        Returns:
            Any: The file.
        """
        return send_file(Path(app.root_path) / "companion" / "hestia_companion.py", mimetype="text/x-python", as_attachment=True, download_name="hestia_companion.py")

    @app.route("/hestia.apk")
    def device_apk() -> Any:
        """Hestia's Android app.

        Returns:
            Any: The file.
        """
        p = Path(app.root_path) / "companion" / "android" / "hestia.apk"
        return send_file(p, mimetype="application/vnd.android.package-archive", as_attachment=True, download_name="hestia.apk") if p.exists() else (jsonify({"error": "Build it first: companion/android/build.sh"}), 404)

    if ui.devices is None:
        return
    hub: DeviceHub = ui.devices

    # -- joining --------------------------------------------------------------------------
    @app.route("/join")
    def device_join_page() -> Any:
        """The page where a new device enters its code.

        Returns:
            Any: The page where a new device enters its code.
        """
        kind, system, name = guess(request.headers.get("User-Agent", ""))
        return render_template("join.html", kind=kind, system=system, name=name, password=ui.auth.enabled)

    @app.route("/api/devices/join", methods=["POST"])
    def device_join() -> Any:
        """Swap a code for a key.

        Returns:
            Any: A cookie for a browser; the key itself for the companion or an automation.
        """
        b = request.get_json(silent=True) or {}
        kind, system, name = guess(request.headers.get("User-Agent", ""))
        try:
            d, token = hub.claim(str(b.get("code") or ""), str(b.get("name") or name), str(b.get("kind") or kind), str(b.get("platform") or system), request.remote_addr or "")
        except PermissionError as exc:
            return jsonify({"error": str(exc)}), 403
        hub.tell(f"{d.name} is now connected to Hestia. If that wasn't you, remove it on the Devices page.")
        if d.scope in ("sync", "ask"):
            return jsonify({"ok": True, "id": d.id, "name": d.name, "scope": d.scope, "key": token})
        return _let_in(ui, d, token)

    @app.route("/api/devices/code", methods=["POST"])
    def device_code() -> Any:
        """Make a code for a new device.

        Returns:
            Any: The code, the address to open and a QR code.
        """
        b = request.get_json(silent=True) or {}
        scope = str(b.get("scope") or "owner")
        if scope not in SCOPES or scope == "tv":
            return jsonify({"error": "Choose owner, sync or ask"}), 400
        code, base = shown_code(hub.new_code(scope, str(b.get("name") or "")[:40])), _address(ui)
        link = f"{base}/join#{code}"
        reach = ui.host not in ui._LOOPBACK_HOSTS or not is_local(ui) or bool(hub.config.get("address"))
        return jsonify({"code": code, "link": link, "address": base, "qr": _qr(link) if scope == "owner" else "", "seconds": CODE_SECONDS, "https": base.startswith("https"), "reachable": reach})

    # -- your devices -----------------------------------------------------------------------
    @app.route("/devices")
    def device_page() -> Any:
        """The page with all devices.

        Returns:
            Any: The page with all devices.
        """
        return render_template("devices.html")

    @app.route("/api/devices")
    def device_list() -> Any:
        """Every device.

        Returns:
            Any: The devices and which one is asking.
        """
        now, d = time.time(), who(ui)
        return jsonify({"me": d.id if d else "", "here": d is None and is_local(ui), "devices": [x.public(now) for x in hub.devices()]})

    @app.route("/api/devices/<device>", methods=["POST", "DELETE"])
    def device_change(device: str) -> Any:
        """Rename a device, switch its notifications, or take its key away.

        Args:
            device (str): Its id.

        Returns:
            Any: Whether it worked.
        """
        if request.method == "DELETE":
            return (jsonify({"ok": True}), 200) if hub.remove(device) else (jsonify({"error": "No such device"}), 404)
        b = request.get_json(silent=True) or {}
        if hub.get(device) is None:
            return jsonify({"error": "No such device"}), 404
        if "trusted" in b:
            if who(ui) is not None or not is_local(ui):         # a device can't promote itself or another one
                return jsonify({"error": "Only the computer Hestia runs on can allow this. Open the Devices page there."}), 403
            hub.update(device, info={"trusted": bool(b["trusted"])})
        hub.update(device, name=str(b["name"]) if b.get("name") else None, notify=bool(b["notify"]) if "notify" in b else None, kind=str(b["kind"]) if b.get("kind") else None)
        return jsonify({"ok": True})

    @app.route("/api/devices/tv", methods=["POST"])
    def device_tv() -> Any:
        """Let the TV that shows this code join.

        Returns:
            Any: Whether a TV was waiting.
        """
        b = request.get_json(silent=True) or {}
        if not hub.approve_screen(str(b.get("code") or ""), str(b.get("name") or "TV")[:40]):
            return jsonify({"error": "No TV is showing that code. Open the TV page there and try again."}), 404
        return jsonify({"ok": True})

    @app.route("/api/devices/<device>/do", methods=["POST"])
    def device_do(device: str) -> Any:
        """Give a device an errand.

        Args:
            device (str): Its id.

        Returns:
            Any: What came of it.
        """
        d, b = hub.get(device), request.get_json(silent=True) or {}
        action = str(b.get("action") or "")
        if d is None:
            return jsonify({"error": "No such device"}), 404
        if action in ("notify", "ring") and not d.companion:
            sent = hub.notify(str(b.get("text") or "Here I am"), only=d, ring=action == "ring", urgent=True)
            return jsonify({"state": "done" if sent else "failed", "result": {} if sent else {"text": f"{d.name} hasn't turned on notifications"}})
        if action not in ACTIONS or action in ("put", "index"):
            return jsonify({"error": "Unknown errand"}), 400
        args = {k: str(b[k])[:20000] for k in ("text", "url", "path", "level") if b.get(k) is not None}
        try:
            return jsonify(hub.ask(d, action, args))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/me", methods=["GET", "POST"])
    def device_me() -> Any:
        """A page says that it is in use and what it can measure.

        Returns:
            Any: Which device this is.
        """
        d = who(ui)
        if d is None:
            return jsonify({"id": "", "push": hub.push is not None})
        if request.method == "POST":
            b = request.get_json(silent=True) or {}
            if b.pop("active", False):
                hub.update(d.id, info={"active": time.time()})
            hub.report(d, {k: v for k, v in b.items() if k not in ("companion", "actions")})
        return jsonify({"id": d.id, "name": d.name, "kind": d.kind, "push": hub.push is not None, "subscribed": bool(d.push)})

    # -- notifications ------------------------------------------------------------------------
    @app.route("/api/push", methods=["GET", "POST", "DELETE"])
    def device_push() -> Any:
        """Turn notifications on or off for the browser that asks.

        Returns:
            Any: The key to subscribe with, or whether it worked.
        """
        if hub.push is None:
            return jsonify({"error": "Notifications are off (devices.push)"}), 503
        if request.method == "GET":
            return jsonify({"key": hub.push.public})
        d = who(ui)
        if d is None:
            return jsonify({"error": "Connect this browser as a device first (Devices page)"}), 409
        if request.method == "DELETE":
            hub.update(d.id, push={})
            return jsonify({"ok": True})
        b = request.get_json(silent=True) or {}
        keys = b.get("keys") or {}
        if not hub.push.allowed(str(b.get("endpoint") or "")) or not all(isinstance(keys.get(k), str) and len(keys[k]) < 200 for k in ("p256dh", "auth")):
            return jsonify({"error": "That is not a browser's push service"}), 400
        hub.update(d.id, push={"endpoint": str(b["endpoint"])[:1000], "keys": {k: keys[k] for k in ("p256dh", "auth")}}, notify=True)
        sent = hub.notify("Notifications work on this device.", only=hub.get(d.id))
        return jsonify({"ok": True, "tested": bool(sent)})

    # -- handing things over --------------------------------------------------------------------
    @app.route("/api/drops", methods=["GET", "POST"])
    def device_drops() -> Any:
        """The shared shelf: texts, links, photos and files from any device.

        Returns:
            Any: The items, or the new one.
        """
        d = who(ui)
        if request.method == "GET":
            names = {x.id: x.name for x in hub.devices()}
            return jsonify([{**{k: v for k, v in r.items() if k != "file"}, "has_file": bool(r["file"]), "source": names.get(r["source"], "Hestia"), "target": names.get(r["target"], "")} for r in hub.drops()])
        made = _take(hub, d.id if d else "hestia", request.form.get("target") or (request.get_json(silent=True) or {}).get("target") or "")
        return made if isinstance(made, tuple) else jsonify(made)

    @app.route("/api/drops/<int:number>", methods=["DELETE"])
    def device_drop_gone(number: int) -> Any:
        """Delete an item from the shelf.

        Args:
            number (int): The item.

        Returns:
            Any: Whether it existed.
        """
        return jsonify({"ok": hub.forget_drop(number)})

    @app.route("/api/drops/<int:number>/file")
    @app.route("/api/device/file/<int:number>")
    def device_drop_file(number: int) -> Any:
        """Download an item.

        Args:
            number (int): The item.

        Returns:
            Any: The file, always as a download.
        """
        p = hub.drop_file(number, who(ui))
        if p is None:
            return jsonify({"error": "No such file"}), 404
        r = send_file(p.resolve(), as_attachment=True, download_name=p.name)
        r.headers["X-Content-Type-Options"] = "nosniff"
        return r

    @app.route("/share", methods=["POST"])
    def device_share() -> Any:
        """Something shared to the installed app from another app.

        Returns:
            Any: Back to the shelf.
        """
        d = who(ui)
        made = _take(hub, d.id if d else "hestia", "")
        return made if isinstance(made, tuple) else redirect("/devices#shelf", code=303)

    @app.route("/api/files")
    def device_files() -> Any:
        """Search the file names of all your computers.

        Returns:
            Any: The answer to the web page.
        """
        names = {x.id: x.name for x in hub.devices()}
        q = (request.args.get("q") or "").strip()[:200]
        return jsonify([{**f, "device_name": names.get(f["device"], "")} for f in hub.find_files(q, most=30)] if q else [])

    # -- the companion and automations --------------------------------------------------------------
    @app.route("/api/device/report", methods=["POST"])
    def device_report() -> Any:
        """Take in readings.

        Returns:
            Any: What was kept.
        """
        d = who(ui)
        if d is None:
            return jsonify({"error": "A device's key is needed"}), 401
        b = request.get_json(silent=True)
        if not isinstance(b, dict):
            return jsonify({"error": "Send JSON"}), 415
        return jsonify(hub.report(d, b))

    @app.route("/api/device/errands")
    def device_errands() -> Any:
        """Wait for something to do.

        Returns:
            Any: The answer to the web page.
        """
        d = who(ui)
        return jsonify(hub.errands(d.id, _seconds(25))) if d else (jsonify({"error": "A device's key is needed"}), 401)

    @app.route("/api/device/errands/<int:number>", methods=["POST"])
    def device_errand_done(number: int) -> Any:
        """How an errand went.

        Args:
            number (int): The errand.

        Returns:
            Any: Whether it was known.
        """
        d, b = who(ui), request.get_json(silent=True) or {}
        if d is None:
            return jsonify({"error": "A device's key is needed"}), 401
        return jsonify({"ok": hub.finish(d.id, number, bool(b.get("ok")), b.get("result") or {})})

    @app.route("/api/device/shield.py")
    def device_shield() -> Any:
        """The list of security checks (core/shield.py), for a companion whose owner runs ``allow security`` there.

        Returns:
            Any: The file.
        """
        if who(ui) is None:
            return jsonify({"error": "A device's key is needed"}), 401
        return send_file(Path(app.root_path) / "core" / "shield.py", mimetype="text/x-python", as_attachment=True, download_name="hestia_shield.py")

    @app.route("/api/device/hands.zip")
    def device_hands() -> Any:
        """Hestia's hands (modules/tethys/hands), for a companion whose owner runs ``allow hands`` there.

        Returns:
            Any: The files, packed.
        """
        if who(ui) is None:
            return jsonify({"error": "A device's key is needed"}), 401
        import zipfile
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for n in ("view", "windows", "linux", "banner", "near"):
                z.write(Path(app.root_path) / "modules" / "tethys" / "hands" / f"{n}.py", f"hestia_hands/{n}.py")
            z.writestr("hestia_hands/__init__.py", '"""Hestia\'s hands: lets Hestia use this computer\'s mouse and keyboard, because you allowed it here."""\n')
        return Response(out.getvalue(), mimetype="application/zip")

    @app.route("/api/device/index", methods=["POST"])
    def device_index() -> Any:
        """Take in a part of the list of files on a computer.

        Returns:
            Any: How many are known.
        """
        d, b = who(ui), request.get_json(silent=True) or {}
        if d is None:
            return jsonify({"error": "A device's key is needed"}), 401
        return jsonify({"files": hub.index(d.id, [f for f in b.get("files") or [] if isinstance(f, dict)], bool(b.get("fresh")))})

    @app.route("/api/device/file", methods=["POST"])
    def device_file() -> Any:
        """Take in a file or photo.

        Returns:
            Any: The item on the shelf.
        """
        d = who(ui)
        if d is None:
            return jsonify({"error": "A device's key is needed"}), 401
        made = _take(hub, d.id, "")
        return made if isinstance(made, tuple) else jsonify({k: v for k, v in made.items() if k != "file"})

    @app.route("/api/device/ask", methods=["POST"])
    def device_ask() -> Any:
        """A question from an automation, such as "Hey Siri, ask Hestia".

        Returns:
            Any: The answer as plain text, or as JSON with ``?json=1``.
        """
        d = who(ui)
        if d is None or d.scope not in ("ask", "owner"):
            return jsonify({"error": "This device may only hand things in. Connect it with \"may ask questions\" to use this."}), 403
        if not ui.process_fn:
            return jsonify({"error": "Chat disabled"}), 503
        if not ui._check_rate_limit("device:" + d.id):
            return jsonify({"error": "Rate limit exceeded"}), 429
        b = request.get_json(silent=True) or {}
        text = str(b.get("text") or request.form.get("text") or "").strip()
        if not text or len(text) > 4000:
            return jsonify({"error": "Send a text of at most 4,000 characters"}), 400
        try:
            awake, rest = woke(text)
            out = {"response": "Yes?", "say": "Yes?", "do": [], "open": "", "listen": 1} if awake and not rest else answer(ui, d, rest or text)
        except Exception:
            logger.exception("A question from a device failed.")
            return jsonify({"error": "Failed"}), 500
        return jsonify(out) if request.args.get("json") else Response(out["response"], mimetype="text/plain")

    @app.route("/api/device/voice", methods=["POST"])
    def device_voice() -> Any:
        """What a phone heard. ``step=check`` only says whether it begins with "Hey Hestia"; ``step=wake`` also carries out the
        rest of the sentence; ``step=talk`` is for a sentence that needs no wake phrase because you are already talking.

        Speech without the wake phrase is thrown away: not stored, not logged, not told to the phone.

        Returns:
            Any: ``woke``, and once awake ``heard``, ``response``, ``say``, ``do`` and ``listen``.
        """
        from core.live_voice import LiveTurn
        d, step = who(ui), request.args.get("step", "check")
        if d is None or d.scope not in ("ask", "owner"):
            return jsonify({"error": "This device may only hand things in. Connect it with \"may ask questions\" to use this."}), 403
        if ui.stt is None:
            return jsonify({"error": "Hestia's computer has no speech recognition. Install faster-whisper there."}), 503
        if not ui._check_rate_limit("voice:" + d.id, 40):
            return jsonify({"error": "Rate limit exceeded"}), 429
        if (request.content_length or 0) > 3_000_000:
            return jsonify({"error": "Audio too large"}), 413
        try:
            heard = LiveTurn(lambda t: [], None, ui.stt.transcribe_audio).hear(request.get_data())
        except Exception:
            logger.warning("Audio from a phone couldn't be read.", exc_info=True)
            return jsonify({"error": "Could not understand that audio"}), 400
        awake, rest = woke(heard)
        if step != "talk" and not awake:
            return jsonify({"woke": False})
        if step == "check":
            return jsonify({"woke": True})
        text = rest if awake else heard.strip()
        if not text:
            return jsonify({"woke": True, "heard": "", "response": "", "say": "Yes?" if awake else "", "do": [], "listen": int(awake)})
        if DONE.fullmatch(text):
            return jsonify({"woke": True, "heard": text, "response": "", "say": "", "do": [], "listen": 0})
        try:
            return jsonify({"woke": True, "heard": text, **answer(ui, d, text)})
        except Exception:
            logger.exception("A spoken request from a phone failed.")
            return jsonify({"error": "Failed"}), 500

    @app.route("/api/device/leave", methods=["POST"])
    def device_leave() -> Any:
        """A device gives its own key back.

        Returns:
            Any: Whether it had one.
        """
        d = who(ui)
        r = make_response(jsonify({"ok": bool(d and hub.remove(d.id))}))
        r.delete_cookie(COOKIE, path="/")
        return r

    # -- the TV ---------------------------------------------------------------------------------------
    @app.route("/tv")
    def device_tv_page() -> Any:
        """The page for a TV. Without a key it shows a code.

        Returns:
            Any: The page for a TV.
        """
        d = who(ui)
        return render_template("tv.html", known=d is not None and d.scope in ("tv", "owner"), name=d.name if d else "")

    @app.route("/api/tv/begin", methods=["POST"])
    def device_tv_begin() -> Any:
        """A TV asks for a code to show.

        Returns:
            Any: The code and the secret to ask with.
        """
        try:
            return jsonify(hub.begin_screen(request.remote_addr or ""))
        except PermissionError as exc:
            return jsonify({"error": str(exc)}), 429

    @app.route("/api/tv/finish", methods=["POST"])
    def device_tv_finish() -> Any:
        """A TV asks whether you approved it.

        Returns:
            Any: Its key as a cookie once you did.
        """
        try:
            got = hub.finish_screen(str((request.get_json(silent=True) or {}).get("secret") or ""))
        except PermissionError as exc:
            return jsonify({"error": str(exc)}), 410
        return _let_in(ui, *got) if got else jsonify({"ok": False})

    @app.route("/api/tv/screen")
    def device_tv_screen() -> Any:
        """What a TV shows; waits for news.

        Returns:
            Any: The day's facts and what you sent.
        """
        d = who(ui)
        try:
            after = int(request.args.get("after", -1))
        except ValueError:
            after = -1
        return jsonify(hub.on_screen(d.id if d else "", after, _seconds(20)))


#: Ends a conversation instead of being a request.
DONE = re.compile(r"(?:stop|never ?mind|cancel that|that'?s (?:all|it)|(?:good)?bye|good night|thank you|thanks|no,? thanks?|stop listening)[\s.!,]*(?:hestia)?[\s.!]*", re.I)


def answer(ui: Any, d: Device, text: str) -> dict:
    """Carry out a spoken or typed request from a phone.

    Args:
        ui (Any): The web UI.
        d (Device): The phone.
        text (str): The request.

    Returns:
        dict: ``response`` as written, ``say`` as it should be spoken, ``do`` for the phone, ``open`` with the first link among
            those, and ``listen`` when Hestia waits for your answer.
    """
    from core.live_voice import speech_text
    phone = phone_of(ui)
    with ui.live_hub.origin("device:" + d.id), request_from(origin(ui), phone=phone):
        reply = ui.process_fn(text) or "..."
    todo = phone.todo if phone else []
    waiting = bool(ui.pending_fn()) if callable(getattr(ui, "pending_fn", None)) else False
    return {"response": reply, "say": speech_text(reply), "do": todo, "open": next((a["url"] for a in todo if a.get("url")), ""), "listen": int(waiting or reply.rstrip().endswith("?"))}


def _take(hub: DeviceHub, source: str, target: str) -> Any:
    """Put what a request carries on the shelf: files from a form, a raw body with ``?name=``, or a text.

    Args:
        hub (DeviceHub): The part that keeps the paired devices.
        source (str): Who gives it.
        target (str): Whom it is for; a device's id or empty.

    Returns:
        Any: The last item, or an error with its status.
    """
    body = request.get_json(silent=True) if request.is_json else None
    most = float(hub.config.get("max_file_mb", 500)) * 1e6
    if (request.content_length or 0) > most + 1e6:
        return jsonify({"error": f"That is larger than {most / 1e6:.0f} MB"}), 413
    if target and hub.get(target) is None:
        return jsonify({"error": "No such device"}), 404
    made, d = None, hub.get(target) if target else None
    try:
        for f in [f for v in request.files.lists() for f in v[1]][:50]:
            if f.filename:
                made = hub.drop(source, target=target, stream=f.stream, name=f.filename)
        if made is None and request.args.get("name"):
            made = hub.drop(source, target=target, stream=request.stream, name=str(request.args["name"]))
        if made is None:
            v = body or request.form
            text = "\n".join(dict.fromkeys(str(v.get(k) or "").strip() for k in ("title", "text", "url") if v.get(k)))
            if not text.strip():
                return jsonify({"error": "There is nothing in it"}), 400
            made = hub.drop(source, target=target, text=str(v.get("url") or text) if not v.get("text") and v.get("url") else text)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 413
    if d is not None:
        made["delivered"] = deliver(hub, d, made)
    return made


def deliver(hub: DeviceHub, d: Device, item: dict) -> str:
    """Bring an item on the shelf to its device.

    Args:
        hub (DeviceHub): The part that keeps the paired devices.
        d (Device): The device.
        item (dict): The entry.

    Returns:
        str: ``there`` when the device has it, ``told`` when it got a notification, ``shelf`` when it only waits there.
    """
    if d.scope == "tv":
        return "there" if hub.show(item["text"] or item["name"], screen=d.id, kind="link" if item["kind"] == "link" else "card") else "shelf"
    if d.companion and d.online(time.time()):
        if item["kind"] in ("file", "photo"):
            r = hub.ask(d, "put", {"id": item["id"], "name": item["name"]}, wait=60)
        else:
            r = hub.ask(d, "open", {"url": item["text"].strip()}) if item["kind"] == "link" else hub.ask(d, "notify", {"text": item["text"], "title": "From your other device"})
        if r["state"] == "done":
            return "there"
    what = item["text"] if item["kind"] in ("text", "link") else item["name"]
    url = item["text"].strip() if item["kind"] == "link" else "/devices#shelf"
    return "told" if hub.notify(what, title="Sent to this device", only=d, url=url) else "shelf"


#: Used by the join page's list.
KIND_NAMES = sorted(set(KINDS.values()) - {"computer"})
