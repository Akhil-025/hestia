"""
web_ui.py — Hestia local Flask dashboard (Mnemosyne-compatible).
"""

import collections
import datetime
import hmac
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import quote, urlparse

from flask import (
    Flask, Response, g, jsonify, redirect, render_template, request, session,
    stream_with_context,
)

from core.device_web import gate, is_local, origin as origin_of, phone_of, register as register_devices, who as device_of
from core.platform_web import register as register_platform
from core.soteria_web import register as register_soteria
from core.kitchen_web import register as register_kitchen
from core.health_web import register as register_health
from core.party_web import register as register_party
from core.studio_web import register as register_studio
from core.team_web import register as register_team
from core.command import register as register_command
from core.mcp.http import register as register_mcp
from core.request_origin import request_from, stream_from
from core.everyday import certain, meant
from core.wake_phrase import woke
from core.web_auth import PasswordAuth, resolve_secret_key, safe_next
from core.web_live import LiveHub

logger = logging.getLogger(__name__)

MAX_TEXT_LENGTH = 2_000
STATS_TTL = 30

# Rate limiting for /api/chat — simple fixed-window-per-IP counter.
_RATE_LIMIT = 10
_RATE_WINDOW = 10.0


class HestiaWebUI:
    """Hestia web UI."""
    def __init__(
        self,
        memory,  # MnemosyneEngine
        skill_loader=None,
        process_fn: Optional[Callable[[str], str]] = None,
        host: str = "127.0.0.1",
        port: int = 5000,
        api_key: Optional[str] = None,
        apollo=None,  # ApolloEngine | None — powers /api/moods
        pluto=None,  # PlutoEngine | None — powers /api/pluto/*
        artemis=None,  # ArtemisEngine | None — powers /api/artemis/*
        chronos=None,  # ChronosEngine | None — powers /api/chronos/*
        athena=None,  # AthenaEngine | None — powers /api/athena/*
        stt=None,  # HestiaSTT | None — powers /api/stt
        tts=None,  # HestiaTTS | None — powers /api/tts
        voice_state=None,  # core.voice_state.VoiceState | None — powers /api/voice/*
        iris=None,  # IrisEngine | None — photos in the cross-module search
        live_hub: Optional[LiveHub] = None,  # live updates; one is made if omitted
        process_traced_fn: Optional[Callable] = None,  # text -> (reply, routing record)
        config_path=None,  # laptop_config.yaml, for the settings page
        stream_fn: Optional[Callable] = None,  # text -> iterator of reply chunks (live replies and voice chat)
        devices: Optional[object] = None,  # core.devices.DeviceHub: your other devices, each with a key
        password: Optional[str] = None,  # login — plain text; prefer password_hash
        password_hash: Optional[str] = None,
        secret_key: Optional[str] = None,  # signs session cookies
        session_hours: float = 12.0,
        cookie_secure: bool = False,
        allowed_origins=None,  # extra Origins allowed to POST (reverse proxies)
        session_key_file=None,  # where a generated cookie-signing key is kept
    ) -> None:
        """Initialise the ``HestiaWebUI``.

        Args:
            memory: Memory engine to use.
            skill_loader: Loads added modules. Optional.
            process_fn (Optional[Callable[[str], str]]): Answers a request. Optional.
            host (str): Host name or address. Defaults to ``'127.0.0.1'``.
            port (int): TCP port. Defaults to ``5000``.
            api_key (Optional[str]): The key that requests must carry, if keys are used. Optional.
            apollo: The Apollo health engine. Optional.
            pluto: The Pluto finance engine. Optional.
            artemis: The Artemis habit engine. Optional.
            chronos: The Chronos time engine. Optional.
            athena: The Athena research engine. Optional.
            stt: Turns speech into text. Optional.
            tts: Turns text into speech. Optional.
            voice_state: Shows whether Hestia listens or speaks. Optional.
            iris: The Iris vision engine. Optional.
            live_hub (Optional[LiveHub]): Keeps the open pages up to date. Optional.
            process_traced_fn (Optional[Callable]): Answers a request and says how it was
                understood. Optional.
            config_path: The settings file. Optional.
            stream_fn (Optional[Callable]): Gives an answer piece by piece while it is written.
            devices (Optional[object]): The list of paired devices. Optional.
                Optional.
            password (Optional[str]): The password. Optional.
            password_hash (Optional[str]): The password's hash. Optional.
            secret_key (Optional[str]): The key that protects the login. Optional.
            session_hours (float): How many hours a login lasts. Defaults to ``12.0``.
            cookie_secure (bool): Whether the login's cookie is only sent over https. Defaults to
                ``False``.
            allowed_origins: The web addresses that may use this server from a browser. Optional.
            session_key_file: Path of the session key. Optional.
        """
        self.memory = memory
        self.skill_loader = skill_loader
        self.process_fn = process_fn
        self.host = host
        self.port = port
        self.apollo = apollo
        self.aeolus = None                                  # set by main once the modules are up; powers /home
        self.soteria = None                                 # the same for /soteria
        self.orpheus = None                                 # the same for /studio
        self.team = self.teacher = None                     # Hecate's conductor and her lessons, for /team
        self.dionysus = None                                # the same for /party
        self.demeter = None                                 # the same for /kitchen
        self.charon = None                                  # the next trip on Today
        self.modules_on = None                              # names the modules that run; set by main
        self.pluto = pluto
        self.artemis = artemis
        self.chronos = chronos
        self.athena = athena
        self.stt = stt
        self.tts = tts
        self.voice_state = voice_state
        self.iris = iris
        self.live_hub = live_hub or LiveHub()
        self.process_traced_fn = process_traced_fn
        self.stream_fn = stream_fn
        self.config_path = Path(config_path) if config_path else None
        self.auth = PasswordAuth(password=password, password_hash=password_hash)
        self._secret_key = secret_key
        self._session_hours = max(0.1, float(session_hours))
        self._cookie_secure = bool(cookie_secure)
        self._allowed_origins = {str(o).rstrip("/") for o in (allowed_origins or [])}
        self._session_key_file = session_key_file
        self._settings_lock = threading.Lock()
        self._dash_cache: tuple = (0.0, None)
        # Optional shared-secret auth for /api/*. If unset, the API is
        # unauthenticated (fine for strictly-localhost, single-user use —
        # but anything reachable beyond localhost should set this).
        self.api_key = api_key

        # core.devices.DeviceHub: phones, tablets, TVs and other computers with a key of their own
        self.devices = devices
        self._thread: Optional[threading.Thread] = None
        self._stats_cache: dict = {}
        self._rate_buckets: dict = collections.defaultdict(list)

        self.app = Flask(__name__, template_folder="templates")

        @self.app.before_request
        def _readable():
            """Refuse a JSON body that isn't an object; every page sends one.

            Returns:
                HTTP response for the client, or None to go on.
            """
            if request.method in ("POST", "PUT", "PATCH", "DELETE") and request.is_json and request.content_length:
                body = request.get_json(silent=True)
                if body is None or not isinstance(body, dict):
                    return jsonify({"error": "Send a JSON object"}), 400
            return None

        @self.app.after_request
        def _unframed(response):
            """Keep other sites from putting these pages in a frame, where a click could be borrowed.

            Args:
                response: What is about to be sent.

            Returns:
                The same, with the headers added unless the page set its own.
            """
            response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
            response.headers.setdefault("X-Content-Type-Options", "nosniff")
            return response

        @self.app.errorhandler(TypeError)
        @self.app.errorhandler(AttributeError)
        def _wrong_kind(exc):
            """A field of the wrong kind, such as a number for a text, is the sender's mistake; anything else is a fault.

            Args:
                exc: What was raised.

            Returns:
                HTTP response for the client.
            """
            logger.exception("[WebUI] %s %s failed", request.method, request.path)
            body = request.get_json(silent=True) if request.is_json else None
            odd = isinstance(body, dict) and any(isinstance(v, (dict, list, int, float, bool)) or v is None for v in body.values())
            return (jsonify({"error": "A field has the wrong kind of value"}), 400) if odd else (jsonify({"error": "Failed"}), 500)

        self._warn_missing_deps()
        self._register_auth_guard()
        self._register_ui_routes()
        self._register_memory_routes()
        self._register_chat_routes()
        self._register_voice_routes()
        self._register_admin_routes()
        self._register_pluto_routes()
        self._register_artemis_routes()
        self._register_apollo_routes()
        self._register_chronos_routes()
        self._register_athena_routes()
        self._register_mnemosyne_routes()
        self._register_login_routes()
        self._register_dashboard_routes()
        self._register_live_routes()
        self._register_search_routes()
        self._register_settings_routes()
        self._register_export_routes()
        register_devices(self)
        register_platform(self)
        register_soteria(self)
        register_kitchen(self)
        register_health(self)
        register_party(self)
        register_studio(self)
        register_team(self)
        register_command(self)
        register_mcp(self)

    # ── Startup ─────────────────────────────────────────

    def _warn_missing_deps(self) -> None:
        """Skill_loader is an optional, not-yet-implemented feature — its absence is expected in most
        deployments, so this stays at debug level rather than warning on every single startup.
        """
        if self.skill_loader is None:
            logger.debug("[WebUI] skill_loader not provided (optional).")
        if self.process_fn is None:
            logger.warning("[WebUI] process_fn not provided")

    # Hosts that are only reachable from this machine. Anything else
    # (0.0.0.0, a LAN IP, a hostname, etc.) means /api/* is potentially
    # reachable by other devices/users.
    _LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

    _SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

    def _auth_mode(self) -> str:
        """How the web app is protected: password, key or not at all.

        Returns:
            str: How the web app is protected: password, key or not at all.
        """
        if self.auth.enabled:
            return "password"
        return "api_key" if self.api_key else "none"

    def _api_key_ok(self) -> bool:
        """Whether a request carries the right key.

        Returns:
            bool: True if a request carries the right key, otherwise False.
        """
        if not self.api_key:
            return False
        supplied = request.headers.get("X-API-Key") or request.args.get("api_key") or ""
        return hmac.compare_digest(supplied.encode("utf-8"), self.api_key.encode("utf-8"))

    def _is_authenticated(self) -> bool:
        """Return whether authenticated.

        Returns:
            bool: True if authenticated, otherwise False.
        """
        if self._api_key_ok():
            return True
        return bool(self.auth.enabled and session.get("auth") is True)

    def _origin_ok(self) -> bool:
        """Browsers send Origin on cross-site POSTs. Reject one that is not us.

        A cookie login makes cross-site request forgery possible (another
        page makes your browser POST to this one); SameSite=Lax already stops
        most of it and this closes the rest. No Origin header (curl, scripts)
        is fine: a script has no ambient cookie to abuse.

        Returns:
            bool: True for yes, False for no.
        """
        origin = request.headers.get("Origin")
        if not origin or origin == "null":
            return origin is None
        origin = origin.rstrip("/")
        if origin in self._allowed_origins:
            return True
        return urlparse(origin).netloc == request.host

    def _register_auth_guard(self) -> None:
        """Gate /api/* (and the page itself, when a password is set).

        Three modes, chosen by what is configured:

        * password  a login page and a signed session cookie. The page
          and every /api/* call need a session; the API key, if one is also
          set, still works for scripts.
        * api_key          /api/* needs X-API-Key (or ?api_key=); the page is
          open so it can show its key prompt (the original behaviour).
        * none             unauthenticated, allowed only on a loopback host.
          Binding to a LAN address with neither configured is refused at
          start-up rather than run open by accident.

        Raises:
            ValueError: If ``self.host not in self._LOOPBACK_HOSTS``.
        """
        password_on = self.auth.enabled
        if not self.api_key and not password_on:
            if self.host not in self._LOOPBACK_HOSTS and self.devices is None:
                raise ValueError(
                    f"[WebUI] Refusing to start: host={self.host!r} is not "
                    "loopback-only and no password or api_key is configured. "
                    "Set webui.password_hash (python scripts/hash_web_password.py) "
                    "or webui.api_key, or bind host to 127.0.0.1 for "
                    "strictly-local use."
                )
            logger.info("[WebUI] No password set: this computer opens the page freely, every other device needs its own key.")

            @self.app.before_request
            def _local_or_device():
                """Let in this computer and devices with a key; nobody else.

                Returns:
                    HTTP response for the client.
                """
                if request.path.startswith("/static/") or request.path == "/api/auth/status":
                    return None
                verdict = gate(self)
                if verdict is not None:
                    return None if verdict is True else verdict
                if is_local(self):
                    if request.method not in self._SAFE_METHODS and not self._origin_ok():
                        return jsonify({"error": "Cross-origin request refused"}), 403
                    return None
                if request.path.startswith("/api/") or self.devices is None:
                    return jsonify({"error": "Unauthorized", "login": False, "join": self.devices is not None}), 401
                return redirect("/join")
            return

        if password_on:
            from datetime import timedelta
            app = self.app
            app.config.update(
                SECRET_KEY=resolve_secret_key(
                    self._secret_key,
                    self._session_key_file or "data/web_session.key",
                ),
                SESSION_COOKIE_NAME="hestia_session",
                SESSION_COOKIE_HTTPONLY=True,
                SESSION_COOKIE_SAMESITE="Lax",
                SESSION_COOKIE_SECURE=self._cookie_secure,
                PERMANENT_SESSION_LIFETIME=timedelta(hours=self._session_hours),
            )

        @self.app.before_request
        def _guard():
            """Let a request pass only with a login or a key, except for the login page itself.

            Returns:
                HTTP response for the client.
            """
            path = request.path
            if path.startswith("/static/") or path == "/api/auth/status":
                return None
            if password_on and request.method not in self._SAFE_METHODS \
                    and not self._origin_ok():
                return jsonify({"error": "Cross-origin request refused"}), 403
            verdict = gate(self)
            if verdict is not None:
                return None if verdict is True else verdict
            if path in ("/login", "/logout"):
                return None
            if self._is_authenticated():
                return None
            if path.startswith("/api/"):
                return jsonify({"error": "Unauthorized", "login": password_on}), 401
            if password_on:
                nxt = request.full_path.rstrip("?")
                return redirect("/login?next=" + quote(nxt))
            return None

    def start(self) -> None:
        """Start the web app in the background."""
        try:
            from core.event_bus import bus
            self.live_hub.attach_bus(bus)
        except Exception:
            logger.exception("[WebUI] live updates unavailable; pages will poll.")
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="HestiaWebUI"
        )
        self._thread.start()
        logger.info("[WebUI] Running at http://%s:%s", self.host, self.port)

    def _run(self) -> None:
        """Run the web server until Hestia ends."""
        try:
            from waitress import serve
            # Each open live-update stream holds one thread, so leave room for
            # ordinary requests beside the (capped) streams.
            # Waitress drops X-Forwarded-For by default. We never trust its address, but its presence is how a request
            # that came through a tunnel is told apart from one made on this computer, so keep it.
            serve(self.app, host=self.host, port=self.port, asyncore_use_poll=True, threads=64 if self.devices is not None else 16,
                  clear_untrusted_proxy_headers=False, max_request_body_size=2 ** 31)
        except ImportError:
            logging.getLogger("werkzeug").setLevel(logging.ERROR)
            self.app.run(host=self.host, port=self.port, debug=False, use_reloader=False)

    # ── UI ──────────────────────────────────────────────

    def _register_ui_routes(self) -> None:
        """Add the main page and what every page needs."""
        @self.app.route("/")
        def screen_home():
            """Handle ``GET /``: the hearth, which is the home screen."""
            return render_template("screen.html", auth_mode=self._auth_mode())

        @self.app.route("/chat")
        def index():
            """Handle ``GET /chat``.

            Returns:
                HTTP response for the client.
            """
            return render_template("index.html", auth_mode=self._auth_mode())

        @self.app.route("/home")
        def home_page():
            """Handle ``GET /home``: the house, with controls.

            Returns:
                HTTP response for the client.
            """
            return render_template("home.html")

        @self.app.route("/api/aeolus/dashboard")
        def api_aeolus_dashboard():
            """Handle ``GET /api/aeolus/dashboard``.

            Returns:
                HTTP response for the client.
            """
            if self.aeolus is None:
                return jsonify({"error": "The smart home module is off"}), 503
            try:
                return jsonify(self.aeolus.dashboard_data())
            except Exception:
                logger.exception("[WebUI] home dashboard error")
                return jsonify({"error": "Failed"}), 500

    # ── MEMORY ROUTES (FULLY FIXED) ─────────────────────

    def _register_memory_routes(self) -> None:
        """Add the addresses for history, facts and notes."""
        app = self.app

        @app.route("/api/history")
        def api_history():
            """Handle ``GET /api/history``.

            Returns:
                HTTP response for the client.
            """
            try:
                limit = max(1, min(int(request.args.get("limit", 50)), 500))
            except ValueError:
                return jsonify({"error": "invalid limit"}), 400

            exclude = [e for e in request.args.get("exclude", "").split(",") if e]

            try:
                rows = self.memory.db.get_recent_interactions(limit * 2)

                if exclude:
                    rows = [r for r in rows if r["intent"] not in exclude]

                rows = rows[:limit]

                data = [
                    {
                        "query": r["query"],
                        "response": r["response"],
                        "intent": r["intent"],
                        "timestamp": r.get("pushed_at"),
                    }
                    for r in rows
                ]
                return jsonify(data)

            except Exception:
                logger.exception("[WebUI] history error")
                return jsonify({"error": "Failed"}), 500

        @app.route("/api/notes")
        def api_notes():
            """Handle ``GET /api/notes``.

            Returns:
                HTTP response for the client.
            """
            try:
                limit = max(1, min(int(request.args.get("limit", 50)), 500))
            except ValueError:
                limit = 50

            try:
                rows = self.memory.db.get_by_intent("take_note", limit)

                data = [
                    {
                        "query": r["query"],
                        "response": r["response"],
                        "intent": r["intent"],
                        "timestamp": r.get("pushed_at"),
                    }
                    for r in rows
                ]

                return jsonify(data)

            except Exception:
                logger.exception("[WebUI] notes error")
                return jsonify({"error": "Failed"}), 500

        @app.route("/api/facts")
        def api_facts():
            """Handle ``GET /api/facts``.

            Returns:
                HTTP response for the client.
            """
            try:
                return jsonify(self.memory.db.get_all_facts())
            except Exception:
                logger.exception("[WebUI] facts error")
                return jsonify([])

        @app.route("/api/location", methods=["POST"])
        def api_location():
            """Accept {"lat": ..., "lon": ...} from the browser's
            navigator.geolocation (see templates/index.html) and persist it
            via Mnemosyne so every god can read it back through
            MnemosyneEngine.get_context()["device_location"].

            Returns:
                HTTP response for the client.
            """
            try:
                payload = request.get_json(silent=True) or {}
                lat = payload.get("lat")
                lon = payload.get("lon")

                if lat is None or lon is None:
                    return jsonify({"ok": False, "error": "lat and lon are required"}), 400

                try:
                    lat = float(lat)
                    lon = float(lon)
                except (TypeError, ValueError):
                    return jsonify({"ok": False, "error": "lat/lon must be numbers"}), 400

                if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
                    return jsonify({"ok": False, "error": "lat/lon out of range"}), 400

                device = device_of(self)
                if device is not None:                       # the hub knows whether this device is the one you carry
                    self.devices.report(device, {"location": {"lat": lat, "lon": lon}})
                    return jsonify({"ok": True})
                self.memory.set_device_location(lat, lon, source="browser_gps")
                return jsonify({"ok": True})
            except Exception:
                logger.exception("[WebUI] location error")
                return jsonify({"ok": False, "error": "internal error"}), 500

        @app.route("/api/preferences")
        def api_preferences():
            """Handle ``GET /api/preferences``.

            Returns:
                HTTP response for the client.
            """
            try:
                facts = self.memory.db.get_all_facts()
                prefs = {f["key"]: f["value"] for f in facts}
                return jsonify(prefs)
            except Exception:
                logger.exception("[WebUI] prefs error")
                return jsonify({})

        @app.route("/api/moods")
        def api_moods():
            """Handle ``GET /api/moods``.

            Returns:
                HTTP response for the client.
            """
            if not self.apollo:
                return jsonify([])
            try:
                days = max(1, min(int(request.args.get("days", 7)), 90))
                # mood_entries() adds the score/valence/timestamp fields the
                # Moods tab reads; it used to read fields the table never had.
                if hasattr(self.apollo, "mood_entries"):
                    return jsonify(self.apollo.mood_entries(days))
                return jsonify(self.apollo.db.get_mood(days))
            except Exception:
                logger.exception("[WebUI] moods error")
                return jsonify([])

        @app.route("/api/stats")
        def api_stats():
            """Handle ``GET /api/stats``.

            Returns:
                HTTP response for the client.
            """
            cache = self._stats_cache

            if cache.get("data") and time.monotonic() < cache.get("expires_at", 0):
                return jsonify(cache["data"])

            try:
                data = self._get_stats()

                self._stats_cache = {
                    "data": data,
                    "expires_at": time.monotonic() + STATS_TTL,
                }

                return jsonify(data)

            except Exception:
                logger.exception("[WebUI] stats error")
                return jsonify({})

        @app.route("/api/skills")
        def api_skills():
            """Handle ``GET /api/skills``.

            Returns:
                HTTP response for the client.
            """
            if not self.skill_loader:
                return jsonify([])

            try:
                registry = self.skill_loader.SKILL_REGISTRY

                return jsonify([
                    {
                        "intent": intent,
                        "description": meta.get("description", ""),
                        "source": meta.get("source", ""),
                        "examples": meta.get("examples", []),
                    }
                    for intent, meta in registry.items()
                ])

            except Exception:
                logger.exception("[WebUI] skills error")
                return jsonify([])

        @app.route("/api/abilities")
        def api_abilities():
            """Handle ``GET /api/abilities``: everything Hestia can do, by module.

            Returns:
                HTTP response for the client.
            """
            from core.abilities import catalogue
            try:
                return jsonify({"modules": catalogue(self.modules_on() if self.modules_on else None)})
            except Exception:
                logger.exception("[WebUI] abilities error")
                return jsonify({"error": "Failed"}), 500

        @app.route("/api/export")
        def api_export():
            """Handle ``GET /api/export``.

            Returns:
                HTTP response for the client.
            """
            try:
                return jsonify({
                    "facts": self.memory.db.get_all_facts(),
                    "notes": self.memory.db.get_by_intent("take_note", 1000),
                    "history": self.memory.db.get_recent_interactions(1000),
                    "exported_at": datetime.datetime.now().isoformat(),
                })
            except Exception:
                logger.exception("[WebUI] export error")
                return jsonify({"error": "Failed"}), 500

    # ── CHAT ────────────────────────────────────────────

    def _check_rate_limit(self, ip: str, most: int = _RATE_LIMIT) -> bool:
        """Returns True if the request is allowed, False if the caller
        should be rejected with 429. Shared by /api/chat and
        /api/chat/stream so the limit can't be bypassed by switching
        endpoints.

        Args:
            ip (str): The address of the device that asks.
            most (int): Requests allowed in the window. Defaults to the usual limit.

        Returns:
            bool: True for yes, False for no.
        """
        now = time.monotonic()
        bucket = self._rate_buckets[ip]
        bucket[:] = [t for t in bucket if now - t < _RATE_WINDOW]
        if len(bucket) >= most:
            return False
        bucket.append(now)
        return True

    def _asks(self) -> str:
        """Who the limit on requests counts for: the device, or the address without one (a tunnel gives everybody the same).

        Returns:
            str: The device's id or the address.
        """
        d = device_of(self)
        return d.id if d is not None else request.remote_addr or "unknown"

    @staticmethod
    def _page() -> str:
        """Which open page sent this request, so that the same words can appear on your other devices.

        Returns:
            str: ``web:`` and the page's own number, or ``web``.
        """
        page = re.sub(r"[^a-z0-9]", "", request.headers.get("X-Hestia-Page", "").lower())[:16]
        return f"web:{page}" if page else "web"

    def _run_chat(self, text: str) -> tuple:
        """Run one chat turn. Returns ``(reply, routing_record_or_None)``.

        The ``origin("web")`` tag lets the live feed tell this tab's own
        messages from ones that arrived by voice or Telegram.

        Args:
            text (str): The text to work on.

        Returns:
            tuple: The values, in a fixed order.
        """
        phone = g.phone = phone_of(self)
        with self.live_hub.origin(self._page()):
            with request_from(origin_of(self), phone=phone):
                if self.process_traced_fn is not None:
                    return self.process_traced_fn(text)
                return self.process_fn(text), None

    @staticmethod
    def _public_trace(trace: Optional[dict]) -> Optional[dict]:
        """The part of a routing record the "Why this answer?" panel shows.

        Args:
            trace (Optional[dict]): The steps of the decision, for explaining it later.

        Returns:
            Optional[dict]: The answer: its text (``response``), its ``data`` and the ``confidence``
                that it is right. None if ``not trace``.
        """
        if not trace:
            return None
        out = {k: trace.get(k) for k in (
            "module", "intent", "confidence", "source", "reason",
            "latency_ms", "request_id")}
        out["checked"] = [str(c)[:120] for c in list(trace.get("checked") or [])[:8]]
        return out

    @staticmethod
    def _validate_chat_text(body: dict) -> tuple[Optional[str], Optional[tuple]]:
        """Returns (text, None) on success or (None, (error_body, status))
        on failure.

        Args:
            body (dict): Body text.

        Returns:
            tuple[Optional[str], Optional[tuple]]: (text, None) on success or (None, (error_body,
                status)) on failure.
        """
        text = body.get("text") or ""
        if not isinstance(text, str):
            return None, ({"error": "The text must be a string"}, 400)
        text = text.strip()
        if not text:
            return None, ({"error": "Empty"}, 400)
        if len(text) > MAX_TEXT_LENGTH:
            return None, ({"error": "Too long"}, 413)
        return text, None

    def _register_chat_routes(self) -> None:
        """Add the addresses for the chat, also with answers that appear while they are written."""
        @self.app.route("/api/chat", methods=["POST"])
        def api_chat():
            """Handle ``POST /api/chat``.

            Returns:
                HTTP response for the client.
            """
            if not self.process_fn:
                return jsonify({"error": "Chat disabled"}), 503

            ip = self._asks()
            if not self._check_rate_limit(ip):
                return jsonify({"error": "Rate limit exceeded"}), 429

            if not request.is_json:
                return jsonify({"error": "JSON required"}), 415

            body = request.get_json(silent=True) or {}
            text, error = self._validate_chat_text(body)
            if error:
                return jsonify(error[0]), error[1]

            try:
                response, trace = self._run_chat(text)
                return jsonify({"response": response or "...",
                                "trace": self._public_trace(trace), **({"do": g.phone.todo} if g.phone and g.phone.todo else {})})
            except Exception:
                logger.exception("[WebUI] chat error")
                return jsonify({"error": "Failed"}), 500

        @self.app.route("/api/chat/stream", methods=["POST"])
        def api_chat_stream():
            """Handle ``POST /api/chat/stream``.

            Returns:
                HTTP response for the client.
            """
            if not self.process_fn:
                return jsonify({"error": "Chat disabled"}), 503

            ip = self._asks()
            if not self._check_rate_limit(ip):
                return jsonify({"error": "Rate limit exceeded"}), 429

            if not request.is_json:
                return jsonify({"error": "JSON required"}), 415

            body = request.get_json(silent=True) or {}
            text, error = self._validate_chat_text(body)
            if error:
                return jsonify(error[0]), error[1]

            # ?live=1 streams the reply as the model writes it (plain chat token by token, everything else as
            # one piece). Without it, the reply is produced first so the routing record can travel in a
            # header, then sent a word at a time as before.
            if self.stream_fn is not None and request.args.get("live"):
                stream_fn, hub, page = self.stream_fn, self.live_hub, self._page()
                phone = phone_of(self)

                owner = getattr(stream_fn, "__self__", None)
                stream_fn = stream_from(origin_of(self), stream_fn, phone=phone)
                public_trace = self._public_trace

                def live():
                    """Send the answer while it is written, and tell the other open pages.

                    Yields:
                        Each item in turn.
                    """
                    with hub.origin(page):
                        try:
                            for chunk in stream_fn(text):
                                yield chunk
                        except Exception:
                            logger.exception("[WebUI] live chat stream error")
                            yield "\n\n(Something went wrong.)"
                            return
                        # the routing record can't go in a header once the reply has started, so it follows
                        # the reply after an ASCII record separator, which the page strips off
                        getter = getattr(owner, "last_trace", None)
                        trace = public_trace(getter()) if callable(getter) else None
                        if phone and phone.todo:            # what the page on this phone should open now
                            trace = {**(trace or {}), "do": phone.todo}
                        if trace:
                            yield "\x1e" + json.dumps(trace, ensure_ascii=True, separators=(",", ":"))
                return Response(stream_with_context(live()), mimetype="text/plain",
                                headers={"X-Hestia-Live": "1", "Cache-Control": "no-cache"})

            try:
                response, trace = self._run_chat(text)
                response = response or "..."
            except Exception:
                logger.exception("[WebUI] chat stream error")
                return jsonify({"error": "Failed"}), 500

            def generate():
                """Send the answer word by word.

                Yields:
                    Each item in turn.
                """
                for word in response.split(" "):
                    yield word + " "

            headers = {}
            public = self._public_trace(trace)
            if public:
                headers["X-Hestia-Trace"] = json.dumps(
                    public, ensure_ascii=True, separators=(",", ":"))
            return Response(stream_with_context(generate()), mimetype="text/plain",
                            headers=headers)

    # ── VOICE (STT / TTS) ────────────────────────────────
    # Wraps core/stt.py + core/tts.py for the web UI's mic button and
    # per-reply speaker icon. Both engines are normally built for the
    # local voice loop (mic → speakers); nothing here touches that loop
    # — self.stt.transcribe_audio() just runs the model over audio we
    # decoded ourselves, and self.tts.synthesize_wav_bytes() bypasses the
    # speak()/queue path entirely, so a browser request can't interfere
    # with (or get cancelled by) local barge-in.

    def _register_voice_routes(self) -> None:
        """Add the addresses for speaking and listening."""
        @self.app.route("/api/iris/identify", methods=["POST"])
        def api_iris_identify():
            """Upload a photo: Iris says what it is; for a part, Hephaestus works out everything about it.
            The optional 'note' field gives scale or corrections ("next to a credit card", "6 mm thick").
            The browser's file name is never used on disk; uploads are kept in data/iris/uploads so follow-up
            questions ("make it 7075", "how many teeth?") can refer back to the photo.

            Returns:
                HTTP response for the client.
            """
            import os
            import uuid
            from pathlib import Path
            if not self.iris:
                return jsonify({"error": "Iris (photos) is turned off in your config."}), 503
            max_bytes = 20 * 1024 * 1024
            if (request.content_length or 0) > max_bytes + 100_000:
                return jsonify({"error": "That image is larger than 20 MB."}), 413
            f = request.files.get("image")
            if f is None or not f.filename:
                return jsonify({"error": "Choose a photo first."}), 400
            ext = os.path.splitext(f.filename)[1].lower()
            if ext not in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"):
                return jsonify({"error": "Use a jpg, png, webp, bmp, tiff or heic photo."}), 400
            up = Path("data/iris/uploads")
            up.mkdir(parents=True, exist_ok=True)
            dest = up / f"{uuid.uuid4().hex}{ext}"
            data = f.read(max_bytes + 1)
            if len(data) > max_bytes:
                return jsonify({"error": "That image is larger than 20 MB."}), 413
            dest.write_bytes(data)
            note = (request.form.get("note") or "")[:300]
            try:
                res = self.iris.handle("iris_identify", {"image_path": str(dest), "raw_query": note}, {"raw_query": note})
                return jsonify({"response": res.get("response", ""), "data": res.get("data", {})})
            except Exception:
                logger.exception("[WebUI] iris identify error")
                return jsonify({"error": "Failed"}), 500

        @self.app.route("/api/voice/capabilities")
        def api_voice_capabilities():
            """What the voice chat can do on this machine.

            Returns:
                HTTP response for the client.
            """
            from core.turn_end import ready
            return jsonify({"stt": self.stt is not None, "tts": self.tts is not None, "turn": self.stt is not None and ready(),
                            "stream": self.stream_fn is not None or self.process_fn is not None})

        @self.app.route("/api/voice/turn", methods=["POST"])
        def api_voice_turn():
            """Whether what was said so far sounds finished. The page asks this in a short pause, so that it needn't wait for a long
            one. The sound isn't kept.

            Returns:
                HTTP response for the client.
            """
            from core.live_voice import decode_audio
            from core.turn_end import finished
            if not self._check_rate_limit("turn:" + self._asks(), 120):
                return jsonify({"error": "Rate limit exceeded"}), 429
            audio = request.files.get("audio")
            raw = audio.read(2 * 1024 * 1024 + 1) if audio is not None else b""
            if not raw or len(raw) > 2 * 1024 * 1024:
                return jsonify({"error": "Send up to a minute of sound"}), 400
            try:
                return jsonify({"sure": finished(decode_audio(raw))})
            except Exception:
                logger.debug("[WebUI] the pause couldn't be judged", exc_info=True)
                return jsonify({"error": "Could not understand that audio"}), 400

        @self.app.route("/api/voice/converse", methods=["POST"])
        def api_voice_converse():
            """One turn of a spoken conversation. Send the utterance as 'audio' (16 kHz WAV from the page, or
            any format ffmpeg reads) or as 'text'; get back newline-delimited JSON events: what was heard, the reply
            as it's written, and each sentence's audio as soon as it is spoken. Closing the request (you started
            talking again) stops the reply.

            Returns:
                HTTP response for the client.
            """
            import threading
            from core.live_voice import LiveTurn
            if not (self.stream_fn or self.process_fn):
                return jsonify({"error": "Chat disabled"}), 503
            ip = self._asks()
            if not self._check_rate_limit(*(("wake:" + ip, 40) if request.form.get("wake") else (ip,))):
                return jsonify({"error": "Rate limit exceeded"}), 429
            stream_fn = self.stream_fn or (lambda t: iter([self.process_fn(t) or ""]))
            phone = phone_of(self)
            stream_fn = stream_from(origin_of(self), stream_fn, phone=phone)
            tts = self.tts
            turn = LiveTurn(stream_fn, (lambda s: tts.synthesize_wav_bytes(s)) if tts is not None else None,
                            (lambda a: self.stt.transcribe_audio(a)) if self.stt is not None else None,
                            acknowledge=float(getattr(tts, "acknowledge", 0) or 0) if tts is not None else 0.0)
            body = request.get_json(silent=True) if request.is_json else None
            text = ((body or {}).get("text") or request.form.get("text") or "").strip()
            speak = str((body or {}).get("speak", request.form.get("speak", "1"))).lower() not in ("0", "false", "no")
            audio = request.files.get("audio")
            heard_from_audio = False
            if not text and audio is not None:
                raw = audio.read(15 * 1024 * 1024 + 1)
                if len(raw) > 15 * 1024 * 1024:
                    return jsonify({"error": "Audio too large"}), 413
                if self.stt is None:
                    return jsonify({"error": "Voice input not available"}), 503
                try:
                    text = turn.hear(raw)
                except Exception:
                    logger.exception("[WebUI] converse: could not understand the audio")
                    return jsonify({"error": "Could not understand that audio"}), 400
                heard_from_audio = True
                from core.turn_end import hanging
                text = f"{str(request.form.get('before') or '')[:500]} {text}".strip()
                if request.form.get("patient") and hanging(text):             # "remind me to ...": the page listens on and sends the rest
                    return Response(json.dumps({"t": "more", "text": text.rstrip(" .…,")}) + "\n", mimetype="application/x-ndjson")
            if not text and not heard_from_audio:
                return jsonify({"error": "Send audio or text"}), 400
            if len(text) > MAX_TEXT_LENGTH:
                return jsonify({"error": "Too long"}), 413
            # Hands-free: only what begins with "Hey Hestia" counts, and anything else is forgotten.
            wake = str((body or {}).get("wake", request.form.get("wake", ""))).lower()
            if wake in ("1", "check"):
                awake, rest = woke(text)
                if not awake or wake == "check":
                    return Response(json.dumps({"t": "awake" if awake else "asleep"}) + "\n", mimetype="application/x-ndjson")
                text = rest
                if not text:
                    return Response(json.dumps({"t": "yes"}) + "\n", mimetype="application/x-ndjson")
            # The page still listens for a moment after an answer: people talking in the room are not asking her anything.
            if request.form.get("open") and heard_from_audio and not (getattr(self, "pending_fn", None) or (lambda: False))() and not meant(text) and certain(text) is None:
                return Response(json.dumps({"t": "asleep"}) + "\n", mimetype="application/x-ndjson")
            cancel = threading.Event()
            page = self._page()
            hub = self.live_hub

            def events():
                """Send what was heard, the text and the speech as they are ready.

                Yields:
                    Each item in turn.
                """
                yield json.dumps({"t": "heard", "text": text}) + "\n"
                if not text:
                    yield json.dumps({"t": "done", "text": "", "ms": {}}) + "\n"
                    return
                with hub.origin(page):
                    try:
                        for ev in turn.events(text, cancel, speak=speak):
                            if ev.get("t") == "done" and phone and phone.todo:
                                yield json.dumps({"t": "do", "do": phone.todo}) + "\n"
                            yield json.dumps(ev) + "\n"
                    finally:
                        cancel.set()

            return Response(stream_with_context(events()), mimetype="application/x-ndjson",
                            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

        @self.app.route("/api/stt", methods=["POST"])
        def api_stt():
            """Handle ``POST /api/stt``.

            Returns:
                HTTP response for the client.
            """
            if not self.stt:
                return jsonify({"error": "Voice input not available"}), 503

            audio_file = request.files.get("audio")
            if not audio_file:
                return jsonify({"error": "No audio uploaded"}), 400

            raw = audio_file.read()
            if not raw:
                return jsonify({"error": "Empty audio"}), 400
            if len(raw) > 15 * 1024 * 1024:  # 15MB — a few minutes of speech, plenty
                return jsonify({"error": "Audio too large"}), 413

            try:
                import ffmpeg
                import numpy as np

                # Decode whatever the browser recorded (webm/opus, ogg, wav...)
                # into raw float32 PCM at 16kHz mono — the exact format
                # HestiaSTT.transcribe_audio() expects.
                proc = (
                    ffmpeg
                    .input("pipe:0")
                    .output("pipe:1", format="f32le", acodec="pcm_f32le", ac=1, ar=16000)
                    .run_async(pipe_stdin=True, pipe_stdout=True, pipe_stderr=True)
                )
                out, err = proc.communicate(input=raw)
                if proc.returncode != 0:
                    logger.error(
                        "[WebUI] stt decode failed: %s",
                        (err or b"").decode("utf-8", "ignore")[-500:],
                    )
                    return jsonify({"error": "Could not decode audio"}), 400

                audio = np.frombuffer(out, dtype=np.float32)
                text = self.stt.transcribe_audio(audio)
                return jsonify({"text": text})
            except Exception:
                logger.exception("[WebUI] stt error")
                return jsonify({"error": "Transcription failed"}), 500

        @self.app.route("/api/tts", methods=["POST"])
        def api_tts():
            """Handle ``POST /api/tts``.

            Returns:
                HTTP response for the client.
            """
            if not self.tts:
                return jsonify({"error": "Voice output not available"}), 503

            if not request.is_json:
                return jsonify({"error": "JSON required"}), 415

            body = request.get_json(silent=True) or {}
            text = (body.get("text") or "").strip()
            if not text:
                return jsonify({"error": "Empty text"}), 400
            text = text[:MAX_TEXT_LENGTH]

            try:
                wav_bytes = self.tts.synthesize_wav_bytes(text)
                if not wav_bytes:
                    return jsonify({"error": "Synthesis failed"}), 500
                return Response(wav_bytes, mimetype="audio/wav")
            except Exception:
                logger.exception("[WebUI] tts error")
                return jsonify({"error": "Synthesis failed"}), 500

        # Live voice-pipeline state for the "listening" indicator and the
        # do-not-disturb toggle. The state comes from
        # the voice loop itself (core/voice_state.py), so the dot reflects
        # whether the *server's* microphone is actually open — which matters
        # when voice mode runs headless and there is no terminal to look at.
        @self.app.route("/api/voice/state")
        def api_voice_state():
            """Handle ``GET /api/voice/state``.

            Returns:
                HTTP response for the client.
            """
            if self.voice_state is None:
                return jsonify({
                    "active": False, "state": "inactive", "detail": None,
                    "mic_open": False, "dnd": False,
                    "dnd_remaining_minutes": None, "held_notifications": 0,
                })
            return jsonify(self.voice_state.snapshot())

        @self.app.route("/api/voice/dnd", methods=["POST"])
        def api_voice_dnd():
            """Handle ``POST /api/voice/dnd``.

            Returns:
                HTTP response for the client.
            """
            if self.voice_state is None:
                return jsonify({"error": "Voice state not available"}), 503
            body = request.get_json(silent=True) or {}
            on = body.get("on")
            if not isinstance(on, bool):
                return jsonify({"error": "'on' (true/false) required"}), 400
            minutes = body.get("minutes")
            if minutes is not None:
                if isinstance(minutes, bool) or not isinstance(minutes, (int, float)) \
                        or not (0 < minutes <= 24 * 60):
                    return jsonify({"error": "'minutes' must be between 0 and 1440"}), 400
            self.voice_state.set_dnd(on, minutes)
            return jsonify(self.voice_state.snapshot())

    # ── ADMIN ───────────────────────────────────────────

    def _register_admin_routes(self) -> None:
        """Add the addresses for looking after Hestia."""
        @self.app.route("/api/reload", methods=["POST"])
        def api_reload():
            """Handle ``POST /api/reload``.

            Returns:
                HTTP response for the client.
            """
            if not self.skill_loader:
                return jsonify({"error": "No loader"}), 503

            try:
                self.skill_loader.reload()
                return jsonify({"status": "ok"})
            except Exception:
                logger.exception("[WebUI] reload error")
                return jsonify({"error": "Failed"}), 500

    # ── PLUTO (finance) ─────────────────────────────────

    def _register_pluto_routes(self) -> None:
        """Add the addresses for money."""
        app = self.app

        @app.route("/api/pluto/expenses")
        def api_pluto_expenses():
            """Handle ``GET /api/pluto/expenses``.

            Returns:
                HTTP response for the client.
            """
            if not self.pluto:
                return jsonify([])
            try:
                limit = max(1, min(int(request.args.get("limit", 100)), 500))
                return jsonify(self.pluto.pf_manager.db.get_expenses(limit))
            except Exception:
                logger.exception("[WebUI] pluto expenses error")
                return jsonify([])

        @app.route("/api/pluto/totals")
        def api_pluto_totals():
            """Handle ``GET /api/pluto/totals``.

            Returns:
                HTTP response for the client.
            """
            if not self.pluto:
                return jsonify([])
            try:
                return jsonify({
                    "by_category": self.pluto.pf_manager.db.get_totals_by_category(),
                    "grand_total": self.pluto.pf_manager.db.get_grand_total(),
                })
            except Exception:
                logger.exception("[WebUI] pluto totals error")
                return jsonify({"by_category": [], "grand_total": 0})

        @app.route("/api/pluto/investments")
        def api_pluto_investments():
            """Handle ``GET /api/pluto/investments``.

            Returns:
                HTTP response for the client.
            """
            if not self.pluto:
                return jsonify([])
            try:
                return jsonify(self.pluto.pf_manager.db.get_investments())
            except Exception:
                logger.exception("[WebUI] pluto investments error")
                return jsonify([])

        @app.route("/api/pluto/portfolio")
        def api_pluto_portfolio():
            """Handle ``GET /api/pluto/portfolio``.

            Returns:
                HTTP response for the client.
            """
            if not self.pluto:
                return jsonify({"error": "Pluto disabled"}), 503
            try:
                return jsonify(self.pluto.portfolio_optimizer.optimize())
            except Exception:
                logger.exception("[WebUI] pluto portfolio error")
                return jsonify({"error": "Failed"}), 500

        # --- -------------------------------------------
        # Each returns the engine's {response, data, confidence} dict, 503 when
        # Pluto is off, and a generic 500 (details go to the log, not the page).

        def _pluto_call(label, fn):
            """Answer for a page about money, or say that Pluto is off.

            Args:
                label: Label text.
                fn: Function to call.

            Returns:
                HTTP response for the client.
            """
            if not self.pluto:
                return jsonify({"error": "Pluto disabled"}), 503
            try:
                return jsonify(fn())
            except Exception:
                logger.exception("[WebUI] pluto %s error", label)
                return jsonify({"error": "Failed"}), 500

        @app.route("/api/pluto/forecast")
        def api_pluto_forecast():
            """Handle ``GET /api/pluto/forecast``.

            Returns:
                HTTP response for the client.
            """
            try:
                days = max(1, min(int(request.args.get("days", 7)), 60))
            except ValueError:
                return jsonify({"error": "days must be a whole number"}), 400
            return _pluto_call("forecast", lambda: self.pluto.forecaster.forecast(horizon_days=days))

        @app.route("/api/pluto/backtest/sweep")
        def api_pluto_backtest_sweep():
            """Handle ``GET /api/pluto/backtest/sweep``.

            Returns:
                HTTP response for the client.
            """
            ticker = (request.args.get("ticker") or "").strip()[:30]
            if not ticker:
                return jsonify({"error": "ticker is required"}), 400
            return _pluto_call("sweep", lambda: self.pluto.backtester.sweep_sma_crossover(
                ticker,
                (request.args.get("fast") or "5 10 20")[:60],
                (request.args.get("slow") or "30 50 100")[:60],
                range_=(request.args.get("range") or "1y")[:4],
            ))

        @app.route("/api/pluto/data-sources")
        def api_pluto_data_sources():
            """Handle ``GET /api/pluto/data-sources``.

            Returns:
                HTTP response for the client.
            """
            from modules.pluto.throttle import MONITOR
            from modules.pluto.market_data import retry_settings
            return jsonify({"sources": MONITOR.snapshot(), "retry": retry_settings()})

        @app.route("/api/pluto/rebalance")
        def api_pluto_rebalance():
            """Handle ``GET /api/pluto/rebalance``.

            Returns:
                HTTP response for the client.
            """
            entities = {k: request.args[k][:30] for k in ("threshold", "contribution") if request.args.get(k)}
            return _pluto_call("rebalance", lambda: self.pluto.rebalancer.suggest(entities))

        @app.route("/api/pluto/quant-score")
        def api_pluto_quant_score():
            """Handle ``GET /api/pluto/quant-score``.

            Returns:
                HTTP response for the client.
            """
            ticker = (request.args.get("ticker") or "").strip()[:20]
            if not ticker:
                return jsonify({"error": "ticker is required"}), 400
            return _pluto_call("quant-score", lambda: self.pluto.mi_manager.explain_quant_score(ticker))

        @app.route("/api/pluto/explain")
        def api_pluto_explain():
            """Handle ``GET /api/pluto/explain``.

            Returns:
                HTTP response for the client.
            """
            name = (request.args.get("name") or "").strip()[:60]
            if not name:
                return jsonify({"error": "name is required"}), 400
            return _pluto_call("explain", lambda: self.pluto.explainer.explain({"name": name}))

        @app.route("/api/pluto/networth")
        def api_pluto_networth():
            """Handle ``GET /api/pluto/networth``.

            Returns:
                HTTP response for the client.
            """
            return _pluto_call("networth", lambda: self.pluto.networth.net_worth({}))

        @app.route("/api/pluto/receipt", methods=["POST"])
        def api_pluto_receipt():
            """Upload a receipt photo. The browser's file name is never used on disk.

            Returns:
                HTTP response for the client.
            """
            import os
            import tempfile
            from modules.pluto.receipts import IMAGE_EXTENSIONS, MAX_IMAGE_BYTES
            if not self.pluto:
                return jsonify({"error": "Pluto disabled"}), 503
            if (request.content_length or 0) > MAX_IMAGE_BYTES + 100_000:
                return jsonify({"error": "That image is larger than 10 MB."}), 413
            f = request.files.get("image")
            if f is None or not f.filename:
                return jsonify({"error": "Choose a photo first."}), 400
            ext = os.path.splitext(f.filename)[1].lower()
            if ext not in IMAGE_EXTENSIONS:
                return jsonify({"error": "Use a jpg, png, webp, bmp or tiff photo."}), 400
            fd, tmp = tempfile.mkstemp(suffix=ext, prefix="receipt_")
            try:
                with os.fdopen(fd, "wb") as out:
                    out.write(f.read(MAX_IMAGE_BYTES + 1))
                entities = {"image_path": tmp}
                for k in ("amount", "merchant", "confirm"):
                    if request.form.get(k):
                        entities[k] = request.form[k][:60]
                return jsonify(self.pluto.receipts.ingest(entities))
            except Exception:
                logger.exception("[WebUI] pluto receipt error")
                return jsonify({"error": "Failed"}), 500
            finally:
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    # ── ARTEMIS (habits/goals) ───────────────────────────

    def _register_artemis_routes(self) -> None:
        """Add the addresses for habits and goals."""
        app = self.app

        @app.route("/api/artemis/habits")
        def api_artemis_habits():
            """Handle ``GET /api/artemis/habits``.

            Returns:
                HTTP response for the client.
            """
            if not self.artemis:
                return jsonify([])
            try:
                habits = self.artemis.tracker.get_habits()
                return jsonify([h.to_dict() | {"name": name} for name, h in habits.items()])
            except Exception:
                logger.exception("[WebUI] artemis habits error")
                return jsonify([])

        @app.route("/api/artemis/goals")
        def api_artemis_goals():
            """Handle ``GET /api/artemis/goals``.

            Returns:
                HTTP response for the client.
            """
            if not self.artemis:
                return jsonify([])
            try:
                goals = self.artemis.tracker.get_goals()
                return jsonify([g.to_dict() | {"name": name} for name, g in goals.items()])
            except Exception:
                logger.exception("[WebUI] artemis goals error")
                return jsonify([])

        @app.route("/api/artemis/summary")
        def api_artemis_summary():
            """Handle ``GET /api/artemis/summary``.

            Returns:
                HTTP response for the client.
            """
            if not self.artemis:
                return jsonify({})
            try:
                return jsonify(self.artemis.tracker.summary())
            except Exception:
                logger.exception("[WebUI] artemis summary error")
                return jsonify({})

        @app.route("/api/artemis/habits/<name>/complete", methods=["POST"])
        def api_artemis_complete_habit(name):
            """Handle ``POST /api/artemis/habits/<name>/complete``.

            Args:
                name: Name to use.

            Returns:
                HTTP response for the client.
            """
            if not self.artemis:
                return jsonify({"error": "Artemis disabled"}), 503
            try:
                return jsonify(self.artemis.tracker.complete_habit(name))
            except Exception as exc:
                if type(exc).__name__ == "HabitNotFoundError":
                    return jsonify({"error": "There is no such habit"}), 404
                logger.exception("[WebUI] artemis complete_habit error")
                return jsonify({"error": "Failed"}), 500

        @app.route("/api/artemis/heatmap")
        def api_artemis_heatmap():
            """Per-habit completion grid for the Heatmap tab.

            ``since`` is the first day completion dates were recorded for
            that habit: earlier days are *unknown*, not missed, so the UI
            greys them out rather than painting them as failures.

            Returns:
                HTTP response for the client.
            """
            if not self.artemis:
                return jsonify({"days": [], "habits": []})
            try:
                from datetime import timedelta, timezone, datetime

                days = max(7, min(int(request.args.get("days", 84)), 180))
                local_today = getattr(self.artemis.tracker, "today", None)      # habits are dated where you are
                today = local_today() if callable(local_today) else datetime.now(timezone.utc).date()
                span = [(today - timedelta(days=i)).isoformat() for i in range(days - 1, -1, -1)]
                first = span[0]
                habits = []
                for name, info in sorted(self.artemis.tracker.habit_history().items()):
                    habits.append({
                        "name": name,
                        "since": info["since"],
                        "streak": info["streak"],
                        "done": [d for d in info["dates"] if d >= first],
                    })
                return jsonify({"days": span, "habits": habits})
            except Exception:
                logger.exception("[WebUI] artemis heatmap error")
                return jsonify({"days": [], "habits": []})

    # ── APOLLO (health dashboards) ───────────────────────

    def _register_apollo_routes(self) -> None:
        """Add the addresses for health."""
        app = self.app

        def _dashboard():
            """Collect the health figures for the wanted days.

            Returns:
                The health figures for the wanted days.
            """
            days = max(7, min(int(request.args.get("days", 30)), 180))
            return self.apollo.dashboard_data(days)

        @app.route("/api/apollo/dashboard")
        def api_apollo_dashboard():
            """Handle ``GET /api/apollo/dashboard``.

            Returns:
                HTTP response for the client.
            """
            if not self.apollo or not hasattr(self.apollo, "dashboard_data"):
                return jsonify({})
            try:
                return jsonify(_dashboard())
            except Exception:
                logger.exception("[WebUI] apollo dashboard error")
                return jsonify({})

        def _section(key):
            """Make an address that gives one part of the health figures.

            Args:
                key: Lookup key.

            Returns:
                An address that gives one part of the health figures.
            """
            def view():
                """Give one part of the health figures.

                Returns:
                    HTTP response for the client.
                """
                if not self.apollo or not hasattr(self.apollo, "dashboard_data"):
                    return jsonify([])
                try:
                    return jsonify(_dashboard().get(key, []))
                except Exception:
                    logger.exception("[WebUI] apollo %s error", key)
                    return jsonify([])
            return view

        for key in ("sleep", "weight", "water", "mood", "streaks", "steps"):
            app.add_url_rule(
                f"/api/apollo/{key}", endpoint=f"api_apollo_{key}", view_func=_section(key)
            )

    # ── CHRONOS (time/calendar) ──────────────────────────

    def _register_chronos_routes(self) -> None:
        """Add the addresses for time, weather and reminders."""
        app = self.app

        @app.route("/api/chronos/now")
        def api_chronos_now():
            """Handle ``GET /api/chronos/now``.

            Returns:
                HTTP response for the client.
            """
            if not self.chronos:
                return jsonify({})
            try:
                return jsonify(self.chronos.get_context())
            except Exception:
                logger.exception("[WebUI] chronos now error")
                return jsonify({})

        @app.route("/api/chronos/weather")
        def api_chronos_weather():
            """Handle ``GET /api/chronos/weather``.

            Returns:
                HTTP response for the client.
            """
            if not self.chronos:
                return jsonify({"error": "Chronos disabled"}), 503
            try:
                context = {}
                try:
                    context = self.memory.get_context() or {}
                except Exception:
                    logging.getLogger(__name__).debug("ignored error in api_chronos_weather", exc_info=True)
                return jsonify(self.chronos.handle("get_weather", {}, context))
            except Exception:
                logger.exception("[WebUI] chronos weather error")
                return jsonify({"error": "Failed"}), 500

    # ── ATHENA (document RAG) ────────────────────────────

    def _register_athena_routes(self) -> None:
        """Add the addresses for documents."""
        app = self.app

        @app.route("/api/athena/status")
        def api_athena_status():
            """Handle ``GET /api/athena/status``.

            Returns:
                HTTP response for the client.
            """
            if not self.athena:
                return jsonify({})
            try:
                return jsonify(self.athena.stats())
            except Exception:
                logger.exception("[WebUI] athena status error")
                return jsonify({})

        @app.route("/api/athena/query", methods=["POST"])
        def api_athena_query():
            """Handle ``POST /api/athena/query``.

            Returns:
                HTTP response for the client.
            """
            if not self.athena:
                return jsonify({"error": "Athena disabled"}), 503

            body = request.get_json(silent=True) or {}
            query = (body.get("query") or "").strip()
            if not query:
                return jsonify({"error": "Empty"}), 400
            if len(query) > MAX_TEXT_LENGTH:
                return jsonify({"error": "Too long"}), 413

            try:
                # "debug": true adds the semantic/BM25 score breakdown.
                entities = {"query": query}
                if body.get("debug"):
                    entities["debug"] = True
                return jsonify(self.athena.handle("search", entities, {}))
            except Exception:
                logger.exception("[WebUI] athena query error")
                return jsonify({"error": "Failed"}), 500

        @app.route("/api/athena/feedback", methods=["POST"])
        def api_athena_feedback():
            """Mark a source of the last search relevant / not relevant.
            Body: {"index": 2, "relevant": false} or {"file_name": "x.pdf", ...}.

            Returns:
                HTTP response for the client.
            """
            if not self.athena:
                return jsonify({"error": "Athena disabled"}), 503
            body = request.get_json(silent=True) or {}
            allowed = ("index", "file_name", "relevant", "subject", "module",
                       "page", "page_number", "chunk_number")
            entities = {k: body[k] for k in allowed if k in body}
            if not entities:
                return jsonify({"error": "Empty"}), 400
            try:
                return jsonify(self.athena.handle("mark_feedback", entities, {}))
            except Exception:
                logger.exception("[WebUI] athena feedback error")
                return jsonify({"error": "Failed"}), 500

        @app.route("/api/athena/ingest", methods=["POST"])
        def api_athena_ingest():
            """Start indexing in the background; poll /ingest-status.

            Returns:
                HTTP response for the client.
            """
            starter = getattr(self.athena, "start_ingest_background", None)
            if not callable(starter):
                return jsonify({"error": "Athena disabled"}), 503
            try:
                if starter():
                    return jsonify({"started": True}), 202
                return jsonify({"started": False, "error": "Already running"}), 409
            except Exception:
                logger.exception("[WebUI] athena ingest start error")
                return jsonify({"error": "Failed"}), 500

        @app.route("/api/athena/ingest-status")
        def api_athena_ingest_status():
            """Handle ``GET /api/athena/ingest-status``.

            Returns:
                HTTP response for the client.
            """
            getter = getattr(self.athena, "ingest_status", None)
            if not callable(getter):
                return jsonify({"running": False, "total": 0, "done": 0, "percent": 0})
            try:
                return jsonify(getter())
            except Exception:
                logger.exception("[WebUI] athena ingest status error")
                return jsonify({"running": False, "total": 0, "done": 0, "percent": 0})

        @app.route("/api/athena/citation-graph")
        def api_athena_citation_graph():
            """Which indexed papers cite which, as nodes/links JSON.

            Returns:
                HTTP response for the client.
            """
            getter = getattr(self.athena, "citation_graph", None)
            if not callable(getter):
                return jsonify({"error": "Athena disabled"}), 503
            try:
                return jsonify(getter(request.args.get("subject") or None))
            except Exception:
                logger.exception("[WebUI] athena citation graph error")
                return jsonify({"error": "Failed"}), 500

        @app.route("/api/athena/citation-graph/view")
        def api_athena_citation_graph_view():
            """The same graph as a self-contained interactive page (shown in an iframe).

            Returns:
                HTTP response for the client.
            """
            renderer = getattr(self.athena, "citation_graph_html", None)
            if not callable(renderer):
                return "Athena disabled", 503
            try:
                html = renderer(request.args.get("subject") or None, request.args.get("focus") or None)
                return html, 200, {"Content-Type": "text/html; charset=utf-8",
                                   "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'"}
            except Exception:
                logger.exception("[WebUI] athena citation graph view error")
                return "Could not build the citation graph.", 500

    # ── MNEMOSYNE (knowledge graph, study, quizzes) ──────

    def _register_mnemosyne_routes(self) -> None:
        """Add the addresses for the memory pages."""
        app = self.app

        @app.route("/api/mnemosyne/graph")
        def api_mnemosyne_graph():
            """Nodes and links for the force-directed graph view.

            Returns:
                HTTP response for the client.
            """
            getter = getattr(self.memory, "get_graph_data", None)
            if not callable(getter):
                return jsonify({"nodes": [], "links": []})
            try:
                max_nodes = max(1, min(int(request.args.get("max_nodes", 150)), 500))
                return jsonify(getter(max_nodes))
            except Exception:
                logger.exception("[WebUI] mnemosyne graph error")
                return jsonify({"nodes": [], "links": []})

        @app.route("/api/mnemosyne/web")
        def api_mnemosyne_web():
            """The memory web as nodes and links; ?focus=topic for one neighbourhood.

            Returns:
                HTTP response for the client.
            """
            web = getattr(self.memory, "memory_web", None)
            if web is None:
                return jsonify({"nodes": [], "links": []})
            try:
                sync = getattr(self.memory, "sync_memory_web", None)
                if callable(sync):
                    sync()
                max_nodes = max(1, min(int(request.args.get("max_nodes", 200)), 800))
                return jsonify(web.graph(max_nodes=max_nodes, focus=(request.args.get("focus") or None)))
            except Exception:
                logger.exception("[WebUI] memory web error")
                return jsonify({"nodes": [], "links": []})

        @app.route("/api/mnemosyne/web/view")
        def api_mnemosyne_web_view():
            """Interactive picture of the memory web (self-contained page, no internet needed).

            Returns:
                HTTP response for the client.
            """
            render = getattr(self.memory, "memory_web_html", None)
            if not callable(render):
                return Response("The memory web isn't available.", mimetype="text/plain", status=503)
            try:
                max_nodes = max(1, min(int(request.args.get("max_nodes", 220)), 800))
                return Response(render(request.args.get("focus") or None, max_nodes), mimetype="text/html")
            except Exception:
                logger.exception("[WebUI] memory web view error")
                return Response("Failed", mimetype="text/plain", status=500)

        @app.route("/api/mnemosyne/dashboard")
        def api_mnemosyne_dashboard():
            """Facts / summaries / DB size / embeddings.

            Returns:
                HTTP response for the client.
            """
            getter = getattr(self.memory, "get_memory_dashboard", None)
            if not callable(getter):
                return jsonify({})
            try:
                return jsonify(getter())
            except Exception:
                logger.exception("[WebUI] mnemosyne dashboard error")
                return jsonify({})

        @app.route("/api/mnemosyne/export")
        def api_mnemosyne_export():
            """Full memory backup as a download. ?format=json (default) or markdown.

            Returns:
                HTTP response for the client.
            """
            exporter = getattr(self.memory, "export_memory", None)
            if not callable(exporter):
                return jsonify({"error": "Export unavailable"}), 503
            fmt = "markdown" if request.args.get("format", "json").lower() in ("md", "markdown") else "json"
            try:
                body = exporter(fmt)
            except Exception:
                logger.exception("[WebUI] mnemosyne export error")
                return jsonify({"error": "Failed"}), 500
            ext, mime = ("md", "text/markdown") if fmt == "markdown" else ("json", "application/json")
            return Response(body, mimetype=mime, headers={
                "Content-Disposition": f"attachment; filename=hestia_memory.{ext}"})

        @app.route("/api/mnemosyne/learning")
        def api_mnemosyne_learning():
            """Study-card counts plus the per-subject quiz strength/weakness map.

            Returns:
                HTTP response for the client.
            """
            out: dict = {"study": {"total": 0, "due": 0, "new": 0}, "quiz": {}}
            try:
                store = getattr(self.memory, "study_store", None)
                if store is not None:
                    out["study"] = store.stats()
                    out["study"]["upcoming"] = [
                        {"key": c["fact_key"], "due": c["due_date"]}
                        for c in store.list_cards(limit=10)
                    ]
                quiz = getattr(self.memory, "quiz_engine", None)
                if quiz is not None:
                    out["quiz"] = quiz.get_strength_weakness_map()
            except Exception:
                logger.exception("[WebUI] mnemosyne learning error")
            return jsonify(out)

    # ── LOGIN ────────────────────────────────────

    def _register_login_routes(self) -> None:
        """Add the login page."""
        app = self.app

        @app.route("/api/auth/status")
        def api_auth_status():
            """Handle ``GET /api/auth/status``.

            Returns:
                HTTP response for the client.
            """
            return jsonify({"mode": self._auth_mode(),
                            "authenticated": self._is_authenticated()
                            if self._auth_mode() != "none" else True})

        @app.route("/login", methods=["GET", "POST"])
        def login():
            """Handle ``GET/POST /login``.

            Returns:
                HTTP response for the client.
            """
            if not self.auth.enabled:
                return redirect("/")
            nxt = safe_next(request.values.get("next"))
            if request.method == "GET":
                if session.get("auth") is True:
                    return redirect(nxt)
                return render_template("login.html", error=None, next=nxt)

            ip = request.remote_addr or "unknown"
            wait = self.auth.locked_for(ip)
            if wait:
                resp = render_template(
                    "login.html", next=nxt,
                    error=f"Too many attempts. Try again in {wait} seconds.")
                return Response(resp, status=429, headers={"Retry-After": str(wait)})

            supplied = request.form.get("password")
            if supplied is None and request.is_json:
                supplied = (request.get_json(silent=True) or {}).get("password")
            if not self.auth.verify(supplied or ""):
                locked = self.auth.record_failure(ip)
                logger.warning("[WebUI] failed login from %s", ip)
                msg = ("Too many attempts. Try again in a minute." if locked
                       else "That password is not right.")
                return Response(render_template("login.html", error=msg, next=nxt),
                                status=401)
            self.auth.record_success(ip)
            session.clear()           # fresh session: no fixation
            session["auth"] = True
            session.permanent = True
            return redirect(nxt, code=303)

        @app.route("/logout", methods=["POST"])
        def logout():
            """Handle ``POST /logout``.

            Returns:
                HTTP response for the client.
            """
            if not app.secret_key:                       # no password is set, so there is no session to end
                return redirect("/", code=303)
            session.clear()
            return redirect("/login", code=303)

    # ── TODAY + ACTIVITY ───────────────────

    _DASH_TTL = 20.0

    @staticmethod
    def _iso_utc(ts) -> Optional[str]:
        """SQLite stores 'YYYY-MM-DD HH:MM:SS' in UTC; give browsers an
        unambiguous ISO string (a bare one is read as *local* time).

        Args:
            ts: The time.

        Returns:
            Optional[str]: SQLite stores 'YYYY-MM-DD HH:MM:SS' in UTC; give browsers an unambiguous
                ISO string (a bare one is read as *local* time). None if ``not ts``.
        """
        if not ts:
            return None
        ts = str(ts)
        if re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", ts):
            return ts.replace(" ", "T") + "Z"
        return ts

    @staticmethod
    def _module_of(intent: str) -> str:
        """The module of an intent.

        Args:
            intent (str): Intent name.

        Returns:
            str: The module of an intent.
        """
        from core.web_live import module_for
        return module_for(intent)

    def _register_dashboard_routes(self) -> None:
        """Add the addresses for the Today page and the inbox."""
        app = self.app

        @app.route("/api/dashboard/today")
        def api_dashboard_today():
            """Handle ``GET /api/dashboard/today``.

            Returns:
                HTTP response for the client.
            """
            from core.web_dashboard import build_today
            now = time.monotonic()
            stamp, cached = self._dash_cache
            if cached is not None and now - stamp < self._DASH_TTL \
                    and not request.args.get("refresh"):
                return jsonify(cached)
            try:
                data = build_today(self)
            except Exception:
                logger.exception("[WebUI] dashboard error")
                return jsonify({"error": "Failed"}), 500
            self._dash_cache = (now, data)
            return jsonify(data)

        @app.route("/api/activity")
        def api_activity():
            """Handle ``GET /api/activity``.

            Returns:
                HTTP response for the client.
            """
            try:
                limit = max(1, min(int(request.args.get("limit", 50)), 200))
            except ValueError:
                return jsonify({"error": "invalid limit"}), 400
            module = (request.args.get("module") or "").strip().lower()
            try:
                rows = self.memory.db.get_recent_interactions(limit * 4 if module else limit)
            except Exception:
                logger.exception("[WebUI] activity error")
                return jsonify({"error": "Failed"}), 500

            items = []
            for r in reversed(rows):
                intent = r.get("intent") or "chat"
                items.append({
                    "kind": "message", "ts": self._iso_utc(r.get("pushed_at")),
                    "query": r.get("query"), "response": (r.get("response") or "")[:800],
                    "intent": intent, "module": self._module_of(intent),
                })
            for ev in self.live_hub.recent(100, ("reminder", "notification")):
                default_module = "chronos" if ev["type"] == "reminder" else "core"
                items.append({"kind": ev["type"], "ts": ev["ts"], "text": ev.get("text"),
                              "module": ev.get("module") or default_module})
            if module:
                items = [i for i in items if i["module"] == module]
            items.sort(key=lambda i: i.get("ts") or "", reverse=True)
            return jsonify({
                "items": items[:limit],
                "modules": sorted({i["module"] for i in items}),
            })

    # ── LIVE UPDATES ─────────────────────────────

    def _register_live_routes(self) -> None:
        """Add the stream that keeps open pages up to date."""
        @self.app.route("/api/live/stream")
        def api_live_stream():
            """Handle ``GET /api/live/stream``.

            Returns:
                HTTP response for the client.
            """
            sub = self.live_hub.subscribe(
                request.headers.get("Last-Event-ID") or request.args.get("last_id"))
            if sub is None:
                return jsonify({"error": "Too many live connections"}), 429
            return Response(
                self.live_hub.stream(sub), mimetype="text/event-stream",
                headers={"Cache-Control": "no-cache, no-transform",
                         "X-Accel-Buffering": "no"})

    # ── CROSS-MODULE SEARCH ──────────────────────

    def _register_search_routes(self) -> None:
        """Add the search over everything."""
        @self.app.route("/api/search")
        def api_search():
            """Handle ``GET /api/search``.

            Returns:
                HTTP response for the client.
            """
            from core.web_search import search_all, MAX_QUERY_LENGTH
            q = (request.args.get("q") or "").strip()
            if len(q) < 2:
                return jsonify({"error": "Type at least 2 characters"}), 400
            if len(q) > MAX_QUERY_LENGTH:
                return jsonify({"error": "Query too long"}), 400
            if not self._check_rate_limit("search:" + (request.remote_addr or "unknown")):
                return jsonify({"error": "Rate limit exceeded"}), 429
            try:
                limit = int(request.args.get("limit", 8))
            except ValueError:
                limit = 8
            return jsonify(search_all(self, q, limit))

    # ── SETTINGS ─────────────────────────────────

    def _register_settings_routes(self) -> None:
        """Add the settings page."""
        from core import web_settings

        @self.app.route("/api/settings", methods=["GET", "POST"])
        def api_settings():
            """Handle ``GET/POST /api/settings``.

            Returns:
                HTTP response for the client.
            """
            if self.config_path is None or not self.config_path.exists():
                return jsonify({"error": "Settings file not available"}), 503
            if request.method == "GET":
                try:
                    return jsonify({"settings": web_settings.read_settings(self.config_path),
                                    "file": self.config_path.name,
                                    "restart_required": True})
                except Exception:
                    logger.exception("[WebUI] settings read error")
                    return jsonify({"error": "Failed"}), 500
            if not request.is_json:
                return jsonify({"error": "JSON required"}), 415
            changes = (request.get_json(silent=True) or {}).get("changes")
            try:
                with self._settings_lock:
                    saved = web_settings.save_settings(self.config_path, changes)
            except web_settings.SettingsError as exc:
                return jsonify({"error": str(exc)}), 400
            except Exception:
                logger.exception("[WebUI] settings save error")
                return jsonify({"error": "Failed"}), 500
            logger.info("[WebUI] settings changed: %s", ", ".join(s["key"] for s in saved))
            return jsonify({"saved": saved, "restart_required": True,
                            "backup": self.config_path.name + ".bak"})

    # ── DATA EXPORT ──────────────────────────────

    def _register_export_routes(self) -> None:
        """Add the downloads of your data."""
        from core import web_export

        @self.app.route("/api/export/datasets")
        def api_export_datasets():
            """Handle ``GET /api/export/datasets``.

            Returns:
                HTTP response for the client.
            """
            return jsonify(web_export.available(self))

        @self.app.route("/api/export/<module>/<dataset>")
        def api_export_dataset(module: str, dataset: str):
            """Handle ``GET /api/export/<module>/<dataset>``.

            Args:
                module (str): The module to work with.
                dataset (str): Which data are wanted, such as ``habits``.

            Returns:
                HTTP response for the client.
            """
            fmt = (request.args.get("format") or "csv").lower()
            if fmt not in ("csv", "json"):
                return jsonify({"error": "format must be csv or json"}), 400
            try:
                rows = web_export.get_rows(self, module, dataset)
            except Exception:
                logger.exception("[WebUI] export error (%s/%s)", module, dataset)
                return jsonify({"error": "Failed"}), 500
            if rows is None:
                return jsonify({"error": "Unknown or unavailable dataset"}), 404
            body = (web_export.to_csv(rows) if fmt == "csv"
                    else web_export.to_json(module, dataset, rows))
            stamp = datetime.datetime.now().strftime("%Y%m%d")
            return Response(
                body,
                mimetype="text/csv; charset=utf-8" if fmt == "csv" else "application/json",
                headers={
                    "Content-Disposition":
                        f"attachment; filename=hestia_{module}_{dataset}_{stamp}.{fmt}",
                    "Cache-Control": "no-store",
                })

    # ── STATS ───────────────────────────────────────────

    def _get_stats(self) -> dict:
        """Count what is remembered.

        Returns:
            dict: A dictionary with the details.
        """
        try:
            data = self.memory.get_stats()
        except Exception:
            data = {}

        data["uptime"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        return data