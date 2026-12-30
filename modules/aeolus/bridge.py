"""
modules/aeolus/bridge.py

Talks to Home Assistant, the free hub that runs in your house and already speaks Matter, Thread, Zigbee, Z-Wave,
Wi-Fi, Bluetooth and MQTT, and links to Google Home, Apple Home and Alexa. Aeolus uses its local REST API, so nothing
goes to a cloud unless you set a ``fallback_url`` for when the local address can't be reached.

The access token comes from an environment variable, never from chat or the config file.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# Home Assistant domain -> how Aeolus names the kind of device. Anything else is ignored.
KINDS = {
    "light": "light", "switch": "switch", "fan": "fan", "climate": "climate", "cover": "cover", "lock": "lock", "sensor": "sensor",
    "binary_sensor": "detector", "camera": "camera", "alarm_control_panel": "alarm", "water_heater": "water heater", "humidifier": "humidifier",
    "media_player": "media", "vacuum": "vacuum", "valve": "valve", "update": "update", "person": "person", "device_tracker": "tracker",
    "scene": "scene", "script": "script", "siren": "siren", "lawn_mower": "mower", "input_boolean": "switch", "button": "button", "remote": "remote",
}
OFFLINE = ("unavailable",)
_ROOMS = ("{% for s in states if s.domain in " + repr(list(KINDS)) + " %}{{ s.entity_id }}|{{ area_name(s.entity_id) or '' }}|{{ floor_name(s.entity_id) or '' }}"
          "|{{ device_attr(s.entity_id, 'manufacturer') or '' }} {{ device_attr(s.entity_id, 'model') or '' }}\n{% endfor %}")


class HomeError(RuntimeError):
    """The house couldn't be reached or refused. The message is shown to the user."""


@dataclass
class Device:
    """One thing in the house, as Home Assistant or you reported it."""

    id: str
    name: str
    kind: str
    state: str = ""
    cls: str = ""                       # what it measures or is: "temperature", "motion", "garage"
    unit: str = ""
    room: str = ""
    floor: str = ""
    model: str = ""
    home: str = ""
    attrs: dict = field(default_factory=dict)
    changed: float = 0.0
    watts: float = 0.0                  # for a device you added by hand

    @property
    def online(self) -> bool:
        """Whether the device can be reached.

        Returns:
            bool: False when the hub reports it as unavailable.
        """
        return self.state not in OFFLINE

    @property
    def number(self) -> Optional[float]:
        """The state as a number.

        Returns:
            Optional[float]: The number, or None.
        """
        try:
            return float(self.state)
        except (TypeError, ValueError):
            return None


def _http(method: str, url: str, token: str, body: Any, timeout: float) -> bytes:
    """Send one request.

    Args:
        method (str): HTTP method.
        url (str): Address.
        token (str): Access token.
        body (Any): JSON body, or None.
        timeout (float): Seconds to wait.

    Returns:
        bytes: The reply.
    """
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    # A hub on your own network is never behind the system's web proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if _local(url) else urllib.request.build_opener()
    with opener.open(req, timeout=timeout) as r:
        return r.read()


def _local(url: str) -> bool:
    """Whether an address is on the home network.

    Args:
        url (str): The address.

    Returns:
        bool: True for private addresses and ``.local`` names.
    """
    host = urllib.parse.urlsplit(url).hostname or ""
    return bool(re.match(r"(localhost$|127\.|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|\[?::1|fe80:|fd)", host)) or host.endswith((".local", ".lan")) or "." not in host


def _stamp(text: Any) -> float:
    """An ISO time as seconds since 1970.

    Args:
        text (Any): The time.

    Returns:
        float: Seconds, or 0.
    """
    try:
        return datetime.fromisoformat(str(text)).timestamp()
    except ValueError:
        return 0.0


class HomeAssistant:
    """One Home Assistant, which is one property."""

    def __init__(self, name: str, url: str, token_env: str = "HOME_ASSISTANT_TOKEN", fallback_url: str = "", timeout: float = 8.0,
                 http: Optional[Callable[..., bytes]] = None) -> None:
        """Describe the hub; nothing is contacted yet.

        Args:
            name (str): The property's name.
            url (str): Its local address, such as ``http://homeassistant.local:8123``.
            token_env (str): Environment variable that holds the access token. Defaults to ``'HOME_ASSISTANT_TOKEN'``.
            fallback_url (str): Address to use when the local one can't be reached. Defaults to ``''``.
            timeout (float): Seconds to wait for a reply. Defaults to ``8.0``.
            http (Optional[Callable[..., bytes]]): Sends requests; for tests. Optional.
        """
        self.name, self.token_env, self.timeout = name, token_env, timeout
        self.urls = [u.rstrip("/") for u in (url, fallback_url) if u]
        self._http = http or _http
        self._rooms: dict[str, tuple[str, str, str]] = {}
        self._rooms_at = 0.0
        self.via = ""                                       # "local", "cloud" or "" when unreachable

    def _call(self, method: str, path: str, body: Any = None, timeout: Optional[float] = None) -> bytes:
        """Call the API at the local address, then at the fallback.

        Args:
            method (str): HTTP method.
            path (str): API path.
            body (Any): JSON body. Optional.
            timeout (Optional[float]): Seconds to wait. Optional.

        Returns:
            bytes: The reply.

        Raises:
            HomeError: If neither address works, or the hub refuses.
        """
        token = os.environ.get(self.token_env, "").strip()
        if not self.urls:
            raise HomeError(f"There is no address for {self.name}. Set aeolus.homes in the config.")
        if not token:
            raise HomeError(f"I have no access token for {self.name}. Create a long-lived token in Home Assistant (your profile, Security) and put it in .env as {self.token_env}.")
        last = ""
        for i, url in enumerate(self.urls):
            try:
                out = self._http(method, url + path, token, body, timeout or self.timeout)
                self.via = "cloud" if i else "local"
                return out
            except urllib.error.HTTPError as exc:
                if exc.code == 401:
                    raise HomeError(f"{self.name} refused my access token. Create a new one and put it in .env as {self.token_env}.") from exc
                detail = exc.read()[:200].decode("utf-8", "replace") if exc.fp else ""
                try:
                    detail = json.loads(detail).get("message", detail)
                except (ValueError, AttributeError):
                    pass
                raise HomeError(f"{self.name} refused that ({exc.code}): {detail}".rstrip(": ")) from exc
            except (OSError, urllib.error.URLError) as exc:
                last = str(getattr(exc, "reason", exc))
                # A command that timed out may have been carried out, so it isn't sent a second time.
                if method == "POST" and "timed out" in last and path.startswith("/api/services"):
                    raise HomeError(f"{self.name} didn't answer in time, so I don't know whether that worked.") from exc
        self.via = ""
        raise HomeError(f"I can't reach {self.name} ({last}). Is Home Assistant running, and is this laptop on the same network?")

    def _refresh_rooms(self) -> None:
        """Read which room, floor and model each device has; kept for ten minutes."""
        if self._rooms and time.monotonic() - self._rooms_at < 600:
            return
        try:
            text = self._call("POST", "/api/template", {"template": _ROOMS}).decode("utf-8")
        except HomeError:
            logger.debug("Aeolus: could not read rooms from %s.", self.name, exc_info=True)
            return
        rooms = {}
        for line in text.splitlines():
            p = line.strip().split("|")
            if len(p) == 4:
                rooms[p[0]] = (p[1], p[2], p[3].strip())
        self._rooms, self._rooms_at = rooms, time.monotonic()

    def devices(self) -> list[Device]:
        """Every device with its state now.

        Returns:
            list[Device]: Every device with its state now.

        Raises:
            HomeError: If the hub can't be reached.
        """
        rows = json.loads(self._call("GET", "/api/states"))
        self._refresh_rooms()
        out = []
        for r in rows:
            eid = str(r.get("entity_id", ""))
            kind = KINDS.get(eid.split(".")[0])
            if not kind:
                continue
            a = r.get("attributes") or {}
            room, floor, model = self._rooms.get(eid, ("", "", ""))
            out.append(Device(eid, str(a.get("friendly_name") or eid.split(".")[1].replace("_", " ")), kind, str(r.get("state", "")), str(a.get("device_class") or ""),
                              str(a.get("unit_of_measurement") or ""), room, floor, model, self.name, a, _stamp(r.get("last_changed"))))
        return out

    def sun(self) -> dict:
        """The next sunrise and sunset.

        Returns:
            dict: ``sunrise`` and ``sunset`` in seconds since 1970; empty when the hub doesn't say.
        """
        try:
            a = json.loads(self._call("GET", "/api/states/sun.sun")).get("attributes") or {}
        except HomeError:
            return {}
        return {"sunrise": _stamp(a.get("next_rising")), "sunset": _stamp(a.get("next_setting"))}

    def place(self) -> Optional[tuple[float, float]]:
        """Where the house is.

        Returns:
            Optional[tuple[float, float]]: Latitude and longitude, or None.
        """
        try:
            c = json.loads(self._call("GET", "/api/config"))
            return float(c["latitude"]), float(c["longitude"])
        except (HomeError, KeyError, TypeError, ValueError):
            return None

    def call(self, service: str, device: str = "", data: Optional[dict] = None) -> None:
        """Ask the hub to do something.

        Args:
            service (str): Such as ``light.turn_on``.
            device (str): The device's id. Defaults to ``''``.
            data (Optional[dict]): Extra values. Optional.

        Raises:
            HomeError: If it couldn't be done.
        """
        domain, name = service.split(".", 1)
        self._call("POST", f"/api/services/{domain}/{name}", {**({"entity_id": device} if device else {}), **(data or {})}, timeout=max(self.timeout, 15))

    def snapshot(self, device: str) -> bytes:
        """A still picture from a camera.

        Args:
            device (str): The camera's id.

        Returns:
            bytes: The image.

        Raises:
            HomeError: If the camera gave none.
        """
        return self._call("GET", f"/api/camera_proxy/{device}", timeout=20)

    def history(self, device: str, start: float) -> list[tuple[float, str]]:
        """What the hub recorded for one device.

        Args:
            device (str): Its id.
            start (float): From when, in seconds since 1970.

        Returns:
            list[tuple[float, str]]: Time and state, oldest first.
        """
        when = urllib.parse.quote(datetime.fromtimestamp(start).astimezone().isoformat())
        rows = json.loads(self._call("GET", f"/api/history/period/{when}?filter_entity_id={urllib.parse.quote(device)}&minimal_response&no_attributes", timeout=20))
        return [(_stamp(r.get("last_changed")), str(r.get("state"))) for r in (rows[0] if rows else [])]

    def flows(self) -> list[dict]:
        """Devices the hub has found on the network and that aren't set up yet.

        Returns:
            list[dict]: Each with ``title``.
        """
        try:
            rows = json.loads(self._call("GET", "/api/config/config_entries/flow"))
        except HomeError:
            return []
        out = []
        for r in rows if isinstance(rows, list) else []:
            ph = (r.get("context") or {}).get("title_placeholders") or {}
            out.append({"title": " ".join(x for x in (str(ph.get("name") or ""), f"({r.get('handler')})") if x)})
        return out
