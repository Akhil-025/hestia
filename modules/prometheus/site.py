"""
modules/prometheus/site.py

Is a site up, how fast does it answer and how long is its certificate good for.
"""
from __future__ import annotations

import logging
import re
import socket
import ssl
import time
import urllib.parse
from datetime import datetime, timezone
from http.client import responses
from typing import Callable, Optional

logger = logging.getLogger(__name__)


def normalise_url(raw: str) -> str:
    """Complete an address that was typed without ``https``.

    Args:
        raw (str): The address as it was typed.

    Returns:
        str: The cleaned url.
    """
    raw = (raw or "").strip().strip("\"'<>")
    if not raw:
        return ""
    if not re.match(r"^[a-z][a-z0-9+.-]*://", raw, re.I):
        raw = "https://" + raw
    return raw


def tls_expiry(host: str, port: int = 443, timeout: float = 5.0) -> Optional[datetime]:
    """When the certificate served by host expires (UTC), or None if it can't be read.

    Args:
        host (str): Host name or address.
        port (int): TCP port. Defaults to ``443``.
        timeout (float): Timeout in seconds. Defaults to ``5.0``.

    Returns:
        Optional[datetime]: When the certificate served by host expires (UTC), or None if it can't
            be read.
    """
    ctx = ssl.create_default_context()
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            with ctx.wrap_socket(sock, server_hostname=host) as tls:
                cert = tls.getpeercert()
        return datetime.fromtimestamp(ssl.cert_time_to_seconds(cert["notAfter"]), tz=timezone.utc)
    except Exception:
        logger.debug("tls_expiry(%s) failed", host, exc_info=True)
        return None


def check(url: str, *, get: Optional[Callable] = None, cert: Optional[Callable] = None,
               timeout: float = 10.0) -> dict:
    """Fetch a URL once. *get* defaults to requests.get; *cert* to tls_expiry (both injectable for tests).

    Args:
        url (str): URL to fetch or open.
        get (Optional[Callable]): *get* defaults to requests.get; *cert* to tls_expiry (both injectable for
            tests).
        cert (Optional[Callable]): *get* defaults to requests.get; *cert* to tls_expiry (both injectable for
            tests).
        timeout (float): Timeout in seconds. Defaults to ``10.0``.

    Returns:
        dict: The site check.
    """
    url = normalise_url(url)
    if not url:
        return {"ok": False, "error": "no address"}
    host = urllib.parse.urlparse(url).hostname or ""
    if get is None:
        import requests
        get = requests.get
    t0 = time.perf_counter()
    try:
        resp = get(url, timeout=timeout, allow_redirects=True, headers={"User-Agent": "Hestia-Prometheus/1.0"})
    except Exception as exc:
        kind = type(exc).__name__
        reason = ("the name doesn't resolve" if "NameResolution" in str(exc) or "getaddrinfo" in str(exc)
                  else "it timed out" if "Timeout" in kind
                  else "the connection was refused" if "refused" in str(exc).lower()
                  else "the TLS certificate is invalid" if "SSL" in kind or "certificate" in str(exc).lower()
                  else kind)
        return {"ok": False, "url": url, "host": host, "error": reason}
    ms = round((time.perf_counter() - t0) * 1000)
    out = {"ok": 200 <= resp.status_code < 400, "url": url, "host": host, "status": resp.status_code,
           "ms": ms, "final_url": getattr(resp, "url", url),
           "redirects": len(getattr(resp, "history", []) or [])}
    if url.startswith("https://") and host:
        exp = (cert or tls_expiry)(host)
        if exp is not None:
            out["tls_expires"] = exp.isoformat()
            out["tls_days_left"] = (exp - datetime.now(timezone.utc)).days
    return out


def format_check(r: dict) -> str:
    """Write how a site is doing.

    Args:
        r (dict): The result.

    Returns:
        str: The formatted site.
    """
    if not r.get("url"):
        return "Which site should I check?"
    if "status" not in r:
        return f"{r['host'] or r['url']} looks down: {r.get('error', 'no response')}."
    state = "is up" if r["ok"] else "answered with an error"
    text = f"{r['host']} {state}: HTTP {r['status']} {responses.get(r['status'], '')}".rstrip() + \
           f" in {r['ms']} ms"
    if r.get("redirects"):
        text += f" after {r['redirects']} redirect{'s' if r['redirects'] > 1 else ''} to {r['final_url']}"
    text += "."
    if "tls_days_left" in r:
        d = r["tls_days_left"]
        text += (f" Its certificate EXPIRED {-d} days ago." if d < 0 else
                 f" Its certificate expires in {d} days - renew soon." if d <= 14 else
                 f" Certificate valid for {d} more days.")
    return text
