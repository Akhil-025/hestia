"""
core/web_push.py

Notifications that reach a phone, tablet or computer even when Hestia's page is closed (the Web Push standard).

Hestia signs each message with its own key (VAPID, RFC 8292) and encrypts it for that one browser (RFC 8291), so the
push service of Apple, Google, Mozilla or Microsoft that carries it can't read it. Only ``cryptography`` is needed.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

logger = logging.getLogger(__name__)

#: The push services of the browsers. Hestia posts to nothing else, so a made-up address can't turn it into a relay.
SERVICES = (".push.apple.com", "fcm.googleapis.com", ".push.services.mozilla.com", ".notify.windows.com")


def b64(data: bytes) -> str:
    """Encode for a URL.

    Args:
        data (bytes): The bytes.

    Returns:
        str: URL-safe base64 without padding.
    """
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def unb64(text: str) -> bytes:
    """Decode URL-safe base64.

    Args:
        text (str): The text, with or without padding.

    Returns:
        bytes: The bytes.
    """
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _point(key: Any) -> bytes:
    """A public key as 65 bytes.

    Args:
        key (Any): The public key.

    Returns:
        bytes: The uncompressed point.
    """
    return key.public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)


def _derive(salt: bytes, secret: bytes, info: bytes, size: int) -> bytes:
    """HKDF with SHA-256.

    Args:
        salt (bytes): Random bytes that make each key different.
        secret (bytes): The input.
        info (bytes): The purpose.
        size (int): Bytes wanted.

    Returns:
        bytes: The key.
    """
    return HKDF(algorithm=hashes.SHA256(), length=size, salt=salt, info=info).derive(secret)


def encrypt(text: bytes, p256dh: str, auth: str, *, salt: Optional[bytes] = None, sender: Any = None) -> bytes:
    """Encrypt a message for one browser (aes128gcm).

    Args:
        text (bytes): At most 3,000 bytes.
        p256dh (str): The browser's public key.
        auth (str): The browser's secret.
        salt (Optional[bytes]): 16 bytes; random when omitted. Optional.
        sender (Any): A one-time private key; new when omitted.

    Returns:
        bytes: The body to send.
    """
    salt, sender = salt or os.urandom(16), sender or ec.generate_private_key(ec.SECP256R1())
    theirs, mine = unb64(p256dh), _point(sender.public_key())
    shared = sender.exchange(ec.ECDH(), ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), theirs))
    secret = _derive(unb64(auth), shared, b"WebPush: info\x00" + theirs + mine, 32)
    key, nonce = _derive(salt, secret, b"Content-Encoding: aes128gcm\x00", 16), _derive(salt, secret, b"Content-Encoding: nonce\x00", 12)
    return salt + (4096).to_bytes(4, "big") + bytes([len(mine)]) + mine + AESGCM(key).encrypt(nonce, text + b"\x02", None)


class WebPush:
    """Sends notifications to browsers."""

    def __init__(self, key_file: str, contact: str = "mailto:hestia@localhost.invalid", services: tuple = SERVICES, opener: Optional[Callable] = None) -> None:
        """Load the signing key, or make one.

        Args:
            key_file (str): Where the key is kept.
            contact (str): Who runs this sender, as the standard asks. Defaults to an address that goes nowhere.
            services (tuple): Allowed hosts; one that starts with a dot allows everything below it.
            opener (Optional[Callable]): Sends a request; the standard library's when omitted. Optional.
        """
        self._path, self._contact, self._services, self._open = Path(key_file), contact, services, opener or urllib.request.urlopen
        if self._path.exists():
            self._key = serialization.load_pem_private_key(self._path.read_bytes(), password=None)
        else:
            self._key = ec.generate_private_key(ec.SECP256R1())
            self._path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self._path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(self._key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        self.public = b64(_point(self._key.public_key()))

    def allowed(self, endpoint: str) -> bool:
        """Whether an address belongs to a browser's push service.

        Args:
            endpoint (str): The address.

        Returns:
            bool: True if so.
        """
        u = urllib.parse.urlsplit(str(endpoint or ""))
        host = (u.hostname or "").lower()
        return u.scheme == "https" and any(host.endswith(s) if s.startswith(".") else host == s for s in self._services)

    def _token(self, endpoint: str) -> str:
        """The signed statement of who is sending.

        Args:
            endpoint (str): Where to.

        Returns:
            str: A JWT for that service, valid for twelve hours.
        """
        u = urllib.parse.urlsplit(endpoint)
        part = ".".join(b64(json.dumps(x, separators=(",", ":")).encode()) for x in ({"typ": "JWT", "alg": "ES256"}, {"aud": f"{u.scheme}://{u.netloc}", "exp": int(time.time()) + 43200, "sub": self._contact}))
        r, s = decode_dss_signature(self._key.sign(part.encode(), ec.ECDSA(hashes.SHA256())))
        return f"{part}.{b64(r.to_bytes(32, 'big') + s.to_bytes(32, 'big'))}"

    def send(self, sub: dict, message: dict, *, urgent: bool = False, ttl: int = 6 * 3600) -> str:
        """Send one notification.

        Args:
            sub (dict): The browser's subscription.
            message (dict): What the page's service worker shows.
            urgent (bool): Whether it may wake a sleeping phone. Defaults to ``False``.
            ttl (int): Seconds the service keeps it for a device that is off. Defaults to six hours.

        Returns:
            str: ``sent``, ``gone`` (the browser no longer wants them) or ``failed``.
        """
        endpoint, keys = str(sub.get("endpoint") or ""), sub.get("keys") or {}
        if not self.allowed(endpoint):
            return "gone"
        try:
            body = encrypt(json.dumps(message, ensure_ascii=False).encode()[:3000], keys["p256dh"], keys["auth"])
            req = urllib.request.Request(endpoint, data=body, method="POST", headers={
                "Content-Encoding": "aes128gcm", "Content-Type": "application/octet-stream", "TTL": str(ttl), "Urgency": "high" if urgent else "normal",
                "Authorization": f"vapid t={self._token(endpoint)}, k={self.public}"})
            with self._open(req, timeout=10):
                return "sent"
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 410):
                return "gone"
            logger.warning("The push service answered %s.", exc.code)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("A notification couldn't be sent (%s).", type(exc).__name__)
        return "failed"
