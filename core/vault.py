"""
core/vault.py

Keeps passwords, keys and tokens encrypted. The key that opens them is in the system's own keychain (Windows Credential
Manager, macOS Keychain, Secret Service) when the ``keyring`` package is there, and otherwise in a file only you can read.

Hestia never says a stored value aloud and never puts one in a chat reply; ``scripts/vault.py`` shows it in your terminal.
A config value written as ``vault:NAME`` is replaced when Hestia starts.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

from cryptography.fernet import Fernet, InvalidToken

logger = logging.getLogger(__name__)
_SERVICE = "hestia-vault"


class Vault:
    """The encrypted store."""

    def __init__(self, folder: str = "data/vault", keychain: bool = True) -> None:
        """Open the vault.

        Args:
            folder (str): Where it is kept. Defaults to ``'data/vault'``.
            keychain (bool): Use the system's keychain if possible. Defaults to ``True``.
        """
        self._dir, self._lock = Path(folder), threading.RLock()
        self._dir.mkdir(parents=True, exist_ok=True)
        self._file = self._dir / "vault.json"
        self.where = "a file"
        self._box = Fernet(self._key(keychain))

    def _key(self, keychain: bool) -> bytes:
        """The key, made on first use.

        Args:
            keychain (bool): Whether to use the system's keychain.

        Returns:
            bytes: The key, made on first use.
        """
        file = self._dir / "vault.key"
        user = str(self._dir.resolve())
        if keychain and not file.exists():
            try:
                import keyring
                have = keyring.get_password(_SERVICE, user)
                if not have and not self._file.exists():
                    have = Fernet.generate_key().decode()
                    keyring.set_password(_SERVICE, user, have)
                    if keyring.get_password(_SERVICE, user) != have:
                        have = None
                if have:
                    self.where = "the system's keychain"
                    return have.encode()
            except Exception as exc:                       # no keychain on this system, or a locked one
                logger.info("No system keychain (%s); the vault's key is kept in a file.", type(exc).__name__)
        if not file.exists():
            if self._file.exists():
                raise RuntimeError("The vault's key is missing from the keychain. Restore it, or delete data/vault to start again.")
            fd = os.open(file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(Fernet.generate_key())
        return file.read_bytes().strip()

    def _all(self) -> dict:
        """Everything stored, still encrypted.

        Returns:
            dict: Name to ``value``, ``note`` and ``changed``.
        """
        return json.loads(self._file.read_text(encoding="utf-8")) if self._file.exists() else {}

    def _write(self, doc: dict) -> None:
        """Replace the file in one move.

        Args:
            doc (dict): The content.
        """
        part = self._file.with_suffix(".part")
        with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
        part.replace(self._file)

    def put(self, name: str, value: str, note: str = "") -> None:
        """Store a secret.

        Args:
            name (str): Its name.
            value (str): The secret.
            note (str): What it is for. Defaults to ``''``.
        """
        with self._lock:
            self._write({**self._all(), name.strip().lower(): {"value": self._box.encrypt(value.encode()).decode(), "note": note, "changed": time.time()}})

    def get(self, name: str) -> Optional[str]:
        """Read a secret.

        Args:
            name (str): Its name.

        Returns:
            Optional[str]: The secret, or None.

        Raises:
            RuntimeError: When the key doesn't fit.
        """
        row = self._all().get(name.strip().lower())
        if row is None:
            return None
        try:
            return self._box.decrypt(row["value"].encode()).decode()
        except InvalidToken:
            raise RuntimeError("The vault's key doesn't fit its content") from None

    def names(self) -> list[dict]:
        """What is stored, without the secrets.

        Returns:
            list[dict]: ``name``, ``note`` and ``changed``.
        """
        return [{"name": k, "note": v.get("note", ""), "changed": v["changed"]} for k, v in sorted(self._all().items())]

    def drop(self, name: str) -> bool:
        """Delete a secret.

        Args:
            name (str): Its name.

        Returns:
            bool: Whether it existed.
        """
        with self._lock:
            doc = self._all()
            had = doc.pop(name.strip().lower(), None) is not None
            self._write(doc)
            return had

    def fill(self, config: Any) -> Any:
        """Replace every ``vault:NAME`` in a config.

        Args:
            config (Any): The config or a part of it.

        Returns:
            Any: The same with the secrets in place; an unknown name becomes empty.
        """
        if isinstance(config, dict):
            return {k: self.fill(v) for k, v in config.items()}
        if isinstance(config, list):
            return [self.fill(v) for v in config]
        if isinstance(config, str) and config.startswith("vault:"):
            v = self.get(config[6:])
            if v is None:
                logger.error("The config asks for the secret %r, which isn't in the vault.", config[6:])
            return v or ""
        return config
