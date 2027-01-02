"""
core/mcp/veil.py

Puts a token such as ``[[private-1]]`` in the place of everything in a text that Hestia knows belongs to you: names, contacts, places,
addresses, numbers, files. An app can work with the token and hand it back, and only here does it become the real value again.

It hides what Hestia knows and what has a telling form. A name she never heard of stays readable, which is why a module's texts are only
given to apps after you opened that module.
"""
from __future__ import annotations

import re
import threading

from core import cloud_gate
from core.redact import redact

TOKEN = re.compile(r"\[\[([a-z]+-\d+)\]\]")
_KIND = {"an e-mail address": "email", "a phone or account number": "number", "an identity number": "number", "a file on your computer": "file", "a network address": "address",
         "a link with a login in it": "link", "a home address": "address"}


class Veil:
    """The tokens of one app. The same value always gets the same token, so that the app can tell two people apart."""

    def __init__(self) -> None:
        """Begin without tokens."""
        self._to: dict[str, str] = {}
        self._from: dict[str, str] = {}
        self._lock = threading.Lock()

    def _token(self, value: str, kind: str) -> str:
        """The token of a value.

        Args:
            value (str): The real text.
            kind (str): Such as "email".

        Returns:
            str: Such as ``[[email-1]]``.
        """
        with self._lock:
            key = " ".join(value.lower().split())
            if key not in self._to:
                n = sum(t.startswith(f"[[{kind}-") for t in self._from) + 1
                self._to[key] = f"[[{kind}-{n}]]"
                self._from[self._to[key]] = value
            return self._to[key]

    def mask(self, text: str, given: str = "") -> str:
        """A text without anything that gives you away.

        Args:
            text (str): What an ability answered.
            given (str): What the app itself wrote; the words in it are no news to it. Defaults to ``''``.

        Returns:
            str: With tokens. A sentence that still holds something of yours is left out; when Hestia can't tell, all of them are.
        """
        out, known = redact(text or ""), " ".join(given.lower().split())
        for what, rx in cloud_gate.marks():
            if what == "a home address":                                            # only its beginning is recognised, so the whole sentence goes
                continue
            out = rx.sub(lambda m, k=_KIND.get(what, "private"): m[0] if m[0].lower() in known else self._token(m[0], k), out)
        try:
            mine = sorted(cloud_gate.mine(), key=len, reverse=True)
        except RuntimeError:
            return ""
        for x in mine:
            if x in known:
                continue
            parts = re.split(r"(\[\[[a-z]+-\d+\]\])", out)                            # never inside a token
            rx = re.compile(rf"(?<!\w){re.escape(x)}(?!\w)", re.I)
            out = "".join(p if i % 2 else rx.sub(lambda m: self._token(m[0], "private"), p) for i, p in enumerate(parts))
        lines = []
        for line in out.splitlines():
            keep = [s for s in re.split(r"(?<=[.!?]) +", line) if not self._shows(s, known)]
            lines.append(" ".join(keep) if keep or not line.strip() else "(a line was left out, because it holds something private)")
        return "\n".join(lines)

    @staticmethod
    def _shows(sentence: str, known: str) -> bool:
        """Whether a masked sentence still gives something away.

        Args:
            sentence (str): The sentence.
            known (str): What the app wrote itself, in small letters.

        Returns:
            bool: True if so.
        """
        bare = TOKEN.sub(" ", sentence)
        return bool(bare.strip()) and " ".join(bare.lower().split()) not in known and bool(cloud_gate.holds(bare, besides=known))

    def unmask(self, text: str) -> str:
        """The real text behind the tokens.

        Args:
            text (str): What an app wrote.

        Returns:
            str: With the values.

        Raises:
            ValueError: For a token that was never given out.
        """
        def real(m: re.Match) -> str:
            """One token.

            Args:
                m (re.Match): The token.

            Returns:
                str: Its value.
            """
            if m[0] not in self._from:
                raise ValueError(f"There is no {m[0]}. Use a token exactly as you got it")
            return self._from[m[0]]
        return TOKEN.sub(real, text or "")
