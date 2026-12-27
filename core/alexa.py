"""
core/alexa.py

Hestia on an Amazon Echo: "Alexa, ask my hestia what is on today".

Amazon sends what you said to an address on the internet and speaks what comes back. That address is a tunnel you start yourself
(``docs/DEVICES.md``, Part 10), and it leads to a small server of its own on this computer. Nothing but the Echo's requests can be
reached there: not the web pages, not the other addresses.

Off by default. When it is on, every request must

* carry Amazon's signature, made with a certificate for ``echo-api.amazon.com``,
* be at most 150 seconds old,
* come from your own skill (``alexa.skill_id``).

An Echo doesn't tell Hestia who is speaking. So the modules in ``alexa.keep_private`` (money, mail, health and more) don't answer
there, a "yes" only counts for a question asked on that Echo, and the laptop can't be changed from it.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as Late
from datetime import datetime, timedelta, timezone
from pathlib import PurePosixPath
from typing import Any, Callable, Iterable, Optional
from urllib.parse import unquote, urlparse

from core.request_origin import request_from, shared_speakers

logger = logging.getLogger(__name__)

SIGNER = "echo-api.amazon.com"
MAX_AGE = 150.0                     # seconds a request may be old, as Amazon demands
WAIT = 6.5                          # Alexa gives up after 8 seconds
MOST = 1500                         # characters to read out; the rest is on the other devices
BIG = 64 * 1024                     # the largest request that is read
PRIVATE = ("pluto", "hermes", "apollo", "soteria", "tethys", "charon", "mnemosyne", "oracle", "ares")
#: Of Hestia's own abilities only these answer on an Echo; the others show, approve or change what is yours.
OPEN = frozenset({"chat", "get_system_info", "clarify_intent", "ask_free_model", "answer_check", "safety_stop", "device_ring", "alexa_status", "alexa_connect",
                  "team_run", "team_report", "team_stop", "team_rate", "team_who", "team_teach", "team_lesson", "team_lessons"})

#: How requests begin. Alexa only passes free words on when a fixed word stands before them, and doesn't say which one it was,
#: so each beginning is an intent of its own.
STARTS = (
    "what", "what's", "how", "how's", "who", "who's", "when", "where", "why", "which", "is", "are", "do", "does", "did", "can", "could", "should",
    "will", "would", "am", "have", "has", "was", "were", "tell me", "give me", "show me", "remind me", "help me", "teach me", "wake me", "add", "set", "start",
    "stop", "pause", "play", "put", "turn", "switch", "make", "create", "write", "find", "search", "look", "open", "close", "read", "send", "log", "note",
    "remember", "forget", "list", "plan", "book", "check", "convert", "calculate", "explain", "translate", "suggest", "recommend", "cancel", "delete",
    "remove", "save", "move", "mark", "my", "the", "i", "i'm", "i've", "i want", "let's", "good", "compare", "sum up", "summarize", "cook", "track", "record",
    "schedule", "change", "next", "quiz me", "test me", "any", "in", "on", "at", "for", "dim", "lock", "define", "spell", "run", "finish", "complete",
    "show", "give", "tell", "watch", "summarise", "go", "keep", "analyse", "simulate", "use", "prepare", "split", "review", "draft", "scan", "learn", "rank",
    "surprise", "snooze", "clear", "get", "pick", "update", "build", "solve", "research", "roll", "take", "name", "imagine", "brainstorm", "invent", "that",
)
HELP = "Begin with a word such as what, add, remind me, play or turn. For example: what is the weather tomorrow. What would you like?"
UNKNOWN = "I didn't catch that. " + HELP


def slug(start: str) -> str:
    """Name the intent for a beginning; Alexa allows letters and underscores only.

    Args:
        start (str): The beginning, such as ``remind me``.

    Returns:
        str: The intent's name, such as ``Say_remind_me``.
    """
    return "Say_" + re.sub(r"[^a-z]+", "_", start.replace("'", "_"))


_BY_NAME = {slug(s): s for s in STARTS}


def model(invocation: str = "my hestia") -> dict:
    """The description of the skill that is pasted into Amazon's developer console.

    Args:
        invocation (str): What you call Hestia towards Alexa; Amazon wants two words. Defaults to ``'my hestia'``.

    Returns:
        dict: The interaction model, ready to be written as JSON.

    Raises:
        ValueError: If the name has fewer than two words, capitals, or a word that Alexa keeps for itself.
    """
    words = invocation.split()
    if len(words) < 2 or not re.fullmatch(r"[a-z' ]+", invocation) or set(words) & {"alexa", "amazon", "echo", "skill", "app", "the", "a", "an", "ask", "tell", "open", "start"}:
        raise ValueError("The name for Alexa needs at least two words in small letters, without words such as alexa, echo, skill, ask or the")
    own = [{"name": slug(s), "slots": [{"name": "request", "type": "AMAZON.SearchQuery"}], "samples": [s + " {request}"]} for s in STARTS]
    ready = ("CancelIntent", "HelpIntent", "StopIntent", "YesIntent", "NoIntent", "FallbackIntent", "NavigateHomeIntent")
    return {"interactionModel": {"languageModel": {"invocationName": invocation, "types": [], "intents": [{"name": "AMAZON." + n, "samples": []} for n in ready] + own}}}


# ---------------------------------------------------------------------------
# Is it really Amazon?
# ---------------------------------------------------------------------------

class Refused(Exception):
    """A request that isn't from Amazon, is too old or belongs to another skill."""


def certificate_url(url: str) -> str:
    """Accept an address only where Amazon keeps its certificates.

    Args:
        url (str): The address that came with the request.

    Returns:
        str: The tidied address.

    Raises:
        Refused: If it is any other address.
    """
    p = urlparse(url or "")
    parts: list[str] = []
    for part in PurePosixPath(unquote(p.path)).parts:
        if part == "..":
            parts = parts[:-1]
        elif part not in ("/", "."):
            parts.append(part)
    try:
        port = p.port
    except ValueError as exc:
        raise Refused("strange certificate address") from exc
    if p.scheme.lower() != "https" or (p.hostname or "").lower() != "s3.amazonaws.com" or port not in (None, 443) or parts[:1] != ["echo.api"] or len(parts) < 2 or p.username:
        raise Refused("the certificate isn't kept by Amazon")
    return "https://s3.amazonaws.com/" + "/".join(parts)


def _fetch(url: str) -> bytes:
    """Fetch a certificate.

    Args:
        url (str): Its address.

    Returns:
        bytes: The certificates as text (PEM).
    """
    import requests
    r = requests.get(url, timeout=4, allow_redirects=False)
    r.raise_for_status()
    return r.content[:BIG]


def _roots() -> list:
    """The certificate authorities that browsers trust.

    Returns:
        list: Their certificates.
    """
    import certifi
    from cryptography import x509
    with open(certifi.where(), "rb") as f:
        return x509.load_pem_x509_certificates(f.read())


def check_chain(pem: bytes, now: datetime, roots: Iterable[Any]) -> Any:
    """Follow the certificates from the signer up to an authority that browsers trust.

    Args:
        pem (bytes): The signer's certificate, followed by those that vouch for it.
        now (datetime): The present time.
        roots (Iterable[Any]): The trusted authorities.

    Returns:
        Any: The signer's certificate.

    Raises:
        Refused: If a certificate is missing, outdated, or made out to somebody else.
    """
    from cryptography import x509
    try:
        chain = x509.load_pem_x509_certificates(pem)
        names = chain[0].extensions.get_extension_for_class(x509.SubjectAlternativeName).value.get_values_for_type(x509.DNSName)
    except (ValueError, IndexError, x509.ExtensionNotFound) as exc:
        raise Refused("unreadable certificate") from exc
    if SIGNER not in names:
        raise Refused("the certificate belongs to somebody else")
    roots = list(roots)

    def vouches(above: Any, below: Any) -> bool:
        """Whether one certificate vouches for another.

        Args:
            above (Any): The one that may vouch.
            below (Any): The one that needs it.

        Returns:
            bool: True if it is an authority, is valid now, and signed the other one.
        """
        try:
            if not above.extensions.get_extension_for_class(x509.BasicConstraints).value.ca or not above.not_valid_before_utc <= now <= above.not_valid_after_utc:
                return False
            below.verify_directly_issued_by(above)
            return True
        except Exception:                                                     # wrong name, wrong signature or no such entry
            return False

    here = chain[0]
    if not here.not_valid_before_utc <= now <= here.not_valid_after_utc:
        raise Refused("the certificate is out of date")
    for _ in range(len(chain) + 1):
        if any(vouches(r, here) for r in roots if r.subject == here.issuer):
            return chain[0]
        step = next((c for c in chain[1:] if c.subject == here.issuer and c is not here and vouches(c, here)), None)
        if step is None:
            break
        here = step
    raise Refused("nobody trusted vouches for the certificate")


class Gatekeeper:
    """Checks that a request comes from Amazon, is fresh and is meant for your skill."""

    def __init__(self, skill_id: str, fetch: Callable[[str], bytes] = _fetch, roots: Callable[[], list] = _roots, clock: Callable[[], float] = time.time) -> None:
        """Set up the checks.

        Args:
            skill_id (str): Your skill's number at Amazon.
            fetch (Callable[[str], bytes]): Fetches a certificate; for tests. Defaults to ``_fetch``.
            roots (Callable[[], list]): Gives the trusted authorities; for tests. Defaults to ``_roots``.
            clock (Callable[[], float]): Gives the time; for tests. Defaults to ``time.time``.
        """
        self.skill_id, self._fetch, self._roots, self._clock = skill_id, fetch, roots, clock
        self._known: dict[str, tuple[bytes, float]] = {}

    def check(self, body: bytes, address: str, signature: str) -> dict:
        """Check a request.

        Args:
            body (bytes): What was sent, exactly as it came.
            address (str): Where the certificate is (``SignatureCertChainUrl``).
            signature (str): The signature (``Signature-256``).

        Returns:
            dict: The request.

        Raises:
            Refused: If anything is wrong with it.
        """
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import padding
        url, now = certificate_url(address), self._clock()
        pem, until = self._known.get(url, (b"", 0.0))
        if until < now:
            try:
                pem = self._fetch(url)
            except Exception as exc:
                raise Refused("the certificate can't be fetched") from exc
        signer = check_chain(pem, datetime.fromtimestamp(now, timezone.utc), self._roots())
        self._known = {url: (pem, now + timedelta(hours=6).total_seconds())}
        try:
            signer.public_key().verify(base64.b64decode(signature or "", validate=True), body, padding.PKCS1v15(), hashes.SHA256())
        except (InvalidSignature, ValueError, AttributeError, TypeError) as exc:
            raise Refused("wrong signature") from exc
        try:
            data = json.loads(body)
            sent = datetime.fromisoformat(str(data["request"]["timestamp"]).replace("Z", "+00:00"))
            sent = sent if sent.tzinfo else sent.replace(tzinfo=timezone.utc)
            skill = (data.get("context") or {}).get("System", {}).get("application", {}).get("applicationId") or data["session"]["application"]["applicationId"]
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise Refused("unreadable request") from exc
        if abs(now - sent.timestamp()) > MAX_AGE:
            raise Refused("the request is too old")
        if not self.skill_id or skill != self.skill_id:
            raise Refused("the request is for another skill")
        return data


# ---------------------------------------------------------------------------
# The conversation
# ---------------------------------------------------------------------------

def spoken(text: str) -> str:
    """Make an answer fit for being read out: no signs, and not endless.

    Args:
        text (str): The answer.

    Returns:
        str: At most ``MOST`` characters, cut after a sentence.
    """
    from core.live_voice import speech_text
    t = speech_text(text) or "Done."
    if len(t) <= MOST:
        return t
    cut = t[:MOST]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return (cut[:end + 1] if end > MOST // 3 else cut.rsplit(" ", 1)[0] + ".") + " The rest is on your other devices."


def reply(text: str, stay: bool = False, again: str = "") -> dict:
    """Write an answer in the form that Alexa reads.

    Args:
        text (str): What to say; nothing is said when it is empty.
        stay (bool): Whether to go on listening. Defaults to ``False``.
        again (str): What to ask when nobody answers. Defaults to ``''``.

    Returns:
        dict: The answer for Alexa.
    """
    r: dict[str, Any] = {"shouldEndSession": not stay}
    if text:
        r["outputSpeech"] = {"type": "PlainText", "text": text}
    if stay:
        r["reprompt"] = {"outputSpeech": {"type": "PlainText", "text": again or "Anything else?"}}
    return {"version": "1.0", "response": r}


class AlexaSkill:
    """What Hestia answers on an Echo."""

    def __init__(self, config: Optional[dict], process: Callable[[str], str], *, pending: Optional[Callable[[], bool]] = None, wait: float = WAIT, gatekeeper: Optional[Gatekeeper] = None) -> None:
        """Set up the skill; ``start`` opens its server.

        Args:
            config (Optional[dict]): The part ``alexa`` of the settings.
            process (Callable[[str], str]): Answers a request.
            pending (Optional[Callable[[], bool]]): Says whether something waits for your yes. Optional.
            wait (float): How many seconds an answer may take before Alexa says that it takes longer. Defaults to ``WAIT``.
            gatekeeper (Optional[Gatekeeper]): Checks requests; for tests. Optional.
        """
        c = config if isinstance(config, dict) else {}
        self.enabled = bool(c.get("enabled", False))
        self.skill_id = str(c.get("skill_id") or "").strip()
        self.invocation = str(c.get("invocation") or "my hestia").strip().lower()
        self.port = int(c.get("port") or 5055)
        private = c.get("keep_private")
        self.private = frozenset(str(m).lower() for m in (PRIVATE if private is None else private))
        self.allowed = frozenset(str(m).lower() for m in c.get("allow") or ())
        self._process, self._pending, self._wait = process, pending, wait
        self.gatekeeper = gatekeeper or Gatekeeper(self.skill_id)
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="Alexa")
        shared_speakers["alexa"] = self.silent                                 # so that nothing private is ever said there
        self._lock = threading.Lock()
        self._slow: dict[str, Future] = {}
        self._asked: set[str] = set()
        self._times: list[float] = []
        self._server: Any = None
        self.running = False
        self.last = ""                                                         # when an Echo last asked, for the status
        self.refused = 0

    # -- requests -----------------------------------------------------------
    def silent(self, module: str, intent: str = "") -> bool:
        """Whether something stays unsaid on an Echo. The orchestrator asks this before any module answers.

        Args:
            module (str): The module's name.
            intent (str): What is asked. Defaults to ``''``.

        Returns:
            bool: True for private modules and intents, and for most of Hestia's own abilities.
        """
        m, i = module.lower(), intent.lower()
        if m in self.private or i in self.private or f"{m}_{i}" in self.private:
            return True
        return m == "core" and bool(i) and i not in OPEN and i not in self.allowed

    def _work(self, text: str) -> tuple[str, bool]:
        """Answer a request as one that came from an Echo.

        Args:
            text (str): The request.

        Returns:
            tuple[str, bool]: What to say, and whether Hestia waits for an answer.
        """
        from core.voice_commands import parse_voice_command
        if parse_voice_command(text) is not None:                              # "what did you say" could repeat what was said elsewhere
            return "That only works where I speak myself.", False
        with request_from("alexa", user="alexa"):
            out = self._process(text) or "Done."
        waiting = bool(self._pending()) if callable(self._pending) else False
        return out, waiting or out.rstrip().endswith("?")

    def _told(self, session: str, job: Future, stay: bool) -> dict:
        """Give an answer, or say that it takes a moment.

        Args:
            session (str): The conversation.
            job (Future): The work.
            stay (bool): Whether to go on listening afterwards.

        Returns:
            dict: The answer for Alexa.
        """
        try:
            text, waiting = job.result(timeout=self._wait)
        except Late:
            with self._lock:
                self._slow = {**dict(list(self._slow.items())[-7:]), session: job}
            return reply("That takes a moment. Shall I tell you now?", True, "Say yes to hear it.")
        except Exception:
            logger.exception("A request from an Echo failed.")
            return reply("Something went wrong. Please look at the laptop.")
        with self._lock:
            (self._asked.add if waiting else self._asked.discard)(session)
        return reply(spoken(text), stay or waiting, "" if not waiting else "I'm waiting for your answer.")

    def handle(self, data: dict) -> dict:
        """Answer a checked request.

        Args:
            data (dict): The request from Amazon.

        Returns:
            dict: The answer for Alexa.
        """
        ask, session = data.get("request") or {}, data.get("session") or {}
        kind, key = str(ask.get("type") or ""), str(session.get("sessionId") or "")
        self.last = datetime.now().isoformat(timespec="minutes")
        if kind == "SessionEndedRequest":
            with self._lock:
                self._slow.pop(key, None)
                self._asked.discard(key)
            return {"version": "1.0", "response": {}}
        if kind == "LaunchRequest":
            return reply("Hestia here. What can I do?", True, HELP)
        if kind != "IntentRequest":
            return reply("")
        intent = ask.get("intent") or {}
        name, stay = str(intent.get("name") or ""), not session.get("new", True)
        if name in ("AMAZON.StopIntent", "AMAZON.CancelIntent", "AMAZON.NavigateHomeIntent"):
            return reply("Bye.")
        if name == "AMAZON.HelpIntent":
            return reply(HELP, True, HELP)
        if name in ("AMAZON.YesIntent", "AMAZON.NoIntent"):
            yes = name == "AMAZON.YesIntent"
            with self._lock:
                job, asked = self._slow.pop(key, None), key in self._asked
                self._asked.discard(key)
            if job is not None:
                return self._told(key, job, stay) if yes else reply("All right.")
            if not asked:                                                      # never confirm what was begun on another device
                return reply("There is nothing to answer. What can I do?", True, HELP) if yes else reply("All right.")
            return self._told(key, self._pool.submit(self._confirm, "yes" if yes else "no"), stay)
        start, slot = _BY_NAME.get(name), ((intent.get("slots") or {}).get("request") or {}).get("value")
        if not start or not str(slot or "").strip():
            return reply(UNKNOWN, True, HELP)
        text = f"{start} {str(slot).strip()}"[:500]
        now = time.monotonic()
        with self._lock:
            self._times = [t for t in self._times if now - t < 60] + [now]
            busy = len(self._times) > 30
        return reply("One moment, please. That was a lot at once.") if busy else self._told(key, self._pool.submit(self._work, text), stay)

    def _confirm(self, word: str) -> tuple[str, bool]:
        """Pass on a yes or no to the question that was asked on this Echo.

        Args:
            word (str): ``yes`` or ``no``.

        Returns:
            tuple[str, bool]: What to say, and whether Hestia waits for another answer.
        """
        with request_from("alexa", user="alexa"):
            out = self._process(word) or "Done."
        waiting = bool(self._pending()) if callable(self._pending) else False
        return out, waiting

    # -- the server ---------------------------------------------------------
    def app(self) -> Any:
        """Build the small server: one address, and only for Amazon.

        Returns:
            Any: The Flask app.
        """
        from flask import Flask, jsonify, request
        app = Flask("hestia_alexa", static_folder=None)
        app.config["MAX_CONTENT_LENGTH"] = BIG

        @app.route("/", methods=["POST"])
        def alexa() -> Any:
            """Take a request from an Echo.

            Returns:
                Any: The answer, or 400 without a reason when the request isn't in order.
            """
            try:
                data = self.gatekeeper.check(request.get_data(cache=False), request.headers.get("SignatureCertChainUrl", ""), request.headers.get("Signature-256", ""))
            except Refused as exc:
                self.refused += 1
                logger.warning("A request to the Alexa address was refused: %s.", exc)
                return "", 400
            return jsonify(self.handle(data))

        return app

    def start(self) -> bool:
        """Open the server for the tunnel, on this computer only.

        Returns:
            bool: True if it runs; False when Alexa is off or the settings aren't complete.
        """
        if not self.enabled or self._server is not None:
            return self.running
        if not self.skill_id.startswith("amzn1.ask.skill."):
            logger.warning("Alexa is on, but alexa.skill_id is missing. See docs/DEVICES.md, Part 10.")
            return False
        try:
            from waitress import create_server
            self._server = create_server(self.app(), host="127.0.0.1", port=self.port, threads=4)
        except (ImportError, OSError) as exc:
            logger.warning("The address for Alexa couldn't be opened: %s", exc)
            return False
        threading.Thread(target=self._server.run, name="AlexaServer", daemon=True).start()
        self.running = True
        logger.info("Listening for your Echo on http://127.0.0.1:%s (reachable only through a tunnel).", self.port)
        return True

    def stop(self) -> None:
        """Close the server."""
        if self._server is not None:
            self._server.close()
            self._server = None
        self.running = False
        self._pool.shutdown(wait=False, cancel_futures=True)

    def status(self) -> str:
        """Say whether your Echo can reach Hestia, and what is missing.

        Returns:
            str: One or two sentences.
        """
        if not self.enabled:
            return "Alexa isn't connected. Part 10 of docs/DEVICES.md shows how: a free skill at Amazon, a free tunnel, and alexa.enabled in the settings."
        if not self.running:
            return "Alexa is switched on, but my address for it isn't open. Check alexa.skill_id and that nothing else uses port " + str(self.port) + "."
        said = f'Your Echo last asked on {self.last.replace("T", " at ")}.' if self.last else f'No Echo has asked yet. Say "Alexa, open {self.invocation}".'
        return said + (f" {self.refused} requests were refused, as they weren't from your skill." if self.refused > 1 else "")
