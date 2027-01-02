"""
core/cloud_gate.py

The one door to language models on the internet. Whatever wants to go out passes here first, and the rule is: when in doubt, it stays.

``holds`` finds what belongs to you in a text: addresses, numbers, file paths, and everything Hestia knows by heart about you (names,
people, places, devices). ``core/free_models.py`` and the paid model refuse such a text, whoever asks. ``stays`` is stricter and is used
where Hestia herself decides to go out: only a question that stands on its own and is about the world passes.

What went out is written down, word for word, in ``data/hecate/cloud_sent.jsonl`` on this computer.
"""
from __future__ import annotations

import getpass
import json
import logging
import re
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

from core.redact import redact

logger = logging.getLogger(__name__)
#: Gives everything Hestia knows by heart about you. Set by main; None when Hestia runs without a memory, as in tests.
known: Optional[Callable[[], Iterable[str]]] = None
_LOG, _KEEP = Path("data/hecate/cloud_sent.jsonl"), 500
_lock = threading.Lock()
_seen: tuple[float, frozenset] = (0.0, frozenset())
_REFRESH = 5.0                                                    # seconds until what is known is read again

#: What it is, and how it looks.
_MARKS: tuple[tuple[str, re.Pattern], ...] = (
    ("an e-mail address", re.compile(r"[\w.+-]+@[\w-]+\.\w+|\b[\w.-]{2,}@(?:ok\w+|ybl|ibl|axl|paytm|upi|apl)\b", re.I)),
    ("a phone or account number", re.compile(r"(?<![\w.])\+?\d(?:[ -]?\d){8,17}(?![\w.]?\d)")),
    ("an identity number", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b|\b[A-Z]{4}0[A-Z0-9]{6}\b|\b[A-Z]\d{7}\b|\b[A-Z]{2}[ -]?\d{1,2}[ -]?[A-Z]{1,3}[ -]?\d{4}\b")),
    ("a file on your computer", re.compile(r"\b[A-Za-z]:[\\/]\S|\\\\[\w.-]+\\|(?<!\S)~?/(?:home|Users|mnt|data)/\S|\b[\w-]+\.(?:docx?|xlsx?|pdf|csv|pptx?|jpe?g|png|heic|m4a|mp[34]|zip|env|db|key|pem|kdbx)\b", re.I)),
    ("a network address", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b|\b(?:[0-9a-f]{2}[:-]){5}[0-9a-f]{2}\b|\b[\w-]+\.ts\.net\b", re.I)),
    ("a link with a login in it", re.compile(r"[?&](?:token|key|sig|auth|session\w*|password)=|://[^/\s]+:[^/\s]+@", re.I)),
    ("a home address", re.compile(r"\b(?:flat|house|plot|door|room) ?(?:no\.?|number|#)? ?\d+|\b\d{6}\b(?=\W*(?:india)?\W*$)|\bpin ?code\b", re.I)),
)
#: "Tell me", "can you": courtesy, not information.
_POLITE = re.compile(r"\b(?:tell|show|give|teach|help|explain|let)\s+(?:it |this |that )?(?:to )?(?:me|us)\b|\b(?:to|for) me\b|\b(?:can|could|would|will) you\b|\bplease\b|\b(?:i|we) (?:want|would like|need|have|'d like) to (?:know|understand|learn)\b|\bi wonder\b"
                     # "How do I calculate ...": a task that anybody could have. Not "how do I get over her".
                     r"|(?<=\bhow )(?:do|can|should|would) (?:i|we) (?=(?:calculate|compute|find the|work out|install|use|design|convert|derive|solve|measure|size|draw|plot|cook|build|program|code|configure|set up|simulate|model|test)\b(?!.*\b(?:he|him|his|she|her|them|their)\b))", re.I)
_SELF = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|im|me|my|mine|myself|we|we're|our|ours|us|mera|meri|mere|mujhe|main|hum|hamara|hamari)\b|\bmy\w*", re.I)
_CLOSE = re.compile(r"\b(?:mom|mum|mother|dad|father|wife|husband|brother|sister|son|daughter|girlfriend|boyfriend|friend|boss|colleague|roommate|neighbou?r|fianc[eé]e?|uncle|aunt|cousin|mummy|papa|bhai|didi)\b", re.I)
_TOUCHY = re.compile(r"\b(?:salary|bank|account|loan|debt|password|passcode|otp|diagnos\w*|symptoms?|medicines?|prescription|therapy|depress\w*|anxi\w*|suicid\w*|self[- ]harm|pregnan\w*|hiv|aadhaar|passport|upi|sexual\w*|abus\w*|divorce|arrest\w*)\b", re.I)
#: A question that leans on what was said before; the model outside wouldn't know, and shouldn't.
_LEANS = re.compile(r"^(?:and|but|so|then|also|what about|how about)\b|^(?:\S+ ){0,3}(?:it|this|that|these|those|he|she|him|her|they|them)\b|\b(?:above|earlier|yesterday|last time|you said|we (?:said|discussed))\b|\bthat\W*$", re.I)
_WORLD = re.compile(r"^(?:what|why|how|when|where|which|who|explain|describe|define|compare|summari[sz]e|derive|prove|give|list|write|tell|difference|is|are|does|do|can|should|name|outline|teach|show|suggest)\b", re.I)


def _facts() -> frozenset:
    """What Hestia knows about you, as phrases to look for; read again every few seconds.

    Returns:
        frozenset: In small letters.

    Raises:
        RuntimeError: When it can't be read, so that nothing goes out unchecked.
    """
    global _seen
    if known is None:
        return frozenset()
    with _lock:
        if time.monotonic() - _seen[0] < _REFRESH and _seen[0]:
            return _seen[1]
    try:
        got = {" ".join(str(x).lower().split()) for x in known()}
    except Exception as exc:
        raise RuntimeError("what I know about you can't be read") from exc
    try:
        got.add(getpass.getuser().lower())
    except Exception:
        logger.debug("this computer gives no user name", exc_info=True)
    out = frozenset(x for x in got if len(x) >= 3 and x not in ("yes", "true", "false", "none", "user", "root"))
    with _lock:
        _seen = (time.monotonic(), out)
    return out


def off() -> bool:
    """Whether you told Hestia to keep everything on this computer.

    Returns:
        bool: True if so, and also when the switch can't be read.
    """
    try:
        from core.book import book
        return bool((book("hestia").one("switch", "cloud") or {}).get("off"))
    except Exception:
        logger.warning("The switch for the cloud can't be read, so nothing goes out.", exc_info=True)
        return True


#: Services that get words of a wish: language models, painters, singers, speakers and the translator.
MAKERS = frozenset("groq gemini openrouter mistral_cloud nvidia cloudflare sambanova cohere huggingface pollinations aihorde hfspaces mymemory edgevoices".split())
_agreed: ContextVar[bool] = ContextVar("cloud_agreed", default=False)


@contextmanager
def agreed() -> Iterator[None]:
    """While this is open, a text that you saw and said yes to may go out.

    Yields:
        None: Nothing.
    """
    mark = _agreed.set(True)
    try:
        yield
    finally:
        _agreed.reset(mark)


def guard(service: str, *parts: Any) -> None:
    """The last look before something leaves, for every service that makes things out of words.

    Args:
        service (str): Its short name.
        *parts (Any): What would be sent; only texts of two words and more in it are looked at, not settings.

    Raises:
        ValueError: When the cloud is switched off, or a text holds something of yours and you didn't agree.
    """
    if service not in MAKERS:
        return
    if off():
        raise ValueError("You switched the cloud off")
    if _agreed.get():
        return
    todo = list(parts)
    while todo:
        x = todo.pop()
        if isinstance(x, dict):
            todo += x.values()
        elif isinstance(x, (list, tuple)):
            todo += x
        elif isinstance(x, str) and " " in x.strip() and (what := holds(x.replace("[hidden]", ""))):
            raise ValueError(f"I didn't send that, because it holds {what}")


def refresh() -> None:
    """Read what is known again at the next question."""
    global _seen
    with _lock:
        _seen = (0.0, frozenset())


def phrases(facts: Iterable[tuple[str, str]], names: Iterable[str] = ()) -> set[str]:
    """Which parts of what is remembered would give you away.

    Args:
        facts (Iterable[tuple[str, str]]): Name and value of each fact.
        names (Iterable[str]): People, contacts, devices. Optional.

    Returns:
        set[str]: Whole values, and single words where the fact is a name or a place. A common word such as a favourite colour isn't
            one, or no question about colours could be asked.
    """
    out: set[str] = set()
    for n in names:
        n = " ".join(str(n).split())
        out |= {n, *(w for w in n.split() if len(w) > 3)}
    for k, v in facts:
        v = " ".join(str(v).split()).strip(" .")
        if not v or len(v) > 200:
            continue
        who = re.search(r"name|person|friend|family|mother|father|wife|husband|brother|sister|partner|boss|employer|company|works?_?at|college|school|universit|address|city|town|home|live|location|birth|pet|guide|professor", k, re.I)
        if len(v.split()) > 1 or re.search(r"\d{3}", v) or who:
            out.add(v)
        if who:
            out |= {w.strip(",.") for w in v.split() if len(w) > 3 and w[:1].isupper()}
    return out


def marks() -> tuple:
    """What private things look like, apart from what Hestia knows.

    Returns:
        tuple: A name and a pattern for each.
    """
    return _MARKS


def mine() -> frozenset:
    """What Hestia knows by heart about you, in small letters.

    Returns:
        frozenset: Names, places, facts.
    """
    return _facts()


def holds(text: str, besides: str = "") -> str:
    """What in a text belongs to you.

    Args:
        text (str): What would be sent.
        besides (str): What the receiver wrote itself, in small letters; the words in it don't count. Defaults to ``''``.

    Returns:
        str: Such as "an e-mail address"; "" when nothing was found.
    """
    for what, rx in _MARKS:
        if any(not besides or m[0].lower() not in besides for m in rx.finditer(text)):
            return what
    try:
        known_now = _facts()
    except RuntimeError as exc:
        return f"maybe something of yours, because {exc}"
    low = " ".join(text.lower().split())
    padded = re.sub(r"[^\w@.+-]+", " ", low)
    for x in known_now:
        if besides and x in besides:
            continue
        y = re.sub(r"[^\w@.+-]+", " ", x).strip()
        if y and re.search(rf"(?<!\w){re.escape(y)}(?!\w)", padded):
            return "something I know about you"
    return ""


def about_you(text: str) -> bool:
    """Whether a text tells something about you or somebody close to you.

    Args:
        text (str): Such as a rule you taught Hestia.

    Returns:
        bool: True if so, and for a name in the middle of a sentence, which could be anybody you know.
    """
    return bool(redact(text) != text or holds(text) or _SELF.search(text) or _CLOSE.search(text) or _TOUCHY.search(text) or re.search(r"(?<=[a-z,] )[A-Z][a-z]+", text))


def stays(question: str, *, after: bool = False) -> str:
    """Why a question is answered on this computer. Used where Hestia decides by herself, so doubt counts against going out.

    Args:
        question (str): Your words.
        after (bool): Whether the last answer came from there, so that a short question may lean on it. Defaults to ``False``.

    Returns:
        str: The reason, or "" when it may go out.
    """
    q = " ".join(question.split())
    if redact(q) != q:
        return "it holds a password or key"
    if what := holds(q):
        return f"it holds {what}"
    bare = " ".join(_POLITE.sub(" ", q).split()).strip(" ,")
    if _SELF.search(bare):
        return "it is about you"
    if _CLOSE.search(bare):
        return "it is about somebody close to you"
    if _TOUCHY.search(bare):
        return "it is a private subject"
    if after:
        asks = q.endswith("?") or _WORLD.search(bare) or re.match(r"(?:and|but|so|then|also|what about|how about)\b", bare, re.I)
        return "" if asks and len(bare.split()) <= 20 and not re.search(r"(?<=[a-z,] )[A-Z][a-z]+", q) else "it isn't clearly about the last answer"
    if len(bare.split()) < 3 or not (_WORLD.search(bare) or _WORLD.search(q)):
        return "it isn't clearly a question about the world"
    if len(q) > 1500:
        return "it is a long text, which may be yours"
    if _LEANS.search(bare):
        return "it leans on what we said before"
    return ""


def note(service: str, text: str) -> None:
    """Write down what was sent, on this computer only.

    Args:
        service (str): Who got it.
        text (str): Exactly what was sent.
    """
    try:
        with _lock:
            _LOG.parent.mkdir(parents=True, exist_ok=True)
            rows = _LOG.read_text(encoding="utf-8").splitlines()[-(_KEEP - 1):] if _LOG.exists() else []
            rows.append(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M"), "to": service, "text": text}, ensure_ascii=False))
            _LOG.write_text("\n".join(rows) + "\n", encoding="utf-8")
    except OSError:
        logger.warning("What went out could not be written down.", exc_info=True)


def sent(most: int = 10) -> list[dict]:
    """The latest texts that went out.

    Args:
        most (int): How many. Defaults to ``10``.

    Returns:
        list[dict]: ``at``, ``to`` and ``text``, newest first.
    """
    try:
        rows = _LOG.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for r in reversed(rows):
        try:
            out.append(json.loads(r))
        except ValueError:
            continue
        if len(out) >= most:
            break
    return out
