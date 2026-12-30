"""
core/skills.py

A small frame for a module's deeper abilities ("skills"), so that each one is a plain function and is wired in one way.

A module keeps them in ``modules/<name>/skills.py``::

    SKILLS = Skills("pluto")

    @SKILLS.add("pluto_cash_flow", r"(?:show |forecast )?my cash flow(?: for (?P<n>\\d+) days)?")
    def cash_flow(pluto, text, m):
        return "...", {"days": 60}

and names it on its engine: ``SKILLS = "modules.pluto.skills"``. ``BaseModule`` then offers every skill's intent before
the engine's own. A skill gets the engine, your words as typed, and what the phrase matched (empty when the language
model chose the intent from looser wording). It returns text, ``(text, data)`` or a whole response dict, and raises
``ValueError`` with a sentence for anything it can't do.

``classify`` matches a request against every module's phrases without a language model. A phrase must match the whole
request, so a skill never takes a sentence that only mentions its subject.
"""
from __future__ import annotations

import importlib
import logging
import re
import secrets
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Callable, Optional

from core.dates import future_day
from core.request_origin import as_typed

logger = logging.getLogger(__name__)

#: Every module with a ``skills.py``; Hestia's own live in ``modules/hestia``.
AREAS = ("hestia", "demeter", "mnemosyne", "athena", "iris", "hermes", "chronos", "hephaestus", "prometheus", "pluto", "apollo", "artemis",
         "dionysus", "ares", "metis", "orpheus", "oracle", "tethys", "aeolus", "charon", "soteria")

#: The abilities of plugins in ``skills/`` (core/module_loader.py). Hestia's own come first, so a plugin can't take them over.
PLUGINS: list["Skills"] = []

#: Modes that take every request while they are on, such as "take over my screen". Each gives an intent, or None to let the request pass.
MODES: list[Callable[[str], Optional[str]]] = []

_LEAD = re.compile(r"^(?:(?:hey |ok |okay )?hestia[, ]+)?(?:please |kindly )?(?:(?:can|could|would|will) you (?:please )?)?", re.I)


@dataclass(frozen=True)
class Skill:
    """One ability."""

    intent: str
    run: Callable[[Any, str, dict], Any]
    patterns: tuple
    check: Optional[Callable[[dict], bool]] = None


#: Questions that wait for a yes: a random mark and the ability it is for.
_asked: dict[str, str] = {}


def confirm(intent: str, entities: dict, say: str, label: str) -> dict:
    """Ask before doing something. After a yes the skill runs again with ``sure`` set.

    Args:
        intent (str): The ability.
        entities (dict): With what.
        say (str): The question.
        label (str): What it is, in a few words.

    Returns:
        dict: The reply.
    """
    mark = secrets.token_hex(8)
    while len(_asked) > 200:
        _asked.pop(next(iter(_asked)))
    _asked[mark] = intent
    return {"response": say + " Say yes to go ahead.", "data": {"status": "confirm"}, "confidence": 0.95, "needs_confirmation": True, "confirm_intent": intent, "confirm_entities": {**entities, "sure": mark}, "confirm_label": label}


class Skills:
    """The skills of one module."""

    def __init__(self, module: str) -> None:
        """Start an empty set.

        Args:
            module (str): The module's prefix, such as ``pluto``.
        """
        self.module = module
        self.items: dict[str, Skill] = {}
        self._by_initial = {}

    def add(self, intent: str, *patterns: str, check: Optional[Callable[[dict], bool]] = None) -> Callable:
        """Register the decorated function under an intent.

        Args:
            intent (str): The registry name.
            *patterns (str): Regular expressions for whole requests, without politeness or closing punctuation.
            check (Optional[Callable[[dict], bool]]): Looks at the named parts and says whether the phrase really is one, for words
                whose meaning depends on what you have, such as "my desktop". Optional.

        Returns:
            Callable: The decorator.
        """
        def keep(fn: Callable) -> Callable:
            """Store the function.

            Args:
                fn (Callable): The skill.

            Returns:
                Callable: The same function.
            """
            self.items[intent] = Skill(intent, fn, tuple(re.compile(rf"(?:{p})\s*[?.!]*", re.I | re.S) for p in patterns), check)
            self._by_initial.clear()
            return fn
        return keep

    def find(self, intent: str) -> Optional[Skill]:
        """The skill for an intent.

        Args:
            intent (str): The name, with or without the module's prefix.

        Returns:
            Optional[Skill]: The skill, or None.
        """
        return self.items.get(intent) or self.items.get(f"{self.module}_{intent}")

    def match(self, text: str) -> Optional[tuple[Skill, dict]]:
        """The skill whose phrase is the whole request.

        Args:
            text (str): The request.

        Returns:
            Optional[tuple[Skill, dict]]: The skill and its named parts, or None.
        """
        t = _LEAD.sub("", " ".join((text or "").split()) if "\n" not in (text or "") else text.strip(), count=1).strip().rstrip("?.! ")
        key = t[:1].lower() if t[:1].isascii() else ""
        if key not in self._by_initial:
            candidates = []
            for skill in self.items.values():
                for pattern in skill.patterns:
                    raw = pattern.pattern.removeprefix("(?:")
                    if key and len(raw)>1 and raw[0].isascii() and raw[0].isalpha() and raw[1] not in "?*{" and "|" not in raw and raw[0].lower()!=key:
                        continue
                    candidates.append((skill, pattern))
            self._by_initial[key] = candidates
        for s, p in self._by_initial[key]:
            m = p.fullmatch(t)
            if m:
                parts = {k: v.strip() for k, v in m.groupdict().items() if v}
                if s.check is None or s.check(parts):
                    return s, parts
        return None

    def handle(self, engine: Any, intent: str, entities: dict) -> dict:
        """Run a skill and shape its answer.

        Args:
            engine (Any): The module.
            intent (str): What the request is about, such as ``chronos_set_reminder``.
            entities (dict): ``raw_query`` holds the request.

        Returns:
            dict: The response envelope.
        """
        skill = self.find(intent)
        text = as_typed(str(entities.get("raw_query") or entities.get("text") or entities.get("query") or ""))
        hit = self.match(text)
        repaired = str(entities.get("corrected") or "")
        if repaired and not (hit and hit[0] is skill) and (again := self.match(repaired)) and again[0] is skill:      # "remnd", as you typed it, fits no phrase
            text, hit = repaired, again
        found = {k: str(v) for k, v in entities.items() if isinstance(v, (str, int, float)) and k not in ("raw_query", "text", "query")}
        known = bool(hit and hit[0] is skill)
        if known:
            found.update(hit[1])
        if _asked.pop(found.get("sure", ""), "") != skill.intent:              # only a question that was really asked can be answered with yes
            found.pop("sure", None)
        try:
            out = skill.run(engine, text, found)
        except ValueError as exc:
            return {"response": str(exc).rstrip(".") + ("" if str(exc).endswith(("?", "\"")) else "."), "data": {"status": "cannot"}, "confidence": 0.8}
        except Exception as exc:
            # A module's own errors ("I couldn't reach ...") are written for you; anything else is a fault.
            if isinstance(exc, RuntimeError) and type(exc).__module__.startswith("modules."):
                return {"response": str(exc), "data": {"status": "unreachable"}, "confidence": 0.8}
            if "LLM" in type(exc).__name__:
                logger.warning("%s got no text from the language model: %s", skill.intent, exc)
                return {"response": "That needs my language model, and it gave no answer. Start Ollama and ask me again.", "data": {"status": "unreachable"}, "confidence": 0.8}
            if isinstance(exc, (ConnectionError, TimeoutError)) or type(exc).__module__.split(".")[0] in ("requests", "urllib", "urllib3", "httpx", "httpcore", "aiohttp", "socket"):
                logger.warning("%s couldn't reach a service: %s", skill.intent, exc)
                return {"response": "I couldn't reach the service I need for that. Check the internet connection, or try again later.", "data": {"status": "unreachable"}, "confidence": 0.8}
            missing = getattr(exc, "name", None) if isinstance(exc, ImportError) else None
            if missing and not str(missing).startswith(("core", "modules")):
                logger.warning("%s needs the package %s.", skill.intent, missing)
                return {"response": f"That needs one more package. In Hestia's folder, with its environment active, run: pip install {_PIP_NAMES.get(str(missing).split('.')[0], str(missing).split('.')[0])}",
                        "data": {"status": "missing_package", "package": missing}, "confidence": 0.8}
            if not known and isinstance(exc, (KeyError, AttributeError, TypeError, IndexError)):
                # The language model chose this from looser wording and a part it needs isn't there. That is no fault of the ability.
                logger.info("%s was chosen for %r but lacks a part of it (%s).", skill.intent, text[:80], exc, exc_info=logger.isEnabledFor(logging.DEBUG))
                like = _example(skill.intent)
                like = "" if like.lower() == text.lower().rstrip("?.! ") else like
                return {"response": "I'm not sure what you want me to do with that." + (f" For this I understand, for example: \"{like}\"." if like else " Could you say it in other words?"),
                        "data": {"status": "cannot"}, "confidence": 0.3}
            logger.exception("%s failed.", skill.intent)
            return {"response": "Something went wrong while I worked that out, so I have no answer. The log has the details.",
                    "data": {"status": "error"}, "confidence": 0.2, "error": True}
        if isinstance(out, dict):
            return out
        words, data = out if isinstance(out, tuple) else (out, {})
        return {"response": words, "data": {"status": "ok", **data}, "confidence": 0.93}


#: Packages whose name on PyPI isn't the name you import.
_PIP_NAMES = {"yaml": "pyyaml", "PIL": "pillow", "cv2": "opencv-python", "docx": "python-docx", "pptx": "python-pptx", "fitz": "pymupdf", "sklearn": "scikit-learn", "bs4": "beautifulsoup4",
              "serial": "pyserial", "usb": "pyusb", "dateutil": "python-dateutil", "dotenv": "python-dotenv", "Crypto": "pycryptodome", "telegram": "python-telegram-bot", "googleapiclient": "google-api-python-client", "google_auth_oauthlib": "google-auth-oauthlib",
              "ddgs": "ddgs", "faster_whisper": "faster-whisper", "sentence_transformers": "sentence-transformers", "edge_tts": "edge-tts", "playwright": "playwright && playwright install chromium", "win32api": "pywin32", "win32com": "pywin32", "speech_recognition": "SpeechRecognition", "skimage": "scikit-image", "odf": "odfpy"}

#: Modules whose skills couldn't be loaded. They are not tried again: a failing import is slow, and it was repeated for every request.
_broken: dict[str, str] = {}


def _example(intent: str) -> str:
    """A phrase the ability is known to understand.

    Args:
        intent (str): The ability.

    Returns:
        str: The phrase, or "".
    """
    try:
        from core.abilities import example_phrases
        return example_phrases().get(intent, "")
    except Exception:
        logger.debug("no example for %s", intent, exc_info=True)
        return ""


def load(area: str) -> Optional[Skills]:
    """A module's skills.

    Args:
        area (str): The module's folder.

    Returns:
        Optional[Skills]: The set, or None if it can't be loaded.
    """
    if area in _broken:
        return None
    try:
        return importlib.import_module(f"modules.{area}.skills").SKILLS
    except Exception as exc:
        _broken[area] = f"{type(exc).__name__}: {exc}"
        logger.warning("The skills of %s could not be loaded; they are off until the next start.", area, exc_info=True)
        return None


def classify(text: str) -> Optional[str]:
    """The intent whose phrase is the whole request.

    Args:
        text (str): The request.

    Returns:
        Optional[str]: The registry intent, or None.
    """
    for mode in MODES:
        if taken := mode(text):
            return taken
    from itertools import chain
    for s in chain((load(a) for a in AREAS), PLUGINS):
        hit = s.match(text) if s else None
        if hit:
            return hit[0].intent
    return None


def number(text: Any, default: Optional[float] = None) -> Optional[float]:
    """The first number in some words, with Indian and metric multipliers.

    Args:
        text (Any): The words.
        default (Optional[float]): What to give without a number. Optional.

    Returns:
        Optional[float]: The first number in some words, with Indian and metric multipliers.
    """
    m = re.search(r"(-?\d[\d,]*(?:\.\d+)?)\s*(crores?|cr|lakhs?|lacs?|k|thousand|million|m)?\b", str(text or ""), re.I)
    if not m:
        return default
    by = {"c": 1e7, "l": 1e5, "k": 1e3, "t": 1e3, "m": 1e6}.get((m[2] or " ")[0].lower(), 1)
    return float(m[1].replace(",", "")) * by


def day(text: Any, today: date) -> Optional[date]:
    """A coming day in words.

    Args:
        text (Any): "tomorrow", "in 2 weeks", "20 January" or "Friday".
        today (date): The day that counts as today.

    Returns:
        Optional[date]: A coming day in words.
    """
    t = str(text or "").lower().strip()
    m = re.search(r"\bin (\d+|a|an|two|three) (day|week|month)s?\b", t)
    if m:
        n = {"a": 1, "an": 1, "two": 2, "three": 3}.get(m[1]) or int(m[1])
        return today + timedelta(days=n * {"day": 1, "week": 7, "month": 30}[m[2]])
    if re.search(r"\bday after tomorrow\b", t):
        return today + timedelta(days=2)
    if re.search(r"\b(?:tomorrow|today|tonight)\b", t):
        return today + timedelta(days="tomorrow" in t)
    return future_day(t, today)


def listed(items: list) -> str:
    """Join words as in a sentence.

    Args:
        items (list): The entries.

    Returns:
        str: "a, b and c".
    """
    x = [str(i) for i in items]
    return x[0] if len(x) == 1 else f"{', '.join(x[:-1])} and {x[-1]}" if x else ""


def plural(n: float, word: str, many: str = "") -> str:
    """A count with its noun.

    Args:
        n (float): The count.
        word (str): The noun in the singular.
        many (str): The plural, when it isn't just an s. Defaults to ``''``.

    Returns:
        str: "1 day", "3 days".
    """
    shown = f"{n:g}" if isinstance(n, float) else str(n)
    return f"{shown} {word if n == 1 else many or word + 's'}"
