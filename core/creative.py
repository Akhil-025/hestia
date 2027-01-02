"""
core/creative.py

Writing for Metis and Orpheus: a new text is asked from the free models on the internet first, so that the laptop stays free, and
from the model on this computer when none answers. Only the task itself goes out ("a story about a lighthouse"); text of your own
that is to be continued, judged or rewritten stays here unless ``creative.own_text`` is switched on, and so does a wish that says something
about you (``core/cloud_gate.py``).
"""
from __future__ import annotations

import json
import logging
import re
import threading
from typing import Any, Callable, Iterator, Optional

from core import api_hub as hub
from core import cloud_gate, free_models
from core.llm_shape import fit, shape_of
from core.redact import redact

logger = logging.getLogger(__name__)
_config: dict = {}
_here = threading.local()
#: The model on this computer: a prompt and whether JSON is wanted -> text. Set by main.
local: Optional[Callable[[str, bool], str]] = None
#: "For my mother": a wish that tells something about you is written on this computer.
_MINE = re.compile(r"\b(?:my|mine|our)\b(?! (?:last|latest|own words))|\b(?:i am|i'm|i live|i work)\b", re.I)
#: Sexual content and children don't go together, and nothing sexual is made at all.
_NO = re.compile(r"\b(?:nudes?|naked|nudity|topless|porn\w*|nsfw|hentai|sexual|sexy|erotic\w*|undress\w*|lingerie|striptease|fetish)\b", re.I)
_VOICE_OF = re.compile(r"\b(?:in the voice of|sung by|voice of|sounds? (?:exactly |just )?like|sing(?:s|ing)? like|voice like|clone)\s+(?P<who>(?:[A-Z][\w.'-]+)(?: [A-Z][\w.'-]+)*)")
_KIND_OF = re.compile(r"^(?:A|An|The|Old|Young|Deep|Girl|Boy|Robot|Radio|Hindi|English|Indian|British|American)\b")


def configure(config: Optional[dict]) -> None:
    """Take the ``creative:`` section of the config.

    Args:
        config (Optional[dict]): ``cloud`` (default true), ``own_text`` (default false), ``spaces``, ``laptop_clips``. Optional.
    """
    _config.clear()
    _config.update(config or {})


def setting(name: str, default: Any = None) -> Any:
    """A value of the ``creative:`` section.

    Args:
        name (str): Its name.
        default (Any): When it isn't there. Optional.

    Returns:
        Any: A value of the ``creative:`` section.
    """
    return _config.get(name, default)


def decent(text: str) -> None:
    """Refuse what the studio doesn't make.

    Args:
        text (str): The wish.

    Raises:
        ValueError: For sexual content, and for the voice of a real person.
    """
    if _NO.search(text or ""):
        raise ValueError("I don't make sexual pictures, songs or films. Anything else, gladly")
    m = _VOICE_OF.search(text or "")
    if m and not _KIND_OF.match(m["who"]):
        raise ValueError(f"I don't copy the voice of a real person such as {m['who']}. Describe it instead: \"a soft, high male voice with much feeling\"")


def cloud_first() -> bool:
    """Whether new texts may be written on the internet.

    Returns:
        bool: ``creative.cloud``, unless the text at hand is your own.
    """
    return bool(setting("cloud", True)) and not getattr(_here, "own", False) and not cloud_gate.off()


class own_text:
    """While this is open, prompts hold words of yours and stay on this computer."""

    def __init__(self, mine: bool = True) -> None:
        """Say whether they do.

        Args:
            mine (bool): Whether the text is yours. Defaults to ``True``.
        """
        self._mine = mine and not setting("own_text", False)

    def __enter__(self) -> "own_text":
        """Begin.

        Returns:
            own_text: Itself.
        """
        self._old, _here.own = getattr(_here, "own", False), self._mine
        return self

    def __exit__(self, *exc: Any) -> None:
        """End.

        Args:
            *exc (Any): What was raised, if anything.
        """
        _here.own = self._old


def _pollen(prompt: str) -> str:
    """The free text model of Pollinations.

    Args:
        prompt (str): The task.

    Returns:
        str: The answer.
    """
    return str(hub.get("pollinations", "https://text.pollinations.ai/", body={"messages": [{"role": "user", "content": redact(prompt)}], "private": True}, kind="text", ttl=0, timeout=90) or "").strip()


def cloud(prompt: str, most: int = 2500) -> tuple[str, str]:
    """Ask the free models on the internet.

    Args:
        prompt (str): The task; this is sent, without anything that looks like a secret.
        most (int): Tokens of the answer. Defaults to ``2500``.

    Returns:
        tuple[str, str]: The text and who wrote it.

    Raises:
        ValueError: When none answers.
    """
    why = ""
    if free_models.available():
        try:
            return free_models.ask(prompt, most=most, timeout=90)
        except ValueError as exc:
            why = str(exc)
    try:
        cloud_gate.note("pollinations", redact(prompt))
        out = _pollen(prompt)
        if out and not out.lstrip().startswith(("<!DOCTYPE", "<html", '{"error')):
            return out, "Pollinations"
    except ValueError as exc:
        why = why or str(exc)
    raise ValueError(why or "None of the free writing services answered")


def write(prompt: str, *, most: int = 2500, want_json: bool = False) -> tuple[str, str]:
    """Write something: on the internet when allowed, else here.

    Args:
        prompt (str): The task.
        most (int): Tokens of the answer. Defaults to ``2500``.
        want_json (bool): Whether JSON is wanted. Defaults to ``False``.

    Returns:
        tuple[str, str]: The text and who wrote it.

    Raises:
        ValueError: When nobody could.
    """
    if cloud_first() and not cloud_gate.holds(prompt) and not _MINE.search(prompt):
        try:
            return cloud(prompt, most)
        except ValueError as exc:
            logger.info("No free model wrote it (%s); the one on this computer does.", exc)
    if local is None:
        raise ValueError("No model could write that: the free ones don't answer and Ollama isn't set up")
    try:
        out = str(local(prompt, want_json) or "").strip()
    except Exception as exc:
        logger.info("The local model couldn't write it.", exc_info=True)
        raise ValueError("Neither a free model nor the one on this computer answered. Start Ollama, or add a free key (\"how do I get a key for Groq\")") from exc
    if not out:
        raise ValueError("The model on this computer gave no text")
    return out, "the model on this computer"


def _objects(text: str) -> Iterator[Any]:
    """JSON values that stand in a text.

    Args:
        text (str): Perhaps with words or fences around the JSON.

    Yields:
        Any: The values, the outermost first.
    """
    dec = json.JSONDecoder(strict=False)
    for m in re.finditer(r"[{\[]", text):
        try:
            yield dec.raw_decode(text[m.start():])[0]
        except ValueError:
            continue


def write_json(prompt: str, good: Callable[[Any], bool], *, most: int = 3500) -> tuple[Any, str]:
    """Write something with parts, as JSON; asked a second time when the first answer can't be used.

    Args:
        prompt (str): The task, with the form of the answer.
        good (Callable[[Any], bool]): Whether an answer can be used.
        most (int): Tokens of the answer. Defaults to ``3500``.

    Returns:
        tuple[Any, str]: The parts and who wrote them.

    Raises:
        ValueError: When no answer could be used.
    """
    ask, shape = prompt + "\nAnswer with the JSON only, without comments.", shape_of(prompt)
    for _ in range(2):
        text, by = write(ask, most=most, want_json=True)
        for d in _objects(text):
            try:
                d = fit(d, shape)
                if good(d):
                    return d, by
            except (KeyError, TypeError, AttributeError, ValueError, IndexError):
                pass
            break
        ask = prompt + "\nYour last answer could not be read. Answer with valid JSON only, in exactly that form."
    raise ValueError("The model's answer couldn't be read twice in a row. Ask again, or with a shorter wish")
