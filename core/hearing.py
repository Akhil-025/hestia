"""
core/hearing.py

Helps the speech model understand you: evens out the loudness, tells it the names you use before it listens, judges how sure it was,
and puts right the words that it always hears wrongly. Everything here stays on this computer.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np

logger = logging.getLogger(__name__)

#: What you taught her: the words she hears, and what you mean.
TAUGHT = Path("data/hearing.json")
#: Names that everybody says. She has them ready before she listens.
APPS = ("WhatsApp", "YouTube", "Spotify", "Chrome", "Notepad", "Calculator", "Telegram")
#: More names than this and the model begins to hear them where nobody said them.
MOST = 40
#: Below this average (the logarithm of how likely each piece of a word is) a reading counts as unsure.
UNSURE = -0.7
#: What speech models write when nobody spoke; they learned it from the ends of videos.
_NOTHING = {"thank you", "thanks", "thank you very much", "thanks for watching", "thank you for watching", "you", "bye", "please subscribe",
            "subtitles by the amara org community", "dhanyavad", "shukriya"}
#: Credits at the end of films; nobody says them to an assistant.
_CREDITS = re.compile(r"(?:transcriptions?|transcribed|transcripts?|subtitles?|subtitled|captions?|captioned) (?:by|provided by) .{2,40}|thanks? (?:you )?for watching.{0,40}", re.I)
_BEFORE_A_NAME = r"(?:call|ring|phone|message|text|whatsapp|email|e-mail|mail|tell|ask|remind|invite|with|from|to)"

#: Gives the names Hestia knows; set by ``main.py``. It may fail: then only the common names are used.
known: Optional[Callable[[], dict]] = None
_lock = threading.Lock()
_names: dict = {"people": [], "things": []}
_asked: Optional[float] = None


def level(audio: np.ndarray) -> np.ndarray:
    """The sound at an even loudness, so that a soft voice or a distant microphone isn't too faint.

    Args:
        audio (np.ndarray): Samples between -1 and 1.

    Returns:
        np.ndarray: The same sound, centred and louder or softer. Near silence stays as it is, so that noise isn't blown up.
    """
    if audio is None or len(audio) < 160:
        return audio
    x = np.asarray(audio, dtype=np.float32)
    x = x - float(np.mean(x))
    peak = float(np.percentile(np.abs(x), 99.5))
    if peak < 0.002:
        return audio
    return np.clip(x * min(0.5 / peak, 20.0), -1.0, 1.0).astype(np.float32)


def refresh() -> None:
    """Ask again which names Hestia knows. A fault leaves the earlier ones."""
    global _asked
    _asked = time.monotonic()
    if known is None:
        return
    try:
        new = known()
    except Exception:
        logger.warning("The names you use couldn't be read, so speech recognition goes without them.", exc_info=True)
        return
    with _lock:
        for kind in _names:
            seen: dict = {}
            for n in new.get(kind) or ():
                n = " ".join(str(n).split())
                if 2 < len(n) <= 40 and re.search(r"[^\W\d_]", n):
                    seen.setdefault(n.lower(), n)
            _names[kind] = list(seen.values())


def names() -> list[str]:
    """The names to have ready, the people first.

    Returns:
        list[str]: At most ``MOST``.
    """
    if _asked is None or time.monotonic() - _asked > 600:                       # somebody new may have been added
        refresh()
    with _lock:
        mine = [*_names["people"], *_names["things"]]
    out: dict = {}
    for n in [*APPS, *taught().values(), *mine]:
        if len(n.split()) <= 4:
            out.setdefault(n.lower(), n)
    return list(out.values())[:MOST]


def prompt(language: Optional[str]) -> Optional[str]:
    """What the speech model reads before it listens.

    Args:
        language (Optional[str]): The code of the language.

    Returns:
        Optional[str]: A sentence with the names; None for languages other than English and Hindi.
    """
    if language == "en":
        return "Hestia, open WhatsApp. " + ", ".join(names()) + "."
    if language == "hi":
        return "हेस्टिया, WhatsApp खोलो. " + ", ".join(names()) + "."
    return None


def echo(text: str, given: Optional[str]) -> bool:
    """Whether the model only repeated the names it was given, which happens when nobody spoke.

    Args:
        text (str): What it wrote.
        given (Optional[str]): What it was given.

    Returns:
        bool: True for three or more names in the same order. "Open WhatsApp" is a request, not an echo.
    """
    said, had = _plain(text), _plain(given or "")
    items = {_plain(x) for x in (given or "").partition(".")[2].split(",")} - {""}
    if len(words := [_plain(x) for x in re.split(r"[,.]", text) if _plain(x)]) >= 3 and all(w in items for w in words):
        return True                                                # a bare list of those names, also when it left one out
    if f" {said} " not in f" {had} ":
        return False
    return sum(f" {_plain(item)} " in f" {said} " for item in (given or "").partition(".")[2].split(",") if _plain(item)) >= 3


def looping(text: str) -> bool:
    """Whether the model got stuck and wrote the same words again and again, as it does over noise.

    Args:
        text (str): What it wrote.

    Returns:
        bool: True when three or more words in a row come four times after each other. "No no no no" is something people say.
    """
    return re.search(r"(?:^| )((?:\w+ ){3,30})\1{3}", _plain(text) + " ") is not None


def faint(audio: np.ndarray, rate: int = 16000) -> bool:
    """Whether a recording holds no voice: nothing in it is clearly louder than its own quietest parts.

    Args:
        audio (np.ndarray): Samples between -1 and 1, as they were recorded.
        rate (int): Samples in a second. Defaults to ``16000``.

    Returns:
        bool: True for silence and even noise; False when unsure, or when it is too short to tell.
    """
    n = int(rate * 0.03)
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(x) < n * 10:
        return False
    loud = np.sqrt(np.mean((x[:len(x) // n * n].reshape(-1, n) - float(np.mean(x))) ** 2, axis=1))
    top, low = float(np.percentile(loud, 95)), float(np.percentile(loud, 10))
    return top < 0.0006 or top < 0.005 and top < 2 * low


def _plain(text: str) -> str:
    """Words only, in small letters.

    Args:
        text (str): Any text.

    Returns:
        str: The words with single spaces.
    """
    return " ".join(re.sub(r"[^\w]+", " ", text.lower()).split())


def _number(value: Any, other: float) -> float:
    """A number from a segment.

    Args:
        value (Any): What was there.
        other (float): What to use when it isn't a number.

    Returns:
        float: The number.
    """
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else other


def sureness(segments: Iterable) -> Optional[float]:
    """How sure the speech model was.

    Args:
        segments (Iterable): What it gave.

    Returns:
        Optional[float]: 0 is certain, below ``UNSURE`` is a guess; None when it didn't say.
    """
    parts = [s for s in segments if isinstance(getattr(s, "avg_logprob", None), (int, float))]
    if not parts:
        return None
    weights = [max(1, len(str(s.text))) for s in parts]
    sure = sum(s.avg_logprob * w for s, w in zip(parts, weights)) / sum(weights)
    if max(_number(getattr(s, "compression_ratio", None), 1.0) for s in parts) > 2.4:             # the same words over and over
        sure -= 1.0
    return sure


def spoken_parts(segments: Iterable) -> list:
    """The segments in which somebody really spoke.

    Args:
        segments (Iterable): What the model gave.

    Returns:
        list: Without those it made up over silence or noise.
    """
    out = []
    for s in segments:
        empty = _number(getattr(s, "no_speech_prob", None), 0.0)
        sure = _number(getattr(s, "avg_logprob", None), 0.0)
        if _CREDITS.fullmatch(str(s.text).strip(" .!")) or looping(str(s.text)):
            continue
        if empty > 0.6 and sure < UNSURE or empty > 0.4 and _plain(str(s.text)) in _NOTHING:
            continue
        out.append(s)
    return out


# ---------------------------------------------------------------- names and words put right
def sound(word: str) -> str:
    """How a name sounds, whichever way it is spelt: Priya and Preeya, Vikram and Wikram, Sneha and Snehaa are the same.

    Args:
        word (str): The word.

    Returns:
        str: A key for comparing.
    """
    w = re.sub(r"[^a-z]", "", word.lower())
    for a, b in (("ee", "i"), ("oo", "u"), ("ou", "u"), ("ph", "f"), ("ck", "k"), ("sh", "S"), ("ch", "C"), ("w", "v"), ("z", "j"), ("q", "k"), ("x", "ks")):
        w = w.replace(a, b)
    w = re.sub(r"c(?=[eiy])", "s", w).replace("c", "k")
    w = re.sub(r"(?<=[bdgjkptCr])h", "", w)
    w = re.sub(r"iy(?=[aeo])", "i", w).replace("y", "i")
    w = re.sub(r"(?<=[aeiou])h$", "", w)
    return re.sub(r"(.)\1+", r"\1", w)


def taught() -> dict[str, str]:
    """What you taught her.

    Returns:
        dict[str, str]: The words as she hears them, with the words you mean.
    """
    try:
        d = json.loads(TAUGHT.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in d.items()} if isinstance(d, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        logger.warning("%s can't be read, so taught words aren't put right.", TAUGHT)
        return {}


def teach(heard: str, meant: Optional[str]) -> bool:
    """Remember that some words mean others, or forget it.

    Args:
        heard (str): What she hears.
        meant (Optional[str]): What you mean; None forgets it.

    Returns:
        bool: Whether something changed.

    Raises:
        ValueError: When the words can't be used for this.
        OSError: When it can't be saved.
    """
    key = _plain(heard)
    if not key or len(key) < 3 or len(key) > 60 or meant is not None and not 1 <= len(meant.strip()) <= 60:
        raise ValueError("I need a few letters for both: what I hear, and what you mean")
    with _lock:
        have = taught()
        if meant is None:
            if have.pop(key, None) is None:
                return False
        else:
            have[key] = " ".join(meant.split())
        TAUGHT.parent.mkdir(parents=True, exist_ok=True)
        new = TAUGHT.with_suffix(".tmp")
        new.write_text(json.dumps(have, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(new, TAUGHT)
    return True


def correct(text: str) -> str:
    """The text with taught words replaced and the names of people you know spelt as you spell them.

    Only a name that sounds the same is changed. "Rohit" never becomes "Mohit", because a message to the wrong person is worse than a question.

    Args:
        text (str): What was understood.

    Returns:
        str: The corrected text.
    """
    if not text:
        return text
    for heard, meant in sorted(taught().items(), key=lambda kv: -len(kv[0])):
        text = re.sub(r"(?<!\w)" + r"[\W_]+".join(map(re.escape, heard.split())) + r"(?!\w)", lambda _m, to=meant: to, text, flags=re.I)
    with _lock:
        people = [w for n in _names["people"] for w in n.split() if len(w) > 2]
    exact = {w.lower() for w in people}
    keys: dict[str, set] = {}
    for w in people:
        keys.setdefault(sound(w), set()).add(w)

    def fix(m: re.Match) -> str:
        """One name after a word such as "call".

        Args:
            m (re.Match): The word before, and the name.

        Returns:
            str: Both, with the name as you spell it.
        """
        name = m["name"]
        like = keys.get(sound(name), set())
        if name.lower() in exact or len({x.lower() for x in like}) != 1:                            # known already, or two people could be meant
            return m[0]
        return m["before"] + next(iter(like))
    return re.sub(rf"(?P<before>\b{_BEFORE_A_NAME} )(?P<name>[A-Za-z]{{3,}})\b", fix, text, flags=re.I) if keys else text
