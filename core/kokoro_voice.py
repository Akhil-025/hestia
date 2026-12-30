"""
core/kokoro_voice.py

Hestia's natural voice: Kokoro, a model of 82 million parameters that speaks English and Hindi on the processor, without the internet
(Apache 2.0). The graphics card stays free for the language model.

    python -m core.kokoro_voice            download the model (206 MB, once), measure it and play nothing
    python -m core.kokoro_voice say hello  write what it sounds like to data/voice_test.wav

It needs ``pip install kokoro-onnx``. A computer that can't speak faster than it plays gets the voice it had before, and is told so.
"""
from __future__ import annotations

import collections
import hashlib
import io
import logging
import re
import threading
import time
import wave
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

FOLDER = Path("models") / "kokoro"
_FROM = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
FILES = {"kokoro-v1.0.fp16.onnx": "c1610a859f3bdea01107e73e50100685af38fff88f5cd8e5c56df109ec880204",
         "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"}
RATE = 24000
#: Said so often that they are kept ready.
READY = ("Yes?", "On it.", "One moment.", "Let me see.", "Working on it.", "I didn't catch that.")
#: Seconds of speech made in one second below which the voice would stutter.
ENOUGH = 1.15
_HINDI = re.compile(r"[\u0900-\u097f]")
_LANG = {"a": "en-us", "b": "en-gb", "h": "hi", "e": "es", "f": "fr-fr", "i": "it", "p": "pt-br"}


def installed(folder: Optional[Path] = None) -> bool:
    """Whether the model is on this computer.

    Args:
        folder (Optional[Path]): Where it lies. Defaults to ``models/kokoro``.

    Returns:
        bool: True if both files are there.
    """
    return all((Path(folder or FOLDER) / f).is_file() for f in FILES)


def download(folder: Optional[Path] = None, say: Any = print) -> None:
    """Get the model. What arrives must be exactly the known files.

    Args:
        folder (Optional[Path]): Where to put it. Defaults to ``models/kokoro``.
        say (Any): Gets the progress. Defaults to ``print``.

    Raises:
        RuntimeError: When a file didn't arrive as it should.
    """
    import requests
    home = Path(folder or FOLDER)
    home.mkdir(parents=True, exist_ok=True)
    for name, want in FILES.items():
        to = home / name
        if to.is_file():
            continue
        say(f"Getting {name} ...")
        part, h = to.with_suffix(".part"), hashlib.sha256()
        try:
            with requests.get(_FROM + name, stream=True, timeout=30) as r, part.open("wb") as f:
                r.raise_for_status()
                for block in r.iter_content(1 << 20):
                    f.write(block)
                    h.update(block)
        except requests.RequestException as exc:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{name} couldn't be downloaded: {exc}") from exc
        if h.hexdigest() != want:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{name} arrived damaged or was changed, so I deleted it. Try again later")
        part.replace(to)


def pieces(text: str, first: int = 60) -> list[str]:
    """A sentence cut so that its beginning can be heard early: at the first comma or joint after some words.

    Args:
        text (str): The sentence.
        first (int): A sentence shorter than this stays whole. Defaults to ``60``.

    Returns:
        list[str]: One or two parts.
    """
    t = " ".join((text or "").split())
    if len(t) <= first:
        return [t] if t else []
    m = re.search(r"(?<=[,;:])\s|\s(?=(?:and|but|because|so|which|while|aur|lekin)\s)", t[24:len(t) - 12])
    return [t[:24 + m.start()].strip(), t[24 + m.end():].strip()] if m else [t]


class KokoroVoice:
    """Turns sentences into sound, a sentence ahead of what is being played."""

    def __init__(self, voice: str = "af_heart", hindi: str = "hf_alpha", folder: Optional[Path] = None, engine: Any = None) -> None:
        """Load the model.

        Args:
            voice (str): The English voice. Defaults to ``af_heart``.
            hindi (str): The voice for Hindi in its own script. Defaults to ``hf_alpha``.
            folder (Optional[Path]): Where the model lies. Defaults to ``models/kokoro``.
            engine (Any): Another engine, for tests. Optional.

        Raises:
            RuntimeError: When the model or the package is missing.
        """
        home = Path(folder or FOLDER)
        if engine is None:
            if not installed(home):
                raise RuntimeError("the voice model isn't here yet. Run: python -m core.kokoro_voice")
            try:
                from kokoro_onnx import Kokoro
            except ImportError as exc:
                raise RuntimeError("the package is missing. Run: pip install kokoro-onnx") from exc
            engine = Kokoro(str(home / "kokoro-v1.0.fp16.onnx"), str(home / "voices-v1.0.bin"))
        self._engine, self.voice, self.hindi = engine, voice, hindi
        self._lock, self._pool = threading.Lock(), ThreadPoolExecutor(1, thread_name_prefix="Kokoro")
        self._kept: collections.OrderedDict[tuple, np.ndarray] = collections.OrderedDict()
        self._coming: dict[tuple, Future] = {}
        self.times_real = 0.0

    def _key(self, text: str, voice: Optional[str], speed: float) -> tuple:
        """What makes a recording the same as another.

        Args:
            text (str): The words.
            voice (Optional[str]): The voice; the usual one when None.
            speed (float): How fast.

        Returns:
            tuple: Words, voice and speed.
        """
        return text, (self.hindi if _HINDI.search(text) else voice or self.voice), round(speed, 2)

    def _make(self, key: tuple) -> np.ndarray:
        """Calculate a recording.

        Args:
            key (tuple): Words, voice and speed.

        Returns:
            np.ndarray: 16-bit samples at 24 kHz.
        """
        text, voice, speed = key
        ready = self._kept.get(key)
        if ready is not None:                                                 # "On it" doesn't wait for the sentence being made
            return ready
        with self._lock:
            if key in self._kept:
                self._kept.move_to_end(key)
                return self._kept[key]
            t0 = time.perf_counter()
            samples, _ = self._engine.create(text, voice=voice, speed=speed, lang=_LANG.get(voice[:1], "en-us"))
            took = time.perf_counter() - t0
            out = (np.clip(np.asarray(samples, dtype=np.float32), -1, 1) * 32767).astype(np.int16)
            if len(out) > RATE * 1.5 and took > 0:                          # a short word says little about the speed
                now = len(out) / RATE / took
                self.times_real = now if not self.times_real else self.times_real * 0.7 + now * 0.3
            if len(text) < 40:
                self._kept[key] = out
                while len(self._kept) > 64:
                    self._kept.popitem(last=False)
            return out

    def prepare(self, text: str, voice: Optional[str] = None, speed: float = 1.0) -> None:
        """Begin with a sentence that will be spoken soon.

        Args:
            text (str): The sentence.
            voice (Optional[str]): Another voice. Optional.
            speed (float): How fast. Defaults to ``1.0``.
        """
        for p in pieces(text):
            key = self._key(p, voice, speed)
            if key not in self._coming and len(self._coming) < 40:
                self._coming[key] = self._pool.submit(self._make, key)

    def forget(self) -> None:
        """Drop the sentences that won't be spoken any more."""
        for key, f in list(self._coming.items()):
            f.cancel()
            self._coming.pop(key, None)

    def sound(self, text: str, voice: Optional[str] = None, speed: float = 1.0) -> Any:
        """A sentence as sound, part by part.

        Args:
            text (str): The sentence.
            voice (Optional[str]): Another voice. Optional.
            speed (float): How fast. Defaults to ``1.0``.

        Yields:
            np.ndarray: 16-bit samples at 24 kHz.
        """
        self.prepare(text, voice, speed)
        for p in pieces(text):
            key = self._key(p, voice, speed)
            f = self._coming.pop(key, None)
            try:
                yield f.result() if f is not None and not f.cancelled() else self._make(key)
            except Exception:
                logger.exception("Kokoro couldn't say something")
                raise

    def wav(self, text: str, voice: Optional[str] = None, speed: float = 1.0) -> bytes:
        """A sentence as a WAV file, for a browser.

        Args:
            text (str): The sentence.
            voice (Optional[str]): Another voice. Optional.
            speed (float): How fast. Defaults to ``1.0``.

        Returns:
            bytes: The file.
        """
        parts = list(self.sound(text, voice, speed))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(np.concatenate(parts).tobytes() if parts else b"")
        return buf.getvalue()

    def warm_up(self) -> float:
        """Measure the speed and keep the short words ready.

        Returns:
            float: Seconds of speech made in one second.
        """
        self._make(self._key("Good evening.", None, 1.0))                   # the first one is always slow
        for t in ("Your next reminder is to call the workshop tomorrow at five.", "You spent two thousand rupees on food this month."):
            self._make(self._key(t, None, 1.0))
        for t in READY:
            self._pool.submit(self._make, self._key(t, None, 1.0))
        return self.times_real


def main(argv: Optional[list[str]] = None) -> int:
    """The command line.

    Args:
        argv (Optional[list[str]]): ``say`` and words. Optional.

    Returns:
        int: 0 when the voice can be used.
    """
    import sys
    args = sys.argv[1:] if argv is None else argv
    try:
        download()
        v = KokoroVoice()
    except RuntimeError as exc:
        print(f"Not ready: {exc}.")
        return 1
    fast = v.warm_up()
    print(f"This computer makes {fast:.1f} seconds of speech in one second. " + ("That is fast enough. Set tts.engine to \"kokoro\"." if fast >= ENOUGH else "That is too slow for talking; stay with Piper or the Windows voice."))
    if args[:1] == ["say"]:
        to = Path("data") / "voice_test.wav"
        to.parent.mkdir(exist_ok=True)
        to.write_bytes(v.wav(" ".join(args[1:]) or "Hello, I'm Hestia."))
        print(f"Saved to {to}.")
    return 0 if fast >= ENOUGH else 2


if __name__ == "__main__":
    raise SystemExit(main())
