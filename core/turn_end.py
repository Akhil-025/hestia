"""
core/turn_end.py

Whether you have finished talking, judged by how it sounds: a falling voice at the end of a sentence, or one that hangs on "and...".
A pause alone can't tell, so Hestia used to wait a second after everything. The judge is Smart Turn v3.2 by Daily, a model of 8 MB for
23 languages, Hindi and English among them (BSD 2-Clause, ``core/assets/smart-turn.LICENSE.txt``). It runs on the processor.
"""
from __future__ import annotations

import logging
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

MODEL = Path(__file__).resolve().parent / "assets" / "smart-turn-v3.2-cpu.onnx"
RATE, SECONDS = 16000, 8
#: Milliseconds of silence after which it is asked, and after which a sentence ends however it sounds.
LOOKS = (210, 420, 690)
LONGEST = 1500
#: How sure it must be at each look; after a longer pause less is enough.
SURE = (0.80, 0.60, 0.45)

_lock = threading.Lock()
_session: Any = None
_failed = False


@lru_cache(maxsize=1)
def _filters() -> np.ndarray:
    """The 80 pitch bands that Whisper listens with.

    Returns:
        np.ndarray: 80 by 201 weights.
    """
    def hertz(mel: np.ndarray) -> np.ndarray:
        """From the scale of hearing to hertz.

        Args:
            mel (np.ndarray): Values on the scale of hearing.

        Returns:
            np.ndarray: Frequencies.
        """
        return np.where(mel < 15, 200.0 * mel / 3.0, 1000.0 * np.exp(np.log(6.4) / 27.0 * (mel - 15.0)))
    top = 15.0 + np.log(8.0) * 27.0 / np.log(6.4)                           # 8000 Hz
    edges, bins = hertz(np.linspace(0.0, top, 82)), np.linspace(0, RATE // 2, 201)
    gaps, slopes = np.diff(edges), edges[None, :] - bins[:, None]
    bank = np.maximum(0.0, np.minimum(-slopes[:, :-2] / gaps[:-1], slopes[:, 2:] / gaps[1:]))
    return (bank * (2.0 / (edges[2:] - edges[:-2]))).T


def features(audio: np.ndarray) -> np.ndarray:
    """What the model listens to: the last 8 seconds as a picture of pitch over time, the way Whisper makes it.

    Args:
        audio (np.ndarray): Sound at 16 kHz, between -1 and 1.

    Returns:
        np.ndarray: 80 by 800 values.
    """
    n = RATE * SECONDS
    x = np.asarray(audio, dtype=np.float32).reshape(-1)[-n:]
    x = np.pad(x, (n - x.size, 0))
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    padded = np.pad(x.astype(np.float64), (200, 200), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160]
    power = np.abs(np.fft.rfft(frames * np.hanning(401)[:-1], axis=-1)) ** 2
    log = np.log10(np.maximum(1e-10, _filters() @ power.T))[:, :-1]
    return ((np.maximum(log, log.max() - 8.0) + 4.0) / 4.0).astype(np.float32)


def ready() -> bool:
    """Whether the model can be used; it is loaded on the first call.

    Returns:
        bool: False when a package or the file is missing.
    """
    global _session, _failed
    if _session is not None or _failed:
        return _session is not None
    with _lock:
        if _session is None and not _failed:
            try:
                import onnxruntime as ort
                o = ort.SessionOptions()
                o.intra_op_num_threads, o.inter_op_num_threads = 2, 1
                _session = ort.InferenceSession(str(MODEL), sess_options=o, providers=["CPUExecutionProvider"])
            except Exception as exc:
                _failed = True
                logger.warning("I can't judge when a sentence ends by its sound (%s), so I wait for a pause as before.", exc)
    return _session is not None


def finished(audio: np.ndarray) -> Optional[float]:
    """How sure it is that you have finished.

    Args:
        audio (np.ndarray): What you said so far with the silence after it, at 16 kHz, between -1 and 1.

    Returns:
        Optional[float]: From 0 to 1; None when it can't be judged.
    """
    if not ready() or audio is None or len(audio) < RATE * 0.3:
        return None
    try:
        return float(np.asarray(_session.run(None, {"input_features": features(audio)[None]})[0]).reshape(-1)[0])
    except Exception:
        logger.debug("the end of a sentence couldn't be judged", exc_info=True)
        return None


class Listener:
    """Decides, frame by frame, when a recording is over."""

    def __init__(self, frame_ms: int = 30, wait_ms: int = 990, judge: Any = finished) -> None:
        """Start a recording.

        Args:
            frame_ms (int): How long one frame is. Defaults to ``30``.
            wait_ms (int): The pause that ends a recording when its sound can't be judged. Defaults to ``990``.
            judge (Any): Gives how sure it is that you have finished. Defaults to ``finished``.
        """
        self.frame_ms, self.wait_ms, self._judge = frame_ms, wait_ms, judge
        self._look, self._opinion = 0, None

    def over(self, silent_frames: int, audio: Any) -> bool:
        """Whether to stop now.

        Args:
            silent_frames (int): How many silent frames there were in a row; 0 while you speak.
            audio (Any): Gives the recording so far, as a function, because it is seldom needed.

        Returns:
            bool: True when you have finished.
        """
        if silent_frames == 0:
            self._look = 0
            return False
        ms = silent_frames * self.frame_ms
        if self._look < len(LOOKS) and ms >= LOOKS[self._look]:
            self._opinion = self._judge(audio())
            sure = self._opinion is not None and self._opinion >= SURE[self._look]
            self._look += 1
            if sure:
                return True
        # Half a sentence gets more time than before; a sentence it couldn't judge gets the same.
        return ms > (max(self.wait_ms, LONGEST) if self._opinion is not None and self._opinion < 0.3 else self.wait_ms)


_HANGS = re.compile(r"(?:^|\s)(?:to|for|and|or|but|with|the|a|an|my|your|at|on|in|of|from|by|because|that|if|then|um+|uh+|ko|ka|ke|ki|aur|ya|lekin|matlab|par|pe|se|toh)[\s.…,]*$", re.I)
_WHOLE = re.compile(r"(?:turn|switch|put|shut|come|log|go|hold|carry)\b.*\b(?:on|in)\W*$|^\W*(?:what|who|where|which)\b.*\b(?:on|in|for|to|from|at|with|of)\W*$|^\W*(?:uh+|um+)\W*$|\bwhat (?:is|are|was) (?:it|that|this)\b", re.I)


def hanging(text: str) -> bool:
    """Whether the words stop in the middle: "remind me to", "add milk and".

    Args:
        text (str): What was understood.

    Returns:
        bool: True when something must still follow. "Turn the light on" and "who is it from" are whole.
    """
    t = (text or "").strip()
    return bool(_HANGS.search(t)) and not t.endswith("?") and not _WHOLE.search(t)
