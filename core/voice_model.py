"""
core/voice_model.py

Tells voices apart with a small neural network. It ships with Hestia (``voice_model.npz``, 2.5 MB) and runs on numpy alone, so nothing is
downloaded and no voice leaves this computer.

The network is the speaker encoder of Resemblyzer by Resemble AI (Apache License 2.0, github.com/resemble-ai/Resemblyzer): three LSTM
layers and one linear layer, after "Generalized End-to-End Loss for Speaker Verification" (Wan et al., 2018). Its weights are the original
ones, stored with half precision.
"""
from __future__ import annotations

import threading
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

RATE, HOP, WINDOW, PIECE, MELS = 16000, 160, 400, 160, 40
FILE = Path(__file__).with_name("voice_model.npz")
SHORTEST = 0.8                      # seconds of speech; less says nothing about who it is
_lock = threading.Lock()


@lru_cache(maxsize=1)
def _weights() -> dict[str, np.ndarray]:
    """The network's numbers.

    Returns:
        dict[str, np.ndarray]: By their names in the original model.
    """
    with np.load(FILE, allow_pickle=False) as z:
        return {k: z[k].astype(np.float32) for k in z.files}


@lru_cache(maxsize=1)
def _filters() -> np.ndarray:
    """Forty bands of pitch, narrow for low tones and wide for high ones (Slaney's scale).

    Returns:
        np.ndarray: One row for each band, over the 201 frequencies of a window.
    """
    step, knee, log = 200 / 3, 1000.0, np.log(6.4) / 27
    top = knee / step + np.log(RATE / 2 / knee) / log
    mel = np.linspace(0, top, MELS + 2)
    hz = np.where(mel < knee / step, mel * step, knee * np.exp(log * (mel - knee / step)))
    f = np.linspace(0, RATE / 2, WINDOW // 2 + 1)
    up, down = (f - hz[:-2, None]) / (hz[1:-1] - hz[:-2])[:, None], (hz[2:, None] - f) / (hz[2:] - hz[1:-1])[:, None]
    return np.maximum(0, np.minimum(up, down)) * (2 / (hz[2:] - hz[:-2]))[:, None]


def _bands(x: np.ndarray) -> np.ndarray:
    """How strong each band is over time.

    Args:
        x (np.ndarray): Sound at 16 kHz.

    Returns:
        np.ndarray: One row for each hundredth of a second.
    """
    x = np.pad(x, WINDOW // 2)
    n = 1 + (len(x) - WINDOW) // HOP
    pieces = x[np.arange(WINDOW)[None, :] + HOP * np.arange(n)[:, None]] * (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WINDOW) / WINDOW))
    return (np.abs(np.fft.rfft(pieces, axis=1)) ** 2 @ _filters().T).astype(np.float32)


def _speech(x: np.ndarray) -> np.ndarray:
    """The sound without its pauses.

    Args:
        x (np.ndarray): Sound at 16 kHz.

    Returns:
        np.ndarray: Only the parts with speech, with a little room around them.
    """
    size = 480
    n = len(x) // size
    if n < 4:
        return x[:0]
    loud = np.sqrt((x[:n * size].reshape(n, size) ** 2).mean(1) + 1e-12)
    quiet, high = np.percentile(loud, 10), np.percentile(loud, 95)
    on = loud > max(quiet * 2.0, high * 0.12) if high > quiet * 2.5 else np.full(n, high > 0.003)
    on = np.convolve(on, np.ones(5), "same") > 0
    return x[:n * size][np.repeat(on, size)]


def _run(mels: np.ndarray) -> np.ndarray:
    """Send pieces through the network.

    Args:
        mels (np.ndarray): Pieces, times and bands.

    Returns:
        np.ndarray: 256 numbers for each piece, of length one.
    """
    w, seq = _weights(), mels.transpose(1, 0, 2)
    for layer in range(3):
        a, b = w[f"lstm.weight_ih_l{layer}"].T, w[f"lstm.weight_hh_l{layer}"].T
        bias = w[f"lstm.bias_ih_l{layer}"] + w[f"lstm.bias_hh_l{layer}"]
        h = c = np.zeros((seq.shape[1], 256), np.float32)
        into, out = seq @ a + bias, []
        for t in range(len(seq)):
            g = into[t] + h @ b
            s = 1 / (1 + np.exp(-np.clip(np.delete(g, np.s_[512:768], 1), -60, 60)))
            c = s[:, 256:512] * c + s[:, :256] * np.tanh(g[:, 512:768])
            h = s[:, 512:] * np.tanh(c)
            out.append(h)
        seq = np.stack(out)
    e = np.maximum(0, seq[-1] @ w["linear.weight"].T + w["linear.bias"])
    return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)


def voiceprint(audio: np.ndarray, rate: int = RATE) -> Optional[np.ndarray]:
    """256 numbers that are alike for the same voice, whatever it says.

    Args:
        audio (np.ndarray): Sound, one channel, -1 to 1.
        rate (int): Its sample rate. Defaults to ``16000``.

    Returns:
        Optional[np.ndarray]: A vector of length one; None with too little speech.
    """
    x = np.asarray(audio, dtype=np.float32).ravel()
    if rate != RATE or not len(x) or not np.isfinite(x).all():
        return None
    x = _speech(x)
    if len(x) < SHORTEST * RATE:
        return None
    level = float(np.sqrt((x ** 2).mean()))
    if level < 10 ** (-30 / 20):
        x = x * (10 ** (-30 / 20) / max(level, 1e-6))
    if len(x) < PIECE * HOP:
        x = np.tile(x, 2)[:PIECE * HOP] if len(x) * 2 >= PIECE * HOP else np.pad(x, (0, PIECE * HOP - len(x)))
    m = _bands(x)
    starts = list(range(0, max(1, len(m) - PIECE + 1), 77))
    with _lock:                                                             # numpy uses every core; two at once would only be slower
        e = _run(np.stack([m[s:s + PIECE] for s in starts])).mean(0)
    return e / np.linalg.norm(e)


def ready() -> bool:
    """Whether the network is here.

    Returns:
        bool: True if so.
    """
    return FILE.exists()
