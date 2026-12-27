"""
modules/orpheus/compose.py

A small band without the internet: chords, bass, drums and a melody, worked out from the kind of music and the mood and played by
this program itself. It is there when no service answers, for music under a film, and for rain, waves and other quiet sounds. It
can't sing. One minute takes about a second.
"""
from __future__ import annotations

import random
import re
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RATE = 44100
_SCALES = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10), "raga": (0, 1, 4, 5, 7, 8, 11), "pentatonic": (0, 2, 4, 7, 9), "dorian": (0, 2, 3, 5, 7, 9, 10)}


@dataclass(frozen=True)
class Style:
    """How a kind of music is played."""

    bpm: int
    kick: str                          # sixteen steps, x is a hit
    snare: str
    hat: str
    lead: str = "bell"
    pad: float = 0.5
    bass: float = 0.8
    swing: float = 0.0
    drone: bool = False


_NO = "." * 16
STYLES: dict[str, Style] = {
    "pop": Style(108, "x...x...x...x...", "....x.......x...", "x.x.x.x.x.x.x.x.", "bell"), "lofi": Style(78, "x.....x.x.......", "....x.......x..x", "x.x.x.x.x.x.x.x.", "keys", 0.6, 0.7, 0.22), "edm": Style(126, "x...x...x...x...", "....x.......x...", "..x...x...x...x.", "saw", 0.6, 1.0), "house": Style(122, "x...x...x...x...", "....x.......x...", "..x...x...x...x.", "keys", 0.5, 1.0),
    "rock": Style(118, "x.....x.x.x.....", "....x.......x...", "x.x.x.x.x.x.x.x.", "saw", 0.4, 0.9), "hiphop": Style(88, "x..x......x.x...", "....x.......x...", "xxx.x.xxx.x.x.xx", "keys", 0.4, 1.1, 0.12), "trap": Style(140, "x......x..x.....", "........x.......", "x.xxx.x.x.x.xxxx", "bell", 0.4, 1.2), "ballad": Style(70, "x.........x.....", "........x.......", "x...x...x...x...", "keys", 0.8, 0.5),
    "folk": Style(96, "x.......x.......", "....x.......x...", _NO, "pluck", 0.4, 0.5), "classical": Style(84, _NO, _NO, _NO, "keys", 0.7, 0.4), "ambient": Style(60, _NO, _NO, _NO, "bell", 1.0, 0.3), "cinematic": Style(80, "x.......x.x.....", "............x...", _NO, "strings", 1.0, 0.8), "jazz": Style(120, "x.........x.....", "....x.......x...", "x...x.x.x...x.x.", "keys", 0.4, 0.8, 0.3),
    "bollywood": Style(112, "x..x..x.x..x..x.", "....x.......x...", "x.x.x.x.x.x.x.x.", "strings", 0.5, 0.9), "bhangra": Style(100, "x..x..x.x..x..x.", "..x..x....x..x..", "x.x.x.x.x.x.x.x.", "pluck", 0.3, 1.0), "raga": Style(72, "x..x....x..x..x.", "......x.......x.", _NO, "pluck", 0.4, 0.2, 0.0, True), "devotional": Style(80, "x...x...x...x...", "....x.......x...", _NO, "strings", 0.8, 0.4, 0.0, True), "reggae": Style(76, "........x.......", "........x.......", "..x...x...x...x.", "keys", 0.3, 1.1),
    "8bit": Style(140, "x...x...x...x...", "....x.......x...", "x.x.x.x.x.x.x.x.", "square", 0.2, 0.9), "metal": Style(150, "xxxxxxxxxxxxxxxx", "....x.......x...", "x...x...x...x...", "saw", 0.5, 1.1), "lullaby": Style(66, _NO, _NO, _NO, "bell", 0.6, 0.2), "synthwave": Style(100, "x...x...x...x...", "....x.......x...", "x.x.x.x.x.x.x.x.", "saw", 0.9, 1.0),
}
_ALIKE = (("lofi", r"lo-?fi|study|chill"), ("edm", r"edm|electro|techno|trance|dance|rave|party"), ("hiphop", r"hip ?-?hop|\brap|boom ?bap"), ("raga", r"raga|raag|sitar|indian classical|hindustani|carnatic"), ("devotional", r"bhajan|devotional|kirtan|aarti|qawwali|sufi|gospel"), ("bhangra", r"bhangra|punjabi|dhol"), ("bollywood", r"bollywood|filmi|hindi (?:film|song)"), ("cinematic", r"cinematic|epic|trailer|orchestra|film score|dramatic|\bwar\b|battle"), ("8bit", r"8-?bit|chiptune|video ?game|arcade"),
          ("ambient", r"ambient|meditat|space|drone|yoga|sleep"), ("lullaby", r"lullaby|lori\b|bedtime"), ("synthwave", r"synth ?wave|retro|80s|eighties"), ("ballad", r"ballad|romantic|love|slow|sad"), ("classical", r"classical|piano|waltz|baroque|strings"), ("folk", r"folk|country|acoustic|guitar|indie"), ("jazz", r"jazz|swing|blues|bossa"), ("metal", r"metal|heavy|thrash"), ("rock", r"rock|punk|grunge"))
_SAD = re.compile(r"sad|dark|melanchol|lonely|tragic|grief|horror|scary|tense|mysterious|angry|\brain\b|night|epic|villain|noir|suspense", re.I)


def style_of(words: str, default: str = "pop") -> str:
    """The kind of music that some words describe.

    Args:
        words (str): Such as "a sad lo-fi beat".
        default (str): When none fits. Defaults to ``'pop'``.

    Returns:
        str: The kind of music that some words describe.
    """
    w = (words or "").lower()
    return next((k for k, rx in _ALIKE if re.search(rx, w)), next((k for k in STYLES if re.search(rf"\b{k}\b", w)), default))


def _env(n: int, attack: float, decay: float) -> np.ndarray:
    """How a note swells and fades.

    Args:
        n (int): Samples.
        attack (float): Seconds to its loudest.
        decay (float): Seconds to about a third.

    Returns:
        np.ndarray: Factors.
    """
    t = np.arange(n, dtype=np.float32) / RATE
    e = np.minimum(1.0, t / max(attack, 1e-4)) * np.exp(-np.maximum(0.0, t - attack) / decay)
    tail = min(n, 400)
    e[-tail:] *= np.linspace(1, 0, tail, dtype=np.float32)
    return e


def _tone(freq: float, seconds: float, kind: str) -> np.ndarray:
    """One note.

    Args:
        freq (float): Its pitch.
        seconds (float): Its length.
        kind (str): The instrument.

    Returns:
        np.ndarray: The sound.
    """
    n = max(8, int(seconds * RATE))
    p = 2 * np.pi * freq * np.arange(n, dtype=np.float32) / RATE
    if kind == "bell":
        return (np.sin(p) + 0.35 * np.sin(2.01 * p) * np.exp(-np.arange(n) / RATE * 6) + 0.12 * np.sin(4.98 * p) * np.exp(-np.arange(n) / RATE * 12)) * _env(n, 0.004, 0.55)
    if kind == "keys":
        return (np.sin(p + 0.9 * np.sin(p) * np.exp(-np.arange(n) / RATE * 4)) + 0.2 * np.sin(2 * p)) * _env(n, 0.006, 0.8)
    if kind == "pluck":
        return sum(np.sin(k * p) / k * np.exp(-np.arange(n) / RATE * 2.2 * k) for k in range(1, 9)) * _env(n, 0.002, 0.6)
    if kind == "strings":
        w = 1 + 0.004 * np.sin(2 * np.pi * 5.2 * np.arange(n) / RATE)
        return sum(np.sin(k * p * 1.0 + 0.6 * np.sin(2 * np.pi * 5.2 * np.arange(n) / RATE)) / k for k in range(1, 7)) * 0.6 * w * _env(n, min(0.12, seconds / 4), 3.0)
    if kind == "square":
        return np.sign(np.sin(p)).astype(np.float32) * 0.35 * _env(n, 0.002, 0.5)
    m = min(10, int(RATE / 2 / freq))
    return sum(np.sin(k * p) / k + np.sin(k * p * 1.006) / k for k in range(1, m)) * 0.32 * _env(n, 0.01, 0.7)          # saw


def _hit(what: str, rnd: np.random.Generator) -> np.ndarray:
    """A drum.

    Args:
        what (str): ``kick``, ``snare`` or ``hat``.
        rnd (np.random.Generator): For its noise.

    Returns:
        np.ndarray: The sound.
    """
    if what == "kick":
        t = np.arange(int(0.32 * RATE)) / RATE
        return np.sin(2 * np.pi * (48 * t + 26 * (1 - np.exp(-t * 28)) / 2.2)) * np.exp(-t * 11) * 1.1
    if what == "snare":
        t = np.arange(int(0.2 * RATE)) / RATE
        return (rnd.standard_normal(len(t)) * 0.45 * np.exp(-t * 22) + np.sin(2 * np.pi * 185 * t) * 0.5 * np.exp(-t * 26))
    t = np.arange(int(0.05 * RATE)) / RATE
    return np.diff(rnd.standard_normal(len(t) + 1)) * 0.16 * np.exp(-t * 85)


def _put(track: np.ndarray, at: float, sound: np.ndarray, gain: float) -> None:
    """Add a sound to a track.

    Args:
        track (np.ndarray): The track, changed in place.
        at (float): When, in seconds.
        sound (np.ndarray): The sound to add.
        gain (float): How loud.
    """
    i = int(at * RATE)
    if i < len(track):
        s = sound[:len(track) - i]
        track[i:i + len(s)] += (s * gain).astype(np.float32)


def _room(x: np.ndarray, seconds: float, share: float, rnd: np.random.Generator) -> np.ndarray:
    """Put a track into a room.

    Args:
        x (np.ndarray): The track.
        seconds (float): How long the room rings.
        share (float): How much of it is heard.
        rnd (np.random.Generator): For the echo.

    Returns:
        np.ndarray: Left and right.
    """
    from scipy.signal import oaconvolve
    n = int(seconds * RATE)
    fall = np.exp(-np.arange(n) / RATE * 5 / seconds)
    return np.stack([x + share * oaconvolve(x, (rnd.standard_normal(n) * fall * 0.03).astype(np.float32))[:len(x)] for _ in range(2)])


def save(x: np.ndarray, out: Path) -> Path:
    """Write a track as wav.

    Args:
        x (np.ndarray): One or two channels.
        out (Path): The file.

    Returns:
        Path: The same.
    """
    y = np.atleast_2d(x)
    y = np.tanh(y / max(1e-6, float(np.percentile(np.abs(y), 99.7))) * 0.9) * 0.89
    with wave.open(str(out), "wb") as w:
        w.setnchannels(len(y))
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((y.T * 32767).astype("<i2").tobytes())
    return out


def play(words: str, seconds: float, out: Path, seed: int = 0) -> dict:
    """Compose and play a piece.

    Args:
        words (str): The kind of music and its mood.
        seconds (float): How long.
        out (Path): The wav to write.
        seed (int): Another number gives another piece. Defaults to ``0``.

    Returns:
        dict: ``style``, ``bpm``, ``scale`` and ``key``.
    """
    name = style_of(words, "cinematic" if re.search(r"film|scene|story", words, re.I) else "pop")
    st, rnd, npr = STYLES[name], random.Random(f"{words}|{seed}"), np.random.default_rng(seed + len(words))
    sad = bool(_SAD.search(words)) or name in ("lofi", "trap", "metal", "synthwave")
    scale = "raga" if st.drone else "minor" if sad else "major"
    steps, root = _SCALES[scale], 45 + rnd.randrange(0, 9)
    said = re.search(r"(\d{2,3}) ?bpm", words, re.I)
    bpm = max(50, min(180, int(said[1]))) if said else st.bpm + rnd.randrange(-4, 5)
    beat, total = 60 / bpm, int(seconds * RATE)
    note = lambda degree, octave=0: 440 * 2 ** ((root + 12 * (octave + degree // len(steps)) + steps[degree % len(steps)] - 69) / 12)     # noqa: E731
    chords = rnd.choice(((0, 5, 3, 4), (0, 5, 2, 6), (0, 3, 4, 3)) if sad else ((0, 4, 5, 3), (0, 3, 4, 4), (5, 3, 0, 4), (0, 5, 3, 4))) if not st.drone else (0, 0, 3, 0)
    drums, low, lead, pad = (np.zeros(total, np.float32) for _ in range(4))
    hits = {k: _hit(k, npr) for k in ("kick", "snare", "hat")}
    motif = [(rnd.choice((0, 2, 4, 5, 7, 9)), rnd.choice((0.5, 0.5, 1, 1, 1.5))) for _ in range(6)]
    bars = int(np.ceil(seconds / (4 * beat)))
    for b in range(bars):
        at, part = b * 4 * beat, b / max(1, bars)
        full = 0.12 < part < 0.92 or bars < 6                     # it begins and ends with less
        lift = 1.0 if (b // 8) % 2 or bars < 8 else 0.75          # verse and chorus
        c = chords[b % 4]
        for d in (0, 2, 4) + ((6,) if name in ("jazz", "lofi") else ()):
            _put(pad, at, _tone(note(c + d, 0), 4 * beat * 1.05, "strings" if st.pad >= 0.7 else "keys"), 0.10 * st.pad)
        if st.drone:
            for k in range(4):
                _put(pad, at + k * beat, _tone(note((0, 4, 7, 7)[k], -1), beat * 3, "pluck"), 0.16)
        for k in range(4 if st.bass > 0.6 else 2):
            t = at + k * (4 * beat / (4 if st.bass > 0.6 else 2))
            _put(low, t, _tone(note(c + (0, 0, 4, 0)[k], -1), beat * 0.9, "keys"), 0.30 * st.bass * (1 if full else 0.6))
        for i in range(16):
            t = at + (i + (st.swing if i % 2 else 0)) * beat / 4
            for what, row, g in (("kick", st.kick, 0.85), ("snare", st.snare, 0.55), ("hat", st.hat, 0.5)):
                if row[i] == "x" and (full or what == "kick" and part > 0.05):
                    _put(drums, t, hits[what], g * lift * rnd.uniform(0.88, 1.05) * (0.7 if name in ("lofi", "ballad", "folk") else 1))
        if b % 4 != 3 or lift == 1.0:                             # the melody breathes
            t = 0.0
            for d, ln in motif if b % 2 == 0 else motif[::-1]:
                if t + ln > 4:
                    break
                if rnd.random() < 0.86 * (0.6 if name in ("ambient", "lullaby", "cinematic") else 1):
                    _put(lead, at + t * beat, _tone(note(c + d - (c > 3) * 3, 1), ln * beat * 1.3, st.lead), 0.20 * lift)
                t += ln
    ring = 2.8 if name in ("ambient", "cinematic", "classical", "devotional", "raga") else 1.4
    mix = _room(lead + pad, ring, 0.8, npr) + low + drums
    fade = min(total // 4, int(2.5 * RATE))
    mix[:, -fade:] *= np.linspace(1, 0, fade)
    save(mix, out)
    return {"style": name, "bpm": bpm, "scale": scale, "key": ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")[root % 12]}


SOUNDS = {"rain": "rain", "thunder": "thunder", "storm": "thunder", "ocean": "waves", "sea": "waves", "wave": "waves", "beach": "waves", "wind": "wind", "forest": "wind", "white noise": "white", "brown noise": "brown", "pink noise": "pink", "fire": "fire", "campfire": "fire", "river": "river", "stream": "river", "waterfall": "river", "fan": "brown", "train": "train"}


def ambience(kind: str, seconds: float, out: Path) -> Path:
    """A quiet sound without an end: rain, waves, wind, a fire, noise.

    Args:
        kind (str): Of the values of ``SOUNDS``.
        seconds (float): How long.
        out (Path): The wav to write.

    Returns:
        Path: The file.
    """
    from scipy.signal import butter, sosfilt
    n, rnd = int(seconds * RATE), np.random.default_rng()
    t = np.arange(n, dtype=np.float32) / RATE

    def band(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
        """Keep some pitches.

        Args:
            x (np.ndarray): Noise.
            lo (float): The lowest.
            hi (float): The highest.

        Returns:
            np.ndarray: What is left.
        """
        return sosfilt(butter(2, (lo, hi), "band", fs=RATE, output="sos"), x)

    def slow(period: float, low: float) -> np.ndarray:
        """A swell that is never quite regular.

        Args:
            period (float): Seconds.
            low (float): The quietest, from 0 to 1.

        Returns:
            np.ndarray: Factors.
        """
        return (low + (1 - low) * (0.5 + 0.5 * np.sin(2 * np.pi * t / period + 1.7 * np.sin(2 * np.pi * t / (period * 3.3))))).astype(np.float32)
    x = rnd.standard_normal(n).astype(np.float32)
    if kind in ("rain", "thunder"):
        y = band(x, 900, 9000) * 0.5 * slow(23, 0.7) + band(x, 200, 700) * 0.35
        if kind == "thunder":
            for at in np.arange(6, seconds, 27) + rnd.uniform(-5, 5, len(np.arange(6, seconds, 27))):
                m = int(6 * RATE)
                clap = band(rnd.standard_normal(m), 30, 160) * np.exp(-np.arange(m) / RATE * 0.8) * np.minimum(1, np.arange(m) / RATE * 4) * 9
                i = max(0, int(at * RATE))
                y[i:i + m] += clap[:len(y[i:i + m])]
    elif kind == "waves":
        y = band(x, 150, 2500) * slow(9, 0.12) ** 1.6 + band(x, 60, 300) * 0.5 * slow(9, 0.3)
    elif kind == "wind":
        y = band(x, 180, 900) * slow(11, 0.25) + band(x, 400, 1600) * 0.5 * slow(7, 0.05)
    elif kind == "river":
        y = band(x, 400, 5000) * 0.6 + band(x, 900, 1800) * 0.6 * slow(1.7, 0.5)
    elif kind == "fire":
        y = band(x, 60, 500) * 0.8 * slow(5, 0.6)
        for i in rnd.integers(0, max(1, n - 900), int(seconds * 7)):
            y[i:i + 800] += rnd.standard_normal(800) * np.exp(-np.arange(800) / 90) * rnd.uniform(0.3, 1.6)
    elif kind == "train":
        y = band(x, 60, 700) * 0.8 + band(x, 300, 1500) * 0.7 * (np.clip(np.sin(2 * np.pi * t * 1.35), 0.6, 1) - 0.6) * 4
    elif kind == "brown":
        y = band(x, 20, 260)
    else:
        y = x * 0.3 if kind == "white" else band(x, 30, 2200) * 0.8 + band(x, 30, 400) * 0.6
    e = min(n // 3, 3 * RATE)
    y[:e] *= np.linspace(0, 1, e)
    y[-e:] *= np.linspace(1, 0, e)
    return save(y * 0.5, out)
