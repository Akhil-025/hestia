"""
modules/orpheus/score.py

Music as notes instead of sound: MIDI for any music program, MusicXML for MuseScore, and a printed sheet of the melody. Also short
sound effects.
"""
from __future__ import annotations

import html
import random
import re
import struct
from typing import Any

import numpy as np

from core.sheet import INK, Sheet

#: The form of a piece.
FORM = ('{"title": "...", "bpm": 96, "beats": 4, "tracks": [{"name": "Melody", "instrument": 0, "notes": [["C4", 1], ["R", 0.5], ["E4", 0.5], [["C4", "E4", "G4"], 2]]}]}\n'
        'A note is a pitch such as "F#4" or "Bb3", or a list of them for a chord, or "R" for a rest, and its length in beats: 0.25, 0.5, 0.75, 1, 1.5, 2, 3 or 4. "instrument" is the General MIDI number from 0. 2 to 4 tracks of equal length, 16 bars. An original piece: don\'t copy an existing melody.')
_STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_NAMES = (("C", 0), ("C", 1), ("D", 0), ("E", -1), ("E", 0), ("F", 0), ("F", 1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0))
Q = 480


def pitch(name: Any) -> int:
    """The number of a note.

    Args:
        name (Any): Such as "F#4"; a number stays.

    Returns:
        int: 0 to 127; -1 for a rest.
    """
    if isinstance(name, (int, float)):
        return max(0, min(127, int(name)))
    m = re.fullmatch(r"([A-Ga-g])(#{1,2}|♯|b{1,2}|♭)?(-?\d)", str(name).strip())
    if not m:
        return -1
    return max(0, min(127, _STEP[m[1].upper()] + (12 * (int(m[3]) + 1)) + {"#": 1, "♯": 1, "##": 2, "b": -1, "♭": -1, "bb": -2}.get(m[2] or "", 0)))


def notes(track: dict) -> list[tuple[tuple[int, ...], int]]:
    """The notes of a track.

    Args:
        track (dict): As in ``FORM``.

    Returns:
        list[tuple[tuple[int, ...], int]]: Pitches (none for a rest) and the length in ticks, 480 to a beat.
    """
    out = []
    for n in track["notes"][:4000]:
        what, long = (n[0], n[1]) if isinstance(n, (list, tuple)) else (n["note"], n["beats"])
        t = max(Q // 4, min(Q * 16, round(float(long) * 4) * Q // 4))
        out.append((tuple(sorted({p for p in map(pitch, what if isinstance(what, list) else [what]) if p >= 0})), t))
    return out


def good(d: Any) -> bool:
    """Whether a piece can be played.

    Args:
        d (Any): The piece.

    Returns:
        bool: True if so.
    """
    return 20 <= float(d.get("bpm") or 96) <= 300 and any(sum(bool(p) for p, _ in notes(t)) >= 8 for t in d["tracks"])


def composed(wish: str, seed: int = 0) -> dict:
    """A small piece of my own: melody, chords and bass over a chord progression.

    Args:
        wish (str): What it should be like.
        seed (int): Chance. Defaults to ``0``.

    Returns:
        dict: The piece, as in ``FORM``.
    """
    r = random.Random(f"{wish} {seed}")
    sad, fast = bool(re.search(r"sad|dark|minor|melanchol|rain|night|lonely", wish, re.I)), bool(re.search(r"happy|fast|dance|party|upbeat|energetic", wish, re.I))
    root, scale = r.choice([0, 2, 5, 7, 9]), [0, 2, 3, 5, 7, 8, 10] if sad else [0, 2, 4, 5, 7, 9, 11]
    line = r.choice([[0, 5, 2, 6], [0, 3, 5, 4]] if sad else [[0, 4, 5, 3], [0, 5, 3, 4], [0, 3, 4, 3]])
    at = lambda k, octave: 12 * (octave + 1 + k // 7) + root + scale[k % 7]                                        # noqa: E731
    beats = [[1, 1, 1, 1], [1, 0.5, 0.5, 2], [1.5, 0.5, 1, 1], [0.5, 0.5, 1, 2]]
    motif, mel, chords, bass, k = [r.choice(beats), r.choice(beats)], [], [], [], 4
    for bar in range(16):
        c = line[bar % 4]
        for i, long in enumerate(motif[bar % 2] if bar % 8 != 7 else [2, 2]):
            k = min((c + x + 7 * o for x in (0, 2, 4) for o in (0, 1)), key=lambda v: abs(v - k) + r.random() * 2) if i == 0 else max(0, min(11, k + r.choice([-2, -1, -1, 1, 1, 2])))
            mel.append([at(k if bar != 15 or i == 0 else 7, 4), long])
        if bar == 15:
            mel[-1][0] = at(7, 4)
        chords.append([[at(c + x, 3) for x in (0, 2, 4)], 4])
        bass += [[at(c, 2), 2], [at(c + 4, 2) if c < 3 else at(c, 2), 2]]
    chords[-1][0], bass[-2][0], bass[-1][0] = [at(x, 3) for x in (0, 2, 4)], at(0, 2), at(0, 2)
    piano = 0 if not re.search(r"guitar|flute|violin|strings", wish, re.I) else {"g": 24, "f": 73, "v": 40, "s": 48}[re.search(r"guitar|flute|violin|strings", wish, re.I)[0][0].lower()]                           # type: ignore[index]
    return {"title": "", "bpm": 132 if fast else 76 if sad else 100, "beats": 4, "tracks": [{"name": "Melody", "instrument": piano, "notes": mel}, {"name": "Chords", "instrument": 0, "notes": chords}, {"name": "Bass", "instrument": 32, "notes": bass}]}


def _var(n: int) -> bytes:
    """A number as MIDI writes it.

    Args:
        n (int): The number.

    Returns:
        bytes: One to four bytes.
    """
    out = [n & 127]
    while n := n >> 7:
        out.insert(0, n & 127 | 128)
    return bytes(out)


def midi(d: dict) -> bytes:
    """A piece as a MIDI file.

    Args:
        d (dict): As in ``FORM``.

    Returns:
        bytes: The file.
    """
    beats = int(d.get("beats") or 4)
    text = lambda k, t: b"\x00\xff" + bytes([k]) + _var(len(t.encode())) + t.encode()                                # noqa: E731
    chunk = lambda b: b"MTrk" + struct.pack(">I", len(b) + 4) + b + b"\x00\xff\x2f\x00"                             # noqa: E731
    out = [chunk(text(3, str(d.get("title") or "Hestia")[:100]) + b"\x00\xff\x51\x03" + int(6e7 / float(d.get("bpm") or 96)).to_bytes(3, "big") + b"\x00\xff\x58\x04" + bytes([beats, 2, 24, 8]))]
    for i, t in enumerate(d["tracks"][:15]):
        drums = bool(re.search(r"drum|percussion", str(t.get("name")), re.I))
        ch = 9 if drums else i if i < 9 else i + 1
        b, wait, loud = text(3, str(t.get("name") or f"Track {i + 1}")[:60]) + bytes([0, 0xC0 | ch, max(0, min(127, int(t.get("instrument") or 0)))]), 0, 96 if i == 0 else 66
        for ps, long in notes(t):
            if not ps:
                wait += long
                continue
            sound = int(long * 0.92)
            for j, p in enumerate(ps):
                b += _var(wait if j == 0 else 0) + bytes([0x90 | ch, p, loud])
            for j, p in enumerate(ps):
                b += _var(sound if j == 0 else 0) + bytes([0x80 | ch, p, 0])
            wait = long - sound
        out.append(chunk(b))
    return b"MThd" + struct.pack(">IHHH", 6, 1, len(out), Q) + b"".join(out)


_LONG = ((Q * 4, "whole", 0), (Q * 3, "half", 1), (Q * 2, "half", 0), (Q * 3 // 2, "quarter", 1), (Q, "quarter", 0), (Q * 3 // 4, "eighth", 1), (Q // 2, "eighth", 0), (Q // 4, "16th", 0))


def _bars(track: dict, beats: int) -> list[list[tuple[tuple[int, ...], int, str, int, bool, bool]]]:
    """A track in bars; a note that is longer than its bar goes on in the next, tied.

    Args:
        track (dict): As in ``FORM``.
        beats (int): Beats in a bar.

    Returns:
        list[list[tuple[tuple[int, ...], int, str, int, bool, bool]]]: For each bar: pitches, ticks, name of the length, dots, and whether it is tied from before and to the next.
    """
    out, left = [[]], beats * Q
    for ps, long in notes(track):
        first = True
        while long:
            n, name, dot = next(x for x in _LONG if x[0] <= min(long, left))
            long -= n
            left -= n
            out[-1].append((ps, n, name, dot, not first and bool(ps), long > 0 and bool(ps)))
            first = False
            if not left:
                out.append([])
                left = beats * Q
    if left < beats * Q:
        while left:
            n, name, dot = next(x for x in _LONG if x[0] <= left)
            left -= n
            out[-1].append(((), n, name, dot, False, False))
    elif not out[-1]:
        out.pop()
    return out


def _low(track: dict) -> bool:
    """Whether a track belongs in the bass clef.

    Args:
        track (dict): As in ``FORM``.

    Returns:
        bool: True if so.
    """
    ps = [p for x, _ in notes(track) for p in x]
    return bool(ps) and sum(ps) / len(ps) < 58


def musicxml(d: dict) -> str:
    """A piece as MusicXML, which MuseScore, Sibelius and Finale open.

    Args:
        d (dict): As in ``FORM``.

    Returns:
        str: The file.
    """
    beats, parts = int(d.get("beats") or 4), []
    for i, t in enumerate(d["tracks"][:15], 1):
        bars = []
        for n, bar in enumerate(_bars(t, beats), 1):
            rows = [f"<attributes><divisions>{Q}</divisions><time><beats>{beats}</beats><beat-type>4</beat-type></time><clef>{'<sign>F</sign><line>4</line>' if _low(t) else '<sign>G</sign><line>2</line>'}</clef></attributes>" + (f'<direction><sound tempo="{float(d.get("bpm") or 96):g}"/></direction>' if i == 1 else "")] if n == 1 else []
            for ps, long, name, dot, a, b in bar:
                tail = f"<voice>1</voice><type>{name}</type>" + "<dot/>" * dot
                for j, p in enumerate(ps):
                    step, alter = _NAMES[p % 12]
                    rows.append("<note>" + "<chord/>" * (j > 0) + f"<pitch><step>{step}</step>{f'<alter>{alter}</alter>' if alter else ''}<octave>{p // 12 - 1}</octave></pitch><duration>{long}</duration>" + '<tie type="stop"/>' * a + '<tie type="start"/>' * b + tail + (("<notations>" + '<tied type="stop"/>' * a + '<tied type="start"/>' * b + "</notations>") if a or b else "") + "</note>")
                if not ps:
                    rows.append(f"<note><rest/><duration>{long}</duration>{tail}</note>")
            bars.append(f'<measure number="{n}">{"".join(rows)}</measure>')
        parts.append(f'<part id="P{i}">{"".join(bars)}</part>')
    names = "".join(f'<score-part id="P{i}"><part-name>{html.escape(str(t.get("name") or f"Part {i}"))}</part-name></score-part>' for i, t in enumerate(d["tracks"][:15], 1))
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">\n<score-partwise version="3.1"><work><work-title>{html.escape(str(d.get("title") or "Untitled"))}</work-title></work><part-list>{names}</part-list>{"".join(parts)}</score-partwise>\n'


def _smooth(p: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """A curve through points.

    Args:
        p (list[tuple[float, float]]): They.

    Returns:
        list[tuple[float, float]]: Many points on the curve.
    """
    q, out = [p[0], *p, p[-1]], []
    for a, b, c, d in zip(q, q[1:], q[2:], q[3:]):
        for u in (i / 8 for i in range(8)):
            out.append(tuple(0.5 * (2 * b[k] + (c[k] - a[k]) * u + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * u * u + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * u ** 3) for k in (0, 1)))
    return [*out, p[-1]]                                                                         # type: ignore[list-item]


def printed(d: dict) -> list[Sheet]:
    """The melody as printed notes, four bars in a line.

    Args:
        d (dict): As in ``FORM``.

    Returns:
        list[Sheet]: The pages.
    """
    beats, track = int(d.get("beats") or 4), d["tracks"][0]
    bars, low = _bars(track, beats), _low(track)
    out, g, left, wide = [], 7.0, 74.0, 118.0
    for i, bar in enumerate(bars):
        row = i % 28 // 4
        if i % 28 == 0:
            s = Sheet(595, 842, title=str(d.get("title") or "Melody"))
            out.append(s)
            s.words(50, 38, 495, 40, s.title, 25, bold=True)
            s.words(50, 78, 495, 18, f"{track.get('name') or 'Melody'}, {float(d.get('bpm') or 96):g} beats a minute", 11)
        top = 128 + row * 98
        x0 = left + (i % 4) * wide
        if i % 4 == 0:
            for k in range(5):
                s.line([(46, top + k * g), (left + 4 * wide, top + k * g)], INK, 0.7)
            s.line([(46, top), (46, top + 4 * g)], INK, 1)
            if low:                                                                         # the bass clef, by hand
                s.line(_smooth([(50, top + 1.2 * g), (52, top + 0.2 * g), (57, top + 0.1 * g), (60, top + 1.2 * g), (57, top + 2.4 * g), (50, top + 3.5 * g)]), INK, 1.8)
                s.oval(51, top + g, 2.2, 2.2, INK)
                for q in (0.5, 1.5):
                    s.oval(63.5, top + q * g, 1.1, 1.1, INK)
            else:                                                                           # the treble clef: a curl round the G line
                s.line(_smooth([(56, top + 3 * g), (53.5, top + 2.6 * g), (56, top + 2.1 * g), (60, top + 2.5 * g), (60, top + 3.6 * g), (55, top + 4 * g), (50.5, top + 3.2 * g), (51.5, top + 1.9 * g), (58, top + 0.4 * g), (58.5, top - 0.8 * g), (56.5, top - 1.4 * g), (54.8, top - 0.2 * g), (57.8, top + 5 * g), (55.5, top + 5.7 * g), (53.5, top + 5.2 * g)]), INK, 1.5)
            if i == 0:
                s.words(64, top - 1.5, 10, 2 * g + 3, str(beats), 13, bold=True)
                s.words(64, top + 2 * g - 1.5, 10, 2 * g + 3, "4", 13, bold=True)
        s.line([(x0 + wide, top), (x0 + wide, top + 4 * g)], INK, 2.4 if i == len(bars) - 1 else 1)
        x = x0 + 14
        for ps, long, name, dot, _, tie in bar:
            if not ps:
                m = top + 2 * g
                if name in ("whole", "half"):
                    s.box(x - 4, m - (g if name == "whole" else g / 2), 9, g / 2, INK)
                else:
                    s.line([(x - 1, m - 9), (x + 3, m - 4), (x - 1, m), (x + 3, m + 5), (x - 1, m + 5), (x + 1, m + 9)], INK, 1.7)
            ys = []
            for p in ps:
                step, alter = _NAMES[p % 12]
                k = "CDEFGAB".index(step) + 7 * (p // 12 - 1) - (18 if low else 30)          # 0 is the lowest line of the staff
                y = top + 4 * g - k * g / 2
                ys.append(y)
                for q in [*range(-2, k - 1, -2), *range(10, k + 1, 2)]:
                    s.line([(x - 7, top + 4 * g - q * g / 2), (x + 7, top + 4 * g - q * g / 2)], INK, 0.8)
                s.oval(x, y, 4.3, 3.1, "" if name in ("whole", "half") else INK, INK, 1.4)
                if alter > 0:
                    for a in (-1.6, 1.6):
                        s.line([(x - 9.5 + a, y - 6), (x - 9.5 + a, y + 6)], INK, 0.9)
                        s.line([(x - 13, y + a + 0.8), (x - 6, y + a - 0.8)], INK, 1.4)
                elif alter < 0:
                    s.line([(x - 11.5, y - 9), (x - 11.5, y + 3.5), (x - 7.5, y - 0.5), (x - 9, y - 2.5), (x - 11.5, y - 1)], INK, 1.1)
                if dot:
                    s.oval(x + 8, y - 1.6, 1.1, 1.1, INK)
            if ys and name != "whole":
                up = sum(ys) / len(ys) > top + 2 * g
                sx, end = (x + 4, min(ys) - 24) if up else (x - 4, max(ys) + 24)
                s.line([(sx, max(ys) if up else min(ys)), (sx, end)], INK, 1.1)
                for f in range({"eighth": 1, "16th": 2}.get(name, 0)):
                    y = end + (5 * f if up else -5 * f)
                    s.line([(sx, y), (sx + 5, y + (6 if up else -6)), (sx + 5, y + (11 if up else -11))], INK, 1.5)
            if tie:
                s.line([(x + 5, max(ys) + 6), (x + 14, max(ys) + 9), (x + 23, max(ys) + 6)], INK, 0.9)
            x += (wide - 18) * long / (beats * Q)
    return out


# -- sound effects -----------------------------------------------------------------------------------------------------------

EFFECTS = {"laser": r"laser|pew|zap", "explosion": r"explosion|boom|blast", "coin": r"coin|pick ?-?up|reward", "jump": r"jump|hop", "alarm": r"alarm|siren|warning", "bell": r"bell|ding|chime|notification", "click": r"click|tick|tap|button", "whoosh": r"whoosh|swoosh|swipe", "error": r"error|wrong|fail|buzz", "success": r"success|win|level ?-?up|correct|tada", "beep": r"beep|censor", "heartbeat": r"heart ?beat", "drop": r"drop|plop|bubble"}


def effect(words: str, rate: int = 44100) -> tuple[str, np.ndarray]:
    """A short sound effect.

    Args:
        words (str): Which one.
        rate (int): Samples a second. Defaults to ``44100``.

    Returns:
        tuple[str, np.ndarray]: Its name and the sound, -1 to 1.

    Raises:
        ValueError: When I can't play it.
    """
    kind = next((k for k, rx in EFFECTS.items() if re.search(rx, words, re.I)), "")
    if not kind:
        raise ValueError(f"I can make these sound effects: {', '.join(EFFECTS)}. For rain, wind or a crowd say \"make 5 minutes of rain sounds\"")
    t = lambda sec: np.arange(int(rate * sec)) / rate                                                               # noqa: E731
    sweep = lambda f: np.sin(2 * np.pi * np.cumsum(f) / rate)                                                       # noqa: E731
    noise = np.random.default_rng(7).uniform(-1, 1, rate * 3)

    def tones(rows: list[tuple[float, float]], fall: float = 6.0) -> np.ndarray:
        """Notes one after another, each ringing out.

        Args:
            rows (list[tuple[float, float]]): Frequency and seconds until the next.
            fall (float): How fast they fade. Defaults to ``6.0``.

        Returns:
            np.ndarray: The sound.
        """
        out, at = np.zeros(int(rate * (sum(s for _, s in rows) + 0.7))), 0.0
        for f, s in rows:
            x = t(0.7)
            i = int(at * rate)
            y = (np.sin(2 * np.pi * f * x) + 0.4 * np.sin(4 * np.pi * f * x) + 0.2 * np.sin(6 * np.pi * f * x)) * np.exp(-fall * x)
            out[i:i + len(x)] += y[:len(out) - i]
            at += s
        return out
    if kind == "laser":
        x = t(0.35)
        s = np.sign(sweep(1800 * np.exp(-9 * x) + 90)) * np.exp(-7 * x)
    elif kind == "explosion":
        x = t(1.8)
        s = np.convolve(noise[:len(x)], np.ones(60) / 60, "same") * 6 * np.exp(-2.6 * x) + sweep(70 * np.exp(-2 * x) + 25) * np.exp(-3 * x)
    elif kind == "coin":
        s = tones([(988, 0.08), (1319, 0.1)], 8)
    elif kind == "jump":
        x = t(0.28)
        s = np.sign(sweep(220 + 900 * x / 0.28)) * np.exp(-5 * x) * 0.6
    elif kind == "alarm":
        x = t(3)
        s = sweep(700 + 260 * np.sin(2 * np.pi * 1.4 * x))
    elif kind == "bell":
        x = t(2)
        s = sum(a * np.sin(2 * np.pi * f * x) * np.exp(-d * x) for f, a, d in ((880, 1, 2.2), (1760, 0.5, 3), (2637, 0.35, 4.5), (4752, 0.2, 7)))
    elif kind == "click":
        x = t(0.05)
        s = noise[:len(x)] * np.exp(-180 * x) + np.sin(2 * np.pi * 1900 * x) * np.exp(-120 * x)
    elif kind == "whoosh":
        x = t(0.8)
        s = np.convolve(noise[:len(x)], np.ones(14) / 14, "same") * np.sin(np.pi * x / 0.8) ** 2 * 3
    elif kind == "error":
        s = np.concatenate([np.sign(np.sin(2 * np.pi * 140 * t(0.18))) * 0.6, np.zeros(rate // 16), np.sign(np.sin(2 * np.pi * 110 * t(0.35))) * 0.6])
    elif kind == "success":
        s = tones([(523, 0.1), (659, 0.1), (784, 0.1), (1047, 0.3)], 4)
    elif kind == "heartbeat":
        x = t(0.16)
        beat = np.sin(2 * np.pi * 55 * x) * np.exp(-18 * x)
        s = np.tile(np.concatenate([beat, np.zeros(rate // 9), beat * 0.7, np.zeros(rate // 2)]), 4)
    elif kind == "drop":
        x = t(0.16)
        s = sweep(300 + 1500 * x / 0.16) * np.exp(-14 * x)
    else:
        s = np.sin(2 * np.pi * 1000 * t(0.8))
    n = min(len(s) // 8, 200)
    s = np.asarray(s, dtype=float)
    s[:n] *= np.linspace(0, 1, n)
    s[-n:] *= np.linspace(1, 0, n)
    return kind, s / max(1e-9, np.abs(s).max()) * 0.89
