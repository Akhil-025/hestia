"""
modules/hephaestus/locus_skills.py

Two drawings of control engineering: the root locus, with the gain at which a loop starts to swing, and the Nyquist plot.
"""
from __future__ import annotations

import math
import re
from typing import Any, Optional

import numpy as np

from core.skills import Skills, listed
from modules.hephaestus.dynamics_skills import margins, transfer
from modules.hephaestus.science_skills import _plt, _save

SKILLS = Skills("hephaestus")


def crossings(num: np.ndarray, den: np.ndarray) -> list[tuple[float, float]]:
    """The gains at which a pole of the closed loop stands on the imaginary axis.

    Args:
        num (np.ndarray): Numerator of the open loop, highest power first.
        den (np.ndarray): Denominator.

    Returns:
        list[tuple[float, float]]: Gain and frequency in rad/s, smallest gain first.
    """
    # den(jw) + K num(jw) = 0 with a real K: the imaginary part of den/num, or of den·conj(num), is zero there.
    def split(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """A polynomial at jw as a real and an imaginary polynomial in w.

        Args:
            p (np.ndarray): In s, highest power first.

        Returns:
            tuple[np.ndarray, np.ndarray]: Both, highest power first.
        """
        n = len(p) - 1
        c = np.array([a * 1j ** (n - i) for i, a in enumerate(p)])
        return c.real, c.imag
    (dr, di), (nr, ni) = split(den), split(num)
    im = np.polysub(np.polymul(di, nr), np.polymul(dr, ni))
    im = np.where(np.abs(im) < 1e-12 * max(1e-300, np.max(np.abs(im))), 0, im)
    out = []
    for w in np.roots(np.trim_zeros(im, "f")) if np.any(im) else []:
        if abs(w.imag) > 1e-6 * max(1, abs(w)) or w.real < -1e-9:
            continue
        below = np.polyval(num, 1j * w.real)
        if abs(below) < 1e-12:
            continue
        k = -np.polyval(den, 1j * w.real) / below
        if k.real > 1e-9:
            out.append((float(k.real), float(max(0.0, w.real))))
    return sorted({(round(k, 9), round(w, 9)) for k, w in out})


def stable_gains(num: np.ndarray, den: np.ndarray) -> list[tuple[float, float]]:
    """The ranges of positive gain for which the closed loop is stable.

    Args:
        num (np.ndarray): Numerator of the open loop.
        den (np.ndarray): Denominator.

    Returns:
        list[tuple[float, float]]: From and to; the end may be infinite.
    """
    edges = [0.0] + [k for k, _ in crossings(num, den)] + [math.inf]
    out: list[tuple[float, float]] = []
    for a, b in zip(edges, edges[1:]):
        if b - a < 1e-9:
            continue
        mid = (a + b) / 2 if math.isfinite(b) else 2 * a + 1
        if max(np.roots(np.polyadd(den, mid * num)).real, default=-1) < 0:
            out = out[:-1] + [(out[-1][0], b)] if out and out[-1][1] == a else out + [(a, b)]
    return out


def damped_gain(num: np.ndarray, den: np.ndarray, zeta: float = 0.707) -> Optional[float]:
    """The largest gain at which every swinging pole still has some damping.

    Args:
        num (np.ndarray): Numerator of the open loop.
        den (np.ndarray): Denominator.
        zeta (float): The damping ratio. Defaults to ``0.707``.

    Returns:
        Optional[float]: The gain; None when there is none or no end.
    """
    def good(k: float) -> bool:
        """Whether a gain keeps the damping.

        Args:
            k (float): The gain.

        Returns:
            bool: True if so.
        """
        r = np.roots(np.polyadd(den, k * num))
        return all(z.real < 0 and -z.real / abs(z) >= zeta for z in r)
    row = np.logspace(-4, 6, 800) * max(1e-9, float(np.max(np.abs(den)))) / max(1e-9, float(np.max(np.abs(num))))
    fits = [good(k) for k in row]
    if not any(fits) or fits[-1]:
        return None
    i = max(j for j, f in enumerate(fits) if f)
    lo, hi = row[i], row[i + 1]
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if good(mid) else (lo, mid)
    return float(lo)


_ASK = r"(?:(?:show|give|draw|plot|make|generate|create|find|what(?:'s| is))(?: me)? )?(?:an? |the )?"


@SKILLS.add("hephaestus_root_locus", _ASK + r"(?P<a>root[- ]?locus|nyquist)(?: (?:plot|diagram|curve))?(?: of| for)? (?P<g>.*\bs\b.*|.*\ds.*|.*s\^.*)")
def locus(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """The root locus or the Nyquist plot of an open loop, and the gains for which the closed loop is stable.

    Say, for example: "root locus of 1/(s(s+2)(s+4))".

    Args:
        engine (Any): Hephaestus.
        text (str): "root locus of 1/(s(s+2)(s+4))".
        m (dict): ``g`` is the open loop, ``a`` the drawing.

    Returns:
        tuple[str, dict]: The gains and the picture.

    Raises:
        ValueError: When there is no transfer function.
    """
    raw = m.get("g") or ""
    if not raw:
        raise ValueError("Give the open loop, for example \"root locus of 1/(s(s+2)(s+4))\"")
    num, den = transfer(raw)
    plt = _plt()
    edge, ranges = crossings(num, den), stable_gains(num, den)
    span = lambda a, b: f"above {a:.4g}" if not math.isfinite(b) else f"below {b:.4g}" if a == 0 else f"from {a:.4g} to {b:.4g}"
    lines = ["With feedback around a gain K, the loop is stable for every positive K." if ranges == [(0.0, math.inf)] else f"With feedback around a gain K, the loop is stable for K {listed([span(a, b) for a, b in ranges])}." if ranges else "No positive gain makes this loop stable."]
    swing = [(k, w) for k, w in edge if w > 0]
    if swing and ranges:
        lines.append(f"At K = {swing[0][0]:.4g} it swings at {swing[0][1]:.4g} rad/s ({swing[0][1] / 2 / math.pi:.3g} Hz) without end.")
    data: dict[str, Any] = {"stable": [[a, b if math.isfinite(b) else None] for a, b in ranges], "crossings": edge}
    poles, zeros = np.roots(den), np.roots(num) if len(num) > 1 else np.array([])
    if "nyq" in (m.get("a") or "").lower():
        pts = [abs(z) for z in np.concatenate([poles, zeros]) if abs(z) > 1e-9] or [1.0]
        w = np.logspace(math.log10(min(pts)) - 2, math.log10(max(pts)) + 2, 6000)
        h = np.polyval(num, 1j * w) / np.polyval(den, 1j * w)
        fig, ax = plt.subplots(figsize=(5.6, 5.2))
        reach = max(1.6, min(8.0, 1.2 * float(np.max(np.abs(h)))))
        ax.plot(h.real, h.imag, label="ω > 0")
        ax.plot(h.real, -h.imag, "--", lw=1, label="ω < 0")
        ax.plot(np.cos(np.linspace(0, 2 * np.pi, 200)), np.sin(np.linspace(0, 2 * np.pi, 200)), color="#8a8a8a", lw=0.7)
        ax.plot([-1], [0], "x", color="#b3261e", ms=8, label="-1")
        ax.set(xlim=(-reach, reach), ylim=(-reach, reach), xlabel="Real part", ylabel="Imaginary part", aspect="equal")
        ax.legend(frameon=False)
        g, near = margins(num, den), float(np.min(np.abs(1 + h)))
        unstable = int(np.sum(poles.real > 1e-9))
        closed = int(np.sum(np.roots(np.polyadd(den, num)).real > 1e-9))
        lines.append(f"At K = 1 the curve goes around the point -1 {abs(closed - unstable)} times" + (f" and the open loop has {unstable} unstable pole{'s' * (unstable != 1)}" if unstable else "") + f", so the closed loop is {'stable' if not closed and max(np.roots(np.polyadd(den, num)).real) < -1e-9 else 'not stable'}. It comes within {near:.3g} of -1" + ("; 0.5 or more is comfortable." if near < 0.5 else ", which is comfortable."))
        lines.append((f"Phase margin {g['phase']:.1f}°" if math.isfinite(g["phase"]) else "The gain never crosses 1") + (f", gain margin {g['gain']:.1f} dB." if math.isfinite(g["gain"]) else ", and no larger gain makes it swing."))
        data |= {"nearest": near, "unstable_closed": closed, "phase_margin": g["phase"], "gain_margin": g["gain"]}
        p = _save(fig, "nyquist plot")
    else:
        top = (max(k for k, _ in edge) if edge else max(1.0, float(np.max(np.abs(den)) / np.max(np.abs(num))))) * 3000
        ks = np.concatenate([[0], np.logspace(math.log10(top) - 8, math.log10(top), 6000)])
        row = [np.sort_complex(np.roots(np.polyadd(den, k * num))) for k in ks]
        n = max(len(r) for r in row)
        row = [r for r in row if len(r) == n]
        line = [row[0]]
        for r in row[1:]:                                          # keep each branch with its own pole: take the nearest one
            left, now = list(r), []
            for z in line[-1]:
                now.append(left.pop(int(np.argmin([abs(z - q) for q in left]))))
            line.append(np.array(now))
        b = np.array(line)
        size = 2.2 * max([abs(z) for z in np.concatenate([poles, zeros])] + [w for _, w in edge] + [0.5])
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        for i in range(b.shape[1]):
            ax.plot(b[:, i].real, b[:, i].imag, color="#2a78d6")
        ax.plot(poles.real, poles.imag, "x", color="#0b0b0b", ms=8, label="poles")
        if len(zeros):
            ax.plot(zeros.real, zeros.imag, "o", mfc="none", color="#0b0b0b", ms=8, label="zeros")
        ax.axvline(0, color="#8a8a8a", lw=0.8)
        ax.set(xlim=(-size, size / 1.5), ylim=(-size, size), xlabel="Real part (1/s)", ylabel="Imaginary part (rad/s)")
        ax.legend(frameon=False)
        if ranges and (k := damped_gain(num, den)):
            lines.append(f"K = {k:.4g} is the most that keeps a damping ratio of 0.707, about 4% overshoot.")
            data["damped_gain"] = k
        away = len(poles) - len(zeros)
        if away > 1:
            lines.append(f"{away} branches run off at {listed([f'{180 * (2 * i + 1) / away:.0f}°' for i in range(away)])} from {(poles.sum().real - zeros.sum().real if len(zeros) else poles.sum().real) / away:.4g} on the real axis.")
        p = _save(fig, "root locus")
    return "\n".join(lines) + f"\nPicture: {p}", {**data, "file": p}
