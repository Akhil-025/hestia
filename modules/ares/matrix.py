"""
modules/ares/matrix.py - a weighted decision matrix with "what would change the answer"

You give the options, the criteria with weights and your own score for each option on each criterion; no language
model is involved, so every number in the answer is one you supplied or arithmetic on them. Beyond the ranking it
works out how robust the winner is: for each criterion, how much its weight would have to change for the
runner-up to win, and whether a single score could flip it.

Text it understands (one criterion per clause, separated by ";" or new lines or "."):

    salary: A 8, B 6 (weight 3); growth: A 5, B 9 (weight 2); commute: A 7, B 4
    cost x2: flat 6, house 8; space: flat 5, house 9

Scores are 0-10. A missing weight is 1.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


def _num(x: float) -> str:
    """Write a number without needless zeros.

    Args:
        x (float): The value.

    Returns:
        str: A number without needless zeros.
    """
    return f"{x:.2f}".rstrip("0").rstrip(".")


class MatrixInputError(ValueError):
    """The options, criteria or scores can't form a matrix (the message says what's missing)."""


@dataclass
class Matrix:
    """Matrix record."""
    options: list[str]
    weights: dict[str, float]                       # criterion -> weight
    scores: dict[str, dict[str, float]]             # option -> criterion -> 0..10

    def validate(self) -> None:
        """Refuse a table with too few options, missing scores or impossible ones.

        Raises:
            MatrixInputError: If ``not 0 <= v <= 10``.
        """
        if len(self.options) < 2:
            raise MatrixInputError("I need at least two options to compare.")
        if not self.weights:
            raise MatrixInputError("I need at least one criterion, e.g. \"salary: A 8, B 6\".")
        import math
        for c, w in self.weights.items():
            if not math.isfinite(w) or w < 0:
                raise MatrixInputError(f"Use a finite nonnegative weight for {c}.")
        if not math.isfinite(sum(self.weights.values())):
            raise MatrixInputError("Rescale the weights.")
        if sum(self.weights.values()) <= 0:
            raise MatrixInputError("At least one criterion needs a weight above zero.")
        missing = [f"{o} on {c}" for o in self.options for c in self.weights if c not in self.scores.get(o, {})]
        if missing:
            raise MatrixInputError("Missing scores: " + ", ".join(missing[:6]) + ".")
        for o in self.options:
            for c, v in self.scores[o].items():
                if not 0 <= v <= 10:
                    raise MatrixInputError(f"Scores are 0 to 10; {o} on {c} is {v:g}.")

    def total(self, option: str, weights: Optional[dict[str, float]] = None) -> float:
        """The weighted score of an option.

        Args:
            option (str): The name of the option.
            weights (Optional[dict[str, float]]): How much each part counts. Optional.

        Returns:
            float: The weighted score of an option.
        """
        import math
        w = self.weights if weights is None else weights
        tw = sum(w.values())
        if not math.isfinite(tw) or tw <= 0 or any(not math.isfinite(v) or v < 0 for v in w.values()):
            raise MatrixInputError("Invalid weights")
        return sum((w[c] / tw) * self.scores[option][c] for c in w)


@dataclass
class Flip:
    """Flip record."""
    criterion: str
    current: float
    needed: float          # the weight at which the runner-up would win

    def describe(self, runner_up: str) -> str:
        """Say how much a score must change to make another option win.

        Args:
            runner_up (str): The second-best option.

        Returns:
            str: The text.
        """
        verb = "more" if self.needed > self.current else "less"
        return f"{runner_up} wins if {self.criterion} weighs {verb} than {_num(self.needed)} (now {_num(self.current)})"


@dataclass
class Result:
    """Result record."""
    ranking: list[tuple[str, float]]
    flips: list[Flip] = field(default_factory=list)
    score_flip: Optional[tuple[str, str, float]] = None   # (option, criterion, points) smallest single-score change
    decisive_margin: float = 0.0

    @property
    def winner(self) -> str:
        """The best option.

        Returns:
            str: The best option.
        """
        return self.ranking[0][0]

    @property
    def runner_up(self) -> str:
        """The second-best option.

        Returns:
            str: The second-best option.
        """
        return self.ranking[1][0]

    def summary(self) -> str:
        """Say who wins, by how much, and whether that is a real difference.

        Returns:
            str: The finished text.
        """
        parts = [f"{o} {s:.1f}" for o, s in self.ranking]
        margin = self.ranking[0][1] - self.ranking[1][1]
        if margin < 1e-9:
            text = f"It's a tie: {', '.join(parts)} (out of 10)."
        else:
            text = f"{self.winner} comes out ahead: {', '.join(parts)} (out of 10)."
        if self.flips:
            f = self.flips[0]
            text += f" Closest call: {f.describe(self.runner_up)}."
        elif margin > 1e-9:
            text += f" No change to a single weight would put {self.runner_up} ahead."
        if self.score_flip and margin > 1e-9:
            o, c, pts = self.score_flip
            text += f" One score would have to move {_num(pts)} points ({o} on {c}) for them to draw level."
        if 1e-9 < margin < 0.5:
            text += " That's close enough that your gut feeling is a fair tie-breaker."
        return text


def analyse(m: Matrix) -> Result:
    """Rank the options, and find out how little would have to change for another winner.

    Args:
        m (Matrix): The table of options and criteria.

    Returns:
        Result: The ``Result``.
    """
    m.validate()
    ranking = sorted(((o, m.total(o)) for o in m.options), key=lambda t: -t[1])
    res = Result(ranking=ranking)
    if len(ranking) < 2:
        return res
    win, run = ranking[0][0], ranking[1][0]
    # N = sum_i w_i * d_i, d_i = score(win) - score(run). Raising criterion c's weight by delta changes N by
    # delta * d_c; the runner-up wins once N + delta * d_c < 0, i.e. only on criteria where the runner-up scores
    # higher (d_c < 0), at delta = N / -d_c. Lowering a weight can also flip it, where the winner leads (d_c > 0):
    # the weight would have to drop by N / d_c, which is only possible if that is less than the weight itself.
    n = sum(m.weights[c] * (m.scores[win][c] - m.scores[run][c]) for c in m.weights)
    flips: list[Flip] = []
    for c, w in m.weights.items():
        d = m.scores[win][c] - m.scores[run][c]
        if d < 0:
            flips.append(Flip(c, w, w + n / -d))
        elif d > 0 and n / d < w:
            flips.append(Flip(c, w, w - n / d))
    # Most relevant first: the smallest relative change.
    flips.sort(key=lambda f: abs(f.needed - f.current) / max(f.current, 1e-9))
    res.flips = [f for f in flips if abs(f.needed - f.current) <= max(2 * f.current, 3)]
    # Smallest single score change (either raising the runner-up or lowering the winner) that reverses them.
    best = None
    for c, w in m.weights.items():
        if w <= 0:
            continue
        points = n / w                                  # total points needed on one criterion
        room_up = 10 - m.scores[run][c]
        room_down = m.scores[win][c]
        for opt, room in ((run, room_up), (win, room_down)):
            if points <= room and (best is None or points < best[2]):
                best = (opt, c, points)
    res.score_flip = best
    res.decisive_margin = ranking[0][1] - ranking[1][1]
    return res


# ---------------------------------------------------------------------------
# Text parsing
# ---------------------------------------------------------------------------

_WEIGHT_RE = re.compile(r"\(?\b(?:weight|weighted|w|importance)\s*[:=]?\s*(\d+(?:\.\d+)?)\)?|\bx\s*(\d+(?:\.\d+)?)\b", re.I)
_PAIR_RE = re.compile(r"([A-Za-z][\w &'\-]*?)\s*[:=]?\s+(\d+(?:\.\d+)?)(?=\s*(?:,|and\b|$|\(|/))", re.I)


def parse_text(text: str, options_hint: Optional[list[str]] = None) -> Matrix:
    """Build a Matrix from "criterion: option score, option score (weight N); ..." text.

    Args:
        text (str): The text to work on.
        options_hint (Optional[list[str]]): The options that were read already. Optional.

    Returns:
        Matrix: The parsed text.
    """
    clauses = [c.strip() for c in re.split(r";|\n|\.(?=\s|$)", text or "") if ":" in c]
    weights: dict[str, float] = {}
    scores: dict[str, dict[str, float]] = {}
    order: list[str] = []
    for clause in clauses:
        head, _, rest = clause.partition(":")
        crit = head.strip()
        w = 1.0
        wm = _WEIGHT_RE.search(crit) or _WEIGHT_RE.search(rest)
        if wm:
            w = float(wm.group(1) or wm.group(2))
            crit = _WEIGHT_RE.sub("", crit).strip()
            rest = _WEIGHT_RE.sub("", rest)
        crit = re.sub(r"^(?:compare\s+.*?\b(?:on|by)\s+)", "", crit, flags=re.I).strip(" ,-").lower()
        if not crit:
            continue
        pairs = _PAIR_RE.findall(rest)
        if not pairs:
            continue
        weights[crit] = w
        for name, val in pairs:
            name = re.sub(r"^(?:and|or)\s+", "", name.strip(), flags=re.I).strip()
            key = _match_option(name, order + list(options_hint or []))
            if key not in order:
                order.append(key)
            scores.setdefault(key, {})[crit] = float(val)
    options = [o for o in (options_hint or []) if o in scores] + [o for o in order if o not in (options_hint or [])]
    return Matrix(options=options or order, weights=weights, scores=scores)


def _match_option(name: str, known: list[str]) -> str:
    """Match a name to one that was already used, also when it is shortened.

    Args:
        name (str): Name to use.
        known (list[str]): The options you named.

    Returns:
        str: The text.
    """
    low = name.lower()
    for k in known:
        if k.lower() == low or k.lower().endswith(" " + low) or low.endswith(" " + k.lower()):
            return k
    return name


def from_entities(entities: dict) -> Optional[Matrix]:
    """{"options": [...], "criteria": {name: weight}, "scores": {option: {criterion: score}}} as the NLU may give it.

    Args:
        entities (dict): Entities the NLU extracted for this request.

    Returns:
        Optional[Matrix]: The ``Matrix``. None if ``not isinstance(crit, dict) or not
            isinstance(scores, dict)``.

    Raises:
        MatrixInputError: When the wrapped operation fails.
    """
    crit = entities.get("criteria")
    scores = entities.get("scores")
    if not isinstance(crit, dict) or not isinstance(scores, dict):
        return None
    try:
        weights = {str(k).lower(): float(v) for k, v in crit.items()}
        sc = {str(o): {str(c).lower(): float(v) for c, v in (vals or {}).items()} for o, vals in scores.items()}
    except (TypeError, ValueError):
        raise MatrixInputError("Weights and scores need to be numbers.")
    opts = entities.get("options")
    options = [str(o) for o in opts] if isinstance(opts, list) and opts else list(sc)
    return Matrix(options=options, weights=weights, scores=sc)
