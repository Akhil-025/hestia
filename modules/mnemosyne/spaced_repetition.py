"""
modules/mnemosyne/spaced_repetition.py

Spaced-repetition scheduling for facts tagged as study material. When a card comes back is decided by FSRS-6, a model of forgetting that
was fitted on hundreds of millions of real reviews; SM-2, which did it before, still keeps the card's ease.


Design
------
* ``sm2_update`` is a pure function: (ease, interval, reps, quality) in,
  new scheduling state out. Every constant is visible and unit-tested; no
  clock, no database.
* ``StudyStore`` persists one "card" per tagged fact. A card is just a
  pointer (``fact_key``) plus scheduling state — the fact's text stays in
  Mnemosyne's ``facts`` table, so editing or forgetting a fact never leaves
  a stale copy here. The engine removes a card when its fact is forgotten.
* Like ``core/quiz_store.py`` this owns its own table (created with
  ``CREATE TABLE IF NOT EXISTS`` on open), so an existing Mnemosyne
  database needs no migration.

Dates are plain ``YYYY-MM-DD`` strings and every method that needs "today"
takes it as a parameter (default: the machine's local date), which is what
makes the due-today logic testable without patching the clock.
"""
from __future__ import annotations

import math
import sqlite3
import threading
from datetime import date, timedelta
from pathlib import Path
from typing import Optional
from core.safe_sqlite import SafeConnection

# SM-2 constants (Wozniak, 1990).
_INITIAL_EASE = 2.5
_MIN_EASE = 1.3
_FIRST_INTERVAL_DAYS = 1
_SECOND_INTERVAL_DAYS = 6
_PASS_QUALITY = 3          # quality >= 3 is a successful recall

# FSRS-6 with its default parameters (open-spaced-repetition, MIT). Reviews are counted in whole days.
_W = (0.212, 1.2931, 2.3065, 8.2956, 6.4133, 0.8334, 3.0194, 0.001, 1.8722, 0.1666, 0.796, 1.4835, 0.0614, 0.2629, 1.6483, 0.6014, 1.8729, 0.5425, 0.0912, 0.0658, 0.1542)
_DECAY = -_W[20]
_FACTOR = 0.9 ** (1 / _DECAY) - 1
KEEP = 0.9                                                         # the chance of still knowing a card on the day it comes back
_LONGEST = 36500

# Replies that mean "I don't know" — graded as a lapse without pretending the
# text was an attempt at the answer.
SKIP_WORDS = frozenset({
    "skip", "pass", "idk", "i don't know", "i dont know", "don't know",
    "dont know", "no idea", "not sure", "forgot", "i forgot",
})

# Similarity thresholds for grade_recall (difflib ratio on normalised text).
_GOOD_RATIO = 0.85
_HARD_RATIO = 0.55


def sm2_update(ease: float, interval_days: int, reps: int, quality: int) -> dict:
    """Apply one SM-2 review.

    Returns ``{"ease", "interval_days", "reps", "lapsed"}``. A quality
    below 3 is a lapse: repetitions reset and the card comes back tomorrow
    (ease is still adjusted, so a card you keep failing gets reviewed more
    often than an easy one once it recovers).

    Args:
        ease (float): How easy the card was so far.
        interval_days (int): The days until the last review.
        reps (int): How often you knew it in a row.
        quality (int): How well you knew it, from 0 to 5.

    Returns:
        dict: A dictionary with ``ease``, ``interval_days``, ``reps`` and ``lapsed``.
    """
    quality = max(0, min(5, int(quality)))
    ease = float(ease) if ease else _INITIAL_EASE

    # The ease update applies to every review, pass or fail.
    ease = max(
        _MIN_EASE,
        ease + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02)),
    )

    if quality < _PASS_QUALITY:
        return {
            "ease": round(ease, 4),
            "interval_days": _FIRST_INTERVAL_DAYS,
            "reps": 0,
            "lapsed": True,
        }

    if reps == 0:
        interval = _FIRST_INTERVAL_DAYS
    elif reps == 1:
        interval = _SECOND_INTERVAL_DAYS
    else:
        interval = max(1, round(interval_days * ease))

    return {
        "ease": round(ease, 4),
        "interval_days": interval,
        "reps": reps + 1,
        "lapsed": False,
    }


def _norm(text: str) -> str:
    """Write a text without capitals and marks, for comparing.

    Args:
        text (str): The text to work on.

    Returns:
        str: A text without capitals and marks.
    """
    return " ".join(
        "".join(c if c.isalnum() or c.isspace() else " " for c in (text or "").lower()).split()
    )


def grade_recall(answer: str, expected: str) -> int:
    """Auto-grade a free-text recall attempt into an SM-2 quality (0-5).

    Deliberately simple and deterministic so it is predictable by voice:
    an (almost) exact match is "good" (or "easy" when it is exact), a
    partial match is "hard", anything else — or an explicit "I don't
    know" — is a lapse. The caller always reveals the expected answer, so
    a harsh grade is corrected in front of the user rather than hidden.

    Args:
        answer (str): The text of the answer.
        expected (str): The right answer.

    Returns:
        int: The number.
    """
    import difflib

    import re
    from decimal import Decimal
    x, y = [(v or "").strip().casefold().replace("−", "-") for v in (answer, expected)]
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
    if re.fullmatch(number, y):
        return 5 if re.fullmatch(number, x) and Decimal(x) == Decimal(y) else 1
    negate = r"\b(?:not|no|never|neither|without)\b|n['’]t\b"
    if bool(re.search(negate, x)) != bool(re.search(negate, y)):
        return 1
    a, e = _norm(answer), _norm(expected)
    if not a or a in SKIP_WORDS or not e:
        return 1
    if a == e:
        return 5
    if " " + e + " " in " " + a + " ":
        # The answer contains the expected text ("it's Priya" vs "priya").
        return 4
    ratio = difflib.SequenceMatcher(None, a, e).ratio()
    # "art" isn't "heart" and "incorrect" isn't "correct"; only one letter too many or too few at the end is a slip ("priyaa").
    if (e in a or a in e) and not (abs(len(a) - len(e)) == 1 and a[:len(e)] == e[:len(a)]):
        return 1
    if ratio >= _GOOD_RATIO:
        return 4
    if ratio >= _HARD_RATIO:
        return 3
    return 1


def remembered(stability: float, days: float) -> float:
    """The chance of still knowing something.

    Args:
        stability (float): Days after which it is 90%.
        days (float): Days since the last review.

    Returns:
        float: From 0 to 1.
    """
    return (1 + _FACTOR * max(0.0, days) / max(0.001, stability)) ** _DECAY


def _start(grade: int) -> float:
    """How hard a card looks after its first review.

    Args:
        grade (int): 1 (forgotten) to 4 (easy).

    Returns:
        float: Not yet held between 1 and 10.
    """
    return _W[4] - math.exp(_W[5] * (grade - 1)) + 1


def fsrs_update(stability: Optional[float], difficulty: Optional[float], days: int, quality: int) -> dict:
    """Apply one review with FSRS-6.

    Args:
        stability (Optional[float]): Days after which the card is known with 90%; None before the first review.
        difficulty (Optional[float]): From 1 to 10; None before the first review.
        days (int): Days since the last review.
        quality (int): How well you knew it, from 0 to 5: below 3 is forgotten, 3 was hard, 4 and 5 are good. A typed answer that fits word for word isn't called easy, since nobody asked.

    Returns:
        dict: ``stability``, ``difficulty`` and ``interval_days``.
    """
    g = 1 if quality < _PASS_QUALITY else 2 if quality == _PASS_QUALITY else 3
    hold = lambda x: min(10.0, max(1.0, x))
    if stability is None or difficulty is None:
        s, d = _W[g - 1], hold(_start(g))
    else:
        known = remembered(stability, days)
        if days < 1:
            grow = math.exp(_W[17] * (g - 3 + _W[18])) * stability ** -_W[19]
            s = stability * (max(grow, 1.0) if g > 1 else grow)
        elif g == 1:
            s = min(_W[11] * difficulty ** -_W[12] * ((stability + 1) ** _W[13] - 1) * math.exp((1 - known) * _W[14]), stability / math.exp(_W[17] * _W[18]))
        else:
            s = stability * (1 + math.exp(_W[8]) * (11 - difficulty) * stability ** -_W[9] * (math.exp((1 - known) * _W[10]) - 1) * (_W[15] if g == 2 else 1))
        d = hold(_W[7] * _start(4) + (1 - _W[7]) * (difficulty - _W[6] * (g - 3) * (10 - difficulty) / 9))
    s = max(0.001, s)
    return {"stability": s, "difficulty": d, "interval_days": min(_LONGEST, max(1, round(s / _FACTOR * (KEEP ** (1 / _DECAY) - 1))))}


def from_sm2(ease: float, interval_days: int) -> tuple[float, float]:
    """A card that SM-2 has looked after, in the terms of FSRS: its interval is how long it holds, and its ease says how hard it is.

    Args:
        ease (float): 1.3 to about 3.
        interval_days (int): The last interval.

    Returns:
        tuple[float, float]: Stability and difficulty.
    """
    s = max(0.1, float(interval_days or 1))
    d = 11 - (float(ease or _INITIAL_EASE) - 1) / (math.exp(_W[8]) * s ** -_W[9] * (math.exp((1 - KEEP) * _W[10]) - 1))
    return s, min(10.0, max(1.0, d))


def _today(today: Optional[date]) -> date:
    """Today, unless a test sets another day.

    Args:
        today (Optional[date]): Today's date (injectable for tests).

    Returns:
        date: Today, unless a test sets another day.
    """
    return today or date.today()


_SCHEMA = """
CREATE TABLE IF NOT EXISTS study_cards (
    fact_key TEXT PRIMARY KEY,
    subject TEXT,
    ease REAL DEFAULT 2.5,
    interval_days INTEGER DEFAULT 0,
    reps INTEGER DEFAULT 0,
    lapses INTEGER DEFAULT 0,
    due_date TEXT,              -- YYYY-MM-DD; a new card is due immediately
    last_reviewed TEXT,         -- YYYY-MM-DD
    created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_study_cards_due ON study_cards(due_date);
"""


class StudyStore:
    """SQLite-backed scheduling state for study cards."""

    def __init__(self, db_path: str) -> None:
        """Initialise the ``StudyStore``.

        Args:
            db_path (str): Path of the SQLite database file.
        """
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, factory=SafeConnection)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.executescript(_SCHEMA)
            have = {r[1] for r in self._conn.execute("PRAGMA table_info(study_cards)")}
            for name in ("stability", "difficulty"):               # cards made before FSRS don't have them; they are worked out at their next review
                if name not in have:
                    self._conn.execute(f"ALTER TABLE study_cards ADD COLUMN {name} REAL")

    # -- tagging ---------------------------------------------------------

    def add_card(
        self, fact_key: str, subject: Optional[str] = None,
        today: Optional[date] = None,
    ) -> bool:
        """Tag *fact_key* as study material. Returns False if already tagged.

        Args:
            fact_key (str): Tag *fact_key* as study material.
            subject (Optional[str]): Subject line. Optional.
            today (Optional[date]): Today's date (injectable for tests). Optional.

        Returns:
            bool: True if there was something to change, otherwise False.

        Raises:
            ValueError: If ``not fact_key``.
        """
        if not fact_key:
            raise ValueError("add_card() requires a non-empty fact_key.")
        day = _today(today).isoformat()
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO study_cards
                    (fact_key, subject, ease, interval_days, reps, lapses,
                     due_date, created_at)
                VALUES (?, ?, ?, 0, 0, 0, ?, ?)
                """,
                (fact_key, subject, _INITIAL_EASE, day, day),
            )
            return cur.rowcount > 0

    def remove_card(self, fact_key: str) -> bool:
        """Remove a study card.

        Args:
            fact_key (str): The name of the fact.

        Returns:
            bool: True if there was something to change, otherwise False.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM study_cards WHERE fact_key = ?", (fact_key,)
            )
            return cur.rowcount > 0

    def get_card(self, fact_key: str) -> Optional[dict]:
        """Read a study card.

        Args:
            fact_key (str): The name of the fact.

        Returns:
            Optional[dict]: A study card.
        """
        row = self._conn.execute(
            "SELECT * FROM study_cards WHERE fact_key = ?", (fact_key,)
        ).fetchone()
        return dict(row) if row else None

    def list_cards(self, limit: int = 200) -> list[dict]:
        """The study cards, the ones due first.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``200``.

        Returns:
            list[dict]: The study cards, the ones due first.
        """
        cur = self._conn.execute(
            "SELECT * FROM study_cards ORDER BY due_date ASC, fact_key ASC LIMIT ?",
            (limit,),
        )
        return [dict(r) for r in cur.fetchall()]

    # -- scheduling ------------------------------------------------------

    def due_cards(self, today: Optional[date] = None, limit: int = 50) -> list[dict]:
        """Cards due on or before *today*, most overdue first.

        Args:
            today (Optional[date]): The day that counts as today. Optional.
            limit (int): Maximum number of items to return. Defaults to ``50``.

        Returns:
            list[dict]: Cards due on or before *today*, most overdue first.
        """
        day = _today(today).isoformat()
        cur = self._conn.execute(
            """
            SELECT * FROM study_cards
            WHERE due_date <= ?
            ORDER BY due_date ASC, reps ASC, fact_key ASC
            LIMIT ?
            """,
            (day, limit),
        )
        return [dict(r) for r in cur.fetchall()]

    def review(
        self, fact_key: str, quality: int, today: Optional[date] = None
    ) -> Optional[dict]:
        """Record a review and reschedule. Returns the updated card, or None
        if *fact_key* isn't a study card (never raises for an unknown key —
        a misheard reference must not crash a review session).

        Args:
            fact_key (str): Returns the updated card, or None if *fact_key* isn't a study card (never raises
                for an unknown key — a misheard reference must not crash a review session).
            quality (int): How well you knew it, from 0 to 5.
            today (Optional[date]): Today's date (injectable for tests). Optional.

        Returns:
            Optional[dict]: The updated card, or None if *fact_key* isn't a study card . None if
                ``card is None``.
        """
        card = self.get_card(fact_key)
        if card is None:
            return None
        day = _today(today)
        result = sm2_update(
            card["ease"], card["interval_days"], card["reps"], quality
        )
        stable, hard = card.get("stability"), card.get("difficulty")
        if stable is None and card.get("last_reviewed") and card["interval_days"]:
            stable, hard = from_sm2(card["ease"], card["interval_days"])
        since = (day - date.fromisoformat(card["last_reviewed"][:10])).days if card.get("last_reviewed") else 0
        memory = fsrs_update(stable, hard, max(0, since), max(0, min(5, int(quality))))
        due = day + timedelta(days=memory["interval_days"])
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE study_cards
                SET ease = ?, interval_days = ?, reps = ?, lapses = lapses + ?,
                    due_date = ?, last_reviewed = ?, stability = ?, difficulty = ?
                WHERE fact_key = ?
                """,
                (
                    result["ease"], memory["interval_days"], result["reps"],
                    1 if result["lapsed"] else 0,
                    due.isoformat(), day.isoformat(), memory["stability"], memory["difficulty"], fact_key,
                ),
            )
        return self.get_card(fact_key)

    def stats(self, today: Optional[date] = None) -> dict:
        """Count the cards: all, due and new.

        Args:
            today (Optional[date]): Today's date (injectable for tests). Optional.

        Returns:
            dict: A dictionary with ``total``, ``due`` and ``new``.
        """
        day = _today(today).isoformat()
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN due_date <= ? THEN 1 ELSE 0 END) AS due,
                   SUM(CASE WHEN reps = 0 THEN 1 ELSE 0 END) AS new_cards
            FROM study_cards
            """,
            (day,),
        ).fetchone()
        return {
            "total": row["total"] or 0,
            "due": row["due"] or 0,
            "new": row["new_cards"] or 0,
        }
