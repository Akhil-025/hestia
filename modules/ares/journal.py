"""
modules/ares/journal.py

The decision journal for decisions you log by hand: what you decided, why,
what you expect, and when to look back. Money decisions ("bought 50 HDFCBANK
because the valuation is low, expect 15% in a year") live here too, because
Ares owns decisions; Pluto used to keep its own journal and its rows are
copied across once on start-up.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

JOURNAL_INTENTS = frozenset({"log_decision", "review_decisions"})

_GOOD = {"good", "right", "worked", "yes", "success"}
_BAD = {"bad", "wrong", "failed", "no", "failure"}


def _verdict_to_outcome(verdict: str) -> str:
    """Map a free-form verdict onto Ares's outcome scale.

    Args:
        verdict (str): What you said about it ("worked", "wrong", "so-so").

    Returns:
        str: ``success``, ``failure`` or ``mixed``.
    """
    v = (verdict or "").strip().lower()
    return "success" if v in _GOOD else "failure" if v in _BAD else "mixed"


def _num(e: dict, key: str) -> Optional[float]:
    """Read a number from the entities, if it is one.

    Args:
        e (dict): Entities.
        key (str): Entity name.

    Returns:
        Optional[float]: The number, or None.
    """
    try:
        return float(e.get(key))
    except (TypeError, ValueError):
        return None


class JournalMixin:
    """Logged-decision handlers for AresEngine (needs ``self._db``, an AresDB)."""

    def _journal_today(self) -> date:
        """Return today's date (a seam for tests).

        Returns:
            date: Today's date (a seam for tests).
        """
        return date.today()

    def _log_decision(self, e: dict) -> dict:
        """Log a decision with its reason, what you expect and a review date.

        Say, for example: "log decision bought HDFCBANK because valuation is low expect 15% review
        in 12 months".

        Args:
            e (dict): ``decision`` (or ``what``), ``reason``, ``expected`` and ``review_months`` (default 12).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if e.get("entry"):                                 # the answer to the question below: the fuller entry
            from modules.ares.verdict_skills import SKILLS
            return SKILLS.handle(self, "ares_decision_entry", {"raw_query": f"log a decision: {e['entry']}"})
        what = str(e.get("decision") or e.get("what") or "").strip()
        if not what:
            return {"response": "What did you decide? Tell me in one go what you chose, what you turned down, why, what you "
                                "expect, by when, and how sure you are. For example: \"chose HDFCBANK over a fixed deposit "
                                "because the valuation is low, expect 15% by 1 June, 70% sure, type money\".",
                    "data": {"needs_clarification": True, "missing_slot": "entry"}, "confidence": 0.5}
        if len(what) > 300:
            return {"response": "Keep the decision under 300 characters.", "data": {}, "confidence": 0.4}
        months = _num(e, "review_months")
        months = 12 if months is None else max(0.0, months)
        review = (self._journal_today() + timedelta(days=int(months * 30.44))).isoformat()
        reason = str(e.get("reason") or "")[:500]
        expected = str(e.get("expected") or e.get("expectation") or "")[:300]
        did = self._db.add_decision("manual", what, json.dumps({"reason": reason, "expected": expected}))
        self._db.set_review(did, review)
        self.events.publish("decision_made", {"id": int(did), "topic": what, "review_at": review, "kind": "manual"})
        return {"response": f"Logged decision #{did}: {what}. I'll bring it up for review on {review}, so you can "
                            f"compare what happened with what you expected.",
                "data": {"id": did, "review_on": review}, "confidence": 0.9}

    def _review_decisions(self, e: Optional[dict] = None) -> dict:
        """Record how a logged decision turned out, or list the journal and what is due for review.

        Say, for example: "review my financial decisions".

        Args:
            e (Optional[dict]): ``id`` with ``outcome`` or ``verdict`` to record one. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        e = e or {}
        if e.get("id") and (e.get("outcome") or e.get("verdict")):
            try:
                did = int(float(e["id"]))
            except (TypeError, ValueError):
                did = -1
            row = self._db.get_decision(did) if did > 0 else None
            if not row:
                return {"response": f"There's no decision #{e['id']}.", "data": {}, "confidence": 0.5}
            self._db.record_outcome(did, _verdict_to_outcome(str(e.get("verdict") or e.get("outcome"))),
                                    str(e.get("outcome") or "")[:500])
            return {"response": f"Recorded the outcome for decision #{did}.", "data": {"id": did}, "confidence": 0.9}
        rows = [r for r in self._db.recent(500) if r.get("kind") == "manual"]
        if not rows:
            return {"response": "Your decision journal is empty. Log one with: log decision ... because ..., "
                                "expect ...", "data": {}, "confidence": 0.6}
        today = self._journal_today().isoformat()
        due = [r for r in rows if not r.get("outcome") and (r.get("review_at") or "9999")[:10] <= today]
        reviewed = [r for r in rows if r.get("outcome")]
        good = sum(1 for r in reviewed if r["outcome"] == "success")
        text = f"{len(rows)} decisions logged, {len(reviewed)} reviewed"
        text += f" ({good} judged good)." if reviewed else "."
        if due:
            def _expected(r: dict) -> str:
                """Return what was expected of a logged decision.

                Args:
                    r (dict): A decision row.

                Returns:
                    str: The expectation, or ``not stated``.
                """
                try:
                    return json.loads(r.get("summary") or "{}").get("expected") or "not stated"
                except (ValueError, AttributeError):
                    return "not stated"
            text += " Due for review: " + "; ".join(f"#{r['id']} {r['topic']} (expected: {_expected(r)})"
                                                     for r in due[:5])
        return {"response": text, "data": {"decisions": rows[:50], "due": [r["id"] for r in due]},
                "confidence": 0.85}


def migrate_decisions_from(old_db: str, db: Any) -> int:
    """Copy Pluto's old decision journal into Ares's, once.

    Rows are copied only when Ares has no hand-logged decisions yet, so calling
    this on every start is safe.

    Args:
        old_db (str): Pluto's database path.
        db (Any): Ares's AresDB.

    Returns:
        int: Number of decisions copied.
    """
    if not old_db or not Path(old_db).exists():
        return 0
    if any(r.get("kind") == "manual" for r in db.recent(500)):
        return 0
    try:
        src = sqlite3.connect(f"file:{Path(old_db).as_posix()}?mode=ro", uri=True)
        src.row_factory = sqlite3.Row
    except sqlite3.Error:
        return 0
    try:
        if not src.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='decisions'").fetchone():
            return 0
        cols = {r[1] for r in src.execute("PRAGMA table_info(decisions)")}
        if "decided_on" not in cols:
            return 0
        rows = [dict(r) for r in src.execute("SELECT * FROM decisions ORDER BY id")]
    except sqlite3.Error:
        logger.exception("migrate_decisions_from: could not read %s", old_db)
        return 0
    finally:
        src.close()
    for r in rows:
        did = db.add_decision("manual", str(r.get("decision") or "")[:300],
                              json.dumps({"reason": r.get("reason") or "", "expected": r.get("expected") or ""}))
        if r.get("review_on"):
            db.set_review(did, r["review_on"])
        if r.get("verdict") or r.get("outcome"):
            db.record_outcome(did, _verdict_to_outcome(r.get("verdict") or ""), r.get("outcome") or "")
    return len(rows)
