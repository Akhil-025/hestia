"""
core/self_improve.py - Hestia learns from its own routing mistakes (rectification)

Before: "that was wrong, I meant my sleep log" was logged as a complaint and the classifier stopped trusting that
one decision, but Hestia never learned what was right: someone had to run ``main.py --label`` by hand.

Now the loop closes:

1. **Explicit corrections.** The part of the correction after "I meant" / "it should be" is routed on its own; if
   that gives a real intent different from the wrong one, the original question is saved as a training label for
   that intent (``data/classifier_labels.jsonl``, which the classifier weighs 3x) and the classifier is retrained
   in the background. An intent name said outright ("should be pluto_log_expense") is accepted as is.
2. **Learned shortcuts.** When the same question has been corrected to the same intent twice, it becomes an exact
   alias in ``data/learned_aliases.yaml``, loaded after ``config/intent_aliases.yaml``: from then on it routes
   instantly, without the model. Never for an intent that deletes data or acts outside Hestia, never over one of
   your own aliases, and "forget the shortcut for X" removes one.
3. **Implicit corrections.** A rephrase within 90 seconds that lands on a different intent marks the first answer
   as doubtful in ``logs/feedback.jsonl``, so it is not learned as correct. Doubt only: no label is written.

Everything here is local, never blocks a reply, and never raises into the caller.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# Relative to the project folder, like the rest of Hestia's data (the same files the classifier and the routing
# log already use).
DEFAULT_LABELS = Path("data") / "classifier_labels.jsonl"
DEFAULT_LEARNED = Path("data") / "learned_aliases.yaml"
DEFAULT_FEEDBACK = Path(__import__("os").environ.get("HESTIA_LOG_DIR", "logs")) / "feedback.jsonl"
PROMOTE_AFTER = 2
REPHRASE_WINDOW_S = 90.0
_NON_ANSWERS = {"chat", "report_mistake", "clarify_intent", "", None}

_LEAD = re.compile(
    r"^\s*(?:no[,.!]?\s*|nope[,.!]?\s*|wrong[,.!]?\s*|that(?:'s| was| is)\s+(?:wrong|not (?:it|right|what i (?:meant|asked|wanted)))"
    r"[,.!]?\s*|you got (?:it|that) wrong[,.!]?\s*|incorrect[,.!]?\s*)*"
    r"(?:i\s+(?:meant|wanted|asked for|was asking for|wanted you to)[:,]?\s+|i\s+mean[:,]?\s+|it\s+should\s+(?:have\s+)?be(?:en)?\s+"
    r"|should\s+(?:have\s+)?be(?:en)?\s+|instead\s+|actually\s+)?", re.I)


def correction_text(note: str) -> str:
    """The useful half of a correction: "that was wrong, I meant my sleep log" -> "my sleep log".

    Args:
        note (str): Note text.

    Returns:
        str: The useful half of a correction: "that was wrong, I meant my sleep log" -> "my sleep
            log".
    """
    text = " ".join(str(note or "").split())
    rest = _LEAD.sub("", text, count=1).strip(" .,!")
    return rest


def normalise(text: str) -> str:
    """Write a request the way the learned phrases are stored.

    Args:
        text (str): The text to work on.

    Returns:
        str: The cleaned value.
    """
    from core.classifier_data import normalise as _n
    return _n(text)


def _similar(a: str, b: str) -> float:
    """Rate how alike two requests are by the words they share.

    Args:
        a (str): The first text.
        b (str): The second text.

    Returns:
        float: The rating.
    """
    ta, tb = set(normalise(a).split()), set(normalise(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _now() -> str:
    """The present time in UTC, as text.

    Returns:
        str: The present time in UTC, as text.
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Lesson:
    """Lesson record."""
    learned: bool
    message: str
    correct_intent: Optional[str] = None
    promoted: bool = False


class Rectifier:
    """Learns from your corrections: a wording that you corrected goes to the right intent from then
    on.
    """
    def __init__(self, *, router: Optional[Callable[[str], tuple[str, float]]] = None,
                 retrain: Optional[Callable[[], Any]] = None, on_aliases_changed: Optional[Callable[[], Any]] = None,
                 labels_path: Path | str = DEFAULT_LABELS, learned_path: Path | str = DEFAULT_LEARNED,
                 feedback_path: Path | str = DEFAULT_FEEDBACK, promote_after: int = PROMOTE_AFTER,
                 min_confidence: float = 0.6, clock: Callable[[], float] = time.time) -> None:
        """Initialise the ``Rectifier``.

        Args:
            router (Optional[Callable[[str], tuple[str, float]]]): Names the module that would
                answer. Optional.
            retrain (Optional[Callable[[], Any]]): Trains the classifier anew. Optional.
            on_aliases_changed (Optional[Callable[[], Any]]): Is called when a phrase was learned or
                forgotten. Optional.
            labels_path (Path | str): The file with sentences that a person labelled. Defaults to
                ``DEFAULT_LABELS``.
            learned_path (Path | str): The file with the phrases that were learned. Defaults to
                ``DEFAULT_LEARNED``.
            feedback_path (Path | str): The file that keeps your corrections. Defaults to
                ``DEFAULT_FEEDBACK``.
            promote_after (int): After how many equal corrections a phrase is learned. Defaults to
                ``PROMOTE_AFTER``.
            min_confidence (float): How sure it must be, from 0 to 1, to count. Defaults to ``0.6``.
            clock (Callable[[], float]): Clock function returning the current time. Defaults to ``time.time``.
        """
        self.router = router
        self.retrain = retrain
        self.on_aliases_changed = on_aliases_changed
        self.labels_path = Path(labels_path)
        self.learned_path = Path(learned_path)
        self.feedback_path = Path(feedback_path)
        self.promote_after = max(1, int(promote_after))
        self.min_confidence = float(min_confidence)
        self._clock = clock
        self._lock = threading.RLock()
        self._last: Optional[dict] = None          # last routing record seen, for rephrase detection

    # -- explicit corrections ------------------------------------------------------------------------------------

    def learn(self, query: str, wrong_intent: str, note: str) -> Lesson:
        """Learn from "that was wrong, I meant ..." about the previous *query* routed to *wrong_intent*.

        Args:
            query (str): What you said.
            wrong_intent (str): The intent that was wrong.
            note (str): Note text.

        Returns:
            Lesson: The ``Lesson``.
        """
        from modules.hecate.intent_registry import ALL_INTENTS
        query = " ".join(str(query or "").split())
        if not query:
            return Lesson(False, "I don't have a previous question to correct.")
        phrase = correction_text(note)
        correct, conf = None, 0.0
        bare = phrase.strip().lower().replace(" ", "_")
        if bare in ALL_INTENTS:
            correct, conf = bare, 1.0
        elif phrase and self.router is not None:
            try:
                correct, conf = self.router(phrase)
            except Exception:
                logger.debug("rectifier: routing the correction failed", exc_info=True)
        if correct in _NON_ANSWERS or conf < self.min_confidence:
            return Lesson(False, "Noted as wrong. If you tell me what you wanted (\"I meant log my sleep\"), "
                                 "I'll learn it for next time.")
        if correct == wrong_intent:
            return Lesson(False, f"That still comes out as {correct.replace('_', ' ')} for me, so I've only noted "
                                 "it as wrong. Try describing what you wanted differently.", correct)
        self._append_jsonl(self.labels_path, {"query": query, "intent": correct, "ts": _now(), "source": "correction",
                                              "was": wrong_intent})
        promoted = False
        if self._count_labels(query, correct) >= self.promote_after:
            promoted = self._promote(query, correct)
        self._retrain_async()
        label = correct.replace("_", " ")
        if promoted:
            msg = f"Got it: \"{query}\" means {label}. You've told me twice, so from now on it goes straight there."
        else:
            msg = f"Got it: \"{query}\" should have been {label}. I've learned that, and I'll ask you to repeat it " \
                  f"rather than guess if I'm unsure."
        return Lesson(True, msg, correct, promoted)

    def _count_labels(self, query: str, intent: str) -> int:
        """Count how often a request was already corrected to the same intent.

        Args:
            query (str): The user's query.
            intent (str): Intent name.

        Returns:
            int: The computed labels.
        """
        key = normalise(query)
        n = 0
        for rec in self._read_jsonl(self.labels_path):
            if normalise(rec.get("query", "")) == key and rec.get("intent") == intent:
                n += 1
        return n

    def _promote(self, query: str, intent: str) -> bool:
        """Learn a corrected phrase for good, except when the intent could do harm.

        Args:
            query (str): The user's query.
            intent (str): Intent name.

        Returns:
            bool: True if that was done, otherwise False.
        """
        from core.intent_classifier import risky_for_guessing
        if risky_for_guessing(intent):
            return False
        key = normalise(query)
        if len(key) < 3 or self._user_alias_owner(key) not in (None, intent):
            return False
        with self._lock:
            data = self.learned()
            if data.get(key) == intent:
                return False
            data[key] = intent
            self._write_learned(data)
        self._aliases_changed()
        return True

    @staticmethod
    def _user_alias_owner(key: str) -> Optional[str]:
        """The intent your own config/intent_aliases.yaml already sends *key* to, if any (never overridden).

        Args:
            key (str): The phrase.

        Returns:
            Optional[str]: The intent your own config/intent_aliases.yaml already sends *key* to, if
                any (never overridden). None if ``Exception`` is caught.
        """
        try:
            from core.intent_aliases import IntentAliasResolver
            res = IntentAliasResolver(learned_path=None).resolve_result(key)
            return res["intent"] if res else None
        except Exception:
            return None

    # -- learned shortcuts ---------------------------------------------------------------------------------------

    def learned(self) -> dict[str, str]:
        """{normalised phrase: intent} learned so far.

        Returns:
            dict[str, str]: What was collected, with ``str`` keys.
        """
        if not self.learned_path.exists():
            return {}
        try:
            import yaml
            raw = yaml.safe_load(self.learned_path.read_text(encoding="utf-8")) or {}
        except Exception:
            logger.warning("rectifier: %s is unreadable; ignoring it", self.learned_path)
            return {}
        out: dict[str, str] = {}
        for intent, entries in (raw.items() if isinstance(raw, dict) else []):
            for e in entries if isinstance(entries, list) else [entries]:
                phrase = e.get("phrase") if isinstance(e, dict) else e
                if isinstance(phrase, str) and phrase.strip():
                    out[normalise(phrase)] = str(intent)
        return out

    def _write_learned(self, data: dict[str, str]) -> None:
        """Save the learned phrases by intent, without ever leaving half a file.

        Args:
            data (dict[str, str]): Input data.
        """
        by_intent: dict[str, list] = {}
        for phrase, intent in sorted(data.items()):
            by_intent.setdefault(intent, []).append({"phrase": phrase, "match": "exact"})
        header = ("# Shortcuts Hestia learned from your corrections (core/self_improve.py). Exact matches only,\n"
                  "# loaded after config/intent_aliases.yaml and never overriding it. Safe to edit or delete;\n"
                  "# \"forget the shortcut for <phrase>\" removes one.\n")
        import yaml
        self.learned_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.learned_path.with_suffix(".tmp")
        tmp.write_text(header + yaml.safe_dump(by_intent, sort_keys=True, allow_unicode=True), encoding="utf-8")
        tmp.replace(self.learned_path)

    def forget(self, phrase: str) -> Optional[str]:
        """Remove the learned shortcut for *phrase*. Returns the intent it pointed to, or None.

        Args:
            phrase (str): What you said.

        Returns:
            Optional[str]: The intent it pointed to, or None.
        """
        key = normalise(phrase)
        with self._lock:
            data = self.learned()
            intent = data.pop(key, None)
            if intent is None:
                matches = [k for k in data if key and key in k]
                if len(matches) == 1:
                    intent = data.pop(matches[0])
            if intent is not None:
                self._write_learned(data)
        if intent is not None:
            self._aliases_changed()
        return intent

    def remove_learned(self, keys: list[str]) -> int:
        """Drop these learned phrases (used by the self-check). Returns how many were removed.

        Args:
            keys (list[str]): The phrases.

        Returns:
            int: How many were removed.
        """
        with self._lock:
            data = self.learned()
            n = sum(1 for k in keys if data.pop(k, None) is not None)
            if n:
                self._write_learned(data)
        if n:
            self._aliases_changed()
        return n

    def summary(self) -> dict:
        """Report what was learned, what is doubtful, and the latest corrections.

        Returns:
            dict: A dictionary with ``corrections``, ``shortcuts``, ``doubted`` and ``recent``.
        """
        labels = [r for r in self._read_jsonl(self.labels_path) if r.get("source") == "correction"]
        doubts = [r for r in self._read_jsonl(self.feedback_path) if r.get("implicit")]
        return {"corrections": len(labels), "shortcuts": self.learned(), "doubted": len(doubts),
                "recent": labels[-5:]}

    # -- implicit corrections (rephrasing) -----------------------------------------------------------------------

    def observe(self, record: dict) -> bool:
        """Called with each routing record. Returns True when *record* looks like a rephrase of the previous query
        that landed somewhere else, in which case the previous decision is marked doubtful.

        Args:
            record (dict): Returns True when *record* looks like a rephrase of the previous query that landed
                somewhere else, in which case the previous decision is marked doubtful.

        Returns:
            bool: True for yes, False for no.
        """
        try:
            now = self._clock()
            prev, self._last = self._last, {"query": record.get("query", ""), "intent": record.get("intent"),
                                            "module": record.get("module"), "t": now}
            if not prev or now - prev["t"] > REPHRASE_WINDOW_S:
                return False
            if prev["intent"] in _NON_ANSWERS or record.get("intent") in _NON_ANSWERS:
                return False
            if prev["intent"] == record.get("intent") or record.get("intent") == "report_mistake":
                return False
            if normalise(prev["query"]) == normalise(record.get("query", "")):
                return False
            if _similar(prev["query"], record.get("query", "")) < 0.5:
                return False
            self._append_jsonl(self.feedback_path, {
                "ts": _now(), "implicit": True, "query": prev["query"], "intent": prev["intent"],
                "module": prev["module"], "note": f"rephrased as {record.get('query', '')!r} -> {record.get('intent')}"})
            return True
        except Exception:
            logger.debug("rectifier: observe failed", exc_info=True)
            return False

    # -- helpers -------------------------------------------------------------------------------------------------

    def _retrain_async(self) -> None:
        """Train the classifier again in the background."""
        if self.retrain is None:
            return

        def run():
            """Train again; a failure is logged and changes nothing."""
            try:
                self.retrain()
            except Exception:
                logger.warning("rectifier: retraining after a correction failed", exc_info=True)
        threading.Thread(target=run, daemon=True, name="rectifier-retrain").start()

    def _aliases_changed(self) -> None:
        """Tell the understanding part that the learned phrases changed."""
        if self.on_aliases_changed is not None:
            try:
                self.on_aliases_changed()
            except Exception:
                logger.warning("rectifier: reloading aliases failed", exc_info=True)

    @staticmethod
    def _append_jsonl(path: Path, rec: dict) -> None:
        """Add a record to a file with one JSON record per line.

        Args:
            path (Path): Filesystem path to work on.
            rec (dict): The entry to write.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict]:
        """Read a file with one JSON record per line, and skip damaged lines.

        Args:
            path (Path): Filesystem path to work on.

        Returns:
            list[dict]: A file with one JSON record per line.
        """
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
        return out
