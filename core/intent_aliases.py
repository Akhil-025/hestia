"""
core/intent_aliases.py

Config-driven phrase aliases for intent classification.

The problem
-----------
Some phrasings are unambiguous to a human and reliably mis-handled by a
small local model — "log my sleep" and "I slept for seven hours" are the
same request, but only one of them looks like the few-shot examples in
``config/nlu_prompt.txt``. The previous answer to this was to keep adding
phrasings to a 41 KB prompt file, which makes every classification call
longer and slower without ever converging.

This module instead resolves known phrasings *before* the LLM is called:
a match short-circuits classification entirely (no Ollama round-trip, no
retry loop), and a miss costs one dict lookup plus a few prefix checks.

Contract
--------
- Aliases live in ``config/intent_aliases.yaml`` — data, not code, so a
  new phrasing is a config edit rather than a prompt-engineering session.
- Every alias target is validated against ``intent_registry.ALL_INTENTS``
  at load time. An alias pointing at a non-existent intent is dropped with
  a warning rather than silently producing an intent Hecate can't route
  and the NLU schema would reject. The registry stays the source of truth.
- Aliases never *override* a confident LLM classification, because they
  run first and only fire on a match; anything unmatched follows the
  normal path unchanged.
- Entity extraction is NOT attempted here. An alias supplies the intent
  only; entities come from the normal pipeline or from the module's own
  parsing of ``raw_query`` (which is how Apollo/Pluto already read
  amounts and durations). Returning a confident intent with empty
  entities is exactly what the existing ``_FAST_INTENTS`` regexes in
  core/nlu.py already do.

Matching rules (in priority order, first match wins):
  1. ``exact``    — the whole normalised query equals the phrase.
  2. ``prefix``   — the query starts with the phrase (so "log my sleep for
                    7 hours" matches the "log my sleep" alias).
  3. ``contains`` — the phrase appears as a whole-word substring. Lowest
                    priority and opt-in per alias, since it's the rule most
                    likely to fire on something it shouldn't.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Optional

from modules.hecate.intent_registry import ALL_INTENTS

logger = logging.getLogger(__name__)

_DEFAULT_PATH = Path("config/intent_aliases.yaml")
# Shortcuts learned from corrections (core/self_improve.py): exact matches, loaded after the file above and never
# overriding it.
_LEARNED_PATH = Path("data/learned_aliases.yaml")

# Confidence reported for an alias hit. Deliberately below the 0.98 the
# hardcoded _FAST_INTENTS regexes use (those match a whole utterance
# shape, e.g. "what time is it"), and at/above Hecate's 0.85 high-
# confidence threshold so a Tier-1 registry route is taken as normal.
_ALIAS_CONFIDENCE = 0.92

# Words a user is likely to mistype at the start of a command. Only the first
# token is repaired, and only against this short list, so ordinary words are
# never "corrected" into a trigger.
_TRIGGER_WORDS = ("remember", "remind", "reminder", "forget")
_TYPO_FIXES = {"remeber": "remember", "rember": "remember", "remmber": "remember",
               "rememeber": "remember", "remembr": "remember", "remebmer": "remember",
               "remaind": "remind", "reminde": "remind", "forgt": "forget", "forgat": "forget"}

# Evidence that "remember to X" names a time, i.e. really is a reminder.
_TIME_RE = re.compile(
    r"\b(in \d+|in an? (hour|minute|day|week)|at \d|\d+ ?(am|pm|min|mins|minutes|hours?|days?)|"
    r"tomorrow|tonight|today|next (week|month|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"on (monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)|every|daily|weekly|"
    r"this (morning|afternoon|evening)|noon|midnight|later|when i (get|reach|leave|arrive))\b")
_NOTE_LEAD_RE = re.compile(r"^(?:remember|don t forget|dont forget)\s+to\s+", re.I)

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]")


def fix_trigger_typo(q: str) -> str:
    """Repair a mistyped leading trigger word ("remeber that ..." -> "remember that ...").

    *q* must already be normalised. Anything that is not within a couple of
    edits of a known trigger word is returned unchanged.

    Args:
        q (str): *q* must already be normalised.

    Returns:
        str: The text.
    """
    head, _, rest = q.partition(" ")
    if not head or head in _TRIGGER_WORDS:
        return q
    fixed = _TYPO_FIXES.get(head)
    if fixed is None and len(head) >= 5:
        import difflib
        close = difflib.get_close_matches(head, _TRIGGER_WORDS, n=1, cutoff=0.82)
        fixed = close[0] if close else None
    return f"{fixed} {rest}".strip() if fixed else q


def normalise(text: str) -> str:
    """Lower-case, strip punctuation, and collapse whitespace.

    Args:
        text (str): The text to work on.

    Returns:
        str: The cleaned value.
    """
    if not text:
        return ""
    lowered = _PUNCT_RE.sub(" ", text.lower())
    return _WS_RE.sub(" ", lowered).strip()


class IntentAliasResolver:
    """
    Loads alias definitions once and resolves queries against them.

    Constructed with no arguments in the normal case; tests pass
    ``aliases=`` directly to avoid touching the filesystem.
    """

    def __init__(
        self,
        path: str | Path | None = _DEFAULT_PATH,
        aliases: Optional[dict[str, Any]] = None,
        valid_intents: Optional[frozenset[str]] = None,
        learned_path: str | Path | None = "default",
    ) -> None:
        """Initialise the ``IntentAliasResolver``.

        Args:
            path (str | Path | None): Filesystem path to work on. Defaults to ``_DEFAULT_PATH``.
            aliases (Optional[dict[str, Any]]): Fixed phrases and the intent of each. Optional.
            valid_intents (Optional[frozenset[str]]): The intents that exist. Optional.
            learned_path (str | Path | None): The file with the phrases that were learned. Defaults
                to ``'default'``.
        """
        self._valid = valid_intents if valid_intents is not None else ALL_INTENTS
        self._exact: dict[str, str] = {}
        self._prefix: list[tuple[str, str]] = []
        self._contains: list[tuple[str, str]] = []
        self.dropped: list[str] = []

        raw = aliases if aliases is not None else self._load(path)
        self._compile(raw or {})
        self.learned_count = 0
        if learned_path == "default":
            learned_path = _LEARNED_PATH
        if aliases is None and learned_path is not None:
            self._add_learned(self._load(learned_path))

    # -- loading --------------------------------------------------------

    @staticmethod
    def _load(path: str | Path | None) -> dict[str, Any]:
        """Read the phrases from the file; nothing when there is none.

        Args:
            path (str | Path | None): Filesystem path to work on.

        Returns:
            dict[str, Any]: What was read.
        """
        if path is None:
            return {}
        p = Path(path)
        if not p.exists():
            logger.debug("No intent alias file at %s; alias layer disabled.", p)
            return {}
        try:
            import yaml

            with p.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh)
        except Exception as exc:
            logger.warning("Could not read intent aliases from %s: %s", p, exc)
            return {}
        if not isinstance(data, dict):
            logger.warning("%s must be a YAML mapping of intent -> phrases.", p)
            return {}
        return data

    def _add_learned(self, raw: dict[str, Any]) -> None:
        """Learned shortcuts: exact phrases only, skipped when your own aliases already decide the phrase, when the
        intent isn't registered, or when it deletes data or acts outside Hestia.

        Args:
            raw (dict[str, Any]): The phrases from the file.
        """
        try:
            from core.intent_classifier import risky_for_guessing
        except Exception:
            def risky_for_guessing(_i):
                """Treat every intent as risky when the registry can't be read, so that none is
                guessed.

                Args:
                    _i: The intent; not used.

                Returns:
                    The value of ``True``.
                """
                return True
        for intent, entries in (raw or {}).items():
            if intent not in self._valid or risky_for_guessing(intent):
                continue
            for entry in entries if isinstance(entries, list) else [entries]:
                phrase = entry.get("phrase") if isinstance(entry, dict) else entry
                norm = normalise(str(phrase or ""))
                if not norm or self.resolve_result(norm) is not None:
                    continue
                self._exact[norm] = intent
                self.learned_count += 1

    def _compile(self, raw: dict[str, Any]) -> None:
        """Accepts either shape per intent:

            apollo_track_sleep:
              - "log my sleep"              # defaults to prefix matching
              - phrase: "i slept for"
                match: prefix
              - phrase: "hours of sleep"
                match: contains

        Args:
            raw (dict[str, Any]): The phrases from the file.
        """
        for intent, entries in raw.items():
            if not isinstance(intent, str):
                continue
            if intent not in self._valid:
                # Registry is the source of truth — see module docstring.
                self.dropped.append(intent)
                logger.warning(
                    "intent_aliases: %r is not a registered intent "
                    "(modules/hecate/intent_registry.py); its %d alias(es) "
                    "were ignored.",
                    intent,
                    len(entries) if isinstance(entries, list) else 1,
                )
                continue
            if not isinstance(entries, list):
                entries = [entries]

            for entry in entries:
                if isinstance(entry, str):
                    phrase, mode = entry, "prefix"
                elif isinstance(entry, dict):
                    phrase = entry.get("phrase", "")
                    mode = str(entry.get("match", "prefix")).lower()
                else:
                    continue

                norm = normalise(str(phrase))
                if not norm:
                    continue
                if mode == "exact":
                    self._exact[norm] = intent
                elif mode == "contains":
                    self._contains.append((norm, intent))
                else:
                    self._prefix.append((norm, intent))

        # Longest phrase first, so "log my sleep quality" wins over
        # "log my sleep" when both are defined.
        self._prefix.sort(key=lambda pair: len(pair[0]), reverse=True)
        self._contains.sort(key=lambda pair: len(pair[0]), reverse=True)

    # -- resolution -----------------------------------------------------

    @property
    def count(self) -> int:
        """Total number of loaded alias phrases.

        Returns:
            int: Total number of loaded alias phrases.
        """
        return len(self._exact) + len(self._prefix) + len(self._contains)

    def phrases(self) -> list[tuple[str, str]]:
        """All (phrase, intent) pairs, e.g. to seed example retrieval.

        Returns:
            list[tuple[str, str]]: All (phrase, intent) pairs, e.g. to seed example retrieval.
        """
        out = [(p, i) for p, i in self._exact.items()]
        out += list(self._prefix) + list(self._contains)
        return out

    def resolve(self, text: str) -> Optional[str]:
        """Return the aliased intent for *text*, or None if no alias matches.

        Args:
            text (str): The request.

        Returns:
            Optional[str]: The aliased intent for *text*, or None if no alias matches.
        """
        q = fix_trigger_typo(normalise(text))
        if not q:
            return None

        hit = self._exact.get(q)
        if hit:
            return hit

        for phrase, intent in self._prefix:
            if q == phrase or q.startswith(phrase + " "):
                return intent

        for phrase, intent in self._contains:
            if re.search(r"\b" + re.escape(phrase) + r"\b", q):
                return intent

        return None

    def resolve_result(self, text: str) -> Optional[dict[str, Any]]:
        """Return a full NLU-shaped result for an alias hit, or None.

        Matches the dict shape ``HestiaNLU.understand`` returns so callers
        can use it interchangeably.

        Args:
            text (str): The text to work on.

        Returns:
            Optional[dict[str, Any]]: Response dict with the reply text under ``response``.
        """
        intent = self.resolve(text)
        if intent is None:
            return None
        entities: dict[str, Any] = {}
        # "remember to pick up dry cleaning" has no time, so it is not a
        # reminder: keep it as a note instead of failing on time parsing.
        q = fix_trigger_typo(normalise(text))
        if intent == "set_reminder" and _NOTE_LEAD_RE.match(q) and not _TIME_RE.search(q):
            if "take_note" in self._valid:
                intent = "take_note"
                entities = {"content": _NOTE_LEAD_RE.sub("", q).strip()}
        return {
            "intent": intent,
            "entities": entities,
            "response": "",
            "confidence": _ALIAS_CONFIDENCE,
            "source": "alias",
        }
