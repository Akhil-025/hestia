"""
tests/hecate_golden.py

A large, deterministic grid of routing inputs for Hecate and a digest of what ``HecateEngine.decide`` decides for each.
tests/test_hecate_golden.py compares the digests with tests/snapshots/hecate_decisions.json, so a refactor of the routing
code (or an accidental change to a tier) that alters ANY decision on this grid is caught, with the intent named.

Regenerate deliberately, after an intended routing change:  python tests/hecate_golden.py --update
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from types import SimpleNamespace

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from modules.hecate.engine import HecateEngine
from modules.hecate.intent_registry import INTENT_MODULE_MAP

SNAPSHOT = os.path.join(os.path.dirname(__file__), "snapshots", "hecate_decisions.json")

ALL_MODULES = sorted({*INTENT_MODULE_MAP.values(), "core"})
QUERIES = [
    "",
    "hello there",
    "what did we talk about yesterday",
    "search my documents for the budget",
    "ingest my documents",
    "do you remember my favourite colour",
    "find photos of the beach",
    "ingest media",
    "compare my notes and documents",
    "how is my habit streak going",
    "show my spending this month",
]
CONFIDENCES = [0.1, 0.45, 0.6, 0.9, None, "high"]
EXTRA_INTENTS = ["chat", "", "unknown_thing", "pluto_made_up", "artemis_made_up", "hermes_made_up", "conference",
                 "PLATFORM_ACTION", "Pluto_Net_Worth", "  chat  "]


class _Classifier:
    """A deterministic stand-in for the trained classifier."""

    enabled = True

    def __init__(self, mode):
        """Initialise the instance.

        Args:
            mode: Mode to run in.
        """
        self.mode = mode
        self._pluto = sorted(i for i, m in INTENT_MODULE_MAP.items() if m == "pluto")[0]
        self._other = sorted(i for i, m in INTENT_MODULE_MAP.items() if m == "chronos")[0]

    def classify(self, query):
        """Classify the ``_Classifier``.

        Args:
            query: The user's query.

        Returns:
            The result of classify.
        """
        q = query.lower()
        if "spending" in q:
            return SimpleNamespace(intent=self._pluto, probability=0.95)
        if "yesterday" in q:
            return SimpleNamespace(intent=self._other, probability=0.5)
        if "hello" in q:
            return SimpleNamespace(intent="chat", probability=0.99)
        return None


def _nlu_variants(intent, conf):
    """Nlu variants.

    Args:
        intent: Intent name.
        conf: The conf.

    Yields:
        Each item in turn.
    """
    base = {"intent": intent, "confidence": conf}
    yield base
    if intent in ("PLATFORM_ACTION", "conference", "chat"):
        yield {**base, "entities": {"action": "LOG_EXPENSE", "modules": ["pluto", "mnemosyne"]}}
        yield {**base, "entities": {"action": "   "}}
    if conf is None:
        yield {"intent": intent}


def _digest_for(engine, intent) -> str:
    """Digest for.

    Args:
        engine: The engine under test or in use.
        intent: Intent name.

    Returns:
        str: The result of digest for.
    """
    h = hashlib.sha256()
    for module_set in ([ALL_MODULES, [m for m in ALL_MODULES if m != INTENT_MODULE_MAP.get(intent)], ["core"]]):
        for q in QUERIES:
            for conf in CONFIDENCES:
                for nlu in _nlu_variants(intent, conf):
                    d = engine.decide(q, nlu, list(module_set))
                    h.update(json.dumps([q, nlu, module_set == ALL_MODULES, d], sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def compute_digests() -> dict[str, str]:
    """Compute digests.

    Returns:
        dict[str, str]: The computed digests.
    """
    plain = HecateEngine()
    primary, assist = HecateEngine(_Classifier("primary")), HecateEngine(_Classifier("assist"))
    out: dict[str, str] = {}
    intents = sorted(INTENT_MODULE_MAP) + EXTRA_INTENTS
    for intent in intents:
        out[f"plain|{intent}"] = _digest_for(plain, intent)
    # classifier modes are costly, so exercise them on the edge cases plus a spread of real intents
    sample = EXTRA_INTENTS + ["pluto_net_worth", "pluto_log_expense", "create_event", "get_history", "recall", "search"] \
        + sorted(INTENT_MODULE_MAP)[::25]
    for name, eng in (("primary", primary), ("assist", assist)):
        for intent in sample:
            out[f"{name}|{intent}"] = _digest_for(eng, intent)
    return dict(sorted(out.items()))


if __name__ == "__main__":
    if "--update" in sys.argv:
        d = compute_digests()
        os.makedirs(os.path.dirname(SNAPSHOT), exist_ok=True)
        json.dump(d, open(SNAPSHOT, "w", encoding="utf-8"), indent=0)
        print(f"wrote {len(d)} digests to {SNAPSHOT}")
    else:
        print(json.dumps(compute_digests(), indent=0))
