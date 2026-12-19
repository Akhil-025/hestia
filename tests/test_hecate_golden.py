# tests/test_hecate_golden.py
"""
Routing guard: Hecate's decision for every input on the grid in tests/hecate_golden.py must match the digests recorded in
tests/snapshots/hecate_decisions.json. The digests were recorded BEFORE `_decide` was split into one method per tier, so
this is what proves the split changed no decision. After an intended routing change: python tests/hecate_golden.py --update
"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))

import hecate_golden as G  # noqa: E402


@pytest.fixture(scope="module")
def recorded():
    """Provide recorded for the tests.

    Returns:
        The recorded.
    """
    if not os.path.exists(G.SNAPSHOT):
        pytest.skip("no recorded decisions yet: run python tests/hecate_golden.py --update on a known-good checkout")
    with open(G.SNAPSHOT, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def current():
    """Provide current for the tests.

    Returns:
        The current.
    """
    return G.compute_digests()


def test_the_grid_is_big_enough(recorded):
    """Check that the grid is big enough.

    Args:
        recorded: The recorded.
    """
    assert len(recorded) >= 300


def test_every_recorded_decision_is_unchanged(recorded, current):
    """Check that every recorded decision is unchanged.

    Args:
        recorded: The recorded.
        current: The current.
    """
    changed = sorted(k for k in recorded if k in current and current[k] != recorded[k])
    assert not changed, (f"{len(changed)} routing digests changed (mode|intent): {changed[:20]}. If this routing change is "
                         "intended, run: python tests/hecate_golden.py --update")


def test_no_recorded_case_disappeared(recorded, current):
    """Check behaviour with no recorded case disappeared.

    Args:
        recorded: The recorded.
        current: The current.
    """
    gone = sorted(set(recorded) - set(current))
    assert not gone, f"cases no longer on the grid (an intent was removed?): {gone[:20]}"


def test_new_intents_are_reported_not_failed(recorded, current):
    """Check that new intents are reported not failed.

    Args:
        recorded: The recorded.
        current: The current.
    """
    new = sorted(set(current) - set(recorded))
    if new:
        pytest.skip(f"{len(new)} new cases not yet recorded: run python tests/hecate_golden.py --update")


def test_the_digest_is_deterministic():
    """Check that the digest is deterministic."""
    from modules.hecate.engine import HecateEngine
    e = HecateEngine()
    assert G._digest_for(e, "pluto_net_worth") == G._digest_for(e, "pluto_net_worth")


def test_decisions_are_not_trivially_identical():
    """A grid that always produced the same decision would prove nothing."""
    from modules.hecate.engine import HecateEngine
    e = HecateEngine()
    reasons = {e.decide(q, {"intent": i, "confidence": c}, G.ALL_MODULES)["reason"]
               for q in G.QUERIES for i in ("chat", "pluto_net_worth", "unknown_thing") for c in (0.1, 0.9)}
    assert len(reasons) >= 5
