# tests/test_intent_snapshot.py
"""
Feature guard: every intent that was routable when the snapshot was last recorded must still be routable, to the same
module. Adding intents is always fine (run ``python scripts/update_intent_snapshot.py``); removing or moving one fails here
and has to be a deliberate act (``--allow-removal``). This is what lets big refactors happen without losing features.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

from modules.hecate.intent_registry import INTENT_MODULE_MAP, MODULE_PREFIXES

SNAP = json.load(open(os.path.join(os.path.dirname(__file__), "snapshots", "intent_snapshot.json"), encoding="utf-8"))
_spec = importlib.util.spec_from_file_location("update_intent_snapshot", os.path.join(ROOT, "scripts", "update_intent_snapshot.py"))
U = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(U)


def test_the_snapshot_is_not_empty_and_covers_every_module():
    """Check that the snapshot is not empty and covers every module."""
    assert len(SNAP) >= 300
    assert {m for m in SNAP.values()} >= {"pluto", "core", "mnemosyne", "hermes", "chronos"}


def test_no_snapshot_intent_was_removed():
    """Check behaviour with no snapshot intent was removed."""
    gone = sorted(i for i in SNAP if i not in INTENT_MODULE_MAP)
    assert not gone, f"intents removed from the registry (use scripts/update_intent_snapshot.py --allow-removal if deliberate): {gone}"


def test_no_snapshot_intent_moved_to_another_module():
    """Check behaviour with no snapshot intent moved to another module."""
    moved = {i: (SNAP[i], INTENT_MODULE_MAP[i]) for i in SNAP if i in INTENT_MODULE_MAP and INTENT_MODULE_MAP[i] != SNAP[i]}
    assert not moved, f"intents now routed to a different module: {moved}"


def test_new_intents_are_allowed_but_reported():
    """Check that new intents are allowed but reported."""
    new = sorted(set(INTENT_MODULE_MAP) - set(SNAP))
    # not a failure: just keeps the snapshot honest in the test log
    if new:
        pytest.skip(f"{len(new)} intents not yet in the snapshot: run scripts/update_intent_snapshot.py")


def test_every_snapshot_module_is_a_known_module():
    """Check that every snapshot module is a known module."""
    known = {p.rstrip("_") for p in MODULE_PREFIXES} | set(INTENT_MODULE_MAP.values())
    assert set(SNAP.values()) <= known


def test_the_update_script_refuses_silent_removal(tmp_path):
    """Check that the update script refuses silent removal.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    snap = tmp_path / "s.json"
    snap.write_text(json.dumps({"pluto_gone_intent": "pluto", **{k: v for k, v in list(INTENT_MODULE_MAP.items())[:3]}}), encoding="utf-8")
    assert U.main(["--snapshot", str(snap)]) == 1                        # removal needs --allow-removal
    assert "pluto_gone_intent" in json.loads(snap.read_text(encoding="utf-8"))           # and nothing was written
    assert U.main(["--snapshot", str(snap), "--allow-removal"]) == 0
    assert "pluto_gone_intent" not in json.loads(snap.read_text(encoding="utf-8"))
    assert U.main(["--snapshot", str(snap), "--check"]) == 0


def test_the_update_script_only_adds_by_default(tmp_path):
    """Check that the update script only adds by default.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    snap = tmp_path / "s.json"
    first = dict(list(INTENT_MODULE_MAP.items())[:10])
    snap.write_text(json.dumps(first), encoding="utf-8")
    assert U.main(["--snapshot", str(snap)]) == 0
    assert set(json.loads(snap.read_text(encoding="utf-8"))) == set(INTENT_MODULE_MAP)


def test_diff_reports_moves():
    """Check that diff reports moves."""
    d = U.diff({"a": "x", "b": "y"}, {"a": "z", "c": "y"})
    assert d == {"added": ["c"], "removed": ["b"], "moved": ["a"]}


PLUTO = sorted(i[len("pluto_"):] for i, m in SNAP.items() if m == "pluto" and i.startswith("pluto_"))


@pytest.fixture(scope="module")
def pluto_engine(tmp_path_factory):
    """Provide pluto engine for the tests.

    Args:
        tmp_path_factory: Pytest fixture that creates temporary directories.

    Yields:
        The prepared pluto engine.
    """
    from test_pluto_planning import make_engine
    e, pfm, _ = make_engine(tmp_path_factory.mktemp("snap"))
    yield e
    pfm.db.close()


@pytest.mark.parametrize("name", PLUTO)
def test_the_pluto_engine_still_handles_every_snapshotted_pluto_intent(pluto_engine, name):
    """Check that the pluto engine still handles every snapshotted pluto intent.

    Args:
        pluto_engine: The pluto engine.
        name: Name to use.
    """
    assert pluto_engine.can_handle(name), f"PlutoEngine no longer handles pluto_{name}"


# ---------------------------------------------------------------------------
# CONTRIBUTING.md: "Bump REGISTRY_VERSION in the same commit that edits INTENT_MODULE_MAP"
# ---------------------------------------------------------------------------

def test_the_registry_version_was_bumped_when_the_intents_changed():
    """Check that the registry version was bumped when the intents changed."""
    from modules.hecate.intent_registry import REGISTRY_VERSION
    recorded = open(os.path.join(os.path.dirname(__file__), "snapshots", "registry_version.txt"), encoding="utf-8").read().strip()
    d = U.diff(SNAP, dict(INTENT_MODULE_MAP))
    if d["added"] or d["removed"] or d["moved"]:
        assert REGISTRY_VERSION != recorded, (
            f"intents changed ({len(d['added'])} added, {len(d['removed'])} removed, {len(d['moved'])} moved) but REGISTRY_VERSION is "
            f"still {recorded}. Bump it (MINOR for additions, MAJOR for removals/moves) and run scripts/update_intent_snapshot.py. "
            f"scripts/new_intent.py does both for you.")


def test_the_recorded_version_is_well_formed_and_not_ahead_of_the_registry():
    """Check that the recorded version is well formed and not ahead of the registry."""
    import re
    from modules.hecate.intent_registry import REGISTRY_VERSION
    recorded = open(os.path.join(os.path.dirname(__file__), "snapshots", "registry_version.txt"), encoding="utf-8").read().strip()
    assert re.fullmatch(r"\d+\.\d+\.\d+", recorded)
    key = lambda v: tuple(int(x) for x in v.split("."))
    assert key(REGISTRY_VERSION) >= key(recorded)


def test_the_update_script_writes_the_version_only_for_the_real_snapshot(tmp_path):
    """Check that the update script writes the version only for the real snapshot.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    before = open(U.VERSION_FILE, encoding="utf-8").read()
    snap = tmp_path / "s.json"
    snap.write_text("{}", encoding="utf-8")
    U.main(["--snapshot", str(snap)])
    assert open(U.VERSION_FILE, encoding="utf-8").read() == before
