"""Boundary tests: modules stay inside their own domain (core/boundaries.py, config/boundary_baseline.yaml)."""
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import boundaries as b  # noqa: E402
from core import manifest as mf  # noqa: E402


def _fmt(d):
    """Format a violations dict for an assertion message.

    Args:
        d: Violations per check.

    Returns:
        str: One line per violation.
    """
    return "\n".join(f"  [{k}] {v}" for k, vs in d.items() for v in vs)


@pytest.fixture(scope="module")
def current():
    """Provide current for the tests.

    Returns:
        dict: Violations per check for the real project.
    """
    return b.run_all()


def test_manifests_are_up_to_date():
    """Generated manifest fields and config/ownership.yaml match the code."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import scripts.build_manifests
    assert scripts.build_manifests.main(["--check"]) == 0, "run: python scripts/build_manifests.py"


def test_every_module_has_a_manifest():
    """Every module listed in core/manifest.py has a manifest with a domain and owned nouns."""
    manifests = mf.load_all()
    assert set(manifests) == set(mf.MODULE_DIRS)
    for m, man in manifests.items():
        assert man.domain and man.owns_nouns, m


def test_no_new_boundary_violations(current):
    """Nothing overlaps beyond the known, scheduled overlaps in the baseline.

    Args:
        current: Violations found in the project now, per check.
    """
    new, _ = b.compare(current, b.load_baseline())
    assert not new, "New boundary violations (fix them; do not add them to the baseline):\n" + _fmt(new)


def test_baseline_only_shrinks(current):
    """Every baseline entry still exists; fixed ones must be deleted from the baseline.

    Args:
        current: Violations found in the project now, per check.
    """
    _, fixed = b.compare(current, b.load_baseline())
    assert not fixed, "Fixed, so delete from config/boundary_baseline.yaml:\n" + _fmt(fixed)


def test_intent_ownership_is_clean(current):
    """Every registered intent has exactly one owner (no baseline allowed for this check).

    Args:
        current: Violations found in the project now, per check.
    """
    assert not current["intent_ownership"]


def test_event_contracts_are_clean(current):
    """Every published event has a contract and its owner publishes it.

    Args:
        current: Violations found in the project now, per check.
    """
    assert not current["event_contracts"]


# ---- the checks catch planted overlaps --------------------------------------------------------


def _tree(tmp_path, files):
    """Write *files* under *tmp_path* and return it.

    Args:
        tmp_path: pytest fixture giving a temporary directory.
        files: Relative path to file text.

    Returns:
        Path: The root of the planted tree.
    """
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return tmp_path


def _man(module, **kw):
    """Build a manifest in memory.

    Args:
        module: Module name.
        **kw: Manifest fields.

    Returns:
        mf.Manifest: The manifest.
    """
    return mf.Manifest(module=module, path=Path(f"/x/{module}.yaml"), **kw)


def test_import_check_catches_a_cross_module_import(tmp_path):
    """A planted ``from modules.pluto import ...`` inside Athena is reported.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    root = _tree(tmp_path, {"modules/athena/bad.py": "from modules.pluto.db import PlutoDB\n"})
    assert "athena imports pluto in modules/athena/bad.py" in b.import_violations(root)


def test_import_check_catches_a_held_module(tmp_path):
    """A module taking another module in its constructor is reported.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    root = _tree(tmp_path, {"modules/apollo/engine.py":
                            "class A:\n    def __init__(self, pluto=None):\n        self._p = pluto\n"})
    assert "apollo holds pluto in modules/apollo/engine.py" in b.import_violations(root)


def test_import_check_ignores_an_unused_module_parameter(tmp_path):
    """A parameter kept only so older callers still work, and never stored, is not reported.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    root = _tree(tmp_path, {"modules/apollo/engine.py":
                            "class A:\n    def __init__(self, pluto=None):\n        self.x = 1\n"})
    assert not b.import_violations(root)


def test_legacy_table_must_name_another_module():
    """A legacy table may stay in its old module's file, but must name its new owner."""
    mans = {"mnemosyne": _man("mnemosyne", owns_nouns=["fact"], tables={"facts": "fact"}),
            "chronos": _man("chronos", owns_nouns=["reminder"], tables={"reminders": "reminder"})}
    mans["mnemosyne"].legacy_tables = {"reminders": "chronos"}
    assert not b.noun_violations(mans)
    mans["mnemosyne"].legacy_tables = {"reminders": "nobody"}
    assert any("legacy for nobody" in v for v in b.noun_violations(mans))


def test_single_writer_check_catches_a_foreign_write(tmp_path):
    """A module writing another module's table is reported.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    root = _tree(tmp_path, {"modules/pluto/x.py": 'SQL = "INSERT INTO facts (text) VALUES (?)"\n'})
    mans = {"pluto": _man("pluto", tables={"expenses": "expense"}),
            "mnemosyne": _man("mnemosyne", tables={"facts": "fact"})}
    assert "pluto writes facts in modules/pluto/x.py" in b.single_writer_violations(mans, root)


def test_noun_check_catches_a_doubly_owned_noun():
    """Two modules claiming the same noun, and a table holding another module's noun, are reported."""
    mans = {"pluto": _man("pluto", owns_nouns=["goal"], tables={"goals": "goal"}),
            "artemis": _man("artemis", owns_nouns=["goal"]),
            "apollo": _man("apollo", owns_nouns=["workout"], tables={"x": "unassigned"})}
    v = b.noun_violations(mans)
    assert "noun goal is claimed by both artemis and pluto" in v
    assert "pluto.goals holds goal, which artemis owns" in v
    assert "apollo.x has no noun" in v


def test_intent_ownership_check_catches_a_missing_manifest_entry():
    """A manifest that drops one of its intents is reported."""
    mans = mf.load_all()
    mans["chronos"].intents = [i for i in mans["chronos"].intents if i != "set_reminder"]
    assert any("set_reminder" in v for v in b.intent_ownership_violations(mans))


def test_near_duplicate_check_catches_shared_phrasings(tmp_path):
    """Two modules' intents trained on the same phrasings are reported.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    ex = [{"utterance": "remember my dentist appointment friday", "intent": "set_reminder"},
          {"utterance": "remember my dentist appointment friday", "intent": "take_note"}]
    root = _tree(tmp_path, {"config/nlu_examples.yaml": yaml.safe_dump({"examples": ex})})
    assert "set_reminder ~ take_note" in b.near_duplicate_intents(root)


def test_event_check_catches_an_uncontracted_publish(tmp_path):
    """Publishing a type with no contract is reported.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    mans = {"pluto": _man("pluto", publishes=["money.vanished"])}
    assert "pluto publishes money.vanished without a contract" in b.event_contract_violations(mans, tmp_path)


def test_event_check_catches_a_foreign_publisher():
    """Publishing a type another module owns is reported."""
    mans = {"pluto": _man("pluto", publishes=["habit.completed"])}
    assert "pluto publishes habit.completed, which is owned by artemis" in b.event_contract_violations(mans)


def test_alias_check_catches_a_dangling_alias(tmp_path):
    """Aliases and renames that no longer resolve are reported.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    root = _tree(tmp_path, {"config/intent_aliases.yaml": "no_such_intent:\n  - hello\n",
                            "config/intent_renames.yaml": "old_name: also_missing\n"})
    v = b.alias_violations(root)
    assert "alias key no_such_intent is not a registered intent" in v
    assert "renamed intent old_name points at also_missing, which is not registered" in v


def test_compare_reports_new_and_fixed():
    """New violations and fixed baseline entries are told apart."""
    new, fixed = b.compare({"imports": {"a", "b"}}, {"imports": {"b", "c"}})
    assert new == {"imports": ["a"]} and fixed == {"imports": ["c"]}
