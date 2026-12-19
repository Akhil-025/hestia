# tests/test_new_intent_script.py
"""scripts/new_intent.py edits four files that have to agree; these tests run it on a copy of the real files and then check the
repo's own consistency rules (registry == prompt list, aliases only for registered intents, examples parse)."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import shutil
import sys

import pytest
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_spec = importlib.util.spec_from_file_location("new_intent", os.path.join(ROOT, "scripts", "new_intent.py"))
N = importlib.util.module_from_spec(_spec)
sys.modules["new_intent"] = N
_spec.loader.exec_module(N)

FILES = [N.REGISTRY, N.PROMPT, N.ALIASES, N.SNAPSHOT]
VERSION_FILE = "tests/snapshots/registry_version.txt"


@pytest.fixture
def copy(tmp_path):
    """Provide copy for the tests.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.

    Returns:
        The result of copy.
    """
    for rel in FILES + [VERSION_FILE]:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, rel), dst)
    return tmp_path


def _read(root, rel):
    """Read.

    Args:
        root: Root directory to start from.
        rel: The rel.

    Returns:
        The requested value.
    """
    return N.read(root / rel)


def _run(root, *extra, intent="pluto_demo_thing", module="pluto"):
    """Run.

    Args:
        root: Root directory to start from.
        *extra: Extra positional arguments, passed through.
        intent (str): Intent name. Defaults to ``'pluto_demo_thing'``.
        module (str): The module to work with. Defaults to ``'pluto'``.

    Returns:
        The result of run.
    """
    return N.main(["--root", str(root), "--no-build", "--module", module, "--intent", intent,
                   "--example", "do the demo thing with 500", "--entities", '{"amount": "500"}', "--response", "Doing it.", *extra])


def _consistent(root):
    """The same rules tests/test_registry_contract.py enforces, applied to the copy.

    Args:
        root: Root directory to start from.
    """
    reg = N.registry_entries(_read(root, N.REGISTRY))
    listed = N.prompt_intents(_read(root, N.PROMPT))
    assert set(reg) == listed, (sorted(set(reg) - listed), sorted(listed - set(reg)))
    aliases = N.alias_map(_read(root, N.ALIASES))
    assert set(aliases) <= set(reg)
    seen = {}
    for intent, phrases in aliases.items():
        for p in phrases:
            assert p.lower() not in seen, (p, intent, seen[p.lower()])
            seen[p.lower()] = intent
    for line in _read(root, N.PROMPT).replace("\r\n", "\n").split("\n"):
        if line.startswith('{"intent": "'):
            assert json.loads(line)["intent"] in reg, line
    snap = json.loads(_read(root, N.SNAPSHOT))
    assert set(snap) <= set(reg)


def test_the_real_files_are_consistent_to_begin_with(copy):
    """Check that the real files are consistent to begin with.

    Args:
        copy: The copy.
    """
    _consistent(copy)


def test_adds_the_intent_everywhere_and_stays_consistent(copy):
    """Check that adds the intent everywhere and stays consistent.

    Args:
        copy: The copy.
    """
    assert _run(copy, "--alias", "do the demo thing", "--alias", "demo thing please") == 0
    reg = N.registry_entries(_read(copy, N.REGISTRY))
    assert reg["pluto_demo_thing"] == "pluto"
    assert "pluto_demo_thing" in N.prompt_intents(_read(copy, N.PROMPT))
    assert 'User: do the demo thing with 500' in _read(copy, N.PROMPT)
    assert N.alias_map(_read(copy, N.ALIASES))["pluto_demo_thing"] == ["do the demo thing", "demo thing please"]
    assert json.loads(_read(copy, N.SNAPSHOT))["pluto_demo_thing"] == "pluto"
    _consistent(copy)


def test_registry_entry_lands_beside_its_module_and_is_valid_python(copy):
    """Check that registry entry lands beside its module and is valid python.

    Args:
        copy: The copy.
    """
    _run(copy)
    text = _read(copy, N.REGISTRY).replace("\r\n", "\n")
    ast.parse(text)
    lines = text.split("\n")
    i = next(k for k, l in enumerate(lines) if '"pluto_demo_thing"' in l)
    assert '"pluto"' in lines[i - 1]                      # sits right after the previous pluto entry


def test_example_goes_after_the_same_modules_last_example(copy):
    """Check that example goes after the same modules last example.

    Args:
        copy: The copy.
    """
    _run(copy)
    lines = _read(copy, N.PROMPT).replace("\r\n", "\n").split("\n")
    k = next(i for i, l in enumerate(lines) if l == "User: do the demo thing with 500")
    assert json.loads(lines[k + 1])["intent"] == "pluto_demo_thing"
    assert json.loads(lines[k - 2])["intent"].startswith("pluto_")      # the example before it is a pluto one


def test_line_endings_of_each_file_are_preserved(copy):
    """Check that line endings of each file are preserved.

    Args:
        copy: The copy.
    """
    before = {rel: ((_read(copy, rel).count("\r\n") > 0), _read(copy, rel).count("\n") - _read(copy, rel).count("\r\n")) for rel in FILES}
    _run(copy, "--alias", "demo thing please")
    for rel in FILES:
        text = _read(copy, rel)
        had_crlf, had_lf = before[rel]
        crlf, lf = text.count("\r\n"), text.count("\n") - text.count("\r\n")
        if had_crlf and not had_lf:
            assert lf == 0, f"{rel} gained bare LF lines"
        if not had_crlf:
            assert crlf == 0, f"{rel} gained CRLF lines"


def test_dry_run_writes_nothing(copy, capsys):
    """Check that dry run writes nothing.

    Args:
        copy: The copy.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    before = {rel: _read(copy, rel) for rel in FILES}
    assert _run(copy, "--dry-run") == 0
    assert before == {rel: _read(copy, rel) for rel in FILES} and "Nothing written" in capsys.readouterr().out


def test_prints_the_handler_stub(copy, capsys):
    """Check that it prints the handler stub.

    Args:
        copy: The copy.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    _run(copy)
    out = capsys.readouterr().out
    assert "def demo_thing(self, entities: dict)" in out and "modules/pluto/engine.py" in out


@pytest.mark.parametrize("kw,msg", [
    (dict(intent="pluto_net_worth"), "already registered"),
    (dict(intent="Pluto Bad"), "snake_case"),
    (dict(intent="pluto"), "named pluto_"),
    (dict(module="nonesuch", intent="nonesuch_x"), "unknown module"),
    (dict(intent="artemis_thing"), "named pluto_"),
])
def test_refuses_bad_input_and_changes_nothing(copy, capsys, kw, msg):
    """Check that it refuses bad input and changes nothing.

    Args:
        copy: The copy.
        capsys: Pytest fixture capturing stdout and stderr.
        kw: The kw.
        msg: Message text.
    """
    before = {rel: _read(copy, rel) for rel in FILES}
    assert _run(copy, **kw) == 1
    assert msg in capsys.readouterr().err
    assert before == {rel: _read(copy, rel) for rel in FILES}


def test_refuses_a_duplicate_alias_phrase(copy, capsys):
    """Check that it refuses a duplicate alias phrase.

    Args:
        copy: The copy.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    taken = next(p for i, ps in N.alias_map(_read(copy, N.ALIASES)).items() for p in ps)
    before = {rel: _read(copy, rel) for rel in FILES}
    assert _run(copy, "--alias", taken) == 1 and "already used" in capsys.readouterr().err
    assert before == {rel: _read(copy, rel) for rel in FILES}


def test_refuses_a_duplicate_example(copy, capsys):
    """Check that it refuses a duplicate example.

    Args:
        copy: The copy.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    _run(copy)
    assert _run(copy, intent="pluto_demo_two") == 1 and "example utterance is already" in capsys.readouterr().err


def test_bad_entities_json(copy, capsys):
    """Check behaviour with bad entities json.

    Args:
        copy: The copy.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    assert N.main(["--root", str(copy), "--no-build", "--module", "pluto", "--intent", "pluto_x_y", "--example", "x y z",
                   "--entities", "{not json"]) == 1


def test_a_core_intent_needs_no_prefix(copy):
    """Check that a core intent needs no prefix.

    Args:
        copy: The copy.
    """
    assert N.main(["--root", str(copy), "--no-build", "--module", "core", "--intent", "tell_a_joke_now",
                   "--example", "tell me a joke now"]) == 0
    _consistent(copy)


def test_two_intents_in_a_row(copy):
    """Check that two intents in a row.

    Args:
        copy: The copy.
    """
    assert _run(copy) == 0
    assert N.main(["--root", str(copy), "--no-build", "--module", "pluto", "--intent", "pluto_demo_two",
                   "--example", "second demo utterance"]) == 0
    _consistent(copy)


def _version(root):
    """Return the version.

    Args:
        root: Root directory to start from.

    Returns:
        The version.
    """
    import re
    return re.search(r'REGISTRY_VERSION: str = "(\d+\.\d+\.\d+)"', _read(root, N.REGISTRY)).group(1)


def test_the_registry_version_gets_a_minor_bump(copy):
    """Check that the registry version gets a minor bump.

    Args:
        copy: The copy.
    """
    major, minor, patch = (int(x) for x in _version(copy).split("."))
    _run(copy)
    assert _version(copy) == f"{major}.{minor + 1}.0"
    assert _read(copy, VERSION_FILE).strip() == _version(copy)


def test_dry_run_leaves_the_version_alone(copy):
    """Check that dry run leaves the version alone.

    Args:
        copy: The copy.
    """
    v = _version(copy)
    _run(copy, "--dry-run")
    assert _version(copy) == v


def test_bump_function():
    """Test bump function."""
    text = 'x = 1\nREGISTRY_VERSION: str = "2.9.7"\ny = 2\n'
    new, v = N.bump_registry_version(text)
    assert v == "2.10.0" and 'REGISTRY_VERSION: str = "2.10.0"' in new and new.endswith("y = 2\n")
    with pytest.raises(N.ScaffoldError):
        N.bump_registry_version("nothing here")
