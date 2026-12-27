"""The documentation must keep matching the code: files, commands, flags and the module guide."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

ROOT = Path(__file__).resolve().parent.parent
DOCS = ["README.md", "CONTRIBUTING.md", "docs/OPERATIONS.md", "docs/API_KEYS.md", "docs/DEVICES.md", "docs/README.md", "docs/START_HERE.md", "docs/MODULES.md", "modules/pluto/README.md", "god_function.md"]
# Files you create yourself, or that are git-ignored, so they may be missing from a copy.
_YOURS = {"config/google_credentials.json", "hestia_test_prompts.md", "config/laptop_config.yaml"}


def test_module_guide_is_up_to_date():
    """god_function.md matches the registry and the manifests."""
    from scripts.build_module_guide import GUIDE, render
    assert GUIDE.read_text(encoding="utf-8") == render(), "run python scripts/build_module_guide.py"


@pytest.mark.parametrize("doc", DOCS)
def test_files_named_in_the_docs_exist(doc):
    """Every repository path written with a folder exists.

    Args:
        doc: The document to check.
    """
    text = (ROOT / doc).read_text(encoding="utf-8")
    paths = set(re.findall(r"(?<![\w/.<*])((?:core|modules|scripts|tests|config|docs|contracts|skills)/[\w./\-]+\.(?:py|yaml|json|txt|md))\b", text))
    assert not [p for p in paths if p not in _YOURS and not (ROOT / p).exists()]


@pytest.mark.parametrize("doc", DOCS)
def test_documented_commands_can_start(doc):
    """``python x.py`` and ``python -m x`` only name files that do something when run.

    Args:
        doc: The document to check.
    """
    text = (ROOT / doc).read_text(encoding="utf-8")
    files = set(re.findall(r"python ([\w/]+\.py)", text)) | {
        m.replace(".", "/") + ".py" for m in re.findall(r"python -m ((?:core|modules)\.[\w.]+)", text)}
    files = {"companion/" + f if f == "hestia_companion.py" else f for f in files}      # it runs in its own folder on the other computer
    assert not [f for f in files if "__main__" not in (ROOT / f).read_text(encoding="utf-8")]


def test_documented_flags_exist():
    """Every main.py flag in the README's table is real."""
    import main
    known = set(re.findall(r"add_argument\(\s*\"(--[\w-]+)\"", Path(main.__file__).read_text(encoding="utf-8")))
    rows = "\n".join(line for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines() if line.startswith("| `--"))
    flags = set(re.findall(r"--[\w-]+", rows))
    assert flags and flags <= known


def test_code_reference_is_up_to_date():
    """docs/reference and docs/MODULES.md match the docstrings and manifests."""
    from scripts.build_reference import render, stale
    old = stale(render())
    assert not old, f"run python scripts/build_reference.py ({len(old)} outdated, such as {old[:3]})"


def test_the_reference_covers_the_whole_program():
    """Every Python file with code has a page, and what a page says comes from the docstring."""
    from scripts.build_reference import OUT
    files = [p.relative_to(ROOT) for d in ("core", "modules", "scripts") for p in (ROOT / d).rglob("*.py") if p.name != "__init__.py"]
    assert len(files) > 400 and not [str(f) for f in files if not (OUT / f.with_suffix(".md")).exists()]
    page = (OUT / "core/alexa.md").read_text(encoding="utf-8")
    assert "## check_chain" in page and "- `now` (`datetime`): The present time." in page and "### Gatekeeper.check" in page


@pytest.mark.parametrize("doc", ["README.md", "CONTRIBUTING.md", "docs/README.md", "docs/START_HERE.md", "docs/MODULES.md", "docs/DEVICES.md", "docs/OPERATIONS.md", "docs/reference/README.md"])
def test_links_lead_somewhere(doc):
    """Every link to a file or a heading works.

    Args:
        doc: The document to check.
    """
    def anchors(path):
        """The headings of a document as GitHub names them.

        Args:
            path: The document.

        Returns:
            set: The names.
        """
        text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
        return {re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-") for h in re.findall(r"^#+ (.+)$", text, re.M)}
    here = ROOT / doc
    bad = []
    for target in re.findall(r"\]\(([^)\s]+)\)", re.sub(r"```.*?```", "", here.read_text(encoding="utf-8"), flags=re.S)):
        if re.match(r"[a-z]+:", target):
            continue
        name, _, part = target.partition("#")
        file = (here.parent / name).resolve() if name else here
        if not file.exists() or (part and file.suffix == ".md" and part not in anchors(file)):
            bad.append(target)
    assert not bad


def test_the_first_ability_in_the_guide_works():
    """The example in docs/START_HERE.md runs as printed, and its phrase is recognised."""
    text = (ROOT / "docs/START_HERE.md").read_text(encoding="utf-8")
    code = next(c for c in re.findall(r"```python\n(.*?)```", text, re.S) if "SKILLS.add" in c)
    space: dict = {}
    exec(code, space)                                    # our own documentation
    skill, named = space["SKILLS"].match("How much of the year is over?")
    said, data = skill.run(None, "", named) if hasattr(skill, "run") else space["year_progress"](None, "", named)
    assert said.endswith("is over.") and 0 <= data["share"] < 1


def test_example_requests_of_the_modules_reach_them():
    """What docs/modules.yaml suggests saying is understood without a language model, by the right module."""
    import yaml
    from modules.hecate.intent_registry import INTENT_MODULE_MAP
    from scripts.eval_golden import build_nlu
    nlu = build_nlu(False)
    wrong = []
    for module, about in yaml.safe_load((ROOT / "docs/modules.yaml").read_text(encoding="utf-8")).items():
        for said in about["try"]:
            owner = INTENT_MODULE_MAP.get(nlu.understand(said).get("intent"))
            if owner != ("core" if module in ("hestia", "hecate") else module):
                wrong.append((module, said, owner))
    assert not wrong
