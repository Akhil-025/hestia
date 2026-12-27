#!/usr/bin/env python3
"""
scripts/new_skill.py

Writes a new plugin for Hestia: one file in ``skills/`` that is picked up at the next start, and a test for it.

    python scripts/new_skill.py coin_flip --say "toss a coin" --about "Tosses a coin"
    python scripts/new_skill.py --check               look at every plugin in skills/ without starting Hestia
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FILE = '''"""{about}"""
from __future__ import annotations

from typing import Any

from core.skills import Skills

# api: version of the plugin kit. risk: READ looks something up, WRITE changes something here, EXTERNAL sends something out,
# DESTRUCTIVE deletes something. The safety rules and the emergency stop go by it, so be honest.
PLUGIN = {{"api": 1, "name": "{name}", "version": "1.0", "about": "{about}", "risk": {{"{name}_run": "READ"}}}}
SKILLS = Skills("{name}")


@SKILLS.add("{name}_run", r"{rx}")
def run(me: Any, text: str, m: dict) -> str:
    """{about}.

    Args:
        me (Any): The plugin; ``me.memory`` is Hestia's memory.
        text (str): The request as it was typed.
        m (dict): The named parts of the phrase, such as ``(?P<city>.+)``.

    Returns:
        str: What Hestia says. Raise ValueError("...") for a polite refusal, or return core.skills.confirm(...) to ask first.
    """
    return "It works."
'''
TEST = '''"""Tests for the plugin {name}."""
from core.module_loader import discover_skills


def test_it_answers(monkeypatch):
    """The sentence leads to the plugin and it answers."""
    from core import skills
    monkeypatch.setattr(skills, "PLUGINS", [])
    me = next(p for p in discover_skills("skills") if p.name == "{name}")
    assert skills.classify("{say}") == "{name}_run"
    assert me.handle("{name}_run", {{"raw_query": "{say}"}}, {{}})["response"]
'''


def main(argv: "list[str] | None" = None) -> int:
    """The command line.

    Args:
        argv (list[str] | None): Arguments. Optional.

    Returns:
        int: The exit status.
    """
    ap = argparse.ArgumentParser(description="Writes a new plugin for Hestia.")
    ap.add_argument("name", nargs="?", help="lower case, such as coin_flip")
    ap.add_argument("--say", default="", help="a sentence that starts it")
    ap.add_argument("--about", default="", help="what it does, in a few words")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    folder = Path(a.root) / "skills"
    if a.check:
        from core.module_loader import _load_skill_class, check_plugin
        bad = 0
        for f in sorted(folder.glob("[!_]*.py")):
            got = _load_skill_class(f)
            wrong = "it can't be read as a plugin" if got is None else "" if isinstance(got, type) else check_plugin(getattr(got, "PLUGIN", None), getattr(got, "SKILLS", None))
            print(f"{f.name}: {wrong or 'fine'}")
            bad += bool(wrong)
        return 1 if bad else 0
    if not a.name or not re.fullmatch(r"[a-z][a-z0-9_]{1,30}", a.name):
        print("Give a name in lower case, such as coin_flip", file=sys.stderr)
        return 1
    say = (a.say or f"run {a.name.replace('_', ' ')}").strip(" .?!")
    about = (a.about or a.name.replace("_", " ").capitalize()).replace('"', "'").replace("\\", "")
    f, t = folder / f"{a.name}.py", Path(a.root) / "tests" / f"test_skill_{a.name}.py"
    if f.exists():
        print(f"{f} exists already", file=sys.stderr)
        return 1
    folder.mkdir(exist_ok=True)
    f.write_text(FILE.format(name=a.name, about=about, rx=re.escape(say).replace("\\ ", " ").replace('"', '\\"')), encoding="utf-8")
    t.parent.mkdir(exist_ok=True)
    t.write_text(TEST.format(name=a.name, say=say.replace('"', "'")), encoding="utf-8")
    print(f"Wrote {f} and {t}. Edit the function, then restart Hestia and say \"{say}\".")
    return 0


if __name__ == "__main__":
    sys.exit(main())
