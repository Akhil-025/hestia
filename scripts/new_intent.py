#!/usr/bin/env python3
"""
scripts/new_intent.py

Adding an intent to Hestia means editing four files that must agree (the contract tests fail if they don't):

  1. modules/hecate/intent_registry.py   intent -> module (what Hecate routes on), and bumps REGISTRY_VERSION (MINOR)
  2. config/nlu_prompt.txt               the "Valid intents" list, plus a few-shot example
  3. config/nlu_examples.yaml            regenerated from the prompt by scripts/build_nlu_examples.py
  4. config/intent_aliases.yaml          optional phrases that skip the LLM entirely

This script does all of that in one go, records the intent in tests/snapshots/intent_snapshot.json, and prints the
handler stub you still have to write in the module's engine.

    python scripts/new_intent.py --module pluto --intent pluto_my_thing \\
        --example "do my thing with 5000" --entities '{"amount": "5000"}' --response "On it." \\
        --alias "do my thing" --alias "my thing please"

    --dry-run      show what would change, write nothing
    --no-build     do not regenerate nlu_examples.yaml (the contract test then reminds you)
    --root PATH    work on another checkout (used by the tests)

It refuses to run if the intent already exists, if the name is not snake_case, or if an alias phrase is already used.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,59}$")

REGISTRY = "modules/hecate/intent_registry.py"
PROMPT = "config/nlu_prompt.txt"
ALIASES = "config/intent_aliases.yaml"
SNAPSHOT = "tests/snapshots/intent_snapshot.json"


class ScaffoldError(ValueError):
    """Raised for scaffold errors."""
    pass


def read(path: Path) -> str:
    """Read a file with its line endings as they are.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        str: A file with its line endings as they are.
    """
    with open(path, encoding="utf-8", newline="") as f:      # newline="" keeps CRLF as written
        return f.read()


def write(path: Path, text: str) -> None:
    """Write a file with its line endings as they are.

    Args:
        path (Path): Filesystem path to work on.
        text (str): The text to work on.
    """
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def _split(text: str) -> tuple[bool, list[str]]:
    """Split a file into lines and remember their endings.

    Args:
        text (str): The text to work on.

    Returns:
        tuple[bool, list[str]]: The parts.
    """
    crlf = "\r\n" in text
    return crlf, text.replace("\r\n", "\n").split("\n")


def _join(crlf: bool, lines: list[str]) -> str:
    """Join lines with the endings they had.

    Args:
        crlf (bool): Whether lines end in the Windows way.
        lines (list[str]): Lines of text.

    Returns:
        str: The finished text.
    """
    return ("\r\n" if crlf else "\n").join(lines)


# ---------------------------------------------------------------------------
# Pure text transforms (each returns the new file text)
# ---------------------------------------------------------------------------

def registry_entries(text: str) -> dict[str, str]:
    """Read the intents and their modules from the registry's source.

    Args:
        text (str): The text to work on.

    Returns:
        dict[str, str]: The intents and their modules from the registry's source.

    Raises:
        ScaffoldError: With the message "INTENT_MODULE_MAP not found in the registry".
    """
    import ast
    tree = ast.parse(text.replace("\r\n", "\n"))
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "INTENT_MODULE_MAP":
            return {k.value: v.value for k, v in zip(node.value.keys, node.value.values)}
    raise ScaffoldError("INTENT_MODULE_MAP not found in the registry")


def add_to_registry(text: str, intent: str, module: str) -> str:
    """Add an intent to the registry's source.

    Args:
        text (str): The text to work on.
        intent (str): Intent name.
        module (str): The module to work with.

    Returns:
        str: The finished text.

    Raises:
        ScaffoldError: If ``intent in entries``.
    """
    entries = registry_entries(text)
    if intent in entries:
        raise ScaffoldError(f"{intent} is already registered (to {entries[intent]})")
    crlf, lines = _split(text)
    start = next(i for i, l in enumerate(lines) if l.startswith("INTENT_MODULE_MAP"))
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("}"))
    same = [i for i in range(start, end) if re.match(rf'^\s+"[^"]+": "{re.escape(module)}",', lines[i])]
    new = f'    "{intent}": "{module}",'
    if same:
        lines.insert(same[-1] + 1, new)
    else:
        lines[end:end] = [f"    # --- {module} (added by scripts/new_intent.py) ---", new]
    return _join(crlf, lines)


_VERSION_RE = re.compile(r'^(REGISTRY_VERSION: str = ")(\d+)\.(\d+)\.(\d+)(")', re.M)


def bump_registry_version(text: str) -> tuple[str, str]:
    """MINOR bump (an addition, per CONTRIBUTING.md): 2.25.3 -> 2.26.0. Returns (new text, new version).

    Args:
        text (str): The text to work on.

    Returns:
        tuple[str, str]: MINOR bump (an addition, per CONTRIBUTING.md): 2.25.3 -> 2.26.0.

    Raises:
        ScaffoldError: If ``not m``.
    """
    m = _VERSION_RE.search(text)
    if not m:
        raise ScaffoldError("REGISTRY_VERSION not found in the registry")
    new = f"{m.group(2)}.{int(m.group(3)) + 1}.0"
    return text[:m.start()] + f'{m.group(1)}{new}{m.group(5)}' + text[m.end():], new


def prompt_intents(text: str) -> set[str]:
    """Read the intents that the prompt names.

    Args:
        text (str): The text to work on.

    Returns:
        set[str]: The intents that the prompt names.
    """
    crlf, lines = _split(text)
    i = next(k for k, l in enumerate(lines) if l.strip() == "Valid intents:")
    out: set[str] = set()
    for l in lines[i + 1:]:
        if not l.strip():
            break
        out |= {t.strip() for t in l.split(",") if t.strip()}
    return out


def add_to_prompt(text: str, intent: str, example: str, entities: dict, response: str, confidence: float = 0.92) -> str:
    r"""Add an intent and its example to the prompt.

    Args:
        text (str): The text to work on.
        intent (str): Intent name.
        example (str): A sentence that should lead to the intent.
        entities (dict): Entities the NLU extracted for this request.
        response (str): Response to inspect.
        confidence (float): How sure the answer is, from 0 to 1. Defaults to ``0.92``.

    Returns:
        str: The finished text.

    Raises:
        ScaffoldError: If ``f'User: {example}\n' in text.replace('\r\n', '\n')``.
    """
    if intent in prompt_intents(text):
        raise ScaffoldError(f"{intent} is already in the prompt's valid-intents list")
    if f"User: {example}\n" in text.replace("\r\n", "\n"):
        raise ScaffoldError("that example utterance is already in the prompt")
    crlf, lines = _split(text)
    i = next(k for k, l in enumerate(lines) if l.strip() == "Valid intents:")
    j = next(k for k in range(i + 1, len(lines)) if not lines[k].strip())
    lines.insert(j, f"{intent},")                                  # a new row at the end of the list
    prefix = intent.split("_", 1)[0] + "_"
    outs = [k for k, l in enumerate(lines) if l.startswith('{"intent": "')]
    same = [k for k in outs if lines[k].startswith(f'{{"intent": "{prefix}')]
    after = (same or outs)[-1]
    block = ["", f"User: {example}",
             json.dumps({"intent": intent, "entities": entities, "response": response, "confidence": confidence}, ensure_ascii=False)]
    lines[after + 1:after + 1] = block
    return _join(crlf, lines)


def alias_map(text: str) -> dict[str, list[str]]:
    """Read the fixed phrases of each intent.

    Args:
        text (str): The text to work on.

    Returns:
        dict[str, list[str]]: The fixed phrases of each intent.
    """
    import yaml
    data = yaml.safe_load(text) or {}
    out: dict[str, list[str]] = {}
    for intent, rows in data.items():
        phrases = []
        for r in rows or []:
            phrases.append(r["phrase"] if isinstance(r, dict) else str(r))
        out[intent] = phrases
    return out


def add_aliases(text: str, intent: str, phrases: list[str]) -> str:
    """Add fixed phrases for an intent.

    Args:
        text (str): The text to work on.
        intent (str): Intent name.
        phrases (list[str]): The phrases.

    Returns:
        str: The finished text.

    Raises:
        ScaffoldError: If ``intent in existing``.
    """
    if not phrases:
        return text
    existing = alias_map(text)
    used = {p.lower().strip(): i for i, ps in existing.items() for p in ps}
    for p in phrases:
        if p.lower().strip() in used:
            raise ScaffoldError(f"alias phrase {p!r} is already used by {used[p.lower().strip()]}")
    if intent in existing:
        raise ScaffoldError(f"{intent} already has aliases; edit config/intent_aliases.yaml by hand")
    crlf, lines = _split(text)
    while lines and not lines[-1].strip():
        lines.pop()
    lines += ["", f"{intent}:"] + [f'  - "{p}"' for p in phrases] + [""]
    return _join(crlf, lines)


def add_to_snapshot(text: str, intent: str, module: str) -> str:
    """Add an intent to the snapshot that the tests compare with.

    Args:
        text (str): The text to work on.
        intent (str): Intent name.
        module (str): The module to work with.

    Returns:
        str: The finished text.
    """
    data = json.loads(text) if text.strip() else {}
    data[intent] = module
    out = json.dumps(dict(sorted(data.items())), indent=1, ensure_ascii=False) + "\n"
    return out.replace("\n", "\r\n") if "\r\n" in text else out          # keep the file's line endings


def handler_stub(module: str, intent: str) -> str:
    """Write the beginning of a method that answers an intent.

    Args:
        module (str): The module to work with.
        intent (str): Intent name.

    Returns:
        str: The beginning of a method that answers an intent.
    """
    method = intent[len(module) + 1:] if intent.startswith(module + "_") else intent
    return (f"In modules/{module}/engine.py: add '{method}' to the set of intents the engine handles (can_handle) and route it in handle():\n\n"
            f"    def {method}(self, entities: dict) -> dict:\n"
            f"        ...\n"
            f"        return {{\"response\": \"...\", \"data\": {{}}, \"confidence\": 0.9}}\n")


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------

def validate(intent: str, module: str, example: str, entities: dict, registry_text: str) -> None:
    """Refuse a new intent whose name, module or example isn't in order.

    Args:
        intent (str): Intent name.
        module (str): The module to work with.
        example (str): A sentence that should lead to the intent.
        entities (dict): Entities the NLU extracted for this request.
        registry_text (str): The source of the registry.

    Raises:
        ScaffoldError: If ``not isinstance(entities, dict)``.
    """
    if not NAME_RE.match(intent):
        raise ScaffoldError("intent must be snake_case, 3-60 characters, starting with a letter")
    known = set(registry_entries(registry_text).values())
    if module not in known:
        raise ScaffoldError(f"unknown module {module!r}; known: {', '.join(sorted(known))}")
    if module != "core" and not intent.startswith(module + "_"):
        raise ScaffoldError(f"intents for {module} are named {module}_<something> (got {intent!r})")
    if not example.strip() or "\n" in example:
        raise ScaffoldError("give one example utterance on a single line")
    if not isinstance(entities, dict):
        raise ScaffoldError("--entities must be a JSON object")


def main(argv=None) -> int:
    """Add a new intent everywhere it has to be known.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).

    Returns:
        int: The exit code: 0 when all went well.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--module", required=True)
    ap.add_argument("--intent", required=True)
    ap.add_argument("--example", required=True, help="one utterance that should map to this intent")
    ap.add_argument("--entities", default="{}", help="JSON object the NLU should extract from the example")
    ap.add_argument("--response", default="On it.")
    ap.add_argument("--alias", action="append", default=[], help="a phrase that always maps to this intent (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    root = Path(a.root)
    try:
        entities = json.loads(a.entities)
        reg_p, pr_p, al_p, sn_p = (root / REGISTRY, root / PROMPT, root / ALIASES, root / SNAPSHOT)
        reg, prompt, aliases = (read(p) for p in (reg_p, pr_p, al_p))
        validate(a.intent, a.module, a.example, entities, reg)
        new_reg, new_version = bump_registry_version(add_to_registry(reg, a.intent, a.module))
        new_prompt = add_to_prompt(prompt, a.intent, a.example, entities, a.response)
        new_alias = add_aliases(aliases, a.intent, a.alias)
        snap = read(sn_p) if sn_p.exists() else ""
        new_snap = add_to_snapshot(snap, a.intent, a.module)
    except (ScaffoldError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if a.dry_run:
        print(f"would add {a.intent} -> {a.module}: registry (REGISTRY_VERSION -> {new_version}), prompt (list + example), "
              f"{len(a.alias)} alias(es), snapshot. Nothing written.")
    else:
        ver_p = root / "tests/snapshots/registry_version.txt"
        for path, new in ((reg_p, new_reg), (pr_p, new_prompt), (al_p, new_alias), (sn_p, new_snap), (ver_p, new_version + "\n")):
            path.parent.mkdir(parents=True, exist_ok=True)
            write(path, new)
        if not a.no_build:
            subprocess.run([sys.executable, str(root / "scripts" / "build_nlu_examples.py")], check=True, cwd=root)
        print(f"added {a.intent} -> {a.module}; REGISTRY_VERSION is now {new_version}")
    print("\nStill to do:\n" + handler_stub(a.module, a.intent))
    print("Then run: python -m pytest tests/test_registry_contract.py tests/test_intent_contract.py "
          "tests/test_intent_aliases.py tests/test_intent_snapshot.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
