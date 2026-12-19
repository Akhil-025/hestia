"""
core/boundaries.py

The checks that keep modules from overlapping. Each check returns a set of
violation strings; ``tests/test_boundaries.py`` compares them with
``config/boundary_baseline.yaml``.

The baseline lists the overlaps that exist today and are scheduled to be
removed. It may only shrink: a new violation fails the build, and so does a
baseline entry that has already been fixed (delete it from the file).

Checks:

1. ``imports``: a module importing another module (or ``main``/``web_ui``),
   or keeping another module it was handed (``self.x = other_module`` in a
   constructor or ``attach_*`` method).
2. ``intent_ownership``: every registered intent has exactly one owner with a
   manifest, and every manifest lists exactly the registry's intents.
3. ``near_duplicate_intents``: two modules' intents with the same action name,
   or whose example phrasings overlap heavily.
4. ``single_writer``: a module writing a SQL table it does not declare.
5. ``event_contracts``: contracts that are malformed, events published without
   a contract or by a non-owner, subscriptions to events nobody publishes.
6. ``nouns``: tables without a noun, nouns owned by another module, nouns
   claimed twice; ``intent_nouns``: intents that act on another module's noun.
7. ``aliases``: phrase aliases and renamed intents that no longer resolve.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Optional

import yaml

from core import manifest as mf

ROOT = mf.ROOT
NEAR_DUP_THRESHOLD = 0.6
_WRITE_RE = re.compile(r"\b(?:INSERT\s+(?:OR\s+\w+\s+)?INTO|REPLACE\s+INTO|UPDATE|DELETE\s+FROM)\s+[\"`\[]?"
                       r"([A-Za-z_][A-Za-z0-9_]*)", re.I)
_SQL_NOISE = {"set", "or", "into", "from", "where", "select", "values", "the", "a", "an", "it", "this", "that",
              "them", "row", "rows", "table", "tables"}
_STOP = {"my", "the", "a", "an", "to", "for", "of", "in", "on", "me", "i", "is", "and", "what", "how", "with",
         "please", "do", "can", "you", "this", "that", "it", "show", "tell", "about", "all", "from", "at"}


def _rel(p: Path, root: Path) -> str:
    """Path of *p* relative to *root*, with forward slashes.

    Args:
        p (Path): A path inside *root*.
        root (Path): The project root.

    Returns:
        str: The relative path.
    """
    return p.relative_to(root).as_posix()


def _domain_modules() -> list[str]:
    """Modules whose code lives in their own folder (every module except ``core``).

    Returns:
        list[str]: Module names.
    """
    return [m for m in mf.MODULE_DIRS if m != "core"]


# 1 ---------------------------------------------------------------------------------------------


def import_violations(root: Path = ROOT) -> set[str]:
    """Modules that import, or are handed, another module.

    Args:
        root (Path): Project root. Defaults to ``ROOT``.

    Returns:
        set[str]: ``"<module> imports <other> in <file>"`` and ``"<module> holds <other> in <file>"`` entries.
    """
    names = set(mf.MODULE_DIRS) - {"core"}
    out: set[str] = set()
    for m in _domain_modules():
        for p in mf.module_files(m, root):
            try:
                tree = ast.parse(p.read_text(encoding="utf-8"))
            except SyntaxError:
                continue
            rel = _rel(p, root)
            for node in ast.walk(tree):
                targets: list[str] = []
                if isinstance(node, ast.ImportFrom) and node.module:
                    targets = [node.module]
                elif isinstance(node, ast.Import):
                    targets = [a.name for a in node.names]
                for t in targets:
                    parts = t.split(".")
                    if parts[0] in ("main", "web_ui"):
                        out.add(f"{m} imports {parts[0]} in {rel}")
                    elif parts[0] == "modules" and len(parts) > 1 and parts[1] in names and parts[1] != m:
                        if not (m == "hecate" and parts[1] == "hecate"):
                            out.add(f"{m} imports {parts[1]} in {rel}")
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    held_names: list[str] = []
                    if node.name == "__init__" or node.name == "attach_sources":
                        held_names = [a.arg for a in node.args.args + node.args.kwonlyargs]
                    mm = re.match(r"^(?:attach|set|bind|use)_(\w+)$", node.name)
                    if mm:
                        held_names.append(mm.group(1))
                    params = {a.arg for a in node.args.args + node.args.kwonlyargs}
                    stored = {x.id for n in ast.walk(node) if isinstance(n, ast.Assign)
                              and any(isinstance(t, ast.Attribute) and ast.unparse(t).startswith("self.")
                                      for t in n.targets)
                              for x in ast.walk(n.value) if isinstance(x, ast.Name)}
                    for arg in held_names:
                        held = arg[:-7] if arg.endswith("_engine") else arg
                        held = "mnemosyne" if held == "memory" else held
                        if held in names and held != m and (arg not in params or arg in stored):
                            out.add(f"{m} holds {held} in {rel}")
    # the orchestrator module may import hecate (it is the router's host)
    return {v for v in out if not v.startswith("core ")}


# 2 ---------------------------------------------------------------------------------------------


def intent_ownership_violations(manifests: dict[str, mf.Manifest]) -> set[str]:
    """Intents without exactly one owner, or manifests out of step with the registry.

    Args:
        manifests (dict[str, mf.Manifest]): Manifests by module name.

    Returns:
        set[str]: One entry per problem.
    """
    from modules.hecate.intent_registry import ALL_INTENTS, INTENT_MODULE_MAP
    out: set[str] = set()
    for i in sorted(set(ALL_INTENTS) ^ set(INTENT_MODULE_MAP)):
        out.add(f"intent {i} is in only one of ALL_INTENTS and INTENT_MODULE_MAP")
    claimed: dict[str, list[str]] = {}
    for m, man in manifests.items():
        for i in man.intents:
            claimed.setdefault(i, []).append(m)
    for i, owner in INTENT_MODULE_MAP.items():
        if owner not in manifests:
            out.add(f"intent {i} is owned by {owner}, which has no manifest")
        owners = claimed.get(i, [])
        if owners != [owner]:
            out.add(f"intent {i} is claimed by {sorted(owners)} but registered to {owner}")
    for i in set(claimed) - set(INTENT_MODULE_MAP):
        out.add(f"intent {i} is in a manifest but not in the registry")
    return out


# 3 ---------------------------------------------------------------------------------------------


def _action(intent: str) -> str:
    """The intent name without its module prefix.

    Args:
        intent (str): Registry intent name.

    Returns:
        str: The bare action, such as ``add_goal``.
    """
    from modules.hecate.intent_registry import strip_module_prefix
    return strip_module_prefix(intent)


def near_duplicate_intents(root: Path = ROOT, threshold: float = NEAR_DUP_THRESHOLD) -> set[str]:
    """Pairs of intents in different modules that look like the same request.

    Two signals: the same multi-word action name (``add_goal`` and ``pluto_add_goal``), or
    example phrasings in ``config/nlu_examples.yaml`` whose word sets overlap by
    at least *threshold* (Jaccard). Word overlap keeps the check fast and offline.

    Args:
        root (Path): Project root. Defaults to ``ROOT``.
        threshold (float): Similarity at or above which a pair is flagged. Defaults to ``NEAR_DUP_THRESHOLD``.

    Returns:
        set[str]: ``"<intent> ~ <intent>"`` entries, each pair in sorted order.
    """
    from modules.hecate.intent_registry import INTENT_MODULE_MAP
    out: set[str] = set()
    by_action: dict[str, list[str]] = {}
    for i in INTENT_MODULE_MAP:
        by_action.setdefault(_action(i), []).append(i)
    for action, same in by_action.items():
        if "_" not in action:
            continue          # a bare verb ("search", "ingest") means different things in different modules
        mods = {INTENT_MODULE_MAP[i] for i in same}
        if len(mods) > 1:
            same = sorted(same)
            for a in range(len(same)):
                for b in range(a + 1, len(same)):
                    if INTENT_MODULE_MAP[same[a]] != INTENT_MODULE_MAP[same[b]]:
                        out.add(f"{same[a]} ~ {same[b]}")
    words: dict[str, set[str]] = {}
    path = Path(root) / "config" / "nlu_examples.yaml"
    if path.exists():
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for ex in doc.get("examples") or []:
            i = ex.get("intent")
            if i in INTENT_MODULE_MAP:
                toks = {w for w in re.findall(r"[a-z]+", str(ex.get("utterance", "")).lower()) if w not in _STOP}
                words.setdefault(i, set()).update(toks)
    names = sorted(w for w in words if len(words[w]) >= 3)
    for a in range(len(names)):
        wa = words[names[a]]
        for b in range(a + 1, len(names)):
            if INTENT_MODULE_MAP[names[a]] == INTENT_MODULE_MAP[names[b]]:
                continue
            wb = words[names[b]]
            if len(wa & wb) / len(wa | wb) >= threshold:
                out.add(f"{names[a]} ~ {names[b]}")
    return out


# 4 ---------------------------------------------------------------------------------------------


def single_writer_violations(manifests: dict[str, mf.Manifest], root: Path = ROOT) -> set[str]:
    """SQL writes to tables a module does not declare as its own.

    Args:
        manifests (dict[str, mf.Manifest]): Manifests by module name.
        root (Path): Project root. Defaults to ``ROOT``.

    Returns:
        set[str]: ``"<module> writes <table> in <file>"`` entries.
    """
    all_tables = {t for man in manifests.values() for t in man.tables}
    out: set[str] = set()
    for m, man in manifests.items():
        own = set(man.tables) | set(man.legacy_tables)   # a module's old copies live in its own file
        for p in mf.module_files(m, root):
            text = p.read_text(encoding="utf-8", errors="replace")
            for t in _WRITE_RE.findall(text):
                if t.lower() in _SQL_NOISE or t in own:
                    continue
                if t in all_tables:
                    out.add(f"{m} writes {t} in {_rel(p, root)}")
    return out


# 5 ---------------------------------------------------------------------------------------------


def event_contract_violations(manifests: dict[str, mf.Manifest], root: Path = ROOT) -> set[str]:
    """Problems with event contracts, publishers and subscribers.

    Args:
        manifests (dict[str, mf.Manifest]): Manifests by module name.
        root (Path): Project root. Defaults to ``ROOT``.

    Returns:
        set[str]: One entry per problem.
    """
    from core.event_contracts import ContractRegistry
    reg = ContractRegistry(Path(root) / "contracts" / "events")
    out = {f"contract {e}" for e in reg.errors}
    published: set[str] = set()
    for m, man in manifests.items():
        for t in man.publishes:
            c = reg.get(t)
            if c is None:
                out.add(f"{m} publishes {t} without a contract")
                published.add(t)
                continue
            if not c.may_publish(m):
                out.add(f"{m} publishes {t}, which is owned by {c.owner}")
            published.add(t)
            published.add(c.topic_for(m))
    for m, man in manifests.items():
        for pattern in man.subscribes:
            if pattern.endswith(".*") or pattern == "*":
                continue
            c = reg.get(pattern) or reg.for_topic(pattern)
            if c is None:
                out.add(f"{m} subscribes to {pattern}, which has no contract")
            elif c.type_name not in published and c.owner != "orchestrator":
                out.add(f"{m} subscribes to {pattern}, which nothing publishes")
    return out


# 6 ---------------------------------------------------------------------------------------------


def noun_violations(manifests: dict[str, mf.Manifest]) -> set[str]:
    """Tables whose noun is missing or owned elsewhere, and nouns claimed twice.

    Args:
        manifests (dict[str, mf.Manifest]): Manifests by module name.

    Returns:
        set[str]: One entry per problem.
    """
    out: set[str] = set()
    owner: dict[str, str] = {}
    for m in sorted(manifests):
        for n in manifests[m].owns_nouns:
            if n in owner and owner[n] != m:
                out.add(f"noun {n} is claimed by both {owner[n]} and {m}")
            owner.setdefault(n, m)
    for m, man in manifests.items():
        for t, noun in man.tables.items():
            if not noun or noun == "unassigned":
                out.add(f"{m}.{t} has no noun")
            elif noun not in owner:
                out.add(f"{m}.{t} holds {noun}, which no module owns")
            elif owner[noun] != m:
                out.add(f"{m}.{t} holds {noun}, which {owner[noun]} owns")
        for t, new_owner in man.legacy_tables.items():
            if new_owner not in manifests or new_owner == m:
                out.add(f"{m}.{t} is marked legacy for {new_owner}, which is not another module")
    return out


def intent_noun_violations(manifests: dict[str, mf.Manifest]) -> set[str]:
    """Intents that act on a noun another module owns (``take_note`` in core while Mnemosyne owns notes).

    The intent's action words are matched against owned nouns, two-word nouns
    first. An intent that names one of its own module's nouns is fine, and so
    is a read-only intent naming a noun its manifest lists under ``reads_nouns``.

    Args:
        manifests (dict[str, mf.Manifest]): Manifests by module name.

    Returns:
        set[str]: ``"<intent> (<module>) acts on <noun>, which <owner> owns"`` entries.
    """
    from modules.hecate.intent_registry import INTENT_MODULE_MAP, READ, risk_for
    owner: dict[str, str] = {}
    for m in sorted(manifests):
        for n in manifests[m].owns_nouns:
            owner.setdefault(n, m)
    out: set[str] = set()
    for intent, m in INTENT_MODULE_MAP.items():
        words = [w[:-1] if w.endswith("s") and len(w) > 3 and not w.endswith("ss") else w
                 for w in _action(intent).split("_")]
        grams = ["_".join(words[i:i + 2]) for i in range(len(words) - 1)] + words
        hits = [(g, owner[g]) for g in grams if g in owner]
        own_tails = {n.rsplit("_", 1)[-1] for n, o in owner.items() if o == m}
        if not hits or any(o == m for _, o in hits) or any(g in own_tails for g, _ in hits):
            continue
        reads = set(manifests[m].reads_nouns) if m in manifests else set()
        if risk_for(intent) == READ and all(g in reads for g, _ in hits):
            continue
        g, o = hits[0]
        out.add(f"{intent} ({m}) acts on {g}, which {o} owns")
    return out


# 7 ---------------------------------------------------------------------------------------------


def alias_violations(root: Path = ROOT) -> set[str]:
    """Phrase aliases or intent renames that no longer resolve to a registered intent.

    Args:
        root (Path): Project root. Defaults to ``ROOT``.

    Returns:
        set[str]: One entry per problem.
    """
    from modules.hecate.intent_registry import INTENT_MODULE_MAP
    out: set[str] = set()
    aliases = yaml.safe_load((Path(root) / "config" / "intent_aliases.yaml").read_text(encoding="utf-8")) or {}
    for intent in aliases:
        if intent not in INTENT_MODULE_MAP:
            out.add(f"alias key {intent} is not a registered intent")
    renames = load_renames(root)
    for old, new in renames.items():
        if new not in INTENT_MODULE_MAP:
            out.add(f"renamed intent {old} points at {new}, which is not registered")
        if old in INTENT_MODULE_MAP:
            out.add(f"renamed intent {old} is still registered under its old name")
    return out


def load_renames(root: Path = ROOT) -> dict[str, str]:
    """Read ``config/intent_renames.yaml`` (old intent name to new).

    Args:
        root (Path): Project root. Defaults to ``ROOT``.

    Returns:
        dict[str, str]: The renames; empty when the file is missing.
    """
    p = Path(root) / "config" / "intent_renames.yaml"
    if not p.exists():
        return {}
    return {str(k): str(v) for k, v in (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).items()}


# ------------------------------------------------------------------------------------------------

CHECKS = ("imports", "intent_ownership", "near_duplicate_intents", "single_writer", "event_contracts", "nouns",
          "intent_nouns", "aliases")


def run_all(root: Path = ROOT, manifests: Optional[dict[str, mf.Manifest]] = None) -> dict[str, set[str]]:
    """Run every boundary check.

    Args:
        root (Path): Project root. Defaults to ``ROOT``.
        manifests (Optional[dict[str, mf.Manifest]]): Manifests to check; read from *root* when omitted. Optional.

    Returns:
        dict[str, set[str]]: Violations per check name.
    """
    manifests = manifests if manifests is not None else mf.load_all(root)
    return {
        "imports": import_violations(root),
        "intent_ownership": intent_ownership_violations(manifests),
        "near_duplicate_intents": near_duplicate_intents(root),
        "single_writer": single_writer_violations(manifests, root),
        "event_contracts": event_contract_violations(manifests, root),
        "nouns": noun_violations(manifests),
        "intent_nouns": intent_noun_violations(manifests),
        "aliases": alias_violations(root),
    }


def load_baseline(root: Path = ROOT) -> dict[str, set[str]]:
    """Read ``config/boundary_baseline.yaml``.

    Args:
        root (Path): Project root. Defaults to ``ROOT``.

    Returns:
        dict[str, set[str]]: Known violations per check name.
    """
    p = Path(root) / "config" / "boundary_baseline.yaml"
    doc = yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}
    return {k: set((doc or {}).get(k) or []) for k in CHECKS}


def compare(current: dict[str, set[str]], baseline: dict[str, set[str]]) -> tuple[dict, dict]:
    """Split violations into new ones and fixed ones.

    Args:
        current (dict[str, set[str]]): Violations found now.
        baseline (dict[str, set[str]]): Known violations.

    Returns:
        tuple[dict, dict]: ``(new, fixed)``: violations not in the baseline, and baseline entries no longer found.
    """
    new = {k: sorted(current.get(k, set()) - baseline.get(k, set())) for k in CHECKS}
    fixed = {k: sorted(baseline.get(k, set()) - current.get(k, set())) for k in CHECKS}
    return {k: v for k, v in new.items() if v}, {k: v for k, v in fixed.items() if v}
