"""
core/manifest.py

Module manifests: each module's ``manifest.yaml`` says what it owns and how it
cooperates. ``config/ownership.yaml`` is generated from all of them and is the
single noun-to-owner map.

A manifest has two kinds of fields.

Written by hand (the module's declaration):

* ``domain``: one sentence describing the module's area.
* ``owns_nouns``: the things it is the system of record for.
* ``never_owns``: requests it must hand to another module.
* ``tables``: for each table it creates, the noun the table holds.
* ``legacy_tables``: tables still created in the module's older database only
  so their new owner can copy the rows across; maps each to that owner.
* ``reads_nouns``: nouns other modules own that this module only reads,
  through the Query Port (the Oracle reads habits and moods). A read-only
  intent may name them.
* ``data_paths``: files and folders it writes, relative to ``data/``.
* ``queries_exposed``: read-only questions other modules may ask
  (``core/query_port.py``), each ``{name, description, version}``.
* ``heartbeat_jobs``: scheduled work it wants, each ``{name, cadence, quiet_hours}``.
* ``health_checks``: what "healthy" means for it.

Generated from the code by ``scripts/build_manifests.py`` (so they can never
drift): ``intents``, ``publishes``, ``subscribes`` and ``autonomy_defaults``.
The boundary tests (``tests/test_boundaries.py``) fail when a generated field is
out of date.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent
MODULE_DIRS = {
    "core": ["modules/hestia", "core"],
    "hecate": ["modules/hecate"],
    "mnemosyne": ["modules/mnemosyne"],
    "athena": ["modules/athena"],
    "iris": ["modules/iris"],
    "chronos": ["modules/chronos"],
    "hermes": ["modules/hermes"],
    "hephaestus": ["modules/hephaestus"],
    "prometheus": ["modules/prometheus"],
    "apollo": ["modules/apollo"],
    "artemis": ["modules/artemis"],
    "ares": ["modules/ares"],
    "dionysus": ["modules/dionysus"],
    "pluto": ["modules/pluto"],
    "metis": ["modules/metis"],
    "orpheus": ["modules/orpheus"],
    "oracle": ["modules/oracle"],
    "tethys": ["modules/tethys"],
    "charon": ["modules/charon"],
    "aeolus": ["modules/aeolus"],
    "soteria": ["modules/soteria"],
    "demeter": ["modules/demeter"],
}
GENERATED_FIELDS = ("intents", "publishes", "subscribes", "autonomy_defaults")
_CREATE_RE = re.compile(r"CREATE\s+(?:VIRTUAL\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[\"`\[]?([A-Za-z_][A-Za-z0-9_]*)",
                        re.I)
_SQL_KEYWORDS = {"if", "not", "exists", "above", "executescript", "as", "select"}


@dataclass
class Manifest:
    """One module's manifest."""

    module: str
    path: Path
    domain: str = ""
    owns_nouns: list[str] = field(default_factory=list)
    never_owns: list[str] = field(default_factory=list)
    tables: dict[str, str] = field(default_factory=dict)
    legacy_tables: dict[str, str] = field(default_factory=dict)
    reads_nouns: list[str] = field(default_factory=list)
    data_paths: list[str] = field(default_factory=list)
    queries_exposed: list[dict] = field(default_factory=list)
    heartbeat_jobs: list[dict] = field(default_factory=list)
    health_checks: list[str] = field(default_factory=list)
    intents: list[str] = field(default_factory=list)
    publishes: list[str] = field(default_factory=list)
    subscribes: list[str] = field(default_factory=list)
    autonomy_defaults: dict[str, list[str]] = field(default_factory=dict)

    def to_doc(self) -> dict:
        """Return the manifest as a plain dict in file order.

        Returns:
            dict: The fields to write to ``manifest.yaml``.
        """
        return {
            "module": self.module,
            "domain": self.domain,
            "owns_nouns": list(self.owns_nouns),
            "never_owns": list(self.never_owns),
            "tables": dict(self.tables),
            "legacy_tables": dict(self.legacy_tables),
            "reads_nouns": list(self.reads_nouns),
            "data_paths": list(self.data_paths),
            "queries_exposed": list(self.queries_exposed),
            "heartbeat_jobs": list(self.heartbeat_jobs),
            "health_checks": list(self.health_checks),
            "intents": list(self.intents),
            "publishes": list(self.publishes),
            "subscribes": list(self.subscribes),
            "autonomy_defaults": dict(self.autonomy_defaults),
        }


def manifest_path(module: str, root: Path = ROOT) -> Path:
    """Return where *module*'s manifest lives.

    Args:
        module (str): Module name (``core`` for Hestia's own module).
        root (Path): Project root. Defaults to ``ROOT``.

    Returns:
        Path: The ``manifest.yaml`` path.
    """
    return Path(root) / MODULE_DIRS[module][0] / "manifest.yaml"


def load(path: Path) -> Manifest:
    """Read one manifest file.

    Args:
        path (Path): The ``manifest.yaml`` file.

    Returns:
        Manifest: The manifest.

    Raises:
        ValueError: If the file has no ``module`` key.
    """
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not doc.get("module"):
        raise ValueError(f"{path}: missing 'module'")
    known = set(Manifest.__dataclass_fields__) - {"path"}
    return Manifest(path=Path(path), **{k: v for k, v in doc.items() if k in known and v is not None})


def load_all(root: Path = ROOT) -> dict[str, Manifest]:
    """Read every module's manifest that exists.

    Args:
        root (Path): Project root. Defaults to ``ROOT``.

    Returns:
        dict[str, Manifest]: Manifests by module name.
    """
    out = {}
    for module in MODULE_DIRS:
        p = manifest_path(module, root)
        if p.exists():
            out[module] = load(p)
    return out


def save(manifest: Manifest) -> None:
    """Write a manifest back to its file.

    Args:
        manifest (Manifest): The manifest to write.
    """
    header = (f"# Manifest for the {manifest.module} module: what it owns and how it cooperates.\n"
              "# intents, publishes, subscribes and autonomy_defaults are generated by\n"
              "# scripts/build_manifests.py; edit the other fields by hand. See core/manifest.py.\n")
    text = yaml.safe_dump(manifest.to_doc(), sort_keys=False, allow_unicode=True, width=110)
    manifest.path.write_text(header + text, encoding="utf-8")


# --------------------------------------------------------------------------- scanning the code


def module_files(module: str, root: Path = ROOT) -> list[Path]:
    """Return the Python files that belong to *module*.

    Args:
        module (str): Module name.
        root (Path): Project root. Defaults to ``ROOT``.

    Returns:
        list[Path]: Source files, sorted.
    """
    files: list[Path] = []
    for d in MODULE_DIRS[module]:
        base = Path(root) / d
        files.extend(p for p in base.rglob("*.py") if "__pycache__" not in p.parts)
    return sorted(set(files))


def scan_tables(module: str, root: Path = ROOT) -> dict[str, list[str]]:
    """Find the SQL tables *module* creates.

    Args:
        module (str): Module name.
        root (Path): Project root. Defaults to ``ROOT``.

    Returns:
        dict[str, list[str]]: Table name to the files (relative to *root*) that create it.
    """
    out: dict[str, list[str]] = {}
    for p in module_files(module, root):
        for t in _CREATE_RE.findall(p.read_text(encoding="utf-8", errors="replace")):
            if t.lower() in _SQL_KEYWORDS:
                continue
            out.setdefault(t, []).append(str(p.relative_to(root)))
    return out


def _class_dict_attr(tree: ast.AST, attr: str) -> dict[str, Any]:
    """Collect string-keyed dict literals assigned to class attribute *attr*.

    Args:
        tree (ast.AST): Parsed module source.
        attr (str): Attribute name, such as ``EVENT_SUBSCRIPTIONS``.

    Returns:
        dict[str, Any]: The merged literal entries.
    """
    out: dict[str, Any] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                targets = []
                if isinstance(stmt, ast.Assign):
                    targets, value = stmt.targets, stmt.value
                elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                    targets, value = [stmt.target], stmt.value
                if any(isinstance(t, ast.Name) and t.id == attr for t in targets) and isinstance(value, ast.Dict):
                    for k, v in zip(value.keys, value.values):
                        if isinstance(k, ast.Constant) and isinstance(k.value, str):
                            out[k.value] = v.value if isinstance(v, ast.Constant) else None
    return out


def scan_subscriptions(module: str, root: Path = ROOT) -> list[str]:
    """Find the event patterns *module* subscribes to.

    Args:
        module (str): Module name.
        root (Path): Project root. Defaults to ``ROOT``.

    Returns:
        list[str]: Sorted subscription patterns from ``EVENT_SUBSCRIPTIONS``.
    """
    found: set[str] = set()
    for p in module_files(module, root):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        found.update(_class_dict_attr(tree, "EVENT_SUBSCRIPTIONS"))
    return sorted(found)


def scan_queries(module: str, root: Path = ROOT) -> dict[str, str]:
    """Find the queries *module* declares in ``QUERIES``.

    Args:
        module (str): Module name.
        root (Path): Project root. Defaults to ``ROOT``.

    Returns:
        dict[str, str]: Query name to handler method name.
    """
    found: dict[str, str] = {}
    for p in module_files(module, root):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        found.update(_class_dict_attr(tree, "QUERIES"))
    return found


def scan_query_docs(module: str, root: Path = ROOT) -> dict[str, str]:
    """Find *module*'s declared queries with the first line of each handler's docstring.

    Args:
        module (str): Module name.
        root (Path): Project root. Defaults to ``ROOT``.

    Returns:
        dict[str, str]: Query name to description.
    """
    names = scan_queries(module, root)
    docs: dict[str, str] = {}
    for p in module_files(module, root):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = (ast.get_docstring(node) or "").strip().split("\n", 1)[0]
                docs.setdefault(node.name, doc)
    return {q: docs.get(m, "") for q, m in names.items()}


def scan_publishes(module: str, root: Path = ROOT) -> list[str]:
    """Find the events *module* publishes, as canonical types where a contract exists.

    Args:
        module (str): Module name.
        root (Path): Project root. Defaults to ``ROOT``.

    Returns:
        list[str]: Sorted event types (or ``module.event`` topics without a contract).
    """
    from core.event_contracts import ContractRegistry
    reg = ContractRegistry(Path(root) / "contracts" / "events")
    found: set[str] = set()
    pub_re = re.compile(r"(?:\.events\.publish|self\._publish)\(\s*[\"']([a-z][a-z0-9_.]*)[\"']")
    for p in module_files(module, root):
        if p.parent.name == "core" and p.name in ("module_events.py",):
            continue
        for name in pub_re.findall(p.read_text(encoding="utf-8", errors="replace")):
            c = reg.resolve(module, name)
            found.add(c.type_name if c else (name if "." in name else f"{module}.{name}"))
    return sorted(found)


def autonomy_summary(intents: list[str]) -> dict[str, list[str]]:
    """Group *intents* by their default autonomy level.

    Args:
        intents (list[str]): Registry intent names.

    Returns:
        dict[str, list[str]]: Level label (``L0 suggest`` ... ``L3 silent``) to sorted intents; empty levels omitted.
    """
    from core.autonomy import default_level
    out: dict[str, list[str]] = {}
    for i in sorted(intents):
        out.setdefault(default_level(i).label, []).append(i)
    return dict(sorted(out.items()))


def generated_fields(module: str, root: Path = ROOT) -> dict[str, Any]:
    """Compute the generated manifest fields for *module* from the code.

    Args:
        module (str): Module name.
        root (Path): Project root. Defaults to ``ROOT``.

    Returns:
        dict[str, Any]: ``intents``, ``publishes``, ``subscribes`` and ``autonomy_defaults``.
    """
    from modules.hecate.intent_registry import INTENT_MODULE_MAP
    intents = sorted(i for i, m in INTENT_MODULE_MAP.items() if m == module)
    return {
        "intents": intents,
        "publishes": scan_publishes(module, root),
        "subscribes": scan_subscriptions(module, root),
        "autonomy_defaults": autonomy_summary(intents),
    }


# --------------------------------------------------------------------------- ownership map


def build_ownership(manifests: dict[str, Manifest]) -> dict[str, Any]:
    """Build the ownership map from all manifests.

    Args:
        manifests (dict[str, Manifest]): Manifests by module name.

    Returns:
        dict[str, Any]: ``nouns`` (noun to owner), ``intents`` (intent to owner), ``tables``
            (``module.table`` to noun) and ``events`` (event type to owner).
    """
    from core.event_contracts import ContractRegistry
    nouns: dict[str, str] = {}
    for m in sorted(manifests):
        for n in manifests[m].owns_nouns:
            nouns.setdefault(n, m)
    reg = ContractRegistry(ROOT / "contracts" / "events")
    return {
        "nouns": dict(sorted(nouns.items())),
        "intents": {i: m for m in sorted(manifests) for i in manifests[m].intents},
        "tables": {f"{m}.{t}": n for m in sorted(manifests) for t, n in sorted(manifests[m].tables.items())},
        "events": {t: reg.get(t).owner for t in reg.types()},
    }


def ownership_text(manifests: dict[str, Manifest]) -> str:
    """Render ``config/ownership.yaml``.

    Args:
        manifests (dict[str, Manifest]): Manifests by module name.

    Returns:
        str: The file's text.
    """
    header = ("# Who owns what. Generated from every module's manifest.yaml by\n"
              "# scripts/build_manifests.py; do not edit by hand.\n")
    return header + yaml.safe_dump(build_ownership(manifests), sort_keys=False, allow_unicode=True, width=110)


def find_manifest(module: str, root: Path = ROOT) -> Optional[Manifest]:
    """Return *module*'s manifest, or None when it has none.

    Args:
        module (str): Module name.
        root (Path): Project root. Defaults to ``ROOT``.

    Returns:
        Optional[Manifest]: *module*'s manifest, or None when it has none.
    """
    p = manifest_path(module, root)
    return load(p) if p.exists() else None
