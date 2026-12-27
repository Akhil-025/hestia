"""
core/module_loader.py

Plugin/skill auto-registration.

Why
---
Adding a new full module (Pluto, Athena, ...) genuinely needs main.py's
attention — it has its own config section, its own constructor
dependencies (memory, browser_agent, ollama_cfg), sometimes its own DB.
That's a deliberate decision, made explicitly in
`HestiaBuilder.build_orchestrator`, and this loader does NOT change it —
none of the 14 existing modules move here.

What it does add is a lighter-weight tier for a *skill*: a single-file
`BaseModule` with a small, uniform dependency list (at most `ollama_cfg`
and `memory`), that you want to be able to drop into `skills/` and have
picked up on the next restart without editing `main.py` at all.

Convention
----------
Every `*.py` file directly under the configured skills directory
(`skills.path` in `laptop_config.yaml`, default `"skills/"`) that defines
a top-level class named exactly `Skill` is a candidate:

    # skills/word_of_the_day.py
    from modules.base import BaseModule

    class Skill(BaseModule):
        name = "word_of_the_day"
        _INTENTS = {"get_word_of_the_day"}

        def __init__(self, ollama_cfg=None, memory=None):
            ...

        def can_handle(self, intent):
            return intent in self._INTENTS

        def handle(self, intent, entities, context):
            ...

`discover_skills()` only *finds and instantiates* candidates — it never
touches `sys.path` beyond what's needed to import a file by path, never
executes anything outside the configured directory, and constructs each
class with only the keyword arguments its own `__init__` declares (so a
skill that wants neither `ollama_cfg` nor `memory` can have a bare
`__init__(self)`).

The plugin kit
--------------
A file can also say which sentences lead to it, and needs no class then (``python scripts/new_skill.py coin_flip`` writes one)::

    from core.skills import Skills

    PLUGIN = {"api": 1, "name": "coin", "version": "1.0", "about": "Tosses a coin", "risk": {"coin_flip": "READ"}}
    SKILLS = Skills("coin")

    @SKILLS.add("coin_flip", r"(?:toss|flip) a coin")
    def flip(me, text, m):
        return random.choice(("Heads.", "Tails."))

``api`` is the version of this kit (``PLUGIN_API``); a file for another version is skipped with a note, so an update never
runs a plugin it wasn't written for. Every ability needs a risk: READ, WRITE, EXTERNAL or DESTRUCTIVE. Hestia's own
sentences come first. A plugin is ordinary Python with all of Hestia's rights, so only use files you trust.

A skill that fails to import, isn't a `BaseModule` subclass, has a name
collision with an already-registered module, or raises during
construction is skipped with a logged warning — one broken skill file
must never stop the other nine, or Hestia herself, from starting.
"""
from __future__ import annotations

import importlib.util
import inspect
import logging
import re
from pathlib import Path
from typing import Any, Iterable, Optional

from modules.base import BaseModule

logger = logging.getLogger(__name__)

_SKILL_CLASS_NAME = "Skill"
_DEFAULT_SKILLS_DIR = Path("skills")
#: Version of the plugin kit. It rises when a plugin written for the old one would break.
PLUGIN_API = 1


def discover_skills(
    directory: str | Path | None = _DEFAULT_SKILLS_DIR,
    *,
    ollama_cfg: Optional[dict] = None,
    memory: Any = None,
    skip_names: Iterable[str] = (),
) -> list[BaseModule]:
    """Import every `*.py` file directly under *directory*, instantiate its
    `Skill` class (if any), and return the successfully constructed
    instances.

    Not recursive — a skill is a single file, deliberately, to keep the
    convention obvious and to avoid accidentally importing a skill's own
    private helper modules as if they were skills.

    `skip_names` is the set of module names already registered (the 14
    built-in modules plus anything registered earlier); a skill claiming
    one of those names is skipped rather than silently replacing it —
    unlike `HestiaOrchestrator.register()`, which allows replacement for
    modules registered directly by code, a *dropped-in file* silently
    shadowing a built-in module is a much easier mistake to make by
    accident (a copy-pasted filename) and a much worse one to debug.

    Args:
        directory (str | Path | None): The folder. Defaults to ``_DEFAULT_SKILLS_DIR``.
        ollama_cfg (Optional[dict]): Ollama settings (``model``, ``host``, ``port``). Optional.
        memory (Any): Memory engine to use. Optional.
        skip_names (Iterable[str]): Whether to skip names. Defaults to ``()``.

    Returns:
        list[BaseModule]: The entries, each a ``BaseModule``.
    """
    skip = set(skip_names)
    path = Path(directory) if directory is not None else None
    if path is None or not path.is_dir():
        logger.debug("No skills directory at %s; skipping skill discovery.", path)
        return []

    skills: list[BaseModule] = []
    for file_path in sorted(path.glob("*.py")):
        if file_path.name.startswith("_"):
            continue  # leading underscore = private helper, not a skill

        skill_cls = _load_skill_class(file_path)
        if skill_cls is None:
            continue
        if not isinstance(skill_cls, type):                       # a file of the plugin kit
            instance = _plugin(skill_cls, file_path.name, skip, memory, ollama_cfg)
        else:
            instance = _instantiate(skill_cls, file_path, ollama_cfg, memory)
        if instance is None:
            continue

        if instance.name in skip:
            logger.warning(
                "Skill %s (from %s) claims name %r, which is already "
                "registered; skipping it to avoid silently shadowing an "
                "existing module. Rename the skill's `name` attribute.",
                getattr(skill_cls, "__name__", "?"), file_path.name, instance.name,
            )
            continue

        skip.add(instance.name)  # a second file can't claim the same name either
        skills.append(instance)
        logger.info(
            "Loaded skill %r from %s.", instance.name, file_path.name
        )

    return skills


class Plugin(BaseModule):
    """A file of the plugin kit as a module."""

    def __init__(self, about: dict, skills: Any, *, memory: Any = None, ollama_cfg: Optional[dict] = None) -> None:
        """Wrap it.

        Args:
            about (dict): Its ``PLUGIN`` table.
            skills (Any): Its ``SKILLS``.
            memory (Any): Mnemosyne, for the plugin to use. Optional.
            ollama_cfg (Optional[dict]): The language model's settings. Optional.
        """
        self.name, self.about, self.skills, self.memory, self.ollama_cfg = str(about["name"]), about, skills, memory, ollama_cfg

    def can_handle(self, intent: str) -> bool:
        """Whether an intent is this plugin's.

        Args:
            intent (str): What the request is about, such as ``chronos_set_reminder``.

        Returns:
            bool: True if so.
        """
        return self.skills.find(intent) is not None

    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Answer.

        Args:
            intent (str): What the request is about, such as ``chronos_set_reminder``.
            entities (dict): What was said.
            context (dict): Unused.

        Returns:
            dict: The response.
        """
        return self.skills.handle(self, intent, entities or {})


def check_plugin(about: Any, skills: Any) -> str:
    """What is wrong with a plugin.

    Args:
        about (Any): Its ``PLUGIN`` table.
        skills (Any): Its ``SKILLS``.

    Returns:
        str: The mistake, or nothing.
    """
    from core.skills import Skills
    if not isinstance(about, dict) or not isinstance(skills, Skills):
        return "it needs PLUGIN = {...} and SKILLS = Skills(name)"
    if about.get("api") != PLUGIN_API:
        return f"it was written for version {about.get('api')} of the plugin kit and this is {PLUGIN_API}"
    name = str(about.get("name") or "")
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,30}", name) or skills.module != name:
        return "its name must be lower case, and the same in PLUGIN and Skills(...)"
    risk = about.get("risk") or {}
    for i in skills.items:
        if not i.startswith(name + "_"):
            return f"{i} must start with {name}_"
        if risk.get(i) not in ("READ", "WRITE", "EXTERNAL", "DESTRUCTIVE"):
            return f"risk must say for {i} whether it is READ, WRITE, EXTERNAL or DESTRUCTIVE"
    return "" if skills.items else "it has no abilities"


def _plugin(module: Any, file: str, skip: set, memory: Any, ollama_cfg: Optional[dict]) -> Optional[BaseModule]:
    """Take in a file of the plugin kit.

    Args:
        module (Any): The imported file.
        file (str): Its name, for the log.
        skip (set): Names that are taken.
        memory (Any): Mnemosyne.
        ollama_cfg (Optional[dict]): The language model's settings.

    Returns:
        Optional[BaseModule]: The module, or None when something is wrong.
    """
    from core import skills as frame
    from modules.hecate import intent_registry as reg
    about, own = getattr(module, "PLUGIN", None), getattr(module, "SKILLS", None)
    wrong = check_plugin(about, own)
    if not wrong and (str(about["name"]) in skip or any(i in reg.INTENT_MODULE_MAP and reg.INTENT_MODULE_MAP[i] != about["name"] for i in own.items)):
        wrong = "its name or one of its abilities already exists"
    if wrong:
        logger.warning("Plugin %s is skipped: %s.", file, wrong)
        return None
    for i in own.items:
        reg.INTENT_MODULE_MAP[i] = str(about["name"])
        reg._RISK_OVERRIDES[i] = about["risk"][i]
    frame.PLUGINS[:] = [p for p in frame.PLUGINS if p.module != own.module] + [own]
    return Plugin(about, own, memory=memory, ollama_cfg=ollama_cfg)


def _load_skill_class(file_path: Path) -> Any:
    """Import *file_path* as an isolated module and return its Skill class.

    Args:
        file_path (Path): Where the file is.

    Returns:
        Any: The skill class; the imported file itself when it uses the plugin kit; None when it is neither.
    """
    module_name = f"hestia_skill_{file_path.stem}"
    try:
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        if spec is None or spec.loader is None:
            logger.warning("Could not build an import spec for %s.", file_path)
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception:
        logger.exception("Skill file %s raised while importing; skipping.", file_path)
        return None

    skill_cls = getattr(module, _SKILL_CLASS_NAME, None)
    if skill_cls is None and hasattr(module, "PLUGIN"):
        return module
    if skill_cls is None:
        logger.debug(
            "%s defines no top-level `Skill` class; not a skill file.", file_path.name
        )
        return None
    if not (inspect.isclass(skill_cls) and issubclass(skill_cls, BaseModule)):
        logger.warning(
            "%s's `Skill` is not a modules.base.BaseModule subclass; skipping.",
            file_path.name,
        )
        return None
    return skill_cls


def _instantiate(
    skill_cls: type[BaseModule],
    file_path: Path,
    ollama_cfg: Optional[dict],
    memory: Any,
) -> Optional[BaseModule]:
    """Construct *skill_cls*, passing only the kwargs its own `__init__`
    declares.

    Inspecting the signature rather than always passing both keyword
    arguments lets a skill with `def __init__(self):` work without
    raising a TypeError for an unexpected keyword — the whole point of
    keeping the skill contract smaller than a full module's.

    Args:
        skill_cls (type[BaseModule]): The class of the added module.
        file_path (Path): Path of the file to work on.
        ollama_cfg (Optional[dict]): Ollama settings (``model``, ``host``, ``port``).
        memory (Any): Memory engine to use.

    Returns:
        Optional[BaseModule]: The ``BaseModule``. None if ``Exception`` is caught or ``not
            isinstance(instance, BaseModule)``.
    """
    try:
        params = inspect.signature(skill_cls.__init__).parameters
    except (TypeError, ValueError):
        params = {}

    kwargs: dict[str, Any] = {}
    if "ollama_cfg" in params:
        kwargs["ollama_cfg"] = ollama_cfg or {}
    if "memory" in params:
        kwargs["memory"] = memory

    try:
        instance = skill_cls(**kwargs)
    except Exception:
        logger.exception(
            "Skill class %s (from %s) raised during construction; skipping.",
            skill_cls.__name__, file_path.name,
        )
        return None

    if not isinstance(instance, BaseModule):  # pragma: no cover - defensive
        logger.warning(
            "Skill %s (from %s) did not produce a BaseModule instance; skipping.",
            skill_cls.__name__, file_path.name,
        )
        return None
    return instance
