# core/module_loader.py

[Source](../../../core/module_loader.py) · [Index](../README.md)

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

## discover_skills

```python
discover_skills(directory: str | Path | None=_DEFAULT_SKILLS_DIR, *, ollama_cfg: Optional[dict]=None, memory: Any=None, skip_names: Iterable[str]=()) -> list[BaseModule]
```

Import every `*.py` file directly under *directory*, instantiate its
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

**Arguments**

- `directory` (`str | Path | None`): The folder. Defaults to ``_DEFAULT_SKILLS_DIR``.
- `ollama_cfg` (`Optional[dict]`): Ollama settings (``model``, ``host``, ``port``). Optional.
- `memory` (`Any`): Memory engine to use. Optional.
- `skip_names` (`Iterable[str]`): Whether to skip names. Defaults to ``()``.

**Returns**

- `list[BaseModule]`: The entries, each a ``BaseModule``.

## Plugin

```python
class Plugin(BaseModule)
```

A file of the plugin kit as a module.

### Plugin.__init__

```python
__init__(about: dict, skills: Any, *, memory: Any=None, ollama_cfg: Optional[dict]=None) -> None
```

Wrap it.

**Arguments**

- `about` (`dict`): Its ``PLUGIN`` table.
- `skills` (`Any`): Its ``SKILLS``.
- `memory` (`Any`): Mnemosyne, for the plugin to use. Optional.
- `ollama_cfg` (`Optional[dict]`): The language model's settings. Optional.

### Plugin.can_handle

```python
can_handle(intent: str) -> bool
```

Whether an intent is this plugin's.

**Arguments**

- `intent` (`str`): What the request is about, such as ``chronos_set_reminder``.

**Returns**

- `bool`: True if so.

### Plugin.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Answer.

**Arguments**

- `intent` (`str`): What the request is about, such as ``chronos_set_reminder``.
- `entities` (`dict`): What was said.
- `context` (`dict`): Unused.

**Returns**

- `dict`: The response.

## check_plugin

```python
check_plugin(about: Any, skills: Any) -> str
```

What is wrong with a plugin.

**Arguments**

- `about` (`Any`): Its ``PLUGIN`` table.
- `skills` (`Any`): Its ``SKILLS``.

**Returns**

- `str`: The mistake, or nothing.

## _plugin

```python
_plugin(module: Any, file: str, skip: set, memory: Any, ollama_cfg: Optional[dict]) -> Optional[BaseModule]
```

Take in a file of the plugin kit.

**Arguments**

- `module` (`Any`): The imported file.
- `file` (`str`): Its name, for the log.
- `skip` (`set`): Names that are taken.
- `memory` (`Any`): Mnemosyne.
- `ollama_cfg` (`Optional[dict]`): The language model's settings.

**Returns**

- `Optional[BaseModule]`: The module, or None when something is wrong.

## _load_skill_class

```python
_load_skill_class(file_path: Path) -> Any
```

Import *file_path* as an isolated module and return its Skill class.

**Arguments**

- `file_path` (`Path`): Where the file is.

**Returns**

- `Any`: The skill class; the imported file itself when it uses the plugin kit; None when it is neither.

## _instantiate

```python
_instantiate(skill_cls: type[BaseModule], file_path: Path, ollama_cfg: Optional[dict], memory: Any) -> Optional[BaseModule]
```

Construct *skill_cls*, passing only the kwargs its own `__init__`
declares.

Inspecting the signature rather than always passing both keyword
arguments lets a skill with `def __init__(self):` work without
raising a TypeError for an unexpected keyword — the whole point of
keeping the skill contract smaller than a full module's.

**Arguments**

- `skill_cls` (`type[BaseModule]`): The class of the added module.
- `file_path` (`Path`): Path of the file to work on.
- `ollama_cfg` (`Optional[dict]`): Ollama settings (``model``, ``host``, ``port``).
- `memory` (`Any`): Memory engine to use.

**Returns**

- `Optional[BaseModule]`: The ``BaseModule``. None if ``Exception`` is caught or ``not
  isinstance(instance, BaseModule)``.
