# modules/hephaestus/engine.py

[Source](../../../../modules/hephaestus/engine.py) · [Index](../../README.md)

HephaestusEngine: engineering and technology. Design calculations, FEM, CAD, CFD, manufacturing and 3D printing (mech/),
simulation, control, vibration, circuits and drones (skills.py and the files beside it), your code, your programs and
the state of the machine Hestia runs on. The web is Prometheus's.

## HephaestusEngine

```python
class HephaestusEngine(BaseModule)
```

Engineering and technology. Its own intents are in ``_INTENTS``; the deeper abilities are skills (skills.py).

### HephaestusEngine.__init__

```python
__init__(app_map: Optional[dict[str, str]]=None, *, llm: Any=None, repo_review: Optional[dict]=None, repo_roots: Optional[list[str]]=None, engineering: Optional[dict]=None, open_site: Optional[Callable[[str], dict]]=None) -> None
```

Initialise the ``HephaestusEngine``.

**Arguments**

- `app_map` (`Optional[dict[str, str]]`): Optional override/extension of the built-in desktop-app name →
  executable map used by ``open_app``. Merged over the defaults so a deployment only needs to
  specify the apps it wants to add or change (e.g. a user-specific Spotify install path).
- `llm` (`Any`): Object with ``generate(prompt, options=None) -> str`` (``HestiaLLM``) used only for the
  optional code review.
- `repo_review` (`Optional[dict]`): ``{"enabled": bool, "max_chars": int, "max_files": int}``. Off by
  default: a review sends short excerpts of flagged files to the configured model, which the
  plain scan never does.
- `repo_roots` (`Optional[list[str]]`): Optional allow-list of folders ``summarize_repo`` may scan.
  Empty means any folder.
- `engineering` (`Optional[dict]`): Options of the workshop (mech/): folders, tools, costs. Optional.
- `open_site` (`Optional[Callable[[str], dict]]`): Opens a web address, for "open google.com" when it arrives as
  a program to start; main.py hands in Prometheus. Optional.

### HephaestusEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Return whether this module handles *intent*.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True if this module handles *intent*, otherwise False.

### HephaestusEngine.query_calculation_review

```python
query_calculation_review(params: dict) -> dict
```

Separates values that meet their tolerance from those that don't.

**Arguments**

- `params` (`dict`): What to ask about.

**Returns**

- `dict`: A state, the time and the values.

### HephaestusEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Dispatch an intent to its handler. Never raises.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HephaestusEngine.inbox_items

```python
inbox_items() -> list[dict]
```

A nearly full disk. Read-only.

**Returns**

- `list[dict]`: A nearly full disk.

### HephaestusEngine.get_context

```python
get_context() -> dict
```

What other parts may know about this module.

**Returns**

- `dict`: A dictionary with ``hephaestus_available``.

### HephaestusEngine._dispatch

```python
_dispatch(intent: str, entities: dict) -> dict
```

Route a validated intent to its handler.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HephaestusEngine._engineering

```python
_engineering(intent: str, entities: dict) -> dict
```

The engineering workshop (modules/hephaestus/mech). Built on first use: it imports numpy.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HephaestusEngine._analyse_object

```python
_analyse_object(entities: dict) -> dict
```

Everything about the object in the last photo Iris identified; corrections in the request are applied
first ("it's 6 mm thick and 7075").

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HephaestusEngine._system_status

```python
_system_status(entities: dict) -> dict
```

Say how the computer is doing.

Say, for example: "how is my computer doing".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HephaestusEngine._port_check

```python
_port_check(entities: dict) -> dict
```

Say whether a port is open and what uses it.

Say, for example: "is port 5432 open".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HephaestusEngine._repo_health

```python
_repo_health(entities: dict) -> dict
```

Say how a repository is.

Say, for example: "how is my repo ~/code/hestia doing".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HephaestusEngine._large_files

```python
_large_files(entities: dict) -> dict
```

Say which files take the most space.

Say, for example: "what's using space in ~/Downloads" or "what's using space in my
downloads".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HephaestusEngine._dev_tool

```python
_dev_tool(entities: dict) -> dict
```

Do a small job for programmers, such as hashing or formatting.

Say, for example: "base64 decode aGVsbG8=" or "base64 encode hello world".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HephaestusEngine._explain_error

```python
_explain_error(entities: dict) -> dict
```

Answer requests such as "what does this error mean: ModuleNotFoundError: No module named
'yaml'".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HephaestusEngine._allowed_path

```python
_allowed_path(raw: str) -> tuple[Optional[str], Optional[dict]]
```

Resolve a folder the user named; (path, None) or (None, error reply). Same rule as summarize_repo:
inside repo_roots when those are configured.

**Arguments**

- `raw` (`str`): The path as you said it.

**Returns**

- `tuple[Optional[str], Optional[dict]]`: A folder the user named.

### HephaestusEngine._open_app

```python
_open_app(entities: dict) -> dict
```

Launch a native desktop application by name (not browser automation).

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HephaestusEngine._summarize_repo

```python
_summarize_repo(entities: dict) -> dict
```

Read a code project and sum up its languages, size and structure.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HephaestusEngine._review_repo

```python
_review_repo(path: str, summary: dict, text: str) -> dict
```

Add a local-model review to the scan. Opt-in twice: the
``repo_review.enabled`` setting and ``review`` in the request. Any
reason it can't run is said out loud and the scan is still returned.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `summary` (`dict`): What was found out about the project.
- `text` (`str`): The text to work on.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _launch_app

```python
_launch_app(target: str) -> None
```

Launch a native application by executable name or path.

Windows: relies on PATH resolution (``os.startfile`` / bare exe name
via Popen) so a name like ``"chrome.exe"`` works without a hardcoded
absolute path as long as it's on PATH; a full path works too.
macOS/Linux: falls back to ``open``/``xdg-open`` respectively, since
the default app map is Windows-oriented (this repo runs on Windows —
see main.py — but the fallback keeps this module importable/testable
elsewhere).

**Arguments**

- `target` (`str`): The target to act on.

**Raises**

- `FileNotFoundError`: If the executable cannot be found.

## _looks_like_url

```python
_looks_like_url(value: str) -> bool
```

Return True if *value* plausibly represents a URL.

Accepts:
- Strings starting with ``http://`` or ``https://``
- Strings starting with ``www.``
- Strings containing a dot followed by a known TLD token
  (lightweight heuristic, not RFC-compliant)

**Arguments**

- `value` (`str`): The value.

**Returns**

- `bool`: True if *value* plausibly represents a URL, otherwise False.
