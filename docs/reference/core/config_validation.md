# core/config_validation.py

[Source](../../../core/config_validation.py) · [Index](../README.md)

Fail-fast validation for ``config/laptop_config.yaml``.

Why this exists
---------------
Before this, a malformed or partially-filled config didn't fail at
startup — it failed *deep inside a module*, minutes later, in a form that
didn't name the config key responsible. Concretely:

  - ``ollama.port: "11434"`` (a string, because YAML quoting is easy to get
    wrong) surfaced as a connection error from ``core/ollama_client.py``,
    not as "port must be an integer".
  - a missing ``database.path`` surfaced as an sqlite3 error about an empty
    filename from whichever module happened to touch the DB first.
  - ``webui.enabled: "false"`` (the *string* "false", which is truthy in
    Python) silently started the web UI anyway.

The validator is intentionally conservative: it checks the keys Hestia
genuinely cannot run without, plus the *types* of widely-used optional
keys, and otherwise stays out of the way. Unknown keys are allowed (they
may belong to a module added later) but reported as warnings, which is how
typos like ``databse:`` get caught.

Design notes
------------
- Returns a report instead of raising, so callers choose the policy:
  ``main.py`` raises on errors at startup, while ``--dry-run`` and the
  tests just print them.
- Every message names the offending key path (``ollama.port``), the
  problem, and what was expected — that's the entire point of failing here
  rather than later.

## ValidationReport

```python
class ValidationReport
```

Outcome of validating a config mapping.

### ValidationReport.ok

```python
ok() -> bool
```

Whether the config has no errors.

**Returns**

- `bool`: True if the config has no errors, otherwise False.

### ValidationReport.format

```python
format() -> str
```

Multi-line, human-readable summary suitable for a log or stderr.

**Returns**

- `str`: The formatted text.

## ConfigError

```python
class ConfigError(ValueError)
```

Raised by :func:`validate_or_raise` when the config is unusable.

## _lookup

```python
_lookup(cfg: dict[str, Any], dotted: str) -> tuple[bool, Any]
```

Resolve a dotted key path.

Returns ``(found, value)``. ``found`` is False if any segment is
missing, which is how "required key absent" is distinguished from
"key present but set to null".

**Arguments**

- `cfg` (`dict[str, Any]`): Configuration mapping.
- `dotted` (`str`): The setting's place, such as ``voice.wake_word``.

**Returns**

- `tuple[bool, Any]`: A dotted key path.

## _type_name

```python
_type_name(types: Iterable[type]) -> str
```

Write allowed types as a phrase such as "int or float".

**Arguments**

- `types` (`Iterable[type]`): The types that are allowed.

**Returns**

- `str`: The finished text.

## validate_config

```python
validate_config(cfg: Any) -> ValidationReport
```

Validate a loaded config mapping and return a :class:`ValidationReport`.

Never raises — callers decide whether a given error is fatal.

**Arguments**

- `cfg` (`Any`): Configuration mapping.

**Returns**

- `ValidationReport`: The ``ValidationReport``.

## validate_or_raise

```python
validate_or_raise(cfg: Any, source: str='config') -> ValidationReport
```

Validate *cfg*, raising :class:`ConfigError` on any error.

This is what ``main._load_config`` calls, so a bad config fails at
startup with every problem listed at once, rather than one-at-a-time
over successive restarts.

**Arguments**

- `cfg` (`Any`): The settings.
- `source` (`str`): Where the data came from. Defaults to ``'config'``.

**Returns**

- `ValidationReport`: The ``ValidationReport``.

**Raises**

- `ConfigError`: If ``not report.ok``.
