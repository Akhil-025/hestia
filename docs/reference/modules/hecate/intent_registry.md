# modules/hecate/intent_registry.py

[Source](../../../../modules/hecate/intent_registry.py) · [Index](../../README.md)

Single source of truth mapping every canonical, NLU-facing intent name to
the module that owns it.

Why this file exists
---------------------
Before this file existed, "which intents exist and which module handles
them" was encoded independently in at least three places:

  1. core/nlu.py             — _CANONICAL_VALID_INTENTS (fallback whitelist)
  2. config/nlu_prompt.txt   — the "Valid intents:" block fed to the LLM
  3. modules/hecate/engine.py — ~15 separate `if intent in {...}` /
                                 `.startswith("x_")` tiers, one per module
  4. modules/hestia/orchestrator.py — _MODULE_PREFIXES (yet another copy of
                                 the prefix list, used for stripping)

These four copies had already drifted from each other and from what the
modules themselves actually declare in their own `_INTENTS` sets:
  - modules/pluto/engine.py exposes working, tested intents
    ("optimize_portfolio", "backtest_strategy", "forecast_spending",
    "financial_advisor_chat") that were never added to the NLU whitelist —
    meaning a user could never actually reach them by voice or chat.
  - modules/iris/iris_engine.py exposes "iris_analyse" / "iris_query" the
    same way — real, working, but unreachable via classified intent.
  - modules/athena/engine.py exposes "athena_ingest" / "athena_status" the
    same way.

All four are now registered below (see INTENT_MODULE_MAP), closing that
gap. Going forward, adding a new intent to a module means adding ONE line
here — core/nlu.py's whitelist, Hecate's routing table, and the
orchestrator's prefix-stripping all read from this file instead of keeping
their own copy.

config/nlu_prompt.txt is a plain-text prompt fed to the LLM and can't
import Python, so it still needs its own "Valid intents:" listing — but it
should be kept in sync with ALL_INTENTS below by hand (or regenerated from
it) whenever this file changes. core/nlu.py's prompt-parsing is defensive:
if that block and this registry ever disagree, ALL_INTENTS here wins.

## registry_fingerprint

```python
registry_fingerprint() -> str
```

Short, stable hash of the full intent->module mapping.

Order-independent (the map is sorted before hashing) so reordering
entries for readability doesn't look like a breaking change, while any
real addition, removal or reassignment does.

**Returns**

- `str`: The text.

## registry_info

```python
registry_info() -> dict
```

Version metadata for clients and the /health endpoints.

Kept as a plain dict (no dataclass) so it can be returned straight
from FastAPI and the sync API without a serialiser.

**Returns**

- `dict`: A dictionary with ``version``, ``fingerprint``, ``intent_count`` and ``module_count``.

## module_for_intent

```python
module_for_intent(intent: str) -> str | None
```

Return the module name that owns *intent*, or None if unregistered.

**Arguments**

- `intent` (`str`): What the request is about, such as ``chronos_set_reminder``.

**Returns**

- `str | None`: The module name that owns *intent*, or None if unregistered.

## strip_module_prefix

```python
strip_module_prefix(intent: str) -> str
```

Remove a known module prefix from *intent*, if present.

**Arguments**

- `intent` (`str`): What the request is about, such as ``chronos_set_reminder``.

**Returns**

- `str`: The cleaned module prefix.

## canonical_intent

```python
canonical_intent(intent: str) -> str
```

Return the current name of *intent*, following ``config/intent_renames.yaml``.

An intent that moved to another module (``apollo_habit_mood_correlation``
became ``oracle_habit_mood_correlation``) keeps working under its old name.

**Arguments**

- `intent` (`str`): Intent name, old or new.

**Returns**

- `str`: The registered name.

## risk_for

```python
risk_for(intent: str) -> str
```

Risk class for an intent (override table first, then name heuristics).

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `str`: Risk class for an intent (override table first, then name heuristics).
