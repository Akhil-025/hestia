# core/autonomy.py

[Source](../../../core/autonomy.py) · [Index](../README.md)

How much a module may do on its own, per intent.

====  ==============  =================================================
Lvl   Name            Meaning
====  ==============  =================================================
L0    Suggest         Show the idea, do nothing
L1    Confirm         Prepare everything, wait for the user's yes
L2    Act and tell    Do it, then notify with an undo
L3    Silent          Do it, with a log entry only
====  ==============  =================================================

Defaults come from the intent registry's risk classes (READ, WRITE, EXTERNAL,
DESTRUCTIVE). The user can raise or lower a level; a module can only *propose*
a raise. Hard ceilings are written here in code, not config, so no settings
file can lift them:

* Anything DESTRUCTIVE or EXTERNAL (deleting data, sending mail, calling an
  outside service that changes something) never goes above L1.
* Anything that moves money, trades or buys never goes above L1.

The trust ledger records how the user reacted to each autonomous action
(accepted, ignored, undone, rejected). After enough accepted actions in a row an
intent becomes *eligible* for a higher level; it is still only raised when the
user says so.

## Level

```python
class Level(IntEnum)
```

Autonomy levels, from most to least cautious.

### Level.label

```python
label() -> str
```

Readable name of the level.

**Returns**

- `str`: Such as ``"L1 confirm"``.

## PolicyError

```python
class PolicyError(ValueError)
```

Raised when a level above an intent's hard ceiling is requested.

## risk_of

```python
risk_of(intent: str) -> Optional[str]
```

Return the registry risk class of *intent*.

**Arguments**

- `intent` (`str`): Registry intent name.

**Returns**

- `Optional[str]`: ``READ``, ``WRITE``, ``EXTERNAL`` or ``DESTRUCTIVE``, or None for an unknown intent.

## default_level

```python
default_level(intent: str) -> Level
```

Return the level an intent starts at.

**Arguments**

- `intent` (`str`): Registry intent name.

**Returns**

- `Level`: SILENT for reads, ACT_AND_TELL for local writes, CONFIRM for external or destructive actions,
  SUGGEST for anything unknown. Never above the intent's ceiling.

## ceiling

```python
ceiling(intent: str) -> Level
```

Return the highest level *intent* may ever have. This is a hard limit.

**Arguments**

- `intent` (`str`): Registry intent name.

**Returns**

- `Level`: CONFIRM for destructive, external, money-moving and message-sending intents; SILENT otherwise.

## AutonomyPolicy

```python
class AutonomyPolicy
```

The user's chosen levels plus the trust ledger, persisted as JSON.

### AutonomyPolicy.__init__

```python
__init__(path: Optional[Path]=None, clock=time.time) -> None
```

Load the policy from *path* (in memory only when None).

**Arguments**

- `path` (`Optional[Path]`): JSON file to keep the policy in. Optional.
- `clock`: Clock function returning the current time. Defaults to ``time.time``.

### AutonomyPolicy._load

```python
_load() -> None
```

Read the policy file if there is one; a bad file is logged and ignored.

### AutonomyPolicy._save

```python
_save() -> None
```

Write the policy file atomically (no-op when the policy is in memory only).

### AutonomyPolicy.level_for

```python
level_for(intent: str) -> Level
```

Return the level *intent* currently runs at.

**Arguments**

- `intent` (`str`): Registry intent name.

**Returns**

- `Level`: The user's chosen level, or the default, never above the ceiling.

### AutonomyPolicy.grant

```python
grant(intent: str, level: Level) -> Level
```

Set *intent*'s level. Only the user may call this.

**Arguments**

- `intent` (`str`): Registry intent name.
- `level` (`Level`): The level wanted.

**Returns**

- `Level`: The level now in force.

**Raises**

- `PolicyError`: If *level* is above the intent's hard ceiling.

### AutonomyPolicy.reset

```python
reset(intent: str) -> Level
```

Forget the user's choice for *intent* and go back to the default.

**Arguments**

- `intent` (`str`): Registry intent name.

**Returns**

- `Level`: The default level now in force.

### AutonomyPolicy.needs_confirmation

```python
needs_confirmation(intent: str) -> bool
```

Return whether *intent* must wait for the user's yes.

**Arguments**

- `intent` (`str`): Registry intent name.

**Returns**

- `bool`: True at L0 and L1, otherwise False.

### AutonomyPolicy.record

```python
record(intent: str, outcome: str, note: str='') -> None
```

Record how the user reacted to an action Hestia took or proposed.

**Arguments**

- `intent` (`str`): Registry intent name.
- `outcome` (`str`): ``accepted``, ``ignored``, ``undone`` or ``rejected``.
- `note` (`str`): Free-text detail. Defaults to ``''``.

**Raises**

- `ValueError`: If ``outcome not in OUTCOMES``.

### AutonomyPolicy.acceptance_streak

```python
acceptance_streak(intent: str) -> int
```

Return how many of the latest outcomes for *intent* in a row were accepted.

**Arguments**

- `intent` (`str`): Registry intent name.

**Returns**

- `int`: The current run of accepted outcomes.

### AutonomyPolicy.acceptance_rate

```python
acceptance_rate(intent: Optional[str]=None) -> Optional[float]
```

Return the share of recorded outcomes that were accepted.

**Arguments**

- `intent` (`Optional[str]`): One intent, or every intent when omitted. Optional.

**Returns**

- `Optional[float]`: Between 0 and 1, or None when nothing is recorded.

### AutonomyPolicy.known_intents

```python
known_intents() -> list[str]
```

Intents you have set a level for or that have a trust record.

**Returns**

- `list[str]`: Sorted intent names.

### AutonomyPolicy.chosen_level

```python
chosen_level(intent: str) -> Optional[Level]
```

The level you chose for *intent*, if you chose one.

**Arguments**

- `intent` (`str`): Registry intent name.

**Returns**

- `Optional[Level]`: The chosen level, or None when it is at its default.

### AutonomyPolicy.upgrade_candidate

```python
upgrade_candidate(intent: str) -> Optional[Level]
```

Return the next level *intent* has earned, if any. Nothing is changed.

**Arguments**

- `intent` (`str`): Registry intent name.

**Returns**

- `Optional[Level]`: One level up, when the acceptance streak is long enough and the ceiling allows it;
  otherwise None.
