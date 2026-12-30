# core/module_ports.py

[Source](../../../core/module_ports.py) · [Index](../README.md)

The ports a module uses to work with other modules, next to ``events``:

* ``self.queries.ask(module, name, params)``: a read-only question answered
  through the Query Port (``core/query_port.py``).
* ``self.team.ask(strength, topic)``: something this module lacks and another one is good at ("the basics of entropy"). Hecate
  knows who, and asks the next when the first has nothing (``modules/hecate/conductor.py``).
* ``self.actions.request(intent, entities)``: ask for something to be *done*
  by the intent's owner. Hecate turns it into a one-step plan
  (``core/plans.py``). Inside a request the user made, a step the autonomy
  policy lets run alone runs straight away and its reply comes back;
  otherwise the plan is saved as a proposal and waits for the user.

Until the orchestrator binds real ports, modules hold the null versions below,
so a module built on its own (as in tests) still works: queries return their
default and action requests return None.

## NullQueries

```python
class NullQueries
```

Query port used before a module is registered: every answer is the default.

### NullQueries.ask

```python
ask(module: str, name: str, params: Optional[dict]=None, default: Any=None) -> Any
```

Return *default*; nothing is connected yet.

**Arguments**

- `module` (`str`): The module that owns the data.
- `name` (`str`): Query name.
- `params` (`Optional[dict]`): Query parameters. Optional.
- `default` (`Any`): Value to fall back to. Optional.

**Returns**

- `Any`: *default*.

## NullActions

```python
class NullActions
```

Action port used before a module is registered: nothing happens.

### NullActions.request

```python
request(intent: str, entities: Optional[dict]=None, label: str='') -> Optional[dict]
```

Do nothing; nothing is connected yet.

**Arguments**

- `intent` (`str`): Registry intent to run.
- `entities` (`Optional[dict]`): Its entities. Optional.
- `label` (`str`): Short description for previews. Defaults to ``''``.

**Returns**

- `Optional[dict]`: Always None.

### NullActions.propose

```python
propose(title: str, steps: list) -> Optional[str]
```

Do nothing; nothing is connected yet.

**Arguments**

- `title` (`str`): What the plan is for.
- `steps` (`list`): Plan steps.

**Returns**

- `Optional[str]`: Always None.

## NullTeam

```python
class NullTeam
```

Team port used before a module is registered: nobody is there to help.

### NullTeam.ask

```python
ask(strength: str, topic: str) -> str
```

Get nothing; nothing is connected yet.

**Arguments**

- `strength` (`str`): What is lacking.
- `topic` (`str`): The subject.

**Returns**

- `str`: Always empty.

### NullTeam.look

```python
look(request: str) -> str
```

Get nothing; nothing is connected yet.

**Arguments**

- `request` (`str`): A question in plain words.

**Returns**

- `str`: Always empty.

## ModuleTeam

```python
class ModuleTeam
```

A module's way to the strengths of the others, through Hecate.

### ModuleTeam.__init__

```python
__init__(orchestrator: Any, caller: str) -> None
```

Bind to the orchestrator for one calling module.

**Arguments**

- `orchestrator` (`Any`): The orchestrator, which knows Hecate's conductor.
- `caller` (`str`): The module that will be asking.

### ModuleTeam.ask

```python
ask(strength: str, topic: str) -> str
```

Get what another module is good at. Lookups only; never raises.

**Arguments**

- `strength` (`str`): Of ``modules/hecate/strengths.py``, such as ``overview`` or ``money``.
- `topic` (`str`): The subject.

**Returns**

- `str`: The text, or empty when nobody can help.

### ModuleTeam.look

```python
look(request: str) -> str
```

Put a question to Hestia as if you had asked it, and get the answer of whichever module knows. It only looks, never changes.

**Arguments**

- `request` (`str`): Such as "what is on my calendar tomorrow".

**Returns**

- `str`: The answer, or empty when no module has one.

## ModuleQueries

```python
class ModuleQueries
```

A module's read-only window onto other modules.

### ModuleQueries.__init__

```python
__init__(port: Any, caller: str) -> None
```

Bind the shared Query Port to one calling module.

**Arguments**

- `port` (`Any`): The orchestrator's ``QueryPort``.
- `caller` (`str`): The module that will be asking.

### ModuleQueries.ask

```python
ask(module: str, name: str, params: Optional[dict]=None, default: Any=None) -> Any
```

Ask another module a read-only question; never raises.

**Arguments**

- `module` (`str`): The module that owns the data.
- `name` (`str`): Query name.
- `params` (`Optional[dict]`): Query parameters. Optional.
- `default` (`Any`): Returned when the query is unavailable. Optional.

**Returns**

- `Any`: A copy of the answer, or *default*.

## ModuleActions

```python
class ModuleActions
```

A module's way of asking other modules to act, through Hecate's plans.

### ModuleActions.propose

```python
propose(title: str, steps: list) -> Optional[str]
```

Save a plan that waits for the user's go-ahead; nothing runs now.

**Arguments**

- `title` (`str`): What the plan is for.
- `steps` (`list`): Plan steps (dicts with ``intent`` and ``args``).

**Returns**

- `Optional[str]`: The plan id, or None when the plan was refused.

### ModuleActions.__init__

```python
__init__(orchestrator: Any, caller: str) -> None
```

Bind to the orchestrator for one calling module.

**Arguments**

- `orchestrator` (`Any`): The orchestrator, which owns the plan runner.
- `caller` (`str`): The module that will be asking.

### ModuleActions.request

```python
request(intent: str, entities: Optional[dict]=None, label: str='') -> Optional[dict]
```

Ask the owner of *intent* to run it.

**Arguments**

- `intent` (`str`): Registry intent to run.
- `entities` (`Optional[dict]`): Its entities. Optional.
- `label` (`str`): Short description for previews. Defaults to ``''``.

**Returns**

- `Optional[dict]`: The owner's response (``response``, ``data``, ``confidence``) when the step ran now;
  ``{"proposed": plan_id, "response": ...}`` when it must wait for the user; None when the request was
  refused or the step failed.
