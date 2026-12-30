# core/policy.py

[Source](../../../core/policy.py) · [Index](../README.md)

One place that decides whether a request may be carried out, and the emergency stop.

Rules are read from ``policy:`` in the config, first match wins. A rule looks at who asks (``role``: owner, device, guest,
agent, job), what kind of request it is (``risk``), which intent or module, and at attributes such as the hour. Without a rule
the built-in limits of each module decide, exactly as before.

    policy:
      rules:
        - {role: guest, risk: [WRITE, EXTERNAL, DESTRUCTIVE], do: deny, why: "Guests can only ask."}
        - {role: agent, module: pluto, risk: [EXTERNAL], do: deny}
        - {intent: "tethys_*", hours: "23-6", do: deny, why: "No laptop changes at night."}

## Stopped

```python
class Stopped(RuntimeError)
```

The emergency stop is on.

## Verdict

```python
class Verdict
```

Whether something may be done.

## _in

```python
_in(value: str, wanted: Any) -> bool
```

Whether a value is among those a rule names.

**Arguments**

- `value` (`str`): The value.
- `wanted` (`Any`): A name, a pattern with ``*``, or a list of them; None matches everything.

**Returns**

- `bool`: True if so.

## _at

```python
_at(hours: Any, hour: int) -> bool
```

Whether an hour lies in a span such as "23-6".

**Arguments**

- `hours` (`Any`): The span, or None for all day.
- `hour` (`int`): The hour, from 0 to 23.

**Returns**

- `bool`: True if so.

## check_rules

```python
check_rules(rules: Any) -> list[str]
```

What is wrong with the rules in a config.

**Arguments**

- `rules` (`Any`): The list.

**Returns**

- `list[str]`: One sentence for each mistake.

## guest_may

```python
guest_may(intent: str) -> bool
```

Whether a guest may use an ability.

**Arguments**

- `intent` (`str`): The ability.

**Returns**

- `bool`: True for the house, the time, the weather and first aid.

## Policy

```python
class Policy
```

The rules and the stop.

### Policy.__init__

```python
__init__(rules: Optional[list]=None, stop_file: str='data/hecate/stopped.json', clock: Callable[[], datetime]=datetime.now) -> None
```

Set the rules.

**Arguments**

- `rules` (`Optional[list]`): From the config; wrong ones make everything but reading refused. Optional.
- `stop_file` (`str`): Remembers the stop across restarts. Defaults to ``'data/hecate/stopped.json'``.
- `clock` (`Callable[[], datetime]`): The time. Defaults to the system's.

### Policy.allows

```python
allows(role: str, intent: str, module: str, risk: str) -> Verdict
```

Decide about a request.

**Arguments**

- `role` (`str`): Who asks.
- `intent` (`str`): What for.
- `module` (`str`): Whose intent it is.
- `risk` (`str`): READ, WRITE, EXTERNAL or DESTRUCTIVE.

**Returns**

- `Verdict`: Whether it may be done, and why not.

### Policy.stopped

```python
stopped() -> bool
```

Whether the stop is on.

**Returns**

- `bool`: True if so.

### Policy.on_stop

```python
on_stop(fn: Callable[[], Any]) -> None
```

Have something halted when the stop is pressed.

**Arguments**

- `fn` (`Callable[[], Any]`): Halts it.

### Policy.stop

```python
stop(who: str='') -> int
```

Halt every agent and job and refuse every change until ``resume``.

**Arguments**

- `who` (`str`): Who pressed it. Defaults to ``''``.

**Returns**

- `int`: How many things were halted.

### Policy.resume

```python
resume() -> bool
```

Let Hestia act again. What was halted stays halted.

**Returns**

- `bool`: Whether it was stopped.
