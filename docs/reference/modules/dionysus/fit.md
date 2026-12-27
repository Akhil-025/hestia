# modules/dionysus/fit.py

[Source](../../../../modules/dionysus/fit.py) · [Index](../../README.md)

What fits right now. Before suggesting something to do, Dionysus asks the
modules that know: how much free time is left today (Chronos), how much is
left in your fun budgets this month (Pluto), and how rested and in what mood
you are (Apollo). Each answer is read-only and optional; whatever is missing
is simply not used.

The result is a short list of constraints ("about 1 h 30 free tonight",
"₹800 left for eating out", "short on sleep: keep it low-key") that steers
outing plans and suggestions, and a suggested kind of thing to do.

## gather

```python
gather(ask: Callable[..., Any]) -> dict
```

Ask the other modules what constrains a plan right now.

**Arguments**

- `ask` (`Callable[..., Any]`): ``ask(module, name, params, default=)`` (the Query Port).

**Returns**

- `dict`: ``free_minutes``, ``longest_free``, ``budget_left`` (category to amount), ``short_sleep`` and
  ``mood``, each present only when known.

## describe

```python
describe(c: dict, currency: str='₹') -> list[str]
```

Constraints as short phrases.

**Arguments**

- `c` (`dict`): Output of :func:`gather`.
- `currency` (`str`): Currency sign. Defaults to ``"₹"``.

**Returns**

- `list[str]`: Phrases, most limiting first.

## suggest_kind

```python
suggest_kind(c: dict) -> str
```

The kind of thing that fits.

**Arguments**

- `c` (`dict`): Output of :func:`gather`.

**Returns**

- `str`: ``rest``, ``at_home``, ``short_outing`` or ``outing``.

## budget_cap

```python
budget_cap(c: dict) -> Optional[float]
```

The most a plan should cost, from the fun budgets (None when unknown).

**Arguments**

- `c` (`dict`): Output of :func:`gather`.

**Returns**

- `Optional[float]`: The amount left across fun budgets, at least 0.
