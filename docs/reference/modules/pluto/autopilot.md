# modules/pluto/autopilot.py

[Source](../../../../modules/pluto/autopilot.py) · [Index](../../README.md)

Autopilot proposals. Pluto looks at your money once a day and *proposes*
plans you can approve or ignore; it never moves money or changes anything
by itself, and a proposal only ever contains steps that the autonomy policy
would still ask about when they run.

What it proposes:

* **Sweep the surplus.** In the first days of a month, when last month's
  budgets ended with money unspent and a savings target is behind, record
  that amount against the target that needs it most (you move the money
  yourself; this keeps the target honest).
* **Bill reminders.** A bill due within five days with no reminder yet gets
  a proposed reminder the day before.
* **Price rises.** A subscription whose latest charge went up gets a
  proposed reminder to review it.

Each proposal is made once (remembered in Pluto's alert log).

## _last_month

```python
_last_month(today: date) -> tuple[str, str]
```

First day of last month and of this month, as ISO dates.

**Arguments**

- `today` (`date`): The day that counts as today.

**Returns**

- `tuple[str, str]`: ``(start, end)`` of last month (end exclusive).

## proposals

```python
proposals(engine: Any, today: date) -> list[dict]
```

Work out what to propose today.

**Arguments**

- `engine` (`Any`): PlutoEngine.
- `today` (`date`): The day that counts as today.

**Returns**

- `list[dict]`: Proposals with ``key`` (for once-only), ``title``, ``why`` and ``steps``.

## run

```python
run(engine: Any, today: date) -> int
```

Make today's new proposals (each only once).

**Arguments**

- `engine` (`Any`): PlutoEngine.
- `today` (`date`): The day that counts as today.

**Returns**

- `int`: How many proposals were made.
