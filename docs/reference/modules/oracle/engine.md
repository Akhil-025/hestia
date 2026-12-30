# modules/oracle/engine.py

[Source](../../../../modules/oracle/engine.py) · [Index](../../README.md)

The Oracle: the only place where data from several modules is combined. It
answers "what is likely to happen" and "what goes with what" across domains;
everything inside one domain stays with that domain's module.

Rules it keeps:

* **Read-only.** It reads other modules only through the Query Port and never
  writes their data. Its own database holds progress snapshots, forecasts and
  insights.
* **Evidence and honesty.** Every insight names the stores and dates it used.
  Forecasts are ranges with a confidence, never a single date, and a
  correlation is always called a correlation.
* **No advice on health or money.** It states a risk and leaves the decision to
  the module that owns it (a burnout risk goes to Dionysus as an event, which
  may *propose* a recharge break).
* **Opt-in for sensitive signals.** Health data is used only while
  ``oracle.use_health`` is on (default on, for questions you ask), spending
  patterns only when ``oracle.use_spending`` is on (default off). Bill due
  dates (not amounts) count as calendar facts and are used unless
  ``oracle.use_bill_dates`` is off.

Calibration: each pace forecast is recorded; when the goal reaches 100% the
actual date is recorded too, and the Oracle reports its own accuracy. A
forecast kind that keeps missing is shown as low confidence.

## _ok

```python
_ok(response: str, data: Optional[dict]=None, confidence: float=0.9) -> dict
```

Build a successful response.

**Arguments**

- `response` (`str`): Reply text.
- `data` (`Optional[dict]`): Structured data. Optional.
- `confidence` (`float`): Confidence of the answer. Defaults to ``0.9``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## OracleEngine

```python
class OracleEngine(BaseModule)
```

Cross-domain foresight: collisions, pace forecasts, correlations, burnout risk and the weekly report.

### OracleEngine.__init__

```python
__init__(store: Optional[OracleStore]=None, config: Optional[dict]=None, clock=lambda: datetime.now(timezone.utc)) -> None
```

Create the Oracle.

**Arguments**

- `store` (`Optional[OracleStore]`): Where snapshots, forecasts and insights are kept; in memory when omitted.
  Optional.
- `config` (`Optional[dict]`): The ``oracle`` settings (``use_health``, ``use_spending``, ``use_bill_dates``,
  ``min_sample``, ``weekly_weekday``, ``timezone``). Optional.
- `clock`: Function returning the current aware time. Defaults to UTC now.

### OracleEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Return whether this module handles *intent*.

**Arguments**

- `intent` (`str`): Intent name, with or without the ``oracle_`` prefix.

**Returns**

- `bool`: True if this module handles *intent*, otherwise False.

### OracleEngine._canon

```python
_canon(intent: str) -> str
```

Strip the ``oracle_`` prefix.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `str`: The bare intent.

### OracleEngine.query_schedule_risk

```python
query_schedule_risk(params: dict) -> dict
```

Crowded weeks and recorded finish ranges, or that there is too little history.

**Arguments**

- `params` (`dict`): What to ask about.

**Returns**

- `dict`: A state, the time and the values.

### OracleEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Answer an Oracle request.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OracleEngine.get_context

```python
get_context() -> dict
```

Recent insights, for the prompt context.

**Returns**

- `dict`: ``recent_insights`` with up to three texts.

### OracleEngine._today

```python
_today() -> date
```

Today's date where you are, matching habit and mood dates.

**Returns**

- `date`: Today's date where you are, matching habit and mood dates.

### OracleEngine._flag

```python
_flag(key: str, default: bool) -> bool
```

Read an on/off setting.

**Arguments**

- `key` (`str`): Setting name.
- `default` (`bool`): Value when it isn't set.

**Returns**

- `bool`: The setting.

### OracleEngine._min_sample

```python
_min_sample(entities: dict) -> int
```

Smallest number of high- and low-mood days needed to compare a habit.

**Arguments**

- `entities` (`dict`): May hold ``min_sample``.

**Returns**

- `int`: At least 2.

### OracleEngine._habit_mood_correlation

```python
_habit_mood_correlation(entities: dict) -> dict
```

How often each habit was kept on high-mood versus low-mood days (Artemis habits, Apollo mood).

Say, for example: "which habits help my mood".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OracleEngine.burnout_risk

```python
burnout_risk() -> dict[str, Any]
```

Combine Apollo's health signals with habit drops and (opt-in) spending into one risk level.

**Returns**

- `dict[str, Any]`: ``level`` (None, ``low``, ``watch`` or ``elevated``), ``signals``, ``sources`` and
  ``evidence``.

### OracleEngine._burnout_risk

```python
_burnout_risk(entities: dict) -> dict
```

Answer "am I heading for burnout?" across health, habits and (opt-in) spending.

Say, for example: "am I heading for burnout across everything".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OracleEngine.collisions

```python
collisions(horizon: int=_HORIZON_DAYS) -> list[dict]
```

Find weeks where deadlines, bills and busy days from different modules land together.

**Arguments**

- `horizon` (`int`): Days ahead to look. Defaults to ``_HORIZON_DAYS``.

**Returns**

- `list[dict]`: One dict per crowded week: ``week`` (Monday's ISO date), ``items`` (each with ``domain``,
  ``day`` and ``text``) and ``domains``.

### OracleEngine._collisions

```python
_collisions(entities: dict) -> dict
```

Answer "what's going to pile up?".

Say, for example: "what is going to pile up in the next two weeks".

**Arguments**

- `entities` (`dict`): May hold ``days`` (how far ahead).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OracleEngine.pace_forecasts

```python
pace_forecasts() -> list[dict]
```

Forecast when each active goal will be finished at its current pace.

Progress is snapshotted daily; the pace comes from the snapshots (or from
the goal's start date when there is only one). Each forecast is a range
and is recorded for calibration. A goal at 100% resolves its forecasts.

**Returns**

- `list[dict]`: Per goal: ``goal``, ``progress``, ``due``, ``predicted``, ``low``, ``high``, ``late_days``
  and ``confidence`` (``low``, ``medium`` or ``high``).

### OracleEngine._pace_forecast

```python
_pace_forecast(entities: dict) -> dict
```

Answer "will I finish on time?".

Say, for example: "will I finish my thesis on time at this pace".

**Arguments**

- `entities` (`dict`): May hold ``goal`` to forecast one goal only.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OracleEngine._pace_mean_error

```python
_pace_mean_error() -> Optional[float]
```

Mean absolute miss, in days, of resolved pace forecasts.

**Returns**

- `Optional[float]`: The mean, or None with no resolved forecasts.

### OracleEngine._calibration

```python
_calibration(entities: dict) -> dict
```

Report how accurate the Oracle's own forecasts have been.

Say, for example: "how accurate have your forecasts been".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OracleEngine.weekly_foresight

```python
weekly_foresight() -> list[dict]
```

The top risks and opportunities for the next two weeks, each with evidence and a next step.

**Returns**

- `list[dict]`: Up to five items with ``kind``, ``text``, ``next_step`` and ``evidence``; each is also saved
  and announced as an ``insight.created`` event.

### OracleEngine._weekly_foresight

```python
_weekly_foresight(entities: dict) -> dict
```

Answer "what should I watch out for in the next two weeks?".

Say, for example: "what should I watch out for in the next two weeks".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OracleEngine.run_background_jobs

```python
run_background_jobs(now: Optional[float]=None) -> dict
```

Snapshot goal progress daily and publish the weekly foresight once a week.

**Arguments**

- `now` (`Optional[float]`): Current time as a Unix timestamp. Optional.

**Returns**

- `dict`: What ran, such as ``{"pace": 2, "foresight": 3}``.
