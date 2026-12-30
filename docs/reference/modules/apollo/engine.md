# modules/apollo/engine.py

[Source](../../../../modules/apollo/engine.py) · [Index](../../README.md)

ApolloEngine: personal health tracking module for workouts, sleep, mood,
weight, hydration, and health goals — plus AI-generated feedback and
health summaries.

Design notes
------------
- All LLM calls are isolated in a single helper that raises a typed
  exception on failure; handlers catch it and fall back to a static
  response so the user always gets an answer.
- DB calls are wrapped per-handler so a storage failure returns a clear
  error without crashing the orchestrator.
- Validation (duration, hours, mood, weight, water, goal targets) is
  handled by pure module-level helpers that are independently testable.
- Sleep quality thresholds and comment strings are module-level constants
  so they can be audited and adjusted without touching business logic.
- Weight is always persisted in kg (ApolloDB.log_weight expects kg); the
  engine converts lb -> kg on the way in and back to the user's stated
  unit on the way out, so unit handling lives in exactly one place.
- track_sleep/log_weight/log_water share one disambiguation pattern:
  the NLU maps both "I did X" (a log) and "how's my X?" (a query) to the
  same intent with no separate query intent, so each handler checks for a
  missing value + question-like phrasing before asking the user to
  repeat data they weren't offering in the first place.
- Every public method conforms to the BaseModule response contract:
  {response: str, data: dict, confidence: float}.

## OllamaConfig

```python
class OllamaConfig
```

Ollama config record.

### OllamaConfig.from_dict

```python
from_dict(cfg: dict[str, Any]) -> 'OllamaConfig'
```

Build an instance from dict.

**Arguments**

- `cfg` (`dict[str, Any]`): Configuration mapping.

**Returns**

- `'OllamaConfig'`: An instance from dict.

## ApolloError

```python
class ApolloError(Exception)
```

Base exception for ApolloEngine failures.

## LLMError

```python
class LLMError(ApolloError)
```

Raised when the LLM returns an empty or invalid response.

## StorageError

```python
class StorageError(ApolloError)
```

Raised when a database operation fails.

## ApolloEngine

```python
class ApolloEngine(BaseModule)
```

Personal health tracking module.

Tracks workouts, sleep, and mood; generates AI-powered summaries and
feedback via a local Ollama LLM.

Parameters
----------
ollama_cfg:
    Dict with optional keys ``model``, ``host``, ``port``.
db_path:
    Override the default SQLite database path (useful in tests).

### ApolloEngine.__init__

```python
__init__(ollama_cfg: Optional[dict[str, Any]]=None, db_path: Optional[Path]=None, llm: Optional[Any]=None, config: Optional[dict[str, Any]]=None) -> None
```

Initialise the ``ApolloEngine``.

**Arguments**

- `ollama_cfg` (`Optional[dict[str, Any]]`): Dict with optional keys ``model``, ``host``, ``port``.
- `db_path` (`Optional[Path]`): Override the default SQLite database path (useful in tests).
- `llm` (`Optional[Any]`): Language-model client. Optional.
- `config` (`Optional[dict[str, Any]]`): Configuration mapping. Optional.

### ApolloEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Return whether this module handles *intent*.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True if this module handles *intent*, otherwise False.

### ApolloEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Dispatch an intent to the appropriate handler.

Never raises; all errors produce a graceful response dict.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine.daily_score_parts

```python
daily_score_parts() -> list[dict]
```

Water so far today against the pace needed to reach the goal by bedtime (so the score is
fair at 10am, not just at night). Nothing about weight or mood: those stay out of any score.

**Returns**

- `list[dict]`: Water so far today against the pace needed to reach the goal by bedtime (so
  the score is fair at 10am, not just at night).

### ApolloEngine.get_context

```python
get_context() -> dict
```

Return a lightweight health context for NLU enrichment.

**Returns**

- `dict`: A dictionary with ``apollo_workouts_this_week``, ``apollo_avg_sleep``,
  ``apollo_recent_moods``, ``apollo_workout_streak``, ``apollo_latest_weight_kg``,
  ``apollo_water_today_ml`` and ``apollo_active_goals``.

### ApolloEngine._dispatch

```python
_dispatch(intent: str, entities: dict) -> dict
```

Route *intent* to the handler that answers it.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine.attach_artemis

```python
attach_artemis(artemis: Any) -> None
```

Kept so older wiring still runs; it does nothing.

Insights that combine habits with health (habit vs mood, cross-domain
burnout risk) belong to the Oracle, so Apollo keeps no reference to Artemis.

**Arguments**

- `artemis` (`Any`): Ignored.

### ApolloEngine.attach_pluto

```python
attach_pluto(pluto: Any) -> None
```

Kept so older wiring still runs; it does nothing.

Spending signals are combined with health by the Oracle (opt-in), so
Apollo keeps no reference to Pluto.

**Arguments**

- `pluto` (`Any`): Ignored.

### ApolloEngine._cfg_section

```python
_cfg_section(name: str) -> dict
```

Read a section of Apollo's settings.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `dict`: A section of Apollo's settings.

### ApolloEngine._now

```python
_now(now: Optional[datetime]=None) -> datetime
```

The present time in your time zone.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `datetime`: The present time in your time zone.

### ApolloEngine._profile

```python
_profile() -> dict
```

Your health profile; empty when there is none.

**Returns**

- `dict`: Your health profile; empty when there is none.

### ApolloEngine._weight_unit

```python
_weight_unit() -> str
```

The unit in which you want weights.

**Returns**

- `str`: The unit in which you want weights.

### ApolloEngine._water_today

```python
_water_today() -> int
```

Water logged since midnight where you are (the database stores UTC).

**Returns**

- `int`: Millilitres.

### ApolloEngine._water_unit

```python
_water_unit() -> str
```

The unit in which you want water.

**Returns**

- `str`: The unit in which you want water.

### ApolloEngine._min_sample

```python
_min_sample(entities: Optional[dict]=None) -> int
```

How many days are needed on each side before two kinds of days are compared.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `int`: How many days are needed on each side before two kinds of days are compared.

### ApolloEngine._days_of

```python
_days_of(rows: list[dict], start: date, end: date) -> list[tuple[date, dict]]
```

Keep the records of a period, each with its local day.

**Arguments**

- `rows` (`list[dict]`): Database rows.
- `start` (`date`): Start of the range.
- `end` (`date`): End of the range.

**Returns**

- `list[tuple[date, dict]]`: The entries, each a ``tuple``.

### ApolloEngine._water_by_day

```python
_water_by_day(days: int) -> dict[date, float]
```

Add up the water of each day.

**Arguments**

- `days` (`int`): Number of days.

**Returns**

- `dict[date, float]`: The water of each day.

### ApolloEngine._meals_on

```python
_meals_on(day: date) -> list[dict]
```

The meals of one day.

**Arguments**

- `day` (`date`): The day to use.

**Returns**

- `list[dict]`: The meals of one day.

### ApolloEngine._set_units

```python
_set_units(entities: dict) -> dict
```

Answer requests such as "switch me to pounds".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._sleep_times

```python
_sleep_times(entities: dict, raw_query: str) -> tuple[Optional[str], Optional[str]]
```

Read when you went to bed and got up.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw_query` (`str`): Your own words.

**Returns**

- `tuple[Optional[str], Optional[str]]`: In this order: ``bed`` and ``wake``.

### ApolloEngine._sleep_scores

```python
_sleep_scores(rows_asc: list[dict]) -> list[dict[str, Any]]
```

Score each night; consistency uses the night and up to 6 before it.

**Arguments**

- `rows_asc` (`list[dict]`): The nights, the oldest first.

**Returns**

- `list[dict[str, Any]]`: The entries, each a ``dict``.

### ApolloEngine._score_latest

```python
_score_latest(rows_asc: list[dict]) -> Optional[dict[str, Any]]
```

Rate the last night from 0 to 100.

**Arguments**

- `rows_asc` (`list[dict]`): The nights, the oldest first.

**Returns**

- `Optional[dict[str, Any]]`: The computed latest.

### ApolloEngine._get_sleep_quality

```python
_get_sleep_quality(entities: dict) -> dict
```

Say how well you slept lately.

Say, for example: "what's my sleep score".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._get_correlations

```python
_get_correlations(entities: dict, now: Optional[datetime]=None) -> dict
```

Say what goes together: mood with sleep, training and more.

Say, for example: "does sleep affect my mood" or "do I feel better on workout days".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._compare_line

```python
_compare_line(res: dict, name_a: str, name_b: str, title: str, n_min: int) -> str
```

Say in one line how two kinds of days compare, or that there are too few of them.

**Arguments**

- `res` (`dict`): What was worked out.
- `name_a` (`str`): The first one's name.
- `name_b` (`str`): The second one's name.
- `title` (`str`): Title text.
- `n_min` (`int`): Number of min.

**Returns**

- `str`: The finished text.

### ApolloEngine._get_workout_streaks

```python
_get_workout_streaks(entities: dict, now: Optional[datetime]=None) -> dict
```

Say how long you have kept up your training.

Say, for example: "what are my workout streaks".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._log_meal

```python
_log_meal(entities: dict, now: Optional[datetime]=None) -> dict
```

Answer requests such as "log a meal: dal and rice 450 kcal".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._lookup_per_100g

```python
_lookup_per_100g(name: str) -> Optional[dict[str, Any]]
```

Look up a food's calories and protein per 100 g.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Optional[dict[str, Any]]`: A dictionary with ``kcal`` and ``protein``. None when there is
  nothing to give.

### ApolloEngine._get_meal_summary

```python
_get_meal_summary(entities: dict, now: Optional[datetime]=None) -> dict
```

Say what you ate today, with energy and protein.

Say, for example: "how many calories have I had today".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._hydration_snapshot

```python
_hydration_snapshot(now: Optional[datetime]=None) -> dict[str, Any]
```

Work out how today's drinking stands against the goal at this hour.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict[str, Any]`: How today's drinking stands against the goal at this hour.

### ApolloEngine._hydration_status

```python
_hydration_status(entities: dict, now: Optional[datetime]=None) -> dict
```

Say how much you drank today and what is missing.

Say, for example: "am I drinking enough water".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine.check_hydration_nudge

```python
check_hydration_nudge(now: Optional[datetime]=None) -> Optional[str]
```

Heartbeat hook: a nudge message if the user is behind pace, else None.

Quiet hours, a per-day cap and a cooldown are enforced in
``schedule.nudge_decision``. Only fires for people who actually use
water tracking (a water goal, or water logged in the past week).

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `Optional[str]`: The text.

### ApolloEngine._weekly_data

```python
_weekly_data(now: Optional[datetime]=None) -> dict[str, Any]
```

Collect the figures of the last seven days for the summary.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict[str, Any]`: A dictionary with ``weight_unit``.

### ApolloEngine.weekly_summary_text

```python
weekly_summary_text(now: Optional[datetime]=None) -> tuple[str, bool]
```

(summary text, whether there was any data in the window).

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `tuple[str, bool]`: (summary text, whether there was any data in the window).

### ApolloEngine._get_weekly_summary

```python
_get_weekly_summary(entities: dict, now: Optional[datetime]=None) -> dict
```

Say how your week was.

Say, for example: "give me my weekly health summary".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine.check_weekly_summary

```python
check_weekly_summary(now: Optional[datetime]=None) -> Optional[str]
```

Heartbeat hook: the summary once per ISO week, else None.

The sent-marker lives in the DB so it survives restarts (no double
send after a reboot, no skipped week).

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `Optional[str]`: The text.

### ApolloEngine._parse_deadline

```python
_parse_deadline(entities: dict) -> tuple[Optional[str], Optional[str]]
```

Read a deadline; the second value is a question when it isn't clear.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `tuple[Optional[str], Optional[str]]`: The parsed deadline.

### ApolloEngine._weight_pace

```python
_weight_pace(now: Optional[datetime]=None) -> Optional[dict[str, Any]]
```

Work out whether your weight moves towards the goal in time.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `Optional[dict[str, Any]]`: What was collected, with ``str`` keys. None if ``not goal or
  not latest``.

### ApolloEngine._pace_text

```python
_pace_text(pace: dict[str, Any]) -> str
```

Say how the weight goal is going, and warn when the pace isn't healthy.

**Arguments**

- `pace` (`dict[str, Any]`): How far you are and how far you should be.

**Returns**

- `str`: The finished text.

### ApolloEngine._get_goal_pace

```python
_get_goal_pace(entities: dict, now: Optional[datetime]=None) -> dict
```

Answer how your health goals are going.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine.check_goal_pace_reminder

```python
check_goal_pace_reminder(now: Optional[datetime]=None) -> Optional[str]
```

Heartbeat hook. Off unless ``goal_reminders.every_days`` > 0.

Off by default on purpose: nudges about weight are sensitive, so the
user opts in and chooses the cadence.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `Optional[str]`: The text. None when there is nothing to give.

### ApolloEngine._log_pain

```python
_log_pain(entities: dict, now: Optional[datetime]=None) -> dict
```

Answer requests such as "my left knee hurts, 4 out of 10".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._get_pain_trend

```python
_get_pain_trend(entities: dict, now: Optional[datetime]=None) -> dict
```

Say how your pain developed, by part of the body.

Say, for example: "how is my knee pain trending".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._import_steps

```python
_import_steps(entities: dict) -> dict
```

Answer requests such as "import my steps".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine.burnout_assessment

```python
burnout_assessment(now: Optional[datetime]=None) -> dict[str, Any]
```

Combine this week's sleep and mood into health-only strain signals.

Signals that need other modules' data (habit completions, spending,
schedule load) are added by the Oracle's cross-domain burnout risk.

Returns ``{"level": low|watch|elevated|None, "signals": [...],
"sources": [...], "n_sources": int}``. ``level`` is None (not enough
data) unless at least two sources had data. Signals are things worth
a look, never a diagnosis.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict[str, Any]`: A dictionary with ``level``, ``signals``, ``sources``, ``n_sources``,
  ``sleep_days``, ``mood_days``, ``score`` and ``avg_sleep_hours``.

### ApolloEngine._burnout_text

```python
_burnout_text(res: dict[str, Any], sustained: bool=False) -> str
```

Say what the signs of overload are, and advise a professional when they last.

**Arguments**

- `res` (`dict[str, Any]`): What was worked out.
- `sustained` (`bool`): Whether it has been like that three weeks in a row. Defaults to
  ``False``.

**Returns**

- `str`: The finished text.

### ApolloEngine._burnout_check

```python
_burnout_check(entities: dict, now: Optional[datetime]=None) -> dict
```

Say whether you are doing too much.

Say, for example: "am I burning out".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine.check_burnout

```python
check_burnout(now: Optional[datetime]=None) -> Optional[str]
```

Heartbeat hook: weekly; only speaks up for watch/elevated.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `Optional[str]`: The text. None when there is nothing to give.

### ApolloEngine.query_mood_days

```python
query_mood_days(params: dict) -> dict[str, float]
```

Mean logged mood per day (-2 to +2), for other modules through the Query Port (the Oracle).

Days are local calendar days, matching Artemis's habit dates.

**Arguments**

- `params` (`dict`): What to ask for.

**Returns**

- `dict[str, float]`: ISO date to mean mood.

### ApolloEngine.query_daily_metrics

```python
query_daily_metrics(params: dict) -> dict[str, dict[str, float]]
```

Daily sleep, water, steps, workout minutes and mood, for other modules (the Oracle).

**Arguments**

- `params` (`dict`): What to ask for.

**Returns**

- `dict[str, dict[str, float]]`: Metric to ISO date to value.

### ApolloEngine.query_health_signals

```python
query_health_signals(params: dict) -> dict[str, Any]
```

This week's health-only strain signals (sleep and mood), for other modules (the Oracle).

**Arguments**

- `params` (`dict`): Unused.

**Returns**

- `dict[str, Any]`: As :meth:`burnout_assessment`.

### ApolloEngine.regimen

```python
regimen()
```

Your regimen (modules/apollo/routine.py), stored in Apollo's database; created on first use.

**Returns**

- Your regimen (modules/apollo/routine.py), stored in Apollo's database; created on first
  use.

### ApolloEngine._baselines

```python
_baselines(entities: dict) -> dict
```

What's normal for you: each metric's usual range, and whether the latest value is outside it.

Say, for example: "what is normal for me".

**Arguments**

- `entities` (`dict`): Unused.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._regimen_add

```python
_regimen_add(entities: dict) -> dict
```

Add something to your regimen, and ask Chronos for a reminder on that schedule.

Say, for example: "add knee stretches to my regimen every morning".

**Arguments**

- `entities` (`dict`): ``name`` and ``schedule`` ("every morning", "3 times a week").

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._regimen_log

```python
_regimen_log(entities: dict) -> dict
```

Record that you did a regimen item ("did my knee stretches").

Say, for example: "did my knee stretches".

**Arguments**

- `entities` (`dict`): ``name``. Optional; matched from the words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._regimen_status

```python
_regimen_status(entities: dict) -> dict
```

How consistently you've kept your regimen over the last two weeks.

Say, for example: "how am I doing with my regimen".

**Arguments**

- `entities` (`dict`): Unused.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._artemis_history

```python
_artemis_history() -> Optional[dict[str, dict[str, Any]]]
```

Return Artemis's habit history, asked through the Query Port (Artemis owns habits).

**Returns**

- `Optional[dict[str, dict[str, Any]]]`: Habit name to its history, or None when Artemis isn't available.

### ApolloEngine._habit_mood_correlation

```python
_habit_mood_correlation(entities: dict, now: Optional[datetime]=None) -> dict
```

Ask the Oracle, which now owns cross-module correlations, how habits and mood go together.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `now` (`Optional[datetime]`): Unused; the Oracle uses its own clock.

**Returns**

- `dict`: The Oracle's response, or a short explanation when it isn't available.

### ApolloEngine._pluto_db

```python
_pluto_db() -> Optional[Any]
```

Kept for older callers; Apollo no longer reaches into Pluto's database.

Spending signals come from Pluto's ``spend_spike`` and ``month_spending`` queries instead.

**Returns**

- `Optional[Any]`: Always None.

### ApolloEngine.on_food_detected

```python
on_food_detected(envelope: dict) -> None
```

Offer to log a meal Iris saw in a photo (``food.detected``). Nothing is logged until you approve.

**Arguments**

- `envelope` (`dict`): The event envelope.

### ApolloEngine.query_allergies

```python
query_allergies(params: dict) -> list[str]
```

The allergies in your medical file, for whoever suggests food.

**Arguments**

- `params` (`dict`): Unused.

**Returns**

- `list[str]`: One ``allergy: ...`` each.

### ApolloEngine.query_food_check

```python
query_food_check(params: dict) -> dict
```

What your health says about a dish: allergies, cautions, nutrients, and what is left of today's calorie goal.

**Arguments**

- `params` (`dict`): ``items``, ``serves`` and ``title``; see ``table_skills.judge``.

**Returns**

- `dict`: The findings.

### ApolloEngine.query_recent_mood

```python
query_recent_mood(params: dict) -> Optional[dict[str, Any]]
```

The latest logged mood, for other modules through the Query Port (Dionysus's mood-aware picks).

**Arguments**

- `params` (`dict`): What to ask for.

**Returns**

- `Optional[dict[str, Any]]`: As :meth:`recent_mood_context`, or None when nothing was logged.

### ApolloEngine.recent_mood_context

```python
recent_mood_context(now: Optional[datetime]=None, hours: int=48) -> Optional[dict[str, Any]]
```

Latest logged mood (within *hours*) and whether recent moods are low.

Used by Dionysus so recommendations can reflect how the user has said
they feel, only when they gave no mood of their own.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.
- `hours` (`int`): How many hours. Defaults to ``48``.

**Returns**

- `Optional[dict[str, Any]]`: A dictionary with ``mood``, ``score`` and ``low_trend``. None
  when there is nothing to give.

### ApolloEngine.rest_signals

```python
rest_signals(now: Optional[datetime]=None) -> list[dict[str, Any]]
```

Signals that say 'rest' (weighted), for the consensus layer.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `list[dict[str, Any]]`: Signals that say 'rest' (weighted), for the consensus layer.

### ApolloEngine.mood_entries

```python
mood_entries(days: int=60) -> list[dict[str, Any]]
```

Mood rows enriched with a score/valence and the field names the
Moods tab reads (``timestamp``, ``valence``).

**Arguments**

- `days` (`int`): Number of days. Defaults to ``60``.

**Returns**

- `list[dict[str, Any]]`: Mood rows enriched with a score/valence and the field names the
  Moods tab reads (``timestamp``, ``valence``).

### ApolloEngine.dashboard_data

```python
dashboard_data(days: int=30, now: Optional[datetime]=None) -> dict[str, Any]
```

All the series the Health tab charts, keyed by section.

**Arguments**

- `days` (`int`): Number of days. Defaults to ``30``.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict[str, Any]`: A dictionary with ``days``, ``units``, ``sleep``, ``weight``, ``water``,
  ``mood``, ``streaks`` and ``steps``.

### ApolloEngine._llm

```python
_llm(prompt: str) -> str
```

Call the LLM and return a non-empty stripped response.

**Arguments**

- `prompt` (`str`): Prompt sent to the language model.

**Returns**

- `str`: The text.

**Raises**

- `LLMError`: If the LLM returns an empty string.

### ApolloEngine._log_workout

```python
_log_workout(entities: dict) -> dict
```

Validate, persist, and generate motivating feedback for a workout.

Say, for example: "log my workout today".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._drop_last_night

```python
_drop_last_night() -> Optional[float]
```

Take out what was already logged for the same night, so that a correction isn't counted as a second night.

**Returns**

- `Optional[float]`: The hours that were there, or None.

### ApolloEngine._track_sleep

```python
_track_sleep(entities: dict) -> dict
```

Validate and persist a sleep entry, or — when no hours were given
and the phrasing reads as a question ("how did I sleep last
night?") — report the most recently logged entry instead of
demanding new data the user isn't offering.

``apollo_track_sleep`` is the intent the NLU maps *both* "log 7.5
hours of sleep" and "how did I sleep last night" to (there's no
separate query intent), so this handler has to disambiguate the
two itself rather than always asking for hours to log.

Optional bed/wake times ("slept 11pm to 6:30am") add a consistency
component to the 0-100 sleep score. When they're missing the
reply says so instead of quietly scoring on less.

Say, for example: "mera 7 hours ka neend track karo" or "I slept 7.5 hours, pretty good
quality".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._report_last_sleep

```python
_report_last_sleep() -> dict
```

Answer a "how did I sleep" query from the most recent log entry.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._log_weight

```python
_log_weight(entities: dict) -> dict
```

Validate and persist a weight entry, or — when no weight was given
and the phrasing reads as a question ("what's my weight trend?") —
report the trend instead. Same log-vs-query pattern as sleep.

Units: an explicit unit in the message wins; otherwise the
profile's unit is used. Storage is always kg.

Say, for example: "I weigh 72.5 kg today" or "log my weight as 154 lbs".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._report_weight_trend

```python
_report_weight_trend() -> dict
```

Answer a "what's my weight trend" query from recent logs.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._log_water

```python
_log_water(entities: dict) -> dict
```

Validate and persist a hydration entry, or — when no amount was
given and the phrasing reads as a question ("how much water have I
had today?") — report today's total instead.

Units: an explicit unit wins, otherwise the profile's water
unit applies. Storage stays in ml.

Say, for example: "I drank 500ml of water" or "I had 2 glasses of water".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._report_water_today

```python
_report_water_today() -> dict
```

Answer a "how much water have I had today" query.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._set_health_goal

```python
_set_health_goal(entities: dict) -> dict
```

Validate and persist a target for one of the tracked health metrics.

Weight and water targets are read in the user's unit (explicit unit
in the message, else the profile's) and stored in kg / ml. A weight
goal remembers the weight at the time it was set (the baseline for
goal-pace maths) and can carry an optional deadline. Calorie
goals are only ever set by the user, and never below a safe floor.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._goal_progress

```python
_goal_progress() -> dict
```

Compare current metrics against every active health goal.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._format_goal_progress

```python
_format_goal_progress(goal: dict) -> tuple[str, dict[str, Any]]
```

Render one goal's progress line and return its structured data.

**Arguments**

- `goal` (`dict`): The goal.

**Returns**

- `tuple[str, dict[str, Any]]`: The formatted goal progress.

### ApolloEngine._log_mood

```python
_log_mood(entities: dict) -> dict
```

Persist a mood entry and return an empathetic AI response.

Say, for example: "log my mood as good" or "log my mood: feeling good today".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._health_summary

```python
_health_summary() -> dict
```

Compile a 7-day health report and generate an AI analysis.

Say, for example: "give me a health summary".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._lookup_food

```python
_lookup_food(entities: dict) -> dict
```

Look up a food item's nutrition facts via Open Food Facts (free,
no key). New intent: `lookup_food`. Purely informational — does
not write to the DB (use `log_health`/`log_water` etc. for that).

Say, for example: "how many calories are in a banana" or "nutrition info for Nutella".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ApolloEngine._suggest_exercise

```python
_suggest_exercise(entities: dict) -> dict
```

Suggest exercises matching a muscle group / keyword via wger's
public exercise database (free, no key). New intent:
`suggest_exercise`. Complements `_log_workout`, which records
what was already done.

Say, for example: "suggest some exercises for chest" or "find exercises for bench press".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _extract_number

```python
_extract_number(raw: Any, signed: bool=False) -> Optional[float]
```

Pull the first number out of a string that may carry extra words the
NLU left in (e.g. "30 min run", "7 hours"). ``float(str(raw))`` chokes
on anything but a bare number, which is why these fields kept
round-tripping back to the user as "I didn't catch that" even when the
NLU had, in fact, caught it.

By default the sign is ignored. Pass ``signed=True`` where a negative
number must be seen as negative: without it "-30 min" was logged as a
30-minute workout. Returns ``None`` for anything non-finite (a 400-digit
string parses to ``inf``, which then crashed ``int()``).

**Arguments**

- `raw` (`Any`): The value as you said it.
- `signed` (`bool`): Whether a minus sign counts. Defaults to ``False``.

**Returns**

- `Optional[float]`: The parsed number.

## _parse_workout_text

```python
_parse_workout_text(raw: Any) -> tuple[Optional[str], Optional[float]]
```

The activity and length in a sentence: "5k run, 28 minutes" -> ("run", 28.0).

**Arguments**

- `raw` (`Any`): The user's words.

**Returns**

- `tuple[Optional[str], Optional[float]]`: The activity and the minutes, None for whichever isn't stated.

## _parse_duration

```python
_parse_duration(raw: Any) -> tuple[int, Optional[str]]
```

Parse and validate a workout duration.

Returns ``(duration_int, None)`` on success or ``(0, error_message)``
on failure.

**Arguments**

- `raw` (`Any`): The value as you said it.

**Returns**

- `tuple[int, Optional[str]]`: The parsed duration.

## _parse_hours

```python
_parse_hours(raw: Any) -> tuple[float, Optional[str]]
```

Parse and validate sleep hours.

Returns ``(hours_float, None)`` on success or ``(0.0, error_message)``
on failure.

**Arguments**

- `raw` (`Any`): The value as you said it.

**Returns**

- `tuple[float, Optional[str]]`: The parsed hours.

## _sleep_comment

```python
_sleep_comment(hours: float) -> str
```

Return a contextual comment based on sleep duration.

**Arguments**

- `hours` (`float`): Duration in hours.

**Returns**

- `str`: A contextual comment based on sleep duration.

## _normalize_weight_unit

```python
_normalize_weight_unit(raw: Any) -> str
```

Map a free-form unit string onto 'kg' or 'lb', defaulting to kg.

**Arguments**

- `raw` (`Any`): The value as you said it.

**Returns**

- `str`: The cleaned weight unit.

## _parse_weight

```python
_parse_weight(raw: Any, unit: str) -> tuple[float, Optional[str]]
```

Parse and validate a weight entry, converting to kg for storage.

Returns ``(weight_kg, None)`` on success or ``(0.0, error_message)``
on failure. Range validation is applied in kg regardless of the
input unit, so the same physical limits apply no matter how the
user phrases it.

**Arguments**

- `raw` (`Any`): The value as you said it.
- `unit` (`str`): The unit.

**Returns**

- `tuple[float, Optional[str]]`: The parsed weight.

## _kg_to_unit

```python
_kg_to_unit(weight_kg: float, unit: str) -> float
```

Convert a stored kg weight back to the unit the user is using.

**Arguments**

- `weight_kg` (`float`): The weight in kilograms.
- `unit` (`str`): The unit.

**Returns**

- `float`: The converted value.

## _weight_delta_comment

```python
_weight_delta_comment(delta_kg: float, unit: str) -> str
```

Short comment on the change since the previous weight log.

**Arguments**

- `delta_kg` (`float`): The change in kilograms.
- `unit` (`str`): The unit.

**Returns**

- `str`: Short comment on the change since the previous weight log.

## _trend_word

```python
_trend_word(delta: float) -> str
```

Describe a signed delta as a direction word.

**Arguments**

- `delta` (`float`): The change since the last time.

**Returns**

- `str`: A signed delta as a direction word.

## _spoken_water

```python
_spoken_water(raw: Any) -> Optional[tuple[float, str]]
```

An amount of water with its unit, from a sentence: "log 2 litres of water" -> (2.0, "litres").

**Arguments**

- `raw` (`Any`): The user's words.

**Returns**

- `Optional[tuple[float, str]]`: The number and the unit word, or None when either is missing.

## _parse_water

```python
_parse_water(raw: Any, unit_hint: str) -> tuple[int, Optional[str]]
```

Parse and validate a hydration entry, converting to ml for storage.

``unit_hint`` may be "glasses", "oz", or "ml" (default). Returns
``(amount_ml, None)`` on success or ``(0, error_message)`` on failure.

**Arguments**

- `raw` (`Any`): The value as you said it.
- `unit_hint` (`str`): ``unit_hint`` may be "glasses", "oz", or "ml" (default).

**Returns**

- `tuple[int, Optional[str]]`: The parsed water.

## _normalize_goal_type

```python
_normalize_goal_type(raw: str) -> Optional[str]
```

Map free-form goal phrasing onto a canonical goal type, or None.

**Arguments**

- `raw` (`str`): The value as you said it.

**Returns**

- `Optional[str]`: The cleaned goal type.

## _parse_goal_target

```python
_parse_goal_target(raw: Any) -> tuple[float, Optional[str]]
```

Parse and validate a goal target value.

Returns ``(target, None)`` on success or ``(0.0, error_message)``
on failure.

**Arguments**

- `raw` (`Any`): The value as you said it.

**Returns**

- `tuple[float, Optional[str]]`: The parsed goal target.

## _compute_streak

```python
_compute_streak(dates_desc: list[str]) -> int
```

Count consecutive calendar days with an activity, working backward
from today (or yesterday, so a streak isn't broken just because
today hasn't been logged yet).

``dates_desc`` is a list of "YYYY-MM-DD" strings, newest first, as
returned by ApolloDB.workout_dates(). Pure and independently
testable — no DB or clock dependency beyond the date strings given.

**Arguments**

- `dates_desc` (`list[str]`): ``dates_desc`` is a list of "YYYY-MM-DD" strings, newest first, as returned by
  ApolloDB.workout_dates().

**Returns**

- `int`: The computed streak.

## _format_workouts

```python
_format_workouts(workouts: list[dict]) -> str
```

Write workouts as a list.

**Arguments**

- `workouts` (`list[dict]`): The workouts.

**Returns**

- `str`: The formatted workouts.

## _format_sleep

```python
_format_sleep(sleep: list[dict]) -> str
```

Write nights as a list.

**Arguments**

- `sleep` (`list[dict]`): The nights.

**Returns**

- `str`: The formatted sleep.

## _format_moods

```python
_format_moods(moods: list[dict]) -> str
```

Write moods as a list.

**Arguments**

- `moods` (`list[dict]`): The noted moods.

**Returns**

- `str`: The formatted moods.

## _format_weight

```python
_format_weight(weight: list[dict]) -> str
```

Write weights as a list.

**Arguments**

- `weight` (`list[dict]`): The noted weights.

**Returns**

- `str`: The formatted weight.

## _weight_summary_line

```python
_weight_summary_line(weight: list[dict]) -> str
```

One-line weight summary for the fixed-format header of the health summary.

**Arguments**

- `weight` (`list[dict]`): The noted weights.

**Returns**

- `str`: One-line weight summary for the fixed-format header of the health summary.

## _format_water

```python
_format_water(water: list[dict]) -> str
```

Write what you drank as a list.

**Arguments**

- `water` (`list[dict]`): What you drank.

**Returns**

- `str`: The formatted water.

## _format_goals

```python
_format_goals(goals: list[dict]) -> str
```

Write goals as a list.

**Arguments**

- `goals` (`list[dict]`): The goals.

**Returns**

- `str`: The formatted goals.

## _ok

```python
_ok(response: str, data: Optional[dict[str, Any]]=None, confidence: float=0.9) -> dict[str, Any]
```

Build a normal answer.

**Arguments**

- `response` (`str`): Response to inspect.
- `data` (`Optional[dict[str, Any]]`): Input data. Optional.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

**Returns**

- `dict[str, Any]`: Response dict with the reply text under ``response``.

## _err

```python
_err(response: str) -> dict[str, Any]
```

Build an answer for something that didn't work.

**Arguments**

- `response` (`str`): Response to inspect.

**Returns**

- `dict[str, Any]`: Response dict with the reply text under ``response``.

## _clarify

```python
_clarify(question: str) -> dict[str, Any]
```

Build a question back to you.

**Arguments**

- `question` (`str`): The user's question.

**Returns**

- `dict[str, Any]`: Response dict with the reply text under ``response``.

## _explicit_unit

```python
_explicit_unit(text: Any, table: dict[str, str]) -> Optional[str]
```

The first recognised unit word in *text*, or None. Unlike the older
``_normalize_weight_unit`` this never defaults, so callers can tell an
explicit unit (which wins) from silence (which falls back to the profile).

**Arguments**

- `text` (`Any`): The text.
- `table` (`dict[str, str]`): Words for units, and the unit that each stands for.

**Returns**

- `Optional[str]`: The first recognised unit word in *text*, or None.

## _explicit_weight_unit

```python
_explicit_weight_unit(text: Any) -> Optional[str]
```

Read the unit of weight that you said, if any.

**Arguments**

- `text` (`Any`): The text to work on.

**Returns**

- `Optional[str]`: The unit of weight that you said.

## _explicit_water_unit

```python
_explicit_water_unit(text: Any) -> Optional[str]
```

Read the unit of volume that you said, if any.

**Arguments**

- `text` (`Any`): The text to work on.

**Returns**

- `Optional[str]`: The unit of volume that you said.

## _fmt_water

```python
_fmt_water(ml: float, unit: str) -> str
```

Write an amount to drink in your unit.

**Arguments**

- `ml` (`float`): The amount in millilitres.
- `unit` (`str`): The unit.

**Returns**

- `str`: The formatted water.

## _parse_rating

```python
_parse_rating(raw: Any) -> Optional[int]
```

Read a rating from 1 to 5; None for anything else.

**Arguments**

- `raw` (`Any`): The value as you said it.

**Returns**

- `Optional[int]`: The parsed rating.

## _norm_key

```python
_norm_key(key: Any) -> str
```

Write a column name of an import file plainly, so that spellings can be compared.

**Arguments**

- `key` (`Any`): Lookup key.

**Returns**

- `str`: A column name of an import file plainly.

## _import_size_cap

```python
_import_size_cap(path: Path) -> int
```

The largest file that is accepted; databases and archives may be bigger.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `int`: The largest file that is accepted; databases and archives may be bigger.

## _pick_key

```python
_pick_key(keys: list[str], candidates: list[str]) -> Optional[str]
```

Find the first column that is there among several possible names.

**Arguments**

- `keys` (`list[str]`): The names of the details to try, in this order.
- `candidates` (`list[str]`): Possible names, the best first.

**Returns**

- `Optional[str]`: The first column that is there among several possible names. None when there
  is nothing to give.

## _parse_day

```python
_parse_day(value: Any, tz: Optional[tzinfo]=None) -> Optional[date]
```

Calendar day for a date string or an epoch (seconds or milliseconds).
Epoch values are placed in *tz* (UTC when not given) so steps near
midnight land on the day the person actually walked them.

**Arguments**

- `value` (`Any`): The value to work on.
- `tz` (`Optional[tzinfo]`): Epoch values are placed in *tz* (UTC when not given) so steps near midnight
  land on the day the person actually walked them. Optional.

**Returns**

- `Optional[date]`: The parsed day.

## _parse_step_value

```python
_parse_step_value(value: Any) -> Optional[int]
```

Read a number of steps; None when it can't be true.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `Optional[int]`: The parsed step value.

## _fit_datapoint_records

```python
_fit_datapoint_records(obj: dict, tz: Optional[tzinfo]) -> Optional[list[dict]]
```

Google Fit Takeout "All data" JSON: ``{"Data Points": [{"startTimeNanos":
..., "dataTypeName": "com.google.step_count.delta", "value": [{"intVal":
n}]}]}``. Returns None when *obj* isn't that shape. Points of other data
types are ignored.

**Arguments**

- `obj` (`dict`): Returns None when *obj* isn't that shape.
- `tz` (`Optional[tzinfo]`): Time zone to use.

**Returns**

- `Optional[list[dict]]`: Google Fit Takeout "All data" JSON: ``{"Data Points":
  [{"startTimeNanos": ..., "dataTypeName": "com.google.step_count.delta", "value":
  [{"intVal": n}]}]}``. None if ``not isinstance(points, list)``.

## _json_records

```python
_json_records(obj: Any, tz: Optional[tzinfo]=None) -> list[dict]
```

Find the records in an exported JSON file, whichever way the app nests them.

**Arguments**

- `obj` (`Any`): The value to turn into something simple.
- `tz` (`Optional[tzinfo]`): Time zone to use. Optional.

**Returns**

- `list[dict]`: The records in an exported JSON file.

## _parse_steps_text

```python
_parse_steps_text(name: str, text: str, tz: Optional[tzinfo]) -> tuple[dict[str, int], int]
```

Parse one CSV/JSON export's text. *name* is the file name: a day in it
(``2026-09-01.csv``) stands in for the date when the rows carry only a
time of day, which is how Google Fit's per-day files are laid out.

**Arguments**

- `name` (`str`): Name to use.
- `text` (`str`): The text to work on.
- `tz` (`Optional[tzinfo]`): Time zone to use.

**Returns**

- `tuple[dict[str, int], int]`: The parsed steps text.

## _merge_days

```python
_merge_days(into: dict[str, int], more: dict[str, int]) -> None
```

Combine day totals from several files of one export. The same day
appearing in two files (Takeout ships both an all-days CSV and per-day
files) is the same walking counted twice, so the larger figure is kept
rather than the sum.

**Arguments**

- `into` (`dict[str, int]`): The numbers to add to.
- `more` (`dict[str, int]`): The numbers to add.

## _parse_health_connect_db

```python
_parse_health_connect_db(path: Path, tz: Optional[tzinfo]) -> tuple[dict[str, int], int]
```

Android Health Connect export database -> ({day: steps}, skipped_rows).

Reads the table whose name contains ``steps_record`` (columns
``start_time`` in epoch milliseconds and ``count``). Where the table has
``start_zone_offset`` (seconds) each record is placed on the day in the
zone it was recorded in; otherwise *tz* is used. Where it has
``app_info_id``, records are totalled per app per day and the day takes the
largest app total, so a phone and a watch both counting the same walk
aren't added together. An unrecognised database yields ({}, 0).

**Arguments**

- `path` (`Path`): Filesystem path to work on.
- `tz` (`Optional[tzinfo]`): Where the table has ``start_zone_offset`` (seconds) each record is placed on
  the day in the zone it was recorded in; otherwise *tz* is used.

**Returns**

- `tuple[dict[str, int], int]`: The parsed health connect db.

## _parse_steps_zip

```python
_parse_steps_zip(path: Path, tz: Optional[tzinfo]) -> tuple[dict[str, int], int]
```

Read a Takeout or Health Connect ``.zip`` without extracting it: CSV and
JSON members are read in memory, a database member into a private temp
file. Member names are never used as paths. Oversized members and anything
past the member cap are skipped; a corrupt archive raises.

**Arguments**

- `path` (`Path`): Filesystem path to work on.
- `tz` (`Optional[tzinfo]`): Time zone to use.

**Returns**

- `tuple[dict[str, int], int]`: The parsed steps zip.

## _parse_steps_file

```python
_parse_steps_file(path: Path, tz: Optional[tzinfo]=None) -> tuple[dict[str, int], int]
```

Read a step export -> ({YYYY-MM-DD: steps}, skipped_rows).

Recognised layouts:

* CSV/JSON with one record per row/object: a date column (date, day,
  start_date, timestamp, ...) and a steps column (steps, step_count,
  count, value, ...). Several records on one day are summed (per-record
  exports); a daily-total file has one per day so the sum is the total.
  Column names are matched case- and punctuation-insensitively.
* Google Fit (Takeout): ``Daily activity metrics.csv`` (``Date`` and
  ``Step count``), the per-day ``YYYY-MM-DD.csv`` files whose rows carry
  only a time (the day comes from the file name), and the "All data" JSON
  of step_count.delta data points.
* Android Health Connect: the exported ``.db`` (``steps_record_table``),
  alone or inside the ``.zip`` it is exported as.
* A ``.zip`` of any of the above.

*tz* places epoch timestamps on a local day (UTC when not given).

**Arguments**

- `path` (`Path`): Filesystem path to work on.
- `tz` (`Optional[tzinfo]`): *tz* places epoch timestamps on a local day (UTC when not given). Optional.

**Returns**

- `tuple[dict[str, int], int]`: The parsed steps file.
