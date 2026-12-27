# modules/artemis/engine.py

[Source](../../../../modules/artemis/engine.py) · [Index](../../README.md)

ArtemisEngine: JSON-backed habit and goal tracker, plus AI-generated
motivation and productivity coaching.

Design notes
------------
- State reads/writes go through ArtemisTracker; TrackerError (corrupted or
  temporarily-unwritable state) is caught once in handle() so it degrades
  to a clear response instead of bubbling up to the orchestrator.
- Per-intent handlers catch HabitNotFoundError/GoalNotFoundError/ValueError
  locally, same as before — only the "this isn't the caller's fault" class
  of failure is handled centrally.
- LLM calls are isolated in a single helper (_llm) that raises a typed
  LLMError on failure; get_motivation and productivity_summary catch it
  and fall back to a static response, same isolated-call-with-static-
  fallback pattern Apollo uses, so Artemis never breaks if Ollama's down.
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

## ArtemisError

```python
class ArtemisError(Exception)
```

Base exception for Artemis-specific (non-tracker) failures.

## LLMError

```python
class LLMError(ArtemisError)
```

Raised when the LLM returns an empty or invalid response.

## ArtemisEngine

```python
class ArtemisEngine(BaseModule)
```

Artemis engine.

### ArtemisEngine.__init__

```python
__init__(ollama_cfg: Optional[dict[str, Any]]=None, tracker: Optional[ArtemisTracker]=None, llm: Optional[Any]=None, habit_grace_days: int=0, timezone_name: str='UTC', nudges: Optional[dict]=None, habit_links: Optional[dict]=None, notify: Optional[Any]=None) -> None
```

Habit_grace_days (config: artemis.habit_grace_days) is the default grace period for habits that
don't set their own. Ignored when a tracker is passed in.

**Arguments**

- `ollama_cfg` (`Optional[dict[str, Any]]`): Ollama settings (``model``, ``host``, ``port``). Optional.
- `tracker` (`Optional[ArtemisTracker]`): Keeps habits and goals; made on its own when left
  out.
- `llm` (`Optional[Any]`): Language-model client. Optional.
- `habit_grace_days` (`int`): How many days may be missed without losing a streak. Defaults to
  ``0``.
- `timezone_name` (`str`): The name of the time zone, such as ``Asia/Kolkata``. Defaults to
  ``'UTC'``.
- `nudges` (`Optional[dict]`): When and how often to encourage you. Optional.
- `habit_links` (`Optional[dict]`): Which events count for which habit. Optional.
- `notify` (`Optional[Any]`): Gets the messages. Optional.

### ArtemisEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Return whether this module handles *intent*.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True if this module handles *intent*, otherwise False.

### ArtemisEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

State reads/writes go through ArtemisTracker, which can raise TrackerError (e.g.
StateCorruptedError, or an OSError wrapped on write failure) for problems that aren't the
caller's fault, on top of the HabitNotFoundError/GoalNotFoundError/ValueError cases handled
per-intent below. Catch it here so a corrupted or temporarily-unwritable state file degrades to
a clear response instead of bubbling up to the orchestrator's generic error.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._handle

```python
_handle(intent: str, entities: dict, context: dict) -> dict
```

Send a request to the method that answers it.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._add_habit

```python
_add_habit(entities: dict) -> dict
```

Answer requests such as "add habit meditate".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._complete_habit

```python
_complete_habit(entities: dict) -> dict
```

Answer requests such as "mark meditate as done".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._remove_habit

```python
_remove_habit(entities: dict) -> dict
```

Answer requests such as "delete the meditate habit".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._list_habits

```python
_list_habits() -> dict
```

Answer requests such as "what habits do I have".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._announce_badges

```python
_announce_badges(result: dict) -> None
```

Append any badge earned by this action to its reply. Never fails the action.

**Arguments**

- `result` (`dict`): Result to inspect.

### ArtemisEngine._now

```python
_now() -> datetime
```

The present time in your time zone.

**Returns**

- `datetime`: The present time in your time zone.

### ArtemisEngine._start_focus

```python
_start_focus(entities: dict, context: dict) -> dict
```

Answer requests such as "start a 25 minute focus session on my thesis".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._finish_focus

```python
_finish_focus(now: datetime) -> Optional[dict]
```

End the focus session, save it and tell the other modules.

**Arguments**

- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `Optional[dict]`: A dictionary with the details.

### ArtemisEngine._stop_focus

```python
_stop_focus() -> dict
```

Answer requests such as "stop the pomodoro".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._break_advice

```python
_break_advice() -> str
```

Suggest a short break, or a long one after every fourth session.

**Returns**

- `str`: A short break.

### ArtemisEngine._focus_stats

```python
_focus_stats() -> dict
```

Say how long you worked with focus.

Say, for example: "how much have I focused this week".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._schedule_focus_timer

```python
_schedule_focus_timer(start_iso: str, minutes: int) -> None
```

Set the timer that ends a focus session.

**Arguments**

- `start_iso` (`str`): When it began.
- `minutes` (`int`): Duration in minutes.

### ArtemisEngine._cancel_focus_timer

```python
_cancel_focus_timer() -> None
```

Stop the timer of a focus session.

### ArtemisEngine._on_focus_timer

```python
_on_focus_timer(start_iso: str) -> None
```

Timer thread: close the session it was set for and announce the break.

**Arguments**

- `start_iso` (`str`): When it began.

### ArtemisEngine._pick_goal

```python
_pick_goal(entities: dict, context: dict, need_milestones: bool=False) -> tuple[Optional[str], Optional[dict]]
```

Find the goal that a request means; ask when several fit.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).
- `need_milestones` (`bool`): Whether only goals with steps count. Defaults to ``False``.

**Returns**

- `tuple[Optional[str], Optional[dict]]`: The goal that a request means.

### ArtemisEngine._decompose_goal

```python
_decompose_goal(entities: dict, context: dict) -> dict
```

Answer requests such as "break down my goal to publish the paper into steps".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._complete_milestone

```python
_complete_milestone(entities: dict, context: dict) -> dict
```

Answer requests such as "I finished step 2 of publish the paper".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._list_goal_templates

```python
_list_goal_templates() -> dict
```

Answer requests such as "what goal templates do you have".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._add_goal_from_template

```python
_add_goal_from_template(entities: dict, context: dict) -> dict
```

Answer requests such as "start the run a 5k template".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._list_badges

```python
_list_badges() -> dict
```

Answer requests such as "show my badges".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine.check_habit_nudges

```python
check_habit_nudges(now: Optional[datetime]=None) -> Optional[str]
```

Heartbeat hook. A gentle reminder for one habit that's usually logged by now and hasn't
been today, at most one per habit per day. None when nothing is due or nudges are off.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `Optional[str]`: The text. None if ``not self._nudges_enabled`` or ``not due``.

### ArtemisEngine._pick_habit

```python
_pick_habit(entities: dict, context: dict) -> tuple[Optional[str], Optional[dict]]
```

(habit name, None) or (None, a ready-made reply) when it can't tell which habit.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `tuple[Optional[str], Optional[dict]]`: (habit name, None) or (None, a ready-made reply)
  when it can't tell which habit.

### ArtemisEngine._set_habit_grace

```python
_set_habit_grace(entities: dict, context: dict) -> dict
```

Answer requests such as "give my reading habit a grace period of 2 days".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._pause_habit

```python
_pause_habit(entities: dict, context: dict) -> dict
```

Answer requests such as "pause my running habit for two weeks".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._streak_break_note

```python
_streak_break_note(entities: dict, context: dict) -> dict
```

With a note, record why a streak broke; without one, list the recent breaks and their notes.

Say, for example: "note on my reading streak: I was travelling".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._resume_habit

```python
_resume_habit(entities: dict, context: dict) -> dict
```

Answer requests such as "I'm back, resume meditation".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._weekly_habit_review

```python
_weekly_habit_review() -> dict
```

Answer requests such as "how consistent have I been with my habits this week".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._relative_due

```python
_relative_due(text: str, today: date) -> Optional[date]
```

A deadline given relative to today: "due next friday", "by tomorrow", "in 2 weeks", "by month end".

**Arguments**

- `text` (`str`): The request, lower-cased.
- `today` (`date`): Today's date.

**Returns**

- `Optional[date]`: The day, or None when there is no such wording.

### ArtemisEngine._resolve_due_date

```python
_resolve_due_date(raw: str, hinted: Optional[str]) -> tuple[Optional[str], Optional[str]]
```

Pick a due date in code, never trusting the model's guess at the year.

Returns (iso_date_or_None, note_or_None). "by September" means the end of
the next September that has not already passed. A model-supplied date
that is in the past is discarded.

**Arguments**

- `raw` (`str`): Your own words.
- `hinted` (`Optional[str]`): The date that was read already.

**Returns**

- `tuple[Optional[str], Optional[str]]`: A due date in code.

### ArtemisEngine._add_goal

```python
_add_goal(entities: dict) -> dict
```

Answer requests such as "add goal publish research paper".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._update_goal

```python
_update_goal(entities: dict) -> dict
```

Answer requests such as "update goal publish research paper to 50 percent".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._list_goals

```python
_list_goals() -> dict
```

Answer requests such as "what are my goals".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._remove_goal

```python
_remove_goal(entities: dict) -> dict
```

Answer requests such as "delete my goal to finish CFD project".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._abandon_goal

```python
_abandon_goal(entities: dict) -> dict
```

Give a goal up, but keep it in the records.

Say, for example: "give up on the goal publish research paper" or "I'm abandoning my goal to
learn guitar".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._at_risk_goals

```python
_at_risk_goals() -> dict
```

Answer requests such as "which of my goals are at risk of missing their deadline".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._productivity_summary

```python
_productivity_summary() -> dict
```

Say how your habits and goals are doing.

Say, for example: "give me a productivity summary" or "how am I doing with my habits and
goals".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._suggest_activity

```python
_suggest_activity(entities: dict) -> dict
```

Suggest a concrete activity to break stagnation, via the Bored
API (free, no key; falls back to a small static list if the
remote service is unreachable — see core/free_apis.py). New
intent: `suggest_activity`.

Say, for example: "I'm bored, suggest something to do" or "give me an idea for a relaxing
activity".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._motivation

```python
_motivation() -> dict
```

Write some encouragement that fits your habits and goals.

Say, for example: "give me some motivation" or "I need a pep talk about my habits".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._llm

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

### ArtemisEngine.linked_habits

```python
linked_habits(topic: str, payload: dict) -> list[str]
```

Habits an event from another module completes. Explicit ``habit_links`` win; otherwise a habit matches
when a word of its name is one of the activity's words ("gym" for a workout, "reading" for a finished
book). Paused habits and habits already done today are left out.

**Arguments**

- `topic` (`str`): The subject.
- `payload` (`dict`): Request or event payload.

**Returns**

- `list[str]`: Habits an event from another module completes.

### ArtemisEngine._goal_drift

```python
_goal_drift() -> dict
```

Which goals are off track and why: close to the deadline, behind pace, or stalled.

Say, for example: "which of my goals are off track".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine._next_actions

```python
_next_actions(entities: dict, context: dict) -> dict
```

The next step on each active goal, most pressing first; "send it to Todoist" adds the top one there.

Todoist is reached through Hermes (the gateway), as a plan step that asks first.

Say, for example: "what are the next steps on my goals" or "what should I do next".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ArtemisEngine.on_decision_made

```python
on_decision_made(envelope: dict) -> None
```

Offer to turn a decision you analysed in Ares into a goal with steps (``decision.made``).

Only for plans, decisions and career choices; hand-logged money decisions are left alone. Nothing
changes until you approve the proposal.

**Arguments**

- `envelope` (`dict`): The event envelope.

### ArtemisEngine.run_background_jobs

```python
run_background_jobs() -> int
```

Report goals that are off track (``goal.at_risk``), each at most once a week.

**Returns**

- `int`: How many were reported on this run.

### ArtemisEngine.on_linked_activity

```python
on_linked_activity(envelope: dict) -> None
```

Event handler (bus worker thread): complete the habits another module's activity counts for, and say
so once. Never raises into the bus beyond what the event wiring records.

**Arguments**

- `envelope` (`dict`): The message with its number, sender and content.

### ArtemisEngine.daily_score_parts

```python
daily_score_parts() -> list[dict]
```

Habits done today out of the habits that count today (paused ones don't).

**Returns**

- `list[dict]`: Habits done today out of the habits that count today (paused ones don't).

### ArtemisEngine.inbox_items

```python
inbox_items() -> list[dict]
```

Habits whose streak ends unless they are done today. Read-only.

**Returns**

- `list[dict]`: Habits whose streak ends unless they are done today.

### ArtemisEngine.query_habit_history

```python
query_habit_history(params: dict) -> dict
```

Per-habit completion history, for other modules through the Query Port (the Oracle).

**Arguments**

- `params` (`dict`): Unused.

**Returns**

- `dict`: ``{name: {"dates": [iso], "since": iso, "streak": int, "last_done": iso}}``.

### ArtemisEngine.query_focus_sessions

```python
query_focus_sessions(params: dict) -> list[dict]
```

Focus sessions by day, for other modules through the Query Port (Chronos and the Oracle).

**Arguments**

- `params` (`dict`): What to ask for.

**Returns**

- `list[dict]`: ``day``, ``minutes`` and ``task`` of each session, oldest first.

### ArtemisEngine.query_active_goals

```python
query_active_goals(params: dict) -> list[dict]
```

Active goals, for other modules through the Query Port.

**Arguments**

- `params` (`dict`): Unused; present for the Query Port's calling convention.

**Returns**

- `list[dict]`: ``name``, ``progress`` (0 to 1), ``due_date``, ``priority`` and ``created_at`` of each
  active goal.

### ArtemisEngine.get_context

```python
get_context() -> dict
```

Expose current habit/goal state for Hecate and secondary enrichment.

**Returns**

- `dict`: A dictionary with ``habit_count``, ``active_goals``, ``avg_streak`` and
  ``at_risk_goal_count``.

### ArtemisEngine.analyze

```python
analyze()
```

Work out which habits and goals do well and which need attention.

**Returns**

- A dictionary with ``weak_habits``, ``strong_habits`` and ``avg_streak``.

### ArtemisEngine.suggest_next_action

```python
suggest_next_action()
```

Suggest the one thing that would help most now.

**Returns**

- The one thing that would help most now.

## _parse_steps

```python
_parse_steps(text: str) -> list[str]
```

Milestone titles from an LLM reply: a JSON array, else numbered/bulleted lines. 3 to 8 kept.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[str]`: The parsed steps.

## _fmt_minutes

```python
_fmt_minutes(minutes: float) -> str
```

Write a length of time as hours and minutes.

**Arguments**

- `minutes` (`float`): Duration in minutes.

**Returns**

- `str`: The formatted minutes.

## _badge_text

```python
_badge_text(ids: list[str]) -> str
```

Congratulate on new badges.

**Arguments**

- `ids` (`list[str]`): The marks of the entries.

**Returns**

- `str`: The text.

## _find_habit

```python
_find_habit(habits: dict, text: str) -> Optional[str]
```

The habit *text* refers to: its name inside the text (longest wins), else one shared word.

**Arguments**

- `habits` (`dict`): The habits.
- `text` (`str`): The text.

**Returns**

- `Optional[str]`: The habit *text* refers to: its name inside the text (longest wins), else one
  shared word. None if ``not low``.

## _stem

```python
_stem(word: str) -> str
```

Crude stem so "running" matches "run" and "meditation" matches "meditate".

**Arguments**

- `word` (`str`): The word to work on.

**Returns**

- `str`: The text.

## _parse_count

```python
_parse_count(value: Any, raw: str, unit: str, allow_weeks: bool=False) -> Optional[int]
```

A number of days from an entity (3, "3", "3 days") or from the raw request ("for two weeks").

**Arguments**

- `value` (`Any`): The value to work on.
- `raw` (`str`): The number as you said it.
- `unit` (`str`): The unit.
- `allow_weeks` (`bool`): Whether "2 weeks" counts, as 14 days. Defaults to ``False``.

**Returns**

- `Optional[int]`: The parsed count.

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

## _milestone_callout

```python
_milestone_callout(streak: int, is_new_best: bool) -> str
```

Build a short callout string for complete_habit — a milestone-day
marker, a new-best-streak marker, or both. Empty string if neither
applies. "New best" is only surfaced past day 1, since every fresh
habit trivially sets a "best" of 1.

**Arguments**

- `streak` (`int`): How many days in a row.
- `is_new_best` (`bool`): Whether it is your longest streak so far.

**Returns**

- `str`: A short callout string for complete_habit — a milestone-day marker.

## _format_habits

```python
_format_habits(habits: dict[str, Habit], today: date) -> str
```

Write habits as a list.

**Arguments**

- `habits` (`dict[str, Habit]`): The habits.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `str`: The formatted habits.

## _format_goals

```python
_format_goals(goals: dict[str, Goal]) -> str
```

Write goals as a list.

**Arguments**

- `goals` (`dict[str, Goal]`): The goals.

**Returns**

- `str`: The formatted goals.

## _format_at_risk

```python
_format_at_risk(at_risk: dict[str, Goal], today: date) -> str
```

Write the goals that are behind as a list.

**Arguments**

- `at_risk` (`dict[str, Goal]`): The goals that are behind.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `str`: The formatted at risk.

## _static_coaching

```python
_static_coaching(insights: dict, at_risk: dict[str, Goal]) -> str
```

Deterministic fallback for the AI coaching paragraph when the LLM is unavailable.

**Arguments**

- `insights` (`dict`): What is known about your progress.
- `at_risk` (`dict[str, Goal]`): The goals that are behind.

**Returns**

- `str`: Deterministic fallback for the AI coaching paragraph when the LLM is unavailable.
