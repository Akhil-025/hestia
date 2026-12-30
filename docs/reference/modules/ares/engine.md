# modules/ares/engine.py

[Source](../../../../modules/ares/engine.py) · [Index](../../README.md)

Ares, who helps you to decide and to plan.

He writes plans, risk analyses, comparisons and premortems, weighs options by numbers, simulates
uncertain results, and asks later how a decision turned out.

## _as_str_list

```python
_as_str_list(value) -> list
```

A list of non-empty strings: a list stays a list (items stringified), a string becomes one item per line or
';' (or a single item), a dict becomes its values. Commas are not split on: they occur inside sentences.

**Arguments**

- `value`: The value to work on.

**Returns**

- `list`: A list of non-empty strings: a list stays a list (items stringified), a string becomes
  one item per line or ';' (or a single item), a dict becomes its values.

## _as_records

```python
_as_records(value, name_key: str, nested: tuple) -> list
```

Turn whatever a language model gave into a list of records.

**Arguments**

- `value`: The value to work on.
- `name_key` (`str`): The entry that holds the name.
- `nested` (`tuple`): The entries that may hold more details.

**Returns**

- `list`: The entries, as a list.

## _as_days

```python
_as_days(value, default: int=3) -> int
```

Read a number of days between 1 and 365.

**Arguments**

- `value`: The value to work on.
- `default` (`int`): Value to fall back to. Defaults to ``3``.

**Returns**

- `int`: A number of days between 1 and 365.

## _normalise_llm_fields

```python
_normalise_llm_fields(intent: str, parsed: dict) -> dict
```

Repair the fields of a language model's analysis, so that each has the expected form.

**Arguments**

- `intent` (`str`): Intent name.
- `parsed` (`dict`): What the language model gave.

**Returns**

- `dict`: The cleaned llm fields.

## AresEngine

```python
class AresEngine(JournalMixin, BaseModule)
```

Ares engine.

### AresEngine.__init__

```python
__init__(memory=None, ollama_cfg: dict=None, llm=None, db_path: str | None=None, auto_review_days: int | None=None)
```

Initialise the ``AresEngine``.

**Arguments**

- `memory`: Unused; kept so older callers still work. Ares reads facts, goals and notes through the
  Query Port, asks Chronos for reminders through plan steps, and reports what it learns as
  ``fact.observed`` events. Optional.
- `ollama_cfg` (`dict`): Ollama settings (``model``, ``host``, ``port``). Optional.
- `llm`: Language-model client. Optional.
- `db_path` (`str | None`): Path of the SQLite database file. Optional.
- `auto_review_days` (`int | None`): After how many days to ask how a decision went; None
  never asks.

### AresEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Return whether this module handles *intent*.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True if this module handles *intent*, otherwise False.

### AresEngine.query_decision_constraints

```python
query_decision_constraints(params: dict) -> dict
```

Which options break a limit, and whether the ranking holds when weights move.

**Arguments**

- `params` (`dict`): What to ask about.

**Returns**

- `dict`: A state, the time and the values.

### AresEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Send a request to the method that answers it.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine.inbox_items

```python
inbox_items() -> list[dict]
```

Tracked decisions whose review date has passed and that have no recorded outcome yet.
Read-only.

**Returns**

- `list[dict]`: Tracked decisions whose review date has passed and that have no recorded
  outcome yet.

### AresEngine.get_context

```python
get_context() -> dict
```

Share nothing with other modules in advance; they ask when they need something.

**Returns**

- `dict`: What other modules may know; empty when there is nothing.

### AresEngine._ollama_call

```python
_ollama_call(prompt: str) -> str
```

Ask the language model for an analysis as JSON.

**Arguments**

- `prompt` (`str`): Prompt sent to the language model.

**Returns**

- `str`: The finished text.

### AresEngine._parse

```python
_parse(raw: str, intent: str) -> dict | None
```

Read what the language model wrote; None when it isn't usable.

**Arguments**

- `raw` (`str`): What the language model wrote.
- `intent` (`str`): Intent name.

**Returns**

- `dict | None`: The parsed value.

### AresEngine._persist

```python
_persist(key: str, value: str) -> None
```

Tell the memory about a decision.

**Arguments**

- `key` (`str`): Lookup key.
- `value` (`str`): The value to work on.

### AresEngine._as_text

```python
_as_text(value) -> str
```

Coerce an entity value to a plain string (the NLU can emit a list,
e.g. topic=['gaps']; downstream code calls .lower() on it).

**Arguments**

- `value`: The value to work on.

**Returns**

- `str`: The text.

### AresEngine._topic

```python
_topic(entities: dict) -> str
```

Take the subject out of a request.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `str`: The subject.

### AresEngine._note_text

```python
_note_text(row: dict) -> str
```

The text of a note without its introduction.

**Arguments**

- `row` (`dict`): Database row.

**Returns**

- `str`: The text of a note without its introduction.

### AresEngine._keep_relevant

```python
_keep_relevant(text: str, topic: str) -> str
```

Drop duplicate lines, and personal-trait facts (allergies, diet, favourite
colour, coffee) unless the topic is about that sort of thing, so a peanut
allergy never shows up as a job-switch weakness.

**Arguments**

- `text` (`str`): The text to work on.
- `topic` (`str`): The subject.

**Returns**

- `str`: The text.

### AresEngine._grounding

```python
_grounding(context: dict | None=None, topic: str | None=None) -> str
```

Assemble whatever real, verifiable context Mnemosyne has about the
user — known facts, active goals, recent notes — into a compact
block every prompt above injects as KNOWN CONTEXT.

This does not guarantee the topic will actually be covered by any
of it (a SWOT on "switching jobs" won't magically find real job
offers if none were ever logged) — but it gives the model
something true to reason from, and the _GROUNDING_RULE instruction
on each prompt gives it an explicit, honest fallback ("give sound
general strategic reasoning instead") rather than fabricating
specifics to satisfy "be specific to the topic".

**Arguments**

- `context` (`dict | None`): Conversation context (recent turns, user details and similar). Optional.
- `topic` (`str | None`): The subject. Optional.

**Returns**

- `str`: The text.

### AresEngine._strategic_plan

```python
_strategic_plan(entities: dict, context: dict) -> dict
```

Answer requests such as "help me make a strategic plan for the semester".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._format_plan

```python
_format_plan(topic: str, plan: dict) -> str
```

Write a plan as text.

**Arguments**

- `topic` (`str`): The subject.
- `plan` (`dict`): The plan.

**Returns**

- `str`: The formatted plan.

### AresEngine._analyse_risk

```python
_analyse_risk(entities: dict, context: dict) -> dict
```

Answer requests such as "analyse the risks of starting a business".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._format_risk

```python
_format_risk(topic: str, result: dict) -> str
```

Write the risks as text.

**Arguments**

- `topic` (`str`): The subject.
- `result` (`dict`): Result to inspect.

**Returns**

- `str`: The formatted risk.

### AresEngine._swot_analysis

```python
_swot_analysis(entities: dict, context: dict) -> dict
```

Answer requests such as "do a SWOT analysis for my CFD project".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._format_swot

```python
_format_swot(topic: str, result: dict) -> str
```

Write strengths, weaknesses, chances and dangers as a table.

**Arguments**

- `topic` (`str`): The subject.
- `result` (`dict`): Result to inspect.

**Returns**

- `str`: The formatted swot.

### AresEngine._decision_support

```python
_decision_support(entities: dict, context: dict) -> dict
```

Answer requests such as "I need help making a decision about switching jobs".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._format_decision

```python
_format_decision(topic: str, result: dict) -> str
```

Write a decision with its options as text.

**Arguments**

- `topic` (`str`): The subject.
- `result` (`dict`): Result to inspect.

**Returns**

- `str`: The formatted decision.

### AresEngine._premortem_analysis

```python
_premortem_analysis(entities: dict, context: dict) -> dict
```

Answer requests such as "imagine my product launch failed, why would that have happened".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._red_team

```python
_red_team(entities: dict, context: dict) -> dict
```

Argue against a plan or belief: its strongest objection, its shaky assumptions, and cheap tests.

Say, for example: "red team my plan to quit my job and freelance".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._format_premortem

```python
_format_premortem(topic: str, result: dict) -> str
```

Write as text why a plan could fail.

**Arguments**

- `topic` (`str`): The subject.
- `result` (`dict`): Result to inspect.

**Returns**

- `str`: The formatted premortem.

### AresEngine._competitive_analysis

```python
_competitive_analysis(entities: dict, context: dict) -> dict
```

Answer requests such as "analyse my competitors for my coffee shop".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._format_competitive

```python
_format_competitive(topic: str, result: dict) -> str
```

Write the comparison with others as text.

**Arguments**

- `topic` (`str`): The subject.
- `result` (`dict`): Result to inspect.

**Returns**

- `str`: The formatted competitive.

### AresEngine._contingency_plan

```python
_contingency_plan(entities: dict, context: dict) -> dict
```

Answer requests such as "give me a backup plan in case my funding falls through".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._format_contingency

```python
_format_contingency(topic: str, result: dict) -> str
```

Write as text what to do when something goes wrong.

**Arguments**

- `topic` (`str`): The subject.
- `result` (`dict`): Result to inspect.

**Returns**

- `str`: The formatted contingency.

### AresEngine._war_room_briefing

```python
_war_room_briefing(entities: dict, context: dict) -> dict
```

Answer requests such as "give me a full briefing on the CFD project".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._format_war_room

```python
_format_war_room(topic: str, result: dict, had_prior_context: bool) -> str
```

Write a full analysis as text.

**Arguments**

- `topic` (`str`): The subject.
- `result` (`dict`): Result to inspect.
- `had_prior_context` (`bool`): Whether something was known before.

**Returns**

- `str`: The formatted war room.

### AresEngine._db

```python
_db() -> AresDB
```

Open the database of decisions on first use.

**Returns**

- `AresDB`: The database of decisions on first use.

### AresEngine._extract_options

```python
_extract_options(entities: dict) -> str
```

Options as a comma-separated string: the `options` entity if present,
else a best-effort "or"/comma split of the raw query. Shared by
decision_support and career_ranking.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `str`: The parsed options.

### AresEngine._top_score

```python
_top_score(options_analysis) -> float | None
```

Highest numeric 0-10 score among decision_support's options.

**Arguments**

- `options_analysis`: What is known about each option.

**Returns**

- `float | None`: Highest numeric 0-10 score among decision_support's options.

### AresEngine._parse_delay_days

```python
_parse_delay_days(text: str) -> int | None
```

'in 2 weeks', 'three months', 'tomorrow', 'next week' -> days (1-730).

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `int | None`: The parsed delay days.

### AresEngine._schedule_reminder

```python
_schedule_reminder(text: str, days: int) -> str | None
```

Add a Mnemosyne reminder `days` from now. Returns the ISO due time, or None.

**Arguments**

- `text` (`str`): The text to work on.
- `days` (`int`): Number of days.

**Returns**

- `str | None`: The ISO due time, or None. None if ``key in nudged`` or ``not res or
  res.get('proposed')``.

### AresEngine._decision_matrix

```python
_decision_matrix(entities: dict) -> dict
```

Rank options by the user's own weighted scores and say what would change the answer. The decision is
logged like a plan, so "how did it turn out" can be recorded later.

Say, for example: "salary: A 8, B 6 (weight 3); growth: A 5, B 9 (weight 2)".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._record_decision

```python
_record_decision(kind: str, topic: str, summary: str, options=None, predicted_confidence: float | None=None) -> tuple[int | None, str]
```

Remember an analysis so it can be revisited and given an outcome.
Returns (decision_id, note); note is non-empty only when a review
reminder was auto-scheduled. Never raises: tracking is a bonus and
must not break the analysis itself.

**Arguments**

- `kind` (`str`): Kind of item.
- `topic` (`str`): The subject.
- `summary` (`str`): The decision in short.
- `options`: Settings. Optional.
- `predicted_confidence` (`float | None`): How sure the advice was. Optional.

**Returns**

- `tuple[int | None, str]`: In this order: ``decision_id`` and ``note``.

### AresEngine._calibration

```python
_calibration() -> dict | None
```

Compare past predicted confidence with how things actually turned out
(success 1, mixed 0.5, failure 0). None until there are enough
resolved decisions to say anything.

**Returns**

- `dict | None`: A dictionary with ``n``, ``mean_predicted``, ``actual_rate``, ``gap`` and
  ``weight``. None if ``Exception`` is caught or ``n < _MIN_CALIBRATION_SAMPLES``.

### AresEngine._calibrated

```python
_calibrated(raw: float, cal: dict) -> float
```

Correct how sure you are by how often you were right before.

**Arguments**

- `raw` (`float`): How sure the advice was before past results were counted.
- `cal` (`dict`): How right you were in the past at each level of certainty.

**Returns**

- `float`: The number.

### AresEngine._with_track_record

```python
_with_track_record(response: str, data: dict, raw_conf: float | None) -> str
```

Append a calibrated-confidence note once enough outcomes exist.

**Arguments**

- `response` (`str`): Response to inspect.
- `data` (`dict`): Input data.
- `raw_conf` (`float | None`): How sure the advice was before past results were counted.

**Returns**

- `str`: The text.

### AresEngine._parse_criteria

```python
_parse_criteria(raw) -> dict[str, int]
```

'salary:5, location, growth:4' (or a list) -> {name: weight 1-5}.

**Arguments**

- `raw`: What the language model wrote.

**Returns**

- `dict[str, int]`: The parsed criteria.

### AresEngine._match_scores

```python
_match_scores(raw_scores, criteria: dict[str, int]) -> dict[str, float]
```

Map whatever keys the model used back onto the requested criteria.

**Arguments**

- `raw_scores`: The scores as they were read.
- `criteria` (`dict[str, int]`): What counts, with its weight.

**Returns**

- `dict[str, float]`: What was collected, with ``str`` keys.

### AresEngine._career_ranking

```python
_career_ranking(entities: dict, context: dict) -> dict
```

Answer requests such as "rank my GATE options: M.Tech, PSU, private job".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._format_career

```python
_format_career(topic: str, data: dict) -> str
```

Write the advice on your career as text.

**Arguments**

- `topic` (`str`): The subject.
- `data` (`dict`): Input data.

**Returns**

- `str`: The formatted career.

### AresEngine._schedule_review

```python
_schedule_review(entities: dict, context: dict) -> dict
```

Answer requests such as "remind me to revisit my job decision in 2 weeks".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._parse_outcome

```python
_parse_outcome(text: str) -> str | None
```

Read an outcome from words: success, failure or mixed; None when unclear.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str | None`: The parsed outcome.

### AresEngine._record_outcome

```python
_record_outcome(entities: dict, context: dict) -> dict
```

Answer requests such as "the move to the new team worked out well".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._outcome_stats

```python
_outcome_stats(entities: dict, context: dict) -> dict
```

Answer requests such as "how have my past decisions turned out".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._simulate_outcomes

```python
_simulate_outcomes(entities: dict, context: dict) -> dict
```

Answer requests such as "simulate this: 60% chance of gaining 10 lakh, 40% chance of
losing 2 lakh".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._detect_analysis

```python
_detect_analysis(text: str) -> str | None
```

Internal intent named in *text*, by earliest keyword match.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `str | None`: Internal intent named in *text*, by earliest keyword match.

### AresEngine._playbook_name_from_text

```python
_playbook_name_from_text(raw: str) -> str
```

Take the name out of a request to save a playbook.

**Arguments**

- `raw` (`str`): Your own words.

**Returns**

- `str`: The name out of a request to save a playbook.

### AresEngine._save_playbook

```python
_save_playbook(entities: dict, context: dict) -> dict
```

Answer requests such as "save a playbook called job offer that runs a premortem and
always considers salary, growth and commute".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._list_playbooks

```python
_list_playbooks(entities: dict, context: dict) -> dict
```

Answer requests such as "what playbooks do I have".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._lookup_playbook

```python
_lookup_playbook(entities: dict) -> tuple[dict | None, str]
```

(playbook, original_text_searched). Exact name first, then name-in-sentence.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `tuple[dict | None, str]`: (playbook, original_text_searched).

### AresEngine._run_playbook

```python
_run_playbook(entities: dict, context: dict) -> dict
```

Answer requests such as "run my job offer playbook on the Bangalore offer".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AresEngine._delete_playbook

```python
_delete_playbook(entities: dict, context: dict) -> dict
```

Answer requests such as "delete the job offer playbook".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.
