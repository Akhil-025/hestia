# modules/mnemosyne/engine.py

[Source](../../../../modules/mnemosyne/engine.py) · [Index](../../README.md)

MnemosyneEngine: unified entry point for memory, goals, and summarisation.

## _utc_now

```python
_utc_now() -> str
```

Return the current UTC time as an ISO-8601 string.

**Returns**

- `str`: The current UTC time as an ISO-8601 string.

## _readable

```python
_readable(key: str) -> str
```

Convert a snake_case key to a human-readable label.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `str`: The converted value.

## _months_delta

```python
_months_delta(months: float)
```

A timedelta approximating *months* calendar months (30.44 days/month average).

**Arguments**

- `months` (`float`): How many months.

**Returns**

- A timedelta approximating *months* calendar months (30.44 days/month average).

## _normalise_key

```python
_normalise_key(key: str) -> str
```

Lowercase, underscore-stripped form of a fact key, for fuzzy-matching similar keys.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `str`: The cleaned key.

## _relative_day

```python
_relative_day(ts: datetime) -> str
```

'today' / 'yesterday' / 'on Tuesday' / 'on 2026-01-15' relative to now, for provenance phrasing.

**Arguments**

- `ts` (`datetime`): The time.

**Returns**

- `str`: The text.

## _ok

```python
_ok(response: str, data: Optional[dict]=None, confidence: float=0.9) -> dict
```

Build a normal answer.

**Arguments**

- `response` (`str`): Response to inspect.
- `data` (`Optional[dict]`): Input data. Optional.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _miss

```python
_miss(response: str="I don't have anything on that.") -> dict
```

Build an answer for something that wasn't found.

**Arguments**

- `response` (`str`): Response to inspect. Defaults to ``"I don't have anything on that."``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## MnemosyneEngine

```python
class MnemosyneEngine(KnowledgeMixin, NotesMixin, MnemosyneExtensionsMixin, BaseModule)
```

Unified entry point for memory, goals, and summarisation.

Responsibilities
----------------
- Persist and retrieve interactions via SQLite (MnemosyneDB).
- Provide semantic recall via an optional ChromaDB vector store.
- Delegate periodic summarisation to an optional Summariser.
- Expose a stable `handle` / `can_handle` interface for the dispatcher.

### MnemosyneEngine.__init__

```python
__init__(hestia_llm: Any) -> None
```

Initialise the ``MnemosyneEngine``.

**Arguments**

- `hestia_llm` (`Any`): Hestia's language model.

### MnemosyneEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Return whether this module handles *intent*.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True if this module handles *intent*, otherwise False.

### MnemosyneEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Route an intent to the appropriate handler.

Returns a response dict with keys: response, data, confidence.
Never raises; errors are caught and returned as low-confidence misses.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneEngine._dispatch

```python
_dispatch(intent: str, entities: dict, context: dict) -> dict
```

Route *intent* to the handler that answers it.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneEngine._handle_recall

```python
_handle_recall(query: str) -> dict
```

Answer what is remembered about something.

**Arguments**

- `query` (`str`): The user's query.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneEngine._handle_get_user_info

```python
_handle_get_user_info(entities: dict, query: str) -> dict
```

`or ""` (not just a `.get(..., "")` default) because the NLU can emit the key explicitly as None
(present but empty) rather than omitting it — a plain default only covers the missing-key case
and `.strip()` on None would raise, turning this into a generic "something went wrong" instead
of falling through to recall.

Say, for example: "what do you know about me" or "tell me about myself".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `query` (`str`): The user's query.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneEngine._handle_learn_fact

```python
_handle_learn_fact(entities: dict) -> dict
```

Save a fact about you, and say when it contradicts an older one.

Say, for example: "learn this fact: my sister's name is Priya" or "remember that I'm
allergic to peanuts".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneEngine._handle_forget_fact

```python
_handle_forget_fact(entities: dict) -> dict
```

Forget a remembered fact — a single one by exact key, or every
fact matching a pattern ("forget everything about
X"). Both paths are gated by the orchestrator's confirmation
mechanism (see HestiaOrchestrator._resolve_pending): the first
call shows what's about to be forgotten and asks for confirmation
instead of deleting immediately — forgetting is not undoable, and
doubly so for a bulk delete.

Say, for example: "forget that I'm allergic to peanuts".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneEngine.undo_action

```python
undo_action(intent: str) -> Any
```

How "undo that" takes back what a snapshot can't see: a note is written with the conversation, after the reply.

**Arguments**

- `intent` (`str`): What was done.

**Returns**

- `Any`: Something to call that says whether it worked; None for other intents.

### MnemosyneEngine._handle_forget_matching

```python
_handle_forget_matching(entities: dict, pattern: str) -> dict
```

Find the facts that a request to forget means, and ask before deleting.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `pattern` (`str`): Pattern to match.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneEngine.push

```python
push(user_text: str, hestia_response: str, intent: str, source_device: str='hestia') -> None
```

Persist an interaction and trigger summarisation if due.

**Arguments**

- `user_text` (`str`): What you said.
- `hestia_response` (`str`): What Hestia answered.
- `intent` (`str`): Intent name.
- `source_device` (`str`): The device you spoke to. Defaults to ``'hestia'``.

### MnemosyneEngine.route_personal

```python
route_personal(text: str) -> Optional[dict]
```

Recognise a request about a fact or note you stored (modules/mnemosyne/route.py).

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[dict]`: ``intent`` and ``entities``, or None.

### MnemosyneEngine._summarise_later

```python
_summarise_later() -> None
```

Write the summary once you have been quiet for a while, on a thread of its own.

### MnemosyneEngine.remember

```python
remember(query: str, n: int=5) -> str
```

Semantic recall over summaries and facts.

Returns a natural-language string or an empty string when nothing
is found (callers decide how to phrase the fallback).

**Arguments**

- `query` (`str`): The user's query.
- `n` (`int`): How many items to return. Defaults to ``5``.

**Returns**

- `str`: A natural-language string or an empty string when nothing is found .

### MnemosyneEngine._web_results

```python
_web_results(query: str, n: int=5) -> list[dict]
```

Memories reached through the memory web, shaped like the other recall results. Facts it reaches are
reported under their own key so they dedupe with keyword and vector hits.

**Arguments**

- `query` (`str`): The user's query.
- `n` (`int`): How many items to return. Defaults to ``5``.

**Returns**

- `list[dict]`: Memories reached through the memory web, shaped like the other recall
  results.

### MnemosyneEngine._keyword_recall

```python
_keyword_recall(query: str, n: int=5) -> list[dict]
```

BM25 over facts and summaries in SQLite, shaped like vector-store results (score 0.5-1.0).

**Arguments**

- `query` (`str`): The user's query.
- `n` (`int`): How many items to return. Defaults to ``5``.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

### MnemosyneEngine.personal_context

```python
personal_context(query: str='', recent: int=3, k: int=5) -> str
```

Compact context for a chat reply: the user's name, what's relevant to *query*, facts marked important, and
the last few exchanges. Empty when memory holds nothing useful. Read-only (recall does not bump counts).

**Arguments**

- `query` (`str`): The words to look for. Defaults to ``''``.
- `recent` (`int`): How many of the latest facts to include. Defaults to ``3``.
- `k` (`int`): How many items to return. Defaults to ``5``.

**Returns**

- `str`: The text.

### MnemosyneEngine._may_use

```python
_may_use(key: str, value: str, query: str) -> bool
```

Whether a fact may go into this prompt (secrets never; private facts only when asked about, and not for guests).

**Arguments**

- `key` (`str`): The fact's key.
- `value` (`str`): Its value.
- `query` (`str`): What was asked.

**Returns**

- `bool`: True if so.

### MnemosyneEngine.learn

```python
learn(key: str, value: str, source: str='user', confidence: Optional[float]=None) -> dict
```

Persist a key/value fact to SQLite and the vector store.

Returns {"deduplicated": bool, "matched_key": Optional[str]} —
every existing caller (several modules call this as a fire-and-
forget statement and never inspected the old None return) is
unaffected by this becoming a dict instead of None.

Deduplication only applies when *key* doesn't already exist:
an update to an existing key is deliberate (the caller already
knows the key) and goes through the normal upsert untouched. Only
for a genuinely NEW key is the value checked against existing
facts' values — if it closely matches one under a DIFFERENT key,
that existing fact's reference count is bumped instead of writing
a near-duplicate second copy.

**Arguments**

- `key` (`str`): Lookup key.
- `value` (`str`): The value to work on.
- `source` (`str`): Where the data came from. Defaults to ``'user'``.
- `confidence` (`Optional[float]`): How sure the answer is, from 0 to 1. Optional.

**Returns**

- `dict`: A dictionary with ``deduplicated``, ``matched_key`` and ``conflict``.

**Raises**

- `ValueError`: If ``not key or not value``.

### MnemosyneEngine.forget

```python
forget(key: str) -> None
```

Remove a fact from SQLite and the vector store.

**Arguments**

- `key` (`str`): Lookup key.

**Raises**

- `ValueError`: If ``not key``.

### MnemosyneEngine.trigger_summarise

```python
trigger_summarise() -> None
```

Externally trigger an immediate summarisation run.

### MnemosyneEngine.add_summary

```python
add_summary(period_start: str, period_end: str, content: str, topic: str, interaction_count: int) -> int
```

Write a summary to SQLite and embed it in the vector store.

**Arguments**

- `period_start` (`str`): When the time begins.
- `period_end` (`str`): When the time ends.
- `content` (`str`): Content to work on.
- `topic` (`str`): The subject.
- `interaction_count` (`int`): How many exchanges were summed up.

**Returns**

- `int`: A summary to SQLite and embed it in the vector store.

**Raises**

- `ValueError`: If ``not content or not content.strip()``.

### MnemosyneEngine.get_unsummarised

```python
get_unsummarised(limit: int=50) -> list[dict]
```

Conversations that aren't part of a summary yet.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``50``.

**Returns**

- `list[dict]`: Conversations that aren't part of a summary yet.

### MnemosyneEngine.mark_summarised

```python
mark_summarised(ids: list[int]) -> None
```

Mark conversations as summed up.

**Arguments**

- `ids` (`list[int]`): The marks of the entries.

### MnemosyneEngine.add_reminder

```python
add_reminder(text: str, due_time: str) -> None
```

Ask Chronos, which owns reminders, to set one.

Kept for older callers. The reminder is set through a plan step, so it
lands in Chronos's store, not in Mnemosyne's.

**Arguments**

- `text` (`str`): What to be reminded of.
- `due_time` (`str`): When, as an ISO date and time.

**Raises**

- `ValueError`: If ``not text or not due_time``.

### MnemosyneEngine.get_due_reminders

```python
get_due_reminders() -> list[dict]
```

Return the reminders that are due now, from Chronos.

**Returns**

- `list[dict]`: The due reminders (empty when Chronos isn't available).

### MnemosyneEngine.mark_reminder_done

```python
mark_reminder_done(rid: int) -> None
```

Kept for older callers; it does nothing.

Chronos marks its own reminders done when they fire, so Mnemosyne no
longer changes reminder state.

**Arguments**

- `rid` (`int`): Ignored.

### MnemosyneEngine.inbox_items

```python
inbox_items() -> list[dict]
```

Facts due for spaced-repetition review today. Read-only.

**Returns**

- `list[dict]`: Facts due for spaced-repetition review today.

### MnemosyneEngine.after_undo

```python
after_undo(restored: dict) -> None
```

core/undo.py put rows back into SQLite; put restored facts back into the vector store too, so semantic
recall finds them again.

**Arguments**

- `restored` (`dict`): What was put back.

### MnemosyneEngine.query_preference

```python
query_preference(params: dict) -> Any
```

One stored preference, such as ``location``.

**Arguments**

- `params` (`dict`): ``key``, the preference name.

**Returns**

- `Any`: The preference value, or None.

### MnemosyneEngine.query_device_location

```python
query_device_location(params: dict) -> Optional[dict]
```

Where the device was last reported to be.

**Arguments**

- `params` (`dict`): Unused.

**Returns**

- `Optional[dict]`: ``lat``, ``lon``, ``source``, ``label`` and ``updated_at``, or None.

### MnemosyneEngine.query_location_label

```python
query_location_label(params: dict) -> Optional[str]
```

A readable name for the device's current position.

**Arguments**

- `params` (`dict`): Unused.

**Returns**

- `Optional[str]`: Such as ``"Andheri, Mumbai"``, or None.

### MnemosyneEngine.query_context_facts

```python
query_context_facts(params: dict) -> str
```

The most useful facts about the user, as text for a prompt.

**Arguments**

- `params` (`dict`): What to ask for.

**Returns**

- `str`: One fact per line.

### MnemosyneEngine.query_study_topics

```python
query_study_topics(params: dict) -> dict
```

The topics of a subject you gave a syllabus for, with how well you know each.

**Arguments**

- `params` (`dict`): ``subject``; the latest when empty.

**Returns**

- `dict`: ``subject`` and ``topics`` (``name``, ``mastery`` from 0 to 1, ``tried``, ``needs``); empty without a syllabus.

### MnemosyneEngine.query_last_answer

```python
query_last_answer(params: dict) -> str
```

What Hestia answered last, leaving out what she said about work on the screen.

**Arguments**

- `params` (`dict`): Unused.

**Returns**

- `str`: The answer, or "".

### MnemosyneEngine.query_diet

```python
query_diet(params: dict) -> list[str]
```

Facts about you that name a way of eating, such as vegetarian, for whoever plans food.

**Arguments**

- `params` (`dict`): Unused.

**Returns**

- `list[str]`: ``key: value`` each; facts about other people are left out.

### MnemosyneEngine.query_allergies

```python
query_allergies(params: dict) -> list[str]
```

Facts that mention an allergy or intolerance, for whoever suggests food.

**Arguments**

- `params` (`dict`): Unused.

**Returns**

- `list[str]`: One ``key: value`` each.

### MnemosyneEngine.query_recall

```python
query_recall(params: dict) -> str
```

What Hestia remembers about a topic.

**Arguments**

- `params` (`dict`): ``query`` and optional ``n`` (default 5).

**Returns**

- `str`: The recalled memories as text.

### MnemosyneEngine.query_recent_talk

```python
query_recent_talk(params: dict) -> list[dict]
```

What was asked and answered lately, for Hestia's look at her own mistakes.

**Arguments**

- `params` (`dict`): ``days`` (1 to 31, default 7).

**Returns**

- `list[dict]`: ``query``, ``response``, ``intent`` and ``pushed_at``, oldest first.

### MnemosyneEngine.query_recent_notes

```python
query_recent_notes(params: dict) -> list[str]
```

The latest notes the user took.

**Arguments**

- `params` (`dict`): What to ask for.

**Returns**

- `list[str]`: Note texts, newest first.

### MnemosyneEngine.on_papers_discovered

```python
on_papers_discovered(envelope: dict) -> None
```

Write the new-papers digest to your notes vault.

**Arguments**

- `envelope` (`dict`): The ``paper.discovered`` event.

### MnemosyneEngine.on_fact_observed

```python
on_fact_observed(envelope: dict) -> None
```

Store a fact another module observed, tagged with that module as its source.

**Arguments**

- `envelope` (`dict`): The ``fact.observed`` event.

### MnemosyneEngine.on_topic_followed

```python
on_topic_followed(envelope: dict) -> None
```

Remember that you follow a research topic.

**Arguments**

- `envelope` (`dict`): The ``topic.followed`` event.

### MnemosyneEngine.on_topic_unfollowed

```python
on_topic_unfollowed(envelope: dict) -> None
```

Forget that you follow a research topic.

**Arguments**

- `envelope` (`dict`): The ``topic.unfollowed`` event.

### MnemosyneEngine.get_context

```python
get_context() -> dict
```

Return a lightweight context snapshot for NLU enrichment.
Never raises; returns an empty dict on failure.

**Returns**

- `dict`: A dictionary with ``mnemosyne_facts``, ``mnemosyne_goals``,
  ``mnemosyne_summaries``, ``mnemosyne_recent``, ``mnemosyne_top_facts`` and
  ``device_location``.

### MnemosyneEngine.set_device_location

```python
set_device_location(lat: float, lon: float, source: str='unknown', label: Optional[str]=None) -> None
```

Persist the device's current coordinates.

**Arguments**

- `lat` (`float`): Latitude in degrees.
- `lon` (`float`): Longitude in degrees.
- `source` (`str`): Where the data came from. Defaults to ``'unknown'``.
- `label` (`Optional[str]`): Label text. Optional.

### MnemosyneEngine.add_location_listener

```python
add_location_listener(callback: Any) -> None
```

Register ``callback(lat, lon, source)`` to run on each location update.

**Arguments**

- `callback` (`Any`): Function to call.

### MnemosyneEngine.get_device_location

```python
get_device_location() -> Optional[dict]
```

Return the last known {"lat", "lon", "source", "label", "updated_at"}
dict, or None if no location has ever been recorded. Never raises —
a malformed stored value is treated as "no location" rather than
breaking every caller of get_context().

**Returns**

- `Optional[dict]`: The last known {"lat", "lon", "source", "label", "updated_at"} dict.

### MnemosyneEngine.ensure_device_location_via_ip

```python
ensure_device_location_via_ip(timeout: float=3.0) -> Optional[dict]
```

Lowest-priority location source: IP-based geolocation, used only
when nothing more precise has been recorded yet.

Priority, per the device-location design, is:
  1. Browser GPS   (web_ui.py POST /api/location)
  2. Telegram location share (core/telegram_bot.py)
  3. IP lookup     (this method — CLI-only sessions have no sensor)

A no-op if a location is already stored (whatever its source — this
deliberately never overwrites a more precise GPS/Telegram fix with a
coarser IP-based one). Best-effort: network failures are logged and
swallowed rather than raised, since this is a convenience fallback,
not a required startup step.

**Arguments**

- `timeout` (`float`): Timeout in seconds. Defaults to ``3.0``.

**Returns**

- `Optional[dict]`: A dictionary with the details. None when there is nothing to give.

### MnemosyneEngine.get_location_label

```python
get_location_label(timeout: float=4.0) -> Optional[str]
```

Short place name for the live device location (e.g. "Powai, Mumbai").

Uses the stored label if it has one. GPS and Telegram fixes carry none,
so it is looked up once from OpenStreetMap Nominatim (no key) and saved
back so later calls cost nothing. Returns None if there is no location.

**Arguments**

- `timeout` (`float`): Timeout in seconds. Defaults to ``4.0``.

**Returns**

- `Optional[str]`: Short place name for the live device location (e.g. None if ``not loc``
  or ``Exception`` is caught.

### MnemosyneEngine.get_stats

```python
get_stats() -> dict
```

Return aggregate statistics using SQL COUNT queries.

**Returns**

- `dict`: A dictionary with ``total_interactions``, ``notes``, ``facts_known`` and
  ``unique_intents``.

### MnemosyneEngine.get_recent

```python
get_recent(limit: int=5) -> list[dict]
```

Return the most recent interactions (matches legacy HestiaMemory API).

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``5``.

**Returns**

- `list[dict]`: The most recent interactions (matches legacy HestiaMemory API).

### MnemosyneEngine.get_preference

```python
get_preference(key: str, default: Any=None) -> Any
```

Shim for modules that expect a preference lookup.

**Arguments**

- `key` (`str`): Lookup key.
- `default` (`Any`): Value to fall back to. Optional.

**Returns**

- `Any`: What came out of it.

### MnemosyneEngine.status

```python
status() -> dict
```

Return live counts for facts, active goals, and summaries.

**Returns**

- `dict`: A dictionary with ``facts``, ``active_goals`` and ``summaries``.

### MnemosyneEngine.get_top_facts_for_context

```python
get_top_facts_for_context(limit: int=5) -> str
```

The facts that matter most, as text for a language model; private ones are left out.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``5``.

**Returns**

- `str`: The facts that matter most, as text for a language model; private ones are left
  out.

### MnemosyneEngine._score_fact

```python
_score_fact(fact: dict, now: Optional[datetime]=None) -> float
```

Blend recency, access frequency, explicit importance, and
confidence into one ranking score. Every component is normalised
to roughly [0, 1] before weighting, so the weights above are
directly comparable to each other rather than needing to also
absorb unit conversions.

**Arguments**

- `fact` (`dict`): The fact to rate.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `float`: The computed fact.

### MnemosyneEngine.get_top_facts_scored

```python
get_top_facts_scored(limit: int=5) -> list[dict]
```

Facts ranked by _score_fact, highest first — the replacement for pure recency.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``5``.

**Returns**

- `list[dict]`: Facts ranked by _score_fact, highest first — the replacement for pure
  recency.

### MnemosyneEngine.set_fact_importance

```python
set_fact_importance(key: str, importance: float) -> bool
```

Explicitly weight a fact's ranking. Returns False if the key doesn't exist.

**Arguments**

- `key` (`str`): Lookup key.
- `importance` (`float`): How important it is.

**Returns**

- `bool`: True for yes, False for no.

### MnemosyneEngine.run_decay_check

```python
run_decay_check(months: float=_DEFAULT_STALE_MONTHS) -> list[dict]
```

Flag facts not accessed in *months* months. Returns the newly-
flagged facts (empty if nothing qualified or everything
qualifying was already flagged from a previous run).

**Arguments**

- `months` (`float`): How many months. Defaults to ``_DEFAULT_STALE_MONTHS``.

**Returns**

- `list[dict]`: The newly flagged facts .

### MnemosyneEngine.get_stale_facts_for_review

```python
get_stale_facts_for_review(limit: int=50) -> list[dict]
```

Previously-flagged stale facts, for a review UI or digest.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``50``.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

### MnemosyneEngine.check_for_contradiction

```python
check_for_contradiction(key: str, value: str) -> Optional[dict]
```

If an EXISTING fact has a similarly-named key but a different
value, return {"key": ..., "value": ...} for it — a candidate
contradiction to surface to the user, never to block on. None if
nothing looks like a conflict.

**Arguments**

- `key` (`str`): Lookup key.
- `value` (`str`): The value to work on.

**Returns**

- `Optional[dict]`: A dictionary with the details. None if ``Exception`` is caught.

### MnemosyneEngine._add_fact_vector

```python
_add_fact_vector(key: str, value: str, metadata: dict) -> None
```

Write a fact to the vector store. The embedded text is "<key>: <value>"
so recall by KEY works ("what is my favourite color" -> favourite_color
= teal); the stored document stays the bare value. Stores whose add()
has no `embed_text` parameter (older/fake stores) get the value only.

**Arguments**

- `key` (`str`): Lookup key.
- `value` (`str`): The value to work on.
- `metadata` (`dict`): More about the entry.

### MnemosyneEngine.reindex_facts

```python
reindex_facts() -> int
```

One-shot upgrade: re-embed existing facts with their key so recall by
key works for facts learned before that change. Returns the number
re-embedded (0 when the store doesn't support it).

**Returns**

- `int`: One-shot upgrade: re-embed existing facts with their key so recall by key works for
  facts learned before that change.

### MnemosyneEngine._find_duplicate_value

```python
_find_duplicate_value(key: str, value: str) -> Optional[str]
```

Return an existing DIFFERENT key whose stored value closely matches *value*, or None.

**Arguments**

- `key` (`str`): Lookup key.
- `value` (`str`): The value.

**Returns**

- `Optional[str]`: An existing DIFFERENT key whose stored value closely matches *value*, or
  None.

### MnemosyneEngine._provenance_phrase

```python
_provenance_phrase(created_at: Optional[str], source: Optional[str], confidence: Optional[float]=None, stale: bool=False) -> str
```

*confidence* below _LOW_CONFIDENCE and a *stale* flag are
voiced too, so recall can say it is unsure. Both default to "say
nothing", so older two-argument callers are unchanged.

A short "(you told me this on Tuesday)" / "(inferred)" clause,
or "" when there's nothing useful to say (no timestamp, or a
malformed one — never raises trying to build this).

**Arguments**

- `created_at` (`Optional[str]`): When it was made.
- `source` (`Optional[str]`): Where the data came from.
- `confidence` (`Optional[float]`): How sure the answer is, from 0 to 1. Optional.
- `stale` (`bool`): Whether the fact may be out of date. Defaults to ``False``.

**Returns**

- `str`: The text.

### MnemosyneEngine.recall_on_date

```python
recall_on_date(date_str: str) -> str
```

A first-class dated query — "what did I say on Tuesday" —
distinct from semantic search (remember()), which has no notion
of "on this specific day" at all. *date_str* must already be
normalised to YYYY-MM-DD (callers resolve free text like
"last Tuesday" via dateparser before calling this — see
CoreModule/MnemosyneEngine's intent handler).

**Arguments**

- `date_str` (`str`): The day as you said it.

**Returns**

- `str`: A first-class dated query — "what did I say on Tuesday" — distinct from semantic
  search (remember()), which has no notion of "on this specific day" at all.

### MnemosyneEngine._format_dated_recall

```python
_format_dated_recall(interactions: list[dict], facts: list[dict]) -> str
```

Write what was talked about on a day.

**Arguments**

- `interactions` (`list[dict]`): The exchanges.
- `facts` (`list[dict]`): The facts to use.

**Returns**

- `str`: The formatted dated recall.

### MnemosyneEngine.recall_between

```python
recall_between(start, end) -> str
```

Dated recall over an inclusive LOCAL date range; "" when nothing was recorded.

**Arguments**

- `start`: Start of the range.
- `end`: End of the range.

**Returns**

- `str`: Dated recall over an inclusive LOCAL date range; "" when nothing was recorded.

### MnemosyneEngine.find_matching_facts

```python
find_matching_facts(pattern: str) -> list[str]
```

Fact keys containing *pattern* as a substring — candidates for bulk forget.

**Arguments**

- `pattern` (`str`): A part of the name to look for.

**Returns**

- `list[str]`: Fact keys containing *pattern* as a substring — candidates for bulk forget.

### MnemosyneEngine.forget_matching

```python
forget_matching(keys: list[str]) -> list[str]
```

Forget every fact in *keys* (SQL row + vector store entry each).
Returns the keys actually removed. Reuses forget() per-key rather
than a bulk SQL statement so each deletion gets the same vector-
store cleanup and error isolation forget() already has — one bad
vector-store delete must not abort the rest of the batch.

**Arguments**

- `keys` (`list[str]`): The names of the details to try, in this order.

**Returns**

- `list[str]`: The keys actually removed.

### MnemosyneEngine.export_memory

```python
export_memory(fmt: str='json') -> str
```

Full facts/goals/summaries dump (no row cap). Reachable via the export_memory intent, /api/mnemosyne/export and scripts/export_memory.py.

**Arguments**

- `fmt` (`str`): The kind of file. Defaults to ``'json'``.

**Returns**

- `str`: Full facts/goals/summaries dump (no row cap).

### MnemosyneEngine.export_memory_to_file

```python
export_memory_to_file(fmt: str='json', directory: Optional[str]=None) -> dict
```

Write a timestamped export; returns {path, format, facts, summaries, goals}.

**Arguments**

- `fmt` (`str`): The kind of file. Defaults to ``'json'``.
- `directory` (`Optional[str]`): Directory to work in. Optional.

**Returns**

- `dict`: A timestamped export.

### MnemosyneEngine.get_memory_dashboard

```python
get_memory_dashboard() -> dict
```

Facts/goals/summaries/interaction counts, stale-fact count, DB
size on disk, and embedding count — everything `get_memory_stats`
already had, plus the size/cost signals that method didn't cover.

**Returns**

- `dict`: A dictionary with the details.

### MnemosyneEngine.digest_due

```python
digest_due(period: str, now: Optional[datetime]=None) -> bool
```

Is a *period* digest owed? Persisted (newest ``<period>_digest`` row) so
the cadence survives restarts. With no digest yet, one is owed once the
oldest summary is a full period old.

**Arguments**

- `period` (`str`): Is a *period* digest owed?
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `bool`: True for yes, False for no.

### MnemosyneEngine.generate_periodic_digest

```python
generate_periodic_digest(period: str='weekly') -> Optional[str]
```

Roll up recent summaries into one higher-level digest via the LLM
and store it (topic="weekly_digest"/"monthly_digest") so it shows
up in recall/remember() like any other summary. Returns the
digest text, or None if there was nothing to summarise or
generation failed — logged either way, never raised.

**Arguments**

- `period` (`str`): ``week`` or ``month``. Defaults to ``'weekly'``.

**Returns**

- `Optional[str]`: The generated periodic digest.

### MnemosyneEngine._format_result

```python
_format_result(result: dict) -> str
```

Convert a vector-store search result into a readable sentence.

**Arguments**

- `result` (`dict`): Result to inspect.

**Returns**

- `str`: The formatted result.
