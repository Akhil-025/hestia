# modules/mnemosyne/extensions.py

[Source](../../../../modules/mnemosyne/extensions.py) · [Index](../../README.md)

The user-facing half of the extended Mnemosyne features, kept out of
engine.py (already ~1200 lines) as a mixin that ``MnemosyneEngine`` inherits:

  - knowledge graph          graph_connections  (+ /api/mnemosyne/graph)
  - spaced repetition        add_study_fact, review_study
  - quizzes & weak-spot map  start_quiz, answer_quiz, quiz_performance
  - Obsidian vault sync      obsidian_sync
  - episodic clustering      recall_episode
  - stale-fact review        review_stale_facts
  - memory export            export_memory      (+ /api/mnemosyne/export)
  - fact importance          set_fact_importance
  - dated recall             recall_on_date
  - memory dashboard         get_memory_stats   (+ /api/mnemosyne/dashboard)

Every component is constructed defensively: if one fails to open, Mnemosyne
still starts and that feature answers with a plain "unavailable" message,
rather than a broken memory module taking Hestia's core down with it.

Multi-turn flows (quiz questions, review cards) reuse the orchestrator's
existing slot-fill mechanism: a handler that wants the user's
next reply returns ``needs_clarification`` + ``missing_slot="answer"``, and
the orchestrator feeds the reply back to the same intent as
``entities["answer"]``. Session state lives on the engine (single user).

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
_miss(response: str) -> dict
```

Build an answer for something that wasn't found.

**Arguments**

- `response` (`str`): Response to inspect.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _ask

```python
_ask(question: str, slot_entities: dict) -> dict
```

Hold the conversation for one more reply (orchestrator slot-fill).

**Arguments**

- `question` (`str`): The user's question.
- `slot_entities` (`dict`): The details that are already known.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _readable

```python
_readable(key: str) -> str
```

Write a fact's name as plain words.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `str`: A fact's name as plain words.

## _n

```python
_n(count: int, singular: str, plural: Optional[str]=None) -> str
```

'1 fact' / '3 facts' (or an explicit plural, e.g. 'summaries').

**Arguments**

- `count` (`int`): How many there are.
- `singular` (`str`): The word for one.
- `plural` (`Optional[str]`): The word for several; made with an "s" when left out.

**Returns**

- `str`: The text.

## _human_bytes

```python
_human_bytes(n: float) -> str
```

Write a size with a fitting unit.

**Arguments**

- `n` (`float`): The size in bytes.

**Returns**

- `str`: A size with a fitting unit.

## _ago

```python
_ago(ts) -> str
```

'3 days ago' / '5 weeks ago' / '8 months ago' for a stored timestamp.

**Arguments**

- `ts`: The time.

**Returns**

- `str`: The text.

## _text

```python
_text(entities: dict, *names: str) -> str
```

Read the first detail that holds text.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `*names` (`str`): The names to try, in this order.

**Returns**

- `str`: The first detail that holds text.

## _arg_from_raw

```python
_arg_from_raw(kind: str, raw: str, group: str='t') -> str
```

Take the subject out of a request, by the kind of request.

**Arguments**

- `kind` (`str`): Kind of item.
- `raw` (`str`): Your own words.
- `group` (`str`): Which part of the match to take. Defaults to ``'t'``.

**Returns**

- `str`: The subject.

## MnemosyneExtensionsMixin

```python
class MnemosyneExtensionsMixin
```

Mixed into MnemosyneEngine. Requires: self.db, self.config, self.hestia_llm, self.vector_store.

### MnemosyneExtensionsMixin._init_extensions

```python
_init_extensions() -> None
```

Start the further abilities; one that fails doesn't stop the others.

### MnemosyneExtensionsMixin.configure_extensions

```python
configure_extensions(cfg: Optional[dict]) -> None
```

Apply the ``mnemosyne:`` block of laptop_config.yaml. Recognised
keys (all optional; everything risky is off by default)::

    obsidian: {enabled, vault_path, subfolder, writeback}
    papers:   {enabled, max_new_per_query, lookback_days, docs_dir}
    episodes: {use_embeddings}

**Arguments**

- `cfg` (`Optional[dict]`): Configuration mapping.

### MnemosyneExtensionsMixin.attach_athena

```python
attach_athena(athena: Any) -> None
```

Kept so older wiring still runs; it does nothing.

Quiz passages now come from Athena through the Query Port (``passages``), and paper discovery is
Athena's own job, so Mnemosyne no longer keeps a reference to Athena.

**Arguments**

- `athena` (`Any`): Ignored.

### MnemosyneExtensionsMixin.attach_iris

```python
attach_iris(iris: Any) -> None
```

Kept so older wiring still runs; it does nothing.

Photos reach the memory web through Iris's ``media_index`` query, so Mnemosyne no longer keeps a
reference to Iris.

**Arguments**

- `iris` (`Any`): Ignored.

### MnemosyneExtensionsMixin.memory_web

```python
memory_web()
```

The web of memories, opened on first use; None when it is switched off.

**Returns**

- The web of memories, opened on first use; None when it is switched off.

### MnemosyneExtensionsMixin.sync_memory_web

```python
sync_memory_web(force: bool=False) -> dict
```

Add new or changed memories to the web; at most every two minutes unless *force*.

**Arguments**

- `force` (`bool`): Whether to do it even if nothing seems to have changed. Defaults to
  ``False``.

**Returns**

- `dict`: A dictionary with the details.

### MnemosyneExtensionsMixin.web_recall

```python
web_recall(query: str, n: int=4) -> list
```

Follow the web of memories from a question to what belongs to it.

**Arguments**

- `query` (`str`): The user's query.
- `n` (`int`): How many items to return. Defaults to ``4``.

**Returns**

- `list`: The entries, as a list.

### MnemosyneExtensionsMixin.memory_web_html

```python
memory_web_html(focus: str | None=None, max_nodes: int=220) -> str
```

The web of memories as a page.

**Arguments**

- `focus` (`str | None`): What to put in the middle. Optional.
- `max_nodes` (`int`): How many points to draw at most. Defaults to ``220``.

**Returns**

- `str`: The web of memories as a page.

### MnemosyneExtensionsMixin._memory_web_intent

```python
_memory_web_intent(entities: dict, raw: str) -> dict
```

Answer requests such as "show my memory web".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin._dispatch_extension

```python
_dispatch_extension(intent: str, entities: dict, context: dict) -> Optional[dict]
```

Send a request to the method that answers it; None when it isn't for this part.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `Optional[dict]`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin._quiz_sources

```python
_quiz_sources(subject: str) -> list[str]
```

Source text for a quiz: Athena documents first, then Obsidian notes, then facts.

**Arguments**

- `subject` (`str`): Subject line.

**Returns**

- `list[str]`: Source text for a quiz: Athena documents first, then Obsidian notes, then
  facts.

### MnemosyneExtensionsMixin._quiz_start

```python
_quiz_start(entities: dict, raw: str) -> dict
```

Begin a quiz.

Say, for example: "quiz me on thermodynamics" or "give me 3 questions on organic chemistry".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin._quiz_answer

```python
_quiz_answer(entities: dict, raw: str) -> dict
```

Judge an answer in a quiz and go on.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin._answer_label

```python
_answer_label(q: dict) -> str
```

The right answer with its letter.

**Arguments**

- `q` (`dict`): The search query.

**Returns**

- `str`: The right answer with its letter.

### MnemosyneExtensionsMixin._quiz_summary

```python
_quiz_summary(session: dict, answered: int) -> str
```

Say how the quiz went and where you are weakest.

**Arguments**

- `session` (`dict`): Session object to use.
- `answered` (`int`): How many questions were answered.

**Returns**

- `str`: The finished text.

### MnemosyneExtensionsMixin._quiz_performance

```python
_quiz_performance() -> dict
```

Say how well you do in each subject.

Say, for example: "which subjects am I weakest in" or "how did I do in the quiz".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin._study_add

```python
_study_add(entities: dict, raw: str) -> dict
```

Add study cards.

Say, for example: "add to my study material: entropy is a measure of disorder" or "make my
notes on carnot cycle flashcards".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin._study_start

```python
_study_start() -> dict
```

Begin to study the cards that are due.

Say, for example: "what's due for review today".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin._study_next_prompt

```python
_study_next_prompt(prefix: str='') -> dict
```

Ask the next study card, or finish.

**Arguments**

- `prefix` (`str`): What to say first. Defaults to ``''``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin._study_finish

```python
_study_finish(prefix: str='') -> dict
```

`prefix` carries the feedback for the card just answered — dropping it would hide the correct
answer to the final card from the user.

**Arguments**

- `prefix` (`str`): What to say first. Defaults to ``''``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin._study_answer

```python
_study_answer(entities: dict) -> dict
```

Judge an answer to a study card and plan its next review.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin.get_study_brief

```python
get_study_brief(today: Optional[date]=None) -> str
```

One line for the morning brief, or "" when nothing is due.

**Arguments**

- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `str`: One line for the morning brief, or "" when nothing is due.

### MnemosyneExtensionsMixin._graph_learn_fact

```python
_graph_learn_fact(key: str, value: str) -> None
```

Inline extraction when a fact is learned. Never raises.

**Arguments**

- `key` (`str`): Lookup key.
- `value` (`str`): The value to work on.

### MnemosyneExtensionsMixin._graph_forget_fact

```python
_graph_forget_fact(key: str) -> None
```

Remove a fact from the graph and the study cards when it is forgotten.

**Arguments**

- `key` (`str`): Lookup key.

### MnemosyneExtensionsMixin.rebuild_knowledge_graph

```python
rebuild_knowledge_graph(use_llm: bool=False) -> dict
```

(Re)extract the graph from every fact and conversation summary.
Incremental by content hash, so running it twice costs nothing the
second time. ``use_llm`` asks the local model for richer
subject/relation/object triples for summaries (slow); otherwise the
rule-based extractor is used.

**Arguments**

- `use_llm` (`bool`): ``use_llm`` asks the local model for richer subject/relation/object triples for
  summaries (slow); otherwise the rule-based extractor is used. Defaults to ``False``.

**Returns**

- `dict`: A dictionary with ``facts`` and ``summaries``.

### MnemosyneExtensionsMixin._connections

```python
_connections(entities: dict, raw: str) -> dict
```

The entity graph's typed relations ("Priya is your sister") first, then what the memory web associates.

Say, for example: "what connects to entropy" or "how is Priya connected to IIT Bombay".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin._web_connections

```python
_web_connections(entities: dict, raw: str) -> Optional[dict]
```

'what's connected to my thesis' / 'how is Nafion related to my thesis', answered from the memory web.
None hands over to the older entity graph (rebuild requests, or nothing known in the web).

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `Optional[dict]`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin._graph_query

```python
_graph_query(entities: dict, raw: str) -> dict
```

Say what is connected with something.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin.get_graph_data

```python
get_graph_data(max_nodes: int=150) -> dict
```

The graph for the page.

**Arguments**

- `max_nodes` (`int`): How many points to draw at most. Defaults to ``150``.

**Returns**

- `dict`: The graph for the page.

### MnemosyneExtensionsMixin.cluster_episodes

```python
cluster_episodes() -> dict
```

Incrementally cluster interactions logged since the last run.

**Returns**

- `dict`: A dictionary with the details.

### MnemosyneExtensionsMixin._episode_recall

```python
_episode_recall(entities: dict, raw: str) -> dict
```

Say what was talked about on a subject, and when.

Say, for example: "what were we working on about the flight to Delhi".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin._vector_add_chunks

```python
_vector_add_chunks(items: list[dict]) -> None
```

Add notes to the search by meaning.

**Arguments**

- `items` (`list[dict]`): Items to work on.

### MnemosyneExtensionsMixin._vector_delete_chunks

```python
_vector_delete_chunks(ids: list[str]) -> None
```

Remove notes from the search by meaning.

**Arguments**

- `ids` (`list[str]`): The marks of the entries.

### MnemosyneExtensionsMixin.sync_obsidian

```python
sync_obsidian() -> Optional[dict]
```

Read new and changed notes from Obsidian.

**Returns**

- `Optional[dict]`: New and changed notes from Obsidian. None if ``self.obsidian is None``.

### MnemosyneExtensionsMixin._obsidian_sync_intent

```python
_obsidian_sync_intent() -> dict
```

Answer requests such as "sync my obsidian vault".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin.write_obsidian_note

```python
write_obsidian_note(title: str, body: str, tags=None, links=None) -> Optional[str]
```

Write a NEW note into the vault's Hestia folder. None if write-back is off.

**Arguments**

- `title` (`str`): Title text.
- `body` (`str`): Body text.
- `tags`: Tags to attach. Optional.
- `links`: The notes that belong to it. Optional.

**Returns**

- `Optional[str]`: A NEW note into the vault's Hestia folder. None if ``self.obsidian is
  None or not ob.get('writeback')`` or ``Exception`` is caught.

### MnemosyneExtensionsMixin._recall_notes

```python
_recall_notes(query: str, n: int) -> list[dict]
```

Vault notes for remember(); empty unless Obsidian sync is on.

**Arguments**

- `query` (`str`): The user's query.
- `n` (`int`): How many items to return.

**Returns**

- `list[dict]`: Vault notes for remember(); empty unless Obsidian sync is on.

### MnemosyneExtensionsMixin._export_intent

```python
_export_intent(entities: dict, raw: str) -> dict
```

#44 - write a timestamped backup file and say where it is.

Say, for example: "export my memory as markdown" or "back up everything you remember about
me".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin._dated_recall_intent

```python
_dated_recall_intent(entities: dict, raw: str) -> dict
```

#48 - "what did I say last Tuesday": a calendar lookup, not semantic search.

Say, for example: "what did I say last Tuesday" or "what did I tell you on 12 March".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin._memory_stats_intent

```python
_memory_stats_intent() -> dict
```

#49 - the size/cost dashboard in one sentence.

Say, for example: "how many facts do you remember" or "how big is your memory".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin._importance_value

```python
_importance_value(entities: dict, raw: str) -> Optional[float]
```

Read how important something is to you.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `Optional[float]`: How important something is to you. None when there is nothing to give.

### MnemosyneExtensionsMixin._importance_key_text

```python
_importance_key_text(entities: dict, raw: str) -> str
```

Find the fact that is called important.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `str`: The fact that is called important.

### MnemosyneExtensionsMixin._resolve_fact_key

```python
_resolve_fact_key(text: str) -> tuple
```

(key, []) for one clear match, (None, candidates) if ambiguous, (None, []) if none.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `tuple`: (key, []) for one clear match, (None, candidates) if ambiguous, (None, []) if
  none.

### MnemosyneExtensionsMixin._importance_intent

```python
_importance_intent(entities: dict, raw: str) -> dict
```

#45 - explicit emphasis: "mark my allergy as very important".

Say, for example: "mark my allergy as very important" or "my passport number is critical,
never let it fall out of memory".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin._stale_intent

```python
_stale_intent(entities: dict, raw: str) -> dict
```

#36 - list facts the decay job flagged, or keep them.

Say, for example: "which of my facts are out of date" or "keep all the stale facts".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MnemosyneExtensionsMixin.get_stale_brief

```python
get_stale_brief() -> str
```

One spoken line for the morning brief, or "" when nothing is flagged.

**Returns**

- `str`: One spoken line for the morning brief, or "" when nothing is flagged.

### MnemosyneExtensionsMixin.run_background_jobs

```python
run_background_jobs(now: Optional[float]=None) -> dict
```

Cadenced upkeep, safe to call on every heartbeat tick: clustering
runs at most hourly, Obsidian sync every 30 minutes, the paper
check once per 24h (persisted across restarts via each interest's
``last_checked``). Each job is isolated — one failing never blocks
the others. Returns which jobs ran.

**Arguments**

- `now` (`Optional[float]`): Current time (injectable for tests). Optional.

**Returns**

- `dict`: A dictionary with the details.

### MnemosyneExtensionsMixin._digest_job_ready

```python
_digest_job_ready(period: str, now_ts: float) -> bool
```

Try the *period* digest this tick? Yes when one is owed (persisted -
see digest_due) AND it is off-peak (local 0-6am) or already a day
overdue, so a laptop never on at 3am still gets its digest. Attempts
are six hours apart so a failing LLM isn't retried every tick.

**Arguments**

- `period` (`str`): Try the *period* digest this tick?
- `now_ts` (`float`): The present time in seconds.

**Returns**

- `bool`: True if that was done, otherwise False.

## _kg

```python
_kg(path)
```

Open the graph of what belongs together.

**Arguments**

- `path`: Filesystem path to work on.

**Returns**

- The graph of what belongs together.

## _study

```python
_study(path)
```

Open the store of study cards.

**Arguments**

- `path`: Filesystem path to work on.

**Returns**

- The store of study cards.

## _episodes

```python
_episodes(path)
```

Open the store of episodes.

**Arguments**

- `path`: Filesystem path to work on.

**Returns**

- The store of episodes.

## _quiz

```python
_quiz(llm, path)
```

Prepare the quiz.

**Arguments**

- `llm`: Language-model client.
- `path`: Filesystem path to work on.

**Returns**

- The quiz.
