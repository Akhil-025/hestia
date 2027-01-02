# modules/hestia/core_module.py

[Source](../../../../modules/hestia/core_module.py) · [Index](../../README.md)

The abilities that belong to Hestia herself.

Conversation, notes, status, undoing, shortcuts, the inbox, jobs and learning from corrections.

## _safe_int

```python
_safe_int(value, default: int) -> int
```

Coerce *value* to int, falling back to *default* if that fails.

**Arguments**

- `value`: The value.
- `default` (`int`): What to give when nothing fits.

**Returns**

- `int`: The number.

## CoreModule

```python
class CoreModule(PlatformIntentsMixin, BaseModule)
```

Core module.

### CoreModule.__init__

```python
__init__(memory, ollama_cfg: dict, llm=None, timezone_name: str='UTC', diagnostics=None)
```

Initialise the ``CoreModule``.

**Arguments**

- `memory`: Memory engine to use.
- `ollama_cfg` (`dict`): Ollama settings (``model``, ``host``, ``port``).
- `llm`: Language-model client. Optional.
- `timezone_name` (`str`): The name of the time zone, such as ``Asia/Kolkata``. Defaults to
  ``'UTC'``.
- `diagnostics`: Keeps the figures for the status page. Optional.

### CoreModule.can_handle

```python
can_handle(intent: str) -> bool
```

Return whether this module handles *intent*.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True if this module handles *intent*, otherwise False.

### CoreModule.handle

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

### CoreModule.get_context

```python
get_context() -> dict
```

Share nothing with other modules in advance; they ask when they need something.

**Returns**

- `dict`: What other modules may know; empty when there is nothing.

### CoreModule._system_health

```python
_system_health() -> dict
```

Backups, databases, libraries, disk, tax figures, the NLU prompt and module performance, in a few sentences
(core/status.py). No Ollama probe: if Hestia is answering, it is running, and a probe would only slow the reply.

Say, for example: "are my backups working" or "how healthy is the system, disk and
databases".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule.attach_inbox

```python
attach_inbox(store, providers_fn) -> None
```

*store*: core.inbox.InboxStore. *providers_fn*: returns {module: inbox_items callable}.

**Arguments**

- `store`: Core.inbox.InboxStore. *providers_fn*: returns {module: inbox_items callable}.
- `providers_fn`: *providers_fn*: returns {module: inbox_items callable}.

### CoreModule._inbox

```python
_inbox() -> dict
```

Everything that wants attention, from every module that offers inbox items, plus alerts
held during focus mode. What is shown is marked seen.

Say, for example: "what needs my attention".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule.attach_daily_score

```python
attach_daily_score(providers_fn) -> None
```

Connect the modules that contribute to the daily score.

**Arguments**

- `providers_fn`: Gives the parts from which the score is made.

### CoreModule._daily_score

```python
_daily_score() -> dict
```

A weighted average of what each module scores about today (habits, water, spending), with
the parts shown. Only computed when asked; never volunteered.

Say, for example: "what's my score today".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._shortcuts

```python
_shortcuts(intent: str, entities: dict, raw: str) -> dict
```

Save, list or delete shortcuts.

Say, for example: "delete the /standup shortcut" or "show my shortcuts".

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule.attach_self_improvement

```python
attach_self_improvement(rectifier, self_check_fn) -> None
```

*rectifier*: core.self_improve.Rectifier. *self_check_fn*: () -> core.self_check.Report.

**Arguments**

- `rectifier`: Core.self_improve.Rectifier. *self_check_fn*: () -> core.self_check.Report.
- `self_check_fn`: *self_check_fn*: () -> core.self_check.Report.

### CoreModule._self_check

```python
_self_check() -> dict
```

Check whether Hestia still understands what she learned.

Say, for example: "run a self check".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._learning_report

```python
_learning_report() -> dict
```

Say what Hestia learned from your corrections.

Say, for example: "what have you learned".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._forget_learned

```python
_forget_learned(entities: dict, raw: str) -> dict
```

Answer requests such as "forget the shortcut for gym time".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule.inbox_items

```python
inbox_items() -> list[dict]
```

Problems the last self-check couldn't fix.

**Returns**

- `list[dict]`: Problems the last self-check couldn't fix.

### CoreModule._inbox_clear

```python
_inbox_clear() -> dict
```

Clear the inbox.

Say, for example: "mark everything in my hestia inbox as seen".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._undo_last

```python
_undo_last(entities: dict) -> dict
```

Put back what the most recent destructive action removed (core/undo.py).

Say, for example: "undo that".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._undo_list

```python
_undo_list() -> dict
```

Answer requests such as "what can i undo".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._data_inventory

```python
_data_inventory() -> dict
```

Every database, vector store and file Hestia keeps, grouped by module, as counts and
dates (never contents). Read-only.

Say, for example: "what data do you store about me".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._modules_status

```python
_modules_status() -> dict
```

One-shot health report across every registered module.

Say, for example: "module status" or "are all your modules working".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._explain_routing

```python
_explain_routing() -> dict
```

Explain where the *previous* query was routed, and why.

Say, for example: "why did you route that to pluto" or "why did that go to the wrong
module".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._audit_routing

```python
_audit_routing() -> dict
```

List every check Hecate ran before the previous answer.

Say, for example: "what did you check before answering that".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._conference_unavailable

```python
_conference_unavailable(entities: dict, raw: str) -> dict
```

Reached only when no conference could be convened.

A real conference never lands here: the orchestrator replaces this
reply with the merged one. Getting here means Hecate found fewer than
two modules with a stake in the topic, or the conference layer isn't
attached. Say so plainly and say what would help.

Say, for example: "weigh my budget against my sleep and my goals before I take this on" or
"should I cut my hours to study for GATE, look at it from every angle".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._what_if_unavailable

```python
_what_if_unavailable(raw: str) -> dict
```

Reached only if the what-if layer isn't attached; a normal
run replaces this reply with the projection.

Say, for example: "what if I cancel my netflix subscription" or "what if I only slept 5
hours a night".

**Arguments**

- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._clarify_intent

```python
_clarify_intent(entities: dict, raw: str) -> dict
```

Ask rather than guess when the NLU recognised something concrete
but wasn't confident about it.

Deliberately does NOT try to name the guessed intent or module in
the question — surfacing "did you mean pluto_log_expense?" isn't a
clarifying question a person can answer, it's implementation
detail. The useful signal (which intent, which module, the actual
confidence score) is exactly what explain_routing and the routing
log already exist to surface for debugging; this handler's only
job is to give the user an easy way to just say it more plainly.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._report_mistake

```python
_report_mistake(entities: dict, raw: str) -> dict
```

Log an explicit correction against the previous turn.

The note is whatever the user said beyond the trigger phrase, so
"that was wrong, I meant my sleep log" keeps the useful half. The
record is a labelled data point for the eval set, not just a
logged complaint — see scripts/eval_intents.py.

Say, for example: "that was wrong" or "that was wrong, I meant my sleep log not my workout
log".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._chat_prompt

```python
_chat_prompt(query: str, extra: str='') -> str
```

The chat prompt, grounded in what Hestia remembers (Mnemosyne.personal_context): the user's name, facts
relevant to this question, facts marked important, and the last few exchanges. Without memory it is the
original one-line prompt.

**Arguments**

- `query` (`str`): The user's query.
- `extra` (`str`): Anything else to keep with it. Defaults to ``''``.

**Returns**

- `str`: The chat prompt, grounded in what Hestia remembers (Mnemosyne.personal_context):
  the user's name, facts relevant to this question, facts marked important, and the
  last few exchanges.

### CoreModule._chat

```python
_chat(query: str) -> dict
```

Talk with you, when a request is for no special ability.

Say, for example: "how are you today" or "what is fft".

**Arguments**

- `query` (`str`): The user's query.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._from_outside

```python
_from_outside(query: str) -> tuple
```

A free model's answer to a question about the world, when you switched that on. Hestia prepares the question, lets the model use
her calculators and searches, and checks the answer (``core/aide.py``). No memory, name or earlier talk goes out; only after an answer
from there may a short question lean on it. Any doubt, limit or fault gives nothing, and the model on this computer answers as always.

**Arguments**

- `query` (`str`): Your words.

**Returns**

- `tuple`: The ``Aided`` answer or None, and what was found for the model on this computer when none outside answered.

### CoreModule.stream_chat

```python
stream_chat(query: str, context_block: str='')
```

Generator counterpart to _chat(), used by the voice loop's
streaming path (see HestiaOrchestrator.try_stream_chat and
Hestia.process_voice_turn in main.py) so TTS can start speaking
the first sentence of the reply while Ollama is still generating
the rest, instead of waiting for the whole thing.

*context_block*, when given, is pre-formatted secondary-module
context (see HestiaOrchestrator._build_context_block) folded
straight into the prompt. This lets a chat turn that Hecate
flagged for synthesis with other modules' context (e.g. "should I
bring an umbrella" pulling in Ares's weather context) still stream
as a single LLM generation, instead of streaming a plain chat
reply and only *then* re-synthesizing it with a second, fully
blocking LLM call the way dispatch()/_synthesize() does — see
try_stream_chat's docstring for why that second call is what
synthesis normally costs streaming. Omitted (the default), the
prompt is identical to the plain-chat case.

Not used by process_text()'s normal blocking dispatch() path —
that one calls _chat() as before, since only the voice loop has
anywhere to send partial output as it arrives (streaming TTS).
The web UI, Telegram, and heartbeat callers all just want one
finished string back, same as always.

Same never-raise contract as _chat(): any failure mid-stream
(Ollama unreachable, connection dropped) simply stops yielding
further text rather than raising — the caller is left with
whatever was spoken/queued so far, the same way a truncated
network response would look.

**Arguments**

- `query` (`str`): The user's query.
- `context_block` (`str`): *context_block*, when given, is pre-formatted secondary-module context (see
  HestiaOrchestrator._build_context_block) folded straight into the prompt. Defaults to ``''``.

**Yields**

- Each item in turn.

### CoreModule._sys_info

```python
_sys_info() -> dict
```

Say which system Hestia runs on.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._save_name

```python
_save_name(entities: dict) -> dict
```

`entities.get("name", "")` only covers a *missing* key; the NLU can also emit the key with an
explicit null (entities={"name": None}), and "".strip() on None raises AttributeError. `or ""`
covers both, matching the defensive pattern used throughout modules/hermes.

Say, for example: "my name is Akhil".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._take_note

```python
_take_note(entities: dict, raw: str) -> dict
```

Take note. Kept for older callers; Mnemosyne answers ``take_note`` now.

Say, for example: "ye note kar lo ki milk khatam ho gaya hai" or "take a note: buy milk".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._get_notes

```python
_get_notes(entities: dict | None=None) -> dict
```

Read your notes, perhaps only those on a subject.

Say, for example: "show my notes".

**Arguments**

- `entities` (`dict | None`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._delete_notes

```python
_delete_notes(entities: dict) -> dict
```

Delete every saved note. Kept for older callers; Mnemosyne answers ``delete_notes`` now.

Gated by the orchestrator's confirmation mechanism (see
HestiaOrchestrator._resolve_pending): this wipes ALL notes in one
shot with no undo, so the first call only reports how many notes
would be deleted and asks for confirmation. Only a confirmed
second call actually deletes anything.

Say, for example: "delete all my notes" or "clear my notes".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._get_history

```python
_get_history(entities: dict) -> dict
```

Int() raises on a non-numeric NLU extraction (e.g. "a few"); that would otherwise surface to the
user as the orchestrator's generic "something went wrong" instead of just falling back to a sane
default, so coerce defensively rather than trusting the entity.

Say, for example: "what did we talk about yesterday" or "what did we discuss earlier".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._related_facts

```python
_related_facts(key: str) -> str
```

Facts whose name shares its main word with *key*: "allergy" finds "allergic to peanuts".

**Arguments**

- `key` (`str`): What was asked for.

**Returns**

- `str`: A short answer, or "" when nothing is related.

### CoreModule._get_user_info

```python
_get_user_info(entities: dict, raw: str='') -> dict
```

Say what Hestia knows about you.

Say, for example: "what do you know about me" or "tell me about myself".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words. Defaults to ``''``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### CoreModule._set_preference

```python
_set_preference(entities: dict) -> dict
```

Set preference. Kept for older callers; Mnemosyne answers ``set_preference`` now.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.
