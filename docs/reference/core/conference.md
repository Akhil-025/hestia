# core/conference.py

[Source](../../../core/conference.py) · [Index](../README.md)

core/conference.py  (multi-module "conference")

Some questions don't belong to one module. "Can I afford to cut my hours and
study for GATE?" has a money side (Pluto), a strategy side (Ares), a
workload side (Artemis) and a wellbeing side (Apollo). Answering it from any
single module gives a confident, partial answer.

A conference asks each relevant module for its own read of the situation,
puts them side by side, and says where they agree and where they pull apart.

How it stays inside the architecture
------------------------------------
* **Hecate decides who attends** (``HecateEngine._conference_modules``) and
  marks the decision with ``conference=[...]``. This file never routes.
* **The orchestrator convenes it.** It is the only component that holds every
  module, so it passes in a ``call`` function. Nothing here imports a module,
  and no module calls another. The ``call`` it passes goes through the same
  per-module circuit breakers as any dispatch, so a broken module just
  doesn't get a seat instead of breaking the answer.
* **Each seat uses one read-only "lens".** ``LENSES`` names the intent to ask
  each module. Every one is a pure read: no reminders, no saved decisions, no
  LLM calls inside the module. (Ares's ``decision_support`` would be the
  obvious Ares lens, but it saves the decision and schedules a reminder, so a
  conference asking it would quietly write to your data. ``outcome_stats``
  reads the same track record and writes nothing.)
* **No LLM is required.** If a ``synthesize`` callable is supplied it is used
  to write a short summary; if it is missing, fails or returns nothing, a
  deterministic summary is used. The perspectives themselves are always listed
  verbatim underneath, so nothing the summary says can't be checked.
* **Tension is surfaced, not resolved.** If Apollo and Artemis are both
  seated and ``core/consensus.py`` sees genuine rest-vs-push disagreement,
  that note is added as is. A conference never picks a winner on your behalf.

## ollama_synthesizer

```python
ollama_synthesizer(ollama_cfg: Optional[dict]=None, timeout: float=8.0) -> 'SynthFn'
```

A ``synthesize`` callable backed by the local Ollama model. Returns
"" on any failure, which ``Conference`` treats as "use the plain summary".

**Arguments**

- `ollama_cfg` (`Optional[dict]`): Ollama settings (``model``, ``host``, ``port``). Optional.
- `timeout` (`float`): Timeout in seconds. Defaults to ``8.0``.

**Returns**

- `'SynthFn'`: A ``synthesize`` callable backed by the local Ollama model.

## _trim

```python
_trim(text: str, limit: int=MAX_PERSPECTIVE_CHARS) -> str
```

Shorten a module's view at the end of a sentence.

**Arguments**

- `text` (`str`): The text to work on.
- `limit` (`int`): How many characters to keep. Defaults to ``MAX_PERSPECTIVE_CHARS``.

**Returns**

- `str`: The finished text.

## Conference

```python
class Conference
```

Gather several modules' views of one question and set them side by side.

### Conference.__init__

```python
__init__(call: CallFn, *, synthesize: Optional[SynthFn]=None, consensus: Optional[Any]=None, lenses: Optional[dict[str, tuple[str, str]]]=None) -> None
```

Initialise the ``Conference``.

**Arguments**

- `call` (`CallFn`): Asks one module and gives its answer.
- `synthesize` (`Optional[SynthFn]`): Turns the views of the modules into one answer.
  Optional.
- `consensus` (`Optional[Any]`): Finds out whether modules agree. Optional.
- `lenses` (`Optional[dict[str, tuple[str, str]]]`): From which side each module looks at a
  question. Optional.

### Conference.gather

```python
gather(query: str, seats: list[str], context: Optional[dict]=None) -> list[dict]
```

Ask each seated module for its view. Never raises.

**Arguments**

- `query` (`str`): The user's query.
- `seats` (`list[str]`): The modules at the table.
- `context` (`Optional[dict]`): Conversation context (recent turns, user details and similar). Optional.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

### Conference.tension

```python
tension(seats: list[str]) -> Optional[str]
```

The consensus engine's rest-vs-push note, if both sides are seated
and the signals genuinely disagree.

**Arguments**

- `seats` (`list[str]`): The modules at the table.

**Returns**

- `Optional[str]`: The consensus engine's rest-vs-push note, if both sides are seated and
  the signals genuinely disagree. None when there is nothing to give.

### Conference.convene

```python
convene(query: str, seats: list[str], context: Optional[dict]=None) -> dict
```

Run the conference. Returns ``{"response", "data", "confidence"}``;
never raises.

**Arguments**

- `query` (`str`): The user's query.
- `seats` (`list[str]`): The modules at the table.
- `context` (`Optional[dict]`): Conversation context (recent turns, user details and similar). Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Conference._convene

```python
_convene(query: str, seats: list[str], context: Optional[dict]) -> dict
```

Collect the views of the modules and set them side by side.

**Arguments**

- `query` (`str`): The user's query.
- `seats` (`list[str]`): The modules at the table.
- `context` (`Optional[dict]`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Conference._summary

```python
_summary(query: str, voices: list[dict], tension: Optional[str]) -> str
```

Sum up the views with the language model, or in plain words without one.

**Arguments**

- `query` (`str`): The user's query.
- `voices` (`list[dict]`): What each module said.
- `tension` (`Optional[str]`): Where the modules disagree.

**Returns**

- `str`: The finished text.

### Conference._prompt

```python
_prompt(query: str, voices: list[dict], tension: Optional[str]) -> str
```

Write the request that asks the language model to join all views.

**Arguments**

- `query` (`str`): The user's query.
- `voices` (`list[dict]`): What each module said.
- `tension` (`Optional[str]`): Where the modules disagree.

**Returns**

- `str`: The request that asks the language model to join all views.
