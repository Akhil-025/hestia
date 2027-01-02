# core/nlu.py

[Source](../../../core/nlu.py) · [Index](../README.md)

Turns a request into an intent and its entities.

``HestiaNLU.understand`` tries deterministic steps first (fast intents, writing
and engineering routes, slots, known routes, cached answers, aliases) and asks
the language model only when none of them applies. If the model doesn't answer,
the trained classifier may stand in; otherwise a request for an action is told it
wasn't done. CONTRIBUTING.md has the full order.

## legacy_prompt_warning

```python
legacy_prompt_warning(prompt_chars: int, prompt_mode: str) -> 'str | None'
```

Text to log when `legacy` mode would send an oversized prompt on every call, else None.

The default mode is left as `legacy` on purpose (a new mode is switched on and compared with scripts/eval_golden.py
first); this only tells you when `prompt_mode: retrieval` is worth switching on.

**Arguments**

- `prompt_chars` (`int`): How long the instructions are, in characters.
- `prompt_mode` (`str`): Whether all examples are shown to the model, or only fitting ones.

**Returns**

- `'str | None'`: Text to log when `legacy` mode would send an oversized prompt on every call,
  else None.

## HestiaNLU

```python
class HestiaNLU
```

Natural language understanding using Ollama with schema-constrained
structured output.

Design note — why a JSON Schema and not plain JSON mode
--------------------------------------------------------
Ollama's plain `format="json"` mode only guarantees *syntactically valid
JSON*; it says nothing about which values appear in it. The model would
be free to invent an intent name that none of Hestia's modules can act on
(e.g. "get_habits" instead of the real "list_habits", or
"plutus_optimize" for the real "pluto_optimize_portfolio"), and recovering
from that after the fact needs retry logic, alias tables and fuzzy
matching.

`_build_schema()` below instead passes Ollama a real JSON Schema (not
just the string "json") with `intent` constrained to an `enum` of every
valid intent from the shared registry. Ollama (>= 0.5) enforces this via
grammar-constrained decoding: the model is structurally incapable of
emitting an intent outside that list, in the same way it's structurally
incapable of emitting invalid JSON under `format="json"`. This doesn't
fix *semantic* misclassification (the model can still confidently pick
the wrong valid intent for an ambiguous phrasing — that's what Hecate's
text-trigger fallback tier exists for), but it eliminates the
hallucinated-name class of failure entirely, so no alias table,
synonym buckets or multi-attempt "your last answer wasn't in the
list, try again" correction loop is needed for the Ollama path. A much smaller exact-match check remains for the non-Ollama
fallback providers (Anthropic/Gemini), which aren't grammar-constrained
here and so can still emit free text.

### HestiaNLU.__init__

```python
__init__(model: str='mistral', host: str='localhost', port: int=11434, prompt_path: str='config/nlu_prompt.txt', providers: list=None, alias_path: str | None='config/intent_aliases.yaml', cache_ttl_seconds: float=90.0, prompt_mode: str='legacy', examples_path: str | None='config/nlu_examples.yaml', top_k_examples: int=8, candidate_k: int=0, include_response: bool=True, max_attempts: int=3, time_budget_s: Optional[float]=None, include_facts: bool=True, classifier_first_threshold: Optional[float]=None, keep_alive: str='5m', use_known: bool=False)
```

Initialize LLM providers and load system prompt from file.

`alias_path` / `cache_ttl_seconds` control the two pre-LLM
shortcuts added (see core/intent_aliases.py
and core/nlu_cache.py). Both default to on; pass
``alias_path=None`` / ``cache_ttl_seconds=0`` to disable either and
send every query to the model, which is what the eval script does
so cached/aliased hits can't inflate measured accuracy.

**Arguments**

- `model` (`str`): Name of the model to use. Defaults to ``'mistral'``.
- `host` (`str`): Host name or address. Defaults to ``'localhost'``.
- `port` (`int`): TCP port. Defaults to ``11434``.
- `prompt_path` (`str`): The file with the instructions. Defaults to
  ``'config/nlu_prompt.txt'``.
- `providers` (`list`): Providers to try, in order. Optional.
- `alias_path` (`str | None`): The file with fixed phrases. Defaults to
  ``'config/intent_aliases.yaml'``.
- `cache_ttl_seconds` (`float`): How many seconds a result is kept. Defaults to ``90.0``.
- `prompt_mode` (`str`): Whether all examples are shown to the model, or only fitting ones.
  Defaults to ``'legacy'``.
- `examples_path` (`str | None`): The file with example sentences. Defaults to
  ``'config/nlu_examples.yaml'``.
- `top_k_examples` (`int`): How many examples the model is shown. Defaults to ``8``.
- `candidate_k` (`int`): How many similar examples are looked at. Defaults to ``0``.
- `include_response` (`bool`): Whether the model also writes the answer. Defaults to ``True``.
- `max_attempts` (`int`): Maximum attempts. Defaults to ``3``.
- `time_budget_s` (`Optional[float]`): How many seconds understanding may take. Optional.
- `include_facts` (`bool`): Whether the model gets facts about you. Defaults to ``True``.
- `classifier_first_threshold` (`Optional[float]`): From which certainty the classifier
  decides alone. Optional.
- `keep_alive` (`str`): Whether to keep alive. Defaults to ``'5m'``.
- `use_known` (`bool`): Answer requests that match a labelled example without the model, and repair misspelt
  words before working out what is meant (core/known_examples.py). Defaults to ``False``.

### HestiaNLU.attach_classifier

```python
attach_classifier(classifier) -> None
```

Install (or clear, with None) a ``ClassifierService``.

**Arguments**

- `classifier`: The fast classifier.

### HestiaNLU._classifier_fallback

```python
_classifier_fallback(text: str)
```

An intent-only result from the trained classifier, or None.

Entities are empty on purpose (it doesn't extract them); the modules'
own slot-filling asks for whatever is missing, as it does for aliases.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- Response dict with the reply text under ``response``.

### HestiaNLU.reload_aliases

```python
reload_aliases() -> int
```

Re-read the alias files (yours and the learned shortcuts) after the rectifier learns or forgets one, and
drop cached answers that may now be stale. Returns the number of alias phrases loaded.

**Returns**

- `int`: The number of alias phrases loaded.

### HestiaNLU.set_pending_probe

```python
set_pending_probe(probe) -> None
```

``probe(text) -> bool``: True when *text* answers a pending confirmation.

**Arguments**

- `probe`: Names the module that waits for an answer.

### HestiaNLU._from_last_turn

```python
_from_last_turn(text: str, context: Any) -> Optional[dict]
```

A follow-up that only makes sense with the turn before it: "make it sadder" after a poem, "what about tomorrow" after
the weather.

**Arguments**

- `text` (`str`): The request.
- `context` (`Any`): The recent turns, oldest first.

**Returns**

- `Optional[dict]`: The result, or None when it isn't one.

### HestiaNLU._from_memory

```python
_from_memory(text: str) -> Optional[dict]
```

The answer for a request about something you told Hestia, such as "what's my test city".

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[dict]`: The result, or None when nothing stored fits.

### HestiaNLU._from_examples

```python
_from_examples(text: str) -> Optional[dict]
```

The answer for a request that is one of the labelled examples, whatever its numbers.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[dict]`: The result, or None when it isn't one.

### HestiaNLU._fill

```python
_fill(text: str, intent: str, source: str) -> dict
```

Get the values of a request whose intent is already certain. The model sees only this intent's examples, so it
can't choose another one, and reads about a tenth of the usual prompt.

**Arguments**

- `text` (`str`): The request.
- `intent` (`str`): What the request is about, such as ``chronos_set_reminder``.
- `source` (`str`): What decided the intent.

**Returns**

- `dict`: The result; without entities when the model doesn't answer, so that the module asks for what it needs.

### HestiaNLU._classifier_stage1

```python
_classifier_stage1(text: str)
```

Let the small classifier answer when it is sure enough, so that no language model is
needed.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- Response dict with the reply text under ``response``.

### HestiaNLU.reload_prompt

```python
reload_prompt(path: Optional[str]=None) -> bool
```

Re-read the system prompt from disk and rebuild everything derived
from it, without restarting Hestia.

This is the full reload path — every step `__init__` runs against
the prompt, run again in the same order:

  1. re-read the file (`_load_prompt` already degrades to a
     minimal built-in prompt on a read error, same as at startup);
  2. re-check for registry drift, since the edit might have added
     or removed an intent from the "Valid intents:" block;
  3. rebuild the JSON schema sent to Ollama, which encodes the
     valid-intent enum;
  4. invalidate the classification cache — a cached answer
     classified under the OLD prompt must not silently survive a
     prompt change, or tuning the prompt to fix a misclassification
     would appear to do nothing until the cache TTL expired.

Returns True if the prompt text actually changed, False if the
file's content was identical to what was already loaded (a no-op
reload, e.g. from a save that didn't change anything, still runs
the drift check but skips invalidating the cache for nothing).

**Arguments**

- `path` (`Optional[str]`): Filesystem path to work on. Optional.

**Returns**

- `bool`: True for yes, False for no.

### HestiaNLU._load_prompt

```python
_load_prompt(path: str) -> str
```

Load system prompt and few-shot examples from file.

**Arguments**

- `path` (`str`): Filesystem path to work on.

**Returns**

- `str`: The text.

### HestiaNLU._warn_if_prompt_intents_drifted

```python
_warn_if_prompt_intents_drifted(prompt_text: str) -> None
```

config/nlu_prompt.txt is plain text fed to the LLM, so it can't
import the registry directly — it keeps its own human-maintained
"Valid intents:" listing for the model to read. This just checks
that listing against the registry (the actual source of truth used
for validation/schema-building) and logs a warning on any mismatch,
so drift between the prompt file and the registry is caught in logs
instead of silently producing an intent the schema will then reject
or a documented intent the schema won't allow.

**Arguments**

- `prompt_text` (`str`): The instructions for the language model.

### HestiaNLU._build_schema

```python
_build_schema(valid_intents: frozenset, include_response: bool=True) -> dict
```

JSON Schema passed to Ollama as `format` (see _call_ollama_provider).
Constrains `intent` to exactly the registry's intents via `enum` —
grammar-constrained decoding makes this a structural guarantee, not
a request the model can ignore.

**Arguments**

- `valid_intents` (`frozenset`): The intents that exist.
- `include_response` (`bool`): Whether the model also writes the answer. Defaults to ``True``.

**Returns**

- `dict`: A dictionary with ``type``, ``properties`` and ``required``.

### HestiaNLU.cache_stats

```python
cache_stats() -> dict
```

Cache/alias counters, surfaced by ``modules_status`` and
``/health/modules`` so the shortcut layers are observable rather
than invisible optimisations.

**Returns**

- `dict`: A dictionary with the details.

### HestiaNLU.invalidate_cache

```python
invalidate_cache() -> None
```

Drop all cached classifications (used after a prompt reload).

### HestiaNLU.set_memory

```python
set_memory(memory) -> None
```

Inject memory reference so NLU can include user facts in prompts.

**Arguments**

- `memory`: Memory engine to use.

**Raises**

- `TypeError`: If ``not hasattr(memory, 'get_top_facts_for_context')``.

### HestiaNLU._build_prompt

```python
_build_prompt(text: str, context: Optional[List[Dict[str, Any]]]=None) -> str
```

Construct full prompt with system prompt, context, user facts, and user input.

**Arguments**

- `text` (`str`): The text to work on.
- `context` (`Optional[List[Dict[str, Any]]]`): Conversation context (recent turns, user details and
  similar). Optional.

**Returns**

- `str`: The text.

### HestiaNLU._init_retrieval

```python
_init_retrieval(examples_path) -> None
```

Prepare the search for fitting examples; without it all examples are shown to the model.

**Arguments**

- `examples_path`: The file with example sentences.

### HestiaNLU._build_core_prompt

```python
_build_core_prompt() -> str
```

Write the unchanging part of the prompt: the rules and the intents of each module.

**Returns**

- `str`: The unchanging part of the prompt.

### HestiaNLU._candidate_enum

```python
_candidate_enum(text: str) -> Optional[frozenset]
```

Narrowed intent set for this query, or None to keep the full enum.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[frozenset]`: Narrowed intent set for this query, or None to keep the full enum.

### HestiaNLU._build_retrieval_prompt

```python
_build_retrieval_prompt(text: str, context) -> str
```

Static text first (Ollama prefix cache), dynamic text last.

**Arguments**

- `text` (`str`): The text to work on.
- `context`: Conversation context (recent turns, user details and similar).

**Returns**

- `str`: Static text first (Ollama prefix cache), dynamic text last.

### HestiaNLU._correction_note

```python
_correction_note(bad_intent: str) -> str
```

Appended to the prompt on a retry after a *non-schema-constrained*
provider (Anthropic/Gemini) emitted an intent that isn't in
self.valid_intents. Naming the exact offending value and re-stating
the constraint gets a meaningfully higher fix rate on the next
attempt than just resubmitting the same prompt unchanged. The
Ollama path never needs this — its output is schema-constrained and
cannot contain an invalid intent in the first place.

**Arguments**

- `bad_intent` (`str`): The intent that the language model invented.

**Returns**

- `str`: Appended to the prompt on a retry after a *non-schema-constrained* provider
  (Anthropic/Gemini) emitted an intent that isn't in self.valid_intents.

### HestiaNLU._health_check

```python
_health_check() -> bool
```

Whether Ollama is running.

**Returns**

- `bool`: True if Ollama is running, otherwise False.

### HestiaNLU.understand

```python
understand(text, context=None)
```

Timed wrapper: records per-stage latency (core/observability.py).

**Arguments**

- `text`: The text to work on.
- `context`: Conversation context (recent turns, user details and similar). Optional.

**Returns**

- What was understood.

### HestiaNLU._understood

```python
_understood(text: Any, context: Any) -> dict
```

Emergencies first, then what the words mean, then whether they were meant as an order at all.

**Arguments**

- `text` (`Any`): The request.
- `context` (`Any`): Conversation context.

**Returns**

- `dict`: What was understood.

### HestiaNLU._as_known

```python
_as_known(text: str) -> str
```

A request in the words that Hestia knows it by: without "yaar" and "for me", and with slips of the keyboard repaired.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `str`: The known wording, or the text as it is.

### HestiaNLU._ways_to_ask

```python
_ways_to_ask(intent: str) -> list[str]
```

How people ask for an ability: its examples and its other wordings.

**Arguments**

- `intent` (`str`): The ability.

**Returns**

- `list[str]`: The phrases.

### HestiaNLU._knows

```python
_knows(text: str) -> bool
```

Whether a request is known word for word, without the classifier or the model.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `bool`: True if so.

### HestiaNLU._phrased_like

```python
_phrased_like(text: str, kind: str) -> bool
```

Whether a sentence such as "don't suggest Inception again" is one that an ability expects.

**Arguments**

- `text` (`str`): The request.
- `kind` (`str`): How it is meant.

**Returns**

- `bool`: True if so.

### HestiaNLU._understand_impl

```python
_understand_impl(text, context=None)
```

Parse user input — one health check, then retry real calls only.

**Arguments**

- `text`: The text to work on.
- `context`: Conversation context (recent turns, user details and similar). Optional.

**Returns**

- Response dict with the reply text under ``response``.

### HestiaNLU._validate_intent

```python
_validate_intent(raw_intent: str) -> Optional[str]
```

Confirm *raw_intent* is one of the registry's canonical intents.

Unlike the previous multi-level fuzzy resolver (exact match ->
hardcoded hallucination aliases -> prefix/order/synonym-blind
token-set matching), this only does an exact match after light
normalisation (case, surrounding whitespace, spaces/dashes ->
underscores). That fuzzier recovery existed specifically to paper
over free-text hallucination; on the Ollama path the JSON-schema
`enum` constraint (see _build_schema) already guarantees the raw
value is a real intent, so there is nothing left to "recover" from.
For the non-constrained fallback providers, guessing at a
near-miss intent risks silently misrouting a genuine, differently-
named request; failing closed and letting the correction-note
retry (or the final chat fallback) handle it is the safer default.

**Arguments**

- `raw_intent` (`str`): The intent as the model wrote it.

**Returns**

- `Optional[str]`: The text. None if ``not raw_intent or not isinstance(raw_intent, str)``.

### HestiaNLU._normalize_entities

```python
_normalize_entities(intent: str, entities: dict) -> dict
```

Rename known alias entity keys (e.g. "content"/"task" -> "name") onto
the canonical key the target module actually reads, per
_ENTITY_ALIASES. Never overwrites a canonical key that's already
present — a correctly-named entity from the model always wins over
an alias.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: The cleaned entities.

### HestiaNLU._repair_learn_fact

```python
_repair_learn_fact(raw_text: str, entities: dict) -> dict
```

The model has been observed to fail "learn_fact" entity extraction
in three distinct ways, all seen in real transcripts:

  1. {"key": "..."} with NO "value" — e.g. "my sister's name is
     Priya" -> key "user_sister_name", value missing.
  2. {"fact": "<rephrased sentence>"} — no "key"/"value" at all,
     e.g. "remember that i like my coffee black" ->
     {"fact": "The user likes their coffee black."}.
  3. {} entirely — e.g. "learn this fact: my sister's name is
     priya" -> no entities whatsoever, even though the sentence has
     a clean "X is Y" split sitting right there in the raw text.

In all three cases Mnemosyne would otherwise just ask "What should
I remember?" and silently discard a fact the user clearly stated.

This is a best-effort textual salvage, not a replacement for the
model doing its job. It only fires when there's no usable "value"
yet, and it never invents content: the value always comes from
either the raw text or the model's own "fact" rephrasing, never
from nothing.

**Arguments**

- `raw_text` (`str`): Your own words.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: The model has been observed to fail "learn_fact" entity extraction in three
  distinct ways, all seen in real transcripts:.

### HestiaNLU._clean_amount_entities

```python
_clean_amount_entities(intent: str, entities: dict) -> dict
```

Strip currency symbols/commas/whitespace out of amount-like
entities (e.g. "₹500" -> 500) so downstream modules that expect a
numeric amount don't reject a value the user clearly did provide.

The field holding the numeric value varies by intent (most use
"amount", but apollo_log_weight uses "weight") — see _AMOUNT_FIELDS.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: The cleaned amount entities.

### HestiaNLU._call_llm

```python
_call_llm(prompt: str) -> Optional[str]
```

Try each provider in order. Return first successful response text, or None if all fail.

**Arguments**

- `prompt` (`str`): Prompt sent to the language model.

**Returns**

- `Optional[str]`: The text. None when there is nothing to give.

### HestiaNLU._call_ollama_provider

```python
_call_ollama_provider(provider: dict, prompt: str) -> Optional[str]
```

Ask a model in Ollama for the intent.

**Arguments**

- `provider` (`dict`): Which provider to use.
- `prompt` (`str`): Prompt sent to the language model.

**Returns**

- `Optional[str]`: The finished text. None if ``Exception`` is caught.

### HestiaNLU._room

```python
_room(prompt: str) -> dict
```

The context size this prompt needs. Ollama's own default cuts the beginning off a longer prompt without a word.

**Arguments**

- `prompt` (`str`): The instructions for the language model.

**Returns**

- `dict`: ``num_ctx``, always the same for prompts of about the same length, so that the model isn't loaded again;
- empty for the legacy prompt, which no usual setting holds.

### HestiaNLU._call_anthropic_provider

```python
_call_anthropic_provider(provider: dict, prompt: str) -> Optional[str]
```

Ask an Anthropic model for the intent, if a key is set.

**Arguments**

- `provider` (`dict`): Which provider to use.
- `prompt` (`str`): Prompt sent to the language model.

**Returns**

- `Optional[str]`: The finished text. None if ``not api_key`` or ``Exception`` is caught.

### HestiaNLU._call_gemini_provider

```python
_call_gemini_provider(provider: dict, prompt: str) -> Optional[str]
```

Ask a Gemini model for the intent, if a key is set.

**Arguments**

- `provider` (`dict`): Which provider to use.
- `prompt` (`str`): Prompt sent to the language model.

**Returns**

- `Optional[str]`: The finished text. None when there is nothing to give.

### HestiaNLU._parse_response

```python
_parse_response(response: str) -> Tuple[Dict[str, Any], bool]
```

Extract and validate JSON from LLM response.

Returns ``(parsed, ok)``. ``ok`` is False whenever the response
wasn't valid, parseable JSON, as opposed to a legitimately-parsed
chat-style reply — this lets ``understand()`` retry a genuine parse
failure differently from a connectivity failure, rather than
treating every fallback dict (which always has an ``intent`` key)
as a successful result.

Note: this method intentionally does NOT validate ``intent`` against
the whitelist — that's handled by ``_validate_intent()`` in
``understand()``, which needs to distinguish "not valid JSON" from
"valid JSON but an unrecognised intent" so it can log/retry each
differently.

**Arguments**

- `response` (`str`): Response to inspect.

**Returns**

- `Tuple[Dict[str, Any], bool]`: The parsed response.
