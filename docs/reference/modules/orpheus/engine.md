# modules/orpheus/engine.py

[Source](../../../../modules/orpheus/engine.py) · [Index](../../README.md)

OrpheusEngine: creative writing module for poems, lyrics, short stories,
brainstorming, creative prompt generation, name generation, and working
with text the user already wrote — continuing it in-voice, critiquing it,
or rewriting it in a different style. Also surfaces the module's own
history so past creations can be recalled, not just written once and
forgotten.

Beyond first drafts, Orpheus keeps an append-only version history for every
creation (revise / restore never overwrite the original draft), can export a
piece to a plain-text or Markdown file, and can hand a fresh draft to Metis
for a single critique-and-polish pass before you see it.

Design notes
------------
- All LLM calls are isolated behind typed helpers that never raise; failures
  produce graceful response dicts rather than propagating exceptions.
- JSON parsing is strict: the raw string is validated against an expected
  schema before being used, so a malformed LLM response never crashes a
  handler.
- Memory persistence is fire-and-forget: a failure there must not affect the
  creative output returned to the user.
- Prompts, default values, and valid option sets are module-level constants
  so they can be audited and changed without touching business logic.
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

## OrpheusError

```python
class OrpheusError(Exception)
```

Base exception for OrpheusEngine failures.

## LLMResponseError

```python
class LLMResponseError(OrpheusError)
```

Raised when the LLM returns an empty or unparseable response.

## _from_cloud

```python
_from_cloud(prompt: str) -> str
```

Let a free model on the internet write something new, which keeps the laptop free.

**Arguments**

- `prompt` (`str`): The task.

**Returns**

- `str`: The text; "" when it should be written here, or none answered.

## OrpheusEngine

```python
class OrpheusEngine(BaseModule)
```

Creative writing module: poems, lyrics, brainstorming, and prompt
generation, all backed by a local LLM via Ollama.

Parameters
----------
ollama_cfg:
    Dict with optional keys ``model``, ``host``, ``port``.
memory:
    Optional Mnemosyne memory engine for persisting notable creations.
db_path:
    Override the default SQLite database path (useful in tests).
llm:
    Optional pre-built HestiaLLM instance.
export_dir:
    Directory ``export_creation`` writes into (default ``data/exports``).
polish_default:
    When True, every new poem/story/lyrics goes through one Metis
    critique-and-polish pass unless the request says ``polish: false``.
    Needs Metis attached via :meth:`attach_metis`; without it the pass
    is skipped and the draft is returned as written.

### OrpheusEngine.__init__

```python
__init__(ollama_cfg: Optional[dict[str, Any]]=None, memory: Any=None, db_path: Optional[Path]=None, llm: Optional[Any]=None, export_dir: Optional[Path | str]=None, polish_default: bool=False) -> None
```

Initialise the ``OrpheusEngine``.

**Arguments**

- `ollama_cfg` (`Optional[dict[str, Any]]`): Dict with optional keys ``model``, ``host``, ``port``.
- `memory` (`Any`): Mnemosyne, to remember works. Optional.
- `db_path` (`Optional[Path]`): Override the default SQLite database path (useful in tests).
- `llm` (`Optional[Any]`): The language model. Optional.
- `export_dir` (`Optional[Path | str]`): Directory ``export_creation`` writes into (default
  ``data/exports``).
- `polish_default` (`bool`): When True, every new poem/story/lyrics goes through one Metis
  critique-and-polish pass unless the request says ``polish: false``. Needs Metis attached via
  :meth:`attach_metis`; without it the pass is skipped and the draft is returned as written.
  Defaults to ``False``.

### OrpheusEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Return whether this module handles *intent*.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True if this module handles *intent*, otherwise False.

### OrpheusEngine.handle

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

### OrpheusEngine.get_context

```python
get_context() -> dict
```

Return a lightweight context snapshot for NLU enrichment.

**Returns**

- `dict`: A dictionary with ``orpheus_recent_types`` and ``orpheus_total_creations``.

### OrpheusEngine.query_creation_versions

```python
query_creation_versions(params: dict) -> list[dict]
```

A creation's saved versions, oldest first, for other modules through the Query Port.

**Arguments**

- `params` (`dict`): ``creation_id``.

**Returns**

- `list[dict]`: ``version``, ``content`` and ``note`` of each version.

### OrpheusEngine.attach_metis

```python
attach_metis(metis: Any) -> None
```

Kept so older wiring still runs; it does nothing.

The optional polish pass is asked of Metis through a plan step
(``metis_polish_text``), so Orpheus keeps no reference to Metis.

**Arguments**

- `metis` (`Any`): Ignored.

### OrpheusEngine.set_polish_default

```python
set_polish_default(enabled: bool) -> None
```

Turn the automatic polish pass on or off at runtime.

**Arguments**

- `enabled` (`bool`): Whether this is switched on.

### OrpheusEngine.polish_default

```python
polish_default() -> bool
```

Whether drafts are polished without being asked.

**Returns**

- `bool`: True if drafts are polished without being asked, otherwise False.

### OrpheusEngine._dispatch

```python
_dispatch(intent: str, entities: dict) -> dict
```

Route *intent* to the handler that answers it.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._route

```python
_route(intent: str, entities: dict) -> dict
```

Call the handler of *intent*.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._check_form

```python
_check_form(entities: dict) -> dict
```

Syllables per line, rhyme scheme and the form it fits (or nearly fits). Without text, checks the most
recent poem or lyrics Hestia wrote.

Say, for example: "is this a proper haiku".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._log_words

```python
_log_words(entities: dict) -> dict
```

Answer requests such as "i wrote 500 words today".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._writing_progress

```python
_writing_progress(entities: dict) -> dict
```

Say how much you wrote and whether you reach your goal.

Say, for example: "how is my writing going".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._bible

```python
_bible(intent: str, entities: dict) -> dict
```

Add to a story bible, show one, or check a draft's continuity against it.

Say, for example: "add to the bible for Ash Kingdom: Mira is the captain and has green eyes"
or "show the story bible for Ash Kingdom".

**Arguments**

- `intent` (`str`): ``bible_add``, ``bible_show`` or ``continuity_check``.
- `entities` (`dict`): ``story``, ``subject``, ``fact``, ``kind``, ``text`` (the draft).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._llm_text

```python
_llm_text(prompt: str) -> str
```

Call the LLM for a plain-text response.

**Arguments**

- `prompt` (`str`): Prompt sent to the language model.

**Returns**

- `str`: The text.

**Raises**

- `LLMResponseError`: If the LLM returns an empty string.

### OrpheusEngine._llm_json

```python
_llm_json(prompt: str) -> dict[str, Any]
```

Call the LLM for a JSON response and parse it.

**Arguments**

- `prompt` (`str`): Prompt sent to the language model.

**Returns**

- `dict[str, Any]`: What was collected, with ``str`` keys.

**Raises**

- `LLMResponseError`: If the LLM returns an empty string or invalid JSON.

### OrpheusEngine._persist

```python
_persist(key: str, content: str) -> None
```

Persist a notable creation to Mnemosyne memory.

Fire-and-forget: errors are logged but never propagate.

**Arguments**

- `key` (`str`): Lookup key.
- `content` (`str`): Content to work on.

### OrpheusEngine._wants_polish

```python
_wants_polish(entities: dict) -> bool
```

Whether a draft should be polished: as you asked, or else as it is set.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `bool`: True if a draft should be polished, otherwise False.

### OrpheusEngine._finalize_creation

```python
_finalize_creation(type_: str, draft: str, title: str, metadata: dict, entities: dict) -> tuple[str, Optional[int], dict]
```

Save *draft* as version 1 and, if asked, run one Metis polish pass.

The draft is always stored first, so a polished result becomes
version 2 and the original stays retrievable. Returns
``(final_text, creation_id, polish_info)``; *polish_info* is
``{"requested": False}`` when no pass was wanted.

**Arguments**

- `type_` (`str`): Which kind it is.
- `draft` (`str`): The text before it was polished.
- `title` (`str`): Title text.
- `metadata` (`dict`): More about the work.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `tuple[str, Optional[int], dict]`: In this order: ``polished``, ``creation_id`` and
  ``info``.

### OrpheusEngine._write_poem

```python
_write_poem(entities: dict) -> dict
```

Generate a poem and persist it to DB and memory.

Say, for example: "write me a poem about the ocean" or "write me a poem about autumn and
polish it".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._brainstorm

```python
_brainstorm(entities: dict) -> dict
```

Generate a structured brainstorm and format it for display.

Say, for example: "brainstorm ideas for my project".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._creative_prompt

```python
_creative_prompt(entities: dict) -> dict
```

Generate a set of creative prompts for a given medium and theme.

Say, for example: "give me a creative writing prompt" or "give me 3 art prompts about the
ocean".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._generate_lyrics

```python
_generate_lyrics(entities: dict) -> dict
```

Generate song lyrics and persist them to DB and memory.

Say, for example: "generate lyrics about missing home".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._write_story

```python
_write_story(entities: dict) -> dict
```

Generate a short story and persist it to DB and memory.

Say, for example: "write me a short sci-fi story about a lighthouse keeper".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._continue_writing

```python
_continue_writing(entities: dict) -> dict
```

Continue an existing piece of text in its own voice and style.

Say, for example: "can you continue this story from where I left off" or "continue the
story".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._critique_writing

```python
_critique_writing(entities: dict) -> dict
```

Give structured creative feedback on a piece of text.

Say, for example: "give me feedback on this poem I wrote".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._rewrite_style

```python
_rewrite_style(entities: dict) -> dict
```

Rewrite existing text in a different tone/style, same meaning.

Say, for example: "rewrite this poem to sound more melancholic".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._generate_names

```python
_generate_names(entities: dict) -> dict
```

Generate a set of creative name options and persist them.

Say, for example: "give me 5 fantasy character names".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._get_creations

```python
_get_creations(entities: dict) -> dict
```

Recall past creations from Orpheus's own DB, optionally filtered.

Say, for example: "show me poems I've written before".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._resolve_creation

```python
_resolve_creation(entities: dict) -> tuple[Optional[dict], Optional[dict]]
```

Pick the creation an intent refers to.

Order: explicit id (``creation_id`` / ``id``) -> newest match for
the ``type`` / ``keyword`` filters -> newest creation overall.
Returns ``(row, None)`` or ``(None, error_or_clarify_response)``.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `tuple[Optional[dict], Optional[dict]]`: The creation an intent refers to.

### OrpheusEngine._revise_creation

```python
_revise_creation(entities: dict) -> dict
```

Revise a saved creation as a NEW version; the original is kept.

Say, for example: "revise my last poem to make the ending more hopeful".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._get_versions

```python
_get_versions(entities: dict) -> dict
```

List a creation's versions, or show the full text of one.

Say, for example: "show me the version history of my last story".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._restore_version

```python
_restore_version(entities: dict) -> dict
```

Make an earlier version current again — by appending a copy, so
the history stays complete and nothing is lost.

Say, for example: "go back to version 1 of creation 12".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### OrpheusEngine._export_creation

```python
_export_creation(entities: dict) -> dict
```

Write a creation to a .md or .txt file inside the export directory.

Say, for example: "export my last poem as markdown".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _int_from

```python
_int_from(value: Any, raw: str='') -> Optional[int]
```

A whole number from an entity ("500", 500) or, failing that, the first number in *raw* ("1,200 words", "2k").

**Arguments**

- `value` (`Any`): The value to work on.
- `raw` (`str`): Your own words. Defaults to ``''``.

**Returns**

- `Optional[int]`: A whole number from an entity ("500", 500) or, failing that, the first number
  in *raw* ("1,200 words", "2k"). None when there is nothing to give.

## _extract

```python
_extract(entities: dict, *keys: str) -> str
```

Return the first non-empty value found under any of *keys*.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `*keys` (`str`): The names of the details to try, in this order.

**Returns**

- `str`: The parsed value.

## _normalise

```python
_normalise(value: str, valid: frozenset[str], default: str) -> str
```

Return *value* if it is in *valid* (case-insensitive), else *default*.

An empty *value* returns *default* without a warning.

**Arguments**

- `value` (`str`): The value.
- `valid` (`frozenset[str]`): The allowed words.
- `default` (`str`): What to give when nothing fits.

**Returns**

- `str`: The cleaned value.

## _normalise_pov

```python
_normalise_pov(value: str) -> str
```

Resolve a free-form point-of-view entity to a canonical value via
`_POV_ALIASES`, defaulting to `_DEFAULT_POV` when unrecognised.

Kept separate from `_normalise()` because "third person" is a genuine
prefix of two distinct valid values (limited/omniscient); an ordered
alias table resolves that deterministically where generic frozenset
prefix-matching could not.

**Arguments**

- `value` (`str`): The value to work on.

**Returns**

- `str`: The cleaned pov.

## _truthy

```python
_truthy(value: Any, default: bool=False) -> bool
```

Interpret a loosely-typed flag from NLU entities ("yes", "off", True).

Unrecognised values fall back to *default* rather than guessing.

**Arguments**

- `value` (`Any`): The value to work on.
- `default` (`bool`): Unrecognised values fall back to *default* rather than guessing.

**Returns**

- `bool`: True for yes, False for no.

## _to_int

```python
_to_int(value: Any) -> Optional[int]
```

Parse "12", 12, "v2" or "version 3" to an int; None if there isn't one.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `Optional[int]`: What was understood; see above.

## _polish_note

```python
_polish_note(polish: dict) -> str
```

One-line footer describing what the optional polish pass did.

**Arguments**

- `polish` (`dict`): What was changed while polishing.

**Returns**

- `str`: One-line footer describing what the optional polish pass did.

## _version_label

```python
_version_label(v: dict) -> str
```

Name a version with its note.

**Arguments**

- `v` (`dict`): The version.

**Returns**

- `str`: A version with its note.

## _format_history_lines

```python
_format_history_lines(versions: list[dict]) -> str
```

Write the versions of a work as lines.

**Arguments**

- `versions` (`list[dict]`): The versions.

**Returns**

- `str`: The formatted history lines.

## _format_versions

```python
_format_versions(title: str, creation_id: int, versions: list[dict]) -> str
```

Write the versions of a work, with how to go back.

**Arguments**

- `title` (`str`): Title text.
- `creation_id` (`int`): Identifier of the creation.
- `versions` (`list[dict]`): The versions.

**Returns**

- `str`: The formatted versions.

## _collect_missing

```python
_collect_missing(*checks: tuple[str, str, str]) -> list[str]
```

Return clarification questions for any field whose value is empty.

Each *check* is a ``(field_name, current_value, question)`` triple.

**Arguments**

- `*checks` (`tuple[str, str, str]`): What is needed: the detail, its question and its value.

**Returns**

- `list[str]`: Clarification questions for any field whose value is empty.

## _clarify

```python
_clarify(questions: list[str]) -> dict
```

Build a question back to you.

**Arguments**

- `questions` (`list[str]`): The questions to ask you.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _validate_brainstorm

```python
_validate_brainstorm(data: Any) -> bool
```

Return True if *data* has the minimum expected brainstorm structure.

Checks each branch is itself a dict, not just that ``branches`` is a
list — local LLMs occasionally return a list of plain strings instead
of the requested objects, which used to slip past this check and crash
inside ``_format_brainstorm`` instead (caught only by the outer
``handle()`` try/except, which then discards a perfectly usable
``central_idea``/``first_action`` and reports a generic error instead
of the specific "malformed" message).

**Arguments**

- `data` (`Any`): The data to use.

**Returns**

- `bool`: True if *data* has the minimum expected brainstorm structure, otherwise False.

## _format_brainstorm

```python
_format_brainstorm(topic: str, result: dict) -> str
```

Render a brainstorm result dict as a readable tree.

**Arguments**

- `topic` (`str`): The subject.
- `result` (`dict`): Result to inspect.

**Returns**

- `str`: The formatted brainstorm.

## _format_creative_prompts

```python
_format_creative_prompts(medium: str, theme: str, prompts: list[dict]) -> str
```

Render a list of creative prompt dicts as a numbered display.

**Arguments**

- `medium` (`str`): What it is for, such as a poem or a picture.
- `theme` (`str`): The subject.
- `prompts` (`list[dict]`): The ideas.

**Returns**

- `str`: The formatted creative prompts.

## _validate_critique

```python
_validate_critique(data: Any) -> bool
```

Return True if *data* has the minimum expected critique structure:
a dict with at least one non-empty feedback list (strengths and/or
areas_to_improve). Mirrors `_validate_brainstorm`'s defensive stance
against a local LLM returning the wrong shape.

**Arguments**

- `data` (`Any`): The data to use.

**Returns**

- `bool`: True if *data* has the minimum expected critique structure, otherwise False.

## _format_critique

```python
_format_critique(result: dict) -> str
```

Render a critique result dict as readable feedback.

**Arguments**

- `result` (`dict`): Result to inspect.

**Returns**

- `str`: The formatted critique.

## _format_names

```python
_format_names(category: str, theme: str, names: list[dict]) -> str
```

Render a list of name-option dicts as a numbered display.

**Arguments**

- `category` (`str`): Category name.
- `theme` (`str`): The subject.
- `names` (`list[dict]`): The names.

**Returns**

- `str`: The formatted names.

## _format_creations

```python
_format_creations(rows: list[dict]) -> str
```

Render a list of DB creation rows as a readable, dated index.

**Arguments**

- `rows` (`list[dict]`): Database rows.

**Returns**

- `str`: The formatted creations.

## _safe_db

```python
_safe_db(fn: Any, *args: Any, **kwargs: Any) -> Any
```

Call a DB function, logging and swallowing any exception.

Creative output must never be withheld because the DB write failed.
Returns the function's result (e.g. the new row id), or None on failure.

**Arguments**

- `fn` (`Any`): Function to call.
- `*args` (`Any`): Extra positional arguments, passed through.
- `**kwargs` (`Any`): Extra keyword arguments, passed through.

**Returns**

- `Any`: The function's result . None if ``Exception`` is caught.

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
