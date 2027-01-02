# modules/metis/engine.py

[Source](../../../../modules/metis/engine.py) · [Index](../../README.md)

MetisEngine: writing-assistance module (grammar/spelling correction,
clarity, style, tone, rewriting, content drafting, summarising, citation
formatting, consistency checks, readability, and writing stats).

Scope boundary
--------------
Metis owns *editing and utilitarian content generation* — it takes the
user's own text (or a content-generation brief) and returns corrected,
rewritten, or drafted text. It deliberately does NOT own:
  - Poems, lyrics, brainstorming, or creative prompts — that's Orpheus's
    territory (artistic/fictional creative writing). Routing the same verb
    ("write me a ...") to two different gods would be ambiguous, so the
    boundary is: fiction/verse -> Orpheus, everything else -> Metis.
  - Actually sending email or creating calendar events — that's Hermes.
    Metis can *draft* an email's text (`draft_content` with
    content_type="email"), but never transmits anything; the user (or a
    future explicit hand-off to Hermes) does that.
  - True web-scale plagiarism detection — that needs a live index of the
    web, which this module has no access to. `check_plagiarism` is
    intentionally honest about that limitation rather than pretending to
    scan the internet locally.

Writing-workflow features
-------------------------
- ``writing_session`` chains an Orpheus draft into a Metis critique and
  (optionally) a polish pass in one command; ``polish_text`` runs the same
  pass on text you supply. Orpheus can also request the pass itself via
  ``polish_pass()`` (see ``attach_orpheus``).
- ``learn_style`` builds a profile of the user's own voice from pasted
  samples (measured habits plus a short LLM summary). Rewrite / correct /
  clarity / draft / expand / shorten then respect it, unless the request
  says ``use_style: false``.
- shorten / expand / summarise / draft accept exact targets
  (``target_words``, ``max_words``, ``min_words``, ``target_grade``) and
  verify the result, retrying once if it missed.
- ``export_session`` writes a session or any saved item to .md / .txt.
- ``check_plagiarism`` spot-checks distinctive passages against a web
  search when one is attached, and reports the sources it found.

Design notes (mirrors modules/orpheus/engine.py conventions)
--------------------------------------------------------------
- All LLM calls are isolated behind typed helpers that never raise;
  failures produce graceful response dicts rather than propagating
  exceptions.
- JSON parsing is strict: the raw string is validated against an expected
  shape before use, so a malformed LLM response never crashes a handler.
- DB persistence is fire-and-forget: a failure there must never withhold
  the actual writing output from the user.
- Prompts, defaults, and valid option sets are module-level constants so
  they can be audited and changed without touching business logic.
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

## MetisError

```python
class MetisError(Exception)
```

Base exception for MetisEngine failures.

## LLMResponseError

```python
class LLMResponseError(MetisError)
```

Raised when the LLM returns an empty or unparseable response.

## MetisEngine

```python
class MetisEngine(BaseModule)
```

Writing-assistance module: correction, clarity, style, tone, rewriting,
content drafting, summarising/expanding/shortening, outlining, citation
formatting, consistency checks, readability, and writing stats — all
backed by a local LLM via Ollama.

Parameters
----------
ollama_cfg:
    Dict with optional keys ``model``, ``host``, ``port``.
memory:
    Optional Mnemosyne memory engine for persisting notable output
    (rewrites, drafts, citations).
db_path:
    Override the default SQLite database path (useful in tests).
llm:
    Optional pre-built HestiaLLM instance (preferred path, same as
    Orpheus) — falls back to ``core.ollama_client.generate`` if absent.
export_dir:
    Directory ``export_session`` writes into (default ``data/exports``).

### MetisEngine.__init__

```python
__init__(ollama_cfg: Optional[dict[str, Any]]=None, memory: Any=None, db_path: Optional[Path]=None, llm: Optional[Any]=None, export_dir: Optional[Path | str]=None) -> None
```

Initialise the ``MetisEngine``.

**Arguments**

- `ollama_cfg` (`Optional[dict[str, Any]]`): Dict with optional keys ``model``, ``host``, ``port``.
- `memory` (`Any`): Optional Mnemosyne memory engine for persisting notable output (rewrites, drafts,
  citations).
- `db_path` (`Optional[Path]`): Override the default SQLite database path (useful in tests).
- `llm` (`Optional[Any]`): Optional pre-built HestiaLLM instance (preferred path, same as Orpheus) —
  falls back to ``core.ollama_client.generate`` if absent.
- `export_dir` (`Optional[Path | str]`): Directory ``export_session`` writes into (default
  ``data/exports``).

### MetisEngine.query_voice_profile

```python
query_voice_profile(params: dict) -> dict
```

How you write, as learned from your own texts, for a module that writes in your name.

**Arguments**

- `params` (`dict`): Unused.

**Returns**

- `dict`: ``guide`` (a passage for a prompt, "" when nothing was learned) and ``samples`` (how many texts it rests on).

### MetisEngine.query_film_script

```python
query_film_script(params: dict) -> Optional[dict]
```

A saved script in the form that can be filmed.

**Arguments**

- `params` (`dict`): ``name``; the newest when empty.

**Returns**

- `Optional[dict]`: The script, or None.

### MetisEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Return whether this module handles *intent*.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True if this module handles *intent*, otherwise False.

### MetisEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Process the intent and return a response dict.

Never raises; all errors produce a graceful response dict.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine.get_context

```python
get_context() -> dict
```

Return a lightweight context snapshot for NLU enrichment.

**Returns**

- `dict`: A dictionary with ``metis_recent_types`` and ``metis_total_items``.

### MetisEngine.attach_orpheus

```python
attach_orpheus(orpheus: Any) -> None
```

Kept so older wiring still runs; it does nothing.

``writing_session`` asks Orpheus to draft through a plan step, so Metis
keeps no reference to Orpheus.

**Arguments**

- `orpheus` (`Any`): Ignored.

### MetisEngine.attach_web_search

```python
attach_web_search(search_fn: Any, fetch_fn: Any=None) -> None
```

Give ``check_plagiarism`` a way to look passages up.

*search_fn(query, max_results=N)* must return a list of
``{"title": ..., "url": ...}`` dicts (``HestiaBrowserAgent
.search_web_results`` fits). *fetch_fn(url)* — optional — returns a
page's text (``get_page_text``) and lets Metis confirm that a
passage really appears on the page a search returned, instead of
reporting every search hit as a match.

**Arguments**

- `search_fn` (`Any`): Searches the web.
- `fetch_fn` (`Any`): Reads a page. Optional.

### MetisEngine._dispatch

```python
_dispatch(intent: str, entities: dict) -> dict
```

Route *intent* to the handler that answers it.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._payload

```python
_payload(entities: dict) -> str
```

The text the request is about: an explicit entity, else what follows the command ("...: <text>").

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `str`: The text the request is about: an explicit entity, else what follows the command
  ("...: <text>").

### MetisEngine._doc_text

```python
_doc_text(entities: dict) -> tuple[str, Optional[Path]]
```

The text to work on: a file's, or what stands in the request.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `tuple[str, Optional[Path]]`: The text to work on: a file's, or what stands in the
  request.

### MetisEngine._find_doc_by_name

```python
_find_doc_by_name(raw: str) -> Optional[Path]
```

'proofread chapter3.docx' with no folder: look it up in Athena's laptop index, then the usual folders.

**Arguments**

- `raw` (`str`): Your own words.

**Returns**

- `Optional[Path]`: The ``Path``. None if ``not m``.

### MetisEngine._technical_check

```python
_technical_check(entities: dict) -> dict
```

Check a technical text: units, symbols, references and abbreviations.

Say, for example: "check my thesis paragraph for units, acronyms and references: The PEMFC
ran at 5kN".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._convert_spelling

```python
_convert_spelling(entities: dict) -> dict
```

Answer requests such as "convert this to British English: we analyzed the color".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._proofreader

```python
_proofreader()
```

The proofreader for whole documents, made on first use.

**Returns**

- The proofreader for whole documents, made on first use.

### MetisEngine._proofread_file

```python
_proofread_file(entities: dict) -> dict
```

Correct a whole document.

Say, for example: "proofread C:/Users/me/Documents/chapter3.docx".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._llm_text

```python
_llm_text(prompt: str) -> str
```

Ask the language model for text.

**Arguments**

- `prompt` (`str`): Prompt sent to the language model.

**Returns**

- `str`: The finished text.

**Raises**

- `LLMResponseError`: If ``not result or not result.strip()``.

### MetisEngine._llm_json

```python
_llm_json(prompt: str) -> dict[str, Any]
```

Ask the language model for JSON.

**Arguments**

- `prompt` (`str`): Prompt sent to the language model.

**Returns**

- `dict[str, Any]`: What was collected, with ``str`` keys.

**Raises**

- `LLMResponseError`: When the wrapped operation fails.

### MetisEngine._persist

```python
_persist(key: str, content: str) -> None
```

Fire-and-forget Mnemosyne persistence, same as Orpheus._persist.

**Arguments**

- `key` (`str`): Lookup key.
- `content` (`str`): Content to work on.

### MetisEngine._save

```python
_save(type_: str, content: str, title: str, input_text: str, metadata: dict) -> Optional[int]
```

Fire-and-forget DB write. Never withholds output on failure.

Returns the new row id (or None if the write failed) so callers
that need to refer back to the item — sessions, exports — can.

**Arguments**

- `type_` (`str`): Which kind it is.
- `content` (`str`): Content to work on.
- `title` (`str`): Title text.
- `input_text` (`str`): Your text.
- `metadata` (`dict`): More about the work, as JSON.

**Returns**

- `Optional[int]`: The new row id .

### MetisEngine._load_profile

```python
_load_profile() -> Optional[dict]
```

The stored voice profile as a dict, or None (never raises).

**Returns**

- `Optional[dict]`: The stored voice profile as a dict, or None (never raises).

### MetisEngine._style_block

```python
_style_block(entities: dict) -> str
```

Prompt text asking the model to respect the user's learned voice.

Empty when there is no profile, or when the request opted out with
``use_style: false``. Always safe to interpolate: the templates
place it directly after the role line.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `str`: Prompt text asking the model to respect the user's learned voice.

### MetisEngine._generate_with_target

```python
_generate_with_target(prompt: str, target: Optional[LengthTarget]) -> tuple[str, bool, int]
```

Generate text and, if a target is set, check it and retry once.

Returns ``(text, target_met, attempts)``. The retry tells the model
exactly how it missed. If the retry is no closer, the first attempt
is kept. A target that still can't be hit is reported by the caller,
never hidden and never enforced by truncating the text.

**Arguments**

- `prompt` (`str`): Prompt sent to the language model.
- `target` (`Optional[LengthTarget]`): The target to act on.

**Returns**

- `tuple[str, bool, int]`: The generated with target.

### MetisEngine._correct_text

```python
_correct_text(entities: dict) -> dict
```

Correct text.

Say, for example: "can you check my spelling on this paragraph".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._improve_clarity

```python
_improve_clarity(entities: dict) -> dict
```

Answer requests such as "simplify this sentence, it's too wordy".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._suggest_style

```python
_suggest_style(entities: dict) -> dict
```

Answer requests such as "give me style suggestions for this paragraph".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._detect_tone

```python
_detect_tone(entities: dict) -> dict
```

Answer requests such as "what tone does this email come across as".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._rewrite_text

```python
_rewrite_text(entities: dict) -> dict
```

Answer requests such as "rewrite this to sound more confident".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._draft_content

```python
_draft_content(entities: dict) -> dict
```

Answer requests such as "draft an email asking my landlord to fix the heater".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._summarize_text

```python
_summarize_text(entities: dict) -> dict
```

Answer requests such as "summarize this article for me".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._expand_text

```python
_expand_text(entities: dict) -> dict
```

Answer requests such as "expand this paragraph with more detail".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._shorten_text

```python
_shorten_text(entities: dict) -> dict
```

Shorten a text to a wanted length.

Say, for example: "shorten this to fit in a tweet" or "cut this down to under 100 words".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._generate_outline

```python
_generate_outline(entities: dict) -> dict
```

Answer requests such as "give me an outline for a report on renewable energy".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._check_plagiarism

```python
_check_plagiarism(entities: dict) -> dict
```

Spot-check a text's most distinctive passages and report sources.

Metis has no web-scale index, so this never claims an originality
score. What it does instead:

- pick a few distinctive passages (uncommon words, names, numbers);
- if a web search is attached, look each one up as an exact-phrase
  query and, when page fetching is available, confirm the passage
  really appears on the returned page;
- report the *sources* it found — title, URL and whether the match
  was confirmed — rather than a bare similarity number.

With no search attached it says so honestly and hands back the
passages as ready-made quoted queries for a manual check.

Say, for example: "is this plagiarized".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._plagiarism_unsupported

```python
_plagiarism_unsupported(text: str, phrases: list[str], search_failed: bool=False) -> dict
```

Honest fallback: no live search available (or it failed).

**Arguments**

- `text` (`str`): The text to work on.
- `phrases` (`list[str]`): The phrases.
- `search_failed` (`bool`): Whether the search itself didn't work. Defaults to ``False``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._generate_citation

```python
_generate_citation(entities: dict) -> dict
```

Answer requests such as "give me an APA citation for this article".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._project

```python
_project(intent: str, entities: dict) -> dict
```

Start a writing project, log words to it, or say where your projects stand.

Say, for example: "wrote 800 words on the thesis report" or "start a writing project: thesis
report, 15000 words by 1 March".

**Arguments**

- `intent` (`str`): ``project_start``, ``project_log`` or ``project_status``.
- `entities` (`dict`): ``name``, ``target_words``, ``due``, ``words``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._compose_email

```python
_compose_email(entities: dict) -> dict
```

Write the subject and body of a short email, in your learned voice when there is one.

Hermes asks for this before it shows you a draft to send. Nothing is sent here.

Say, for example: "word an email asking Priya to move our meeting to Friday".

**Arguments**

- `entities` (`dict`): ``instruction``, and optionally ``name`` (recipient's first name), ``subject``
  and ``tone``.

**Returns**

- `dict`: Response dict; ``data`` holds ``subject`` and ``body``.

### MetisEngine._translate_text

```python
_translate_text(entities: dict) -> dict
```

Translate text into another language, in pieces small enough for the model.

Say, for example: "translate this into French: good morning, everyone" or "translate into
Marathi: the meeting is moved to Friday".

**Arguments**

- `entities` (`dict`): ``text`` (or ``content``) and ``target_language`` (or ``language``).

**Returns**

- `dict`: Response dict with the reply text under ``response``; ``data`` holds ``translation``,
  ``target_language`` and ``pieces``.

### MetisEngine._check_consistency

```python
_check_consistency(entities: dict) -> dict
```

Answer requests such as "check this document for consistent capitalization and
terminology".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._readability_report

```python
_readability_report(entities: dict) -> dict
```

Say how easy a text is to read.

Say, for example: "how readable is this piece".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._writing_stats

```python
_writing_stats() -> dict
```

Say what you had Metis do so far.

Say, for example: "how much writing have I had you help with".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine.polish_pass

```python
polish_pass(text: str, kind: str='prose', entities: Optional[dict]=None, revise: bool=True) -> dict[str, Any]
```

One round of critique, then (optionally) one revision.

This is the public hook Orpheus calls for its polish-pass toggle and
that ``writing_session`` / ``polish_text`` use. It never raises.

Returns a dict with:
  ok        False if a step failed (see ``reason``); True otherwise
  polished  the revised text (the input unchanged if nothing to fix)
  changed   whether ``polished`` differs from the input
  issues    the concrete weaknesses the critique found
  verdict   "good" (nothing worth fixing) or "needs_work"

``kind="creative"`` tells the model to protect voice, imagery and
line breaks, and skips the personal style profile: a poem should
not be edited toward the user's email voice. Only a single round
is ever run — the critique loop is deliberately not iterative.

**Arguments**

- `text` (`str`): The text to work on.
- `kind` (`str`): Kind of item. Defaults to ``'prose'``.
- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.
- `revise` (`bool`): Whether to correct the text or only judge it. Defaults to ``True``.

**Returns**

- `dict[str, Any]`: One round of critique, then (optionally) one revision.

### MetisEngine._polish_text

```python
_polish_text(entities: dict) -> dict
```

Polish a text without changing what it says.

Say, for example: "polish this paragraph".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._writing_session

```python
_writing_session(entities: dict) -> dict
```

One command: Orpheus drafts, Metis critiques once and polishes.

The original Orpheus draft is always kept (as version 1 of the
creation); the polished text is added as version 2, so the session
never costs you the draft.

Say, for example: "start a writing session for a short story about a lighthouse keeper".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._learn_style

```python
_learn_style(entities: dict) -> dict
```

Learn your writing style from a text of yours.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._build_profile

```python
_build_profile(samples: list[dict]) -> tuple[dict, bool]
```

Measure every sample; add an LLM voice summary from the latest few.

**Arguments**

- `samples` (`list[dict]`): Your texts.

**Returns**

- `tuple[dict, bool]`: What was measured.

### MetisEngine._show_style_profile

```python
_show_style_profile() -> dict
```

Answer requests such as "what's my writing style profile".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._clear_style_profile

```python
_clear_style_profile() -> dict
```

Answer requests such as "forget my writing style".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MetisEngine._export_session

```python
_export_session(entities: dict) -> dict
```

Write a writing session (or any saved Metis item) to .md or .txt.

Picks, in order: the item ``session_id`` / ``id`` names; otherwise
the latest writing session; otherwise the latest item of any kind.

Say, for example: "export that writing session as a text file".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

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

## _truthy

```python
_truthy(value: Any, default: bool=False) -> bool
```

Interpret a loosely-typed flag from NLU entities; unknown -> *default*.

**Arguments**

- `value` (`Any`): The value to work on.
- `default` (`bool`): What to give when nothing fits. Defaults to ``False``.

**Returns**

- `bool`: True for yes, False for no.

## _to_int

```python
_to_int(value: Any) -> Optional[int]
```

Parse 12, "12" or "session 12" to an int; None if there isn't one.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `Optional[int]`: What was understood; see above.

## _str_list

```python
_str_list(value: Any, limit: int) -> list[str]
```

Keep only non-empty strings from an LLM-supplied list, capped at *limit*.

**Arguments**

- `value` (`Any`): The value to work on.
- `limit` (`int`): How many to give at most.

**Returns**

- `list[str]`: The entries, each a ``str``.

## _session_kind

```python
_session_kind(entities: dict) -> str
```

Resolve poem / lyrics / story from entities, or from words in raw_query.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `str`: The text.

## _session_status

```python
_session_status(result: dict, changed: bool, do_polish: bool, creation_id: Any) -> str
```

One-line footer saying what the session did with the draft.

**Arguments**

- `result` (`dict`): Result to inspect.
- `changed` (`bool`): Whether the text was changed.
- `do_polish` (`bool`): Whether to improve the style after correcting.
- `creation_id` (`Any`): Identifier of the creation.

**Returns**

- `str`: One-line footer saying what the session did with the draft.

## _style_clause

```python
_style_clause(profile: dict) -> str
```

Build the prompt fragment that carries a learned voice profile.

Starts with a newline and has no trailing newline, so the templates can
place it right after the role line; returns "" when the profile has
nothing usable in it.

**Arguments**

- `profile` (`dict`): How you write.

**Returns**

- `str`: The prompt fragment that carries a learned voice profile.

## _format_style_profile

```python
_format_style_profile(profile: dict) -> str
```

Write what is typical for your way of writing.

**Arguments**

- `profile` (`dict`): How you write.

**Returns**

- `str`: The formatted style profile.

## _target_block

```python
_target_block(target: Optional[LengthTarget]) -> str
```

Prompt fragment for a length target ("" when none).

**Arguments**

- `target` (`Optional[LengthTarget]`): The target to act on.

**Returns**

- `str`: Prompt fragment for a length target ("" when none).

## _describe_target

```python
_describe_target(target: LengthTarget) -> str
```

Say the wanted length and level in words.

**Arguments**

- `target` (`LengthTarget`): The target to act on.

**Returns**

- `str`: The text.

## _target_footer

```python
_target_footer(text: str, target: Optional[LengthTarget], met: bool=True) -> str
```

Short, honest note on whether a requested target was hit.

**Arguments**

- `text` (`str`): The text to work on.
- `target` (`Optional[LengthTarget]`): The target to act on.
- `met` (`bool`): Whether the wanted length was reached. Defaults to ``True``.

**Returns**

- `str`: The text.

## _target_data

```python
_target_data(output: str, source: str, target: Optional[LengthTarget], met: bool, attempts: int) -> dict[str, Any]
```

Structured target results for `data` (empty when no target was set).

**Arguments**

- `output` (`str`): Where to write the output.
- `source` (`str`): Where the data came from.
- `target` (`Optional[LengthTarget]`): The target to act on.
- `met` (`bool`): Whether the wanted length was reached.
- `attempts` (`int`): How many tries went into the work.

**Returns**

- `dict[str, Any]`: A dictionary with ``target``, ``target_met``, ``attempts``,
  ``output_words``, ``input_words`` and ``reading_grade``.

## _format_plagiarism

```python
_format_plagiarism(checked: int, sources: list[dict], matched: set[str]) -> str
```

Render the spot-check outcome, sources first, with honest caveats.

**Arguments**

- `checked` (`int`): How many sentences were compared.
- `sources` (`list[dict]`): The sources.
- `matched` (`set[str]`): The sentences that were found elsewhere.

**Returns**

- `str`: The formatted plagiarism.

## _normalise

```python
_normalise(value: str, valid: frozenset[str], default: str) -> str
```

Return *value* if it is in *valid* (case-insensitive), else *default*.

**Arguments**

- `value` (`str`): The value.
- `valid` (`frozenset[str]`): The allowed words.
- `default` (`str`): What to give when nothing fits.

**Returns**

- `str`: The cleaned value.

## _collect_missing

```python
_collect_missing(*checks: tuple[str, str, str]) -> list[str]
```

List the questions for whatever is missing.

**Arguments**

- `*checks` (`tuple[str, str, str]`): What is needed: the detail, its question and its value.

**Returns**

- `list[str]`: The questions for whatever is missing.

## _clarify

```python
_clarify(questions: list[str] | str) -> dict
```

Build a question back to you.

**Arguments**

- `questions` (`list[str] | str`): The questions to ask you, or one.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _format_corrections

```python
_format_corrections(corrected: str, changes: list[dict]) -> str
```

Write the corrected text and what was changed.

**Arguments**

- `corrected` (`str`): The corrected text.
- `changes` (`list[dict]`): The changes that were made.

**Returns**

- `str`: The formatted corrections.

## _format_style_suggestions

```python
_format_style_suggestions(suggestions: list[dict], revised: str) -> str
```

Write the text in your style, with what was changed.

**Arguments**

- `suggestions` (`list[dict]`): What could be better.
- `revised` (`str`): The text in your style.

**Returns**

- `str`: The formatted style suggestions.

## _format_outline

```python
_format_outline(title: str, sections: list[dict]) -> str
```

Write an outline as text.

**Arguments**

- `title` (`str`): Title text.
- `sections` (`list[dict]`): The parts of the outline.

**Returns**

- `str`: The formatted outline.

## _format_consistency

```python
_format_consistency(issues: list[dict]) -> str
```

Write where a text contradicts itself or changes its spelling.

**Arguments**

- `issues` (`list[dict]`): What was found.

**Returns**

- `str`: The formatted consistency.

## _format_readability

```python
_format_readability(result: dict, metrics: Optional[dict]=None) -> str
```

Write how easy a text is to read.

**Arguments**

- `result` (`dict`): Result to inspect.
- `metrics` (`Optional[dict]`): The figures that were measured. Optional.

**Returns**

- `str`: The formatted readability.

## _format_stats

```python
_format_stats(stats: dict) -> str
```

Write how often each ability was used.

**Arguments**

- `stats` (`dict`): The figures.

**Returns**

- `str`: The formatted stats.

## _safe_db

```python
_safe_db(fn: Any, *args: Any, **kwargs: Any) -> Any
```

Call a DB function, logging and swallowing any exception.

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
