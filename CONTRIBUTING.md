# Contributing to Hestia

Notes-to-future-self for working on this codebase. The point of this file
is to stop the drift bugs that have already happened here from happening
again — each rule below exists because something silently broke when it
wasn't followed.

First time here? Read [docs/START_HERE.md](docs/START_HERE.md); it follows one request through the code and adds a first ability.

---

## The one rule: `intent_registry.py` is the source of truth

**Adding a new intent is one line in `modules/hecate/intent_registry.py`,
plus one line in the module that owns it, plus one entry in the NLU
prompt.** Nothing else.

```python
# modules/hecate/intent_registry.py
INTENT_MODULE_MAP: dict[str, str] = {
    ...
    "apollo_log_stretching": "apollo",   # <- the one line
}
```

### Why this matters

"Which intents exist and which module handles them" used to be encoded
independently in four places: `core/nlu.py`'s whitelist,
`config/nlu_prompt.txt`'s valid-intent list, a stack of ~15 hand-written
`if intent in {...}` tiers in `modules/hecate/engine.py`, and the
orchestrator's own copy of the module-prefix list. They drifted. The
result was that **four working, tested modules had intents no user could
ever reach** — Pluto's `optimize_portfolio`, `backtest_strategy`,
`forecast_spending` and `financial_advisor_chat`, Iris's `iris_analyse`
and `iris_query`, and Athena's `athena_ingest` and `athena_status` — real
features, with tests, unreachable by voice or chat because the NLU was
never told they existed.

Nothing errored. There was no failing test, no log line. The features
simply didn't exist from the user's side.

### The full checklist for a new intent

> **Shortcut for steps 1, 4 and 5 below:** `python scripts/new_intent.py --module <module> --intent <name> --example "<utterance>" --alias "<phrase>"`
> edits the registry (and bumps `REGISTRY_VERSION`), the prompt (list and example), the aliases and `tests/snapshots/intent_snapshot.json`, regenerates
> `nlu_examples.yaml`, and prints the handler stub for steps 2 and 3. `--dry-run` shows what it would do. See `docs/OPERATIONS.md`.


1. **Register it.** One entry in `INTENT_MODULE_MAP`.
2. **Declare it in the owning module.** Add the *unprefixed* name to that
   module's `_INTENTS` set — `"log_stretching"`, not
   `"apollo_log_stretching"`. The orchestrator strips the module prefix
   before calling `can_handle()`/`handle()`, so a prefixed entry in
   `_INTENTS` can never match. `modules/base.py` enforces the naming
   convention at class-definition time.
3. **Handle it.** A branch in that module's `handle()` returning the
   standard `{"response": str, "data": dict, "confidence": float}` dict.
4. **Add it to `config/nlu_prompt.txt`.** Both the `Valid intents:` block
   *and* at least one few-shot example. The prompt is plain text fed to
   the LLM and can't import Python, so this is the one copy that has to be
   maintained by hand.
5. **Bump `REGISTRY_VERSION`.** MINOR for an addition, MAJOR if you
   removed or reassigned an intent (that's breaking for any client that
   cached the intent list).
6. **Run the tests.** `tests/test_registry_contract.py` fails if the
   prompt and the registry disagree in either direction, and if a module
   doesn't declare an intent the registry assigned to it.
7. **Regenerate the guide.** `python scripts/build_module_guide.py` rewrites
   `god_function.md`, and `python scripts/build_reference.py` the code
   reference and `docs/MODULES.md`; `tests/test_docs.py` fails if you forget.

### Docstrings

Every function has one in Google's style; nested functions too.

- **First line:** what it does or gives, in a sentence that somebody who has never seen the file understands. Not the name again: "Build the result." says nothing.
- **Args:** what each value means, with its unit or an example. **Returns:** what comes back, and when it is `None`. **Raises:** in which case.
- An ability also shows what you can say: `Say, for example: "is alexa connected".`
- Plain words before jargon. Explain a formula's source when it isn't in every textbook.

`tests/test_docstrings.py` refuses missing docstrings, unexplained arguments and phrases that carry no meaning. It can't tell whether a text is true; you have to.

### What not to do

- Don't add an `if intent == ...` branch to `modules/hecate/engine.py`.
  Tier 1 routes every registered intent in O(1) already. The text-trigger
  tiers exist only for phrasings the NLU reliably *mis*classifies — that's
  a model-accuracy workaround, not a routing table.
- Don't add a phrasing to `config/nlu_prompt.txt` when what you actually
  want is a deterministic mapping. Use `config/intent_aliases.yaml`
  for a fixed phrase, or `core/known_routes.py` when the request also
  carries details (see "The order a request is understood in"). Both
  resolve before the LLM call. The prompt file is about 170 KB: with
  `nlu.prompt_mode: retrieval` only the most similar examples are sent, but
  in `legacy` mode all of it goes with every query.
- Don't put an intent name in `config/intent_aliases.yaml` that isn't in
  the registry. It'll be dropped at load time with a warning, and
  `tests/test_intent_aliases.py` will fail.

### Adding a deeper ability (skill)

Write one function in the module's `skills.py`, under `@SKILLS.add("module_name", r"phrase", ...)` (see `core/skills.py`). It gets the
engine, the words as typed and what the phrase matched, and returns text, or text and data. Raise `ValueError` with a full sentence for
anything it can't do. A phrase must match the whole request. Then:

1. `python scripts/new_intent.py --module pluto --intent pluto_my_thing --example "..." --response "..."`, and its risk (READ or WRITE) in
   `_RISK_OVERRIDES` in `modules/hecate/intent_registry.py`
2. `python scripts/build_manifests.py`, `python scripts/build_module_guide.py` and `python tests/hecate_golden.py --update`
3. a test with an answer you know beforehand in `tests/test_skills.py`. `tests/test_agent.py` checks that every ability can be reached and takes no
   other module's phrases.

The agent (`core/agent.py`) finds it by itself through its name and example. An ability that only calculates but is filed as a change
can be listed in `LOOKS` in `modules/hecate/toolbox.py`; only do that if it writes nothing at all.

Larger groups are in files of their own (`science_skills.py`, `care_skills.py`, ...), taken in at the end of the module's `skills.py`. Such a file may
import from `skills.py` only inside a function. Records that need no table of their own go into `core.book.book("module")`. Ask before a change with
`core.skills.confirm`, which gives the answer a mark that can't be made up.

### Adding a service on the internet

1. One entry in `core/api_catalogue.py`: what for, its hosts, where the key goes, the steps, the free limit, what it gets to see, and a small `probe`.
2. Ask it with `core.api_hub.get("name", url, {...}, ttl=...)`. Never call `requests` yourself: the hub adds the key, checks the host, counts and
   words the faults. Use `hub.first(...)` when several services can answer.
3. The ability goes into the module's `api_skills.py`, like any other skill.
4. The names of its keys go into `.env.example`; then `python scripts/api_keys.py guide`, and an answer of the service into `ANSWERS` in
   `tests/test_api_services.py`.

### Writing a plugin

`python scripts/new_skill.py coin_flip --say "toss a coin"` writes a file in `skills/` and a test. It is loaded at the next start and needs no
registration. `python scripts/new_skill.py --check` looks at all of them. The kit has a version (`PLUGIN_API` in `core/module_loader.py`): raise it when
a plugin written for the old one would break. A plugin has all of Hestia's rights.

### Phrases that depend on what is connected

"Lock my desktop" is for the companion only if a desktop is connected, and for Tethys otherwise. `@SKILLS.add(..., check=fn)` lets a phrase look at its
named parts before it claims a request; the device phrases (`modules/hestia/device_skills.py`) ask `core/device_words.py`. Test both states.

### Adding something a device can do

1. The errand's name in `ACTIONS` (`core/devices.py`) and in `ALLOWED`, or `OFF` if it can lose work (`companion/hestia_companion.py`), with one branch in `do`.
   The companion stays one file, standard library only, Python 3.9.
2. Words never go into a command line or script: pass them as an argument, through standard input, or as `HESTIA_TEXT`.
3. A new address goes under `/api/device/` or `/api/tv/` only if that key may use it; `gate` in `core/device_web.py` refuses the rest.
4. A new reading: its range in `READINGS`, and where it belongs in `core/device_links.py`.

### Adding a laptop operation (Tethys)

Add one `op(...)` to a file in `modules/tethys/ops/`: an id, a title, the phrases, the PowerShell, and `before` and
`undo` if it can be taken back. No new intent is needed. The rules:

- Read values from `$P`; never build a command out of text. What the user typed is data.
- Set `risk=RISKY` and a `typed` phrase if it can destroy data. Set `admin=True` if it needs administrator rights.
- `Run` stops on an error code, `Look` ignores it. Write for Windows PowerShell 5.1.
- `python -m pytest tests/test_tethys.py` checks that each phrase reaches its own operation, takes nothing from other
  modules, and that every script parses (this last check needs PowerShell on PATH).

### The order a request is understood in

`HestiaNLU.understand` stops at the first step that knows the answer:

| Step | Where | Use it for |
|---|---|---|
| Deeper abilities | `core/skills.py`, each `modules/<name>/skills.py` | "prepare me for my exam on 20 January"; the phrase must be the whole request |
| Laptop requests | `modules/tethys/route.py` | "restart the Print Spooler service"; matched against fixed phrases, never guessed |
| Security checks | `core/shield.py` (used by the hub and the companion, standard library only), `modules/soteria/` | a new check needs `why`, and either `fix` with `undo` or `how`; `tests/test_soteria.py` applies and undoes every Windows change on a pretended Windows |
| Travel and house requests | `modules/charon/route.py`, `modules/aeolus/route.py` | "at sunset turn on the porch light"; each must leave every other module's phrases alone, which `tests/test_charon.py` and `tests/test_aeolus.py` check |
| Fast intents | `_FAST_INTENTS` in `core/nlu.py` | The time, the date, a greeting |
| Writing requests | `known_route`, `metis_`/`orpheus_` only | "check this for units: the shaft rotates...", which would otherwise look like engineering |
| Engineering and browsing | `modules/hephaestus/mech/route.py`, `modules/prometheus/nav/route.py` | Calculations, CAD files, tabs |
| Opening an address | `modules/prometheus/web.py` | `web.load` checks every address and redirect; never fetch what a page or person names with `requests` directly |
| Slots | `core/slot_extract.py` | Commands with details: notes, expenses (amounts in words too), events, habits |
| Known routes | `core/known_routes.py` | A request with a fixed shape that the model kept misreading |
| Cache, then aliases | `core/nlu_cache.py`, `config/intent_aliases.yaml` | A repeated question; a fixed phrase with no details |
| The model | `config/nlu_prompt.txt` | Everything else |

- **A known route matches the whole request.** Anchor both ends, so a sentence
  that merely contains the words still reaches the model. Add the logged phrase
  to `test_logged_misroutes` and a near miss to
  `test_ordinary_requests_still_reach_the_model` (`tests/test_logged_faults.py`).
- **Trust the user's words over the model's entities.** The local model invents
  dates, units and placeholders. Read amounts, dates and names from
  `raw_query` first, as `_parse_workout_text`, `_spoken_water` and
  `_resolve_due_date` do, and ask when a detail is missing instead of saving a
  default.
- **When the model doesn't answer, say so.** An action request gets "I haven't
  done that" (`asks_for_action`); it must never fall through to chat, which has
  no way to act and once described a search it hadn't made.

---

## Architecture invariants

These are deliberate and load-bearing. Changing any of them is a
conscious decision, not a refactor.

- **Single process by default.** No Docker, no microservices. Modules are Python
  objects in one process, wired in `main.HestiaBuilder`. `--role supervisor`
  can split it into core, voice and jobs (`core/process_split.py`); a module
  must not depend on which one it runs in.
- **SQLite + ChromaDB.** Structured data in SQLite, vectors in Chroma. No
  third store that Hestia needs: Pluto can use Postgres, Redis and Qdrant for
  market data, and carries on without them.
- **Shared connections are `SafeConnection`s.** Chat, the heartbeat, the web UI
  and Telegram use the same stores from different threads. Open every
  connection that has `check_same_thread=False` with
  `factory=SafeConnection` (`core/safe_sqlite.py`). Without it, two threads
  running the same SELECT can get each other's rows. A test fails on a bare one.
  Take the store's own `_lock` first and the connection's lock second.
- **Days are local days.** Timestamps are stored in UTC, but "today" means the
  user's date (`chronos.timezone`). Ask `ArtemisTracker.today()` for habits
  and pass a time zone elsewhere; `datetime.now(timezone.utc).date()` is
  yesterday until 5:30 AM in India.
- **No module calls another module.** Cross-module work goes through
  Hecate's routing decision (`secondary` + `synthesize`), events, the Query
  Port or a plan (see "Module boundaries" below). A module importing another
  module's engine is a bug.
- **Hecate is the only component that routes.** `HecateEngine.decide()`
  is called once per query, by the orchestrator. Nothing else decides
  where a query goes.
- **Modules never raise to the caller.** Every `handle()` returns a
  response dict; failures become `_err`/`_miss`-style responses, not
  stack traces. `main.process_text` is the last line of defence and never
  raises either.
- **Construction and wiring are separate.** `HestiaBuilder` builds
  subsystems; `Hestia.__init__` decides dependency order and connects
  them. New subsystems get a `build_*` factory, so they stay
  independently testable.
## Module boundaries: one owner for everything

Every module is the only authority inside its domain and has none outside it.
`tests/test_boundaries.py` enforces this; it is not a guideline.

- **Manifests.** Each module has a `manifest.yaml` next to its engine (core's is
  in `modules/hestia/`): its domain, the nouns it owns, the noun each of its
  tables holds, the queries it offers, its scheduled jobs and health checks.
  `intents`, `publishes`, `subscribes` and `autonomy_defaults` are generated:
  run `python scripts/build_manifests.py` after changing intents, events or
  tables. `config/ownership.yaml` (noun, intent, table and event to owner) is
  generated too; never edit it by hand.
- **Events announce facts.** Publish with `self.events.publish("expense_logged",
  {...})`. An event with a contract in `contracts/events/<type>.json` may only be
  published by its owner and only with a valid payload; anything else is refused
  and shows up in the event ledger. Payloads carry references and a few fields,
  never whole records. Handlers must be idempotent: a redelivered envelope is
  dropped, but don't rely on that alone. `alert.raised` is the one type every
  module may publish.
- **Reads go through the Query Port.** To offer data, add `QUERIES = {"name":
  "method"}` to the module (`build_manifests.py` lists it under `queries_exposed`,
  using the method's docstring). Inside a module, ask with
  `self.queries.ask(module, name, params, default=None)`; it never raises, and
  returns *default* when the owner is missing or refuses.
- **Doing things in other modules takes a plan.** `self.actions.request(intent,
  entities, label=...)` runs a one-step plan under the autonomy policy and
  returns the owner's response, `{"proposed": id, ...}` when it waits for the
  user, or None when it failed or was refused. `self.actions.propose(title,
  steps)` always saves a proposal, which never runs until the user approves it
  ("what plans are waiting", "approve plan <id>"). Plans preview, pause, resume
  after a restart, and undo as one action.
- **Holding another module is not allowed.** Don't keep another engine on
  `self` (an `attach_*` method may stay, as a documented no-op, for older
  wiring). Old tables a new owner migrated from are listed under
  `legacy_tables` in the old owner's manifest; read-only analysis of nouns other
  modules own (the Oracle) is declared under `reads_nouns`.
- **Hestia decides what is said.** Modules publish `alert.raised` (or a typed
  event such as `risk.raised` or `goal.at_risk`) instead of speaking; the
  attention engine (`core/attention.py`) ranks and delivers. User rules
  (`core/event_rules.py`) react to contracted event types.
- **Autonomy has hard ceilings.** `core/autonomy.py` sets each intent's level
  from its risk class. Deleting, sending, external calls and anything that moves
  money never go above "confirm", whatever the user's settings say.
- **Tracing.** Every dispatch runs inside `core.trace.request()`, so events,
  plan steps and queries carry one `correlation_id`; an event published while
  handling another carries that event as `causation_id`.

### The boundary checks

`core/boundaries.py` runs eight checks: cross-module imports and held modules,
intent ownership, near-duplicate intents across modules, writes to another
module's tables, event contracts, table nouns, intents acting on another
module's noun, and aliases. `config/boundary_baseline.yaml` is empty: every
check passes, and any new violation fails the build. To rename an intent, add
`old: new` to `config/intent_renames.yaml` (the old name keeps working) and bump
the registry's MAJOR version.

---

## Observability

All of it lives in `core/observability.py`.

- **Request IDs.** Every query gets one, stamped onto every log record via
  a `contextvars` ContextVar and `RequestIdFilter`. To trace one query end
  to end: `grep 'req=a1b2c3d4' <logfile>`.
- **Routing log.** `logs/routing.jsonl`, one JSON object per
  classification: query, intent, confidence, module, Hecate's reason,
  latency, and whether the intent came from the LLM, the cache, or an
  alias. JSONL because it exists to be analysed by a script.
- **Feedback log.** `logs/feedback.jsonl`. Written by the
  `report_mistake` intent ("that was wrong"). Treat these as labelled
  data points for the eval set, not as a complaints file.
- **Diagnostic intents.** `modules_status` ("are your modules up?"),
  `explain_routing` ("why did that go to Pluto?"), `report_mistake`. All
  three read from the injected `Diagnostics` object and touch no module
  state, so they still work when the module being asked about is the
  broken one.

If you add a subsystem worth monitoring, give it a `ready()` or
`available()` method. `Diagnostics.module_status()` probes whichever one
it finds and normalises the result; a module with neither is reported as
`unknown` rather than being assumed healthy.

---

## Configuration

- `config/laptop_config.yaml` is validated at startup by
  `core/config_validation.py`, which fails fast with every problem listed
  at once and names the offending key path.
- `python main.py --check-config` validates and exits without booting
  anything. Use it in CI and after hand-editing the YAML.
- Adding a config key: add it to `_SCHEMA` in `core/config_validation.py`
  (required only if Hestia genuinely can't start without it), to
  `config/laptop_config.example.yaml` with an explanatory comment, and to
  `_KNOWN_TOP_LEVEL` if it's a new top-level section — otherwise it's
  reported as a probable typo.
- **Secrets never go in the YAML.** `yaml.safe_load` doesn't interpolate
  `${VAR}`, so a placeholder would never resolve anyway. Read them from
  the environment (`TELEGRAM_BOT_TOKEN`, `HESTIA_SYNC_API_KEY`) and
  document the variable in the example config.
- **A new environment variable goes in `.env.example` too** (placeholder
  only; `.env` itself is gitignored), and, if it is a credential with a
  lifetime, in `SECRETS` in `scripts/rotate_secrets.py` so `status` can warn
  about its age. A test checks the two files agree.
- **Secret scan.** `python audit_secrets.py --fail-on high` is the gate that
  pre-commit runs (`pip install pre-commit && pre-commit install`); use the
  same command in CI. Mark a line that is public by design with
  `# audit: ignore`; accept reviewed false positives with `--write-baseline`.
- **Encryption at rest** (`security.encrypt_at_rest`, `core/crypto_store.py`)
  covers only the columns listed in `PROTECTED_FIELDS`. To protect a new free
  text column, encrypt it in the DB class's write method with
  `crypto_store.encrypt_text`, make sure the connection uses
  `crypto_store.DecryptingRow`, never filter or sort on that column in SQL, and
  add it to `PROTECTED_FIELDS` so `rotate_secrets.py reencrypt` converts it.
- **Voice-only identity** (`speaker_id`, `core/speaker_id.py`) gates the voice
  loop only, and always fails toward "guest". Do not use it to protect
  anything that typing would not also protect.

---

## Testing

Run everything: `python run_tests.py` (or `python -m pytest tests/`).
`run_tests.py` just guarantees the repo root is on `sys.path` so
`import modules.x` resolves regardless of the directory you're in.

- **`tests/conftest.py` fakes imports, not behaviour.** It stubs packages
  that are hardware-bound (`sounddevice`, `vosk`, `webrtcvad`,
  `faster_whisper`, `pyttsx3`), network-bound at import time, or heavy and
  optional (`modules.pluto`'s backend chain). Nothing in there asserts
  anything; per-test customisation belongs in the test file.
- **If you stub a package, stub the leaf dependency, and keep packages as
  packages.** `test_main.py` used to stub `modules.pluto` as a plain
  module with no `__path__`. After it ran, every
  `modules.pluto.<submodule>` import in the same session failed with
  "'modules.pluto' is not a package", so `test_pluto.py` errored at
  collection depending purely on file ordering. The `conftest.py` stub is
  now conditional (only installs if the real import fails) and sets a real
  `__path__`.
- **Routes belong to a router, not to an app instance.** Every route in
  `api.py` used to be declared with `@app.get(...)` against the
  module-level `app`, while `main.start_sync_api()` serves its own
  instance from `create_app(api_key=...)`. Decorators only attach to the
  object they name, so the app actually being served had no `/health` and
  no `/sync/*` at all — 404s with nothing in the logs, and code that read
  as though the routes existed. Declare routes on `router`;
  `create_app()` includes it. `tests/test_api_health.py` guards this.
- **Test the contract, not the implementation.** For a module, that means
  `can_handle()` agrees with the registry, `handle()` returns the standard
  dict on *every* path including failures, and nothing raises.

---

`tests/test_fault_injection.py` breaks things on purpose: a full disk, locked and damaged files, no network, dead programs. Add a case when you add
something that writes files, waits for others or runs in the background.

## Resilience and extensibility patterns

Added alongside observability; same rationale — make failure visible and
recoverable instead of silent.

- **Circuit breakers** (`core/circuit_breaker.py`). Every module dispatch
  goes through a per-module breaker: three consecutive failures opens it
  for 60s, during which queries to that module get an immediate, honest
  "taking a short break" response instead of a slow failing call. A
  `NotImplementedError` (a module deliberately not supporting a call
  shape) never counts toward the breaker — only real, unexpected failures
  do. Check `orch.circuit_breaker_status` or ask "module status" to see
  current state.
- **Confidence-weighted clarification.** Hecate's Tier 1 dispatches any
  *registered* intent unconditionally — that's what guarantees every
  module's intents are reachable (see the drift-bug story above). Tier 0.5
  runs first and catches the case that guarantee doesn't cover: a
  registered intent the NLU itself wasn't confident about. Below 0.45
  confidence, she asks you to rephrase instead of guessing. Don't lower
  this threshold to "fix" a module that keeps getting misrouted — that's
  an NLU accuracy problem; fix it with `config/intent_aliases.yaml` or a
  better few-shot example instead.
- **Drop-in skills** (`core/module_loader.py`, `skills/`). For something
  small enough not to justify editing `main.py` — a single-file
  `BaseModule` with at most `ollama_cfg`/`memory` as dependencies — drop a
  file in `skills/` defining a top-level `Skill` class. It's discovered
  and registered automatically on the next restart. This is NOT where the
  built-in modules live or where a new *full* module should go; it's
  for the smaller tier below that. A skill whose `name` collides with an
  existing module is skipped with a warning, not silently allowed to
  shadow it.
- **Session TTL.** `OrchestratorContext` tracks wall-clock time between
  turns; a 30-minute gap (`hecate.session_ttl_seconds`) clears
  conversational context (`recent_intents`, `entities`, `time_context`,
  `memory_context`) so returning after a long break starts clean instead
  of carrying stale entities from an unrelated earlier topic.
  `active_modules` is registration state, not conversation state, and is
  never touched by this.
- **Multi-intent splitting** (`core/query_splitter.py`). Splitting a
  compound query on string shape alone is unreliable — "mac and cheese"
  looks exactly like "log my workout and check the weather" at that
  level. So the splitter only proposes *candidates*; the real decision
  (commit to the split, or treat it as one query) is made by actually
  classifying both halves and requiring two different, concrete,
  registered intents. Some requests are never split: comparisons ("compare 6061 and
  7075") and "check this for units, acronyms and references: ..."
  (`_ONE_REQUEST_RE`), and several laptop changes at once, which Tethys treats as one plan with one yes. If you're debugging why a compound query didn't
  split, check the two halves individually with `--dry-run` first — if
  either one alone doesn't resolve to a clean intent, that's why.
- **Hot reload** (`core/hot_reload.py`). `config/nlu_prompt.txt` reloads
  live — no restart needed to tune a few-shot example. `laptop_config.yaml`
  changes are detected and validated live but NOT hot-applied (see the
  module's docstring for why most keys can't be); you still restart to
  actually pick up a config change, but you find out immediately whether
  the edit was even valid.

---

## NLU, entities, and multi-language

- **Golden-dataset eval.** `hestia_test_prompts.md` isn't just documentation
  — `scripts/eval_intents.py` parses it as a real dataset. If you add a new
  test prompt there with an explicit expected answer, follow the existing
  format: a module-level bullet under a `**ModuleName (...)**` header in
  Section 1, or an intent-level `- "prompt" → \`intent_name\`` (optionally
  `must be \`X\`, never \`Y\`\`) in Section 2. Write the intent name
  unprefixed (`rewrite_style`, not `orpheus_rewrite_style`) — the eval
  script resolves that automatically against the registry, and fails
  loudly (`tests/test_eval_parser.py`) if resolution is ever ambiguous.
  Run `python scripts/eval_intents.py --dataset-only` after editing to
  confirm the parser still picks it up before assuming it's wired in.
- **Entity confidence is a signal, not a decision.**
  `core/entity_confidence.py` scores individual extracted values; it
  never decides what to do about a low score. If you want a module to act
  on it (re-prompt, downgrade to a clarifying question), read
  `entity_confidence` from the NLU result yourself and use the existing
  slot-filling mechanism — don't build a second confidence-driven
  reprompt path.
- **Slot-filling only where the entity shape is verified.** Extending
  `_clarify(slot=, entities=)` to a new intent means checking that
  intent's real handler for the exact entity key it reads — same
  discipline as `core/intent_chains.py`'s `CHAINABLE_TARGETS` comment.
  Guessing the key name means the orchestrator faithfully re-dispatches
  with a value the handler never looks at, and the conversation silently
  goes nowhere.
- **Intent chaining is regex-detected, not semantic.**
  `core/intent_chains.py` only fires on an anaphoric reference anchored at
  the START of the second segment ("add it", "save that"). If you add a
  new chainable target, verify its entity shape the same way `take_note`
  was verified (read the real handler), and keep the detection
  conservative — a false negative just means no chaining happens (the
  segment dispatches with whatever the NLU itself extracted, same as
  before this feature existed); a false positive means good content gets
  overwritten with the wrong thing.
- **Hindi/Hinglish phrases go in the existing intent's alias block, not a
  new top-level YAML key.** `config/intent_aliases.yaml` is a flat mapping
  of intent name -> phrase list; a repeated top-level key silently
  overwrites the earlier one when the YAML loads. If `apollo_track_sleep:` already has
  English phrases, add the Hinglish ones as more list items under that
  SAME key, not a second `apollo_track_sleep:` block further down the
  file. `tests/test_intent_aliases.py`'s shipped-file tests would have
  caught this except duplicate-key detection has to run on the raw text,
  not the parsed dict — the dict has already silently lost the duplicate
  by the time a test could see it. If you're ever unsure, grep the file
  for the intent name first.
- **Script detection ≠ language identification.**
  `core/language_detect.py` reliably tells you what Unicode script a
  query is written in; it deliberately does NOT try to guess whether Roman
  script text is English or Hinglish — that's unsolvable from characters
  alone. Don't build logic that assumes `detect_script() == "latin"` means
  "definitely English."

---

## Cross-module reasoning (conference, what-if, audit trail)

Some answers span modules. They are built in the orchestrator layer, not in a module, so the rule that
**no module calls another** still holds.

- **Hecate decides, the orchestrator convenes.** Hecate marks a decision `conference=[...]`; it never calls a
  module. `HestiaOrchestrator.call_module()` is the one sanctioned way for a cross-module layer to read a module,
  and it goes through the module's circuit breaker.
- **Every conference lens must be a pure read.** `core/conference.py`'s `LENSES` names one intent per module. If you
  add one, it must not write, schedule or call an LLM inside the module. (`decision_support` is not a lens for
  that reason.) `tests/test_decision_engine.py` checks each lens still exists in its module.
- **Show the working.** `core/whatif.py` reports arithmetic on logged data and says "I can't project that" for
  anything it can't compute. Do not add guesses or random draws; Ares's `simulate_outcomes` is the place for those.
- **Add a trace line when you add a Hecate check.** `_decide` appends one string to `trace` per thing examined,
  whether or not it decided. That list is what `audit_routing` shows the user.
- Both layers have kill switches (`conference.enabled`, `whatif.enabled`) and leave core's own honest reply in
  place if anything fails.

---

## Mnemosyne (memory & knowledge)

- **Decay flags, never deletes.** `run_decay_check` marks a fact `stale`
  after months of no access; nothing ever auto-deletes a fact. If you add
  a new decay-adjacent feature, keep that boundary — deletion stays an
  explicit `forget()`/`forget_matching()` call the user asked for.
- **Contradiction detection vs. deduplication are mirror images, on
  purpose.** Contradiction detection compares KEYS (fuzzy string match,
  different value = possible conflict). Deduplication compares VALUES
  (embedding similarity, different key = possible duplicate). Don't merge
  these into one "similarity check" — they catch different mistakes
  ("you're describing the same slot differently" vs. "you already told me
  this under a different label") and conflating them raises the false-
  positive rate of both.
- **Dedup only applies to genuinely new keys.** `learn()` checks for a
  duplicate value ONLY when the key doesn't already exist. An update to
  an existing key is always a legitimate upsert. Getting this boundary
  wrong is exactly the embedding-drift failure
  `test_mnemosyne_embedding_drift.py` exists to catch — read that file
  before touching `learn()`'s dedup branch.
- **Every `vector_store.add()` call must go through `upsert`, never a
  plain insert.** Chroma's `upsert` replaces an existing doc_id's
  embedding; an insert-only path can leave a stale vector next to a new
  one, or silently duplicate. `MnemosyneVectorStore.add()` already does
  this correctly — if you add a second write path to the vector store,
  make it upsert too.
- **Schema changes need a migration, not just a new `CREATE TABLE`
  column.** `CREATE TABLE IF NOT EXISTS` is a no-op against an existing
  table — see `modules/mnemosyne/schema.py`'s `_migrate_facts_columns`
  for the idempotent `ALTER TABLE ... ADD COLUMN` pattern (catch
  "duplicate column", don't try to detect it in advance) and backfill any
  column whose value should default to another existing column's value
  rather than NULL.
- **The quiz engine (`modules/mnemosyne/quiz_engine.py`, `quiz_store.py`)
  is intentionally its own schema**, not bolted onto Mnemosyne's facts
  table — multiple-choice questions and per-subject scoring are a
  different shape from key/value facts. `start_quiz`, `answer_quiz` and
  `quiz_performance` use it. The names under `core/` are kept only so older
  imports keep working.
- **Notes live in the interaction log.** A note is a logged turn whose intent
  is `take_note`; `modules/mnemosyne/notes.py` reads and deletes them.
  Deleting goes by row id after a yes, and a request that names no note
  must ask which one, never offer to delete them all.

---

## Athena (research & documents)

- **Change detection is mtime+size, not a content hash, deliberately.** A
  full hash would mean reading every file's entire content on every
  ingestion run just to check whether it changed. If you need stronger
  guarantees (e.g. a file edited with its mtime deliberately preserved),
  that's a known, accepted trade-off — don't silently "fix" it to a full
  hash without discussing the performance cost first.
- **`_chunk_id` and `_chunk_id_from_metadata` must always agree.** The
  first builds a chunk's id at ingestion time (from `file_info` + a fresh
  chunk dict); the second reconstructs the SAME id later from a search
  result's stored metadata (for feedback marking, dedup, etc.). If you
  change what one of them reads, check the other still produces an
  identical string for the same chunk — `test_athena_feedback.py`'s
  `test_chunk_id_from_metadata_matches_ingestion_format` guards this, but
  only for the fields it currently knows to check.
- **Per-document-type config lives in `AthenaConfig.chunk_config_by_type`,
  resolved once, in `MergedLocalRAG._resolve_chunk_config`.** Don't add a
  second per-extension lookup elsewhere — extend that one dict and that
  one resolver.
- **Dataclasses in `local_rag.py`/`models.py`: check `@dataclass` vs.
  `@dataclass(frozen=True)` before mutating an instance in place.**
  `SearchResult` is frozen; a down-weighting or scoring adjustment builds
  a new instance via `dataclasses.replace(...)`, not `result.score = ...`.
- **Feedback demotes, never excludes.** `_apply_feedback_weighting` floors
  at 10% of the original score no matter how much negative feedback a
  chunk has. If you're tempted to let enough negative feedback zero a
  chunk out entirely, don't — a chunk irrelevant to one question can
  still be exactly right for a different one.
- **`SynthesisService` (literature review, research gaps, document
  comparison, translation) gathers content via `list_files`/
  `get_chunks_for_file`, never via `search()`.** Those two return a
  document's content in original order for REPRESENTATIVE coverage;
  `search()` returns a relevance-ranked subset for one query. Don't swap
  one for the other — a literature review built from search results
  would be biased toward whatever the search query happened to match.
- **Citations are file-based, not academic.** `CitationRegistry` only
  knows file_name/subject/page — no author, year, or journal, because
  Athena doesn't extract that from ingested PDFs. Never have a citation
  formatter fabricate a plausible-looking author or year; an empty field
  is honest, a guessed one isn't. If you add real bibliographic
  extraction later, that's a distinctly bigger feature, not an extension
  of this one.
- **New supported document type → add a `test_athena_file_type_coverage.py`
  fixture too.** That file's `test_every_declared_supported_extension_has_coverage_above`
  fails on purpose if `document_processor.py`'s `SUPPORTED_EXTENSIONS`
  grows without matching real-fixture coverage. Generate the fixture with
  the format's own writer library at test time (see the existing
  `.docx`/`.pptx`/`.epub` tests) rather than checking in a binary file.
- **`pytest.importorskip` isn't enough to detect a genuinely-missing
  library in this test suite specifically** — `tests/conftest.py`/
  `test_athena.py`'s stub setup also writes fake, import-succeeding
  modules (`fitz`, `chromadb`, `torch`, ...) for OTHER tests' sake. A
  test that needs the REAL library (not just something importable under
  that name) has to additionally check for a real attribute the stub
  doesn't have — see `test_pdf_extraction_with_a_real_generated_file`'s
  `hasattr(fitz, "Document")` check for the pattern.
- **The citation graph reads the ORIGINAL files, not the chunk index.**
  Ingestion runs `clean_text`, which deletes URLs (so every DOI link) and
  flattens line breaks, so a reference list cannot be recovered from chunks.
  `CitationGraphService` takes paths from `list_document_sources()` and parses
  with `modules/athena/bibliography.py`. Don't "simplify" it to read chunks.
- **A citation link needs evidence (DOI, arXiv id, or the document's own title
  in the entry).** Never link on author + year, and never turn an ambiguous
  match into a coin-flip. If you loosen `match_references`, bump
  `bibliography.PARSER_VERSION` so cached parses are redone.
- **A document's identity comes from text ABOVE its reference list.** A short
  paper's own references used to supply its arXiv id; `text_before_references`
  exists to stop that.
- **The graph service imports `pymupdf`, not `fitz`,** because
  `tests/test_athena.py` can put a stub `fitz` first on `sys.path`.

---

## Iris (vision & media)

- **Whole-library scans are a different tool from at-ingest checks, not a
  bigger version of them.** `DuplicateDetector.find_all_duplicate_groups`
  exists specifically because at-ingest duplicate checking has a real
  blind spot: two near-identical files ingested in the same concurrent
  batch never see each other in the DB. If you add another "check
  everything already ingested" feature, don't try to make the at-ingest
  path do double duty — write it as its own pass over `db.get_all_*`,
  same as this one.
- **Schema migrations for `files`: never put a new index in the same
  `executescript` as `CREATE TABLE IF NOT EXISTS`.** That statement is a
  no-op against a pre-existing table, so an index referencing a NEW
  column has to be created separately, after the `ALTER TABLE` migration
  loop that actually adds the column to old databases. A test against a fresh
  database won't catch this; test the migration against an old-schema
  database too.
- **Call `enable_heic()` before `Image.open`** (`core/image_formats.py`), or
  iPhone photos can't be read. It does nothing when `pillow-heif` is missing.
- **"Latest" means one photo.** `iris_analyse` and `iris_scan_text` work in
  batches; a request for the latest photo or screenshot goes to
  `_target_photo` instead.
- **Album clustering re-runs from scratch, never incrementally.**
  `organize_into_albums` calls `clear_all_events()` before reclustering —
  don't change this to "only cluster new photos" without thinking through
  that adding one photo can legitimately change which cluster several
  EXISTING photos best belong to.
- **Vision-LLM calls that compare multiple images send them together, in
  one call.** `_send_to_ollama` takes a single image or a list; passing
  two images together (see `describe_change`) lets the model make a
  direct comparison. Two separate single-image calls diffed afterward is
  a different, weaker feature — don't conflate them.
- **A guard warns; it does not silently proceed, and it does not silently
  block either.** `check_storage_quota` returns a warning dict instead of
  ingesting; the caller decides whether that's shown to the user or
  overridden with `force=True`. Don't make ingestion fail outright on a
  quota being exceeded — that turns a heads-up into an outage.

---

## Debugging a misroute

1. `python main.py --dry-run "the query that went wrong"` — runs real
   classification and real routing, executes no handler, writes nothing.
   It flags a registry/Hecate disagreement and a `can_handle()` rejection
   explicitly, because those are the two usual causes.
2. Ask her: "why did you route that there?" (`explain_routing`) — same
   information, mid-conversation, and it works in voice mode. "What did you
   check before answering that?" (`audit_routing`) gives the full ordered
   list, including the checks that didn't decide anything.
3. `python main.py --verbose` for Hecate's tier-by-tier debug trace.
4. Check `logs/routing.jsonl` for the pattern across many queries rather
   than one.
5. If the intent was right but the module was wrong, it's a Hecate tier
   ordering problem. If the intent itself was wrong, it's the NLU — and if
   the correct mapping is unambiguous, `config/intent_aliases.yaml` or
   `core/known_routes.py` is the cheap fix.
6. If Hestia asked you to rephrase instead of doing anything
   (`clarify_intent`), the NLU recognised something but wasn't confident —
   check `logs/routing.jsonl` for that query's actual confidence score.
7. If a module suddenly answers "taking a short break" for every query,
   its circuit breaker is open — check `orch.circuit_breaker_status` or
   ask "module status"; it'll self-heal after the cooldown, or check the
   module's own logs for what's actually failing.
