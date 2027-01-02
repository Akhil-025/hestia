# main.py

[Source](../../main.py) · [Index](README.md)

Hestia: personal AI assistant — entry point and wiring layer.

Responsibilities
----------------
- Load configuration.
- Initialise all subsystems in dependency order.
- Wire the event bus.
- Expose process_text() as the single query entry point.
- Provide voice and CLI run-loops.

Nothing in this file contains business logic; every decision is delegated
to the appropriate module.

## _configure_logging

```python
_configure_logging(verbosity: str='normal') -> logging.Logger
```

Configure logging once, at import time, and again if --verbose/--quiet
is passed.

`verbosity` is one of:
  "quiet"   WARNING on Hestia's own logger  — daily use; only problems
  "normal"  INFO                            — the previous behaviour
  "verbose" DEBUG everywhere, including the routing/dispatch traces
            Hecate and the orchestrator already emit at debug level

Every record also carries the in-flight request id via
RequestIdFilter, so one query's full trace across core/, modules/ and
api.py can be grepped with a single `grep req=<id>`. The filter is
attached to the root handler rather than to individual loggers so
module-level `logging.getLogger(__name__)` calls anywhere in the tree
pick it up without changes.

**Arguments**

- `verbosity` (`str`): How much is written to the log. Defaults to ``'normal'``.

**Returns**

- `logging.Logger`: What came out of it.

## _format_minutes

```python
_format_minutes(minutes: float) -> str
```

Spoken form of a duration: 30 -> "30 minutes", 90 -> "1 hour 30 minutes".

**Arguments**

- `minutes` (`float`): Duration in minutes.

**Returns**

- `str`: The formatted minutes.

## _ip_location_wanted

```python
_ip_location_wanted(config: dict) -> bool
```

Whether to guess the location from the internet address at startup (``mnemosyne.ip_location``).

**Arguments**

- `config` (`dict`): The settings.

**Returns**

- `bool`: True unless it was switched off.

## _web_options

```python
_web_options(config: dict) -> dict
```

The options of Prometheus. What an older configuration still has under ``hephaestus`` counts too.

**Arguments**

- `config` (`dict`): The whole configuration.

**Returns**

- `dict`: ``monitors``, ``scrapers``, ``forms``, ``navigator`` and so on.

## _moved_file

```python
_moved_file(wanted: str, new: str, old: str) -> str
```

Take a file of the time when Hephaestus did the web along to its new name, once.

**Arguments**

- `wanted` (`str`): The configured path.
- `new` (`str`): The path it has now.
- `old` (`str`): The path it had.

**Returns**

- `str`: The path to use.

## _Skipped

```python
class _Skipped(Exception)
```

Internal: a component this process role doesn't build.

## HestiaBuilder

```python
class HestiaBuilder
```

Constructs Hestia's subsystems from configuration.

Each ``build_*`` method is a factory that takes its dependencies as
explicit arguments (not a ``Hestia`` instance) and returns a fully
constructed object. That makes every subsystem independently
constructible and testable in isolation — e.g.
``HestiaBuilder(cfg).build_llm(manager)`` can be unit-tested, or a
single subsystem swapped for a mock, without booting the rest of the
app.

``Hestia.__init__`` is left owning only *wiring*: deciding the
dependency order, holding the resulting references, and connecting
already-built subsystems together (e.g. the event bus). Construction
(this class) and wiring/startup (``Hestia``) are deliberately kept
separate.

### HestiaBuilder.__init__

```python
__init__(config: dict[str, Any]) -> None
```

Initialise the ``HestiaBuilder``.

**Arguments**

- `config` (`dict[str, Any]`): Configuration mapping.

### HestiaBuilder.build_ollama_manager

```python
build_ollama_manager() -> OllamaManager
```

Prepare the connection to Ollama and start it if needed.

**Returns**

- `OllamaManager`: The connection to Ollama.

### HestiaBuilder.build_llm

```python
build_llm(ollama_manager: OllamaManager) -> HestiaLLM
```

Prepare the language model.

**Arguments**

- `ollama_manager` (`OllamaManager`): Starts Ollama when it isn't running.

**Returns**

- `HestiaLLM`: The language model.

### HestiaBuilder._classifier_kwargs

```python
_classifier_kwargs(cfg: dict, mode: str) -> dict
```

``ClassifierService`` keyword arguments from the ``classifier:`` config
block. Thresholds left out of the config stay ``None`` so the
loaded model's own (calibrated) ones apply. An unknown backend falls back
to tfidf; the transformer backend reads a model DIRECTORY, so a leftover
``.npz`` path from the tfidf setup is replaced by the default one.

**Arguments**

- `cfg` (`dict`): Configuration mapping.
- `mode` (`str`): Mode to run in.

**Returns**

- `dict`: A dictionary with ``model_path``, ``mode``, ``backend``, ``min_prob``,
  ``min_margin``, ``examples_fn``, ``embedding_model`` and ``device``.

### HestiaBuilder.build_classifier

```python
build_classifier() -> Optional[ClassifierService]
```

The trained intent classifier, or None when off.

``assist`` by default: it is consulted only where Hestia would otherwise give up (Ollama unreachable or
failing, or no routing tier matched), and never for an intent that deletes data or acts outside Hestia
(see core/intent_classifier.RISKY_FOR_GUESSING). Measured with Ollama unreachable: typo and paraphrase
requests routed correctly went from 21% to 77%, with 1.3% routed wrongly. Set ``classifier.mode: off`` to
turn it off, ``primary`` to consult it earlier. Training runs on a background thread the first time, so
startup is never delayed.

**Returns**

- `Optional[ClassifierService]`: The trained intent classifier, or None when off.

### HestiaBuilder.build_shadow

```python
build_shadow() -> Optional[ShadowRecorder]
```

Shadow-mode recorder, or None when no rules are enabled.

**Returns**

- `Optional[ShadowRecorder]`: The ``ShadowRecorder``.

### HestiaBuilder.build_nlu

```python
build_nlu() -> HestiaNLU
```

NLU classification and general reasoning are different workloads sharing one model/one Ollama
instance today: classification is a small schema-constrained JSON call that runs on EVERY query
(see core/nlu.py), often with up to 3 retries, while reasoning (chat, RAG synthesis, Pluto's
multi-step ReAct loop) is much heavier generation — see core/ollama_client.py's new latency
logging for how to tell which one is actually the bottleneck before deciding this is worth
acting on. HestiaNLU already accepts an independent model/host/port (see its `providers`
handling); this was never wired up to config, so NLU was silently forced onto whatever
`ollama.model` was. `nlu.model` (and optionally `nlu.host`/`nlu.port`, for pointing NLU at an
entirely separate Ollama instance) let classification run on a smaller/faster model
independently of reasoning. All three are optional and fall back to the `ollama:` block, so
existing configs behave exactly as before until set.

**Returns**

- `HestiaNLU`: The ``HestiaNLU``.

### HestiaBuilder.build_mnemosyne

```python
build_mnemosyne(llm: HestiaLLM) -> MnemosyneEngine
```

Mnemosyne is the single mandatory memory store.

Every other module that needs memory receives a reference to this
instance; no other memory object is created.

**Arguments**

- `llm` (`HestiaLLM`): Language-model client.

**Returns**

- `MnemosyneEngine`: Mnemosyne is the single mandatory memory store.

### HestiaBuilder.build_optional_modules

```python
build_optional_modules(llm: HestiaLLM) -> dict[str, Any]
```

Build feature-flagged modules (Athena, Iris, Google, browser).

Each is ``None`` in the returned dict when disabled or when its own
initialisation fails, so callers can guard with ``if modules["x"]``.

**Arguments**

- `llm` (`HestiaLLM`): Language-model client.

**Returns**

- `dict[str, Any]`: A dictionary with ``athena``, ``iris``, ``google_agent``,
  ``browser_agent``, ``monitor_browser`` and ``llm``.

### HestiaBuilder._configure_error_alerts

```python
_configure_error_alerts() -> None
```

Speak (and, with Telegram on, send) one alert when a module keeps failing, instead of only
logging it. Config ``metrics.alerts``: enabled (default true), threshold (3 failures), window_minutes (10),
cooldown_minutes (60).

### HestiaBuilder._configure_undo

```python
_configure_undo() -> None
```

The undo window for destructive actions (config ``undo``: enabled, window_minutes 30,
max_entries 20).

### HestiaBuilder.build_orchestrator

```python
build_orchestrator(mnemosyne: MnemosyneEngine, optional_modules: dict[str, Any], diagnostics: Any=None) -> tuple[HestiaOrchestrator, ApolloEngine]
```

Build the orchestrator and register every module in priority order.

Mandatory modules are registered unconditionally; optional ones are
skipped when their subsystem is ``None``. Returns the orchestrator
together with the ``ApolloEngine`` instance, since ``Hestia`` keeps
a direct reference to Apollo for the web UI's mood endpoint.

**Arguments**

- `mnemosyne` (`MnemosyneEngine`): The Mnemosyne memory engine.
- `optional_modules` (`dict[str, Any]`): The modules that aren't needed for the start.
- `diagnostics` (`Any`): Keeps the figures for the status page. Optional.

**Returns**

- `tuple[HestiaOrchestrator, ApolloEngine]`: In this order: ``orchestrator``, ``apollo``,
  ``pluto``, ``artemis`` and ``chronos``.

### HestiaBuilder.build_io

```python
build_io(only: Optional[frozenset]=None) -> tuple[Optional[HestiaSTT], 'HestiaTTS | NullTTS', Optional[WakeWordDetector], Optional[BargeInListener]]
```

Build the voice I/O components, degrading instead of crashing.

Each component is constructed independently: a missing
Vosk model, a Whisper load failure or an absent audio stack costs you
*that* feature, not the whole assistant. A component that fails comes
back as ``None`` (``NullTTS`` for speech) and the reason is recorded in
``self.io_errors`` so the voice loop can fall back to typed input and
say why. Hestia itself still starts, text/web/Telegram keep working.

**Arguments**

- `only` (`Optional[frozenset]`): The parts to start; all when left out.

**Returns**

- In this order: ``stt``, ``tts``, ``wake_detector`` and ``barge_in``.

### HestiaBuilder.build_heartbeat

```python
build_heartbeat(mnemosyne: MnemosyneEngine, diagnostics: Any=None, apollo: Any=None, artemis: Any=None, prometheus: Any=None, pluto: Any=None, classifier: Any=None, hermes: Any=None) -> HestiaHeartbeat
```

Diagnostics powers the nightly low-confidence review; optional, so a heartbeat built without one
just never runs that job, same as every other diagnostics-gated feature.

**Arguments**

- `mnemosyne` (`MnemosyneEngine`): The Mnemosyne memory engine.
- `diagnostics` (`Any`): Keeps the figures for the status page. Optional.
- `apollo` (`Any`): The Apollo health engine. Optional.
- `artemis` (`Any`): The Artemis habit engine. Optional.
- `prometheus` (`Any`): The Prometheus web engine. Optional.
- `pluto` (`Any`): The Pluto finance engine. Optional.
- `classifier` (`Any`): The fast classifier. Optional.
- `hermes` (`Any`): The Hermes email and calendar engine. Optional.

**Returns**

- `HestiaHeartbeat`: Diagnostics powers the nightly low-confidence review; optional, so a
  heartbeat built without one just never runs that job, same as every other
  diagnostics-gated feature.

### HestiaBuilder.build_web_ui

```python
build_web_ui(mnemosyne: MnemosyneEngine, process_fn, apollo: Optional[ApolloEngine], pluto: Optional[Any]=None, artemis: Optional[Any]=None, chronos: Optional[Any]=None, athena: Optional[Any]=None, skill_loader: Optional[Any]=None, stt: Optional[HestiaSTT]=None, tts: Optional[HestiaTTS]=None, voice_state: Optional[Any]=None, iris: Optional[Any]=None, process_traced_fn=None, config_path: Optional[Path]=None, stream_fn=None, devices: Optional[Any]=None) -> Optional[Any]
```

Build the web app and start it.

**Arguments**

- `mnemosyne` (`MnemosyneEngine`): The Mnemosyne memory engine.
- `process_fn`: Answers a request.
- `apollo` (`Optional[ApolloEngine]`): The Apollo health engine.
- `pluto` (`Optional[Any]`): The Pluto finance engine. Optional.
- `artemis` (`Optional[Any]`): The Artemis habit engine. Optional.
- `chronos` (`Optional[Any]`): The Chronos time engine. Optional.
- `athena` (`Optional[Any]`): The Athena research engine. Optional.
- `skill_loader` (`Optional[Any]`): Loads added modules. Optional.
- `stt` (`Optional[HestiaSTT]`): Turns speech into text. Optional.
- `tts` (`Optional[HestiaTTS]`): Turns text into speech. Optional.
- `voice_state` (`Optional[Any]`): Shows whether Hestia listens or speaks. Optional.
- `iris` (`Optional[Any]`): The Iris vision engine. Optional.
- `process_traced_fn`: Answers a request and says how it was understood. Optional.
- `config_path` (`Optional[Path]`): The settings file. Optional.
- `stream_fn`: Gives an answer piece by piece while it is written. Optional.
- `devices` (`Optional[Any]`): The device hub. Optional.

**Returns**

- `Optional[Any]`: The web app, already running. None if ``Exception`` is caught.

### HestiaBuilder.build_telegram_bot

```python
build_telegram_bot(process_fn, stt: Optional[HestiaSTT], memory: Optional[Any]=None, *, classify_fn=None, pending_fn=None, snooze_fn=None, ingest_photo_fn=None, ingest_document_fn=None, should_push_fn=None, tts=None, stream_fn=None, identify_photo_fn=None) -> Optional[Any]
```

Start the Telegram bot in-process, using the already-initialised
Hestia stack.

Previously this was only reachable via ``python -m core.telegram_bot``,
but that module has no ``__main__`` entry point — running it standalone
does nothing (imports the class, then exits). Wiring it here, the same
way web UI and the sync API are wired, is what actually starts it, and
gives it access to a fully-initialised ``process_fn`` (STT, memory,
orchestrator, etc.) instead of requiring a second, separate init path.

Note: the bot token is read directly from the ``TELEGRAM_BOT_TOKEN``
environment variable, same as Dionysus reads its API keys —
``config/laptop_config.yaml`` deliberately has no ``token:`` key.
(An earlier version of that file wrote one as
``${TELEGRAM_BOT_TOKEN}``, but ``_load_config`` uses plain
``yaml.safe_load`` with no env-var interpolation, so that
placeholder was never actually resolved — it just looked like it
worked. Removed rather than "fixed" via interpolation, since
secrets belong in the environment regardless.)

The keyword hooks are what turn the bot from a text relay into the
full Telegram front-end; each is optional and the
bot degrades to its plain behaviour without it. Config under
``telegram:`` (all optional, see laptop_config.example.yaml):
``roles`` / ``role_policies`` (per-chat intent scoping),
``push_notifications`` (mirror reminders and other proactive
announcements to the owner chats, with Snooze/Done buttons) and
``snooze_minutes``.

**Arguments**

- `process_fn`: Answers a request.
- `stt` (`Optional[HestiaSTT]`): Turns speech into text.
- `memory` (`Optional[Any]`): Memory engine to use. Optional.
- `classify_fn`: Names the intent of a request. Optional.
- `pending_fn`: Says whether something waits for your yes. Optional.
- `snooze_fn`: Puts the last reminder off. Optional.
- `ingest_photo_fn`: Takes in a photo. Optional.
- `ingest_document_fn`: Takes in a document. Optional.
- `should_push_fn`: Says whether a message may be sent now. Optional.
- `tts`: Turns text into speech. Optional.
- `stream_fn`: Gives an answer piece by piece while it is written. Optional.
- `identify_photo_fn`: Says what is on a photo. Optional.

**Returns**

- `Optional[Any]`: The bot, already running. None when there is nothing to give.

### HestiaBuilder.start_sync_api

```python
start_sync_api(mnemosyne: MnemosyneEngine, diagnostics: Any=None, nlu: Any=None) -> None
```

Start the interface for syncing with other devices, if it is switched on.

**Arguments**

- `mnemosyne` (`MnemosyneEngine`): The Mnemosyne memory engine.
- `diagnostics` (`Any`): Keeps the figures for the status page. Optional.
- `nlu` (`Any`): The part that understands requests. Optional.

## Hestia

```python
class Hestia
```

Top-level wiring class.

Delegates all subsystem construction to ``HestiaBuilder`` and owns only
the dependency order, the resulting references, and connecting
already-built subsystems together (the event bus). Exposes
``process_text`` as the single synchronous query entry point.

### Hestia.voice_state

```python
voice_state() -> VoiceState
```

Shared listening-state + do-not-disturb holder (see
core/voice_state.py). Created on first use so the object also exists
on instances built without running __init__.

**Returns**

- `VoiceState`: Shared listening-state + do-not-disturb holder (see core/voice_state.py).

### Hestia.__init__

```python
__init__(config_path: str | Path=_DEFAULT_CONFIG, headed: bool=False, role: str='all', headless: bool=False) -> None
```

Initialise the ``Hestia``.

**Arguments**

- `config_path` (`str | Path`): The settings file. Defaults to ``_DEFAULT_CONFIG``.
- `headed` (`bool`): Whether browser windows are shown. Defaults to ``False``.
- `role` (`str`): Which part of Hestia this program is. Defaults to ``'all'``.
- `headless` (`bool`): Leave out the wake word and everything that keeps the microphone open. Defaults to ``False``.

### Hestia._build_self_improvement

```python
_build_self_improvement()
```

Learning from corrections (core/self_improve.py) and the daily self-check (core/self_check.py).

Nothing here is required: a failure is logged and Hestia runs exactly as before.

**Returns**

- Learning from corrections (core/self_improve.py) and the daily self-check
  (core/self_check.py). None if ``Exception`` is caught or ``cfg.get('enabled', True)
  is False``.

### Hestia._attach_platform

```python
_attach_platform() -> None
```

Connect Hestia's own platform pieces: alert ranking, "when X, do Y" rules, and the intents that
let you approve plans and set how much Hestia does without asking.

* The attention engine (core/attention.py) hears every ``alert.raised``, ``risk.raised``,
  ``email.reply_overdue``, ``goal.at_risk`` and ``insight.created`` event, and decides between
  speaking now, the inbox and the morning brief (``attention:`` in the config).
* Rules (core/event_rules.py, kept in ``data/event_rules.json``) run their action as a plan when
  their event happens, under the same autonomy policy as everything else.

### Hestia._build_platform

```python
_build_platform(core_module: Any) -> Any
```

Jobs, workflows, rules, the log and the rest of ``core/platform.py``.

**Arguments**

- `core_module` (`Any`): Hestia's core module, which gets the words for them.

**Returns**

- `Any`: A ``core.platform.Platform``, or None when it can't be built.

### Hestia._attach_team

```python
_attach_team(p: Any, core_module: Any) -> None
```

Let Hecate lead the modules as one team (``team:`` in the config).

**Arguments**

- `p` (`Any`): The platform.
- `core_module` (`Any`): Hestia's core module, which gets the words for it.

### Hestia._open_to_apps

```python
_open_to_apps(call: Any, orch: Any) -> None
```

Let AI apps on this computer use Hestia over the Model Context Protocol (``mcp_server:`` in the config).

**Arguments**

- `call` (`Any`): Runs an ability under the rules for programs: its intent and details -> the response.
- `orch` (`Any`): The orchestrator.

### Hestia._about_you

```python
_about_you() -> set
```

Everything Hestia knows by heart that would give you away, so that it never goes to a language model on the internet.

**Returns**

- `set`: Names, contacts, devices and remembered facts. Any fault is raised, because then nothing may go out.

### Hestia._names_you_use

```python
_names_you_use() -> dict
```

Names that the speech model on this computer should expect.

**Returns**

- `dict`: ``people`` (those you told her about, and contacts) and ``things`` (your devices).

### Hestia._attach_studio

```python
_attach_studio(p: Any) -> None
```

Give Orpheus's studio the queue for the background, and both writers the model on this computer for when no free one answers.

**Arguments**

- `p` (`Any`): The platform.

### Hestia._build_devices

```python
_build_devices() -> Any
```

The hub for your phone, tablet, TV and other computers (``devices:`` in the config).

**Returns**

- `Any`: A ``core.devices.DeviceHub``, or None when it is switched off or can't be built.

### Hestia._build_agent

```python
_build_agent() -> Any
```

The agent that works towards a goal with every module (``agent:`` in the config).

**Returns**

- `Any`: A ``core.agent.Agent``, or None when it is switched off or can't be built.

### Hestia._init_event_bus

```python
_init_event_bus() -> None
```

Register all event-bus listeners.

Listeners are registered with descriptive lambdas or named wrappers
so that bus.listeners_for() returns meaningful names in diagnostics.

### Hestia._speak

```python
_speak(text: str, voice: Optional[str]=None) -> None
```

tts.speak(), adding ``voice=`` only when a profile was chosen so
the default call stays exactly ``speak(text)``.

In split mode there is no speaker here: the jobs process hands
the text to core as a ``speak`` notification (core applies
do-not-disturb), and core queues it for the voice process.

**Arguments**

- `text` (`str`): The text to work on.
- `voice` (`Optional[str]`): Which voice speaks. Optional.

### Hestia._voice_profile_for_module

```python
_voice_profile_for_module(module: Optional[str]) -> Optional[str]
```

Voice profile configured for *module*, else the
``default`` mapping, else None (= the base voice). Configured via
``tts.voices`` (the profiles) and ``tts.voice_by_module`` (who uses
which). A mapping that names a profile that doesn't exist is ignored
rather than failing.

**Arguments**

- `module` (`Optional[str]`): Voice profile configured for *module*, else the ``default`` mapping, else
  None (= the base voice).

**Returns**

- `Optional[str]`: Voice profile configured for *module*, else the ``default`` mapping, else
  None (= the base voice).

### Hestia._voice_profile_for_intent

```python
_voice_profile_for_intent(intent: Optional[str]) -> Optional[str]
```

Resolve an NLU intent to its owning module, then to a voice.

**Arguments**

- `intent` (`Optional[str]`): Intent name.

**Returns**

- `Optional[str]`: An NLU intent to its owning module.

### Hestia._held_notifications_digest

```python
_held_notifications_digest() -> str
```

Collect notifications held during do-not-disturb into one
utterance ("" if DND is still on or nothing was held).

**Returns**

- `str`: The text.

### Hestia._build_alexa

```python
_build_alexa() -> Optional[Any]
```

Open the address for your Echo, if ``alexa.enabled`` is set. Alexa is never needed for anything else.

**Returns**

- `Optional[Any]`: The skill; None when it couldn't be set up.

### Hestia._classify_for_telegram

```python
_classify_for_telegram(text: str) -> list[str]
```

Every intent *text* could trigger, so a restricted chat's role can be
enforced before anything runs. Mirrors process_text: the whole
message and, for a compound query, each half are classified, and all of
them must be allowed. Assistant-voice controls (do-not-disturb, "repeat
that") run before NLU and act on the owner's machine, so they are
reported as an unregistered intent and a restricted chat is refused.

**Arguments**

- `text` (`str`): The message.

**Returns**

- `list[str]`: Every intent *text* could trigger, so a restricted chat's role can be
  enforced before anything runs.

### Hestia._has_pending_confirmation

```python
_has_pending_confirmation() -> bool
```

True while the orchestrator is waiting on a yes/no (drives the
Confirm/Cancel buttons and keeps confirmations with the chat that
raised them).

**Returns**

- `bool`: True for yes, False for no.

### Hestia._telegram_snooze

```python
_telegram_snooze(minutes: int) -> str
```

Snooze button: snooze the most recently fired reminder, directly
through Chronos rather than re-parsing "snooze for N minutes" with NLU.

**Arguments**

- `minutes` (`int`): Duration in minutes.

**Returns**

- `str`: The text.

### Hestia._telegram_inbox

```python
_telegram_inbox(name: str) -> Path
```

A place for a file that arrived by Telegram.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Path`: A place for a file that arrived by Telegram.

### Hestia._identify_photo

```python
_identify_photo(path: str, note: str='') -> str
```

A photo someone asked about ("what is this?", "calculate everything about this part"): Iris identifies
it and, for a part, Hephaestus works it out. The photo is kept in data/iris/uploads so follow-ups
("it's 6 mm thick") can refer back to it.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `note` (`str`): Note text. Defaults to ``''``.

**Returns**

- `str`: A photo someone asked about ("what is this?", "calculate everything about this
  part"): Iris identifies it and, for a part, Hephaestus works it out.

### Hestia._telegram_ingest_photo

```python
_telegram_ingest_photo(path: str, filename: str) -> str
```

A photo (or image sent as a file) from Telegram → Iris. Each upload
gets its own folder under data/telegram_inbox/ and Iris ingests just
that folder, so nothing is added to the library folder Iris scans and
the result describes this one file. Kept only if Iris stored it.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `filename` (`str`): Name of the file.

**Returns**

- `str`: A photo (or image sent as a file) from Telegram → Iris.

### Hestia._telegram_ingest_document

```python
_telegram_ingest_document(path: str, filename: str) -> str
```

A PDF from Telegram → Athena's document index under a "Telegram" subject.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `filename` (`str`): Name of the file.

**Returns**

- `str`: A PDF from Telegram → Athena's document index under a "Telegram" subject.

### Hestia._try_local_command

```python
_try_local_command(cleaned: str, voice_turn: bool) -> Optional[str]
```

Handle assistant-voice control phrases ("repeat that", "do not
disturb", "I'm in a noisy room") before NLU. Returns the spoken
reply, or None if *cleaned* is an ordinary query.

**Arguments**

- `cleaned` (`str`): Returns the spoken reply, or None if *cleaned* is an ordinary query.
- `voice_turn` (`bool`): Whether you spoke instead of typing.

**Returns**

- `Optional[str]`: The spoken reply, or None if *cleaned* is an ordinary query. None if
  ``cmd is None``.

### Hestia._run_voice_command

```python
_run_voice_command(cmd: VoiceCommand) -> str
```

Carry out *cmd* and return the sentence to say back.

**Arguments**

- `cmd` (`VoiceCommand`): What you said, already recognised as a command to the voice itself.

**Returns**

- `str`: The text.

### Hestia.process_text

```python
process_text(text: str) -> str
```

Accept a raw text query, route it through the pipeline, and return
a plain-string response.

Steps
-----
1. Sanitise and clean the input.
2. Fetch recent context from memory.
3. Run NLU.
4. Dispatch via orchestrator.
5. Post-process (unwrap JSON if the LLM leaked a dict).
6. Speak the response and emit interaction event.

Never raises; errors produce a safe fallback string.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The text.

### Hestia._before

```python
_before(cleaned: str) -> tuple[Optional[str], str]
```

What is settled before a request is understood: what a guest may ask, and corrections of the last entry.

**Arguments**

- `cleaned` (`str`): The request.

**Returns**

- `tuple[Optional[str], str]`: A reply, or None and the request to go on with.

### Hestia._run_shortcut

```python
_run_shortcut(cleaned: str, run) -> Optional[str]
```

'/name args' (or "run my standup shortcut") -> run the saved requests one after another (core/shortcuts.py).

**Arguments**

- `cleaned` (`str`): The request without the wake word.
- `run`: Answers a request.

**Returns**

- `Optional[str]`: The text. None if ``not text.lstrip().startswith('/')``.

### Hestia.process_text_stream

```python
process_text_stream(text: str)
```

``process_text`` as a stream of text chunks, for the web UI's live replies, its voice chat and
Telegram. Plain chat streams token by token straight from the model (the same path the desktop voice loop
uses); everything else (commands, modules, confirmations, compound requests) is answered exactly as
process_text answers it and arrives as one chunk. Nothing is spoken on this machine's speakers: the caller
decides how to present the reply. The turn is logged once, when the stream ends or is abandoned.

**Arguments**

- `text` (`str`): The text to work on.

**Yields**

- Each item in turn.

### Hestia.last_trace

```python
last_trace() -> Optional[dict]
```

How this thread's last turn was routed (set by process_text and process_text_stream).

**Returns**

- `Optional[dict]`: How this thread's last turn was routed (set by process_text and
  process_text_stream).

### Hestia.process_text_traced

```python
process_text_traced(text: str) -> tuple[str, Optional[dict]]
```

``process_text`` plus how the query was routed.

Returns ``(response, trace)``. *trace* is the same record written to
the routing log: module, intent, confidence, source, reason, latency
and the tiers Hecate checked. It is None for an empty query. The web
UI shows it under "Why this answer?".

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `tuple[str, Optional[dict]]`: The values, in a fixed order: ``str``, ``Optional[dict]``.

### Hestia._try_multi_intent

```python
_try_multi_intent(cleaned: str) -> Optional[tuple[str, dict]]
```

Attempt to split *cleaned* into two independent requests and
dispatch each separately — "log my workout and tell me the
weather" should do both, not whichever one the NLU happened to
pick for the whole sentence.

Returns ``(combined_response, representative_nlu_result)`` if a
split was committed to, or ``None`` to fall through to the normal
single-query path in ``process_text``.

A split is committed to only when BOTH candidate segments
independently classify — via a real ``self.nlu.understand()``
call each, not a guess from ``core.query_splitter``'s string
heuristic alone — to two DIFFERENT, concrete (non-``chat``),
REGISTERED intents. That's deliberately a much higher bar than
"the text contains the word 'and'": a wrong split candidate costs
one discarded NLU call, never a wrong action, because nothing is
dispatched until both halves already look like two genuine,
distinct requests. "log my workout and how I felt" (one request,
two clauses) fails this bar — the second half has no concrete
intent of its own — and falls through to single-query handling,
same as before this feature existed.

**Arguments**

- `cleaned` (`str`): The request without the wake word.

**Returns**

- `Optional[tuple[str, dict]]`: The text to say, and the data behind it. None when there is
  nothing to give.

### Hestia._start_hot_reload_watchers

```python
_start_hot_reload_watchers() -> None
```

Start the two file watchers described in core/hot_reload.py's
module docstring: a full reload for the NLU prompt, and a
detect-and-validate-only watcher for the main config.

Best-effort like the rest of observability: a watcher that fails
to start (e.g. the prompt file was deleted between startup and
here) is logged and skipped, never fatal — hot reload is a
development convenience, not something a query's correctness
depends on.

### Hestia._on_config_file_changed

```python
_on_config_file_changed() -> None
```

Detect-and-report handler for `laptop_config.yaml`.

Deliberately does NOT re-wire any subsystem — see
core/hot_reload.py's module docstring for why most config keys
can't be safely hot-applied. What this DOES do: re-validate the
edited file exactly as startup would (so a typo is caught in
seconds, not at the next restart), and log which top-level
sections changed, so tuning a value and wondering "did that even
take" has an immediate, honest answer — "no, and here's why" or
"yes, but not until you restart".

### Hestia._stop_hot_reload_watchers

```python
_stop_hot_reload_watchers() -> None
```

Stop watching the config and other files.

### Hestia._log_routing

```python
_log_routing(query: str, nlu_result: dict, latency_ms: float) -> dict
```

Record one classification + routing decision.

Reads the module actually chosen from the orchestrator's
last_decision rather than re-running Hecate, so the log reflects
what really happened (including fallback tiers and the
can_handle()-mismatch recovery path) instead of a second, possibly
different, routing guess.

**Arguments**

- `query` (`str`): The user's query.
- `nlu_result` (`dict`): What was understood of the request.
- `latency_ms` (`float`): How long it took, in milliseconds.

**Returns**

- `dict`: A dictionary with the details.

### Hestia.resolve_only

```python
resolve_only(text: str) -> dict
```

Run the full routing pipeline WITHOUT executing the handler
(this is what `--dry-run` calls).

NLU classification and Hecate's decision both run for real, so the
answer is the genuine routing decision, not a re-implementation of
it. What is skipped is `handle()`: no side effects, nothing written
to any module's database, no LLM generation, no TTS. The resolved
intent is also NOT recorded to the routing log, since a dry run
isn't a real interaction and would otherwise pollute the very
dataset the log exists to build.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `dict`: A dictionary; the first of its keys are ``query``, ``request_id``, ``intent``,
  ``entities``, ``confidence``, ``nlu_source``, ``nlu_latency_ms``,
  ``registry_module``, ``primary`` and ``secondary``.

### Hestia.format_dry_run

```python
format_dry_run(result: dict) -> str
```

Render resolve_only() output as an aligned, readable block.

**Arguments**

- `result` (`dict`): Result to inspect.

**Returns**

- `str`: The formatted dry run.

### Hestia.install_signal_handlers

```python
install_signal_handlers() -> None
```

Shut down cleanly on SIGTERM/SIGINT.

Without this, a `kill` (or a systemd stop, or the OS closing the
process) skipped _shutdown() entirely: the barge-in listener kept
the microphone open, the heartbeat thread was killed mid-write, and
the event bus's executor never drained. Registering here rather
than at import time keeps `import main` side-effect-free for the
tests.

Only installs when called from the main thread — Python only
permits signal registration there, and Hestia is also imported by
the web UI and test suite from worker threads.

### Hestia.process_voice_turn

```python
process_voice_turn(text: str) -> str
```

Voice-loop counterpart to process_text(): same NLU → dispatch →
speak → log pipeline, but for the common "just chatting" case it
streams the LLM's reply straight into TTS sentence-by-sentence
(see HestiaOrchestrator.try_stream_chat) instead of waiting for
the whole response, and lets the user interrupt Hestia mid-reply
by talking over her (see core/barge_in.py).

Only used by run_voice_loop() — process_text() remains the
blocking, single-string-in-single-string-out entry point used by
the web UI, Telegram bot, and heartbeat, none of which have
anywhere to send partial output as it streams in.

Never raises; errors produce a safe fallback string, same
contract as process_text().

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The text.

### Hestia._answers

```python
_answers(ack: Ack) -> None
```

The answer is there: call "On it" off, or let it finish.

**Arguments**

- `ack` (`Ack`): The one of this turn.

### Hestia._calling_off

```python
_calling_off(ack: Ack, chunks: Any) -> Any
```

Call "On it" off as soon as the first words arrive.

**Arguments**

- `ack` (`Ack`): The one of this turn.
- `chunks` (`Any`): The answer as it is written.

**Yields**

- `Any`: The same.

### Hestia._speak_streaming

```python
_speak_streaming(chunks, voice: Optional[str]=None) -> str
```

Feed a generator of streamed text chunks into HestiaTTS.speak_stream
while the barge-in listener is armed, and return the full
concatenated response once playback finishes (or is cut short by
an interruption).

**Arguments**

- `chunks`: Text chunks.
- `voice` (`Optional[str]`): Which voice speaks. Optional.

**Returns**

- `str`: The text.

### Hestia._speak_with_barge_in

```python
_speak_with_barge_in(response: str, voice: Optional[str]=None) -> None
```

Speak a single finished response with the barge-in listener
armed, so even non-streamed replies can be interrupted.

**Arguments**

- `response` (`str`): Response to inspect.
- `voice` (`Optional[str]`): Which voice speaks. Optional.

### Hestia._with_barge_in

```python
_with_barge_in(speak_fn) -> None
```

Run *speak_fn* (a zero-arg callable that queues something on
self.tts) with the barge-in listener armed for its duration, then
wait for playback to actually finish before disarming — arming
only around a single turn, rather than for the whole voice loop,
is what keeps this from ever conflicting with WakeWordDetector or
HestiaSTT owning the microphone (see core/barge_in.py's
docstring).

**Arguments**

- `speak_fn`: Speaks the answer.

### Hestia.run_voice_loop

```python
run_voice_loop() -> None
```

Alternate between wake-word detection and STT, feeding into
``process_voice_turn``.

Normally each cycle starts by waiting for the wake word again.
But if the user barged in — started talking over Hestia's reply
before it finished — the next cycle skips straight back to
listening instead: they're already mid-sentence, so making them
say "Hestia" again first would be exactly the walkie-talkie
feeling barge-in exists to avoid.

When BargeInListener captured the user's follow-up itself (see
core/barge_in.py — it keeps recording, on the same mic stream,
from the moment it noticed the interruption), that recording is
used directly instead of calling stt.listen_once() again: a
second, freshly-opened microphone stream would only start
capturing *after* the barge-in listener's stream had already
closed, losing whatever the user said in that gap. Falling back
to stt.listen_once() (skip_wake_word) only happens if barge-in
fired but for some reason didn't end up with usable audio (e.g.
it hit max_capture_seconds with nothing but noise).

### Hestia._meant_for_me

```python
_meant_for_me(text: str) -> bool
```

Whether something heard after an answer, without "Hestia" first, was said to her.

**Arguments**

- `text` (`str`): What was heard.

**Returns**

- `bool`: True for a request, an answer to her question or a goodbye.

### Hestia._identify_speaker

```python
_identify_speaker() -> None
```

Work out who just spoke. Does nothing unless
``speaker_id.enabled``. Missing or unusable audio means guest.

### Hestia._speaker_may_repeat

```python
_speaker_may_repeat() -> bool
```

Whether the present speaker may have the last answer repeated.

**Returns**

- `bool`: True if the present speaker may have the last answer repeated, otherwise False.

### Hestia._speak_held_notifications

```python
_speak_held_notifications() -> None
```

Read out notifications held during a do-not-disturb that has since
run out (a timed DND ends silently, so the voice loop checks for
leftovers each idle cycle).

### Hestia._voice_fallback_to_typing

```python
_voice_fallback_to_typing(reason: str) -> None
```

Voice mode can't run: say so and carry on with typed input.
Replies are still spoken if a speech engine works.

**Arguments**

- `reason` (`str`): Why speaking isn't possible.

### Hestia.run_headless

```python
run_headless() -> None
```

Run without a terminal or microphone (the core and jobs roles):
stay alive until SIGTERM/SIGINT, which ``install_signal_handlers`` turns
into a clean shutdown.

### Hestia.run_cli_loop

```python
run_cli_loop() -> None
```

Accept text queries from stdin.

### Hestia._shutdown

```python
_shutdown() -> None
```

Gracefully stop background services.

## _load_config

```python
_load_config(path: Path) -> dict[str, Any]
```

Load and return the YAML configuration file.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `dict[str, Any]`: What was collected, with ``str`` keys.

**Raises**

- `ValueError`: If ``not isinstance(cfg, dict)``.
- `FileNotFoundError`: If ``not path.exists()``.

## _not_started

```python
_not_started(who: str, exc: Exception) -> str
```

Why a module isn't there, for the reply to a request it would have answered.

**Arguments**

- `who` (`str`): The module and what it does.
- `exc` (`Exception`): What went wrong while it started.

**Returns**

- `str`: The sentence.

## _clean_input

```python
_clean_input(text: str) -> str
```

Sanitise raw user input.

- Strip surrounding whitespace.
- Lower-case.
- Remove common speech fillers (uh, um, you know).
- Remove courtesies ("hey Hestia, could you please"), see core/politeness.py.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The cleaned input.

## _postprocess

```python
_postprocess(response: str) -> str
```

Unwrap a JSON-encoded response string if the LLM leaked a dict.

Returns the original string unchanged when it is not valid JSON or
when the parsed object does not contain a ``response`` key.

**Arguments**

- `response` (`str`): Returns the original string unchanged when it is not valid JSON or when the parsed
  object does not contain a ``response`` key.

**Returns**

- `str`: The original string unchanged when it is not valid JSON or when the parsed object does
  not contain a ``response`` key.

## _parse_args

```python
_parse_args(argv: list[str] | None=None) -> argparse.Namespace
```

Parse CLI arguments.

Takes `argv` so the parser itself is unit-testable without
monkeypatching sys.argv (tests/test_main_cli.py).

**Arguments**

- `argv` (`list[str] | None`): Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `argparse.Namespace`: The parsed args.

## _verbosity_from_args

```python
_verbosity_from_args(args: argparse.Namespace) -> str
```

Map the mutually exclusive --verbose/--quiet flags onto a level name.

**Arguments**

- `args` (`argparse.Namespace`): Parsed command-line arguments.

**Returns**

- `str`: The text.

## _run_check_config

```python
_run_check_config(path: str) -> int
```

Implement --check-config: validate and report, without booting Hestia.

Deliberately does NOT use validate_or_raise: the point here is to show
the user every problem at once in a readable form, not to raise on the
first one.

**Arguments**

- `path` (`str`): Filesystem path to work on.

**Returns**

- `int`: The exit code: 0 when all went well.

## _run_enroll_voice

```python
_run_enroll_voice(path: str, name: str) -> int
```

``--enroll-voice``: record a few phrases and store a voiceprint.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `name` (`str`): Name to use.

**Returns**

- `int`: The exit code: 0 when all went well.

## _run_forget_voice

```python
_run_forget_voice(path: str, name: str) -> int
```

``--forget-voice``: delete a stored voiceprint.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `name` (`str`): Name to use.

**Returns**

- `int`: The exit code: 0 when all went well.

## _run_calibrate_mic

```python
_run_calibrate_mic(path: str) -> int
```

Implement --calibrate-mic. Does not boot Hestia: it needs only the
microphone and, if one can be started, the configured TTS engine (for the
echo measurement).

**Arguments**

- `path` (`str`): Filesystem path to work on.

**Returns**

- `int`: The exit code: 0 when all went well.

## _run_train_classifier

```python
_run_train_classifier(path: str) -> int
```

``--train-classifier``: train, score on the held-out golden prompts, save.

**Arguments**

- `path` (`str`): Filesystem path to work on.

**Returns**

- `int`: The exit code: 0 when all went well.

## _run_label

```python
_run_label(query: str, intent: str) -> int
```

Record the right intent for a sentence, from the command line.

**Arguments**

- `query` (`str`): The user's query.
- `intent` (`str`): Intent name.

**Returns**

- `int`: The exit code: 0 when all went well.

## _run_shadow_report

```python
_run_shadow_report(path: str) -> int
```

Print how the compared answers did.

**Arguments**

- `path` (`str`): Filesystem path to work on.

**Returns**

- `int`: The exit code: 0 when all went well.

## _run_voice_role

```python
_run_voice_role(path: str) -> int
```

``--role voice``: just the microphone/speaker side (core/process_split.py).

**Arguments**

- `path` (`str`): Filesystem path to work on.

**Returns**

- `int`: The exit code: 0 when all went well.

## _run_supervisor

```python
_run_supervisor(args: argparse.Namespace) -> int
```

Start voice and thinking as separate processes and look after both.

**Arguments**

- `args` (`argparse.Namespace`): Parsed command-line arguments.

**Returns**

- `int`: The exit code: 0 when all went well.

## main

```python
main(argv: list[str] | None=None) -> int
```

Start Hestia as the command line asks.

**Arguments**

- `argv` (`list[str] | None`): Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The exit code: 0 when all went well.

## _go_home

```python
_go_home(argv: list[str]) -> list[str]
```

Work in Hestia's own folder, wherever she is started from, so that all data lies in one place.

**Arguments**

- `argv` (`list[str]`): The arguments.

**Returns**

- `list[str]`: The same, with files named from the old folder in full.
