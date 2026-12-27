# core/telegram_bot.py

[Source](../../../core/telegram_bot.py) · [Index](../README.md)

HestiaTelegramBot: the Telegram front-end for the same pipeline the desktop
voice mode and the web UI use (``process_fn`` is ``Hestia.process_text``).

Features
--------
- Inline buttons. A reply that is waiting on a yes/no gets Confirm /
      Cancel buttons, and a fired reminder pushed to Telegram gets Snooze /
      Done buttons. Button presses are routed through the same code the typed
      equivalents use ("yes", "no", "snooze for 10 minutes").
- A photo is handed to Iris, a PDF (or an image sent "as a file") to Athena.
      The bot only downloads the file; what to do with it is a hook
      (``ingest_photo_fn`` / ``ingest_document_fn``) wired up in main.py.
- ``/help`` is generated from ``INTENT_MODULE_MAP`` (and filtered by the
      chat's role), so it cannot drift from what Hestia can route.
- Per-chat roles. ``allowed_chat_ids`` still decides *who may talk to the
      bot*; ``roles`` + ``role_policies`` decide *what each of them may ask for*.
      Chats with no role are "owner" (unrestricted), so existing configs behave
      exactly as before.
- A typing indicator is refreshed for as long as a request is running, and
      the request runs off the event loop so the bot stays responsive.
- Voice notes (OGG -> ffmpeg -> STT -> the normal pipeline).

Live replies, voice replies and photo questions
-----------------------------------------------
* Live replies: the answer appears at once and fills in as Hestia writes it (one message, edited about once a
  second), when ``stream_fn`` is given. Restricted roles and confirmations behave exactly as before.
* Voice replies: answer a voice note with a voice note (``voice_replies: auto``), always, or never; ``/voice on|off|
  auto`` changes it per chat. Needs TTS and ffmpeg; without them replies stay text.
* A photo whose caption asks about it ("what is this?", "calculate everything about this part") is identified by
  Iris and, for a part, worked out by Hephaestus (``identify_photo_fn``); other photos are filed as before.

Security notes
--------------
* Role checks **fail closed**: a restricted chat whose message can't be
  classified, or that classifies to an unregistered intent, is refused.
* A pending yes/no confirmation belongs to the chat that triggered it. A
  restricted chat can never answer one that came from somewhere else, and one
  chat can't answer another chat's.
* Native location shares overwrite the owner's device location, so restricted
  roles can't send them.

## _lower_set

```python
_lower_set(values: Any) -> frozenset[str]
```

Read a list of names without capitals.

**Arguments**

- `values` (`Any`): The values.

**Returns**

- `frozenset[str]`: A list of names without capitals.

## RolePolicy

```python
class RolePolicy
```

What a role may ask for. ``allow_modules=None`` means any module.

### RolePolicy.from_config

```python
from_config(cfg: Optional[dict]) -> 'RolePolicy'
```

Build an instance from config.

**Arguments**

- `cfg` (`Optional[dict]`): Configuration mapping.

**Returns**

- `'RolePolicy'`: An instance from config.

### RolePolicy.allows_module

```python
allows_module(module: str) -> bool
```

Whether this person may use a module.

**Arguments**

- `module` (`str`): The module to work with.

**Returns**

- `bool`: True if this person may use a module, otherwise False.

### RolePolicy.allows

```python
allows(intent: str, module: Optional[str]) -> bool
```

Whether this person may ask for this.

**Arguments**

- `intent` (`str`): Intent name.
- `module` (`Optional[str]`): The module to work with.

**Returns**

- `bool`: True if this person may ask for this, otherwise False.

## _coerce_chat_id

```python
_coerce_chat_id(value: Any) -> Optional[int]
```

Read a chat number; None when it isn't one.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `Optional[int]`: The cleaned chat id.

## _module_for_intent

```python
_module_for_intent(intent: str) -> Optional[str]
```

Owning module of *intent*, or None if it isn't registered. A separate
function so tests can replace it, and so a registry import failure turns
into a refusal (fail closed) rather than an exception.

**Arguments**

- `intent` (`str`): What the request is about, such as ``chronos_set_reminder``.

**Returns**

- `Optional[str]`: Owning module of *intent*, or None if it isn't registered.

## _humanise

```python
_humanise(intent: str) -> str
```

Write an intent as plain words.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `str`: An intent as plain words.

## _module_label

```python
_module_label(module: str) -> str
```

Write a module's name for people.

**Arguments**

- `module` (`str`): The module to work with.

**Returns**

- `str`: A module's name for people.

## build_help_text

```python
build_help_text(policy: Optional[RolePolicy]=None, module: Optional[str]=None, examples_per_module: int=6) -> str
```

Generate /help from the intent registry. ``policy`` hides what the
chat's role can't use; ``module`` gives the full list for one module.

**Arguments**

- `policy` (`Optional[RolePolicy]`): ``policy`` hides what the chat's role can't use; ``module`` gives the
  full list for one module. Optional.
- `module` (`Optional[str]`): ``policy`` hides what the chat's role can't use; ``module`` gives the full
  list for one module. Optional.
- `examples_per_module` (`int`): How many examples each module shows. Defaults to ``6``.

**Returns**

- `str`: The text.

## _split_message

```python
_split_message(text: str, limit: int=_MAX_MESSAGE_CHARS) -> list[str]
```

Split *text* into chunks Telegram will accept, preferring line breaks.

**Arguments**

- `text` (`str`): The message.
- `limit` (`int`): Maximum number of items to return. Defaults to ``_MAX_MESSAGE_CHARS``.

**Returns**

- `list[str]`: The parts.

## _safe_filename

```python
_safe_filename(name: Optional[str], default: str) -> str
```

Make a file name that is safe to write, without folders or odd characters.

**Arguments**

- `name` (`Optional[str]`): Name to use.
- `default` (`str`): Value to fall back to.

**Returns**

- `str`: A file name that is safe to write.

## _safe_unlink

```python
_safe_unlink(path: Optional[str]) -> None
```

Delete a file that is no longer needed; a missing one is fine.

**Arguments**

- `path` (`Optional[str]`): Filesystem path to work on.

## _confirm_rows

```python
_confirm_rows() -> list[list[tuple[str, str]]]
```

The buttons to confirm or cancel.

**Returns**

- `list[list[tuple[str, str]]]`: The buttons to confirm or cancel.

## _reminder_rows

```python
_reminder_rows(snooze_minutes: Iterable[int]) -> list[list[tuple[str, str]]]
```

The buttons to snooze a reminder or mark it as done.

**Arguments**

- `snooze_minutes` (`Iterable[int]`): The times to offer for putting it off.

**Returns**

- `list[list[tuple[str, str]]]`: The buttons to snooze a reminder or mark it as done.

## _to_markup

```python
_to_markup(rows: list[list[tuple[str, str]]]) -> InlineKeyboardMarkup
```

Turn rows of buttons into what Telegram needs.

**Arguments**

- `rows` (`list[list[tuple[str, str]]]`): Database rows.

**Returns**

- `InlineKeyboardMarkup`: The buttons.

## looks_like_reminder

```python
looks_like_reminder(text: str) -> bool
```

Whether an answer is a reminder, so that buttons for putting it off make sense.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `bool`: True if an answer is a reminder, so that buttons for putting it off make sense,
  otherwise False.

## HestiaTelegramBot

```python
class HestiaTelegramBot
```

Hestia telegram bot.

### HestiaTelegramBot.__init__

```python
__init__(token: str, process_fn: Callable[[str], str], allowed_chat_ids: list[int]=None, stt=None, memory=None, *, roles: Optional[dict]=None, role_policies: Optional[dict]=None, classify_fn: Optional[Callable[[str], Union[str, Iterable[str], None]]]=None, pending_fn: Optional[Callable[[], bool]]=None, snooze_fn: Optional[Callable[[int], str]]=None, ingest_photo_fn: Optional[Callable[[str, str], str]]=None, ingest_document_fn: Optional[Callable[[str, str], str]]=None, should_push_fn: Optional[Callable[[], bool]]=None, snooze_minutes: Iterable[int]=(10, 60), typing_interval: float=4.0, max_download_bytes: int=_MAX_DOWNLOAD_BYTES, tts=None, stream_fn: Optional[Callable[[str], Iterable[str]]]=None, identify_photo_fn: Optional[Callable[[str, str], str]]=None, voice_replies: str='auto', live_replies: bool=True)
```

Initialise the ``HestiaTelegramBot``.

**Arguments**

- `token`: Telegram bot token from BotFather.
- `process_fn`: Function to call with user text — returns response string (this is
  Hestia.process_text).
- `allowed_chat_ids`: Whitelist of chat IDs. If None or empty (and no ``roles``), allow all (not
  recommended for production).
- `stt`: Turns speech into text. Optional.
- `memory`: Optional MnemosyneEngine instance. When provided, native
  Telegram location shares (the paperclip → Location attachment,
  not typed text) are persisted via set_device_location() so
  every god can read them back through get_context().
- `roles`: ``{chat_id: role_name}``. Chats listed here are
  allowed even if missing from ``allowed_chat_ids``. A chat with no
  entry is ``owner``.
- `role_policies`: ``{role_name: {allow_modules, deny_modules,
  deny_intents}}``. ``owner`` with no policy is unrestricted; any
  other role without a policy can do nothing (fail closed).
- `classify_fn`: ``text -> intent | [intents] | None``. Needed to
  enforce a restricted role on free text. Every intent returned
  (use the compound-query splitter) must be allowed.
- `pending_fn`: ``() -> bool``, whether the orchestrator is waiting on
  a yes/no. Lets Confirm/Cancel buttons appear exactly when they
  should and lets the bot keep confirmations with their chat.
- `snooze_fn`: ``minutes -> reply text``; run by the Snooze buttons.
  Falls back to sending "snooze for N minutes" through process_fn.
- ingest_photo_fn / ingest_document_fn: ``(local_path, filename) ->
  reply text``. Photos go to Iris, PDFs to Athena; main.py
  supplies them. The file is deleted after the hook returns.
- `should_push_fn`: ``() -> bool``; push() is skipped when it says no
  (e.g. while do-not-disturb is on).
- `snooze_minutes`: Snooze button lengths on a reminder push.
- `typing_interval`: Seconds between "typing…" refreshes (Telegram
  clears the indicator after ~5 s).
- `max_download_bytes`: Files above this aren't downloaded (the Bot
  API refuses downloads over 20 MB anyway).
- `ingest_photo_fn` (`Optional[Callable[[str, str], str]]`): Takes in a photo. Optional.
- `ingest_document_fn` (`Optional[Callable[[str, str], str]]`): Takes in a document. Optional.
- `tts`: Turns text into speech. Optional.
- `stream_fn` (`Optional[Callable[[str], Iterable[str]]]`): Gives an answer piece by piece
  while it is written. Optional.
- `identify_photo_fn` (`Optional[Callable[[str, str], str]]`): Says what is on a photo.
  Optional.
- `voice_replies` (`str`): When voice messages are answered with speech. Defaults to
  ``'auto'``.
- `live_replies` (`bool`): Whether answers appear while they are written. Defaults to
  ``True``.

### HestiaTelegramBot.start

```python
start() -> None
```

Start the bot in a background daemon thread using run_polling.

### HestiaTelegramBot.stop

```python
stop() -> None
```

Request bot shutdown.

### HestiaTelegramBot._run

```python
_run() -> None
```

Run the bot event loop — called inside the daemon thread.

### HestiaTelegramBot._is_allowed

```python
_is_allowed(chat_id: int) -> bool
```

Return True if chat_id is in the allowlist (or has a role), or if no allowlist is set.

**Arguments**

- `chat_id` (`int`): Telegram chat identifier.

**Returns**

- `bool`: True if chat_id is in the allowlist (or has a role), otherwise False.

### HestiaTelegramBot.role_for

```python
role_for(chat_id: int) -> str
```

What a chat may do.

**Arguments**

- `chat_id` (`int`): Telegram chat identifier.

**Returns**

- `str`: What a chat may do.

### HestiaTelegramBot._policy_for

```python
_policy_for(chat_id: int) -> Optional[RolePolicy]
```

None means unrestricted. An unknown non-owner role gets an
empty allow-list, i.e. is refused everything.

**Arguments**

- `chat_id` (`int`): Telegram chat identifier.

**Returns**

- `Optional[RolePolicy]`: None means unrestricted.

### HestiaTelegramBot._check_access

```python
_check_access(chat_id: int, text: Optional[str]=None, module: Optional[str]=None) -> Optional[str]
```

Return a refusal message, or None if the chat may proceed.

``module`` is for non-text requests (a photo is Iris, a PDF is
Athena); ``text`` is classified with ``classify_fn``. Runs in a
worker thread because classification can call the LLM.

**Arguments**

- `chat_id` (`int`): Telegram chat identifier.
- `text` (`Optional[str]`): ``module`` is for non-text requests (a photo is Iris, a PDF is Athena);
  ``text`` is classified with ``classify_fn``. Optional.
- `module` (`Optional[str]`): ``module`` is for non-text requests (a photo is Iris, a PDF is Athena);
  ``text`` is classified with ``classify_fn``. Optional.

**Returns**

- `Optional[str]`: A refusal message.

### HestiaTelegramBot._pending_now

```python
_pending_now() -> bool
```

Whether Hestia waits for a yes or no.

**Returns**

- `bool`: True if Hestia waits for a yes or no, otherwise False.

### HestiaTelegramBot._foreign_pending

```python
_foreign_pending(chat_id: int) -> bool
```

True if a confirmation is pending that this chat didn't trigger and
may not answer.

**Arguments**

- `chat_id` (`int`): Telegram chat identifier.

**Returns**

- `bool`: True if a confirmation is pending that this chat didn't trigger and may not
  answer, otherwise False.

### HestiaTelegramBot._process_locked

```python
_process_locked(chat_id: int, text: str) -> tuple[str, bool]
```

Run process_fn and report whether it left a confirmation pending.

**Arguments**

- `chat_id` (`int`): Telegram chat identifier.
- `text` (`str`): The text to work on.

**Returns**

- `tuple[str, bool]`: In this order: ``response`` and ``created``.

### HestiaTelegramBot._gate_and_process

```python
_gate_and_process(chat_id: int, text: str) -> tuple[Optional[str], str, bool]
```

Check whether the chat may ask this, then answer.

**Arguments**

- `chat_id` (`int`): Telegram chat identifier.
- `text` (`str`): The text to work on.

**Returns**

- `tuple[Optional[str], str, bool]`: What was found.

### HestiaTelegramBot._run_with_typing

```python
async _run_with_typing(chat, fn: Callable, *args)
```

Run blocking *fn* in a worker thread, refreshing "typing…" until it returns.

**Arguments**

- `chat`: The chat in Telegram.
- `fn` (`Callable`): The function to run.
- `*args`: Extra positional arguments, passed through.

**Returns**

- The value of ``await asyncio.to_thread(fn, *args)``.

### HestiaTelegramBot._wants_confirm_buttons

```python
_wants_confirm_buttons(text: str, created_pending: bool) -> bool
```

Whether an answer asks for your yes, so that buttons make sense.

**Arguments**

- `text` (`str`): The text to work on.
- `created_pending` (`bool`): Whether this request left something waiting for a yes.

**Returns**

- `bool`: True if an answer asks for your yes, so that buttons make sense, otherwise False.

### HestiaTelegramBot._reply

```python
async _reply(message, text: Optional[str], *, confirm: bool=False) -> None
```

Send *text*, split to fit Telegram, with Confirm/Cancel on the last part.

**Arguments**

- `message`: Message text.
- `text` (`Optional[str]`): The message.
- `confirm` (`bool`): Whether to add buttons for yes and no. Defaults to ``False``.

### HestiaTelegramBot._answer

```python
async _answer(message, chat, chat_id: int, text: str, *, spoken: bool=False) -> None
```

The shared text path: role check, confirmation ownership, run, reply (live when possible), and a voice
note back when this chat wants one.

**Arguments**

- `message`: Message text.
- `chat`: The chat in Telegram.
- `chat_id` (`int`): Telegram chat identifier.
- `text` (`str`): The text to work on.
- `spoken` (`bool`): Whether you spoke instead of typing. Defaults to ``False``.

### HestiaTelegramBot._stream_locked

```python
_stream_locked(chat_id: int, text: str, push: Callable[[Optional[str]], None]) -> bool
```

Run stream_fn under the same lock and confirmation bookkeeping as _process_locked; each chunk goes to
*push*, then None. Returns whether a confirmation was left pending.

**Arguments**

- `chat_id` (`int`): Telegram chat identifier.
- `text` (`str`): The text to work on.
- `push` (`Callable[[Optional[str]], None]`): Is given the text so far; None means the end.

**Returns**

- `bool`: True if that was done, otherwise False.

### HestiaTelegramBot._answer_live

```python
async _answer_live(message, chat, chat_id: int, text: str) -> str
```

Answer while the text is still being written, by editing the message as it grows.

**Arguments**

- `message`: Message text.
- `chat`: The chat in Telegram.
- `chat_id` (`int`): Telegram chat identifier.
- `text` (`str`): The text to work on.

**Returns**

- `str`: The finished text.

### HestiaTelegramBot.voice_mode

```python
voice_mode(chat_id: int) -> str
```

Whether this chat wants spoken replies.

**Arguments**

- `chat_id` (`int`): Telegram chat identifier.

**Returns**

- `str`: The text.

### HestiaTelegramBot._wants_voice

```python
_wants_voice(chat_id: int, spoken: bool) -> bool
```

Whether an answer should be spoken in this chat.

**Arguments**

- `chat_id` (`int`): Telegram chat identifier.
- `spoken` (`bool`): Whether you spoke instead of typing.

**Returns**

- `bool`: True if an answer should be spoken in this chat, otherwise False.

### HestiaTelegramBot._synthesize_voice_note

```python
_synthesize_voice_note(text: str) -> bytes
```

Speak an answer as a voice message, cut at a sentence when it is long.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `bytes`: The data, as bytes.

### HestiaTelegramBot._voice_reply

```python
async _voice_reply(message, chat, text: str) -> None
```

Send an answer as a voice message.

**Arguments**

- `message`: Message text.
- `chat`: The chat in Telegram.
- `text` (`str`): The text to work on.

### HestiaTelegramBot._handle_voice_mode

```python
async _handle_voice_mode(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None
```

/voice on|off|auto — whether Hestia answers with voice notes in this chat.

**Arguments**

- `update` (`Update`): The incoming Telegram update.
- `context` (`ContextTypes.DEFAULT_TYPE`): Conversation context (recent turns, user details and
  similar).

### HestiaTelegramBot._handle_start

```python
async _handle_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None
```

Handle /start command.

**Arguments**

- `update` (`Update`): The incoming Telegram update.
- `context` (`ContextTypes.DEFAULT_TYPE`): Conversation context (recent turns, user details and
  similar).

### HestiaTelegramBot._handle_help

```python
async _handle_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None
```

Handle /help [section] — generated from the intent registry.

**Arguments**

- `update` (`Update`): The incoming Telegram update.
- `context` (`ContextTypes.DEFAULT_TYPE`): Conversation context (recent turns, user details and
  similar).

### HestiaTelegramBot._handle_text

```python
async _handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None
```

Handle incoming text message — run process_fn and reply.

**Arguments**

- `update` (`Update`): The incoming Telegram update.
- `context` (`ContextTypes.DEFAULT_TYPE`): Conversation context (recent turns, user details and
  similar).

### HestiaTelegramBot._handle_location

```python
async _handle_location(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None
```

Handle a Telegram location share (paperclip → Location), including
live-location pings.

filters.LOCATION matches against update.effective_message, which
resolves to update.edited_message (not update.message) for live
location updates after the first ping — update.message is None in
that case, so reading it directly crashes every single ping. Use
effective_message, which covers both.

**Arguments**

- `update` (`Update`): The incoming Telegram update.
- `context` (`ContextTypes.DEFAULT_TYPE`): Conversation context (recent turns, user details and
  similar).

### HestiaTelegramBot._download

```python
async _download(tg_file, directory: str, filename: str) -> str
```

Fetch a file from Telegram.

**Arguments**

- `tg_file`: Path of the tg.
- `directory` (`str`): Directory to work in.
- `filename` (`str`): Name of the file.

**Returns**

- `str`: A file from Telegram.

### HestiaTelegramBot._ingest

```python
async _ingest(update: Update, *, module: str, hook, tg_file_getter, filename: str, kind: str) -> None
```

Download one attachment into a private temp dir, run *hook* on it, reply, clean up.

**Arguments**

- `update` (`Update`): The incoming Telegram update.
- `module` (`str`): The module to work with.
- `hook`: Is told about the file.
- `tg_file_getter`: Fetches the file from Telegram.
- `filename` (`str`): Name of the file.
- `kind` (`str`): Kind of item.

### HestiaTelegramBot._handle_photo

```python
async _handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None
```

A photo → Iris. Telegram sends several sizes; the last is the largest.

**Arguments**

- `update` (`Update`): The incoming Telegram update.
- `context` (`ContextTypes.DEFAULT_TYPE`): Conversation context (recent turns, user details and
  similar).

### HestiaTelegramBot._photo_hook

```python
_photo_hook(message)
```

A caption that asks about the photo identifies it (Iris, then Hephaestus for a part); otherwise the photo
is filed in the library as before.

**Arguments**

- `message`: Message text.

**Returns**

- A caption that asks about the photo identifies it (Iris, then Hephaestus for a part);
  otherwise the photo is filed in the library as before.

### HestiaTelegramBot._handle_document

```python
async _handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None
```

A PDF → Athena; an image sent "as a file" → Iris; anything else is declined.

**Arguments**

- `update` (`Update`): The incoming Telegram update.
- `context` (`ContextTypes.DEFAULT_TYPE`): Conversation context (recent turns, user details and
  similar).

### HestiaTelegramBot._transcribe_ogg

```python
_transcribe_ogg(ogg_path: str, wav_path: str) -> str
```

OGG → 16 kHz mono WAV (ffmpeg) → float32 samples → STT. Blocking.

**Arguments**

- `ogg_path` (`str`): The voice message.
- `wav_path` (`str`): Where the sound goes.

**Returns**

- `str`: OGG → 16 kHz mono WAV (ffmpeg) → float32 samples → STT.

### HestiaTelegramBot._handle_voice

```python
async _handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None
```

Handle voice note — download OGG, transcribe via STT if available, process as text.

**Arguments**

- `update` (`Update`): The incoming Telegram update.
- `context` (`ContextTypes.DEFAULT_TYPE`): Conversation context (recent turns, user details and
  similar).

### HestiaTelegramBot._clear_buttons

```python
async _clear_buttons(query) -> None
```

Remove the buttons below a message that has been answered.

**Arguments**

- `query`: The user's query.

### HestiaTelegramBot._snooze

```python
_snooze(minutes: int) -> str
```

Put a reminder off.

**Arguments**

- `minutes` (`int`): Duration in minutes.

**Returns**

- `str`: The finished text.

### HestiaTelegramBot._handle_callback

```python
async _handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None
```

A tap on an inline button.

**Arguments**

- `update` (`Update`): The incoming Telegram update.
- `context` (`ContextTypes.DEFAULT_TYPE`): Conversation context (recent turns, user details and
  similar).

### HestiaTelegramBot.notify_chat_ids

```python
notify_chat_ids() -> list[int]
```

Chats proactive messages go to: unrestricted (owner) chats on the allowlist.

**Returns**

- `list[int]`: Chats proactive messages go to: unrestricted (owner) chats on the allowlist.

### HestiaTelegramBot.push

```python
push(text: str, *, chat_ids: Optional[Iterable[int]]=None, reminder: Optional[bool]=None) -> int
```

Send *text* to Telegram from any thread. Uses the Bot API directly, so
it doesn't depend on the polling event loop. A reminder gets Snooze/Done
buttons (detected from the text unless *reminder* is given). Returns how
many chats it reached.

**Arguments**

- `text` (`str`): The message.
- `chat_ids` (`Optional[Iterable[int]]`): The chats that get the message; all known ones when
  left out.
- `reminder` (`Optional[bool]`): A reminder gets Snooze/Done buttons (detected from the text unless
  *reminder* is given). Optional.

**Returns**

- `int`: How many chats it reached.

### HestiaTelegramBot.attach_event_bus

```python
attach_event_bus(bus) -> None
```

Mirror the assistant's proactive announcements (reminders, nudges, the
morning brief — everything emitted as a ``speak`` event) to Telegram.

**Arguments**

- `bus`: Event bus to publish to.
