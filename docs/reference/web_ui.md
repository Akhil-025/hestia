# web_ui.py

[Source](../../web_ui.py) · [Index](README.md)

web_ui.py — Hestia local Flask dashboard (Mnemosyne-compatible).

## HestiaWebUI

```python
class HestiaWebUI
```

Hestia web UI.

### HestiaWebUI.__init__

```python
__init__(memory, skill_loader=None, process_fn: Optional[Callable[[str], str]]=None, host: str='127.0.0.1', port: int=5000, api_key: Optional[str]=None, apollo=None, pluto=None, artemis=None, chronos=None, athena=None, stt=None, tts=None, voice_state=None, iris=None, live_hub: Optional[LiveHub]=None, process_traced_fn: Optional[Callable]=None, config_path=None, stream_fn: Optional[Callable]=None, devices: Optional[object]=None, password: Optional[str]=None, password_hash: Optional[str]=None, secret_key: Optional[str]=None, session_hours: float=12.0, cookie_secure: bool=False, allowed_origins=None, session_key_file=None) -> None
```

Initialise the ``HestiaWebUI``.

**Arguments**

- `memory`: Memory engine to use.
- `skill_loader`: Loads added modules. Optional.
- `process_fn` (`Optional[Callable[[str], str]]`): Answers a request. Optional.
- `host` (`str`): Host name or address. Defaults to ``'127.0.0.1'``.
- `port` (`int`): TCP port. Defaults to ``5000``.
- `api_key` (`Optional[str]`): The key that requests must carry, if keys are used. Optional.
- `apollo`: The Apollo health engine. Optional.
- `pluto`: The Pluto finance engine. Optional.
- `artemis`: The Artemis habit engine. Optional.
- `chronos`: The Chronos time engine. Optional.
- `athena`: The Athena research engine. Optional.
- `stt`: Turns speech into text. Optional.
- `tts`: Turns text into speech. Optional.
- `voice_state`: Shows whether Hestia listens or speaks. Optional.
- `iris`: The Iris vision engine. Optional.
- `live_hub` (`Optional[LiveHub]`): Keeps the open pages up to date. Optional.
- `process_traced_fn` (`Optional[Callable]`): Answers a request and says how it was
  understood. Optional.
- `config_path`: The settings file. Optional.
- `stream_fn` (`Optional[Callable]`): Gives an answer piece by piece while it is written.
- `devices` (`Optional[object]`): The list of paired devices. Optional.
  Optional.
- `password` (`Optional[str]`): The password. Optional.
- `password_hash` (`Optional[str]`): The password's hash. Optional.
- `secret_key` (`Optional[str]`): The key that protects the login. Optional.
- `session_hours` (`float`): How many hours a login lasts. Defaults to ``12.0``.
- `cookie_secure` (`bool`): Whether the login's cookie is only sent over https. Defaults to
  ``False``.
- `allowed_origins`: The web addresses that may use this server from a browser. Optional.
- `session_key_file`: Path of the session key. Optional.

### HestiaWebUI._warn_missing_deps

```python
_warn_missing_deps() -> None
```

Skill_loader is an optional, not-yet-implemented feature — its absence is expected in most
deployments, so this stays at debug level rather than warning on every single startup.

### HestiaWebUI._auth_mode

```python
_auth_mode() -> str
```

How the web app is protected: password, key or not at all.

**Returns**

- `str`: How the web app is protected: password, key or not at all.

### HestiaWebUI._api_key_ok

```python
_api_key_ok() -> bool
```

Whether a request carries the right key.

**Returns**

- `bool`: True if a request carries the right key, otherwise False.

### HestiaWebUI._is_authenticated

```python
_is_authenticated() -> bool
```

Return whether authenticated.

**Returns**

- `bool`: True if authenticated, otherwise False.

### HestiaWebUI._origin_ok

```python
_origin_ok() -> bool
```

Browsers send Origin on cross-site POSTs. Reject one that is not us.

A cookie login makes cross-site request forgery possible (another
page makes your browser POST to this one); SameSite=Lax already stops
most of it and this closes the rest. No Origin header (curl, scripts)
is fine: a script has no ambient cookie to abuse.

**Returns**

- `bool`: True for yes, False for no.

### HestiaWebUI._register_auth_guard

```python
_register_auth_guard() -> None
```

Gate /api/* (and the page itself, when a password is set).

Three modes, chosen by what is configured:

* password  a login page and a signed session cookie. The page
  and every /api/* call need a session; the API key, if one is also
  set, still works for scripts.
* api_key          /api/* needs X-API-Key (or ?api_key=); the page is
  open so it can show its key prompt (the original behaviour).
* none             unauthenticated, allowed only on a loopback host.
  Binding to a LAN address with neither configured is refused at
  start-up rather than run open by accident.

**Raises**

- `ValueError`: If ``self.host not in self._LOOPBACK_HOSTS``.

### HestiaWebUI.start

```python
start() -> None
```

Start the web app in the background.

### HestiaWebUI._run

```python
_run() -> None
```

Run the web server until Hestia ends.

### HestiaWebUI._register_ui_routes

```python
_register_ui_routes() -> None
```

Add the main page and what every page needs.

### HestiaWebUI._register_memory_routes

```python
_register_memory_routes() -> None
```

Add the addresses for history, facts and notes.

### HestiaWebUI._check_rate_limit

```python
_check_rate_limit(ip: str, most: int=_RATE_LIMIT) -> bool
```

Returns True if the request is allowed, False if the caller
should be rejected with 429. Shared by /api/chat and
/api/chat/stream so the limit can't be bypassed by switching
endpoints.

**Arguments**

- `ip` (`str`): The address of the device that asks.
- `most` (`int`): Requests allowed in the window. Defaults to the usual limit.

**Returns**

- `bool`: True for yes, False for no.

### HestiaWebUI._asks

```python
_asks() -> str
```

Who the limit on requests counts for: the device, or the address without one (a tunnel gives everybody the same).

**Returns**

- `str`: The device's id or the address.

### HestiaWebUI._page

```python
_page() -> str
```

Which open page sent this request, so that the same words can appear on your other devices.

**Returns**

- `str`: ``web:`` and the page's own number, or ``web``.

### HestiaWebUI._run_chat

```python
_run_chat(text: str) -> tuple
```

Run one chat turn. Returns ``(reply, routing_record_or_None)``.

The ``origin("web")`` tag lets the live feed tell this tab's own
messages from ones that arrived by voice or Telegram.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `tuple`: The values, in a fixed order.

### HestiaWebUI._public_trace

```python
_public_trace(trace: Optional[dict]) -> Optional[dict]
```

The part of a routing record the "Why this answer?" panel shows.

**Arguments**

- `trace` (`Optional[dict]`): The steps of the decision, for explaining it later.

**Returns**

- `Optional[dict]`: The answer: its text (``response``), its ``data`` and the ``confidence``
  that it is right. None if ``not trace``.

### HestiaWebUI._validate_chat_text

```python
_validate_chat_text(body: dict) -> tuple[Optional[str], Optional[tuple]]
```

Returns (text, None) on success or (None, (error_body, status))
on failure.

**Arguments**

- `body` (`dict`): Body text.

**Returns**

- `tuple[Optional[str], Optional[tuple]]`: (text, None) on success or (None, (error_body,
  status)) on failure.

### HestiaWebUI._register_chat_routes

```python
_register_chat_routes() -> None
```

Add the addresses for the chat, also with answers that appear while they are written.

### HestiaWebUI._register_voice_routes

```python
_register_voice_routes() -> None
```

Add the addresses for speaking and listening.

### HestiaWebUI._register_admin_routes

```python
_register_admin_routes() -> None
```

Add the addresses for looking after Hestia.

### HestiaWebUI._register_pluto_routes

```python
_register_pluto_routes() -> None
```

Add the addresses for money.

### HestiaWebUI._register_artemis_routes

```python
_register_artemis_routes() -> None
```

Add the addresses for habits and goals.

### HestiaWebUI._register_apollo_routes

```python
_register_apollo_routes() -> None
```

Add the addresses for health.

### HestiaWebUI._register_chronos_routes

```python
_register_chronos_routes() -> None
```

Add the addresses for time, weather and reminders.

### HestiaWebUI._register_athena_routes

```python
_register_athena_routes() -> None
```

Add the addresses for documents.

### HestiaWebUI._register_mnemosyne_routes

```python
_register_mnemosyne_routes() -> None
```

Add the addresses for the memory pages.

### HestiaWebUI._register_login_routes

```python
_register_login_routes() -> None
```

Add the login page.

### HestiaWebUI._iso_utc

```python
_iso_utc(ts) -> Optional[str]
```

SQLite stores 'YYYY-MM-DD HH:MM:SS' in UTC; give browsers an
unambiguous ISO string (a bare one is read as *local* time).

**Arguments**

- `ts`: The time.

**Returns**

- `Optional[str]`: SQLite stores 'YYYY-MM-DD HH:MM:SS' in UTC; give browsers an unambiguous
  ISO string (a bare one is read as *local* time). None if ``not ts``.

### HestiaWebUI._module_of

```python
_module_of(intent: str) -> str
```

The module of an intent.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `str`: The module of an intent.

### HestiaWebUI._register_dashboard_routes

```python
_register_dashboard_routes() -> None
```

Add the addresses for the Today page and the inbox.

### HestiaWebUI._register_live_routes

```python
_register_live_routes() -> None
```

Add the stream that keeps open pages up to date.

### HestiaWebUI._register_search_routes

```python
_register_search_routes() -> None
```

Add the search over everything.

### HestiaWebUI._register_settings_routes

```python
_register_settings_routes() -> None
```

Add the settings page.

### HestiaWebUI._register_export_routes

```python
_register_export_routes() -> None
```

Add the downloads of your data.

### HestiaWebUI._get_stats

```python
_get_stats() -> dict
```

Count what is remembered.

**Returns**

- `dict`: A dictionary with the details.
