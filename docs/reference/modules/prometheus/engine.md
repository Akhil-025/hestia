# modules/prometheus/engine.py

[Source](../../../../modules/prometheus/engine.py) · [Index](../../README.md)

PrometheusEngine: everything Hestia does on the web. Searching and answering with sources, the browser and its tabs, pages
that are watched, forms, the web agent, and (skills.py and the files beside it) feeds, the web of the past, sites taken
apart, shops judged, tables pulled out of pages and whole sites that can be asked questions.

Hephaestus had all this together with engineering before; the old names still work (config/intent_renames.yaml).

Design notes
------------
- The browser agent is handed in; without it, whatever needs no browser still works and the rest says so.
- A crash of the browser never reaches the orchestrator.
- Everything beyond ``PrometheusEngine(browser)`` (watch store, scrapers, forms, politeness delay) is optional.

## PrometheusError

```python
class PrometheusError(Exception)
```

Base exception for PrometheusEngine failures.

## BrowserAgentError

```python
class BrowserAgentError(PrometheusError)
```

Raised when the browser agent returns an error or raises unexpectedly.

## PrometheusEngine

```python
class PrometheusEngine(BaseModule)
```

The web. Its own intents are in ``_INTENTS``; the deeper abilities are skills (skills.py).

### PrometheusEngine.__init__

```python
__init__(browser_agent: Any=None, *, monitor_store: Optional[MonitorStore]=None, monitor_browser: Any=None, scrapers: Optional[ScraperRegistry]=None, forms: Optional[dict[str, dict]]=None, forms_store_path: Optional[str]=None, llm: Any=None, navigator: Optional[dict]=None, min_host_interval: float=0.0, quiet_hours: Optional[tuple[int, int]]=None, clock: Callable[[], float]=time.monotonic, sleep: Callable[[float], None]=time.sleep, now_fn: Optional[Callable[[], datetime]]=None, local_now_fn: Optional[Callable[[], datetime]]=None) -> None
```

Initialise the ``PrometheusEngine``.

**Arguments**

- `browser_agent` (`Any`): A ``HestiaBrowserAgent`` instance (or compatible duck-typed object). Injected
  by the orchestrator at startup. Optional.
- `monitor_store` (`Optional[MonitorStore]`): ``MonitorStore`` backing the watch intents. Without one
  they reply that watching isn't set up. Optional.
- `monitor_browser` (`Any`): A *separate* browser agent for monitors. Playwright's sync API is tied to
  the thread that started it, so monitor fetches always run on one dedicated worker thread;
  sharing the chat browser would break whichever thread didn't launch it. Falls back to
  ``browser_agent``. Optional.
- `scrapers` (`Optional[ScraperRegistry]`): ``ScraperRegistry`` of site-specific scrapers. Optional.
- `forms` (`Optional[dict[str, dict]]`): ``{name: {"url", "fields": {selector: value},
  "submit_selector"}}`` profiles for ``fill_form``. Invalid entries are dropped. Optional.
- `forms_store_path` (`Optional[str]`): JSON file where forms saved by voice are kept so they survive a
  restart. Without it they last until Hestia stops. Forms in ``forms`` always win over a saved
  one with the same name and can't be changed or forgotten by voice. Optional.
- `llm` (`Any`): Language-model client, for answers and summaries. Optional.
- `navigator` (`Optional[dict]`): Options of the navigator (nav/). Optional.
- `min_host_interval` (`float`): Seconds to leave between two requests to the same site. 0 disables the
  delay. Defaults to ``0.0``.
- `quiet_hours` (`Optional[tuple[int, int]]`): ``(start_hour, end_hour)`` during which monitor alerts
  are held back and delivered afterwards; may wrap midnight, e.g. ``(23, 7)``. Optional.
- `clock` (`Callable[[], float]`): Clock function returning the current time. Defaults to
  ``time.monotonic``.
- `sleep` (`Callable[[float], None]`): Waits; for tests. Defaults to ``time.sleep``.
- `now_fn` (`Optional[Callable[[], datetime]]`): Gives the present time; for tests. Optional.
- `local_now_fn` (`Optional[Callable[[], datetime]]`): Gives the present time where you are;
  for tests. Optional.

### PrometheusEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Return whether this module handles *intent*.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True if this module handles *intent*, otherwise False.

### PrometheusEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Dispatch an intent to the appropriate handler.

Returns a "not available" response when the browser agent is absent
— except for the intents in ``_BROWSERLESS_INTENTS``, which do
their own fetching. Never raises.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine.inbox_items

```python
inbox_items() -> list[dict]
```

Watched pages that changed and haven't been announced yet, and web tasks that finished or wait for you.
Read-only.

**Returns**

- `list[dict]`: Watched pages that changed and haven't been announced yet, and web tasks
  that finished or wait for you.

### PrometheusEngine.get_context

```python
get_context() -> dict
```

Tell the other modules whether the web is there and how many pages are watched.

**Returns**

- `dict`: A dictionary with ``prometheus_available``.

### PrometheusEngine.close

```python
close() -> None
```

Release the monitor worker thread and the dedicated monitor browser.

### PrometheusEngine._dispatch

```python
_dispatch(intent: str, entities: dict) -> dict
```

Route a validated intent to its handler.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine._is_ready

```python
_is_ready() -> bool
```

Return True when the browser agent is present and operational.

**Returns**

- `bool`: True if the browser agent is present and operational, otherwise False.

### PrometheusEngine._get_nav

```python
_get_nav()
```

The part for search, tabs and web tasks, made on first use.

**Returns**

- The part for search, tabs and web tasks, made on first use.

### PrometheusEngine.run_background_jobs

```python
run_background_jobs() -> int
```

Look at the followed feeds; what is new waits in the inbox.

**Returns**

- `int`: How many entries are new.

### PrometheusEngine.start_background_tasks

```python
start_background_tasks() -> None
```

Called at start-up: recurring web tasks keep running after a restart (only if any were ever created).

### PrometheusEngine._navigate

```python
_navigate(intent: str, entities: dict) -> dict
```

Cited web answers, tabs, history, the web agent and background tasks (modules/prometheus/nav).

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine._site_check

```python
_site_check(entities: dict) -> dict
```

Say whether a site can be reached and how fast it is.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine.query_web_results

```python
query_web_results(params: dict) -> Optional[list]
```

Search results for another module that needs the web, such as Artemis for job openings.

**Arguments**

- `params` (`dict`): ``q``, ``n`` (up to 20, default 10), ``focus`` (``web`` or ``news``) and ``time`` (``d``, ``w``, ``m`` or ``y``).

**Returns**

- `Optional[list]`: ``title``, ``url``, ``snippet`` and ``date`` of each; None when nothing could be reached.

### PrometheusEngine.query_page_text

```python
query_page_text(params: dict) -> dict
```

The readable text of a public page, for another module. Sentences that give orders to an assistant are taken out.

**Arguments**

- `params` (`dict`): ``url`` and ``most`` characters (default 12000).

**Returns**

- `dict`: ``title`` and ``text``; empty when it can't be read.

### PrometheusEngine.query_link_state

```python
query_link_state(params: dict) -> dict
```

Whether some addresses open.

**Arguments**

- `params` (`dict`): ``urls``, up to 25.

**Returns**

- `dict`: Address to ``ok`` or a sentence that says what is wrong.

### PrometheusEngine.query_recipe_page

```python
query_recipe_page(params: dict) -> dict
```

The recipe on a web page you name, for Demeter.

**Arguments**

- `params` (`dict`): ``url``.

**Returns**

- `dict`: As ``recipe.read`` gives it, or ``problem`` with a sentence.

### PrometheusEngine.query_flight_status

```python
query_flight_status(params: dict) -> str
```

What a web search says about a flight, for other modules through the Query Port.

**Arguments**

- `params` (`dict`): ``number``, such as ``AI 542``.

**Returns**

- `str`: The text found, or empty when there is none.

### PrometheusEngine._check_flight

```python
_check_flight(entities: dict) -> dict
```

Look up real-time flight status by flight number.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine._search_web

```python
_search_web(entities: dict) -> dict
```

Run a web search and return a summarised result.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine._browser_action

```python
_browser_action(entities: dict) -> dict
```

Execute a browser action: navigate to a URL or search by query.

Resolution order
----------------
1. If a ``url`` entity is present and the action is a navigation
   verb (or absent), open the URL directly.
2. If a ``query`` / ``topic`` / ``raw_query`` is present, perform
   a web search.
3. Otherwise ask for clarification.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine._open_url

```python
_open_url(url: str) -> dict
```

Navigate the browser to *url* and return the agent's response.

**Arguments**

- `url` (`str`): The address of the page.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine._scrape_page

```python
_scrape_page(entities: dict) -> dict
```

Fetch and extract readable text.

Resolution order
-----------------
1. If a ``url`` entity is present, scrape that URL directly.
2. Otherwise, if a ``query``/``topic`` is present, search for it and
   scrape the top result (e.g. "scrape wikipedia for Alan Turing").
3. Otherwise ask for clarification.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine._watch_page

```python
_watch_page(entities: dict) -> dict
```

Start watching a page: read it once now, store the baseline, and let
the heartbeat re-check it. Refuses unreadable or unsafe pages up front
rather than leaving a watch that can never work.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine._list_watches

```python
_list_watches() -> dict
```

Answer requests such as "what pages am I watching".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine._price_history

```python
_price_history(entities: dict) -> dict
```

Lowest, highest, current and the trend for a price-tracked watch, from every check that found a price.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine._stop_watching

```python
_stop_watching(entities: dict) -> dict
```

Stop watching a page.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine._check_watches

```python
_check_watches(entities: dict) -> dict
```

Check watched pages right now instead of waiting for the heartbeat.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine.check_web_monitors

```python
check_web_monitors() -> Optional[str]
```

Heartbeat hook: re-check whatever is due, return text to speak.

Cadence lives here (each monitor has its own interval), so calling this
on every tick is safe. Alerts raised during quiet hours are kept and
delivered on the first tick after they end. Returns ``None`` when there
is nothing to say. Never raises.

**Returns**

- `Optional[str]`: The text. None if ``store is None or self._monitor_browser is None`` or
  ``Exception`` is caught.

### PrometheusEngine._run_checks

```python
_run_checks(monitors: list[dict]) -> int
```

Look at each page that is due.

**Arguments**

- `monitors` (`list[dict]`): The watched pages.

**Returns**

- `int`: The exit code: 0 when all went well.

### PrometheusEngine._check_monitor

```python
_check_monitor(m: dict) -> None
```

Look at one page and note what changed.

**Arguments**

- `m` (`dict`): The watched page.

### PrometheusEngine._fetch_monitor_snapshot

```python
_fetch_monitor_snapshot(m: dict) -> Optional[str]
```

Page text for one monitor, or ``None`` on any failure.

**Arguments**

- `m` (`dict`): The watched page.

**Returns**

- `Optional[str]`: Page text for one monitor, or ``None`` on any failure.

### PrometheusEngine._run_in_monitor_thread

```python
_run_in_monitor_thread(fn: Callable[[], Any]) -> Any
```

Run *fn* on the single monitor worker thread (see class docs).

**Arguments**

- `fn` (`Callable[[], Any]`): The function to run.

**Returns**

- `Any`: Response dict with the reply text under ``response``.

### PrometheusEngine._release_monitor_browser

```python
_release_monitor_browser() -> None
```

Close a dedicated monitor browser after a batch so a daily check
doesn't leave Chromium running all day. Never closes the chat browser.

### PrometheusEngine._deliver_alerts

```python
_deliver_alerts(*, respect_quiet: bool) -> Optional[str]
```

Tell you what changed, unless you want quiet.

**Arguments**

- `respect_quiet` (`bool`): Whether to stay silent in your quiet hours.

**Returns**

- `Optional[str]`: The finished text. None if ``respect_quiet and self._in_quiet_hours()``
  or ``not alerts``.

### PrometheusEngine._in_quiet_hours

```python
_in_quiet_hours() -> bool
```

Whether these are your quiet hours.

**Returns**

- `bool`: True if these are your quiet hours, otherwise False.

### PrometheusEngine._polite_wait

```python
_polite_wait(url: str) -> None
```

Space out requests to the same site. Slots are reserved under
a lock, so two threads hitting one host queue instead of racing.

**Arguments**

- `url` (`str`): URL to fetch or open.

### PrometheusEngine._fill_form

```python
_fill_form(entities: dict) -> dict
```

Fill a form saved under ``hephaestus.forms``.

Selectors and values live in config, never in what's spoken, so a
misheard command can't invent fields. Always two-phase: the first call
only describes what would happen (host and field count, never the
values) and the orchestrator asks for a yes before the second call
touches the browser. Nothing is submitted unless the saved profile
has a ``submit_selector``.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine._list_forms

```python
_list_forms() -> dict
```

List the forms whose answers are saved.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine._save_form

```python
_save_form(entities: dict) -> dict
```

Save a form by voice without anyone speaking a selector.

The page is opened read-only and its text fields are listed; each one
becomes a ``{placeholder}`` asked for when the form is filled, unless
a value was given now (``values``), in which case it is kept as fixed
text. Password, card, ID and one-time-code fields are never offered.
The saved form has no submit button unless ``submit`` is true, so
nothing is sent without that being asked for. Filling a saved form
still needs a spoken yes.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine._forget_form

```python
_forget_form(entities: dict) -> dict
```

Forget the saved answers of a form.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PrometheusEngine._persist_saved_forms

```python
_persist_saved_forms() -> bool
```

Write voice-saved forms to ``forms_store_path`` (atomically).
Returns False when there is nowhere to write or the write failed.

**Returns**

- `bool`: True if that was done, otherwise False.

### PrometheusEngine.scrape_url

```python
scrape_url(url: str) -> str
```

Fetch *url* and return its readable text content.

A registered site scraper is tried first and its output is
returned in full (up to ``_SCRAPER_TEXT_CAP`` chars); if none matches,
or it can't read the page, the generic scraper runs. Requests to the
same site are spaced by ``min_host_interval``.

**Arguments**

- `url` (`str`): The address of the page.

**Returns**

- `str`: The text.

**Raises**

- `BrowserAgentError`: When the wrapped operation fails.
- `PrometheusError`: If ``not self._is_ready()``.

### PrometheusEngine.search_and_summarize

```python
search_and_summarize(query: str, max_results: int=3) -> list[dict[str, str]]
```

Search the web for *query* and return up to *max_results* results,
each scraped for a short text summary.

Returns a list of ``{"title": ..., "url": ..., "summary": ...}``
dicts (``url``/``summary`` may be empty if unavailable — the browser
agent's search only guarantees titles; scraping each result page is
best-effort and failures are skipped rather than raised).

**Arguments**

- `query` (`str`): The words to look for.
- `max_results` (`int`): How many to give at most. Defaults to ``3``.

**Returns**

- `list[dict[str, str]]`: A list of ``{"title".

**Raises**

- `BrowserAgentError`: When the wrapped operation fails.
- `PrometheusError`: If ``not self._is_ready()``.

## _split_titles

```python
_split_titles(joined: str) -> list[str]
```

Fallback for browser agents without search_web_results(): split the
legacy ``" | "``-joined title string search_web() returns.

**Arguments**

- `joined` (`str`): The titles in one text.

**Returns**

- `list[str]`: Fallback for browser agents without search_web_results(): split the legacy ``" |
  "``-joined title string search_web() returns.

## _looks_like_url

```python
_looks_like_url(value: str) -> bool
```

Return True if *value* plausibly represents a URL.

Accepts:
- Strings starting with ``http://`` or ``https://``
- Strings starting with ``www.``
- Strings containing a dot followed by a known TLD token
  (lightweight heuristic, not RFC-compliant)

**Arguments**

- `value` (`str`): The value.

**Returns**

- `bool`: True if *value* plausibly represents a URL, otherwise False.

## _parse_price_value

```python
_parse_price_value(raw: Any) -> Optional[float]
```

'₹50,000', 'Rs. 499.50', '$20' or a bare number -> float, else None.

**Arguments**

- `raw` (`Any`): The price as it stands on the page.

**Returns**

- `Optional[float]`: The parsed price value.

## _as_list

```python
_as_list(value: Any) -> list[str]
```

Entity that may be a list or a comma/"and"-separated string.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `list[str]`: Entity that may be a list or a comma/"and"-separated string.

## _join_words

```python
_join_words(words: list[str]) -> str
```

Join words with commas and "or".

**Arguments**

- `words` (`list[str]`): Words to work on.

**Returns**

- `str`: The finished text.

## _default_watch_name

```python
_default_watch_name(url: str) -> str
```

Name a watched page after its address.

**Arguments**

- `url` (`str`): URL to fetch or open.

**Returns**

- `str`: A watched page after its address.

## _parse_interval_minutes

```python
_parse_interval_minutes(entities: dict) -> Optional[int]
```

Minutes between checks. ``None`` = not specified; ``0`` = unparseable.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `Optional[int]`: The parsed interval minutes.

## _describe_interval

```python
_describe_interval(minutes: int) -> str
```

Write how often a page is looked at.

**Arguments**

- `minutes` (`int`): Duration in minutes.

**Returns**

- `str`: The text.

## _clean_quiet_hours

```python
_clean_quiet_hours(value: Any) -> Optional[tuple[int, int]]
```

Read the hours in which you aren't told anything.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `Optional[tuple[int, int]]`: The cleaned quiet hours.

## _form_key

```python
_form_key(name: Any) -> str
```

Normalise a spoken field name the way saved field keys are made.

**Arguments**

- `name` (`Any`): Name to use.

**Returns**

- `str`: The value in its usual form.

## _match_given

```python
_match_given(given: dict[str, str], key: str) -> Optional[str]
```

The value spoken for a field, matching its key exactly or by one
containing the other (``email`` for ``email_address``); None if none.

**Arguments**

- `given` (`dict[str, str]`): The answers in your request.
- `key` (`str`): Lookup key.

**Returns**

- `Optional[str]`: The value spoken for a field, matching its key exactly or by one containing
  the other (``email`` for ``email_address``); None if none.

## _load_saved_forms

```python
_load_saved_forms(path: Optional[str]) -> dict[str, dict]
```

Read voice-saved forms back from *path*, validated like config forms.
A missing or unreadable file means no saved forms; it never stops startup.

**Arguments**

- `path` (`Optional[str]`): Where the file is.

**Returns**

- `dict[str, dict]`: What was collected, with ``str`` keys.

## _clean_forms

```python
_clean_forms(forms: Optional[dict]) -> dict[str, dict]
```

Validate ``hephaestus.forms`` config. A bad profile is logged and
skipped; it must not stop the module (or Hestia) from starting.

**Arguments**

- `forms` (`Optional[dict]`): The forms from the settings.

**Returns**

- `dict[str, dict]`: The cleaned forms.

**Raises**

- `ValueError`: If ``problem or not label or (not isinstance(fields, dict)) or (not fields)``.
