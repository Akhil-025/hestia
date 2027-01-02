# core/browser_agent.py

[Source](../../../core/browser_agent.py) · [Index](../README.md)

A browser without a window, for pages that a plain request can't read.

Used for searching, reading pages, filling in forms and looking up flights. Anything that sends data
asks for your yes first. The browsers run in one thread of their own, because Playwright requires it.

## news_results

```python
news_results(query: str, max_results: int=3, get: Optional[Callable[[str], bytes]]=None) -> list[dict[str, str]]
```

Headlines from Google News' feed, for a request about news when the search pages gave nothing.

**Arguments**

- `query` (`str`): The user's query.
- `max_results` (`int`): How many. Defaults to ``3``.
- `get` (`Optional[Callable[[str], bytes]]`): Fetches an address; for tests. Optional.

**Returns**

- `list[dict[str, str]]`: ``title``, ``url`` and ``date`` each; empty when the query isn't about news or nothing came.

## _in_browser_thread

```python
_in_browser_thread(fn: Callable) -> Callable
```

Run a method on the agent's own thread.

Playwright's browser belongs to the thread that opened it. Requests come in on several (the terminal, the web page,
background jobs), and every one but the first used to fail with "Cannot switch to a different thread".

**Arguments**

- `fn` (`Callable`): The method.

**Returns**

- `Callable`: The method, safe to call from any thread.

## _Slot

```python
class _Slot
```

One pooled browser: the browser itself, its shared context, and the
pages opened on it (so the pool can tell which browser is least busy).

### _Slot.__init__

```python
__init__(browser)
```

Initialise the ``_Slot``.

**Arguments**

- `browser`: Browser to use.

### _Slot.live_pages

```python
live_pages() -> int
```

Number of pages still open. Forgets pages that have been closed.
Anything that can't confirm it is open (``is_closed()`` raising or not
returning False) counts as closed, so a broken page never pins a
browser as busy.

**Returns**

- `int`: Number of pages still open.

## HestiaBrowserAgent

```python
class HestiaBrowserAgent
```

Playwright-powered browser automation with voice confirmation before acting.

### HestiaBrowserAgent.__init__

```python
__init__(confirm_fn: Callable[[str], bool]=None, headless: bool=True, *, screenshot_dir: Optional[str]=None, slow_mo_ms: int=0, idle_timeout_seconds: float=0.0, pool_size: int=1, light: Any=None, clock: Callable[[], float]=time.monotonic)
```

Initialise the ``HestiaBrowserAgent``.

**Arguments**

- `confirm_fn`: Callable that speaks a question and returns True if user
  confirms (says yes), False otherwise.
  If None, all actions auto-confirm (use carefully).
- `headless`: Run browser headlessly (default True).
  Set False for debugging or actions needing visible browser
  (``python main.py --headed`` does this).
- `screenshot_dir`: When set, a failed page action saves a full-page
  screenshot here and logs the path. Off by
  default because a screenshot can capture personal pages.
  Only the newest few are kept.
- `slow_mo_ms`: Milliseconds Playwright waits between actions. Useful
  with headless=False so you can follow what it's doing.
  0 = full speed.
- `idle_timeout_seconds`: Close the browser(s) after this long without
  use and relaunch on the next request.
  0 = keep them open until close(). Checked on the next
  call and once a minute while a browser is open.
- `pool_size`: Most browsers to keep open at once,
  clamped to 1-8. Default 1 = one reused browser, exactly
  as before. With more than one, a request goes to the
  least-busy open browser and another is launched only
  when every open one still has a page in use, so the
  pool grows under concurrent work and stays at one
  browser for sequential work. Each browser has its own
  context, so cookies are shared per browser, not across
  the pool.
- `light` (`Any`): A ``core.light_browser.LightBrowser`` that reads pages first; Chromium takes what it can't. Optional.
- `clock` (`Callable[[], float]`): Clock function returning the current time. Defaults to
  ``time.monotonic``.

### HestiaBrowserAgent._claim_thread

```python
_claim_thread() -> None
```

Note which thread the browser belongs to.

### HestiaBrowserAgent._browser

```python
_browser()
```

The browser of the first slot, for code from before there were several.

**Returns**

- The browser of the first slot, for code from before there were several.

### HestiaBrowserAgent._context

```python
_context()
```

The browser context of the first slot.

**Returns**

- The browser context of the first slot.

### HestiaBrowserAgent._context_browser

```python
_context_browser()
```

The browser behind the first slot's context.

**Returns**

- The browser behind the first slot's context.

### HestiaBrowserAgent._get_browser

```python
_get_browser()
```

Lazy-init Playwright and return a browser to open a page on: the
least-busy open one, or a newly launched one while the pool has room
and every open browser is in use. Returns None if Playwright isn't
installed.

**Returns**

- The value of ``slot.browser``. None if ``slot is None``.

### HestiaBrowserAgent._drop_dead_slots

```python
_drop_dead_slots() -> None
```

Forget browsers whose connection is gone so they get relaunched.

### HestiaBrowserAgent._pick_slot

```python
_pick_slot() -> Optional[_Slot]
```

Least-busy open browser, or None when a new one should be launched
(nothing open yet, or all busy and the pool still has room).

**Returns**

- `Optional[_Slot]`: The browser window.

### HestiaBrowserAgent._launch_slot

```python
_launch_slot() -> Optional[_Slot]
```

Launch one more browser. Caller holds self._lock. The first launch
failing raises, as it always has; failing to grow an already-working
pool just reuses an open browser.

**Returns**

- `Optional[_Slot]`: The browser window. None if ``ImportError`` is caught.

### HestiaBrowserAgent._watch_idle

```python
_watch_idle() -> None
```

Look once a minute whether the browser can be closed, for as long as one is open.

### HestiaBrowserAgent._idle_expired

```python
_idle_expired() -> bool
```

Whether nobody has used the browser for longer than the allowed idle time.

**Returns**

- `bool`: True if nobody has used the browser for longer than the allowed idle time,
  otherwise False.

### HestiaBrowserAgent._exit_playwright

```python
_exit_playwright() -> None
```

Shut down Playwright itself.

### HestiaBrowserAgent._close_locked

```python
_close_locked() -> None
```

Close every context and browser, then Playwright. Caller holds self._lock.

### HestiaBrowserAgent.close

```python
close() -> None
```

Close every browser and the Playwright instance cleanly.

### HestiaBrowserAgent.close_if_idle

```python
close_if_idle() -> bool
```

Close the browser(s) if they have sat unused past ``idle_timeout_seconds``.
Returns True if they were closed. Safe to call from a periodic job.

**Returns**

- `bool`: True if that was done, otherwise False.

### HestiaBrowserAgent.run_background_jobs

```python
run_background_jobs() -> int
```

Close the browser once it has been idle; ``_watch_idle`` calls this.

**Returns**

- `int`: 1 when it was closed.

### HestiaBrowserAgent._light_text

```python
_light_text(url: str, max_chars: int) -> Optional[str]
```

A page's text from the light browser.

**Arguments**

- `url` (`str`): The page.
- `max_chars` (`int`): How many characters at most.

**Returns**

- `Optional[str]`: The text, or None when Chromium should read it.

### HestiaBrowserAgent.pool_stats

```python
pool_stats() -> dict
```

Snapshot for diagnostics: configured size, browsers open, pages in use.

**Returns**

- `dict`: A dictionary with ``pool_size``, ``browsers_open`` and ``pages_open``.

### HestiaBrowserAgent._confirm

```python
_confirm(question: str) -> bool
```

Ask user to confirm an action. Returns True if confirmed.

**Arguments**

- `question` (`str`): The user's question.

**Returns**

- `bool`: True if that was done, otherwise False.

### HestiaBrowserAgent._slot_for

```python
_slot_for(browser) -> _Slot
```

The pool slot holding *browser* (adopting it if it isn't pooled yet).

**Arguments**

- `browser`: The running browser.

**Returns**

- `_Slot`: The pool slot holding *browser* (adopting it if it isn't pooled yet).

### HestiaBrowserAgent._get_context

```python
_get_context(slot: _Slot)
```

Return the slot's shared context, creating it on first use (or
after it was discarded because it failed).

**Arguments**

- `slot` (`_Slot`): The browser window for one use.

**Returns**

- The slot's shared context.

### HestiaBrowserAgent._new_page

```python
_new_page()
```

Open a new browser page. Returns page or None on failure.

**Returns**

- A new browser page. None if ``not browser`` or ``Exception`` is caught.

### HestiaBrowserAgent._snap_failure

```python
_snap_failure(page, label: str) -> Optional[str]
```

Save a screenshot of *page* for debugging, if screenshot_dir is set.
Never raises; returns the file path or None.

**Arguments**

- `page`: The open page.
- `label` (`str`): Label text.

**Returns**

- `Optional[str]`: The file path or None. None if ``not self.screenshot_dir or page is
  None`` or ``Exception`` is caught.

### HestiaBrowserAgent.search_web

```python
search_web(query: str) -> str
```

Open DuckDuckGo, search for query, return top 3 result titles and snippets.
Does NOT require confirmation — read-only action.

**Arguments**

- `query` (`str`): The user's query.

**Returns**

- `str`: The text.

### HestiaBrowserAgent._api_search

```python
_api_search(query: str, max_results: int=3) -> list[dict[str, str]]
```

Search without driving a browser. Never raises; [] means "try the next way".

**Arguments**

- `query` (`str`): The user's query.
- `max_results` (`int`): Maximum number of results to return. Defaults to ``3``.

**Returns**

- `list[dict[str, str]]`: The entries, each a ``dict``.

### HestiaBrowserAgent.search_web_results

```python
search_web_results(query: str, max_results: int=3) -> list[dict[str, str]]
```

Open DuckDuckGo, search for query, return up to *max_results*
``{"title": ..., "url": ...}`` dicts. Unlike search_web(), this keeps
the result URLs so callers (e.g. Prometheus.search_and_summarize)
can scrape each result page instead of just showing its title.
Does NOT require confirmation — read-only action.

Order: Tavily/Brave if a key is set in the environment, then the
keyless ``ddgs`` package, then the search pages in the browser, and for
news a news feed, which doesn't block programs.

**Arguments**

- `query` (`str`): The user's query.
- `max_results` (`int`): How many to give at most. Defaults to ``3``.

**Returns**

- `list[dict[str, str]]`: The entries, each a ``dict``.

### HestiaBrowserAgent._search_pages

```python
_search_pages(query: str, max_results: int) -> list[dict[str, str]]
```

Search in the browser: DuckDuckGo, its light version, then Bing.

**Arguments**

- `query` (`str`): The user's query.
- `max_results` (`int`): How many results.

**Returns**

- `list[dict[str, str]]`: ``title`` and ``url`` each; empty when all of them block the automated browser.

### HestiaBrowserAgent.open_url

```python
open_url(url: str, confirm: bool=True) -> str
```

Navigate to a URL and return the page title.
Requires confirmation if confirm=True.

**Arguments**

- `url` (`str`): URL to fetch or open.
- `confirm` (`bool`): Whether to ask you before opening the page. Defaults to ``True``.

**Returns**

- `str`: The text.

### HestiaBrowserAgent.fill_form

```python
fill_form(url: str, fields: dict[str, str], submit_selector: str=None) -> str
```

Navigate to URL, fill form fields, optionally submit.
fields: dict mapping CSS selector -> value to type.
submit_selector: CSS selector for submit button (optional).
Always requires confirmation before submitting.

If any field can't be filled the form is NOT submitted: a half-filled
application is worse than no application, so the reply names the
selectors that failed instead.

**Arguments**

- `url` (`str`): URL to fetch or open.
- `fields` (`dict[str, str]`): Dict mapping CSS selector -> value to type.
- `submit_selector` (`str`): CSS selector for submit button (optional).

**Returns**

- `str`: The text.

### HestiaBrowserAgent.discover_form_fields

```python
discover_form_fields(url: str) -> Optional[dict]
```

Open *url* and list the fields a person could fill,
so a form can be saved by voice without anyone speaking a CSS selector.

Returns ``{"fields": [{"selector", "label", "key"}...], "submit_selector",
"skipped_sensitive", "skipped_other"}``, or ``None`` when the page
couldn't be loaded. Read-only: nothing is typed or clicked, so it needs
no confirmation.

**Arguments**

- `url` (`str`): The address of the page.

**Returns**

- `Optional[dict]`: A dictionary with the details. None if ``not page`` or ``Exception`` is
  caught.

### HestiaBrowserAgent._load_text

```python
_load_text(url: str, max_chars: int, wait_ms: int=0)
```

Load *url* and return ``(text, error)``. ``error`` is None on
success, ``"unavailable"`` when no browser could be opened, or
``"failed"`` when the page couldn't be read.

**Arguments**

- `url` (`str`): The address of the page.
- `max_chars` (`int`): How many characters at most.
- `wait_ms` (`int`): How long to wait for the page, in milliseconds. Defaults to ``0``.

**Returns**

- The text and the error; one of them is empty.

### HestiaBrowserAgent.get_page_text

```python
get_page_text(url: str) -> str
```

A page's first 500 visible characters, from the light browser when it can.

**Arguments**

- `url` (`str`): URL to fetch or open.

**Returns**

- `str`: The visible text, or a sentence why there is none.

### HestiaBrowserAgent._chromium_page_text

```python
_chromium_page_text(url: str) -> str
```

Fetch a page and return visible text content (first 500 chars).
Read-only — no confirmation needed.

**Arguments**

- `url` (`str`): URL to fetch or open.

**Returns**

- `str`: The visible text, at most the first 500 characters.

### HestiaBrowserAgent.fetch_text

```python
fetch_text(url: str, max_chars: int=20000, wait_ms: int=1500) -> Optional[str]
```

A page's visible text, from the light browser when it can. Several pages can be read at once that way.

**Arguments**

- `url` (`str`): URL to fetch or open.
- `max_chars` (`int`): How many characters to give at most. Defaults to ``20000``.
- `wait_ms` (`int`): How long Chromium waits for the page, in milliseconds. Defaults to ``1500``.

**Returns**

- `Optional[str]`: The text; None on any failure.

### HestiaBrowserAgent._chromium_text

```python
_chromium_text(url: str, max_chars: int=20000, wait_ms: int=1500) -> Optional[str]
```

Fetch a page's visible text, up to *max_chars* (default 20,000).

Unlike get_page_text() this returns ``None`` on any failure — browser
unavailable, load error, or an empty page — instead of a sentence
that looks like content. Page monitors rely on that: an error message
must never be mistaken for the page having changed.

**Arguments**

- `url` (`str`): URL to fetch or open.
- `max_chars` (`int`): How many characters to give at most. Defaults to ``20000``.
- `wait_ms` (`int`): How long to wait for the page, in milliseconds. Defaults to ``1500``.

**Returns**

- `Optional[str]`: A page's visible text. None if ``error or not text``.

### HestiaBrowserAgent.fetch_elements

```python
fetch_elements(url: str, selector: str, max_items: int=50, wait_ms: int=1500) -> Optional[list[str]]
```

The visible text of the elements that fit a CSS selector, from the light browser when it finds some.

**Arguments**

- `url` (`str`): URL to fetch or open.
- `selector` (`str`): Which elements to read.
- `max_items` (`int`): How many to give at most. Defaults to ``50``.
- `wait_ms` (`int`): How long Chromium waits for the page, in milliseconds. Defaults to ``1500``.

**Returns**

- `Optional[list[str]]`: The texts; None when the page couldn't be loaded, empty when nothing fits.

### HestiaBrowserAgent._chromium_elements

```python
_chromium_elements(url: str, selector: str, max_items: int=50, wait_ms: int=1500) -> Optional[list[str]]
```

Return the visible text of every element matching CSS *selector*
(up to *max_items*), for site-specific scrapers.

``None`` means the page couldn't be loaded; ``[]`` means it loaded but
nothing matched, which usually means the site's layout changed.

**Arguments**

- `url` (`str`): URL to fetch or open.
- `selector` (`str`): Which elements to read.
- `max_items` (`int`): How many to give at most. Defaults to ``50``.
- `wait_ms` (`int`): How long to wait for the page, in milliseconds. Defaults to ``1500``.

**Returns**

- `Optional[list[str]]`: The visible text of every element matching CSS *selector* (up to
  *max_items*), for site-specific scrapers. None if ``not page`` or ``Exception`` is
  caught.

### HestiaBrowserAgent.check_flight_status

```python
check_flight_status(flight_number: str) -> str
```

Search Google Flights for a flight status.
Read-only — no confirmation needed.

**Arguments**

- `flight_number` (`str`): The number of the flight, such as ``AI302``.

**Returns**

- `str`: The text.

## _field_key

```python
_field_key(label: str, name: str, ident: str) -> str
```

A short spoken-friendly key (``full_name``) for a field.

**Arguments**

- `label` (`str`): Label text.
- `name` (`str`): Name to use.
- `ident` (`str`): The name or number of the field.

**Returns**

- `str`: A short spoken-friendly key (``full_name``) for a field.

## _field_selector

```python
_field_selector(ident: str, name: str) -> Optional[str]
```

Build a page selector from an element's id or name, if it is safe to use one.

**Arguments**

- `ident` (`str`): The name or number of the field.
- `name` (`str`): Name to use.

**Returns**

- `Optional[str]`: A page selector from an element's id or name. None when there is nothing to
  give.

## form_fields_from_raw

```python
form_fields_from_raw(raw) -> dict
```

Turn the page's raw control list into fields safe to offer for saving.

Left out, and counted: password, card, ID and one-time-code fields
(``skipped_sensitive``); and anything else ``page.fill`` can't type into or
that has no usable selector (``skipped_other``: hidden, disabled, selects,
checkboxes, files, buttons).

**Arguments**

- `raw`: The fields as the browser gives them.

**Returns**

- `dict`: A dictionary with ``fields``, ``submit_selector``, ``skipped_sensitive`` and
  ``skipped_other``.
