# modules/prometheus/nav/tabs.py

[Source](../../../../../modules/prometheus/nav/tabs.py) · [Index](../../../README.md)

Your own browser's tabs, through the Chrome DevTools Protocol (Chrome, Edge, Brave, Vivaldi, Opera, Arc on Windows).

Start the browser once with a debugging port and a profile of its own (Chrome 136+ refuses remote debugging on the
default profile); ``setup_instructions()`` gives the exact command for each OS. Then Hestia can list, read, find,
compare, open, switch to and close tabs, answer about "this page" (the tab you are looking at) or "@github", and use
the text you selected. The port only listens on 127.0.0.1.

## Tab

```python
class Tab
```

Tab record.

### Tab.domain

```python
domain() -> str
```

The site of the tab.

**Returns**

- `str`: The site of the tab.

## BrowserLink

```python
class BrowserLink
```

Browser link.

### BrowserLink.__init__

```python
__init__(cdp_url: str='http://127.0.0.1:9222', http=None, ws_connect: Optional[Callable]=None, timeout: float=4.0)
```

Initialise the ``BrowserLink``.

**Arguments**

- `cdp_url` (`str`): The address at which your browser can be controlled. Defaults to
  ``'http://127.0.0.1:9222'``.
- `http`: Fetches addresses; for tests. Optional.
- `ws_connect` (`Optional[Callable]`): Opens the connection to a tab; for tests. Optional.
- `timeout` (`float`): Timeout in seconds. Defaults to ``4.0``.

### BrowserLink.available

```python
available() -> bool
```

Whether the browser answers.

**Returns**

- `bool`: True if the browser answers, otherwise False.

### BrowserLink.browser_name

```python
browser_name() -> str
```

The browser's name and version.

**Returns**

- `str`: The browser's name and version.

### BrowserLink.tabs

```python
tabs() -> list[Tab]
```

The tabs that are open in your browser.

Say, for example: "close my duplicate tabs".

**Returns**

- `list[Tab]`: The tabs that are open in your browser.

### BrowserLink._eval

```python
_eval(tab: Tab, expr: str)
```

Run a line of script in a tab and give its value.

**Arguments**

- `tab` (`Tab`): The tab.
- `expr` (`str`): The line of script.

**Returns**

- The value of ``res.get('value')``. None when there is nothing to give.

**Raises**

- `RuntimeError`: If ``not tab.ws``.

### BrowserLink.read

```python
read(tab: Tab) -> tuple[Page, str]
```

(page with readable text, selected text). Falls back to the tab title if the page can't be read.

**Arguments**

- `tab` (`Tab`): The tab.

**Returns**

- `tuple[Page, str]`: (page with readable text, selected text).

### BrowserLink.active

```python
active(tabs: Optional[list[Tab]]=None) -> Optional[Tab]
```

The tab you are looking at.

**Arguments**

- `tabs` (`Optional[list[Tab]]`): The open tabs. Optional.

**Returns**

- `Optional[Tab]`: The tab you are looking at.

### BrowserLink.close

```python
close(tab_id: str) -> bool
```

Close a tab.

**Arguments**

- `tab_id` (`str`): Identifier of the tab.

**Returns**

- `bool`: True if that was done, otherwise False.

### BrowserLink.activate

```python
activate(tab_id: str) -> bool
```

Bring a tab to the front.

**Arguments**

- `tab_id` (`str`): Identifier of the tab.

**Returns**

- `bool`: True for yes, False for no.

### BrowserLink.open

```python
open(url: str) -> bool
```

Open a page in a new tab.

**Arguments**

- `url` (`str`): URL to fetch or open.

**Returns**

- `bool`: True if that was done, otherwise False.

## norm_url

```python
norm_url(url: str) -> str
```

Write an address so that spellings can be compared.

**Arguments**

- `url` (`str`): URL to fetch or open.

**Returns**

- `str`: An address so that spellings can be compared.

## pick

```python
pick(tabs: list[Tab], text: str, active: Optional[Tab]=None) -> list[Tab]
```

Which tabs a request means: '@github', 'tab 3', 'tabs 2 and 4', 'last 5 tabs', 'all tabs', 'this page'.

**Arguments**

- `tabs` (`list[Tab]`): The open tabs.
- `text` (`str`): The text to work on.
- `active` (`Optional[Tab]`): The tab you are looking at. Optional.

**Returns**

- `list[Tab]`: Which tabs a request means: '@github', 'tab 3', 'tabs 2 and 4', 'last 5 tabs',
  'all tabs', 'this page'.

## find

```python
find(tabs: list[Tab], query: str) -> list[tuple[float, Tab]]
```

Find open tabs by words.

**Arguments**

- `tabs` (`list[Tab]`): The open tabs.
- `query` (`str`): The user's query.

**Returns**

- `list[tuple[float, Tab]]`: Open tabs by words.

## duplicates

```python
duplicates(tabs: list[Tab]) -> list[Tab]
```

Find tabs that show the same page.

**Arguments**

- `tabs` (`list[Tab]`): The open tabs.

**Returns**

- `list[Tab]`: The entries, each a ``Tab``.

## organise

```python
organise(tabs: list[Tab]) -> dict[str, list[Tab]]
```

Group tabs by topic: the same site, or titles sharing distinctive words.

**Arguments**

- `tabs` (`list[Tab]`): The open tabs.

**Returns**

- `dict[str, list[Tab]]`: What was collected, with ``str`` keys.

## setup_instructions

```python
setup_instructions(port: int=9222) -> str
```

Say how to connect your browser on this system.

**Arguments**

- `port` (`int`): TCP port. Defaults to ``9222``.

**Returns**

- `str`: The finished text.
