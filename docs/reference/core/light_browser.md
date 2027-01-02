# core/light_browser.py

[Source](../../../core/light_browser.py) · [Index](../README.md)

A small browser for reading pages: Obscura (github.com/h4ckf0r0day/obscura, Apache-2.0), a program of its own that you install with
``python scripts/light_browser.py --install``. It runs a page's JavaScript with a fraction of Chromium's memory and ends after each page.

It is young and not complete, so it is never trusted alone: it only reads, and whatever looks unfinished, blocked or odd is read again in
Chromium. Its disguise mode is never used: a site that refuses programs may refuse this one.

## build

```python
build() -> Optional[tuple[str, str]]
```

The download for this computer.

**Returns**

- `Optional[tuple[str, str]]`: The file and its SHA-256; None when there is none for it.

## program

```python
program() -> Optional[Path]
```

Where it is installed.

**Returns**

- `Optional[Path]`: The program, or None.

## LightBrowser

```python
class LightBrowser
```

Reads pages, each in a process of its own.

### LightBrowser.__init__

```python
__init__(path: Optional[Path]=None, private: bool=False) -> None
```

Say which program to use.

**Arguments**

- `path` (`Optional[Path]`): The program; the installed one when left out.
- `private` (`bool`): Whether addresses in your own network may be read; only tests do. Defaults to ``False``.

### LightBrowser.ready

```python
ready() -> bool
```

Whether it is installed.

**Returns**

- `bool`: True if so.

### LightBrowser.text

```python
text(url: str, max_chars: int=20000) -> Optional[str]
```

The visible text of a page.

**Arguments**

- `url` (`str`): Its address.
- `max_chars` (`int`): How many characters at most. Defaults to ``20000``.

**Returns**

- `Optional[str]`: The text on one line, as Chromium's is given; None when Chromium should read it.

### LightBrowser.elements

```python
elements(url: str, selector: str, most: int=50) -> Optional[list[str]]
```

The visible text of the elements that fit a CSS selector.

**Arguments**

- `url` (`str`): The page.
- `selector` (`str`): Which elements.
- `most` (`int`): How many at most. Defaults to ``50``.

**Returns**

- `Optional[list[str]]`: The texts; None when Chromium should look, also when nothing fits, because that may be this browser's fault.

### LightBrowser.state

```python
state() -> dict[str, Any]
```

How it does.

**Returns**

- `dict[str, Any]`: ``installed``, ``read``, ``passed_on`` to Chromium and ``seconds`` for a page on average.

### LightBrowser._count

```python
_count(url: str, good: bool) -> None
```

Keep in mind which sites it can't read, so that they go straight to Chromium for a day.

**Arguments**

- `url` (`str`): The page.
- `good` (`bool`): Whether it was read.

### LightBrowser._ask

```python
_ask(url: str, js: str) -> Any
```

Open a page and ask it something.

**Arguments**

- `url` (`str`): The page.
- `js` (`str`): An expression that gives JSON.

**Returns**

- `Any`: The answer, or None.

## _web

```python
_web(url: str) -> bool
```

Whether an address is one of the web.

**Arguments**

- `url` (`str`): The address.

**Returns**

- `bool`: True for http and https with a host.
