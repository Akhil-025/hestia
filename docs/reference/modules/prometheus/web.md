# modules/prometheus/web.py

[Source](../../../../modules/prometheus/web.py) · [Index](../../README.md)

One careful way to fetch an address that came from you or from a page: only public addresses, every redirect checked again,
a limit on size and time. With it, small readers for HTML.

## Got

```python
class Got
```

What came back.

### Got.text

```python
text() -> str
```

The body as text.

**Returns**

- `str`: Decoded with the stated character set, or UTF-8.

### Got.is_html

```python
is_html() -> bool
```

Whether it is a web page.

**Returns**

- `bool`: True if so.

## address

```python
address(text: str, what: str='page') -> str
```

The web address in a sentence.

**Arguments**

- `text` (`str`): The sentence.
- `what` (`str`): What is asked for when there is none. Defaults to ``'page'``.

**Returns**

- `str`: It, with ``https://``.

**Raises**

- `ValueError`: When there is none or it isn't public.

## public

```python
public(url: str) -> str
```

The address if it is one on the public internet.

**Arguments**

- `url` (`str`): The address.

**Returns**

- `str`: It, cleaned.

**Raises**

- `ValueError`: When it is local, private or no address.

## load

```python
load(url: str, *, method: str='GET', largest: int=LARGEST, timeout: float=15, missing: bool=False, headers: Optional[dict]=None) -> Got
```

Fetch an address and follow its redirects, checking each.

**Arguments**

- `url` (`str`): The address.
- `method` (`str`): GET or HEAD. Defaults to ``'GET'``.
- `largest` (`int`): Most bytes to take.
- `timeout` (`float`): Seconds for each step. Defaults to 15.
- `missing` (`bool`): Whether an error status is an answer too. Defaults to ``False``.
- `headers` (`Optional[dict]`): More headers. Optional.

**Returns**

- `Got`: What came.

**Raises**

- `ValueError`: With a sentence, when it can't be had.

## tree

```python
tree(got: Got) -> Any
```

The page as a tree.

**Arguments**

- `got` (`Got`): A fetched page.

**Returns**

- `Any`: An lxml document with absolute links.

**Raises**

- `ValueError`: When it isn't a page.

## _charset

```python
_charset(got: Got) -> str
```

The character set of a page.

**Arguments**

- `got` (`Got`): The page.

**Returns**

- `str`: Such as ``utf-8``.

## host

```python
host(url: str) -> str
```

The name of a site without ``www.``.

**Arguments**

- `url` (`str`): The address.

**Returns**

- `str`: Such as ``example.com``.

## owner

```python
owner(name: str) -> str
```

The part of a host name that somebody registered.

**Arguments**

- `name` (`str`): Such as ``shop.example.co.in``.

**Returns**

- `str`: Such as ``example.co.in``.

## words

```python
words(el: Any, most: int=0) -> str
```

The text of an element on one line.

**Arguments**

- `el` (`Any`): The element.
- `most` (`int`): Most characters; 0 for all. Defaults to 0.

**Returns**

- `str`: The text.
