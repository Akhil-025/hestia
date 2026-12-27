# modules/prometheus/site.py

[Source](../../../../modules/prometheus/site.py) · [Index](../../README.md)

Is a site up, how fast does it answer and how long is its certificate good for.

## normalise_url

```python
normalise_url(raw: str) -> str
```

Complete an address that was typed without ``https``.

**Arguments**

- `raw` (`str`): The address as it was typed.

**Returns**

- `str`: The cleaned url.

## tls_expiry

```python
tls_expiry(host: str, port: int=443, timeout: float=5.0) -> Optional[datetime]
```

When the certificate served by host expires (UTC), or None if it can't be read.

**Arguments**

- `host` (`str`): Host name or address.
- `port` (`int`): TCP port. Defaults to ``443``.
- `timeout` (`float`): Timeout in seconds. Defaults to ``5.0``.

**Returns**

- `Optional[datetime]`: When the certificate served by host expires (UTC), or None if it can't
  be read.

## check

```python
check(url: str, *, get: Optional[Callable]=None, cert: Optional[Callable]=None, timeout: float=10.0) -> dict
```

Fetch a URL once. *get* defaults to requests.get; *cert* to tls_expiry (both injectable for tests).

**Arguments**

- `url` (`str`): URL to fetch or open.
- `get` (`Optional[Callable]`): *get* defaults to requests.get; *cert* to tls_expiry (both injectable for
  tests).
- `cert` (`Optional[Callable]`): *get* defaults to requests.get; *cert* to tls_expiry (both injectable for
  tests).
- `timeout` (`float`): Timeout in seconds. Defaults to ``10.0``.

**Returns**

- `dict`: The site check.

## format_check

```python
format_check(r: dict) -> str
```

Write how a site is doing.

**Arguments**

- `r` (`dict`): The result.

**Returns**

- `str`: The formatted site.
