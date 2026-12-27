# scripts/check_ieee.py

[Source](../../../scripts/check_ieee.py) · [Index](../README.md)

scripts/check_ieee.py - one-time live check of the IEEE Xplore paper source.

Makes ONE Metadata Search call (it costs one of your 200 calls/day), then tells
you:
  * whether the key works (and the HTTP status if not),
  * which of the response fields Hestia's parser relies on are really present,
  * how many papers the parser extracted from it.

``--save-fixture PATH`` writes the raw JSON response (the key is not part of
the response body) so it can be added to the tests exactly as IEEE sent it.

The key is read from IEEE_API_KEY (environment or .env) and is never printed.

    python scripts/check_ieee.py
    python scripts/check_ieee.py --query "graph neural networks" --save-fixture ieee_sample.json

Exit code 0 only if the call succeeded AND at least one paper was parsed.

## _default_fetch

```python
_default_fetch(url: str) -> tuple[int, str]
```

Fetch an address with its status.

**Arguments**

- `url` (`str`): URL to fetch or open.

**Returns**

- `tuple[int, str]`: In this order: ``resp.status_code`` and ``resp.text``.

## main

```python
main(argv: Optional[list[str]]=None, fetch: Optional[Callable[[str], tuple[int, str]]]=None, out=print) -> int
```

Check once whether the search of IEEE still works as expected.

**Arguments**

- `argv` (`Optional[list[str]]`): Command-line arguments (defaults to ``sys.argv``).
- `fetch` (`Optional[Callable[[str], tuple[int, str]]]`): Fetches an address; for tests. Optional.
- `out`: Where to write the output. Defaults to ``print``.

**Returns**

- `int`: What was found.
