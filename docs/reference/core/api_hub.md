# core/api_hub.py

[Source](../../../core/api_hub.py) · [Index](../README.md)

One way to ask a free service on the internet. Which services there are, what their keys are called and what they may be asked
is in ``core/api_catalogue.py``; this file adds the key, keeps to the free limit, remembers answers for a while and turns
faults into sentences.

    from core import api_hub
    doc = api_hub.get("tmdb", "https://api.themoviedb.org/3/trending/all/week", {"language": "en-IN"}, ttl=3600)

* A key comes from ``.env`` (or the vault) and goes only to the hosts listed for its service. It is never in a log, an error or a reply.
* A service without its key raises ``ValueError`` with what to do, so an ability can say it or try the next service.
* The free amount per day and per minute is counted here, so a chatty afternoon can't use it up without a word.

## configure

```python
configure(config: Optional[dict]=None, vault: Any=None, usage_file: Optional[str]=None) -> None
```

Take the ``apis:`` section of the config and the vault.

**Arguments**

- `config` (`Optional[dict]`): ``off`` lists services never to be asked. Optional.
- `vault` (`Any`): Hestia's vault, asked for keys that aren't in ``.env``. Optional.
- `usage_file` (`Optional[str]`): Where the counts are kept. Optional.

## key

```python
key(name: str) -> str
```

A key, from ``.env`` or the vault.

**Arguments**

- `name` (`str`): Its name in ``.env``.

**Returns**

- `str`: The key, or "".

## service

```python
service(name: str) -> Service
```

A service by its short name.

**Arguments**

- `name` (`str`): Such as ``tmdb``.

**Returns**

- `Service`: The entry of the catalogue.

## ready

```python
ready(name: str) -> bool
```

Whether a service can be asked now: switched on, and its key is there.

**Arguments**

- `name` (`str`): The service.

**Returns**

- `bool`: True if so.

## need

```python
need(name: str) -> Service
```

The service, or a sentence saying what is missing.

**Arguments**

- `name` (`str`): The service.

**Returns**

- `Service`: The entry of the catalogue.

**Raises**

- `ValueError`: When it is switched off or has no key.

## _counts

```python
_counts() -> dict
```

Today's number of requests per service.

**Returns**

- `dict`: Service to count.

## used

```python
used(name: str) -> int
```

How often a service was asked today.

**Arguments**

- `name` (`str`): The service.

**Returns**

- `int`: The number of requests.

## _count

```python
_count(s: Service) -> None
```

Count one request, or refuse it when the free amount is used up.

**Arguments**

- `s` (`Service`): The service.

**Raises**

- `ValueError`: When today's or this minute's free requests are used up.

## spend

```python
spend(name: str) -> None
```

Count a request that other code sends itself, such as the older web search.

**Arguments**

- `name` (`str`): The service.

**Raises**

- `ValueError`: When it is switched off, has no key or its free amount is used up.

## _with_key

```python
_with_key(s: Service, params: dict, headers: dict) -> None
```

Put the key where the service wants it.

**Arguments**

- `s` (`Service`): The service.
- `params` (`dict`): Query values, changed in place.
- `headers` (`dict`): Headers, changed in place.

## allowed

```python
allowed(s: Service, url: str) -> bool
```

Whether an address belongs to a service.

**Arguments**

- `s` (`Service`): The service.
- `url` (`str`): The address.

**Returns**

- `bool`: True for https and one of its hosts.

## get

```python
get(name: str, url: str, params: Optional[dict]=None, *, ttl: float=600, kind: str='json', headers: Optional[dict]=None, body: Any=None, form: Optional[dict]=None, method: str='', missing: Any=None, timeout: float=_TIMEOUT, files: Optional[dict]=None, largest: int=_LARGEST, bare: bool=False) -> Any
```

Ask a service.

**Arguments**

- `name` (`str`): The service.
- `url` (`str`): An address on one of its hosts, without the key.
- `params` (`Optional[dict]`): Query values; those that are None are left out. Optional.
- `ttl` (`float`): Seconds an answer may be used again; 0 asks every time. Defaults to ``600``.
- `kind` (`str`): ``json``, ``text`` or ``bytes``. Defaults to ``'json'``.
- `headers` (`Optional[dict]`): More headers. Optional.
- `body` (`Any`): Sent as JSON, which makes it a POST. Optional.
- `form` (`Optional[dict]`): Sent as a form, which makes it a POST. Optional.
- `method` (`str`): Another method than GET or POST. Defaults to ``''``.
- `missing` (`Any`): What to return when the service doesn't know it (404 or an empty answer). Optional.
- `timeout` (`float`): Seconds. Defaults to 12.
- `files` (`Optional[dict]`): Files to hand in, which makes it a POST. Optional.
- `largest` (`int`): The most bytes of an answer. Defaults to 8 million.
- `bare` (`bool`): Leave the key out, for files on a host that doesn't need it. Defaults to ``False``.

**Returns**

- `Any`: The answer.

**Raises**

- `ValueError`: With a sentence, for everything that can go wrong.

## _plain

```python
_plain(exc: BaseException) -> Exception
```

An exception without its text, because that can hold the address with the key in it.

**Arguments**

- `exc` (`BaseException`): What was raised.

**Returns**

- `Exception`: Only its kind.

## _refusal

```python
_refusal(s: Service, code: int) -> str
```

What a status code means for you.

**Arguments**

- `s` (`Service`): The service.
- `code` (`int`): The status of the answer, such as 429.

**Returns**

- `str`: A sentence without its full stop.

## first

```python
first(*tries: tuple[str, Callable[[], Any]]) -> tuple[str, Any]
```

The first service that gives an answer.

**Arguments**

- `*tries` (`tuple[str, Callable[[], Any]]`): Services with a function each, the best first. An empty answer counts as none.

**Returns**

- `tuple[str, Any]`: The name of the service and its answer.

**Raises**

- `ValueError`: When none can answer, with the most useful reason.

## locate

```python
locate(place: str) -> tuple[str, float, float]
```

Where a town is, from Open-Meteo.

**Arguments**

- `place` (`str`): Its name.

**Returns**

- `tuple[str, float, float]`: Its name with the country, latitude and longitude.

**Raises**

- `ValueError`: When there is no such place.

## test

```python
test(name: str) -> tuple[bool, str]
```

Ask a service one small thing to see that it works.

**Arguments**

- `name` (`str`): The service.

**Returns**

- `tuple[bool, str]`: Whether it works, and a few words.

## overview

```python
overview() -> list[dict]
```

Every service with its state, without any key.

**Returns**

- `list[dict]`: ``id``, ``name``, ``group``, ``does``, ``state`` (``works without a key``, ``connected``, ``no key``, ``not set up``, ``off``), ``used``, ``per_day``.

## find

```python
find(text: str) -> Optional[Service]
```

The service a person means.

**Arguments**

- `text` (`str`): A name as spoken, such as "the movie database" or "NASA".

**Returns**

- `Optional[Service]`: The service, or None.
