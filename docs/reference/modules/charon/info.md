# modules/charon/info.py

[Source](../../../../modules/charon/info.py) · [Index](../../README.md)

Facts about places, from free public sources that need no key. Every answer is kept, so it still works offline later,
and every answer says where it comes from.

* Open-Meteo: where a place is, its forecast, and its weather in past years
* Wikivoyage: what to see, getting around, customs, food
* The UK government's travel advice: safety warnings, entry rules, local laws
* The Passport Index dataset: whether a passport needs a visa
* OpenStreetMap: hotels, and places a wheelchair can enter

## LookupFailed

```python
class LookupFailed(RuntimeError)
```

A source couldn't be reached and nothing was saved earlier. The message is shown to the user.

## _get

```python
_get(url: str, timeout: float=15.0) -> bytes
```

Fetch an address.

**Arguments**

- `url` (`str`): The address.
- `timeout` (`float`): Seconds to wait. Defaults to ``15.0``.

**Returns**

- `bytes`: The page.

## km

```python
km(a: tuple[float, float], b: tuple[float, float]) -> float
```

Distance as the crow flies.

**Arguments**

- `a` (`tuple[float, float]`): Latitude and longitude.
- `b` (`tuple[float, float]`): Latitude and longitude.

**Returns**

- `float`: Kilometres.

## plain

```python
plain(wikitext: str) -> str
```

Wiki markup as plain sentences.

**Arguments**

- `wikitext` (`str`): The markup.

**Returns**

- `str`: The text.

## short

```python
short(text: str, most: int=700) -> str
```

The start of a text, cut at a sentence.

**Arguments**

- `text` (`str`): The text.
- `most` (`int`): Characters. Defaults to ``700``.

**Returns**

- `str`: The start.

## Info

```python
class Info
```

Looks things up, and remembers them.

### Info.__init__

```python
__init__(store: TripStore, get: Optional[Callable[[str], bytes]]=None) -> None
```

Create the lookup.

**Arguments**

- `store` (`TripStore`): Where answers are kept.
- `get` (`Optional[Callable[[str], bytes]]`): Fetches an address; for tests. Optional.

### Info._ask

```python
_ask(key: str, url: str, days: float, read: Callable[[bytes], Any]) -> tuple[Any, float]
```

Ask a source, or use the saved answer when it is fresh or the source can't be reached.

**Arguments**

- `key` (`str`): What is asked.
- `url` (`str`): Where.
- `days` (`float`): How long an answer stays fresh.
- `read` (`Callable[[bytes], Any]`): Turns the page into the answer.

**Returns**

- `tuple[Any, float]`: The answer, and when it was fetched.

**Raises**

- `LookupFailed`: If there is no answer, new or old.

### Info.place

```python
place(name: str) -> Optional[dict]
```

Where a place is.

**Arguments**

- `name` (`str`): The place.

**Returns**

- `Optional[dict]`: ``name``, ``lat``, ``lon``, ``country``, ``code`` and ``timezone``; None if there is no such place.

### Info.forecast

```python
forecast(p: dict) -> dict[str, dict]
```

The next sixteen days' weather.

**Arguments**

- `p` (`dict`): The place.

**Returns**

- `dict[str, dict]`: ISO day -> ``high``, ``low``, ``rain`` (mm) and ``chance`` (%).

### Info.climate

```python
climate(p: dict) -> dict[str, dict]
```

What each month is usually like, from the last three full years.

**Arguments**

- `p` (`dict`): The place.

**Returns**

- `dict[str, dict]`: "1" to "12" -> ``high``, ``low``, ``rain`` (mm a month) and ``wet`` (rainy days).

### Info.comfort

```python
comfort(c: dict) -> float
```

How pleasant a month is, from 0 to 100: warm but not hot days, few rainy ones.

**Arguments**

- `c` (`dict`): The month's averages.

**Returns**

- `float`: The score.

### Info.guide

```python
guide(name: str) -> Optional[dict[str, str]]
```

A Wikivoyage page by section, as markup.

**Arguments**

- `name` (`str`): The place.

**Returns**

- `Optional[dict[str, str]]`: Lower-case heading -> markup; None if there is no page.

### Info.section

```python
section(names: list[str], headings: tuple[str, ...]) -> Optional[tuple[str, str]]
```

The first of some sections found in the guides of a place or its country.

**Arguments**

- `names` (`list[str]`): Pages to try, best first.
- `headings` (`tuple[str, ...]`): Sections to try.

**Returns**

- `Optional[tuple[str, str]]`: Page name and plain text.

### Info.sights

```python
sights(name: str) -> list[dict]
```

Things to see and do, from the guide's listings.

**Arguments**

- `name` (`str`): The place.

**Returns**

- `list[dict]`: ``name``, ``about``, ``lat``, ``lon``, ``hours`` and ``price``; the ones with a position first.

### Info._listed

```python
_listed(name: str) -> list[dict]
```

The listings on one place's own page.

**Arguments**

- `name` (`str`): The place.

**Returns**

- `list[dict]`: As in ``sights``.

### Info.advice

```python
advice(country: str) -> Optional[dict]
```

The UK government's travel advice for a country. The safety part applies to any traveller; the entry rules are for British passports.

**Arguments**

- `country` (`str`): The name of the country.

**Returns**

- `Optional[dict]`: ``updated``, ``change``, ``alert`` and ``parts`` (title -> text); None if there is none.

### Info.visa

```python
visa(passport: str, code: str) -> Optional[tuple[str, str]]
```

Whether a passport needs a visa for a country.

**Arguments**

- `passport` (`str`): Two-letter code of the passport's country.
- `code` (`str`): Two-letter code of the destination.

**Returns**

- `Optional[tuple[str, str]]`: The rule in the dataset's words, and the day it was fetched; None when unknown.

### Info.nearby

```python
nearby(p: dict, what: str) -> list[dict]
```

Places on OpenStreetMap around a point.

**Arguments**

- `p` (`dict`): The place.
- `what` (`str`): ``hotel``, ``hostel`` or ``accessible``.

**Returns**

- `list[dict]`: ``name``, ``kind`` and ``stars``.

## shortest

```python
shortest(places: list[tuple[str, tuple[float, float]]], fixed_end: bool=False) -> list[int]
```

The order that visits every place with the least distance, starting from the first.

Exact up to eight places; above that, nearest-next improved by reversing stretches.

**Arguments**

- `places` (`list[tuple[str, tuple[float, float]]]`): Name and position.
- `fixed_end` (`bool`): Whether the last place must stay last. Defaults to ``False``.

**Returns**

- `list[int]`: Indexes in order.

## spread

```python
spread(sights: list[dict], room: list[int]) -> list[list[dict]]
```

Share sights out over days, evenly, so that each day stays in one area.

**Arguments**

- `sights` (`list[dict]`): The sights, best first.
- `room` (`list[int]`): How many fit on each day.

**Returns**

- `list[list[dict]]`: The sights of each day.

## days_between

```python
days_between(a: str, b: str) -> list[str]
```

Every day from one to another.

**Arguments**

- `a` (`str`): First ISO day.
- `b` (`str`): Last ISO day.

**Returns**

- `list[str]`: Every day from one to another.
