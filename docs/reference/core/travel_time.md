# core/travel_time.py

[Source](../../../core/travel_time.py) · [Index](../README.md)

Driving-time estimates between two place names, (flag
back-to-back calendar events that don't leave enough time to get between
them).

Providers (``hermes.travel.provider``):

  flat    (default) never calls out; ``estimate()`` returns ``None`` so the
          caller falls back to its flat allowance. Nothing leaves the machine.
  osrm    Nominatim (OpenStreetMap) to geocode each place, then the public
          OSRM demo server to route between them. No API key. Both are shared
          community services: results are cached and geocoding is throttled
          to one request a second, as Nominatim's usage policy asks. Driving
          only.
  google  Google Distance Matrix (needs ``hermes.travel.google_api_key``).

Choosing osrm or google sends your event locations to that service. That is
why the default is ``flat``.

Every failure returns ``None`` (never raises) so a flaky lookup degrades to
the flat allowance instead of breaking the schedule check.

Status: tested against a fake transport only; the real services were not
reachable from the build sandbox.

## _urllib_get_json

```python
_urllib_get_json(url: str, params: dict, headers: dict, timeout: float) -> Any
```

Fetch JSON from a web address.

**Arguments**

- `url` (`str`): URL to fetch or open.
- `params` (`dict`): The details to send along.
- `headers` (`dict`): What to send along with the request.
- `timeout` (`float`): Timeout in seconds.

**Returns**

- `Any`: The value of ``json.loads(resp.read().decode('utf-8'))``.

## TravelEstimate

```python
class TravelEstimate
```

Travel estimate record.

### TravelEstimate.to_dict

```python
to_dict() -> dict[str, Any]
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict[str, Any]`: The fields by name.

## _norm

```python
_norm(place: str) -> str
```

Write a place without capitals and double spaces.

**Arguments**

- `place` (`str`): The place.

**Returns**

- `str`: A place without capitals and double spaces.

## TravelTimeEstimator

```python
class TravelTimeEstimator
```

Travel time estimator.

### TravelTimeEstimator.__init__

```python
__init__(provider: str='flat', *, google_api_key: str='', user_agent: str='Hestia-assistant/1.0 (personal use)', get_json: Optional[GetJson]=None, sleep: Callable[[float], None]=time.sleep, clock: Callable[[], float]=time.monotonic) -> None
```

Initialise the ``TravelTimeEstimator``.

**Arguments**

- `provider` (`str`): Which provider to use. Defaults to ``'flat'``.
- `google_api_key` (`str`): Your key for Google Maps, if you have one. Defaults to ``''``.
- `user_agent` (`str`): How Hestia introduces herself to the service. Defaults to
  ``'Hestia-assistant/1.0 (personal use)'``.
- `get_json` (`Optional[GetJson]`): Fetches an address as JSON; for tests. Optional.
- `sleep` (`Callable[[float], None]`): Waits; for tests. Defaults to ``time.sleep``.
- `clock` (`Callable[[], float]`): Clock function returning the current time. Defaults to
  ``time.monotonic``.

### TravelTimeEstimator.enabled

```python
enabled() -> bool
```

Whether a route service is asked, not just a fixed estimate.

**Returns**

- `bool`: True if a route service is asked, not just a fixed estimate, otherwise False.

### TravelTimeEstimator.estimate

```python
estimate(origin: str, destination: str) -> Optional[TravelEstimate]
```

Driving minutes between two places, or ``None`` if unknown.

**Arguments**

- `origin` (`str`): Where you start.
- `destination` (`str`): Where you are going.

**Returns**

- `Optional[TravelEstimate]`: The computed value.

### TravelTimeEstimator._geocode

```python
_geocode(place: str) -> Optional[tuple[float, float]]
```

Find the coordinates of a place; each is asked once and slowly, as the service wants.

**Arguments**

- `place` (`str`): The place.

**Returns**

- `Optional[tuple[float, float]]`: The coordinates of a place.

### TravelTimeEstimator._osrm

```python
_osrm(o: str, d: str) -> Optional[TravelEstimate]
```

Ask OSRM, which is free, for the driving time.

**Arguments**

- `o` (`str`): Where you start.
- `d` (`str`): Where you are going, as east and north.

**Returns**

- `Optional[TravelEstimate]`: The ``TravelEstimate``. None when there is nothing to give.

### TravelTimeEstimator._google

```python
_google(o: str, d: str) -> Optional[TravelEstimate]
```

Ask Google for the driving time in present traffic.

**Arguments**

- `o` (`str`): Where you start.
- `d` (`str`): Where you are going.

**Returns**

- `Optional[TravelEstimate]`: The ``TravelEstimate``. None when there is nothing to give.
