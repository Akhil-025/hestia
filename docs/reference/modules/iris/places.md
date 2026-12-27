# modules/iris/places.py

[Source](../../../../modules/iris/places.py) · [Index](../../README.md)

Place names for photos with GPS: "photos from Goa", "pictures in Munnar last year".

Offline first: the ``reverse_geocoder`` package (bundled GeoNames data, nothing leaves the computer) if installed.
Otherwise, only when ``iris.places.online`` is turned on, OpenStreetMap's Nominatim is asked (one request a second,
results cached by ~1 km cell, so each place is asked once). Off by default: photo locations are private.

## Places

```python
class Places
```

Finds the name of the place where a photo was taken.

### Places.__init__

```python
__init__(db=None, online: bool=False, http_get: Optional[Callable]=None, user_agent: str='Hestia-Iris/1.0 (personal photo library)')
```

Initialise the ``Places``.

**Arguments**

- `db`: Database handle. Optional.
- `online` (`bool`): Whether the internet may be asked. Defaults to ``False``.
- `http_get` (`Optional[Callable]`): Fetches an address; for tests. Optional.
- `user_agent` (`str`): How Hestia introduces herself to the service.

### Places._offline

```python
_offline()
```

The list of places on this computer, if its package is installed.

**Returns**

- The list of places on this computer, if its package is installed.

### Places.available

```python
available() -> bool
```

Whether places can be named.

**Returns**

- `bool`: True if places can be named, otherwise False.

### Places._cell

```python
_cell(lat: float, lon: float) -> tuple
```

Round coordinates to about a kilometre, so that neighbours share a name.

**Arguments**

- `lat` (`float`): Latitude in degrees.
- `lon` (`float`): Longitude in degrees.

**Returns**

- `tuple`: The values, in a fixed order.

### Places.name

```python
name(lat: float, lon: float) -> Optional[str]
```

Name the place at a position, and remember it.

**Arguments**

- `lat` (`float`): Latitude in degrees.
- `lon` (`float`): Longitude in degrees.

**Returns**

- `Optional[str]`: The place at a position.

### Places._nominatim

```python
_nominatim(lat: float, lon: float) -> Optional[str]
```

Ask OpenStreetMap for the name of a place.

**Arguments**

- `lat` (`float`): Latitude in degrees.
- `lon` (`float`): Longitude in degrees.

**Returns**

- `Optional[str]`: The finished text. None if ``Exception`` is caught.
