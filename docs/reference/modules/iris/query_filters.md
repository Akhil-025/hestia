# modules/iris/query_filters.py

[Source](../../../../modules/iris/query_filters.py) · [Index](../../README.md)

Pulls EXIF-style filters out of a photo search phrase: "photos taken in
March 2024", "pictures shot on my iPhone", "geotagged photos from last week".
What is left over is the caption/tag/semantic part of the query. Place names
("taken in Paris") are NOT resolved - that needs reverse geocoding, so they stay
in the text part and match captions as before.

## PhotoQuery

```python
class PhotoQuery
```

Photo query record.

### PhotoQuery.active

```python
active() -> bool
```

Whether the search is limited in any way.

**Returns**

- `bool`: True if the search is limited in any way, otherwise False.

## parse_photo_query

```python
parse_photo_query(query: str, today: Optional[date]=None) -> PhotoQuery
```

Take date, camera and place out of a photo search.

**Arguments**

- `query` (`str`): The user's query.
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `PhotoQuery`: The parsed photo query.
