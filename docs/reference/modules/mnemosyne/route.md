# modules/mnemosyne/route.py

[Source](../../../../modules/mnemosyne/route.py) · [Index](../../README.md)

Recognises, without a language model, requests about what you told Hestia.

Whether "what's my test city" is about memory can't be seen from its words: it is when a fact called "test city" exists.
So this looks into the store, and leaves everything it finds nothing for to the usual understanding.

## personal_route

```python
personal_route(text: str, db: Any) -> Optional[dict[str, Any]]
```

The intent for a request about a fact or note that exists.

**Arguments**

- `text` (`str`): The request.
- `db` (`Any`): Mnemosyne's database.

**Returns**

- `Optional[dict[str, Any]]`: ``intent`` and ``entities``, or None when it isn't about something stored.
