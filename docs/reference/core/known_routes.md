# core/known_routes.py

[Source](../../../core/known_routes.py) · [Index](../README.md)

Requests the local model kept sending to the wrong module, recognised by their
shape instead. Each rule comes from a logged misroute ("check my email" opened
the email templates, "critique this poem: ..." listed your personal facts).

Unlike config/intent_aliases.yaml these rules also pull out what was asked
about, so the text after "critique this poem:" reaches the module exactly as you
typed it. Every pattern matches the whole request, so an ordinary sentence that
merely contains the words still goes to the model.

## _rx

```python
_rx(body: str, flags: int=re.I | re.S) -> 're.Pattern[str]'
```

Compile a whole-request pattern.

**Arguments**

- `body` (`str`): The pattern between the polite opening and the closing punctuation.
- `flags` (`int`): Regex flags. Defaults to ``re.I | re.S``.

**Returns**

- `re.Pattern[str]`: The pattern.

## asks_for_action

```python
asks_for_action(text: str) -> bool
```

Whether a request wants something done or looked up, rather than a chat.

**Arguments**

- `text` (`str`): The user's words.

**Returns**

- `bool`: True if so.

## known_route

```python
known_route(text: str, valid_intents: Optional[Collection[str]]=None) -> Optional[dict[str, Any]]
```

The intent and entities for a request with a known shape, or None to let the model decide.

**Arguments**

- `text` (`str`): The user's words.
- `valid_intents` (`Optional[Collection[str]]`): Registered intents; a route to any other is ignored. Optional.

**Returns**

- `Optional[dict[str, Any]]`: ``intent`` and ``entities``.
