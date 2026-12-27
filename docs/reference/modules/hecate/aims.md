# modules/hecate/aims.py

[Source](../../../../modules/hecate/aims.py) · [Index](../../README.md)

What you are after: Hecate reads a request that needs more than one module and works out the kind of outcome, the subject, the limits,
what it silently requires (a decision needs the money and the time it takes, also when you mention neither) and what has to be made.

## Aim

```python
class Aim
```

What a request is after.

### Aim.open_to_web

```python
open_to_web() -> bool
```

Whether the subject may be sent to a search engine.

**Returns**

- `bool`: False when it sounds like yours.

## clean

```python
clean(text: str) -> str
```

A request without greeting and closing marks.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `str`: The rest.

## split

```python
split(text: str) -> list[str]
```

Three or more requests in one sentence.

**Arguments**

- `text` (`str`): Such as "check the weather, read my agenda and tell me what to pack".

**Returns**

- `list[str]`: The requests; empty when it isn't so.

## _tidy

```python
_tidy(topic: str) -> str
```

A subject without what surrounds it.

**Arguments**

- `topic` (`str`): As found.

**Returns**

- `str`: The subject.

## find

```python
find(text: str) -> tuple[str, re.Match] | None
```

The kind of joint outcome that a request names.

**Arguments**

- `text` (`str`): The request, cleaned.

**Returns**

- `tuple[str, re.Match] | None`: The kind and the match.

## named

```python
named(text: str) -> str
```

The goal, when you ask for the whole team.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `str`: The goal, or empty.

## understand

```python
understand(text: str) -> Aim
```

Work out what a request is after.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Aim`: The outcome with everything it needs.

## menu

```python
menu() -> str
```

The strengths, for a language model that plans.

**Returns**

- `str`: One line each.
