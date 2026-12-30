# core/politeness.py

[Source](../../../core/politeness.py) · [Index](../README.md)

Takes the courtesies off a request, so that "Hey Hestia, could you please check my email, thanks" is understood exactly
like "check my email".

Every module recognises requests by their first and last words. Without this, a greeting or a "please" sent a known
request to the language model, or made small talk of it. Words that belong to the request stay: what you dictate after a
colon or in quotes, "how do you say please", and "can you swim".

## bare

```python
bare(text: str) -> str
```

A request without greeting, name, "please", "can you" and thanks.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `str`: What is left; the text itself when nothing would be.

## looser

```python
looser(text: str) -> list[str]
```

Shorter readings of a request, for when it isn't known as it stands: without "yaar", "for me", "right now" and the like.

These words can belong to a request ("what's playing now"), so a reading counts only when an ability knows it.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `list[str]`: The readings, the longest first; none when there is nothing to take off.
