# core/phone_actions.py

[Source](../../../core/phone_actions.py) · [Index](../README.md)

What a phone can do for you when you ask it by voice: call, text, open an app, find the way, play something, set an alarm.

The hub works out what you mean; the phone carries it out. Each action holds the details for Hestia's Android app and, where
one exists, a link that any phone can open (``tel:``, ``sms:``, a map), which is what the web page and an iPhone shortcut use.

## _call

```python
_call(m: re.Match) -> Optional[dict]
```

Read whom to call, unless the words mean something else.

**Arguments**

- `m` (`re.Match`): The match.

**Returns**

- `Optional[dict]`: The action.

## _text

```python
_text(m: re.Match) -> Optional[dict]
```

A text or WhatsApp message.

**Arguments**

- `m` (`re.Match`): The match.

**Returns**

- `Optional[dict]`: The action.

## _go

```python
_go(m: re.Match) -> Optional[dict]
```

Directions.

**Arguments**

- `m` (`re.Match`): The match.

**Returns**

- `Optional[dict]`: The action.

## _open

```python
_open(m: re.Match) -> Optional[dict]
```

An app.

**Arguments**

- `m` (`re.Match`): The match.

**Returns**

- `Optional[dict]`: The action.

## _play

```python
_play(m: re.Match) -> Optional[dict]
```

Music or a video.

**Arguments**

- `m` (`re.Match`): The match.

**Returns**

- `Optional[dict]`: The action.

## _alarm

```python
_alarm(m: re.Match) -> Optional[dict]
```

Read the time and label of an alarm.

**Arguments**

- `m` (`re.Match`): The match.

**Returns**

- `Optional[dict]`: The action.

## _timer

```python
_timer(m: re.Match) -> Optional[dict]
```

Read the length of a timer; None when it is zero or over a day.

**Arguments**

- `m` (`re.Match`): The match.

**Returns**

- `Optional[dict]`: The action.

## read

```python
read(text: str, can: frozenset) -> Optional[dict]
```

What a sentence asks the phone to do.

**Arguments**

- `text` (`str`): The request.
- `can` (`frozenset`): What this phone can do.

**Returns**

- `Optional[dict]`: The action, or None when it isn't for the phone.

## read_all

```python
read_all(text: str, can: frozenset) -> list[dict]
```

What a sentence asks the phone to do, also when it asks for several things.

**Arguments**

- `text` (`str`): Such as "open youtube and turn on the torch".
- `can` (`frozenset`): What this phone can do.

**Returns**

- `list[dict]`: The actions; empty unless every part is one for the phone.

## digits

```python
digits(number: str) -> str
```

A number for a link.

**Arguments**

- `number` (`str`): As written.

**Returns**

- `str`: Digits, with the plus sign in front if there was one.

## with_number

```python
with_number(a: dict, number: str) -> dict
```

Add the number of whoever is called or texted, and the link for it.

**Arguments**

- `a` (`dict`): The action.
- `number` (`str`): The phone number.

**Returns**

- `dict`: The completed action.
