# modules/hestia/phone_data_skills.py

[Source](../../../../modules/hestia/phone_data_skills.py) · [Index](../../README.md)

What your phone measured, in words: screen time, time in an app, unlocks, steps and the rest of the day, and "sync my phone".
The figures come from the Android app (``companion/android``) and are kept by ``core/devices.py``.

## _span

```python
_span(words: str, today: date) -> tuple[date, date, str]
```

The days some words mean.

**Arguments**

- `words` (`str`): Such as "this week"; today when empty.
- `today` (`date`): The day that counts as today.

**Returns**

- `tuple[date, date, str]`: First and last day, and how to say it.

## span_of

```python
span_of(minutes: float) -> str
```

Minutes in words.

**Arguments**

- `minutes` (`float`): How many minutes.

**Returns**

- `str`: Such as ``2 h 15 min``.

## _phone

```python
_phone(core: Any, need: str='') -> tuple[Any, Any]
```

The hub and the phone that sends its data.

**Arguments**

- `core` (`Any`): Hestia's core module.
- `need` (`str`): What the question is about, for the explanation. Defaults to ``''``.

**Returns**

- `tuple[Any, Any]`: The hub and the device.

**Raises**

- `ValueError`: When no phone sends anything.

## usage

```python
usage(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Screen time, the time in one app, or how often the phone was unlocked.

Say, for example: "what is my screen time today" or "how long was I on my phone today".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): What and when.

**Returns**

- `tuple[str, dict]`: The answer.

**Raises**

- `ValueError`: When the phone doesn't send it.

## day

```python
day(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Everything the phone measured.

Say, for example: "show my phone data" or "how many steps did I take today".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``when``.

**Returns**

- `tuple[str, dict]`: The figures.

## sync

```python
sync(core: Any, text: str, m: dict) -> str
```

Ask the phone to send its data now.

Say, for example: "sync my phone".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Nothing.

**Returns**

- `str`: How it went.

**Raises**

- `ValueError`: When no phone can be asked.

## dashboard

```python
dashboard(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Where the command centre is.

Say, for example: "open the command centre".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Nothing.

**Returns**

- `tuple[str, dict]`: The address.
