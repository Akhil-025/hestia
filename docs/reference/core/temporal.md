# core/temporal.py

[Source](../../../core/temporal.py) · [Index](../README.md)

Temporal normaliser.

The NLU model regularly puts a whole phrase such as ``"tomorrow at 5pm"`` in
the ``time`` entity (or in ``date``), while consumers such as Hermes'
``_parse_datetime`` expect a *date word / ISO date* and a separate
``HH:MM`` / ``5pm`` time. This module splits those phrases into the two
fields consumers understand, and keeps Hermes' documented design of naive
local wall-clock times (no tzinfo is ever attached here).

Public API
----------
split_date_time(date_str, time_str, today=None) -> (date_str, time_str)
    Returns canonical strings: the date is ``"today"``, ``"tomorrow"`` or an
    ISO ``YYYY-MM-DD``; the time is ``"HH:MM"`` (24h). A part that could not
    be found is returned unchanged ('' stays '').  Never raises.

normalize_event_entities(entities, today=None) -> dict
    Returns a copy of *entities* with ``date`` / ``time`` normalised.

## _extract_time

```python
_extract_time(text: str) -> Tuple[Optional[str], str]
```

Return (HH:MM or None, text with the time phrase removed).

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Tuple[Optional[str], str]`: The parsed time.

## _extract_date

```python
_extract_date(text: str, today: date) -> Tuple[Optional[str], str]
```

Return (canonical date or None, text with the date phrase removed).

**Arguments**

- `text` (`str`): The text to work on.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `Tuple[Optional[str], str]`: The parsed date.

## split_date_time

```python
split_date_time(date_str: str='', time_str: str='', today: Optional[date]=None) -> Tuple[str, str]
```

Split combined phrases into canonical (date, time). Never raises.

**Arguments**

- `date_str` (`str`): The day as you said it. Defaults to ``''``.
- `time_str` (`str`): The time as you said it. Defaults to ``''``.
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `Tuple[str, str]`: In this order: ``d_in`` and ``t_in``.

## normalize_event_entities

```python
normalize_event_entities(entities: dict, today: Optional[date]=None) -> dict
```

Return a copy of *entities* with date/time split and canonicalised.

**Arguments**

- `entities` (`dict`): The details that were read out of the request.
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `dict`: The cleaned event entities.
