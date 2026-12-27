# modules/mnemosyne/keys.py

[Source](../../../../modules/mnemosyne/keys.py) · [Index](../../README.md)

Canonical fact-key helpers.

## slugify_key

```python
slugify_key(key: str) -> str
```

Turn a fact's name into a short key.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `str`: The finished text.

## canonical_key

```python
canonical_key(key: str) -> str
```

user_name for any name alias; <relation>_name for relatives; else a slug.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `str`: The text.

## in_words

```python
in_words(key: str, value: str) -> str
```

One fact as you would say it: ``user_is_allergic_to_peanuts: yes`` is "you're allergic to peanuts".

**Arguments**

- `key` (`str`): The name under which it is stored.
- `value` (`str`): The value.

**Returns**

- `str`: The phrase.

## is_junk

```python
is_junk(key: str, value: str) -> bool
```

Entries like 'what: my name' / 'hi my name: akhil' that are parse debris.

**Arguments**

- `key` (`str`): Lookup key.
- `value` (`str`): The value to work on.

**Returns**

- `bool`: True for yes, False for no.

## fix_leading_typo

```python
fix_leading_typo(raw: str) -> str
```

Repair a mistyped first word ("remeber that ..."), as the router does before it picks this intent.

**Arguments**

- `raw` (`str`): The user's words.

**Returns**

- `str`: The text, unchanged unless its first word is a known slip.

## strip_trigger

```python
strip_trigger(raw: str) -> str
```

'Remember that my favourite colour is teal' -> 'my favourite colour is teal'.

**Arguments**

- `raw` (`str`): Your own words.

**Returns**

- `str`: The cleaned trigger.

## salvage_fact

```python
salvage_fact(raw: str) -> Optional[Tuple[str, str]]
```

'my sister's name is Priya' -> ('sister_name', 'Priya');
'make a note that I am vegetarian' -> ('user_is_vegetarian', 'yes');
'remember that I work as an engineer' -> ('job', 'engineer').

**Arguments**

- `raw` (`str`): Your own words.

**Returns**

- `Optional[Tuple[str, str]]`: The name of the fact and its value. None if ``'?' in (raw or
  '')`` or ``not m or '?' in raw``.
