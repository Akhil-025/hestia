# core/hearing.py

[Source](../../../core/hearing.py) · [Index](../README.md)

Helps the speech model understand you: evens out the loudness, tells it the names you use before it listens, judges how sure it was,
and puts right the words that it always hears wrongly. Everything here stays on this computer.

## level

```python
level(audio: np.ndarray) -> np.ndarray
```

The sound at an even loudness, so that a soft voice or a distant microphone isn't too faint.

**Arguments**

- `audio` (`np.ndarray`): Samples between -1 and 1.

**Returns**

- `np.ndarray`: The same sound, centred and louder or softer. Near silence stays as it is, so that noise isn't blown up.

## refresh

```python
refresh() -> None
```

Ask again which names Hestia knows. A fault leaves the earlier ones.

## names

```python
names() -> list[str]
```

The names to have ready, the people first.

**Returns**

- `list[str]`: At most ``MOST``.

## prompt

```python
prompt(language: Optional[str]) -> Optional[str]
```

What the speech model reads before it listens.

**Arguments**

- `language` (`Optional[str]`): The code of the language.

**Returns**

- `Optional[str]`: A sentence with the names; None for languages other than English and Hindi.

## echo

```python
echo(text: str, given: Optional[str]) -> bool
```

Whether the model only repeated the names it was given, which happens when nobody spoke.

**Arguments**

- `text` (`str`): What it wrote.
- `given` (`Optional[str]`): What it was given.

**Returns**

- `bool`: True for three or more names in the same order. "Open WhatsApp" is a request, not an echo.

## looping

```python
looping(text: str) -> bool
```

Whether the model got stuck and wrote the same words again and again, as it does over noise.

**Arguments**

- `text` (`str`): What it wrote.

**Returns**

- `bool`: True when three or more words in a row come four times after each other. "No no no no" is something people say.

## faint

```python
faint(audio: np.ndarray, rate: int=16000) -> bool
```

Whether a recording holds no voice: nothing in it is clearly louder than its own quietest parts.

**Arguments**

- `audio` (`np.ndarray`): Samples between -1 and 1, as they were recorded.
- `rate` (`int`): Samples in a second. Defaults to ``16000``.

**Returns**

- `bool`: True for silence and even noise; False when unsure, or when it is too short to tell.

## _plain

```python
_plain(text: str) -> str
```

Words only, in small letters.

**Arguments**

- `text` (`str`): Any text.

**Returns**

- `str`: The words with single spaces.

## _number

```python
_number(value: Any, other: float) -> float
```

A number from a segment.

**Arguments**

- `value` (`Any`): What was there.
- `other` (`float`): What to use when it isn't a number.

**Returns**

- `float`: The number.

## sureness

```python
sureness(segments: Iterable) -> Optional[float]
```

How sure the speech model was.

**Arguments**

- `segments` (`Iterable`): What it gave.

**Returns**

- `Optional[float]`: 0 is certain, below ``UNSURE`` is a guess; None when it didn't say.

## spoken_parts

```python
spoken_parts(segments: Iterable) -> list
```

The segments in which somebody really spoke.

**Arguments**

- `segments` (`Iterable`): What the model gave.

**Returns**

- `list`: Without those it made up over silence or noise.

## sound

```python
sound(word: str) -> str
```

How a name sounds, whichever way it is spelt: Priya and Preeya, Vikram and Wikram, Sneha and Snehaa are the same.

**Arguments**

- `word` (`str`): The word.

**Returns**

- `str`: A key for comparing.

## taught

```python
taught() -> dict[str, str]
```

What you taught her.

**Returns**

- `dict[str, str]`: The words as she hears them, with the words you mean.

## teach

```python
teach(heard: str, meant: Optional[str]) -> bool
```

Remember that some words mean others, or forget it.

**Arguments**

- `heard` (`str`): What she hears.
- `meant` (`Optional[str]`): What you mean; None forgets it.

**Returns**

- `bool`: Whether something changed.

**Raises**

- `ValueError`: When the words can't be used for this.
- `OSError`: When it can't be saved.

## correct

```python
correct(text: str) -> str
```

The text with taught words replaced and the names of people you know spelt as you spell them.

Only a name that sounds the same is changed. "Rohit" never becomes "Mohit", because a message to the wrong person is worse than a question.

**Arguments**

- `text` (`str`): What was understood.

**Returns**

- `str`: The corrected text.
