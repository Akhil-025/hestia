# core/cloud_gate.py

[Source](../../../core/cloud_gate.py) · [Index](../README.md)

The one door to language models on the internet. Whatever wants to go out passes here first, and the rule is: when in doubt, it stays.

``holds`` finds what belongs to you in a text: addresses, numbers, file paths, and everything Hestia knows by heart about you (names,
people, places, devices). ``core/free_models.py`` and the paid model refuse such a text, whoever asks. ``stays`` is stricter and is used
where Hestia herself decides to go out: only a question that stands on its own and is about the world passes.

What went out is written down, word for word, in ``data/hecate/cloud_sent.jsonl`` on this computer.

## _facts

```python
_facts() -> frozenset
```

What Hestia knows about you, as phrases to look for; read again every few seconds.

**Returns**

- `frozenset`: In small letters.

**Raises**

- `RuntimeError`: When it can't be read, so that nothing goes out unchecked.

## off

```python
off() -> bool
```

Whether you told Hestia to keep everything on this computer.

**Returns**

- `bool`: True if so, and also when the switch can't be read.

## agreed

```python
agreed() -> Iterator[None]
```

While this is open, a text that you saw and said yes to may go out.

**Yields**

- `None`: Nothing.

## guard

```python
guard(service: str, *parts: Any) -> None
```

The last look before something leaves, for every service that makes things out of words.

**Arguments**

- `service` (`str`): Its short name.
- `*parts` (`Any`): What would be sent; only texts of two words and more in it are looked at, not settings.

**Raises**

- `ValueError`: When the cloud is switched off, or a text holds something of yours and you didn't agree.

## refresh

```python
refresh() -> None
```

Read what is known again at the next question.

## phrases

```python
phrases(facts: Iterable[tuple[str, str]], names: Iterable[str]=()) -> set[str]
```

Which parts of what is remembered would give you away.

**Arguments**

- `facts` (`Iterable[tuple[str, str]]`): Name and value of each fact.
- `names` (`Iterable[str]`): People, contacts, devices. Optional.

**Returns**

- `set[str]`: Whole values, and single words where the fact is a name or a place. A common word such as a favourite colour isn't
  one, or no question about colours could be asked.

## marks

```python
marks() -> tuple
```

What private things look like, apart from what Hestia knows.

**Returns**

- `tuple`: A name and a pattern for each.

## mine

```python
mine() -> frozenset
```

What Hestia knows by heart about you, in small letters.

**Returns**

- `frozenset`: Names, places, facts.

## holds

```python
holds(text: str, besides: str='') -> str
```

What in a text belongs to you.

**Arguments**

- `text` (`str`): What would be sent.
- `besides` (`str`): What the receiver wrote itself, in small letters; the words in it don't count. Defaults to ``''``.

**Returns**

- `str`: Such as "an e-mail address"; "" when nothing was found.

## about_you

```python
about_you(text: str) -> bool
```

Whether a text tells something about you or somebody close to you.

**Arguments**

- `text` (`str`): Such as a rule you taught Hestia.

**Returns**

- `bool`: True if so, and for a name in the middle of a sentence, which could be anybody you know.

## stays

```python
stays(question: str, *, after: bool=False) -> str
```

Why a question is answered on this computer. Used where Hestia decides by herself, so doubt counts against going out.

**Arguments**

- `question` (`str`): Your words.
- `after` (`bool`): Whether the last answer came from there, so that a short question may lean on it. Defaults to ``False``.

**Returns**

- `str`: The reason, or "" when it may go out.

## note

```python
note(service: str, text: str) -> None
```

Write down what was sent, on this computer only.

**Arguments**

- `service` (`str`): Who got it.
- `text` (`str`): Exactly what was sent.

## sent

```python
sent(most: int=10) -> list[dict]
```

The latest texts that went out.

**Arguments**

- `most` (`int`): How many. Defaults to ``10``.

**Returns**

- `list[dict]`: ``at``, ``to`` and ``text``, newest first.
