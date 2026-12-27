# modules/orpheus/skills.py

[Source](../../../../modules/orpheus/skills.py) · [Index](../../README.md)

Orpheus's deeper craft tools: the metre of your verse, rhymes by sound, and the shape of a story from scene to scene.
Sounds come from the CMU Pronouncing Dictionary when the small ``pronouncing`` package is installed; without it,
stresses are estimated from spelling.

## _dictionary

```python
_dictionary() -> Optional[Any]
```

The pronouncing dictionary.

**Returns**

- `Optional[Any]`: The package, or None when it isn't installed.

## stresses

```python
stresses(word: str) -> list[str]
```

The ways a word can be stressed; "x" is a syllable that can go either way.

**Arguments**

- `word` (`str`): The word.

**Returns**

- `list[str]`: Patterns such as "10" for "table".

## scan

```python
scan(line: str) -> list[str]
```

Every likely stress pattern of a line.

**Arguments**

- `line` (`str`): The line of the song.

**Returns**

- `list[str]`: Patterns.

## fit

```python
fit(pattern: str, foot: str) -> tuple[float, int]
```

How well a line keeps a metre.

**Arguments**

- `pattern` (`str`): Its stresses.
- `foot` (`str`): The foot, such as "01".

**Returns**

- `tuple[float, int]`: From 0 to 1, and the number of feet. A stress in the first foot may be turned round, and one extra
- weak syllable at the end is fine, as poets do.

## scan_meter

```python
scan_meter(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

The metre of a poem, line by line, and where it stumbles.

Say, for example: "scan the metre of my last poem".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): ``t``, the verse; your latest poem when empty.

**Returns**

- `tuple[str, dict]`: The reading.

## find_rhymes

```python
find_rhymes(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

Rhymes by sound, near rhymes, and which of them you have already used.

Say, for example: "what rhymes with ocean".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): ``w``, the word.

**Returns**

- `tuple[str, dict]`: The rhymes by number of syllables.

## _common_words

```python
_common_words() -> frozenset[str]
```

Everyday words, so that rhymes aren't surnames.

**Returns**

- `frozenset[str]`: The words in ``words.txt``.

## story_arc

```python
story_arc(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

How tension, pace, dialogue and characters run through a story.

Say, for example: "check the pacing of my last story".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): ``t``, the story, or ``f``, a file; your latest story when empty.

**Returns**

- `tuple[str, dict]`: The shape and what stands out.
