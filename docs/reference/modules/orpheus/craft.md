# modules/orpheus/craft.py

[Source](../../../../modules/orpheus/craft.py) · [Index](../../README.md)

modules/orpheus/craft.py - writing craft tools that don't need a language model

* ``analyse_form(text)``: syllables per line, rhyme scheme (ABAB...), and which form it is closest to (haiku 5-7-5,
  limerick AABBA, a 14-line sonnet in Shakespearean or Petrarchan rhyme, a quatrain, a couplet, free verse), with
  the lines that break the form. Syllables are counted by a rule-based English counter with an exceptions list: it
  is right for most words and off by one on some (proper nouns, borrowed words), which the reply says.
* ``WritingLog``: words you wrote yourself, per day and project, a daily goal and a streak. Hestia's own drafts never
  count; only what you log.

Both are deterministic, so they work offline, cost nothing and give the same answer every time.

## count_syllables

```python
count_syllables(word: str) -> int
```

Syllables in one English word (rule-based; at least 1 for any word with a letter).

**Arguments**

- `word` (`str`): The word to work on.

**Returns**

- `int`: The computed syllables.

## line_syllables

```python
line_syllables(line: str) -> int
```

Count the syllables of a line.

**Arguments**

- `line` (`str`): One line of text.

**Returns**

- `int`: How many syllables of a line.

## _last_word

```python
_last_word(line: str) -> str
```

The last real word of a line, ignoring punctuation and quote marks after it (`beard!'` -> `beard`).

**Arguments**

- `line` (`str`): One line of text.

**Returns**

- `str`: The last real word of a line, ignoring punctuation and quote marks after it (`beard!'`
  -> `beard`).

## rhyme_key

```python
rhyme_key(word: str) -> str
```

The sound a word ends on, approximated from spelling: the last vowel sound and what follows it, with common
spellings of the same sound folded together ("-ight"/"-ite", "-ay"/"-ey", "-ee"/"-ea"). Past-tense "-ed" after
a sound that isn't t/d is read as a plain "d" ("feared" rhymes with "beard").

**Arguments**

- `word` (`str`): The word to work on.

**Returns**

- `str`: The sound a word ends on, approximated from spelling: the last vowel sound and what
  follows it, with common spellings of the same sound folded together ("-ight"/"-ite",
  "-ay"/"-ey", "-ee"/"-ea").

## rhymes

```python
rhymes(a: str, b: str) -> bool
```

Whether two words rhyme.

**Arguments**

- `a` (`str`): The first word.
- `b` (`str`): The second word.

**Returns**

- `bool`: True if two words rhyme, otherwise False.

## rhyme_scheme

```python
rhyme_scheme(lines: list[str]) -> str
```

Letters per line: lines whose last words rhyme share a letter (ABAB, AABBA...).

**Arguments**

- `lines` (`list[str]`): Lines of text.

**Returns**

- `str`: Letters per line: lines whose last words rhyme share a letter (ABAB, AABBA...).

## FormReport

```python
class FormReport
```

Form report record.

### FormReport.summary

```python
summary() -> str
```

Say the form, the syllables and what is wrong.

**Returns**

- `str`: The finished text.

## _stanzas_flat

```python
_stanzas_flat(text: str) -> list[str]
```

The lines that aren't empty.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[str]`: The lines that aren't empty.

## analyse_form

```python
analyse_form(text: str) -> FormReport
```

Find out which form a poem has and whether it keeps to it.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `FormReport`: The ``FormReport``.

## WritingLog

```python
class WritingLog
```

Words you wrote, by day and project, against an optional daily goal. Uses Orpheus's database connection.

### WritingLog.__init__

```python
__init__(conn: sqlite3.Connection, lock: Optional[threading.Lock]=None) -> None
```

Initialise the ``WritingLog``.

**Arguments**

- `conn` (`sqlite3.Connection`): Open database connection.
- `lock` (`Optional[threading.Lock]`): Keeps two writers apart. Optional.

### WritingLog.log

```python
log(words: int, day: date, project: str='') -> int
```

Note how many words you wrote.

**Arguments**

- `words` (`int`): Words to work on.
- `day` (`date`): The day to use.
- `project` (`str`): The project it belongs to. Defaults to ``''``.

**Returns**

- `int`: The number.

**Raises**

- `ValueError`: If ``not 0 < int(words) <= 100000``.

### WritingLog.words_on

```python
words_on(day: date) -> int
```

The words you wrote on a day.

**Arguments**

- `day` (`date`): The day to use.

**Returns**

- `int`: The words you wrote on a day.

### WritingLog.words_between

```python
words_between(start: date, end: date) -> int
```

The words you wrote in a period.

**Arguments**

- `start` (`date`): Start of the range.
- `end` (`date`): End of the range.

**Returns**

- `int`: The words you wrote in a period.

### WritingLog.by_project

```python
by_project(since: date) -> list[tuple[str, int]]
```

The words you wrote for each project.

**Arguments**

- `since` (`date`): Only from this time on.

**Returns**

- `list[tuple[str, int]]`: The words you wrote for each project.

### WritingLog.set_goal

```python
set_goal(words: Optional[int]) -> None
```

Set how many words a day you want to write.

**Arguments**

- `words` (`Optional[int]`): Words to work on.

### WritingLog.goal

```python
goal() -> Optional[int]
```

How many words a day you want to write.

**Returns**

- `Optional[int]`: How many words a day you want to write.

### WritingLog.streak

```python
streak(today: date) -> int
```

Consecutive days ending today (or yesterday, if today has nothing yet) that met the goal (or, with no
goal, had any words).

**Arguments**

- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `int`: Consecutive days ending today (or yesterday, if today has nothing yet) that met the
  goal (or, with no goal, had any words).
