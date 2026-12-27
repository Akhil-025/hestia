# modules/orpheus/bible.py

[Source](../../../../modules/orpheus/bible.py) · [Index](../../README.md)

Story bibles and continuity. A story bible keeps what is true in one of your
stories: its characters, places, rules of the world and events, each as a
short fact ("Mira: captain of the Gull, green eyes, afraid of deep water").
The continuity check reads a draft against that bible and points out where
the draft disagrees with it, quoting both, so you can decide which is right.

Kept in ``bible.db`` next to Orpheus's database.

## _key

```python
_key(story: str) -> str
```

Normalise a story name.

**Arguments**

- `story` (`str`): The name.

**Returns**

- `str`: Lower-case, single-spaced.

## guess_kind

```python
guess_kind(subject: str, fact: str) -> str
```

Guess what a bible entry is about.

**Arguments**

- `subject` (`str`): What it's about.
- `fact` (`str`): The fact about the story.

**Returns**

- `str`: One of ``KINDS``.

## StoryBible

```python
class StoryBible
```

SQLite store of story bibles.

### StoryBible.__init__

```python
__init__(db_path: str | Path) -> None
```

Open (and create) the store.

**Arguments**

- `db_path` (`str | Path`): SQLite file, or ``:memory:``.

### StoryBible.add

```python
add(story: str, subject: str, fact: str, kind: Optional[str]=None) -> dict
```

Add a fact to a story's bible.

**Arguments**

- `story` (`str`): The name of the story.
- `subject` (`str`): Who or what it's about ("Mira").
- `fact` (`str`): The fact ("captain of the Gull, green eyes").
- `kind` (`Optional[str]`): One of ``KINDS``. Optional; guessed.

**Returns**

- `dict`: The entry.

### StoryBible.entries

```python
entries(story: str) -> list[dict]
```

Return a story's bible, grouped by kind then subject.

**Arguments**

- `story` (`str`): The name of the story.

**Returns**

- `list[dict]`: A story's bible.

### StoryBible.stories

```python
stories() -> list[str]
```

Return the stories that have a bible, most recently added to first.

**Returns**

- `list[str]`: Story names.

### StoryBible.find_story

```python
find_story(words: str) -> Optional[str]
```

The story a phrase names, or the most recent one when it names none.

**Arguments**

- `words` (`str`): What you said.

**Returns**

- `Optional[str]`: The story, or None when there are no bibles.

## parse_entry

```python
parse_entry(text: str) -> Optional[tuple[str, str, str]]
```

Read "add to the bible for Ash Kingdom: Mira is the captain and has green eyes".

**Arguments**

- `text` (`str`): What you said.

**Returns**

- `Optional[tuple[str, str, str]]`: ``(story, subject, fact)``, or None.

## check_continuity

```python
check_continuity(story: str, facts: list[dict], draft: str, llm_json: Callable[[str], Any]) -> list[dict]
```

Find where a draft contradicts the bible.

**Arguments**

- `story` (`str`): The name of the story.
- `facts` (`list[dict]`): Bible entries.
- `draft` (`str`): The draft text.
- `llm_json` (`Callable[[str], Any]`): Sends a prompt and returns parsed JSON.

**Returns**

- `list[dict]`: Issues with ``fact``, ``draft`` (quoted words that really appear in the draft) and ``why``.
