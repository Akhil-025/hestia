# modules/mnemosyne/notes.py

[Source](../../../../modules/mnemosyne/notes.py) · [Index](../../README.md)

Notes, your name and named preferences: the parts of memory you ask for
directly ("take a note", "what are my notes", "call me Sam", "set my
location preference to Mumbai"). Notes can be listed or deleted by topic, and
every deletion waits for a yes.

These used to be answered by Hestia's core module, which reached into
Mnemosyne's database to do it. Mnemosyne owns notes and preferences, so the
handlers live here and Hestia only routes to them.

## note_topic

```python
note_topic(raw: str) -> str
```

The subject of "the note about X" or "my X note", or "" when none is named.

**Arguments**

- `raw` (`str`): The user's words.

**Returns**

- `str`: The topic, lower-cased.

## _matches_topic

```python
_matches_topic(content: str, topic: str) -> bool
```

Whether a note is about *topic*: the phrase itself, or all of its words.

**Arguments**

- `content` (`str`): The note.
- `topic` (`str`): The topic, lower-cased.

**Returns**

- `bool`: True if so.

## _note_text

```python
_note_text(response: str, query: str) -> str
```

A note's text, from the logged reply or (older rows) the logged query.

**Arguments**

- `response` (`str`): The logged reply.
- `query` (`str`): The logged query.

**Returns**

- `str`: A note's text, from the logged reply or (older rows) the logged query.

## NotesMixin

```python
class NotesMixin
```

Note, name and preference handlers for MnemosyneEngine (needs ``self.db`` and ``self.learn``).

### NotesMixin._dispatch_notes

```python
_dispatch_notes(intent: str, entities: dict, raw: str) -> dict
```

Answer one of ``NOTE_INTENTS``.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### NotesMixin._note_save_name

```python
_note_save_name(entities: dict) -> dict
```

Remember what to call you.

Say, for example: "my name is Akhil".

**Arguments**

- `entities` (`dict`): ``name``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### NotesMixin._note_take

```python
_note_take(entities: dict, raw: str) -> dict
```

Answer requests such as "ye note kar lo ki milk khatam ho gaya hai".

The note is not written here: the orchestrator logs every turn, and
that log (whose reply carries the parsed note after ``Note saved:``)
is where notes are read back from.

**Arguments**

- `entities` (`dict`): ``content``, ``text`` or ``task``.
- `raw` (`str`): The user's words, used when no entity was extracted.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### NotesMixin._note_list

```python
_note_list(entities: dict | None=None) -> dict
```

List your notes, most recent first, optionally only those about a topic.

Say, for example: "show my notes".

**Arguments**

- `entities` (`dict | None`): ``topic`` or ``query``. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### NotesMixin._note_delete

```python
_note_delete(entities: dict, raw: str) -> dict
```

Delete the note(s) you named, or every note when you asked for all of them; always after a yes.

Say, for example: "delete all my notes" or "clear my notes".

**Arguments**

- `entities` (`dict`): ``note_ids`` and ``_confirmed`` on the confirmed call.
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### NotesMixin._note_delete_all

```python
_note_delete_all(entities: dict) -> dict
```

Delete every saved note, after you confirm.

The first call only says how many would go and asks; the
orchestrator's confirmation brings the second, confirmed call.

**Arguments**

- `entities` (`dict`): ``_confirmed`` on the confirmed call.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### NotesMixin._note_set_preference

```python
_note_set_preference(entities: dict) -> dict
```

Remember a named preference ("set my location preference to Mumbai").

**Arguments**

- `entities` (`dict`): ``key`` and ``value``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.
