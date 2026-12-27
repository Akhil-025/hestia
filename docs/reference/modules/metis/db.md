# modules/metis/db.py

[Source](../../../../modules/metis/db.py) · [Index](../../README.md)

What Metis wrote and corrected, and how you write (SQLite).

## MetisDB

```python
class MetisDB
```

Persistence for Metis writing-assistant output.

Schema mirrors modules/orpheus/db.py's `creations` table (same
type/title/content/metadata/logged_at shape) so the two modules stay
consistent, but adds `input_chars`/`output_chars` columns so
`writing_stats` can report real throughput numbers instead of
re-deriving them from `content` (which only ever stores the *output*,
never the original input text — we deliberately never persist raw
user input verbatim beyond a short preview, see `save()`).

### MetisDB.__init__

```python
__init__(db_path: str)
```

Initialise the ``MetisDB``.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file.

### MetisDB._init_schema

```python
_init_schema()
```

Create the tables that don't exist yet.

### MetisDB.save

```python
save(type_: str, content: str, title: str='', input_preview: str='', input_chars: int=0, output_chars: int=0, metadata: str='') -> int
```

Save a piece of work.

**Arguments**

- `type_` (`str`): Which kind it is.
- `content` (`str`): Content to work on.
- `title` (`str`): Title text. Defaults to ``''``.
- `input_preview` (`str`): The first words of your text. Defaults to ``''``.
- `input_chars` (`int`): How long your text was, in characters. Defaults to ``0``.
- `output_chars` (`int`): How long the result is, in characters. Defaults to ``0``.
- `metadata` (`str`): More about the work, as JSON. Defaults to ``''``.

**Returns**

- `int`: The number of the new entry.

### MetisDB.get_recent

```python
get_recent(type_: str, limit: int=10) -> list[dict]
```

The latest texts of one kind.

**Arguments**

- `type_` (`str`): Which kind it is.
- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `list[dict]`: The latest texts of one kind.

### MetisDB.get_all

```python
get_all(limit: int=50) -> list[dict]
```

The latest texts of every kind.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``50``.

**Returns**

- `list[dict]`: The latest texts of every kind.

### MetisDB.get_item

```python
get_item(item_id: int) -> dict | None
```

Read one text.

**Arguments**

- `item_id` (`int`): Identifier of the item.

**Returns**

- `dict | None`: One text.

### MetisDB.get_latest

```python
get_latest(type_: str) -> dict | None
```

Newest item of *type_* (id breaks same-second ties).

**Arguments**

- `type_` (`str`): Which kind it is.

**Returns**

- `dict | None`: Newest item of *type_* (id breaks same-second ties).

### MetisDB.add_style_sample

```python
add_style_sample(text: str, label: str='', word_count: int=0) -> int
```

Save a piece of your own writing to learn from.

**Arguments**

- `text` (`str`): The text to work on.
- `label` (`str`): Label text. Defaults to ``''``.
- `word_count` (`int`): How many words it has. Defaults to ``0``.

**Returns**

- `int`: The number of the new entry.

### MetisDB.get_style_samples

```python
get_style_samples(limit: int=200) -> list[dict]
```

Samples oldest-first, so a profile rebuild is order-stable.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``200``.

**Returns**

- `list[dict]`: Samples oldest-first, so a profile rebuild is order-stable.

### MetisDB.save_style_profile

```python
save_style_profile(profile_json: str, sample_count: int) -> None
```

Save what was learned about your style.

**Arguments**

- `profile_json` (`str`): How you write, as JSON.
- `sample_count` (`int`): How many of your texts were read.

### MetisDB.get_style_profile

```python
get_style_profile() -> dict | None
```

What is known about your style.

**Returns**

- `dict | None`: What is known about your style.

### MetisDB.clear_style

```python
clear_style() -> int
```

Delete every sample and the profile. Returns samples removed.

**Returns**

- `int`: The number.

### MetisDB.get_stats

```python
get_stats() -> dict
```

Aggregate counts and character throughput, grouped by type, plus
an overall total. Used by the `writing_stats` intent.

**Returns**

- `dict`: A dictionary with ``by_type`` and ``total``.
