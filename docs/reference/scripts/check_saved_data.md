# scripts/check_saved_data.py

[Source](../../../scripts/check_saved_data.py) · [Index](../README.md)

Find entries that earlier versions saved wrongly, and optionally repair them.

    python scripts/check_saved_data.py            # report only; changes nothing
    python scripts/check_saved_data.py --apply    # back up each database, then repair

Repairs (only where your own words are stored, so nothing is guessed):

* workouts saved as "general, 30 min" although you said "5k run, 28 minutes"
* moods that include the command ("log my mood: tired but okay")
* investments named after the request ("track bitcoin's price")

Listed for you to check, never changed: goals due on the last day of a month
("August 20th" used to become 31 August), goals with steps, and permissions that
differ from the default. Stop Hestia before using ``--apply``.

## _rows

```python
_rows(path: Path, sql: str) -> list[sqlite3.Row]
```

Read rows from a database, opened read-only.

**Arguments**

- `path` (`Path`): The database file.
- `sql` (`str`): The query.

**Returns**

- `list[sqlite3.Row]`: The rows; empty when the file or table doesn't exist.

## find_repairs

```python
find_repairs(data: Path) -> list[dict]
```

Entries that can be repaired from your own stored words.

**Arguments**

- `data` (`Path`): Hestia's data folder.

**Returns**

- `list[dict]`: ``db``, ``sql``, ``args`` and a readable ``what`` for each.

## find_reviews

```python
find_reviews(data: Path) -> list[str]
```

Things worth a look that can't be repaired safely.

**Arguments**

- `data` (`Path`): Hestia's data folder.

**Returns**

- `list[str]`: One line each.

## main

```python
main(argv: Optional[Sequence[str]]=None) -> int
```

Report, and with ``--apply`` repair, wrongly saved entries.

**Arguments**

- `argv` (`Optional[Sequence[str]]`): Command-line arguments. Optional.

**Returns**

- `int`: 0.
