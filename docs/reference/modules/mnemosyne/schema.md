# modules/mnemosyne/schema.py

[Source](../../../../modules/mnemosyne/schema.py) · [Index](../../README.md)

Defines the SQLite schema for Mnemosyne using only the sqlite3 standard library.

## init_db

```python
init_db(db_path: str)
```

Initializes the database at db_path with the Mnemosyne schema.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file.

## _migrate_facts_columns

```python
_migrate_facts_columns(conn: sqlite3.Connection) -> None
```

Add newer columns to an older table of facts.

**Arguments**

- `conn` (`sqlite3.Connection`): Open database connection.

## _migrate_reminders_columns

```python
_migrate_reminders_columns(conn: sqlite3.Connection) -> None
```

Add newer columns to an older table of reminders.

**Arguments**

- `conn` (`sqlite3.Connection`): Open database connection.
