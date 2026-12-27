# core/safe_sqlite.py

[Source](../../../core/safe_sqlite.py) · [Index](../README.md)

A sqlite3 connection that several threads can share.

Hestia's stores each keep one connection open and use it from more than one
thread (chat, the heartbeat, the web UI, the Telegram bot). ``sqlite3`` allows
that with ``check_same_thread=False`` but leaves the locking to the caller, and
two threads running the same SELECT share one cached statement: one thread can
then be handed the other's row, no row, or an ``InterfaceError``.

``SafeConnection`` does the locking in one place:

* a statement runs, and its rows are read, as one step nothing can interrupt;
* a ``with conn:`` block (a transaction) keeps other threads out until it ends.

Use it by passing ``factory=SafeConnection`` to ``sqlite3.connect``. Lock order
is always the store's own ``_lock`` first and this one second.

## SafeCursor

```python
class SafeCursor(sqlite3.Cursor)
```

A cursor that reads all its rows while it holds the connection's lock.

### SafeCursor.__init__

```python
__init__(connection: 'SafeConnection') -> None
```

Bind to a connection.

**Arguments**

- `connection` (`SafeConnection`): The connection that owns this cursor.

### SafeCursor._run

```python
_run(method: Any, *args: Any) -> 'SafeCursor'
```

Run one statement and read its rows under the lock.

**Arguments**

- `method` (`Any`): The sqlite3 method to call.
- `*args` (`Any`): Its arguments.

**Returns**

- `SafeCursor`: This cursor.

### SafeCursor.execute

```python
execute(sql: str, parameters: Any=()) -> 'SafeCursor'
```

Run a statement.

**Arguments**

- `sql` (`str`): The command for the database.
- `parameters` (`Any`): Values for its placeholders. Defaults to ``()``.

**Returns**

- `SafeCursor`: This cursor.

### SafeCursor.executemany

```python
executemany(sql: str, parameters: Any) -> 'SafeCursor'
```

Run a statement once per row of parameters.

**Arguments**

- `sql` (`str`): The command for the database.
- `parameters` (`Any`): One set of values per run.

**Returns**

- `SafeCursor`: This cursor.

### SafeCursor.executescript

```python
executescript(script: str) -> 'SafeCursor'
```

Run several statements.

**Arguments**

- `script` (`str`): The SQL script.

**Returns**

- `SafeCursor`: This cursor.

### SafeCursor.fetchone

```python
fetchone() -> Any
```

Give the next row; None when there is none.

**Returns**

- `Any`: The row, or None when there are no more.

### SafeCursor.fetchmany

```python
fetchmany(size: Optional[int]=None) -> list
```

Return the next few rows.

**Arguments**

- `size` (`Optional[int]`): How many; ``arraysize`` when omitted.

**Returns**

- `list`: Up to *size* rows.

### SafeCursor.fetchall

```python
fetchall() -> list
```

Return every remaining row.

**Returns**

- `list`: The rows.

### SafeCursor.__iter__

```python
__iter__() -> Iterator
```

Iterate over the remaining rows.

**Returns**

- `Iterator`: This cursor.

### SafeCursor.__next__

```python
__next__() -> Any
```

Give the next row.

**Returns**

- `Any`: The row.

**Raises**

- `StopIteration`: When there are no more rows.

## SafeConnection

```python
class SafeConnection(sqlite3.Connection)
```

A connection whose statements and transactions are serialised across threads.

### SafeConnection.__init__

```python
__init__(*args: Any, **kwargs: Any) -> None
```

Open the connection.

**Arguments**

- `*args` (`Any`): As ``sqlite3.connect``.
- `**kwargs` (`Any`): As ``sqlite3.connect``.

### SafeConnection.cursor

```python
cursor(factory: Any=None) -> Any
```

Open a cursor that shares the connection's lock.

**Arguments**

- `factory` (`Any`): A cursor class; ``SafeCursor`` when omitted.

**Returns**

- `Any`: A cursor that shares the connection's lock.

### SafeConnection.execute

```python
execute(sql: str, parameters: Any=()) -> Any
```

Run a statement on a new cursor.

**Arguments**

- `sql` (`str`): The command for the database.
- `parameters` (`Any`): Values for its placeholders. Defaults to ``()``.

**Returns**

- `Any`: The cursor, with its rows already read.

### SafeConnection.executemany

```python
executemany(sql: str, parameters: Any) -> Any
```

Run a statement once per row of parameters, on a new cursor.

**Arguments**

- `sql` (`str`): The command for the database.
- `parameters` (`Any`): One set of values per run.

**Returns**

- `Any`: The cursor.

### SafeConnection.executescript

```python
executescript(script: str) -> Any
```

Run several statements on a new cursor.

**Arguments**

- `script` (`str`): The SQL script.

**Returns**

- `Any`: The cursor.

### SafeConnection.commit

```python
commit() -> None
```

Commit the open transaction.

### SafeConnection.rollback

```python
rollback() -> None
```

Roll back the open transaction.

### SafeConnection.close

```python
close() -> None
```

Close the connection once no other thread is using it.

### SafeConnection.__enter__

```python
__enter__() -> 'SafeConnection'
```

Start a transaction block that other threads wait for.

**Returns**

- `SafeConnection`: This connection.

### SafeConnection.__exit__

```python
__exit__(*exc: Any) -> Any
```

End the block: commit, or roll back after an error.

**Arguments**

- `*exc` (`Any`): The exception details, if one was raised.

**Returns**

- `Any`: False, so an error carries on up.
