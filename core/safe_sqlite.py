"""
core/safe_sqlite.py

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
"""
from __future__ import annotations

import sqlite3
import threading
from collections import deque
from typing import Any, Iterator, Optional


class SafeCursor(sqlite3.Cursor):
    """A cursor that reads all its rows while it holds the connection's lock."""

    def __init__(self, connection: "SafeConnection") -> None:
        """Bind to a connection.

        Args:
            connection (SafeConnection): The connection that owns this cursor.
        """
        super().__init__(connection)
        self._guard = connection.guard
        self._rows: deque = deque()

    def _run(self, method: Any, *args: Any) -> "SafeCursor":
        """Run one statement and read its rows under the lock.

        Args:
            method (Any): The sqlite3 method to call.
            *args (Any): Its arguments.

        Returns:
            SafeCursor: This cursor.
        """
        with self._guard:
            self._rows = deque()
            method(*args)
            if self.description is not None:
                self._rows = deque(super().fetchall())
        return self

    def execute(self, sql: str, parameters: Any = ()) -> "SafeCursor":
        """Run a statement.

        Args:
            sql (str): The command for the database.
            parameters (Any): Values for its placeholders. Defaults to ``()``.

        Returns:
            SafeCursor: This cursor.
        """
        return self._run(super().execute, sql, parameters)

    def executemany(self, sql: str, parameters: Any) -> "SafeCursor":
        """Run a statement once per row of parameters.

        Args:
            sql (str): The command for the database.
            parameters (Any): One set of values per run.

        Returns:
            SafeCursor: This cursor.
        """
        return self._run(super().executemany, sql, parameters)

    def executescript(self, script: str) -> "SafeCursor":
        """Run several statements.

        Args:
            script (str): The SQL script.

        Returns:
            SafeCursor: This cursor.
        """
        return self._run(super().executescript, script)

    def fetchone(self) -> Any:
        """Give the next row; None when there is none.

        Returns:
            Any: The row, or None when there are no more.
        """
        return self._rows.popleft() if self._rows else None

    def fetchmany(self, size: Optional[int] = None) -> list:
        """Return the next few rows.

        Args:
            size (Optional[int]): How many; ``arraysize`` when omitted.

        Returns:
            list: Up to *size* rows.
        """
        n = self.arraysize if size is None else size
        return [self._rows.popleft() for _ in range(min(n, len(self._rows)))]

    def fetchall(self) -> list:
        """Return every remaining row.

        Returns:
            list: The rows.
        """
        rows, self._rows = list(self._rows), deque()
        return rows

    def __iter__(self) -> Iterator:
        """Iterate over the remaining rows.

        Returns:
            Iterator: This cursor.
        """
        return self

    def __next__(self) -> Any:
        """Give the next row.

        Returns:
            Any: The row.

        Raises:
            StopIteration: When there are no more rows.
        """
        if not self._rows:
            raise StopIteration
        return self._rows.popleft()


class SafeConnection(sqlite3.Connection):
    """A connection whose statements and transactions are serialised across threads."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Open the connection.

        Args:
            *args (Any): As ``sqlite3.connect``.
            **kwargs (Any): As ``sqlite3.connect``.
        """
        self.guard = threading.RLock()
        super().__init__(*args, **kwargs)

    def cursor(self, factory: Any = None) -> Any:
        """Open a cursor that shares the connection's lock.

        Args:
            factory (Any): A cursor class; ``SafeCursor`` when omitted.

        Returns:
            Any: A cursor that shares the connection's lock.
        """
        with self.guard:
            return super().cursor(factory or SafeCursor)

    def execute(self, sql: str, parameters: Any = ()) -> Any:
        """Run a statement on a new cursor.

        Args:
            sql (str): The command for the database.
            parameters (Any): Values for its placeholders. Defaults to ``()``.

        Returns:
            Any: The cursor, with its rows already read.
        """
        return self.cursor().execute(sql, parameters)

    def executemany(self, sql: str, parameters: Any) -> Any:
        """Run a statement once per row of parameters, on a new cursor.

        Args:
            sql (str): The command for the database.
            parameters (Any): One set of values per run.

        Returns:
            Any: The cursor.
        """
        return self.cursor().executemany(sql, parameters)

    def executescript(self, script: str) -> Any:
        """Run several statements on a new cursor.

        Args:
            script (str): The SQL script.

        Returns:
            Any: The cursor.
        """
        return self.cursor().executescript(script)

    def commit(self) -> None:
        """Commit the open transaction."""
        with self.guard:
            super().commit()

    def rollback(self) -> None:
        """Roll back the open transaction."""
        with self.guard:
            super().rollback()

    def close(self) -> None:
        """Close the connection once no other thread is using it."""
        with self.guard:
            super().close()

    def __enter__(self) -> "SafeConnection":
        """Start a transaction block that other threads wait for.

        Returns:
            SafeConnection: This connection.
        """
        self.guard.acquire()
        try:
            return super().__enter__()
        except BaseException:
            self.guard.release()
            raise

    def __exit__(self, *exc: Any) -> Any:
        """End the block: commit, or roll back after an error.

        Args:
            *exc (Any): The exception details, if one was raised.

        Returns:
            Any: False, so an error carries on up.
        """
        try:
            return super().__exit__(*exc)
        finally:
            self.guard.release()
