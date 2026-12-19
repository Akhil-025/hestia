"""Tests for copying goals from Mnemosyne's old table into Artemis."""
import sqlite3

from modules.artemis.migrate import migrate_goals_from


class _Tracker:
    """Minimal tracker that records added goals."""

    def __init__(self, names=()):
        """Initialise the instance.

        Args:
            names: Goals it already has. Defaults to ``()``.
        """
        self.goals = {n: object() for n in names}
        self.added = []

    def get_goals(self):
        """Return the goals.

        Returns:
            dict: Goals by name.
        """
        return self.goals

    def add_goal(self, name, due_date=None):
        """Add a goal.

        Args:
            name: Goal name.
            due_date: ISO due date. Optional.
        """
        self.goals[name] = object()
        self.added.append((name, due_date))


def _old_db(tmp_path):
    """Build an old database with a goals table.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.

    Returns:
        str: Its path.
    """
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE goals (id INTEGER PRIMARY KEY, text TEXT, status TEXT, due_date TEXT, created_at TEXT)")
    con.executemany("INSERT INTO goals (text, status, due_date) VALUES (?, ?, ?)",
                    [("Run 10k", "active", "2027-03-01"), ("Read more", "completed", None),
                     ("Learn Rust", "active", None)])
    con.commit()
    con.close()
    return str(path)


def test_copies_active_goals_once(tmp_path):
    """Check that only active goals are copied, and a second run copies nothing.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    db, t = _old_db(tmp_path), _Tracker(["learn rust"])
    assert migrate_goals_from(db, t) == 1
    assert t.added == [("Run 10k", "2027-03-01")]
    assert migrate_goals_from(db, t) == 0


def test_missing_database_is_fine(tmp_path):
    """Check that a missing database copies nothing.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    assert migrate_goals_from(str(tmp_path / "nope.db"), _Tracker()) == 0
