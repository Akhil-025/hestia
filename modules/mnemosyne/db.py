"""
modules/mnemosyne/db.py

SQLite3 wrapper for Mnemosyne database. Thread-safe, no ORM, uses only standard library.
"""
import sqlite3
import threading
from pathlib import Path
from typing import Optional
from . import schema

class MnemosyneDB:
    """Mnemosyne DB."""
    def __init__(self, db_path: str):
        """Initialise the ``MnemosyneDB``.

        Args:
            db_path (str): Path of the SQLite database file.
        """
        schema.init_db(db_path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")

    # Interaction log
    _MAX_USER_TEXT = 10_000
    _MAX_RESPONSE = 50_000
    _MAX_INTENT = 256

    def push_interaction(self, user_text, hestia_response, intent, source_device="hestia") -> int:
        """Push interaction.

        Args:
            user_text: The user text.
            hestia_response: The hestia response.
            intent: Intent name.
            source_device (str): The source device. Defaults to ``'hestia'``.

        Returns:
            int: The result of push interaction.
        """
        user_text = str(user_text)[: self._MAX_USER_TEXT]
        hestia_response = str(hestia_response)[: self._MAX_RESPONSE]
        intent = str(intent)[: self._MAX_INTENT]
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO interaction_log (user_text, hestia_response, intent, source_device)
                VALUES (?, ?, ?, ?)
                """,
                (user_text, hestia_response, intent, source_device)
            )
            return cur.lastrowid

    def get_unsummarised(self, limit: int = 50) -> list[dict]:
        """Return the unsummarised.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``50``.

        Returns:
            list[dict]: The unsummarised.
        """
        cur = self._conn.execute(
            "SELECT * FROM interaction_log WHERE summarised = 0 ORDER BY id ASC LIMIT ?",
            (limit,)
        )
        return [dict(row) for row in cur.fetchall()]

    def mark_summarised(self, ids: list[int]) -> None:
        """Mark summarised.

        Args:
            ids (list[int]): The ids.
        """
        if not ids:
            return
        with self._lock, self._conn:
            self._conn.executemany(
                "UPDATE interaction_log SET summarised = 1 WHERE id = ?",
                [(i,) for i in ids]
            )

    # Facts
    def set_fact(self, key, value, source="user", confidence=1.0) -> None:
        """Set fact.

        Args:
            key: Lookup key.
            value: The value to work on.
            source (str): Where the data came from. Defaults to ``'user'``.
            confidence (float): The confidence. Defaults to ``1.0``.
        """
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO facts (key, value, source, confidence, created_at, updated_at, last_accessed)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET
                    value=excluded.value,
                    source=excluded.source,
                    confidence=excluded.confidence,
                    updated_at=CURRENT_TIMESTAMP,
                    last_accessed=CURRENT_TIMESTAMP,
                    stale=0
                """,
                (key, value, source, confidence)
            )

    def get_fact_row(self, key) -> Optional[dict]:
        """Return a fact with where it came from and when.

        Args:
            key: Lookup key.

        Returns:
            Optional[dict]: ``key``, ``value``, ``source``, ``confidence``, ``created_at`` and ``updated_at``,
                or None.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT key, value, source, confidence, created_at, updated_at FROM facts WHERE key = ?",
                (key,)).fetchone()
        return dict(row) if row else None

    def get_fact(self, key) -> Optional[str]:
        """Return the fact.

        Args:
            key: Lookup key.

        Returns:
            Optional[str]: The fact.
        """
        cur = self._conn.execute(
            "SELECT value FROM facts WHERE key = ?",
            (key,)
        )
        row = cur.fetchone()
        return row["value"] if row else None

    def get_fact_row(self, key) -> Optional[dict]:
        """Full metadata for one fact (value/source/confidence/created_at/...), not just its value.

        Args:
            key: Lookup key.

        Returns:
            Optional[dict]: The fact row.
        """
        cur = self._conn.execute(
            """
            SELECT key, value, source, confidence, created_at, updated_at,
                   last_accessed, access_count, importance, stale
            FROM facts WHERE key = ?
            """,
            (key,),
        )
        row = cur.fetchone()
        return dict(row) if row else None

    def get_all_facts(self, limit: int = 100, offset: int = 0) -> list[dict]:
        """Return the all facts.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``100``.
            offset (int): The offset. Defaults to ``0``.

        Returns:
            list[dict]: The all facts.
        """
        limit = max(1, min(limit, 1000))  # hard cap

        cur = self._conn.execute(
            """
            SELECT key, value, source, confidence, created_at, updated_at
            FROM facts
            ORDER BY updated_at DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset)
        )
        return [dict(row) for row in cur.fetchall()]

    @staticmethod
    def _like(term: str) -> str:
        """LIKE pattern for a literal substring (escapes % and _).

        Args:
            term (str): The term.

        Returns:
            str: The like.
        """
        t = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return f"%{t}%"

    def search_facts(self, term: str, limit: int = 20) -> list[dict]:
        """Facts whose key or value contains *term* (case-insensitive).

        Args:
            term (str): Facts whose key or value contains *term* (case-insensitive).
            limit (int): Maximum number of items to return. Defaults to ``20``.

        Returns:
            list[dict]: The facts.
        """
        pat = self._like(term)
        cur = self._conn.execute(
            "SELECT key, value, source, confidence, created_at, updated_at FROM facts "
            "WHERE key LIKE ? ESCAPE '\\' OR value LIKE ? ESCAPE '\\' "
            "ORDER BY updated_at DESC LIMIT ?",
            (pat, pat, max(1, int(limit))),
        )
        return [dict(row) for row in cur.fetchall()]

    def search_interactions(self, term: str, limit: int = 20) -> list[dict]:
        """Past exchanges (notes included) whose text contains *term*, newest first.

        Args:
            term (str): Past exchanges (notes included) whose text contains *term*, newest first.
            limit (int): Maximum number of items to return. Defaults to ``20``.

        Returns:
            list[dict]: The interactions.
        """
        pat = self._like(term)
        cur = self._conn.execute(
            "SELECT user_text, hestia_response, intent, pushed_at FROM interaction_log "
            "WHERE user_text LIKE ? ESCAPE '\\' OR hestia_response LIKE ? ESCAPE '\\' "
            "ORDER BY id DESC LIMIT ?",
            (pat, pat, max(1, int(limit))),
        )
        return [
            {"query": r["user_text"], "response": r["hestia_response"],
             "intent": r["intent"], "pushed_at": r["pushed_at"]}
            for r in cur.fetchall()
        ]

    def delete_fact(self, key) -> None:
        """Delete fact.

        Args:
            key: Lookup key.
        """
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM facts WHERE key = ?", (key,))

    # -- fact lifecycle: access tracking, decay, importance --

    def touch_fact(self, key: str) -> None:
        """Record that *key* was just referenced/recalled: bump its access
        count, refresh last_accessed, and clear any stale flag — being
        recalled is direct evidence the fact is still relevant, which is
        exactly the signal the decay job (get_stale_facts) needs to not
        re-flag it next run.

        Args:
            key (str): Lookup key.
        """
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE facts
                SET access_count = access_count + 1,
                    last_accessed = CURRENT_TIMESTAMP,
                    stale = 0
                WHERE key = ?
                """,
                (key,),
            )

    def get_stale_facts(self, cutoff_iso: str) -> list[dict]:
        """Facts last accessed before *cutoff_iso* and not already flagged stale.

        Args:
            cutoff_iso (str): Facts last accessed before *cutoff_iso* and not already flagged stale.

        Returns:
            list[dict]: The stale facts.
        """
        cur = self._conn.execute(
            """
            SELECT key, value, last_accessed, access_count
            FROM facts
            WHERE COALESCE(last_accessed, created_at) < ? AND stale = 0
            ORDER BY last_accessed ASC
            """,
            (cutoff_iso,),
        )
        return [dict(row) for row in cur.fetchall()]

    def flag_stale(self, keys: list[str]) -> int:
        """Mark the given fact keys stale=1. Returns the number updated.

        Args:
            keys (list[str]): The keys.

        Returns:
            int: The result of flag stale.
        """
        if not keys:
            return 0
        with self._lock, self._conn:
            cur = self._conn.executemany(
                "UPDATE facts SET stale = 1 WHERE key = ? AND stale = 0",
                [(k,) for k in keys],
            )
            return cur.rowcount if cur.rowcount is not None else len(keys)

    def get_flagged_stale_facts(self, limit: int = 50) -> list[dict]:
        """Return the flagged stale facts.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``50``.

        Returns:
            list[dict]: The flagged stale facts.
        """
        cur = self._conn.execute(
            """
            SELECT key, value, last_accessed
            FROM facts WHERE stale = 1
            ORDER BY last_accessed ASC LIMIT ?
            """,
            (limit,),
        )
        return [dict(row) for row in cur.fetchall()]

    def set_fact_importance(self, key: str, importance: float) -> bool:
        """Set an explicit importance weight (0..1). Returns False if the key doesn't exist.

        Args:
            key (str): Lookup key.
            importance (float): The importance.

        Returns:
            bool: True if so, otherwise False.
        """
        importance = max(0.0, min(1.0, float(importance)))
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE facts SET importance = ? WHERE key = ?", (importance, key)
            )
            return cur.rowcount > 0

    def get_facts_for_scoring(self, limit: int = 200) -> list[dict]:
        """A candidate pool for importance-based ranking: every field
        `MnemosyneEngine._score_fact` needs, capped at *limit* rows so the
        Python-side scoring pass (see engine.py — deliberately NOT done
        as a giant SQL expression, for testability and tunability) stays
        cheap even with a large fact table.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``200``.

        Returns:
            list[dict]: The facts for scoring.
        """
        cur = self._conn.execute(
            """
            SELECT key, value, updated_at, access_count, importance, confidence
            FROM facts
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [dict(row) for row in cur.fetchall()]

    # -- bulk operations -------------------------------------------

    def search_fact_keys(self, pattern: str) -> list[str]:
        """Keys matching *pattern* as a SQL LIKE substring (case-insensitive
        by SQLite's default LIKE collation for ASCII). Used by "forget
        everything about X" to find candidate keys before deleting.

        Args:
            pattern (str): Keys matching *pattern* as a SQL LIKE substring (case-insensitive by SQLite's
                default LIKE collation for ASCII).

        Returns:
            list[str]: The fact keys.
        """
        cur = self._conn.execute(
            "SELECT key FROM facts WHERE key LIKE ? ORDER BY key", (f"%{pattern}%",)
        )
        return [row["key"] for row in cur.fetchall()]

    def delete_facts(self, keys: list[str]) -> int:
        """Delete multiple fact rows by key. Returns the number actually deleted.

        Args:
            keys (list[str]): The keys.

        Returns:
            int: The result of delete facts.
        """
        if not keys:
            return 0
        with self._lock, self._conn:
            cur = self._conn.executemany(
                "DELETE FROM facts WHERE key = ?", [(k,) for k in keys]
            )
            return cur.rowcount if cur.rowcount is not None else 0

    # -- dated queries ----------------------------------------------

    def get_interactions_on_date(self, date_str: str) -> list[dict]:
        """Interactions whose pushed_at falls on the calendar date *date_str*
        (YYYY-MM-DD), independent of what timezone pushed_at was recorded
        in relative to the caller's — the comparison is a plain string
        prefix match against the ISO timestamp, matching how pushed_at is
        actually stored (CURRENT_TIMESTAMP, UTC, ISO-ish).

        Args:
            date_str (str): The date str.

        Returns:
            list[dict]: The interactions on date.
        """
        cur = self._conn.execute(
            """
            SELECT user_text, hestia_response, intent, pushed_at
            FROM interaction_log
            WHERE pushed_at LIKE ?
            ORDER BY id ASC
            """,
            (f"{date_str}%",),
        )
        return [
            {
                "query": r["user_text"], "response": r["hestia_response"],
                "intent": r["intent"], "pushed_at": r["pushed_at"],
            }
            for r in cur.fetchall()
        ]

    def get_facts_created_on_date(self, date_str: str) -> list[dict]:
        """Return the facts created on date.

        Args:
            date_str (str): The date str.

        Returns:
            list[dict]: The facts created on date.
        """
        cur = self._conn.execute(
            """
            SELECT key, value, source, confidence, created_at
            FROM facts WHERE created_at LIKE ? ORDER BY created_at ASC
            """,
            (f"{date_str}%",),
        )
        return [dict(row) for row in cur.fetchall()]

    def get_interactions_between(self, start_utc: str, end_utc: str) -> list[dict]:
        """start_utc <= pushed_at < end_utc ('YYYY-MM-DD HH:MM:SS' UTC); handles ranges and local days that straddle UTC midnight.

        Args:
            start_utc (str): The start utc.
            end_utc (str): The end utc.

        Returns:
            list[dict]: The interactions between.
        """
        cur = self._conn.execute(
            """
            SELECT user_text, hestia_response, intent, pushed_at
            FROM interaction_log
            WHERE pushed_at >= ? AND pushed_at < ?
            ORDER BY id ASC
            """,
            (start_utc, end_utc),
        )
        return [
            {"query": r["user_text"], "response": r["hestia_response"],
             "intent": r["intent"], "pushed_at": r["pushed_at"]}
            for r in cur.fetchall()
        ]

    def get_facts_created_between(self, start_utc: str, end_utc: str) -> list[dict]:
        """Return the facts created between.

        Args:
            start_utc (str): The start utc.
            end_utc (str): The end utc.

        Returns:
            list[dict]: The facts created between.
        """
        cur = self._conn.execute(
            """
            SELECT key, value, source, confidence, created_at
            FROM facts WHERE created_at >= ? AND created_at < ?
            ORDER BY created_at ASC
            """,
            (start_utc, end_utc),
        )
        return [dict(row) for row in cur.fetchall()]

    def get_latest_summary_time(self, topic: str) -> Optional[str]:
        """created_at of the newest summary with this exact topic, or None.

        Args:
            topic (str): The topic.

        Returns:
            Optional[str]: The latest summary time.
        """
        row = self._conn.execute(
            "SELECT MAX(created_at) AS t FROM summaries WHERE topic = ?", (topic,)
        ).fetchone()
        return row["t"] if row and row["t"] else None

    def get_oldest_summary_time(self) -> Optional[str]:
        """Return the oldest summary time.

        Returns:
            Optional[str]: The oldest summary time.
        """
        row = self._conn.execute("SELECT MIN(created_at) AS t FROM summaries").fetchone()
        return row["t"] if row and row["t"] else None

    def get_summaries_since(self, since: str, exclude_topics: tuple = ()) -> list[dict]:
        """Summaries created at/after *since*, oldest first, minus the given (digest) topics.

        Args:
            since (str): Summaries created at/after *since*, oldest first, minus the given (digest) topics.
            exclude_topics (tuple): The exclude topics. Defaults to ``()``.

        Returns:
            list[dict]: The summaries since.
        """
        marks = ",".join("?" for _ in exclude_topics)
        clause = f" AND COALESCE(topic, '') NOT IN ({marks})" if exclude_topics else ""
        cur = self._conn.execute(
            f"SELECT * FROM summaries WHERE created_at >= ?{clause} ORDER BY created_at ASC",
            (since, *exclude_topics),
        )
        return [dict(row) for row in cur.fetchall()]

    def count_stale_facts(self) -> int:
        """Count stale facts.

        Returns:
            int: The computed stale facts.
        """
        return self._conn.execute("SELECT COUNT(*) FROM facts WHERE stale = 1").fetchone()[0]

    def clear_stale(self, keys: Optional[list] = None) -> int:
        """Un-flag stale facts (all if *keys* is None). Also resets last_accessed:
        "keep" means the fact is still wanted, so the decay job must not
        re-flag it on its very next run.

        Args:
            keys (Optional[list]): Un-flag stale facts (all if *keys* is None).

        Returns:
            int: The result of clear stale.
        """
        with self._lock, self._conn:
            if keys is None:
                return self._conn.execute(
                    "UPDATE facts SET stale = 0, last_accessed = CURRENT_TIMESTAMP WHERE stale = 1"
                ).rowcount
            n = 0
            for k in keys:
                n += self._conn.execute(
                    "UPDATE facts SET stale = 0, last_accessed = CURRENT_TIMESTAMP "
                    "WHERE key = ? AND stale = 1", (k,)
                ).rowcount
            return n

    # Summaries
    def add_summary(self, period_start, period_end, content, topic, interaction_count) -> int:
        """Add summary.

        Args:
            period_start: The period start.
            period_end: The period end.
            content: Content to work on.
            topic: The topic.
            interaction_count: The interaction count.

        Returns:
            int: The result of add summary.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO summaries (period_start, period_end, content, topic, interaction_count, created_at)
                VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                (period_start, period_end, content, topic, interaction_count)
            )
            return cur.lastrowid

    def get_recent_summaries(self, n: int = 10) -> list[dict]:
        """Return the recent summaries.

        Args:
            n (int): How many items to return. Defaults to ``10``.

        Returns:
            list[dict]: The recent summaries.
        """
        cur = self._conn.execute(
            "SELECT * FROM summaries ORDER BY period_start DESC LIMIT ?",
            (n,)
        )
        return [dict(row) for row in cur.fetchall()]

    # Goals
    def add_goal(self, text, due_date=None) -> int:
        """Add goal.

        Args:
            text: The text to work on.
            due_date: The due date. Optional.

        Returns:
            int: The result of add goal.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO goals (text, status, due_date, created_at)
                VALUES (?, 'active', ?, CURRENT_TIMESTAMP)
                """,
                (text, due_date)
            )
            return cur.lastrowid

    def get_goals(self, status="active") -> list[dict]:
        """Return the goals.

        Args:
            status (str): Status value. Defaults to ``'active'``.

        Returns:
            list[dict]: The goals.
        """
        cur = self._conn.execute(
            "SELECT * FROM goals WHERE status = ? ORDER BY due_date ASC, created_at ASC",
            (status,)
        )
        return [dict(row) for row in cur.fetchall()]

    def complete_goal(self, goal_id: int) -> None:
        """Complete goal.

        Args:
            goal_id (int): Identifier of the goal.
        """
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE goals SET status = 'completed', completed_at = CURRENT_TIMESTAMP WHERE id = ?",
                (goal_id,)
            )

    def cancel_goal(self, goal_id: int) -> None:
        """Cancel goal.

        Args:
            goal_id (int): Identifier of the goal.
        """
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE goals SET status = 'cancelled' WHERE id = ?",
                (goal_id,)
            )

    # Semantic refs
    def add_semantic_ref(self, table_name, row_id, chroma_id, embedding_type) -> None:
        """Add semantic ref.

        Args:
            table_name: The table name.
            row_id: Identifier of the row.
            chroma_id: Identifier of the chroma.
            embedding_type: The embedding type.
        """
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO semantic_refs (table_name, row_id, chroma_id, embedding_type, created_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                (table_name, row_id, chroma_id, embedding_type)
            )

    def get_chroma_id(self, table_name, row_id, embedding_type) -> Optional[str]:
        """Return the chroma id.

        Args:
            table_name: The table name.
            row_id: Identifier of the row.
            embedding_type: The embedding type.

        Returns:
            Optional[str]: The chroma id.
        """
        cur = self._conn.execute(
            """
            SELECT chroma_id FROM semantic_refs
            WHERE table_name = ? AND row_id = ? AND embedding_type = ?
            ORDER BY id DESC LIMIT 1
            """,
            (table_name, row_id, embedding_type)
        )
        row = cur.fetchone()
        return row["chroma_id"] if row else None
    
    def get_recent_interactions(self, limit: int = 5):
        """Return the recent interactions.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``5``.

        Returns:
            The recent interactions.
        """
        cur = self._conn.execute(
            """
            SELECT user_text, hestia_response, intent, pushed_at
            FROM interaction_log
            ORDER BY id DESC LIMIT ?
            """,
            (limit,)
        )
        rows = cur.fetchall()
        result = [
            {"query": r["user_text"], "response": r["hestia_response"], "intent": r["intent"],"pushed_at": r["pushed_at"]}
            for r in rows
        ]
        result.reverse()
        return result

    def get_interactions_since(self, since: str, limit: int = 1000) -> list[dict]:
        """Return up to `limit` interactions with pushed_at > since, oldest
        first. Unlike filtering a fixed-size `get_recent_interactions()`
        fetch client-side, this queries directly so a caller
        can page through it (by repeatedly calling with the last-seen
        pushed_at) without silently skipping rows when is
        larger than any single fetch.

        Args:
            since (str): The since.
            limit (int): Maximum number of items to return. Defaults to ``1000``.

        Returns:
            list[dict]: The interactions since.
        """
        cur = self._conn.execute(
            """
            SELECT user_text, hestia_response, intent, pushed_at
            FROM interaction_log
            WHERE pushed_at > ?
            ORDER BY id ASC LIMIT ?
            """,
            (since, limit)
        )
        rows = cur.fetchall()
        return [
            {"query": r["user_text"], "response": r["hestia_response"], "intent": r["intent"], "pushed_at": r["pushed_at"]}
            for r in rows
        ]


    def get_recent_interactions_excluding(self, limit: int, exclude_intents: list[str]) -> list[dict]:
        """Return the recent interactions excluding.

        Args:
            limit (int): Maximum number of items to return.
            exclude_intents (list[str]): The exclude intents.

        Returns:
            list[dict]: The recent interactions excluding.
        """
        if not exclude_intents:
            return self.get_recent_interactions(limit)
        placeholders = ",".join("?" * len(exclude_intents))
        cur = self._conn.execute(
            f"""
            SELECT user_text, hestia_response, intent, pushed_at
            FROM interaction_log
            WHERE intent NOT IN ({placeholders})
            ORDER BY id DESC LIMIT ?
            """,
            (*exclude_intents, limit)
        )
        rows = cur.fetchall()
        result = [
            {"query": r["user_text"], "response": r["hestia_response"], "intent": r["intent"], "pushed_at": r["pushed_at"]}
            for r in rows
        ]
        result.reverse()
        return result

    def get_interactions_in_window(self, start_utc: str, end_utc: str, exclude_intents: list[str],
                                 limit: int = 20) -> list[dict]:
        """Interactions with start_utc <= pushed_at < end_utc ("YYYY-MM-DD HH:MM:SS", UTC).

        Args:
            start_utc (str): The start utc.
            end_utc (str): The end utc.
            exclude_intents (list[str]): The exclude intents.
            limit (int): Maximum number of items to return. Defaults to ``20``.

        Returns:
            list[dict]: The interactions in window.
        """
        ex = list(exclude_intents or [""])
        ph = ",".join("?" * len(ex))
        cur = self._conn.execute(
            f"""
            SELECT user_text, hestia_response, intent, pushed_at FROM interaction_log
            WHERE intent NOT IN ({ph}) AND pushed_at >= ? AND pushed_at < ?
            ORDER BY id DESC LIMIT ?
            """, (*ex, start_utc, end_utc, limit))
        rows = [{"query": r["user_text"], "response": r["hestia_response"],
                 "intent": r["intent"], "pushed_at": r["pushed_at"]} for r in cur.fetchall()]
        rows.reverse()
        return rows

    def get_by_intent(self, intent: str, limit: int = 10):
        """Return the by intent.

        Args:
            intent (str): Intent name.
            limit (int): Maximum number of items to return. Defaults to ``10``.

        Returns:
            The by intent.
        """
        cur = self._conn.execute(
            """
            SELECT user_text, hestia_response, intent, pushed_at
            FROM interaction_log
            WHERE intent = ?
            ORDER BY id DESC LIMIT ?
            """,
            (intent, limit)
        )
        rows = cur.fetchall()
        result = [
            {
                "query": r["user_text"],
                "response": r["hestia_response"],
                "intent": r["intent"],
                "pushed_at": r["pushed_at"],  
            }
            for r in rows
        ]
        return result
    
    def delete_by_intent(self, intent: str) -> int:
        """Delete all interaction_log rows with the given intent. Returns rows deleted.

        Args:
            intent (str): Intent name.

        Returns:
            int: The result of delete by intent.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM interaction_log WHERE intent = ?",
                (intent,)
            )
            return cur.rowcount

    def get_top_facts(self, limit: int = 5):
        """Return the top facts.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``5``.

        Returns:
            The top facts.
        """
        with self._lock:
            cursor = self._conn.execute(
                """
                SELECT key, value
                FROM facts
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,)
            )
            return [{"key": r[0], "value": r[1]} for r in cursor.fetchall()]

    def get_interaction_stats(self) -> dict:
        """Return the interaction stats.

        Returns:
            dict: The interaction stats.
        """
        with self._lock:
            cur = self._conn.execute("""
                SELECT
                    COUNT(*) as total,
                    SUM(CASE WHEN intent = 'take_note' THEN 1 ELSE 0 END) as notes,
                    COUNT(DISTINCT intent) as unique_intents
                FROM interaction_log
            """)
            row = cur.fetchone()
            return {
                "total": row[0] or 0,
                "notes": row[1] or 0,
                "unique_intents": row[2] or 0,
            }

    def get_memory_stats(self) -> dict:
        """Facts / active goals / summaries counts, queried under the DB lock.

        Returns:
            dict: The memory stats.
        """
        with self._lock:
            facts = self._conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
            stale_facts = self._conn.execute(
                "SELECT COUNT(*) FROM facts WHERE stale = 1"
            ).fetchone()[0]
            goals = self._conn.execute(
                "SELECT COUNT(*) FROM goals WHERE status = 'active'"
            ).fetchone()[0]
            summaries = self._conn.execute("SELECT COUNT(*) FROM summaries").fetchone()[0]
            interactions = self._conn.execute(
                "SELECT COUNT(*) FROM interaction_log"
            ).fetchone()[0]
        # File size read outside the lock — os.stat doesn't touch the
        # connection, and WAL mode means the on-disk .db file is not the
        # full picture anyway (see get_db_size_bytes below for the honest
        # version that also counts -wal/-shm).
        return {
            "facts": facts,
            "stale_facts": stale_facts,
            "goals": goals,
            "summaries": summaries,
            "interactions": interactions,
        }

    def get_db_size_bytes(self) -> int:
        """Total on-disk size of the SQLite database, including the WAL and
        shared-memory sidecar files (`-wal`/`-shm`) — this connection runs
        in WAL mode (see __init__), so recently-written data can live in
        those files rather than the main `.db` file until the next
        checkpoint. Reporting only the main file's size would understate
        actual disk usage right after a burst of writes.

        Returns:
            int: The db size bytes.
        """
        import os

        try:
            main_path = self._conn.execute("PRAGMA database_list").fetchone()[2]
        except Exception:
            return 0
        if not main_path:
            return 0
        total = 0
        for suffix in ("", "-wal", "-shm"):
            path = f"{main_path}{suffix}"
            try:
                total += os.path.getsize(path)
            except OSError:
                pass
        return total

# ── Reminders ─────────────────────────────────────
    # Time comparisons use SQLite's julianday() rather than comparing the
    # ISO strings directly. Reminders have historically been stored with
    # whatever UTC offset the writer happened to have ("...+05:30" from
    # Chronos, "...+00:00" from Ares), and a plain string comparison of two
    # different offsets is simply wrong - a 09:00+05:30 reminder (03:30 UTC)
    # sorts *after* 05:00+00:00 and so fired up to 5.5 hours late.
    # julianday() understands the offset suffix and normalises to UTC.

    def add_reminder(self, text, due_time):
        """Legacy simple insert. Returns the new row id.

        Args:
            text: The text to work on.
            due_time: The due time.

        Returns:
            The result of add reminder.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO reminders (text, due_time, status) VALUES (?, ?, 'pending')",
                (text, due_time)
            )
            return cur.lastrowid

    def add_reminder_full(
        self,
        text,
        due_time,
        *,
        recurrence=None,
        tz=None,
        skip_holidays=False,
        place_label=None,
        place_lat=None,
        place_lon=None,
        radius_m=None,
        armed=False,
        snooze_of=None,
        snooze_count=0,
        ics_uid=None,
    ) -> int:
        """Insert a reminder with the extended (Chronos) attributes.

        Args:
            text: The text to work on.
            due_time: The due time.
            recurrence: The recurrence. Optional.
            tz: Time zone to use. Optional.
            skip_holidays (bool): If True, skip holidays. Defaults to ``False``.
            place_label: The place label. Optional.
            place_lat: The place lat. Optional.
            place_lon: The place lon. Optional.
            radius_m: The radius m. Optional.
            armed (bool): If True, armed. Defaults to ``False``.
            snooze_of: The snooze of. Optional.
            snooze_count (int): The snooze count. Defaults to ``0``.
            ics_uid: The ics uid. Optional.

        Returns:
            int: The result of add reminder full.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO reminders
                    (text, due_time, status, recurrence, tz, skip_holidays,
                     place_label, place_lat, place_lon, radius_m, armed,
                     snooze_of, snooze_count, ics_uid)
                VALUES (?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    text, due_time, recurrence, tz, 1 if skip_holidays else 0,
                    place_label, place_lat, place_lon, radius_m,
                    1 if armed else 0, snooze_of, int(snooze_count or 0), ics_uid,
                ),
            )
            return cur.lastrowid

    def get_reminder(self, reminder_id):
        """Return the reminder.

        Args:
            reminder_id: Identifier of the reminder.

        Returns:
            The reminder.
        """
        row = self._conn.execute(
            "SELECT * FROM reminders WHERE id = ?", (reminder_id,)
        ).fetchone()
        return dict(row) if row else None

    def list_reminders(self, status="pending"):
        """Reminders with the given status (None = every status), soonest
        first; location-only reminders (no due time) sort last.

        Args:
            status (str): Status value. Defaults to ``'pending'``.

        Returns:
            The reminders.
        """
        if status is None:
            cur = self._conn.execute(
                "SELECT * FROM reminders ORDER BY due_time IS NULL, julianday(due_time), id"
            )
        else:
            cur = self._conn.execute(
                "SELECT * FROM reminders WHERE status = ? "
                "ORDER BY due_time IS NULL, julianday(due_time), id",
                (status,),
            )
        return [dict(r) for r in cur.fetchall()]

    def get_due_reminders(self, now_iso=None):
        """Legacy view for callers that only understand ``(id, text)`` pairs
        (the pre-Chronos-scheduler heartbeat path).

        Deliberately EXCLUDES recurring and location reminders: a caller
        that just speaks the text and marks the row done would silently
        destroy a recurring series, so those are left for the Chronos
        scheduler (``get_due_reminders_full`` + ``advance_reminder``).

        Args:
            now_iso: The now iso. Optional.

        Returns:
            The due reminders.
        """
        if now_iso is None:
            from datetime import datetime, timezone
            now_iso = datetime.now(timezone.utc).isoformat()
        cur = self._conn.execute(
            "SELECT id, text FROM reminders "
            "WHERE status = 'pending' AND due_time IS NOT NULL "
            "AND recurrence IS NULL AND place_lat IS NULL "
            "AND julianday(due_time) <= julianday(?)",
            (now_iso,)
        )
        return [(row["id"], row["text"]) for row in cur.fetchall()]

    def get_due_reminders_full(self, now_iso=None):
        """Every pending time-based reminder that is due, as full row dicts,
        oldest due first.

        Args:
            now_iso: The now iso. Optional.

        Returns:
            The due reminders full.
        """
        if now_iso is None:
            from datetime import datetime, timezone
            now_iso = datetime.now(timezone.utc).isoformat()
        cur = self._conn.execute(
            "SELECT * FROM reminders "
            "WHERE status = 'pending' AND due_time IS NOT NULL "
            "AND julianday(due_time) <= julianday(?) "
            "ORDER BY julianday(due_time), id",
            (now_iso,)
        )
        return [dict(r) for r in cur.fetchall()]

    def get_location_reminders(self):
        """Pending reminders triggered by arriving somewhere.

        Returns:
            The location reminders.
        """
        cur = self._conn.execute(
            "SELECT * FROM reminders WHERE status = 'pending' AND place_lat IS NOT NULL "
            "ORDER BY id"
        )
        return [dict(r) for r in cur.fetchall()]

    def mark_reminder_done(self, reminder_id, fired_at=None):
        """Mark reminder done.

        Args:
            reminder_id: Identifier of the reminder.
            fired_at: The fired at. Optional.
        """
        from datetime import datetime, timezone
        fired_at = fired_at or datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE reminders SET status = 'done', fired_at = ? WHERE id = ?",
                (fired_at, reminder_id)
            )

    def claim_reminder(self, reminder_id, fired_at, *, missed=False):
        """Atomically move a *pending* one-shot reminder to 'done'.

        Returns True only for the caller that actually flipped it, so two
        concurrent schedulers (Chronos's thread and the heartbeat) can never
        both speak the same reminder.

        Args:
            reminder_id: Identifier of the reminder.
            fired_at: The fired at.
            missed (bool): If True, missed. Defaults to ``False``.

        Returns:
            The claim reminder.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE reminders SET status = 'done', fired_at = ?, missed = ? "
                "WHERE id = ? AND status = 'pending'",
                (fired_at, 1 if missed else 0, reminder_id),
            )
            return cur.rowcount == 1

    def advance_reminder(
        self, reminder_id, expected_due, new_due, new_recurrence, fired_at,
        *, skipped=0, fired=True, missed=False,
    ):
        """Move a recurring reminder to its next occurrence (compare-and-swap on
        the due time it was read with, so it can't double-advance).

        ``new_due=None`` ends the series (status -> 'done'). ``fired=False``
        is used when an occurrence was skipped (holiday) rather than spoken,
        so ``fired_at`` is left as it was.

        Args:
            reminder_id: Identifier of the reminder.
            expected_due: The expected due.
            new_due: The new due.
            new_recurrence: The new recurrence.
            fired_at: ``fired=False`` is used when an occurrence was skipped (holiday) rather than spoken, so
                ``fired_at`` is left as it was.
            skipped (int): The skipped. Defaults to ``0``.
            fired (bool): If True, fired. Defaults to ``True``.
            missed (bool): If True, missed. Defaults to ``False``.

        Returns:
            The result of advance reminder.
        """
        status = "pending" if new_due is not None else "done"
        with self._lock, self._conn:
            if fired:
                cur = self._conn.execute(
                    "UPDATE reminders SET due_time = ?, recurrence = ?, status = ?, "
                    "fired_at = ?, skipped_count = skipped_count + ?, missed = ? "
                    "WHERE id = ? AND status = 'pending' AND due_time = ?",
                    (new_due, new_recurrence, status, fired_at, skipped,
                     1 if missed else 0, reminder_id, expected_due),
                )
            else:
                cur = self._conn.execute(
                    "UPDATE reminders SET due_time = ?, recurrence = ?, status = ?, "
                    "skipped_count = skipped_count + ? "
                    "WHERE id = ? AND status = 'pending' AND due_time = ?",
                    (new_due, new_recurrence, status, skipped,
                     reminder_id, expected_due),
                )
            return cur.rowcount == 1

    def reschedule_reminder(self, reminder_id, due_time, *, skipped=0):
        """Set a new due time on a pending reminder (snooze / holiday roll).

        Args:
            reminder_id: Identifier of the reminder.
            due_time: The due time.
            skipped (int): The skipped. Defaults to ``0``.

        Returns:
            The result of reschedule reminder.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE reminders SET due_time = ?, skipped_count = skipped_count + ? "
                "WHERE id = ? AND status = 'pending'",
                (due_time, skipped, reminder_id),
            )
            return cur.rowcount == 1

    def set_reminder_status(self, reminder_id, status):
        """Set reminder status.

        Args:
            reminder_id: Identifier of the reminder.
            status: Status value.

        Returns:
            The result of set reminder status.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE reminders SET status = ? WHERE id = ?", (status, reminder_id)
            )
            return cur.rowcount == 1

    def set_reminder_armed(self, reminder_id, armed=True):
        """Set reminder armed.

        Args:
            reminder_id: Identifier of the reminder.
            armed (bool): If True, armed. Defaults to ``True``.
        """
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE reminders SET armed = ? WHERE id = ?",
                (1 if armed else 0, reminder_id),
            )

    def claim_location_reminder(self, reminder_id, fired_at):
        """Atomically fire an armed, pending location reminder.

        Args:
            reminder_id: Identifier of the reminder.
            fired_at: The fired at.

        Returns:
            The claim location reminder.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE reminders SET status = 'done', fired_at = ? "
                "WHERE id = ? AND status = 'pending' AND armed = 1",
                (fired_at, reminder_id),
            )
            return cur.rowcount == 1

    def most_recent_fired_reminder(self, since_iso=None):
        """The reminder that fired most recently (optionally not before
        *since_iso*) - what "snooze it" refers to.

        Args:
            since_iso: The reminder that fired most recently (optionally not before *since_iso*) - what
                "snooze it" refers to.

        Returns:
            The most recent fired reminder.
        """
        if since_iso:
            row = self._conn.execute(
                "SELECT * FROM reminders WHERE fired_at IS NOT NULL "
                "AND julianday(fired_at) >= julianday(?) "
                "ORDER BY julianday(fired_at) DESC, id DESC LIMIT 1",
                (since_iso,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT * FROM reminders WHERE fired_at IS NOT NULL "
                "ORDER BY julianday(fired_at) DESC, id DESC LIMIT 1"
            ).fetchone()
        return dict(row) if row else None

    def find_reminders_by_text(self, needle, status="pending"):
        """Find reminders by text.

        Args:
            needle: The needle.
            status (str): Status value. Defaults to ``'pending'``.

        Returns:
            The reminders by text.
        """
        like = "%" + str(needle).strip().lower().replace("%", "").replace("_", "") + "%"
        if status is None:
            cur = self._conn.execute(
                "SELECT * FROM reminders WHERE lower(text) LIKE ? "
                "ORDER BY julianday(fired_at) DESC, id DESC", (like,))
        else:
            cur = self._conn.execute(
                "SELECT * FROM reminders WHERE status = ? AND lower(text) LIKE ? "
                "ORDER BY due_time IS NULL, julianday(due_time), id",
                (status, like),
            )
        return [dict(r) for r in cur.fetchall()]

    def find_reminder_by_ics_uid(self, uid):
        """Find reminder by ics uid.

        Args:
            uid: The uid.

        Returns:
            The reminder by ics uid.
        """
        row = self._conn.execute(
            "SELECT * FROM reminders WHERE ics_uid = ? ORDER BY id DESC LIMIT 1", (uid,)
        ).fetchone()
        return dict(row) if row else None

    def reminder_exists(self, text, due_time):
        """True if a *pending* reminder with this text and the same instant exists.

        Args:
            text: The text to work on.
            due_time: The due time.

        Returns:
            The reminder exists.
        """
        row = self._conn.execute(
            "SELECT 1 FROM reminders WHERE status = 'pending' AND lower(text) = lower(?) "
            "AND due_time IS NOT NULL AND julianday(due_time) = julianday(?) LIMIT 1",
            (text, due_time),
        ).fetchone()
        return row is not None

    # ── User-marked holidays ────────────

    def add_holiday(self, day_iso, label=None):
        """Returns True if newly added, False if it was already marked (the
        label is refreshed either way).

        Args:
            day_iso: The day iso.
            label: Label text. Optional.

        Returns:
            The result of add holiday.
        """
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT 1 FROM user_holidays WHERE day = ?", (day_iso,)
            ).fetchone()
            self._conn.execute(
                "INSERT INTO user_holidays (day, label) VALUES (?, ?) "
                "ON CONFLICT(day) DO UPDATE SET label = COALESCE(excluded.label, label)",
                (day_iso, label),
            )
            return existing is None

    def remove_holiday(self, day_iso):
        """Remove holiday.

        Args:
            day_iso: The day iso.

        Returns:
            The result of remove holiday.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM user_holidays WHERE day = ?", (day_iso,)
            )
            return cur.rowcount == 1

    def list_holidays(self, from_day=None):
        """List holidays.

        Args:
            from_day: The from day. Optional.

        Returns:
            The holidays.
        """
        if from_day:
            cur = self._conn.execute(
                "SELECT day, label FROM user_holidays WHERE day >= ? ORDER BY day",
                (from_day,),
            )
        else:
            cur = self._conn.execute("SELECT day, label FROM user_holidays ORDER BY day")
        return [{"day": r["day"], "label": r["label"]} for r in cur.fetchall()]

    def get_holiday(self, day_iso):
        """The user's label for *day_iso* ("" if marked without one), or
        None if it isn't marked.

        Args:
            day_iso: The user's label for *day_iso* ("" if marked without one), or None if it isn't marked.

        Returns:
            The holiday.
        """
        row = self._conn.execute(
            "SELECT label FROM user_holidays WHERE day = ?", (day_iso,)
        ).fetchone()
        if row is None:
            return None
        return row["label"] or ""

    # ── Named places ────────────────────

    def set_place(self, label, lat, lon):
        """Set place.

        Args:
            label: Label text.
            lat: Latitude in degrees.
            lon: Longitude in degrees.
        """
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO places (label, lat, lon, updated_at) "
                "VALUES (?, ?, ?, CURRENT_TIMESTAMP) "
                "ON CONFLICT(label) DO UPDATE SET lat = excluded.lat, "
                "lon = excluded.lon, updated_at = CURRENT_TIMESTAMP",
                (str(label).strip().lower(), float(lat), float(lon)),
            )

    def get_place(self, label):
        """Return the place.

        Args:
            label: Label text.

        Returns:
            The place.
        """
        row = self._conn.execute(
            "SELECT label, lat, lon FROM places WHERE label = ?",
            (str(label).strip().lower(),),
        ).fetchone()
        return dict(row) if row else None

    def list_places(self):
        """List places.

        Returns:
            The places.
        """
        cur = self._conn.execute("SELECT label, lat, lon FROM places ORDER BY label")
        return [dict(r) for r in cur.fetchall()]