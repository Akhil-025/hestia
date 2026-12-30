"""

modules/pluto/db.py
Database connections with pooling and context managers.

"""


import os
import sqlite3
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Dict, Generator, Optional

import psycopg2
from psycopg2 import pool
import redis
if TYPE_CHECKING:
    from qdrant_client import QdrantClient

from core import crypto_store as _cs  # Descriptions encrypted at rest when enabled
from .config import PlutoConfig
from .logging_config import get_logger
from core.safe_sqlite import SafeConnection

logger = get_logger(__name__)


class DatabaseManager:
    """Manages database connections with pooling and lazy initialization."""
    _instance: Optional["DatabaseManager"] = None
    _pg_pool: Optional[pool.SimpleConnectionPool] = None
    _redis_client: Optional[redis.Redis] = None
    _qdrant_client: "Optional[QdrantClient]" = None

    def __init__(self, config: PlutoConfig):
        """Initialise the ``DatabaseManager``.

        Args:
            config (PlutoConfig): Configuration mapping.
        """
        self.config = config
        self._lock = threading.RLock()
        self._init_redis()

    @classmethod
    def get_instance(cls, config: PlutoConfig) -> "DatabaseManager":
        """The one connection that is shared.

        Args:
            config (PlutoConfig): Configuration mapping.

        Returns:
            'DatabaseManager': The one connection that is shared.
        """
        if cls._instance is None:
            cls._instance = cls(config)
        return cls._instance

    def _init_redis(self) -> None:
        """Initialize Redis client with connection pooling."""
        if self._redis_client is None:
            self._redis_client = redis.Redis.from_url(
                str(self.config.redis_dsn),
                decode_responses=True,
                socket_keepalive=True,
                retry_on_timeout=True,
                health_check_interval=30,
            )
            try:
                self._redis_client.ping()
                logger.info("Redis client initialized")
            except Exception as exc:
                logger.warning("Redis not reachable (%s); analysis cache disabled.", exc)

    def _init_qdrant(self) -> None:
        """Initialize Qdrant client."""
        if self._qdrant_client is None:
            from qdrant_client import QdrantClient              # 50 MB that only similarity search needs
            self._qdrant_client = QdrantClient(
                host=self.config.qdrant_host,
                port=self.config.qdrant_port,
                timeout=self.config.qdrant_timeout,
            )
            try:
                self._qdrant_client.get_collections()
                logger.info("Qdrant client initialized")
            except Exception as exc:
                logger.warning("Qdrant client created but server unreachable (%s); "
                               "similarity search will fail until it is running.", type(exc).__name__)

    def _init_pg_pool(self) -> None:
        """Initialize PostgreSQL connection pool."""
        with self._lock:
            if self._pg_pool is None:
                self._pg_pool = pool.SimpleConnectionPool(
                    minconn=self.config.pg_pool_min,
                    maxconn=self.config.pg_pool_max,
                    dsn=str(self.config.pg_dsn),
                )
                logger.info(
                    f"PostgreSQL pool initialized (min={self.config.pg_pool_min}, "
                    f"max={self.config.pg_pool_max})"
                )

    @contextmanager
    def get_pg_connection(self) -> Generator:
        """Context manager for PostgreSQL connections.

        Yields:
            Each item in turn.
        """
        self._init_pg_pool()
        conn = self._pg_pool.getconn()
        try:
            yield conn
        finally:
            self._pg_pool.putconn(conn)

    def get_redis_client(self) -> redis.Redis:
        """The connection to Redis, if there is one.

        Returns:
            redis.Redis: The connection to Redis, if there is one.
        """
        return self._redis_client

    def get_qdrant_client(self) -> "QdrantClient":
        """The connection to Qdrant, if there is one.

        Returns:
            QdrantClient: The connection to Qdrant, if there is one.
        """
        self._init_qdrant()
        return self._qdrant_client

    def close_all(self) -> None:
        """Close all connections."""
        if self._pg_pool:
            self._pg_pool.closeall()
            logger.info("PostgreSQL pool closed")
        if self._redis_client:
            self._redis_client.close()
            logger.info("Redis client closed")
        # Qdrant client doesn't need explicit close


class PlutoDB:
    """
    Lightweight local SQLite database with improved thread safety.
    Stores expenses and investments.
    """

    def __init__(self, db_path: str):
        """Initialise the ``PlutoDB``.

        Args:
            db_path (str): Path of the SQLite database file.
        """
        self._lock = threading.RLock()
        self._db_path = db_path
        # Use a single connection with WAL and auto-commit mode
        self._conn = sqlite3.connect(
            db_path,
            check_same_thread=False,
            factory=SafeConnection,
            isolation_level=None,  # auto-commit
        )
        # Decrypts expense descriptions on read; plain rows pass through unchanged.
        self._conn.row_factory = _cs.DecryptingRow
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        """Create the tables that don't exist yet."""
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS expenses (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    amount      REAL NOT NULL,
                    description TEXT NOT NULL,
                    category    TEXT NOT NULL,
                    logged_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS investments (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    name        TEXT NOT NULL,
                    type        TEXT NOT NULL,
                    quantity    REAL,
                    buy_price   REAL,
                    logged_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_expenses_category
                    ON expenses(category);

                CREATE INDEX IF NOT EXISTS idx_expenses_logged_at
                    ON expenses(logged_at);

                CREATE INDEX IF NOT EXISTS idx_investments_name
                    ON investments(name);

                -- Planning (modules/pluto/planning.py). Added with CREATE ... IF NOT
                -- EXISTS only, so an existing database upgrades in place.
                CREATE TABLE IF NOT EXISTS budgets (
                    category      TEXT PRIMARY KEY COLLATE NOCASE,
                    monthly_limit REAL NOT NULL,
                    updated_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key   TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alerts_sent (
                    key     TEXT PRIMARY KEY,
                    sent_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                -- Wealth tools (modules/pluto/wealth.py): debts and savings goals.
                CREATE TABLE IF NOT EXISTS loans (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    name        TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    balance     REAL NOT NULL,
                    annual_rate REAL NOT NULL,
                    emi         REAL NOT NULL,
                    updated_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                -- Everyday tools (modules/pluto/everyday.py): monthly bills and a ledger of money between people.
                CREATE TABLE IF NOT EXISTS bills (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    name       TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    amount     REAL NOT NULL,
                    due_day    INTEGER NOT NULL CHECK (due_day BETWEEN 1 AND 31),
                    category   TEXT NOT NULL DEFAULT 'Bills',
                    paid_month TEXT
                );

                CREATE TABLE IF NOT EXISTS ious (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    person     TEXT NOT NULL COLLATE NOCASE,
                    amount     REAL NOT NULL,       -- positive: they owe you; negative: you owe them
                    note       TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT (date('now'))
                );

                CREATE TABLE IF NOT EXISTS bonds (
                    id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    name      TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    face      REAL NOT NULL,
                    coupon    REAL NOT NULL,
                    maturity  TEXT NOT NULL,
                    freq      INTEGER NOT NULL DEFAULT 2,
                    price     REAL NOT NULL,
                    quantity  REAL NOT NULL,
                    rating    TEXT NOT NULL DEFAULT '',
                    kind      TEXT NOT NULL DEFAULT 'bond'
                );

                CREATE TABLE IF NOT EXISTS decisions (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    decided_on  TEXT NOT NULL,
                    decision    TEXT NOT NULL,
                    reason      TEXT NOT NULL DEFAULT '',
                    expected    TEXT NOT NULL DEFAULT '',
                    review_on   TEXT NOT NULL DEFAULT '',
                    outcome     TEXT NOT NULL DEFAULT '',
                    verdict     TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS goals (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    name         TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    target_today REAL NOT NULL,
                    due_date     TEXT NOT NULL,
                    inflation    REAL NOT NULL,
                    return_pct   REAL NOT NULL,
                    saved        REAL NOT NULL DEFAULT 0,
                    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    @contextmanager
    def transaction(self) -> Generator:
        """Context manager for transactions (explicit BEGIN/COMMIT).

        Yields:
            Each item in turn.
        """
        with self._lock, self._conn.guard:       # readers wait for COMMIT too
            cursor = self._conn.cursor()
            try:
                cursor.execute("BEGIN IMMEDIATE")
                yield cursor
                cursor.execute("COMMIT")
            except Exception:
                cursor.execute("ROLLBACK")
                raise
            finally:
                cursor.close()

    # ---- Expenses ----

    def log_expense(self, amount: float, description: str, category: str,
                    logged_at: Optional[str] = None) -> int:
        """``logged_at`` ("YYYY-MM-DD HH:MM:SS", UTC) is for imports and tests;
        normally the database stamps the time itself.

        Args:
            amount (float): Amount of money.
            description (str): What the money was spent on.
            category (str): Category name.
            logged_at (Optional[str]): When it happened; now when left out.

        Returns:
            int: The number of the new entry.
        """
        with self.transaction() as cur:
            if logged_at is None:
                cur.execute(
                    """
                    INSERT INTO expenses (amount, description, category)
                    VALUES (?, ?, ?)
                    """,
                    (amount, _cs.encrypt_text(description), category),
                )
            else:
                cur.execute(
                    """
                    INSERT INTO expenses (amount, description, category, logged_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (amount, _cs.encrypt_text(description), category, logged_at),
                )
            return cur.lastrowid

    def get_expenses_between(self, start: str, end: str) -> list[dict]:
        """Expenses with ``start <= logged_at < end`` (ISO dates), oldest first.

        Args:
            start (str): Start of the range.
            end (str): End of the range.

        Returns:
            list[dict]: Expenses with ``start <= logged_at < end`` (ISO dates), oldest first.
        """
        cur = self._conn.execute(
            "SELECT * FROM expenses WHERE logged_at >= ? AND logged_at < ? ORDER BY logged_at",
            (start, end),
        )
        return [dict(r) for r in cur.fetchall()]

    def get_totals_between(self, start: str, end: str) -> list[dict]:
        """Add up the spending of a period by category.

        Args:
            start (str): Start of the range.
            end (str): End of the range.

        Returns:
            list[dict]: The spending of a period by category.
        """
        cur = self._conn.execute(
            """
            SELECT category, SUM(amount) AS total, COUNT(*) AS count
            FROM expenses WHERE logged_at >= ? AND logged_at < ?
            GROUP BY category ORDER BY total DESC
            """,
            (start, end),
        )
        return [dict(r) for r in cur.fetchall()]

    # ---- Budgets, settings, alert markers ----

    def set_budget(self, category: str, monthly_limit: float) -> None:
        """Set a monthly budget.

        Args:
            category (str): Category name.
            monthly_limit (float): What you want to spend each month at most.
        """
        with self.transaction() as cur:
            cur.execute(
                """
                INSERT INTO budgets (category, monthly_limit) VALUES (?, ?)
                ON CONFLICT(category) DO UPDATE
                    SET monthly_limit = excluded.monthly_limit, updated_at = CURRENT_TIMESTAMP
                """,
                (category, monthly_limit),
            )

    def get_budgets(self) -> dict[str, float]:
        """The budgets.

        Returns:
            dict[str, float]: The budgets.
        """
        cur = self._conn.execute("SELECT category, monthly_limit FROM budgets ORDER BY category")
        return {r["category"]: float(r["monthly_limit"]) for r in cur.fetchall()}

    def delete_budget(self, category: str) -> bool:
        """Remove a budget.

        Args:
            category (str): Category name.

        Returns:
            bool: True if there was something to change, otherwise False.
        """
        with self.transaction() as cur:
            cur.execute("DELETE FROM budgets WHERE category = ?", (category,))
            return cur.rowcount > 0

    # ---- Bills and IOUs (everyday.py) ----

    def upsert_bill(self, name: str, amount: float, due_day: int, category: str = "Bills") -> None:
        """Save a bill, or change it.

        Args:
            name (str): Name to use.
            amount (float): Amount of money.
            due_day (int): The day of the month on which it is due.
            category (str): Category name. Defaults to ``'Bills'``.
        """
        with self.transaction() as cur:
            cur.execute(
                """
                INSERT INTO bills (name, amount, due_day, category) VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET amount = excluded.amount, due_day = excluded.due_day,
                    category = excluded.category
                """,
                (name, amount, due_day, category),
            )

    def get_bills(self) -> list[dict]:
        """The bills.

        Returns:
            list[dict]: The bills.
        """
        cur = self._conn.execute(
            "SELECT name, amount, due_day, category, paid_month FROM bills ORDER BY due_day, name COLLATE NOCASE")
        return [dict(r) for r in cur.fetchall()]

    def delete_bill(self, name: str) -> bool:
        """Remove a bill.

        Args:
            name (str): Name to use.

        Returns:
            bool: True if there was something to change, otherwise False.
        """
        with self.transaction() as cur:
            cur.execute("DELETE FROM bills WHERE name = ?", (name,))
            return cur.rowcount > 0

    def set_bill_paid(self, name: str, month: str) -> bool:
        """Note that a bill is paid for this month.

        Args:
            name (str): Name to use.
            month (str): The month as ``YYYY-MM``.

        Returns:
            bool: True if there was something to change, otherwise False.
        """
        with self.transaction() as cur:
            cur.execute("UPDATE bills SET paid_month = ? WHERE name = ?", (month, name))
            return cur.rowcount > 0

    def add_iou(self, person: str, amount: float, note: str = "", created_on: Optional[str] = None) -> None:
        """Note that somebody owes you, or you them.

        Args:
            person (str): The person's name.
            amount (float): Amount of money.
            note (str): Note text. Defaults to ``''``.
            created_on (Optional[str]): The day it began; today when left out.
        """
        with self.transaction() as cur:
            # Keep one spelling per person: the first one used, whatever case later entries are typed in.
            cur.execute("SELECT person FROM ious WHERE person = ? COLLATE NOCASE ORDER BY id LIMIT 1", (person,))
            row = cur.fetchone()
            cur.execute("INSERT INTO ious (person, amount, note, created_at) VALUES (?, ?, ?, COALESCE(?, date('now', 'localtime')))",
                        (row["person"] if row else person, amount, note, created_on))

    def get_iou_totals(self) -> list[dict]:
        """Net per person, largest first. Positive: they owe you. People who net to zero are left out.

        Returns:
            list[dict]: Net per person, largest first.
        """
        cur = self._conn.execute(
            "SELECT person, ROUND(SUM(amount), 2) AS net, COUNT(*) AS entries FROM ious GROUP BY person COLLATE NOCASE "
            "HAVING ABS(SUM(amount)) > 0.004 ORDER BY ABS(SUM(amount)) DESC, person COLLATE NOCASE")
        return [dict(r) for r in cur.fetchall()]

    def count_iou_people(self) -> int:
        """Count the people with open debts.

        Returns:
            int: The computed iou people.
        """
        return int(self._conn.execute("SELECT COUNT(DISTINCT person COLLATE NOCASE) FROM ious").fetchone()[0])

    # ---- Loans and goals (wealth.py) ----

    def upsert_loan(self, name: str, balance: float, annual_rate: float, emi: float) -> None:
        """Save a loan, or change it.

        Args:
            name (str): Name to use.
            balance (float): What is still owed.
            annual_rate (float): The interest per year in percent.
            emi (float): The monthly payment.
        """
        with self.transaction() as cur:
            cur.execute(
                """
                INSERT INTO loans (name, balance, annual_rate, emi) VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET balance = excluded.balance,
                    annual_rate = excluded.annual_rate, emi = excluded.emi,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (name, balance, annual_rate, emi),
            )

    def get_loans(self) -> list[dict]:
        """The loans.

        Returns:
            list[dict]: The loans.
        """
        cur = self._conn.execute(
            "SELECT name, balance, annual_rate, emi FROM loans ORDER BY name COLLATE NOCASE")
        return [dict(r) for r in cur.fetchall()]

    def delete_loan(self, name: str) -> bool:
        """Remove a loan.

        Args:
            name (str): Name to use.

        Returns:
            bool: True if there was something to change, otherwise False.
        """
        with self.transaction() as cur:
            cur.execute("DELETE FROM loans WHERE name = ?", (name,))
            return cur.rowcount > 0

    def total_loan_emi(self) -> float:
        """Add up the monthly payments of all loans.

        Returns:
            float: The monthly payments of all loans.
        """
        row = self._conn.execute("SELECT COALESCE(SUM(emi), 0) AS t FROM loans").fetchone()
        return float(row["t"])

    def upsert_goal(self, name: str, target_today: float, due_date: str, inflation: float,
                    return_pct: float, saved: float, created_on: Optional[str] = None) -> None:
        """Add or restate a goal. *created_on* (ISO date) is the day the target is priced in; default today.

        Args:
            name (str): Name to use.
            target_today (float): What the goal would cost today.
            due_date (str): The day by which it should be done.
            inflation (float): How much prices rise in a year.
            return_pct (float): The return in a year, in percent.
            saved (float): What you have saved.
            created_on (Optional[str]): *created_on* (ISO date) is the day the target is priced in; default
                today.
        """
        with self.transaction() as cur:
            cur.execute(
                """
                INSERT INTO goals (name, target_today, due_date, inflation, return_pct, saved, created_at)
                VALUES (?, ?, ?, ?, ?, ?, COALESCE(?, date('now', 'localtime')))
                ON CONFLICT(name) DO UPDATE SET target_today = excluded.target_today,
                    due_date = excluded.due_date, inflation = excluded.inflation,
                    return_pct = excluded.return_pct, saved = excluded.saved,
                    created_at = excluded.created_at
                """,
                (name, target_today, due_date, inflation, return_pct, saved, created_on),
            )

    def get_goals(self) -> list[dict]:
        """The savings goals.

        Returns:
            list[dict]: The savings goals.
        """
        cur = self._conn.execute(
            "SELECT name, target_today, due_date, inflation, return_pct, saved, created_at FROM goals "
            "ORDER BY due_date, name COLLATE NOCASE")
        return [dict(r) for r in cur.fetchall()]

    def add_to_goal(self, name: str, amount: float) -> Optional[float]:
        """Add *amount* to a goal's saved total; the new total, or None if there is no such goal.

        Args:
            name (str): Name to use.
            amount (float): The amount of money.

        Returns:
            Optional[float]: The number.
        """
        with self.transaction() as cur:
            cur.execute("UPDATE goals SET saved = MAX(0, saved + ?) WHERE name = ?", (amount, name))
            if cur.rowcount == 0:
                return None
            cur.execute("SELECT saved FROM goals WHERE name = ?", (name,))
            return float(cur.fetchone()["saved"])

    def delete_goal(self, name: str) -> bool:
        """Remove a savings goal.

        Args:
            name (str): Name to use.

        Returns:
            bool: True if there was something to change, otherwise False.
        """
        with self.transaction() as cur:
            cur.execute("DELETE FROM goals WHERE name = ?", (name,))
            return cur.rowcount > 0

    # ---- bonds (modules/pluto/fixed_income.py) ----

    def upsert_bond(self, name: str, face: float, coupon: float, maturity: str, freq: int, price: float,
                    quantity: float, rating: str = "", kind: str = "bond") -> None:
        """Save a bond, or change it.

        Args:
            name (str): Name to use.
            face (float): What the bond pays back at the end.
            coupon (float): The bond's yearly interest in percent.
            maturity (str): When the bond ends.
            freq (int): How often a year the bond pays.
            price (float): The bond's price.
            quantity (float): How many pieces.
            rating (str): How safe the bond is, such as ``AA+``. Defaults to ``''``.
            kind (str): Kind of item. Defaults to ``'bond'``.
        """
        with self.transaction() as cur:
            cur.execute(
                """
                INSERT INTO bonds (name, face, coupon, maturity, freq, price, quantity, rating, kind)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET face = excluded.face, coupon = excluded.coupon,
                    maturity = excluded.maturity, freq = excluded.freq, price = excluded.price,
                    quantity = excluded.quantity, rating = excluded.rating, kind = excluded.kind
                """,
                (name, face, coupon, maturity, freq, price, quantity, rating, kind),
            )

    def get_bonds(self) -> list[dict]:
        """The bonds.

        Returns:
            list[dict]: The bonds.
        """
        cur = self._conn.execute("SELECT name, face, coupon, maturity, freq, price, quantity, rating, kind FROM bonds "
                                 "ORDER BY maturity, name COLLATE NOCASE")
        return [dict(r) for r in cur.fetchall()]

    def delete_bond(self, name: str) -> bool:
        """Remove a bond.

        Args:
            name (str): Name to use.

        Returns:
            bool: True if there was something to change, otherwise False.
        """
        with self.transaction() as cur:
            cur.execute("DELETE FROM bonds WHERE name = ?", (name,))
            return cur.rowcount > 0

    # ---- decision journal (modules/pluto/lifeplan.py) ----

    def add_decision(self, decided_on: str, decision: str, reason: str, expected: str, review_on: str) -> int:
        """Save a money decision with its reason.

        Args:
            decided_on (str): The day of the decision.
            decision (str): What you decided.
            reason (str): Why.
            expected (str): What you expect to happen.
            review_on (str): When to look back at it.

        Returns:
            int: The number of the new entry.
        """
        with self.transaction() as cur:
            cur.execute("INSERT INTO decisions (decided_on, decision, reason, expected, review_on) VALUES (?, ?, ?, ?, ?)",
                        (decided_on, decision, reason, expected, review_on))
            return cur.lastrowid

    def get_decisions(self) -> list[dict]:
        """The money decisions, the latest first.

        Returns:
            list[dict]: The money decisions, the latest first.
        """
        cur = self._conn.execute("SELECT * FROM decisions ORDER BY decided_on DESC, id DESC")
        return [dict(r) for r in cur.fetchall()]

    def review_decision(self, decision_id: int, outcome: str, verdict: str) -> bool:
        """Save how a money decision turned out.

        Args:
            decision_id (int): Identifier of the decision.
            outcome (str): How it turned out.
            verdict (str): Whether it was good.

        Returns:
            bool: True if there was something to change, otherwise False.
        """
        with self.transaction() as cur:
            cur.execute("UPDATE decisions SET outcome = ?, verdict = ? WHERE id = ?", (outcome, verdict, decision_id))
            return cur.rowcount > 0

    def set_setting(self, key: str, value: str) -> None:
        """Save a setting.

        Args:
            key (str): Lookup key.
            value (str): The value to work on.
        """
        with self.transaction() as cur:
            cur.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def get_setting(self, key: str) -> Optional[str]:
        """Read a setting.

        Args:
            key (str): Lookup key.

        Returns:
            Optional[str]: A setting.
        """
        row = self._conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def delete_setting(self, key: str) -> bool:
        """Remove a setting; True if it existed.

        Args:
            key (str): Lookup key.

        Returns:
            bool: True if there was something to change, otherwise False.
        """
        with self.transaction() as cur:
            cur.execute("DELETE FROM settings WHERE key = ?", (key,))
            return cur.rowcount > 0

    def alert_already_sent(self, key: str) -> bool:
        """Whether an alert was already sent.

        Args:
            key (str): Lookup key.

        Returns:
            bool: True if an alert was already sent, otherwise False.
        """
        return self._conn.execute("SELECT 1 FROM alerts_sent WHERE key = ?", (key,)).fetchone() is not None

    def mark_alert_sent(self, key: str) -> None:
        """Note that an alert was sent.

        Args:
            key (str): Lookup key.
        """
        with self.transaction() as cur:
            cur.execute("INSERT OR IGNORE INTO alerts_sent (key) VALUES (?)", (key,))

    def get_expenses(self, limit: int = 100) -> list[dict]:
        """The latest expenses.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``100``.

        Returns:
            list[dict]: The latest expenses.
        """
        cur = self._conn.execute(
            """
            SELECT * FROM expenses
            ORDER BY logged_at DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [dict(r) for r in cur.fetchall()]

    def get_totals_by_category(self) -> list[dict]:
        """Add up all spending by category.

        Returns:
            list[dict]: All spending by category.
        """
        cur = self._conn.execute(
            """
            SELECT
                category,
                SUM(amount) AS total,
                COUNT(*) AS count
            FROM expenses
            GROUP BY category
            ORDER BY total DESC
            """
        )
        return [dict(r) for r in cur.fetchall()]

    def get_grand_total(self) -> float:
        """Add up all spending.

        Returns:
            float: All spending.
        """
        cur = self._conn.execute(
            "SELECT COALESCE(SUM(amount), 0) FROM expenses"
        )
        return cur.fetchone()[0]

    # ---- Investments ----

    def log_investment(
        self,
        name: str,
        type_: str,
        quantity: float,
        buy_price: float,
    ) -> int:
        """Save a purchase of an investment.

        Args:
            name (str): Name to use.
            type_ (str): Which kind it is.
            quantity (float): How many pieces.
            buy_price (float): What was paid for one piece.

        Returns:
            int: The number of the new entry.
        """
        with self.transaction() as cur:
            cur.execute(
                """
                INSERT INTO investments (name, type, quantity, buy_price)
                VALUES (?, ?, ?, ?)
                """,
                (name, type_, quantity, buy_price),
            )
            return cur.lastrowid

    def get_investments(self) -> list[dict]:
        """The investments.

        Returns:
            list[dict]: The investments.
        """
        cur = self._conn.execute(
            """
            SELECT * FROM investments
            ORDER BY logged_at DESC
            """
        )
        return [dict(r) for r in cur.fetchall()]

    def rename_investment(self, row_id: int, name: str, quantity: Optional[float] = None, price: Optional[float] = None) -> None:
        """Correct a holding's name, and fill in its number and price where they are missing.

        Args:
            row_id (int): The holding.
            name (str): Its name.
            quantity (Optional[float]): How many. Optional.
            price (Optional[float]): What one cost. Optional.
        """
        with self.transaction() as cur:
            cur.execute("UPDATE investments SET name = ?, quantity = COALESCE(quantity, ?), buy_price = COALESCE(buy_price, ?) WHERE id = ?",
                        (name, quantity, price, row_id))

    def close(self) -> None:
        """Close the database."""
        self._conn.close()


# Backward compatibility functions (use DatabaseManager instead)
def get_pg_connection():
    """Deprecated: use DatabaseManager.get_pg_connection.

    Raises:
        NotImplementedError: Always; subclasses provide the implementation.
    """
    raise NotImplementedError("Use DatabaseManager.get_pg_connection context manager.")


def get_redis_client():
    """Deprecated: use DatabaseManager.get_redis_client.

    Raises:
        NotImplementedError: Always; subclasses provide the implementation.
    """
    raise NotImplementedError("Use DatabaseManager.get_redis_client.")


def get_vector_db():
    """Deprecated: use DatabaseManager.get_qdrant_client.

    Raises:
        NotImplementedError: Always; subclasses provide the implementation.
    """
    raise NotImplementedError("Use DatabaseManager.get_qdrant_client.")