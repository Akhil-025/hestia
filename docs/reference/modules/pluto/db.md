# modules/pluto/db.py

[Source](../../../../modules/pluto/db.py) · [Index](../../README.md)

Database connections with pooling and context managers.

## DatabaseManager

```python
class DatabaseManager
```

Manages database connections with pooling and lazy initialization.

### DatabaseManager.__init__

```python
__init__(config: PlutoConfig)
```

Initialise the ``DatabaseManager``.

**Arguments**

- `config` (`PlutoConfig`): Configuration mapping.

### DatabaseManager.get_instance

```python
get_instance(config: PlutoConfig) -> 'DatabaseManager'
```

The one connection that is shared.

**Arguments**

- `config` (`PlutoConfig`): Configuration mapping.

**Returns**

- `'DatabaseManager'`: The one connection that is shared.

### DatabaseManager._init_redis

```python
_init_redis() -> None
```

Initialize Redis client with connection pooling.

### DatabaseManager._init_qdrant

```python
_init_qdrant() -> None
```

Initialize Qdrant client.

### DatabaseManager._init_pg_pool

```python
_init_pg_pool() -> None
```

Initialize PostgreSQL connection pool.

### DatabaseManager.get_pg_connection

```python
get_pg_connection() -> Generator
```

Context manager for PostgreSQL connections.

**Yields**

- Each item in turn.

### DatabaseManager.get_redis_client

```python
get_redis_client() -> redis.Redis
```

The connection to Redis, if there is one.

**Returns**

- `redis.Redis`: The connection to Redis, if there is one.

### DatabaseManager.get_qdrant_client

```python
get_qdrant_client() -> 'QdrantClient'
```

The connection to Qdrant, if there is one.

**Returns**

- `QdrantClient`: The connection to Qdrant, if there is one.

### DatabaseManager.close_all

```python
close_all() -> None
```

Close all connections.

## PlutoDB

```python
class PlutoDB
```

Lightweight local SQLite database with improved thread safety.
Stores expenses and investments.

### PlutoDB.__init__

```python
__init__(db_path: str)
```

Initialise the ``PlutoDB``.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file.

### PlutoDB._init_schema

```python
_init_schema() -> None
```

Create the tables that don't exist yet.

### PlutoDB.transaction

```python
transaction() -> Generator
```

Context manager for transactions (explicit BEGIN/COMMIT).

**Yields**

- Each item in turn.

### PlutoDB.log_expense

```python
log_expense(amount: float, description: str, category: str, logged_at: Optional[str]=None) -> int
```

``logged_at`` ("YYYY-MM-DD HH:MM:SS", UTC) is for imports and tests;
normally the database stamps the time itself.

**Arguments**

- `amount` (`float`): Amount of money.
- `description` (`str`): What the money was spent on.
- `category` (`str`): Category name.
- `logged_at` (`Optional[str]`): When it happened; now when left out.

**Returns**

- `int`: The number of the new entry.

### PlutoDB.get_expenses_between

```python
get_expenses_between(start: str, end: str) -> list[dict]
```

Expenses with ``start <= logged_at < end`` (ISO dates), oldest first.

**Arguments**

- `start` (`str`): Start of the range.
- `end` (`str`): End of the range.

**Returns**

- `list[dict]`: Expenses with ``start <= logged_at < end`` (ISO dates), oldest first.

### PlutoDB.get_totals_between

```python
get_totals_between(start: str, end: str) -> list[dict]
```

Add up the spending of a period by category.

**Arguments**

- `start` (`str`): Start of the range.
- `end` (`str`): End of the range.

**Returns**

- `list[dict]`: The spending of a period by category.

### PlutoDB.set_budget

```python
set_budget(category: str, monthly_limit: float) -> None
```

Set a monthly budget.

**Arguments**

- `category` (`str`): Category name.
- `monthly_limit` (`float`): What you want to spend each month at most.

### PlutoDB.get_budgets

```python
get_budgets() -> dict[str, float]
```

The budgets.

**Returns**

- `dict[str, float]`: The budgets.

### PlutoDB.delete_budget

```python
delete_budget(category: str) -> bool
```

Remove a budget.

**Arguments**

- `category` (`str`): Category name.

**Returns**

- `bool`: True if there was something to change, otherwise False.

### PlutoDB.upsert_bill

```python
upsert_bill(name: str, amount: float, due_day: int, category: str='Bills') -> None
```

Save a bill, or change it.

**Arguments**

- `name` (`str`): Name to use.
- `amount` (`float`): Amount of money.
- `due_day` (`int`): The day of the month on which it is due.
- `category` (`str`): Category name. Defaults to ``'Bills'``.

### PlutoDB.get_bills

```python
get_bills() -> list[dict]
```

The bills.

**Returns**

- `list[dict]`: The bills.

### PlutoDB.delete_bill

```python
delete_bill(name: str) -> bool
```

Remove a bill.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `bool`: True if there was something to change, otherwise False.

### PlutoDB.set_bill_paid

```python
set_bill_paid(name: str, month: str) -> bool
```

Note that a bill is paid for this month.

**Arguments**

- `name` (`str`): Name to use.
- `month` (`str`): The month as ``YYYY-MM``.

**Returns**

- `bool`: True if there was something to change, otherwise False.

### PlutoDB.add_iou

```python
add_iou(person: str, amount: float, note: str='', created_on: Optional[str]=None) -> None
```

Note that somebody owes you, or you them.

**Arguments**

- `person` (`str`): The person's name.
- `amount` (`float`): Amount of money.
- `note` (`str`): Note text. Defaults to ``''``.
- `created_on` (`Optional[str]`): The day it began; today when left out.

### PlutoDB.get_iou_totals

```python
get_iou_totals() -> list[dict]
```

Net per person, largest first. Positive: they owe you. People who net to zero are left out.

**Returns**

- `list[dict]`: Net per person, largest first.

### PlutoDB.count_iou_people

```python
count_iou_people() -> int
```

Count the people with open debts.

**Returns**

- `int`: The computed iou people.

### PlutoDB.upsert_loan

```python
upsert_loan(name: str, balance: float, annual_rate: float, emi: float) -> None
```

Save a loan, or change it.

**Arguments**

- `name` (`str`): Name to use.
- `balance` (`float`): What is still owed.
- `annual_rate` (`float`): The interest per year in percent.
- `emi` (`float`): The monthly payment.

### PlutoDB.get_loans

```python
get_loans() -> list[dict]
```

The loans.

**Returns**

- `list[dict]`: The loans.

### PlutoDB.delete_loan

```python
delete_loan(name: str) -> bool
```

Remove a loan.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `bool`: True if there was something to change, otherwise False.

### PlutoDB.total_loan_emi

```python
total_loan_emi() -> float
```

Add up the monthly payments of all loans.

**Returns**

- `float`: The monthly payments of all loans.

### PlutoDB.upsert_goal

```python
upsert_goal(name: str, target_today: float, due_date: str, inflation: float, return_pct: float, saved: float, created_on: Optional[str]=None) -> None
```

Add or restate a goal. *created_on* (ISO date) is the day the target is priced in; default today.

**Arguments**

- `name` (`str`): Name to use.
- `target_today` (`float`): What the goal would cost today.
- `due_date` (`str`): The day by which it should be done.
- `inflation` (`float`): How much prices rise in a year.
- `return_pct` (`float`): The return in a year, in percent.
- `saved` (`float`): What you have saved.
- `created_on` (`Optional[str]`): *created_on* (ISO date) is the day the target is priced in; default
  today.

### PlutoDB.get_goals

```python
get_goals() -> list[dict]
```

The savings goals.

**Returns**

- `list[dict]`: The savings goals.

### PlutoDB.add_to_goal

```python
add_to_goal(name: str, amount: float) -> Optional[float]
```

Add *amount* to a goal's saved total; the new total, or None if there is no such goal.

**Arguments**

- `name` (`str`): Name to use.
- `amount` (`float`): The amount of money.

**Returns**

- `Optional[float]`: The number.

### PlutoDB.delete_goal

```python
delete_goal(name: str) -> bool
```

Remove a savings goal.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `bool`: True if there was something to change, otherwise False.

### PlutoDB.upsert_bond

```python
upsert_bond(name: str, face: float, coupon: float, maturity: str, freq: int, price: float, quantity: float, rating: str='', kind: str='bond') -> None
```

Save a bond, or change it.

**Arguments**

- `name` (`str`): Name to use.
- `face` (`float`): What the bond pays back at the end.
- `coupon` (`float`): The bond's yearly interest in percent.
- `maturity` (`str`): When the bond ends.
- `freq` (`int`): How often a year the bond pays.
- `price` (`float`): The bond's price.
- `quantity` (`float`): How many pieces.
- `rating` (`str`): How safe the bond is, such as ``AA+``. Defaults to ``''``.
- `kind` (`str`): Kind of item. Defaults to ``'bond'``.

### PlutoDB.get_bonds

```python
get_bonds() -> list[dict]
```

The bonds.

**Returns**

- `list[dict]`: The bonds.

### PlutoDB.delete_bond

```python
delete_bond(name: str) -> bool
```

Remove a bond.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `bool`: True if there was something to change, otherwise False.

### PlutoDB.add_decision

```python
add_decision(decided_on: str, decision: str, reason: str, expected: str, review_on: str) -> int
```

Save a money decision with its reason.

**Arguments**

- `decided_on` (`str`): The day of the decision.
- `decision` (`str`): What you decided.
- `reason` (`str`): Why.
- `expected` (`str`): What you expect to happen.
- `review_on` (`str`): When to look back at it.

**Returns**

- `int`: The number of the new entry.

### PlutoDB.get_decisions

```python
get_decisions() -> list[dict]
```

The money decisions, the latest first.

**Returns**

- `list[dict]`: The money decisions, the latest first.

### PlutoDB.review_decision

```python
review_decision(decision_id: int, outcome: str, verdict: str) -> bool
```

Save how a money decision turned out.

**Arguments**

- `decision_id` (`int`): Identifier of the decision.
- `outcome` (`str`): How it turned out.
- `verdict` (`str`): Whether it was good.

**Returns**

- `bool`: True if there was something to change, otherwise False.

### PlutoDB.set_setting

```python
set_setting(key: str, value: str) -> None
```

Save a setting.

**Arguments**

- `key` (`str`): Lookup key.
- `value` (`str`): The value to work on.

### PlutoDB.get_setting

```python
get_setting(key: str) -> Optional[str]
```

Read a setting.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `Optional[str]`: A setting.

### PlutoDB.delete_setting

```python
delete_setting(key: str) -> bool
```

Remove a setting; True if it existed.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `bool`: True if there was something to change, otherwise False.

### PlutoDB.alert_already_sent

```python
alert_already_sent(key: str) -> bool
```

Whether an alert was already sent.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `bool`: True if an alert was already sent, otherwise False.

### PlutoDB.mark_alert_sent

```python
mark_alert_sent(key: str) -> None
```

Note that an alert was sent.

**Arguments**

- `key` (`str`): Lookup key.

### PlutoDB.get_expenses

```python
get_expenses(limit: int=100) -> list[dict]
```

The latest expenses.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``100``.

**Returns**

- `list[dict]`: The latest expenses.

### PlutoDB.get_totals_by_category

```python
get_totals_by_category() -> list[dict]
```

Add up all spending by category.

**Returns**

- `list[dict]`: All spending by category.

### PlutoDB.get_grand_total

```python
get_grand_total() -> float
```

Add up all spending.

**Returns**

- `float`: All spending.

### PlutoDB.log_investment

```python
log_investment(name: str, type_: str, quantity: float, buy_price: float) -> int
```

Save a purchase of an investment.

**Arguments**

- `name` (`str`): Name to use.
- `type_` (`str`): Which kind it is.
- `quantity` (`float`): How many pieces.
- `buy_price` (`float`): What was paid for one piece.

**Returns**

- `int`: The number of the new entry.

### PlutoDB.get_investments

```python
get_investments() -> list[dict]
```

The investments.

**Returns**

- `list[dict]`: The investments.

### PlutoDB.rename_investment

```python
rename_investment(row_id: int, name: str, quantity: Optional[float]=None, price: Optional[float]=None) -> None
```

Correct a holding's name, and fill in its number and price where they are missing.

**Arguments**

- `row_id` (`int`): The holding.
- `name` (`str`): Its name.
- `quantity` (`Optional[float]`): How many. Optional.
- `price` (`Optional[float]`): What one cost. Optional.

### PlutoDB.close

```python
close() -> None
```

Close the database.

## get_pg_connection

```python
get_pg_connection()
```

Deprecated: use DatabaseManager.get_pg_connection.

**Raises**

- `NotImplementedError`: Always; subclasses provide the implementation.

## get_redis_client

```python
get_redis_client()
```

Deprecated: use DatabaseManager.get_redis_client.

**Raises**

- `NotImplementedError`: Always; subclasses provide the implementation.

## get_vector_db

```python
get_vector_db()
```

Deprecated: use DatabaseManager.get_qdrant_client.

**Raises**

- `NotImplementedError`: Always; subclasses provide the implementation.
