# modules/pluto/engine.py

[Source](../../../../modules/pluto/engine.py) · [Index](../../README.md)

PlutoEngine coordinator with dependency injection and health checks.

## PlutoEngine

```python
class PlutoEngine(BaseModule)
```

Coordinator module routing to personal finance and market intelligence subsystems.

### PlutoEngine.__init__

```python
__init__(config: Optional[PlutoConfig]=None, ollama_cfg: Optional[dict]=None, pf_manager: Optional[PersonalFinanceManager]=None, mi_manager: Optional[MarketIntelligenceManager]=None, llm_client: Optional[LLMClient]=None, kimi_client: Optional[Any]=None, db_manager: Optional[DatabaseManager]=None, metrics: Optional[MetricsCollector]=None, portfolio_optimizer: Optional[Any]=None, backtester: Optional[Any]=None, forecaster: Optional[Any]=None, advisor: Optional[Any]=None, planner: Optional[Any]=None, fpwm: Optional[Any]=None, wealth: Optional[Any]=None, everyday: Optional[Any]=None, rebalancer: Optional[Any]=None, receipts: Optional[Any]=None, explainer: Optional[Any]=None, networth: Optional[Any]=None, broker_sync: Optional[Any]=None, price_alerts: Optional[Any]=None, risk: Optional[Any]=None, fixed_income: Optional[Any]=None, fundamentals: Optional[Any]=None, quant: Optional[Any]=None, lifeplan: Optional[Any]=None) -> None
```

`ollama_cfg` mirrors the `{host, port, model}` dict every other
Hestia engine (Apollo, Ares, Orpheus, Dionysus, ...) accepts from
main.py's shared `laptop_config.yaml` -> `ollama:` section. It's
merged into `PlutoConfig` here so Pluto stays wired to the same
Ollama instance as the rest of the app instead of silently falling
back to its own hardcoded defaults.

**Arguments**

- `config` (`Optional[PlutoConfig]`): Configuration mapping. Optional.
- `ollama_cfg` (`Optional[dict]`): Ollama settings (``model``, ``host``, ``port``). Optional.
- `pf_manager` (`Optional[PersonalFinanceManager]`): The part of Pluto that does this work;
  made on its own when left out.
- `mi_manager` (`Optional[MarketIntelligenceManager]`): The part of Pluto that does this work;
  made on its own when left out.
- `llm_client` (`Optional[LLMClient]`): The language model. Optional.
- `kimi_client` (`Optional[Any]`): The language model in the cloud, if you have one. Optional.
- `db_manager` (`Optional[DatabaseManager]`): The money database. Optional.
- `metrics` (`Optional[MetricsCollector]`): Counts and times the calls. Optional.
- `portfolio_optimizer` (`Optional[Any]`): The part of Pluto that does this work; made on its
  own when left out.
- `backtester` (`Optional[Any]`): The part of Pluto that does this work; made on its own when
  left out.
- `forecaster` (`Optional[Any]`): The part of Pluto that does this work; made on its own when
  left out.
- `advisor` (`Optional[Any]`): The money advisor, if there is one. Optional.
- `planner` (`Optional[Any]`): The part of Pluto that does this work; made on its own when
  left out.
- `fpwm` (`Optional[Any]`): The part of Pluto that does this work; made on its own when left
  out.
- `wealth` (`Optional[Any]`): The part of Pluto that does this work; made on its own when left
  out.
- `everyday` (`Optional[Any]`): The part of Pluto that does this work; made on its own when
  left out.
- `rebalancer` (`Optional[Any]`): The part of Pluto that does this work; made on its own when
  left out.
- `receipts` (`Optional[Any]`): The part of Pluto that does this work; made on its own when
  left out.
- `explainer` (`Optional[Any]`): The part of Pluto that does this work; made on its own when
  left out.
- `networth` (`Optional[Any]`): The part of Pluto that does this work; made on its own when
  left out.
- `broker_sync` (`Optional[Any]`): The part of Pluto that does this work; made on its own when
  left out.
- `price_alerts` (`Optional[Any]`): The part of Pluto that does this work; made on its own
  when left out.
- `risk` (`Optional[Any]`): The part of Pluto that does this work; made on its own when left
  out.
- `fixed_income` (`Optional[Any]`): The part of Pluto that does this work; made on its own
  when left out.
- `fundamentals` (`Optional[Any]`): The part of Pluto that does this work; made on its own
  when left out.
- `quant` (`Optional[Any]`): The part of Pluto that does this work; made on its own when left
  out.
- `lifeplan` (`Optional[Any]`): The part of Pluto that does this work; made on its own when
  left out.

### PlutoEngine._live_price

```python
_live_price(name: str, asset_type: str) -> Optional[float]
```

Live price via the personal-finance fetcher; None when unavailable.

**Arguments**

- `name` (`str`): Name to use.
- `asset_type` (`str`): The kind of investment: share, fund or cryptocurrency.

**Returns**

- `Optional[float]`: The number.

### PlutoEngine._fx_rate

```python
_fx_rate(src: str, dst: str) -> float
```

The rate between two currencies.

**Arguments**

- `src` (`str`): Source path or text.
- `dst` (`str`): The currency to change into.

**Returns**

- `float`: The rate between two currencies.

### PlutoEngine._receipt_category

```python
_receipt_category(description: str, amount: float) -> str
```

Guess the category of a receipt.

**Arguments**

- `description` (`str`): What the money was spent on.
- `amount` (`float`): Amount of money.

**Returns**

- `str`: The category of a receipt.

### PlutoEngine._receipt_sanitize

```python
_receipt_sanitize(text: str) -> str
```

Make the text of a receipt safe to store.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The text of a receipt safe to store.

### PlutoEngine._market_db_connected

```python
_market_db_connected() -> bool
```

Whether the database for market data is connected.

**Returns**

- `bool`: True if the database for market data is connected, otherwise False.

### PlutoEngine._indicator_score

```python
_indicator_score(name: str) -> Optional[dict]
```

Rate a share by its indicators.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Optional[dict]`: The rating.

### PlutoEngine.check_risk_alerts

```python
check_risk_alerts() -> Optional[str]
```

Heartbeat hook: a sentence when a portfolio risk limit is breached (once a day, quiet hours respected), else None.

**Returns**

- `Optional[str]`: The text.

### PlutoEngine.check_price_alerts

```python
check_price_alerts() -> Optional[str]
```

Heartbeat hook: a sentence about big price moves or risky headlines, else None.

Never raises; opt-in (silent until set_price_alert has been used).

**Returns**

- `Optional[str]`: The text.

### PlutoEngine._export_dir

```python
_export_dir(db: Any) -> Optional[Path]
```

``<folder of pluto.db>/exports``, or None when the db has no real path.

**Arguments**

- `db` (`Any`): Database handle.

**Returns**

- `Optional[Path]`: The ``Path``.

### PlutoEngine.check_bill_alerts

```python
check_bill_alerts() -> Optional[str]
```

Heartbeat hook: a sentence about bills due within 3 days or overdue, else None.

Never raises; a failure here must not disturb the heartbeat's other jobs.

**Returns**

- `Optional[str]`: The text.

### PlutoEngine.check_goal_alerts

```python
check_goal_alerts() -> Optional[str]
```

Heartbeat hook: a sentence about savings goals that are due soon, overdue or well behind, else None.

Never raises; a failure here must not disturb the heartbeat's other jobs.

**Returns**

- `Optional[str]`: The text.

### PlutoEngine.check_budget_alerts

```python
check_budget_alerts() -> Optional[str]
```

Heartbeat hook: a sentence about budgets that just crossed 80% or their limit, else None.

Never raises; a failure here must not disturb the heartbeat's other jobs.

**Returns**

- `Optional[str]`: The text.

### PlutoEngine.advisor

```python
advisor() -> Any
```

Financial advisor agent, created lazily (imports langchain_core).

**Returns**

- `Any`: Financial advisor agent, created lazily (imports langchain_core).

### PlutoEngine.advisor

```python
advisor(value: Any) -> None
```

Set the advisor.

**Arguments**

- `value` (`Any`): The value to work on.

### PlutoEngine._build_config

```python
_build_config(ollama_cfg: Optional[dict]) -> PlutoConfig
```

Build a PlutoConfig, layering shared ollama_cfg over .env/defaults.

**Arguments**

- `ollama_cfg` (`Optional[dict]`): Ollama settings (``model``, ``host``, ``port``).

**Returns**

- `PlutoConfig`: A PlutoConfig.

### PlutoEngine._autopilot_review

```python
_autopilot_review() -> dict
```

What autopilot would propose today, without proposing anything.

Say, for example: "what would money autopilot do today".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PlutoEngine.run_background_jobs

```python
run_background_jobs() -> int
```

Heartbeat hook: make today's autopilot proposals, once a day.

**Returns**

- `int`: How many proposals were made.

### PlutoEngine._receipt_text

```python
_receipt_text(path: Any) -> str
```

The text on a receipt photo, read by Iris (which owns reading images).

When Iris isn't loaded, Tesseract is used directly, so receipts still work on a setup without Iris.

**Arguments**

- `path` (`Any`): The image path.

**Returns**

- `str`: The text read.

### PlutoEngine.on_receipt_detected

```python
on_receipt_detected(envelope: dict) -> None
```

Offer to log a receipt Iris has just read (``receipt.detected``); nothing is logged until you say yes.

**Arguments**

- `envelope` (`dict`): The event envelope.

### PlutoEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Return whether this module handles *intent*.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True if this module handles *intent*, otherwise False.

### PlutoEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Dispatch an intent to the appropriate sub-manager handler.
Never raises; all errors produce a graceful response dict.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PlutoEngine._handle_extra

```python
_handle_extra(intent: str, entities: dict) -> dict
```

routes. Each helper returns {response, data, confidence}.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PlutoEngine._handle_planning

```python
_handle_planning(intent: str, entities: dict) -> dict
```

Send a planning request to the method that answers it.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: The answer: its text (``response``), its ``data`` and the ``confidence`` that it
  is right.

### PlutoEngine.daily_score_parts

```python
daily_score_parts() -> list[dict]
```

Today's spending against the daily share of your monthly budgets (only when budgets are
set). Full marks at or under it, dropping to 0 at twice it.

**Returns**

- `list[dict]`: Today's spending against the daily share of your monthly budgets (only when
  budgets are set).

### PlutoEngine.inbox_items

```python
inbox_items() -> list[dict]
```

Bills overdue or due within a week, and budgets at 80% or more this month. Read-only.

**Returns**

- `list[dict]`: Bills overdue or due within a week, and budgets at 80% or more this month.

### PlutoEngine.query_bills_due

```python
query_bills_due(params: dict) -> list[dict]
```

Unpaid bills falling due soon (names and dates only), for the Oracle's collision check.

**Arguments**

- `params` (`dict`): ``days`` ahead to look (default 14).

**Returns**

- `list[dict]`: ``name`` and ``due`` (ISO date) of each bill due in the window.

### PlutoEngine.query_spend_spike

```python
query_spend_spike(params: dict) -> Optional[dict]
```

Whether this week's spending is well above your recent weekly average (opt-in Oracle signal).

**Arguments**

- `params` (`dict`): Unused.

**Returns**

- `Optional[dict]`: ``spike`` (bool) and ``ratio``, or None when there isn't enough history.

### PlutoEngine.query_receipt_look

```python
query_receipt_look(params: dict) -> dict
```

What a receipt's text says and whether it is logged already; saves nothing.

**Arguments**

- `params` (`dict`): ``text`` of the receipt.

**Returns**

- `dict`: As :meth:`ReceiptIngestor.look`.

### PlutoEngine.query_budget_left

```python
query_budget_left(params: dict) -> dict
```

What is left this month in your budgets, for other modules through the Query Port.

**Arguments**

- `params` (`dict`): ``categories``: the budget categories to report (all when omitted).

**Returns**

- `dict`: Category to ``{"limit", "spent", "left"}``; empty when you have set no budgets.

### PlutoEngine.query_daily_spending

```python
query_daily_spending(params: dict) -> dict[str, float]
```

Spending per day, for other modules through the Query Port (the Oracle, when you allow it to use spending).

**Arguments**

- `params` (`dict`): What to ask for.

**Returns**

- `dict[str, float]`: ISO date to amount.

### PlutoEngine.query_month_spending

```python
query_month_spending(params: dict) -> dict
```

This month's spending by category, for other modules through the Query Port.

**Arguments**

- `params` (`dict`): May hold ``month`` as ``YYYY-MM``; the current month when omitted.

**Returns**

- `dict`: ``month``, ``total`` and ``by_category`` (category to amount).

### PlutoEngine.get_context

```python
get_context() -> dict
```

Return a lightweight context snapshot for NLU enrichment.

**Returns**

- `dict`: A lightweight context snapshot for NLU enrichment.

### PlutoEngine.health_check

```python
health_check() -> dict
```

Return health status of all dependencies.

**Returns**

- `dict`: Health status of all dependencies.
