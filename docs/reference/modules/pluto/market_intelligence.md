# modules/pluto/market_intelligence.py

[Source](../../../../modules/pluto/market_intelligence.py) · [Index](../../README.md)

Market intelligence manager with caching, retries, and optimized data pipelines.

Memory note: ``polars``, ``xgboost`` and the LangGraph agent stack are
imported lazily (inside the methods that need them) instead of at module
import, so importing Pluto no longer pays for them up front.

## MarketIntelligenceManager

```python
class MarketIntelligenceManager
```

Market intelligence manager.

### MarketIntelligenceManager.__init__

```python
__init__(config: PlutoConfig, db_manager: Optional[DatabaseManager]=None, kimi_client: Optional[Any]=None, llm_client: Optional[LLMClient]=None, metrics: Optional[MetricsCollector]=None)
```

Initialise the ``MarketIntelligenceManager``.

**Arguments**

- `config` (`PlutoConfig`): Configuration mapping.
- `db_manager` (`Optional[DatabaseManager]`): The money database. Optional.
- `kimi_client` (`Optional[Any]`): The language model in the cloud, if you have one. Optional.
- `llm_client` (`Optional[LLMClient]`): The language model. Optional.
- `metrics` (`Optional[MetricsCollector]`): Counts and times the calls. Optional.

### MarketIntelligenceManager.vdb

```python
vdb() -> Any
```

The store of similar texts, opened on first use.

**Returns**

- `Any`: The Qdrant client.

### MarketIntelligenceManager.orchestrator

```python
orchestrator() -> Any
```

The LangGraph agent workflow, created lazily on first access.

**Returns**

- `Any`: The LangGraph agent workflow, created lazily on first access.

### MarketIntelligenceManager.orchestrator

```python
orchestrator(value: Any) -> None
```

Set the orchestrator.

**Arguments**

- `value` (`Any`): The value to work on.

### MarketIntelligenceManager._get_model

```python
_get_model() -> Optional[xgb.Booster]
```

Lazy-load a trained XGBoost model from disk, if one is
configured and actually present.

Returns ``None`` — never a freshly-constructed, untrained
``xgb.Booster()`` — when no trained model is available.
``generate_quant_score`` treats ``None`` as a signal to fall back
to the documented technical-indicator heuristic rather than
quietly calling ``.predict()`` on a model that was never fit to
any data.

**Returns**

- `Optional[xgb.Booster]`: The value of ``self._model``.

### MarketIntelligenceManager.fetch_market_data

```python
fetch_market_data(ticker: str, days_back: int=30) -> pl.DataFrame
```

Fetch market data using parameterized query.

**Arguments**

- `ticker` (`str`): Ticker symbol.
- `days_back` (`int`): How many days to look back. Defaults to ``30``.

**Returns**

- `pl.DataFrame`: One row for each day.

### MarketIntelligenceManager._fetch_market_data_yahoo

```python
_fetch_market_data_yahoo(ticker: str) -> pl.DataFrame
```

Build the same frame shape from Yahoo daily closes (no database needed).

Yahoo's chart helper here only returns closes, so open_price is the
previous close, high/low equal close, and volume is 0. The quant
heuristic only uses close, daily return, SMA and RSI, so scores are
unaffected by those placeholders.

**Arguments**

- `ticker` (`str`): Ticker symbol.

**Returns**

- `pl.DataFrame`: The same frame shape from Yahoo daily closes (no database needed).

### MarketIntelligenceManager.generate_quant_score

```python
generate_quant_score(df: pl.DataFrame) -> Dict[str, Any]
```

Score an asset on a 0-1 scale from its recent price/volume history.

Uses a trained XGBoost model when one is configured (see
``PlutoConfig.stock_model_path``). Otherwise falls back to
``_technical_heuristic_score``: a deterministic composite of
real, computed technical indicators (momentum, trend vs SMA-20,
RSI mean-reversion). That heuristic is the same kind of read a
chartist would eyeball from a price chart — it is NOT a trained
predictive model, and callers must not present it as one. That's
why the return value carries an explicit "method" field instead
of just a bare float: downstream code (analyze_asset, and
anything that renders this to the user) can and should say
which kind of score they're looking at.

**Arguments**

- `df` (`pl.DataFrame`): Input data frame.

**Returns**

- {
  "score": float in [0, 1],
  "method": "ml_model" | "technical_heuristic" | "no_data",
  "reliability": float in [0, 1] — reflects how much clean
  history went into the score (row count after feature
  engineering), not whether the reading is bullish or
  bearish.
  "breakdown": dict | None — how the number was built (see
  modules/pluto/explain.py); None for "no_data".
- }

### MarketIntelligenceManager._ml_breakdown

```python
_ml_breakdown(model: Any, dmatrix: Any, row: Any, columns: list) -> Optional[Dict[str, Any]]
```

Per-feature contributions for the row the score came from (row 0, the
same row ``generate_quant_score`` reads). Best-effort: returns None if the
model can't produce contributions, so a score is never lost to this.

**Arguments**

- `model` (`Any`): Name of the model to use.
- `dmatrix` (`Any`): The class that holds the data for the model, passed in.
- `row` (`Any`): Database row.
- `columns` (`list`): The names of the figures.

**Returns**

- `Optional[Dict[str, Any]]`: A dictionary with ``base``, ``components`` and ``note``. None
  if ``len(contribs) != len(columns) + 1`` or ``Exception`` is caught.

### MarketIntelligenceManager._technical_heuristic_score

```python
_technical_heuristic_score(features: pl.DataFrame, reliability: float) -> Dict[str, Any]
```

Deterministic technical-indicator composite, used whenever no
trained model is available (the common case out of the box).

Every input is a real, computed indicator over the fetched price
history — momentum (recent daily returns), trend (price vs its
own 20-day SMA), and an RSI mean-reversion read — combined into a
single 0-1 score where 0.5 is neutral. This is a plain technical
heuristic, not a statistical or ML prediction, and is labelled as
such in the returned "method" field on purpose.

**Arguments**

- `features` (`pl.DataFrame`): The figures of each day.
- `reliability` (`float`): How far the data can be trusted, from 0 to 1.

**Returns**

- `Dict[str, Any]`: A dictionary with ``score``, ``method``, ``reliability`` and
  ``breakdown``.

### MarketIntelligenceManager._cache_get

```python
_cache_get(key)
```

Redis is an optional cache: a miss or outage must never fail the analysis.

**Arguments**

- `key`: Lookup key.

**Returns**

- Redis is an optional cache: a miss or outage must never fail the analysis. None if
  ``Exception`` is caught.

### MarketIntelligenceManager._cache_set

```python
_cache_set(key, value)
```

Remember a value for a while, if Redis is there.

**Arguments**

- `key`: Lookup key.
- `value`: The value to work on.

### MarketIntelligenceManager.analyze_asset

```python
analyze_asset(ticker: str, force_refresh: bool=False) -> dict
```

Main pipeline: check cache, then fetch data, ML, agent, and cache result.

**Arguments**

- `ticker` (`str`): Ticker symbol.
- `force_refresh` (`bool`): Whether to work it out again instead of using the stored result.
  Defaults to ``False``.

**Returns**

- `dict`: Main pipeline: check cache, then fetch data, ML, agent, and cache result.

### MarketIntelligenceManager._price_facts

```python
_price_facts(df: Any) -> str
```

Figures the agents may quote, worked out from the price history.

**Arguments**

- `df` (`Any`): Price history with ``close`` prices, oldest first.

**Returns**

- `str`: One figure per line, or "" when there is too little history.

### MarketIntelligenceManager._headlines

```python
_headlines(ticker: str) -> str
```

Recent headlines for the news step. Best effort: "" when they can't be fetched.

**Arguments**

- `ticker` (`str`): Ticker symbol.

**Returns**

- `str`: One headline per line.

### MarketIntelligenceManager.explain_quant_score

```python
explain_quant_score(ticker: str) -> dict
```

Score ``ticker`` and explain the number.

Cheap compared with analyze_asset(): one market-data query and the
scoring step, no LLM agents, no caching, nothing written to Qdrant.
Returns the engine's usual ``{response, data, confidence}`` shape.

**Arguments**

- `ticker` (`str`): The share's short name.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### MarketIntelligenceManager._get_embedder

```python
_get_embedder()
```

Lazily load the sentence-transformer used to embed analysis text.
Loaded on first real use rather than in __init__, so constructing a
MarketIntelligenceManager (including in tests) never triggers a
model download by itself.

**Returns**

- The value of ``self._embedder``.

### MarketIntelligenceManager._ensure_qdrant_collection

```python
_ensure_qdrant_collection(vector_size: int) -> None
```

Create the configured Qdrant collection if it doesn't exist yet.

**Arguments**

- `vector_size` (`int`): How many numbers describe one entry.

### MarketIntelligenceManager._store_in_qdrant

```python
_store_in_qdrant(ticker: str, result: dict) -> None
```

Embed the analysis explanation and upsert it into Qdrant so past
analyses can later be retrieved by semantic similarity (see
find_similar_analyses). Best-effort: any failure here (Qdrant
unreachable, embedding model unavailable, etc.) is logged and
swallowed — this is optional enrichment, not the primary analysis
result, so it should never take down analyze_asset().

**Arguments**

- `ticker` (`str`): Ticker symbol.
- `result` (`dict`): Result to inspect.

### MarketIntelligenceManager.find_similar_analyses

```python
find_similar_analyses(query: str, top_k: int=5) -> list[dict]
```

Semantic search over past analyses stored via _store_in_qdrant.
E.g. find_similar_analyses("overbought tech stock with slowing
momentum") surfaces past tickers whose explanation reads similarly,
regardless of exact wording. Returns [] (with a warning logged)
rather than raising if Qdrant or the embedding model isn't
reachable, matching _store_in_qdrant's best-effort behaviour.

**Arguments**

- `query` (`str`): The user's query.
- `top_k` (`int`): How many top-ranked items to return. Defaults to ``5``.

**Returns**

- `list[dict]`: Semantic search over past analyses stored via _store_in_qdrant.
