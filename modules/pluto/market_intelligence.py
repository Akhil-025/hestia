"""Market intelligence manager with caching, retries, and optimized data pipelines.

Memory note: ``polars``, ``xgboost`` and the LangGraph agent stack are
imported lazily (inside the methods that need them) instead of at module
import, so importing Pluto no longer pays for them up front.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Dict, Any

from .explain import heuristic_breakdown, render_score_breakdown
from .config import PlutoConfig
from .db import DatabaseManager
from .retry import retry
from .logging_config import get_logger
from .metrics import MetricsCollector
from .llm_client import LLMClient

if TYPE_CHECKING:  # annotations only; never imported at runtime
    import polars as pl
    import xgboost as xgb

logger = get_logger(__name__)


class MarketIntelligenceManager:
    """Market intelligence manager."""
    def __init__(
        self,
        config: PlutoConfig,
        db_manager: Optional[DatabaseManager] = None,
        kimi_client: Optional[Any] = None,
        llm_client: Optional[LLMClient] = None,
        metrics: Optional[MetricsCollector] = None,
    ):
        """Initialise the ``MarketIntelligenceManager``.

        Args:
            config (PlutoConfig): Configuration mapping.
            db_manager (Optional[DatabaseManager]): The money database. Optional.
            kimi_client (Optional[Any]): The language model in the cloud, if you have one. Optional.
            llm_client (Optional[LLMClient]): The language model. Optional.
            metrics (Optional[MetricsCollector]): Counts and times the calls. Optional.
        """
        self.config = config
        self.db_manager = db_manager or DatabaseManager(config)
        self.metrics = metrics or MetricsCollector()
        self.redis = self.db_manager.get_redis_client()

        # LLM client for agents
        self.llm_client = llm_client or LLMClient(config, fallback_llm=kimi_client)

        # LangGraph orchestrator — built on first use (see ``orchestrator``).
        self._orchestrator: Optional[Any] = None

        # Load pre-trained model (lazy loading)
        self._model: Optional[xgb.Booster] = None
        self._model_loaded = False

        # Sentence-transformer embedder for Qdrant storage/search — lazily
        # loaded on first actual use (see _get_embedder) rather than here,
        # so constructing this manager never requires a model download.
        self._embedder: Optional[Any] = None

    @property
    def vdb(self) -> Any:
        """The store of similar texts, opened on first use.

        Returns:
            Any: The Qdrant client.
        """
        return self.db_manager.get_qdrant_client()

    @property
    def orchestrator(self) -> Any:
        """The LangGraph agent workflow, created lazily on first access.

        Returns:
            Any: The LangGraph agent workflow, created lazily on first access.
        """
        if self._orchestrator is None:
            from .agents import LangGraphOrchestrator
            self._orchestrator = LangGraphOrchestrator(self.llm_client)
        return self._orchestrator

    @orchestrator.setter
    def orchestrator(self, value: Any) -> None:
        """Set the orchestrator.

        Args:
            value (Any): The value to work on.
        """
        self._orchestrator = value

    def _get_model(self) -> Optional[xgb.Booster]:
        """Lazy-load a trained XGBoost model from disk, if one is
        configured and actually present.

        Returns ``None`` — never a freshly-constructed, untrained
        ``xgb.Booster()`` — when no trained model is available.
        ``generate_quant_score`` treats ``None`` as a signal to fall back
        to the documented technical-indicator heuristic rather than
        quietly calling ``.predict()`` on a model that was never fit to
        any data.

        Returns:
            Optional[xgb.Booster]: The value of ``self._model``.
        """
        if not self._model_loaded:
            self._model_loaded = True
            model_path = self.config.stock_model_path
            if model_path and Path(model_path).exists():
                try:
                    import xgboost as xgb
                    model = xgb.Booster()
                    model.load_model(str(model_path))
                    self._model = model
                    logger.info("Loaded trained XGBoost model from %s", model_path)
                except Exception as e:
                    logger.warning(
                        "Failed to load XGBoost model from %s (%s); "
                        "generate_quant_score() will use the technical-"
                        "indicator heuristic instead.", model_path, e,
                    )
                    self._model = None
            else:
                logger.info(
                    "No trained stock_predictor model configured (set "
                    "PlutoConfig.stock_model_path); generate_quant_score() "
                    "will use the technical-indicator heuristic instead of "
                    "an ML prediction."
                )
                self._model = None
        return self._model

    @retry(max_retries=2, exceptions=(Exception,), delay=0.5)
    def fetch_market_data(self, ticker: str, days_back: int = 30) -> pl.DataFrame:
        """Fetch market data using parameterized query.

        Args:
            ticker (str): Ticker symbol.
            days_back (int): How many days to look back. Defaults to ``30``.

        Returns:
            pl.DataFrame: One row for each day.
        """
        # psycopg2 uses "%s" placeholders (not asyncpg-style "$1"/"$2"), and a
        # bind parameter can't be substituted *inside* a quoted string literal
        # like INTERVAL '$2 days' — the driver would send it as a literal
        # string "'$2 days'" rather than interpolating the number. Casting a
        # parameterized text value to ::interval is the safe equivalent.
        query = """
            SELECT
                time_bucket('1 day', time) AS bucket,
                FIRST(open_price) AS open_price,
                LAST(close_price) AS close_price,
                MAX(high) AS high,
                MIN(low) AS low,
                SUM(volume) AS volume
            FROM stock_prices
            WHERE symbol = %s
                AND time > NOW() - (%s || ' days')::interval
            GROUP BY bucket
            ORDER BY bucket DESC
            LIMIT 1000
        """
        try:
            with self.db_manager.get_pg_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(query, (ticker, days_back))
                    data = cur.fetchall()
                    columns = [desc[0] for desc in cur.description]
                import polars as pl
                df = pl.DataFrame(data, schema=columns)
            if not df.is_empty():
                return df
            logger.info("No rows in Postgres for %s; using Yahoo Finance instead.", ticker)
        except Exception as exc:
            logger.warning("Postgres unavailable for %s (%s); using Yahoo Finance instead.",
                           ticker, type(exc).__name__)
        return self._fetch_market_data_yahoo(ticker)

    def _fetch_market_data_yahoo(self, ticker: str) -> pl.DataFrame:
        """Build the same frame shape from Yahoo daily closes (no database needed).

        Yahoo's chart helper here only returns closes, so open_price is the
        previous close, high/low equal close, and volume is 0. The quant
        heuristic only uses close, daily return, SMA and RSI, so scores are
        unaffected by those placeholders.

        Args:
            ticker (str): Ticker symbol.

        Returns:
            pl.DataFrame: The same frame shape from Yahoo daily closes (no database needed).
        """
        import polars as pl
        from .market_data import fetch_price_history
        series = fetch_price_history(ticker, "6mo")
        closes = series.closes
        if len(closes) < 2:
            return pl.DataFrame(schema={"bucket": pl.Utf8, "open_price": pl.Float64,
                                        "close_price": pl.Float64, "high": pl.Float64,
                                        "low": pl.Float64, "volume": pl.Float64})
        opens = [closes[0]] + closes[:-1]
        # Newest first, matching the SQL's ORDER BY bucket DESC.
        return pl.DataFrame({
            "bucket": series.dates, "open_price": opens, "close_price": closes,
            "high": closes, "low": closes, "volume": [0.0] * len(closes),
        }).reverse()

    def generate_quant_score(self, df: pl.DataFrame) -> Dict[str, Any]:
        """Score an asset on a 0-1 scale from its recent price/volume history.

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

        Args:
            df (pl.DataFrame): Input data frame.

        Returns:
            {
                "score": float in [0, 1],
                "method": "ml_model" | "technical_heuristic" | "no_data",
                "reliability": float in [0, 1] — reflects how much clean
                    history went into the score (row count after feature
                    engineering), not whether the reading is bullish or
                    bearish.
                "breakdown": dict | None — how the number was built (see
                    modules/pluto/explain.py); None for "no_data".
            }
        """
        if df.is_empty():
            logger.warning("Empty DataFrame for quant score; no data to score from.")
            return {"score": 0.5, "method": "no_data", "reliability": 0.0}

        import polars as pl

        # Lazy feature engineering
        features = (
            df.lazy()
            .with_columns([
                (pl.col("close_price") / pl.col("open_price") - 1).alias("daily_return"),
                pl.col("close_price").rolling_mean(20).alias("sma_20"),
                pl.col("volume").rolling_mean(10).alias("volume_sma"),
                # RSI calculation (simplified)
                # `lower=` was renamed to `lower_bound=` in Polars >=1.0;
                # requirements.txt pins `polars>=0.19.12` with no upper
                # bound, so a fresh install pulls modern Polars and the
                # old kwarg name raises TypeError at call time, not import
                # time — this was failing silently until generate_quant_score
                # actually ran. See the vectorbt/plotly pin note above for
                # the same class of "confirmed broken empirically" issue.
                (pl.col("close_price").diff().clip(lower_bound=0).rolling_mean(14)
                 / pl.col("close_price").diff().abs().rolling_mean(14)
                 * 100).alias("rsi"),
            ])
            .select([
                "daily_return",
                "sma_20",
                "volume_sma",
                "rsi",
                "volume",
                "close_price",
            ])
            .drop_nulls()
            .collect()
        )

        if features.is_empty():
            logger.warning(
                "No features survived feature engineering (insufficient "
                "price history); no data to score from."
            )
            return {"score": 0.5, "method": "no_data", "reliability": 0.0}

        # Enough rows for a stable 20-day SMA / 14-day RSI to have formed
        # more than a handful of times; below this the heuristic (and any
        # model) is working off too little history to mean much.
        reliability = min(1.0, features.height / 30)

        model = self._get_model()
        if model is not None:
            X = features.to_numpy()
            import xgboost as xgb
            dmatrix = xgb.DMatrix(X)
            score = float(model.predict(dmatrix)[0])
            return {
                "score": score, "method": "ml_model", "reliability": reliability,
                "breakdown": self._ml_breakdown(model, dmatrix, X[0], list(features.columns)),
            }

        return self._technical_heuristic_score(features, reliability)

    @staticmethod
    def _ml_breakdown(model: Any, dmatrix: Any, row: Any, columns: list) -> Optional[Dict[str, Any]]:
        """Per-feature contributions for the row the score came from (row 0, the
        same row ``generate_quant_score`` reads). Best-effort: returns None if the
        model can't produce contributions, so a score is never lost to this.

        Args:
            model (Any): Name of the model to use.
            dmatrix (Any): The class that holds the data for the model, passed in.
            row (Any): Database row.
            columns (list): The names of the figures.

        Returns:
            Optional[Dict[str, Any]]: A dictionary with ``base``, ``components`` and ``note``. None
                if ``len(contribs) != len(columns) + 1`` or ``Exception`` is caught.
        """
        try:
            contribs = model.predict(dmatrix, pred_contribs=True)[0]
            values = row
            if len(contribs) != len(columns) + 1:
                return None
            return {
                "base": float(contribs[-1]),
                "components": [
                    {"key": name, "label": name, "raw": float(values[i]),
                     "contribution": float(contribs[i])}
                    for i, name in enumerate(columns)
                ],
                "note": ("Contributions are in the model's raw output units (log-odds for a "
                         "classifier), so they show direction and relative weight but do not "
                         "add up to the 0-1 score."),
            }
        except Exception as e:
            logger.warning("Could not compute ML score contributions: %s", e)
            return None

    def _technical_heuristic_score(
        self, features: pl.DataFrame, reliability: float
    ) -> Dict[str, Any]:
        """Deterministic technical-indicator composite, used whenever no
        trained model is available (the common case out of the box).

        Every input is a real, computed indicator over the fetched price
        history — momentum (recent daily returns), trend (price vs its
        own 20-day SMA), and an RSI mean-reversion read — combined into a
        single 0-1 score where 0.5 is neutral. This is a plain technical
        heuristic, not a statistical or ML prediction, and is labelled as
        such in the returned "method" field on purpose.

        Args:
            features (pl.DataFrame): The figures of each day.
            reliability (float): How far the data can be trusted, from 0 to 1.

        Returns:
            Dict[str, Any]: A dictionary with ``score``, ``method``, ``reliability`` and
                ``breakdown``.
        """
        latest = features.row(-1, named=True)

        # Momentum: mean of the last 5 daily returns, scaled so a ~5%
        # average daily move saturates the component at +/-1.
        recent_returns = features["daily_return"].tail(5)
        momentum = recent_returns.mean() if recent_returns.len() else 0.0
        momentum_component = max(-1.0, min(1.0, (momentum or 0.0) * 20))

        # Trend: how far the latest close sits from its 20-day SMA.
        close = latest["close_price"]
        sma = latest["sma_20"]
        trend_component = 0.0
        if sma:
            trend_component = max(-1.0, min(1.0, (close - sma) / sma * 10))

        # RSI mean-reversion: oversold (<30) tilts bullish, overbought
        # (>70) tilts bearish, 40-60 reads as roughly neutral.
        rsi = latest["rsi"]
        rsi_component = 0.0
        if rsi is not None:
            rsi_component = max(-1.0, min(1.0, (50 - rsi) / 30))

        composite = (
            0.40 * momentum_component
            + 0.35 * trend_component
            + 0.25 * rsi_component
        )
        score = max(0.0, min(1.0, 0.5 + 0.5 * composite))

        # Raw values for the breakdown: shown as percentages so a reader
        # sees "+1.2%/day", not a bare 0.012.
        momentum_pct = (momentum or 0.0) * 100 if recent_returns.len() else None
        trend_pct = ((close - sma) / sma * 100) if sma else None
        breakdown = heuristic_breakdown(
            momentum_pct, momentum_component, trend_pct, trend_component,
            rsi, rsi_component, (0.40, 0.35, 0.25), score,
        )
        return {"score": score, "method": "technical_heuristic",
                "reliability": reliability, "breakdown": breakdown}

    def _cache_get(self, key):
        """Redis is an optional cache: a miss or outage must never fail the analysis.

        Args:
            key: Lookup key.

        Returns:
            Redis is an optional cache: a miss or outage must never fail the analysis. None if
                ``Exception`` is caught.
        """
        try:
            return self.redis.get(key) if self.redis is not None else None
        except Exception as exc:
            if not getattr(self, "_cache_warned", False):
                logger.warning("Redis cache unavailable (%s); continuing without cache.", exc)
                self._cache_warned = True
            return None

    def _cache_set(self, key, value):
        """Remember a value for a while, if Redis is there.

        Args:
            key: Lookup key.
            value: The value to work on.
        """
        try:
            if self.redis is not None:
                self.redis.set(key, value, ex=self.config.redis_cache_ttl)
        except Exception:
            logger.debug("Redis cache write skipped.", exc_info=True)

    def analyze_asset(self, ticker: str, force_refresh: bool = False) -> dict:
        """Main pipeline: check cache, then fetch data, ML, agent, and cache result.

        Args:
            ticker (str): Ticker symbol.
            force_refresh (bool): Whether to work it out again instead of using the stored result.
                Defaults to ``False``.

        Returns:
            dict: Main pipeline: check cache, then fetch data, ML, agent, and cache result.
        """
        ticker = ticker.upper().strip()
        cache_key = f"analysis:{ticker}"

        if not force_refresh:
            cached = self._cache_get(cache_key)
            if cached:
                logger.info("Returning cached analysis for %s", ticker)
                return json.loads(cached)

        # 1. Fetch market data
        market_df = self.fetch_market_data(ticker)

        # 2. Quant score — ML model if one's configured, otherwise the
        # technical-indicator heuristic. See generate_quant_score's
        # docstring for why this is a dict rather than a bare float.
        quant = self.generate_quant_score(market_df)
        quant_score = quant["score"]
        self.metrics.record_quant_score(ticker, quant_score)

        # 3. Agent workflow
        recommendation = self.orchestrator.run_analysis(
            ticker, quant_score, facts=self._price_facts(market_df), headlines=self._headlines(ticker))
        recommendation += f"\n\nScore: {quant_score:.2f} out of 1 (HOLD between 0.40 and 0.60). This isn't investment advice."
        if quant["method"] == "technical_heuristic":
            recommendation += (
                "\n\n(Note: this reading comes from a technical-indicator "
                "heuristic, not a trained ML model — no stock_predictor "
                "model is currently configured.)"
            )
        elif quant["method"] == "no_data":
            recommendation += (
                "\n\n(Note: there wasn't enough price history to score "
                "this — treat the number above as a placeholder.)"
            )

        result = {
            "ticker": ticker,
            "quant_score": quant_score,
            "score_method": quant["method"],
            "reliability": quant["reliability"],
            "score_breakdown": quant.get("breakdown"),
            "explanation": recommendation,
            "timestamp": time.time(),
        }

        # 4. Cache in Redis (5 minutes TTL)
        self._cache_set(cache_key, json.dumps(result))

        # 5. Store in Qdrant for future similarity search (best-effort —
        # see _store_in_qdrant; a Qdrant/embedding failure here never fails
        # the analysis itself).
        self._store_in_qdrant(ticker, result)

        logger.info("Analysis completed for %s with score %.3f", ticker, quant_score)
        return result

    @staticmethod
    def _price_facts(df: Any) -> str:
        """Figures the agents may quote, worked out from the price history.

        Args:
            df (Any): Price history with ``close`` prices, oldest first.

        Returns:
            str: One figure per line, or "" when there is too little history.
        """
        try:
            col = next(c for c in df.columns if c.lower() in ("close", "close_price", "adj_close"))
            closes = [float(v) for v in df[col].to_list() if v is not None and float(v) > 0]
        except Exception:
            return ""
        if len(closes) < 2:
            return ""
        peak, worst = closes[0], 0.0
        for c in closes:
            peak = max(peak, c)
            worst = min(worst, c / peak - 1)
        lines = [f"- Last close: {closes[-1]:,.2f}",
                 f"- Change over the {len(closes)} sessions checked: {closes[-1] / closes[0] - 1:+.1%}",
                 f"- Worst fall from a peak in that period: {worst:.1%}"]
        if len(closes) > 21:
            lines.append(f"- Change over the last 21 sessions: {closes[-1] / closes[-22] - 1:+.1%}")
        return "\n".join(lines)

    @staticmethod
    def _headlines(ticker: str) -> str:
        """Recent headlines for the news step. Best effort: "" when they can't be fetched.

        Args:
            ticker (str): Ticker symbol.

        Returns:
            str: One headline per line.
        """
        try:
            from .holding_explainer import fetch_news
            return "\n".join(f"- {n['title']}" for n in fetch_news(ticker)[:6] if n.get("title"))
        except Exception:
            logger.info("No headlines for %s; the news step will say so.", ticker)
            return ""

    def explain_quant_score(self, ticker: str) -> dict:
        """Score ``ticker`` and explain the number.

        Cheap compared with analyze_asset(): one market-data query and the
        scoring step, no LLM agents, no caching, nothing written to Qdrant.
        Returns the engine's usual ``{response, data, confidence}`` shape.

        Args:
            ticker (str): The share's short name.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        ticker = ticker.upper().strip()
        df = self.fetch_market_data(ticker)
        quant = self.generate_quant_score(df)
        text = render_score_breakdown(ticker, quant)
        return {
            "response": text,
            "data": {"ticker": ticker, "quant_score": quant["score"],
                     "score_method": quant["method"], "reliability": quant["reliability"],
                     "score_breakdown": quant.get("breakdown")},
            "confidence": 0.0 if quant["method"] == "no_data" else min(0.9, 0.5 + quant["reliability"] / 2),
        }

    def _get_embedder(self):
        """Lazily load the sentence-transformer used to embed analysis text.
        Loaded on first real use rather than in __init__, so constructing a
        MarketIntelligenceManager (including in tests) never triggers a
        model download by itself.

        Returns:
            The value of ``self._embedder``.
        """
        if self._embedder is None:
            from core.shared_models import get_sentence_transformer
            self._embedder = get_sentence_transformer(self.config.embedding_model)
            logger.info("Embedding model '%s' ready (shared)", self.config.embedding_model)
        return self._embedder

    def _ensure_qdrant_collection(self, vector_size: int) -> None:
        """Create the configured Qdrant collection if it doesn't exist yet.

        Args:
            vector_size (int): How many numbers describe one entry.
        """
        from qdrant_client.models import Distance, VectorParams

        collection = self.config.qdrant_collection
        try:
            # collection_exists() is the modern qdrant-client API; older
            # clients (this repo pins qdrant-client>=1.6.2, which predates
            # it) don't have it, so fall back to a get_collection() probe.
            exists = self.vdb.collection_exists(collection)
        except AttributeError:
            try:
                self.vdb.get_collection(collection)
                exists = True
            except Exception:
                exists = False
        if not exists:
            self.vdb.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            logger.info("Created Qdrant collection '%s' (size=%d)", collection, vector_size)

    def _store_in_qdrant(self, ticker: str, result: dict) -> None:
        """Embed the analysis explanation and upsert it into Qdrant so past
        analyses can later be retrieved by semantic similarity (see
        find_similar_analyses). Best-effort: any failure here (Qdrant
        unreachable, embedding model unavailable, etc.) is logged and
        swallowed — this is optional enrichment, not the primary analysis
        result, so it should never take down analyze_asset().

        Args:
            ticker (str): Ticker symbol.
            result (dict): Result to inspect.
        """
        try:
            import uuid
            from qdrant_client.models import PointStruct

            text = f"{ticker}: {result.get('explanation', '')}"
            embedder = self._get_embedder()
            vector = embedder.encode(text, normalize_embeddings=True).tolist()

            self._ensure_qdrant_collection(len(vector))

            # Deterministic id from ticker+timestamp so re-storing the same
            # analysis (e.g. a retried request) upserts rather than
            # duplicating the point.
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{ticker}:{result.get('timestamp')}"))
            self.vdb.upsert(
                collection_name=self.config.qdrant_collection,
                points=[
                    PointStruct(
                        id=point_id,
                        vector=vector,
                        payload={
                            "ticker": ticker,
                            "quant_score": result.get("quant_score"),
                            # Carried through so anything reading past
                            # analyses back out of Qdrant (find_similar_
                            # analyses, or a future dashboard) can tell a
                            # real ML score from the technical-indicator
                            # heuristic without re-deriving it — same
                            # honesty contract as the live analyze_asset()
                            # response, not just the in-the-moment one.
                            "score_method": result.get("score_method"),
                            "reliability": result.get("reliability"),
                            "explanation": result.get("explanation"),
                            "timestamp": result.get("timestamp"),
                        },
                    )
                ],
            )
            logger.debug("Stored analysis for %s in Qdrant collection '%s'", ticker, self.config.qdrant_collection)
        except Exception as e:
            logger.warning("Qdrant storage failed for %s (non-fatal): %s", ticker, e)

    def find_similar_analyses(self, query: str, top_k: int = 5) -> list[dict]:
        """Semantic search over past analyses stored via _store_in_qdrant.
        E.g. find_similar_analyses("overbought tech stock with slowing
        momentum") surfaces past tickers whose explanation reads similarly,
        regardless of exact wording. Returns [] (with a warning logged)
        rather than raising if Qdrant or the embedding model isn't
        reachable, matching _store_in_qdrant's best-effort behaviour.

        Args:
            query (str): The user's query.
            top_k (int): How many top-ranked items to return. Defaults to ``5``.

        Returns:
            list[dict]: Semantic search over past analyses stored via _store_in_qdrant.
        """
        try:
            embedder = self._get_embedder()
            vector = embedder.encode(query, normalize_embeddings=True).tolist()
            hits = self.vdb.query_points(                    # "search" is gone from current versions of the client
                collection_name=self.config.qdrant_collection,
                query=vector,
                limit=top_k,
            ).points
            return [{"score": hit.score, **hit.payload} for hit in hits]
        except Exception as e:
            logger.warning("Qdrant similarity search failed (non-fatal): %s", e)
            return []