# modules/pluto/explain.py

[Source](../../../../modules/pluto/explain.py) · [Index](../../README.md)

Plain-language rendering of a quant-score breakdown.

``MarketIntelligenceManager.generate_quant_score`` returns a number plus, since
this change, a ``breakdown`` describing how the number was built. This module
turns that structure into text. It has no heavy imports (no polars/xgboost), so
it can be tested and reused anywhere.

Two breakdown shapes exist, matching the two scoring methods:

``technical_heuristic``
    ``score = 0.5 + sum(contribution)``, exactly (before clipping to 0-1).
    Each component's ``contribution`` is in score points, so the lines add up.

``ml_model``
    XGBoost's per-feature contributions (``pred_contribs``) for the row that was
    scored. They are in the model's raw output units, which for a classifier is
    log-odds rather than probability, so they explain direction and relative
    weight but do not add up to the 0-1 score.

## _lean

```python
_lean(signal: float) -> str
```

Name a signal bullish, bearish or neutral.

**Arguments**

- `signal` (`float`): What the figure says: above 0 for rising, below 0 for falling.

**Returns**

- `str`: A signal bullish.

## _fmt_raw

```python
_fmt_raw(component: dict) -> str
```

Write one figure as it was measured.

**Arguments**

- `component` (`dict`): The name of the figure.

**Returns**

- `str`: The formatted raw.

## render_score_breakdown

```python
render_score_breakdown(ticker: str, quant: dict) -> str
```

Multi-line explanation of one ``generate_quant_score`` result.

**Arguments**

- `ticker` (`str`): Ticker symbol.
- `quant` (`dict`): The figures behind the score.

**Returns**

- `str`: The text.

## heuristic_breakdown

```python
heuristic_breakdown(momentum_pct: Optional[float], momentum_signal: float, trend_pct: Optional[float], trend_signal: float, rsi: Optional[float], rsi_signal: float, weights: tuple[float, float, float], score: float) -> dict
```

Assemble the heuristic's breakdown dict. Pure arithmetic; no scoring decisions.

**Arguments**

- `momentum_pct` (`Optional[float]`): How much the price rose lately, in percent.
- `momentum_signal` (`float`): What the figure says: above 0 for rising, below 0 for falling.
- `trend_pct` (`Optional[float]`): How far the price is above its average, in percent.
- `trend_signal` (`float`): What the figure says: above 0 for rising, below 0 for falling.
- `rsi` (`Optional[float]`): How far the price ran up lately, from 0 to 100.
- `rsi_signal` (`float`): What the figure says: above 0 for rising, below 0 for falling.
- `weights` (`tuple[float, float, float]`): How much each part counts.
- `score` (`float`): How well it fits.

**Returns**

- `dict`: A dictionary with ``base``, ``components``, ``score_unclipped``, ``clipped`` and
  ``final_score``.
