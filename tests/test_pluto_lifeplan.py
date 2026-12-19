# tests/test_pluto_lifeplan.py
"""modules/pluto/lifeplan.py: the digital twin behaves sensibly (more saving never hurts, a deterministic case matches
arithmetic), the withdrawal rate matches the annuity formula when there is no risk, FIFO sales, and every reply."""
from __future__ import annotations

import math
import os
import sys
from datetime import date, datetime, timedelta

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from modules.pluto import lifeplan as L
from modules.pluto.risk import Position
from test_pluto_risk import FakeDB, HIST, NOW, TODAY, history_fn, mgr as risk_mgr


def quiet(**kw) -> L.LifeInputs:
    """Return the quiet.

    Args:
        **kw: Extra keyword arguments, passed through.

    Returns:
        L.LifeInputs: The quiet.
    """
    base = dict(age=30, wealth=1_000_000, monthly_saving=40_000, monthly_expenses=50_000, retire_age=55, end_age=85,
                volatility=1e-9, inflation_vol=0.0, job_loss_rate=0.0, shock_rate=0.0, jump_rate=0.0, salary_growth=0.0)
    base.update(kw)
    return L.LifeInputs(**base)


class TestTwin:
    """Tests for twin."""
    def test_deterministic_case_matches_arithmetic(self):
        """Check that deterministic case matches arithmetic."""
        x = quiet(expected_return=0.0, inflation=0.0, retire_age=31, end_age=32)
        Y = L.simulate_life(x, n=4)["yearly_real"]
        assert Y[1] == pytest.approx(1_000_000 + 12 * 40_000)
        assert Y[2] == pytest.approx(1_000_000 + 12 * 40_000 - 12 * 50_000)

    def test_more_saving_never_hurts(self):
        """Check that more saving never hurts."""
        x = L.LifeInputs(age=35, wealth=2_000_000, monthly_saving=20_000, monthly_expenses=60_000, retire_age=55)
        lo = L.life_outcomes(x, L.simulate_life(x, n=800))
        hi = L.life_outcomes(x, L.simulate_life(x, n=800, saving_override=80_000))
        assert hi["p_depleted"] <= lo["p_depleted"] and hi["median_at_retirement"] > lo["median_at_retirement"]

    def test_outcomes_and_required_saving(self):
        """Test outcomes and required saving."""
        x = L.LifeInputs(age=30, wealth=500_000, monthly_saving=30_000, monthly_expenses=40_000, retire_age=50,
                         target=30_000_000, fi_age=45)
        o = L.life_outcomes(x, L.simulate_life(x, n=600))
        assert 0 <= o["p_target_at_retirement"] <= 1 and "p_fi_by_age" in o and o["worst5_terminal"] <= o["median_terminal"]
        need = L.required_saving(x, 0.8, n=400)
        assert L.life_outcomes(x, L.simulate_life(x, n=400, saving_override=need))["p_target_at_retirement"] >= 0.8

    def test_bad_ages(self):
        """Check behaviour with bad ages."""
        with pytest.raises(ValueError):
            L.simulate_life(quiet(retire_age=25))

    def test_swr_matches_the_annuity_formula_without_risk(self):
        """Check that swr matches the annuity formula without risk."""
        assert L.safe_withdrawal_rate(30, 0.05, 1e-9, 0.05, n=50, inflation_vol=0.0) == pytest.approx(100 / 30, rel=0.03)
        assert L.safe_withdrawal_rate(30, 0.10, 0.15, 0.06) < L.safe_withdrawal_rate(30, 0.10, 0.15, 0.06, success=0.8)


class TestCalculators:
    """Tests for calculators."""
    def test_human_capital_runway_opportunity_drag_recovery(self):
        """Check that human capital runway opportunity drag recovery."""
        assert L.human_capital(100, 1, 0, 0.09, 0.02) == pytest.approx(100 / 1.11)
        assert L.runway_months(600_000, 50_000, 10_000) == pytest.approx(10)
        assert L.opportunity_cost(1000, 10, 10)["future_value"] == pytest.approx(1000 * 1.1 ** 10)
        assert L.opportunity_cost(1000, 1, 12, monthly=True)["future_value"] == pytest.approx(1000 * ((1.01 ** 12 - 1) / 0.01))
        d = L.inflation_drag(100_000, 3, 6, 30)
        assert d["real_rate"] < -3 and d["yearly_real_change"] < 0
        assert L.recovery_years(0.5, 10) == pytest.approx(math.log(2) / math.log(1.1))
        assert math.isinf(L.recovery_years(0.2, 0))

    def test_prepay_vs_invest(self):
        """Test prepay vs invest."""
        sure = L.prepay_vs_invest(9, 10, 0.20, volatility=1e-9)
        assert sure["p_invest_wins"] == 1.0
        never = L.prepay_vs_invest(12, 10, 0.05, volatility=1e-9)
        assert never["p_invest_wins"] == 0.0

    def test_fifo_sale(self):
        """Test fifo sale."""
        lots = [{"date": date(2025, 1, 10), "qty": 10, "price": 100}, {"date": date(2026, 9, 1), "qty": 10, "price": 150}]
        s = L.fifo_sale(lots, 15, 200, date(2026, 12, 15), 12)
        assert s["lt_gain"] == pytest.approx(10 * 100) and s["st_gain"] == pytest.approx(5 * 50)
        assert s["lots"][0]["date"] == date(2025, 1, 10)

    def test_reverse_stress(self):
        """Test reverse stress."""
        pos = [Position("S", "stock", "equity", 1, 100, 100, True, beta=1.0)]
        assert L.reverse_stress(pos, 20) == pytest.approx(20, abs=1e-6)
        cashy = [Position("C", "cash", "cash", 1, 100, 100, True, beta=0.0), Position("S", "stock", "equity", 1, 10, 10, True, beta=1.0)]
        assert L.reverse_stress(cashy, 50) is None


def lots_db():
    """Return the lots db.

    Returns:
        The lots db.
    """
    inv = [
        {"name": "TCS", "type": "stock", "quantity": 10, "buy_price": 3000, "logged_at": "2025-01-10 10:00:00"},
        {"name": "TCS", "type": "stock", "quantity": 5, "buy_price": 3800, "logged_at": "2026-10-20 10:00:00"},
        {"name": "INFY", "type": "stock", "quantity": 20, "buy_price": 1500, "logged_at": "2026-03-01 10:00:00"},
        {"name": "INFY", "type": "stock", "quantity": 10, "buy_price": 1800, "logged_at": "2026-06-01 10:00:00"},
        {"name": "BTC", "type": "crypto", "quantity": 0.01, "buy_price": 5_000_000, "logged_at": "2026-02-01 10:00:00"},
    ]
    exp = [{"amount": 50_000 if d.year == 2026 else 40_000, "logged_at": d.isoformat() + " 12:00:00"}
           for d in (date(2025, m, 5) for m in range(1, 13))] + \
          [{"amount": 50_000, "logged_at": date(2026, m, 5).isoformat() + " 12:00:00"} for m in range(1, 13)]
    return inv, exp


@pytest.fixture
def lp():
    """Provide lp for the tests.

    Returns:
        The lp.
    """
    inv, exp = lots_db()
    rm, db = risk_mgr(inv=inv, settings={"age": "30", "retirement_age": "55", "monthly_income": "150000"}, expenses=exp)
    rm.price_fn = lambda n, t: {"TCS": 4200.0, "INFY": 1600.0}.get(n)
    return L.LifePlanManager(db, rm, today_fn=lambda: TODAY, sims=400), db


class TestReplies:
    """Tests for replies."""
    def test_wealth_simulation(self, lp):
        """Test wealth simulation.

        Args:
            lp: The lp.
        """
        m, _ = lp
        r = m.wealth_simulation({"monthly_saving": "40000", "target": "3 crore", "fi_age": "45"})
        assert "simulated lives" in r["response"] and "Chance of having" in r["response"] and "saving_for_80" in r["data"]
        m2 = L.LifePlanManager(FakeDB(), risk_mgr(inv=[], settings={"liquid_savings": None})[0], today_fn=lambda: TODAY)
        assert m2.wealth_simulation({})["confidence"] == 0.5

    def test_swr_human_capital_runway_prepay(self, lp):
        """Check that swr human capital runway prepay.

        Args:
            lp: The lp.
        """
        m, _ = lp
        assert "lasts in 90%" in m.safe_withdrawal({"corpus": "3 crore", "years": "30"})["response"]
        assert "future earnings" in m.human_capital({"income": "18 lakh"})["response"]
        j = m.job_loss_runway({})
        assert j["data"]["months"] > 0 and "12-month income disruption" in j["response"]
        assert "guaranteed" in m.prepay_or_invest({"loan_rate": "8.6", "years": "15"})["response"]

    def test_opportunity_inflation_lifestyle(self, lp):
        """Test opportunity inflation lifestyle.

        Args:
            lp: The lp.
        """
        m, _ = lp
        assert "price tag" in m.opportunity_cost({"amount": "2000", "monthly": "yes", "years": "20"})["response"]
        assert "buying power" in m.inflation_drag({"balance": "8 lakh", "interest": "3"})["response"]
        li = m.lifestyle_inflation({})
        assert li["data"]["growth"] == pytest.approx(0.25, abs=0.01) and "lifestyle inflation" in li["response"]

    def test_counterfactual(self, lp):
        """Test counterfactual.

        Args:
            lp: The lp.
        """
        m, _ = lp
        import pandas as pd
        m.risk.history_fn = lambda n, r="1y": pd.Series(np.linspace(100, 200, 800),
                                                        index=pd.date_range("2024-06-01", periods=800, freq="D"))
        r = m.counterfactual({"name": "TCS", "alternative": "NIFTYBEES"})
        assert r["data"]["alternative_value"] > r["data"]["invested"] and "Hindsight" in r["response"]
        assert m.counterfactual({"name": "TCS"})["confidence"] == 0.5

    def test_behaviour_check(self, lp):
        """Test behaviour check.

        Args:
            lp: The lp.
        """
        m, _ = lp
        r = m.behaviour_check({})
        assert "flags" in r["data"] and r["confidence"] >= 0.8

    def test_decision_journal(self, lp):
        """Test decision journal.

        Args:
            lp: The lp.
        """
        m, db = lp
        assert "empty" in m.review_decisions({})["response"]
        r = m.log_decision({"decision": "bought HDFCBANK", "reason": "cheap", "expected": "15% in a year", "review_months": "0"})
        assert r["data"]["id"] == 1
        due = m.review_decisions({})
        assert "Due for review" in due["response"]
        assert "Recorded" in m.review_decisions({"id": "1", "outcome": "up 4%", "verdict": "bad"})["response"]
        assert "1 reviewed" in m.review_decisions({})["response"]

    def test_tax_aware_sell(self, lp):
        """Test tax aware sell.

        Args:
            lp: The lp.
        """
        m, _ = lp
        r = m.tax_aware_sell({"amount": "50000"})
        assert r["data"]["plan"] and "FIFO" in r["response"]
        names = [o["name"] for o in r["data"]["options"]]
        assert "INFY" in names and r["data"]["plan"][0][0] == min(r["data"]["options"], key=lambda o: o["per_rupee"])["name"]
        assert m.tax_aware_sell({})["confidence"] == 0.5

    def test_reverse_stress_recovery_sensitivity(self, lp):
        """Test reverse stress recovery sensitivity.

        Args:
            lp: The lp.
        """
        m, _ = lp
        rs = m.reverse_stress_test({"loss": "20"})
        assert "stock-market fall" in rs["response"] or "wipe-out" in rs["response"]
        assert "years" in m.recovery_time({"fall": "40", "monthly": "20000"})["response"]
        s = m.sensitivity_analysis({})
        assert s["data"]["market_1pct"] < 0 and "interest rates +1%" in s["response"]


def test_zero_is_a_real_answer_not_a_missing_one(lp):
    """A 0% slab or 0% inflation must not silently become the default (a bug class found while building this).

    Args:
        lp: The lp.
    """
    m, _ = lp
    zero_tax = m.inflation_drag({"balance": "1 lakh", "interest": "6", "inflation": "0", "slab": "0"})
    assert zero_tax["data"]["post_tax_rate"] == pytest.approx(6) and zero_tax["data"]["real_rate"] == pytest.approx(6)
    assert m.opportunity_cost({"amount": "1000", "years": "10", "rate": "0", "inflation": "0"})["data"]["future_value"] == pytest.approx(1000)
