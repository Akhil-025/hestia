# tests/test_pluto_fundamentals.py
"""modules/pluto/fundamentals.py: the published formulas on hand-checkable inputs, and the replies."""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from modules.pluto import fundamentals as F


def two_years(cur: dict, prev: dict) -> dict:
    """Return the two years.

    Args:
        cur (dict): Database cursor.
        prev (dict): The prev.

    Returns:
        dict: The two years.
    """
    out = dict(cur)
    out.update({f"{k}_prev": v for k, v in prev.items()})
    return out


class TestValuation:
    """Tests for valuation."""
    def test_dcf_reduces_to_a_perpetuity(self):
        """Check that dcf reduces to a perpetuity."""
        v = F.dcf(100, 0, 1, 10, 0)
        assert v["enterprise_value"] == pytest.approx(1000)               # 100 / 0.10
        assert F.dcf(100, 0, 1, 10, 0, net_debt=200, shares=8)["per_share"] == pytest.approx(100)

    def test_dcf_guards(self):
        """Test dcf guards."""
        with pytest.raises(ValueError):
            F.dcf(100, 5, 10, 5, 6)
        with pytest.raises(ValueError):
            F.dcf(100, 5, 0, 10, 4)

    def test_reverse_dcf_inverts_dcf(self):
        """Test reverse dcf inverts dcf."""
        v = F.dcf(400, 8, 10, 11, 5, 0, 100)
        assert F.reverse_dcf(v["per_share"], 100, 400, 10, 11, 5) == pytest.approx(8, abs=1e-4)

    def test_comparables(self):
        """Test comparables."""
        r = F.comparables(50, [22, 28, 31, 25])
        assert r["median"] == pytest.approx(26.5) and r["implied"] == pytest.approx(1325)
        with pytest.raises(ValueError):
            F.comparables(50, [20])


class TestScores:
    """Tests for scores."""
    def test_dupont_multiplies_back_to_roe(self):
        """Check that dupont multiplies back to roe."""
        r = F.dupont(120, 1000, 800, 400, ebt=160, ebit=200)
        assert r["roe"] == pytest.approx(0.30) and r["net_margin"] * r["asset_turnover"] * r["equity_multiplier"] == pytest.approx(0.30)
        assert r["tax_burden"] * r["interest_burden"] * r["operating_margin"] == pytest.approx(0.12)

    def test_altman_public_and_emerging(self):
        """Test altman public and emerging."""
        r = F.altman_z(50, 200, 80, 900, 1100, 1000, 500)
        assert r["z"] == pytest.approx(1.2 * 0.05 + 1.4 * 0.2 + 3.3 * 0.08 + 0.6 * 1.8 + 1.1) and r["zone"] == "grey"      # 2.78 sits between 1.81 and 2.99
        assert F.altman_z(150, 400, 150, 1500, 1200, 1000, 500)["zone"] == "safe"
        e = F.altman_z(-100, -50, -20, 100, 500, 1000, 900, model="emerging")
        assert e["zone"] == "distress" and e["model"] == "emerging"

    def test_piotroski_extremes(self):
        """Test piotroski extremes."""
        prev = dict(net_income=100, cfo=110, total_assets=1000, long_term_debt=300, current_assets=400, current_liabilities=300,
                    shares=100, gross_profit=300, revenue=1000)
        better = dict(net_income=150, cfo=200, total_assets=1050, long_term_debt=250, current_assets=480, current_liabilities=300,
                      shares=100, gross_profit=380, revenue=1200)
        assert F.piotroski_f(better, prev)["score"] == 9
        worse = dict(net_income=-20, cfo=-30, total_assets=1100, long_term_debt=400, current_assets=350, current_liabilities=320,
                     shares=120, gross_profit=250, revenue=950)
        assert F.piotroski_f(worse, prev)["score"] == 0

    def test_beneish_identical_years(self):
        """Test beneish identical years."""
        d = dict(receivables=100, revenue=1000, cogs=600, current_assets=400, ppe=300, total_assets=1000, depreciation=50,
                 sga=100, net_income=80, cfo=80, current_liabilities=200, long_term_debt=100)
        r = F.beneish_m(d, d)
        assert all(r["indices"][k] == pytest.approx(1) for k in ("DSRI", "GMI", "AQI", "SGI", "DEPI", "SGAI", "LVGI"))
        assert r["m"] == pytest.approx(-4.84 + 0.920 + 0.528 + 0.404 + 0.892 + 0.115 - 0.172 - 0.327) and r["manipulation"] == "unlikely"
        aggressive = dict(d, receivables=220, revenue=1300, net_income=200, cfo=40)
        assert F.beneish_m(aggressive, d)["manipulation"] == "likely"

    def test_wacc_roic_fcf_quality_debt(self):
        """Check that wacc roic fcf quality debt."""
        assert F.wacc(60, 40, 12, 8, 25) == pytest.approx(9.6)
        assert F.capm(7, 1.2, 6) == pytest.approx(14.2)
        r = F.roic_vs_wacc(200, 25, 1000, 9.6)
        assert r["roic"] == pytest.approx(15) and r["spread"] == pytest.approx(5.4)
        f = F.fcf_analysis(250, 90, 1200, 140, 3000)
        assert f["fcf"] == 160 and f["yield"] == pytest.approx(160 / 3000)
        assert F.earnings_quality(140, 190, 1500)["quality"] == "high"
        assert F.earnings_quality(300, 50, 1000)["quality"] == "low"
        assert F.debt_sustainability(200, 40, 600, 260, 900)["risk"] == "moderate"
        assert F.debt_sustainability(500, 20, 100, 600, 900)["risk"] == "low"
        assert F.debt_sustainability(50, 60, 2000, 300, 500)["risk"] == "high"


@pytest.fixture
def m():
    """Provide m for the tests.

    Returns:
        The m.
    """
    return F.FundamentalsManager()


class TestReplies:
    """Tests for replies."""
    def test_dcf_reply_with_price_and_sensitivity(self, m):
        """Check that dcf reply with price and sensitivity.

        Args:
            m: The m.
        """
        r = m.dcf_valuation({"fcf": "500", "growth": "12", "discount": "11", "terminal": "5", "net_debt": "200", "shares": "100", "price": "80"})
        assert "terminal value" in r["response"] and "ranges" in r["response"] and len(r["data"]["sensitivity"]) == 9
        assert m.dcf_valuation({"fcf": "500"})["confidence"] == 0.5

    def test_reverse_comps_dupont(self, m):
        """Test reverse comps dupont.

        Args:
            m: The m.
        """
        assert "pricing free cash flow growth" in m.reverse_dcf({"price": "1500", "shares": "100", "fcf": "4000", "discount": "11"})["response"]
        assert "median P/E" in m.comparable_valuation({"eps": "50", "peers": "22, 28, 31, 25"})["response"]
        assert "EV/EBITDA" in m.comparable_valuation({"ebitda": "300", "peers": [8, 10, 12], "net_debt": "400", "shares": "50"})["response"]
        assert "Return on equity" in m.dupont_analysis({"net_income": "120", "revenue": "1000", "total_assets": "800", "equity": "400"})["response"]

    def test_scores_replies(self, m):
        """Check that it scores replies.

        Args:
            m: The m.
        """
        z = m.altman_z({"working_capital": "50", "retained_earnings": "200", "ebit": "80", "market_cap": "900", "revenue": "1100",
                        "total_assets": "1000", "total_liabilities": "500"})
        assert "grey zone" in z["response"]
        prev = dict(net_income=100, cfo=110, total_assets=1000, long_term_debt=300, current_assets=400, current_liabilities=300,
                    shares=100, gross_profit=300, revenue=1000)
        assert "9/9" in m.piotroski_f(two_years(prev | {"net_income": 150, "cfo": 200, "gross_profit": 380, "revenue": 1200,
                                                        "long_term_debt": 250, "current_assets": 480, "total_assets": 1050}, prev))["response"]
        assert "still missing" in m.piotroski_f({"net_income": "1"})["response"]
        d = dict(receivables=100, revenue=1000, cogs=600, current_assets=400, ppe=300, total_assets=1000, depreciation=50,
                 sga=100, net_income=80, cfo=80, current_liabilities=200, long_term_debt=100)
        assert "unlikely" in m.beneish_m(two_years(d, d))["response"]

    def test_roic_from_parts_fcf_quality_debt(self, m):
        """Check that roic from parts fcf quality debt.

        Args:
            m: The m.
        """
        r = m.roic_wacc({"ebit": "200", "invested_capital": "1000", "tax": "25", "market_cap": "60", "debt": "40", "beta": "1",
                         "cost_of_debt": "8", "risk_free": "7", "equity_risk_premium": "5"})
        assert r["data"]["wacc"] == pytest.approx(0.6 * 12 + 0.4 * 8 * 0.75) and "creates value" in r["response"]
        assert "Free cash flow" in m.fcf_analysis({"cfo": "250", "capex": "90", "revenue": "1200", "net_income": "140"})["response"]
        assert "high" in m.earnings_quality({"net_income": "140", "cfo": "190", "total_assets": "1500"})["response"]
        assert "Interest cover" in m.debt_sustainability({"ebit": "200", "interest": "40", "net_debt": "600", "ebitda": "260", "equity": "900"})["response"]

    def test_losses_are_accepted(self, m):
        """Check that losses are accepted.

        Args:
            m: The m.
        """
        r = m.earnings_quality({"net_income": "-50", "cfo": "20", "total_assets": "1000"})
        assert r["confidence"] > 0.8
