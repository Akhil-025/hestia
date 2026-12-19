# tests/test_pluto_fixed_income.py
"""modules/pluto/fixed_income.py against textbook values: an 8% 10-year bond at 10% prices at 87.71, a zero's duration is its
maturity, the RBI T-bill formula, ECL = PD x LGD x EAD, Nelson-Siegel recovers its own curve, DICGC per-bank cover."""
from __future__ import annotations

import os
import sys
from datetime import date

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from modules.pluto import fixed_income as F
from test_pluto_risk import FakeDB

TODAY = date(2026, 12, 15)


class TestMaths:
    """Tests for maths."""
    def test_textbook_price_and_yield(self):
        """Check that textbook price and yield."""
        assert F.bond_price(100, 8, 10, 10, freq=1) == pytest.approx(87.71, abs=0.01)
        assert F.ytm(87.71, 100, 8, 10, freq=1) == pytest.approx(10.0, abs=0.002)

    def test_par_bond(self):
        """Test par bond."""
        assert F.bond_price(100, 7.18, 7.18, 7, 2) == pytest.approx(100)
        assert F.ytm(100, 100, 7.18, 7, 2) == pytest.approx(7.18, abs=1e-6)

    def test_zero_coupon_duration_and_convexity(self):
        """Check that zero coupon duration and convexity."""
        assert F.macaulay_duration(100, 0, 10, 10, 1) == pytest.approx(10)
        assert F.modified_duration(100, 0, 10, 10, 1) == pytest.approx(10 / 1.1)
        assert F.convexity(100, 0, 10, 10, 1) == pytest.approx(110 / 1.21)

    def test_duration_convexity_approximation_matches_repricing(self):
        """Check that duration convexity approximation matches repricing."""
        p0 = F.bond_price(100, 7, 7.5, 12, 2)
        md, cv = F.modified_duration(100, 7, 7.5, 12, 2), F.convexity(100, 7, 7.5, 12, 2)
        for bps in (-100, 25, 100):
            exact = F.bond_price(100, 7, 7.5 + bps / 100, 12, 2) / p0 - 1
            assert F.price_change(md, cv, bps) == pytest.approx(exact, abs=0.002)

    def test_part_period_and_bad_input(self):
        """Check that part period and bad input."""
        t, cf = F.cash_flows(100, 8, 2.25, 2)
        assert t[0] == pytest.approx(0.25) and len(cf) == 5
        for args in ((0, 8, 5, 2), (100, 80, 5, 2), (100, 8, 0, 2), (100, 8, 5, 3)):
            with pytest.raises(ValueError):
                F.cash_flows(*args)
        with pytest.raises(ValueError):
            F.ytm(-1, 100, 8, 5)

    def test_yield_to_call_and_worst(self):
        """Check that it yield to call and worst."""
        r = F.yield_to_worst(105, 100, 9, 10, [(3, 101)], 2)
        ytc = F.yield_to_call(105, 100, 9, 3, 101, 2)
        assert r["worst"] == pytest.approx(ytc) and "call" in r["scenario"] and ytc < F.ytm(105, 100, 9, 10, 2)

    def test_accrued_tbill_ecl_post_tax(self):
        """Check that accrued tbill ecl post tax."""
        assert F.accrued_interest(100, 7.2, 2, 90, 180) == pytest.approx(1.8)
        r = F.tbill_yield(98.5, 100, 91)
        assert r["yield"] == pytest.approx(1.5 / 98.5 * 365 / 91 * 100)
        assert F.expected_credit_loss(1_000_000, 2, 60)["ecl"] == pytest.approx(12_000)
        assert F.expected_credit_loss(1_000_000, 2, 60, 3)["pd_cumulative"] == pytest.approx(1 - 0.98 ** 3)
        assert F.post_tax_yield(8, 30) == pytest.approx(8 * (1 - 0.312)) and F.post_tax_yield(6, 30, "tax_free") == 6

    def test_ladder(self):
        """Test ladder."""
        rungs = F.build_ladder(1_000_000, 5, {1: 6.5, 5: 7.2})
        assert len(rungs) == 5 and rungs[0]["amount"] == 200_000 and rungs[4]["annual_income"] == pytest.approx(14_400)

    def test_nelson_siegel_recovers_its_curve(self):
        """Check that nelson siegel recovers its curve."""
        m = np.array([0.25, 0.5, 1, 2, 5, 10, 30])
        y = F.nelson_siegel(m, 7.0, -1.5, 1.0, 2.0)
        r = F.fit_nelson_siegel(list(m), list(y))
        assert r["rmse"] < 0.01 and r["b0"] == pytest.approx(7.0, abs=0.1) and r["shape"] == "upward sloping"
        with pytest.raises(ValueError):
            F.fit_nelson_siegel([1, 2], [6, 7])

    def test_deposit_insurance(self):
        """Test deposit insurance."""
        r = F.deposit_insurance({"SBI": 700_000, "HDFC": 300_000})
        assert r["uninsured_total"] == 200_000 and r["rows"][0]["bank"] == "SBI"


@pytest.fixture
def mgr():
    """Provide mgr for the tests.

    Returns:
        The mgr.
    """
    db = FakeDB([{"name": "SBI FD", "type": "fixed deposit", "quantity": 1, "buy_price": 700_000},
                 {"name": "HDFC FD", "type": "fixed deposit", "quantity": 1, "buy_price": 300_000},
                 {"name": "TCS", "type": "stock", "quantity": 1, "buy_price": 4000}])
    return F.FixedIncomeManager(db, today_fn=lambda: TODAY), db


class TestManager:
    """Tests for manager."""
    def test_bond_calc(self, mgr):
        """Test bond calc.

        Args:
            mgr: The mgr.
        """
        m, _ = mgr
        r = m.bond_calc({"coupon": "7.18", "years": "7", "price": "101.5"})
        assert r["confidence"] >= 0.85 and "duration" in r["response"] and r["data"]["ytm"] < 7.18
        assert m.bond_calc({"coupon": "8"})["confidence"] == 0.5
        r2 = m.bond_calc({"coupon": "9", "years": "10", "price": "105", "call_years": "3", "call_price": "101"})
        assert "Yield to worst" in r2["response"]

    def test_book_lifecycle_and_rate_shock(self, mgr):
        """Check that book lifecycle and rate shock.

        Args:
            mgr: The mgr.
        """
        m, db = mgr
        assert "empty" in m.list_bonds({})["response"]
        assert m.add_bond({"name": "GS 2033", "coupon": "7.18", "maturity": "2033-08-14", "quantity": "50", "price": "101.5"})["confidence"] == 0.9
        m.add_bond({"name": "SDL 2029", "coupon": "7.4", "years": "3", "quantity": "100", "price": "100.2"})
        lst = m.list_bonds({})
        assert "Bond book" in lst["response"] and lst["data"]["aggregate"]["mod"] > 0
        cut = m.rate_shock({"change": "1", "direction": "cut"})
        hike = m.rate_shock({"bps": "100"})
        assert cut["data"]["change"] > 0 > hike["data"]["change"] and cut["data"]["bps"] == -100
        assert "Removed" in m.remove_bond({"name": "sdl 2029"})["response"] and len(db.get_bonds()) == 1
        assert m.add_bond({"name": "X"})["confidence"] == 0.5

    def test_ladder_credit_post_tax_curve_tbill(self, mgr):
        """Check that ladder credit post tax curve tbill.

        Args:
            mgr: The mgr.
        """
        m, _ = mgr
        assert "rungs" in m.bond_ladder({"amount": "10 lakh", "years": "5"})["response"]
        assert m.credit_loss({"exposure": "5 lakh", "pd": "2", "years": "3"})["data"]["ecl"] > 0
        r = m.compare_post_tax_yield({"fd": "7.5", "tax_free": "5.8", "slab": "30", "inflation": "6"})
        assert r["data"]["options"][0][0] == "Tax-free bond"
        assert "fitted" in m.yield_curve({"points": {"0.25": 5.6, "1": 5.8, "5": 6.4, "10": 6.6, "30": 7.1}})["response"]
        assert "T-bill" in m.tbill_yield({"price": "98.6", "days": "91"})["response"]

    def test_deposit_insurance_check(self, mgr):
        """Test deposit insurance check.

        Args:
            mgr: The mgr.
        """
        m, _ = mgr
        r = m.deposit_insurance_check({})
        assert r["data"]["uninsured_total"] == 200_000 and "SBI" in r["response"]

    def test_bonds_feed_the_risk_engine_with_their_duration(self, mgr):
        """Check that bonds feed the risk engine with their duration.

        Args:
            mgr: The mgr.
        """
        from modules.pluto.risk import RiskManager
        m, db = mgr
        m.add_bond({"name": "GS 2033", "coupon": "7.18", "maturity": "2033-08-14", "quantity": "50", "price": "101.5"})
        rm = RiskManager(db, today_fn=lambda: TODAY)
        bond = next(p for p in rm.positions() if p.type == "bond")
        assert bond.cls == "debt" and bond.duration == pytest.approx(5.1, abs=0.6)
        from modules.pluto.risk import stress
        r = stress([bond], {"rates_bps": 100})
        assert r["change_pct"] == pytest.approx(-bond.duration, abs=0.01)
