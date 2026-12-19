# tests/test_pluto_tax_relief.py
"""
Pluto: reinvestment relief (sections 54 / 54F / 54EC; 82 / 86 / 85 in the Income-tax Act 2025) and capital-loss set-off.
Expected values are the published worked examples: a Rs 70 lakh building gain with Rs 50 lakh in bonds leaves Rs 20 lakh
taxable; STCG 1.75 lakh, STCL 42,000, LTCG 85,000 and a brought-forward LTCL of 96,000 leave 1.33 lakh short term, nil long
term and 11,000 long-term loss to carry forward.
"""
from __future__ import annotations

import os
import sys
from datetime import date

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from modules.pluto import wealth as w
from modules.pluto.rules import RULES

L, CR = 100_000, 10_000_000
TODAY = date(2026, 12, 15)


# ------------------------------------------------------------ reinvestment relief

class TestReinvestmentRelief:
    """Tests for reinvestment relief."""
    def test_bonds_on_a_building_gain(self):
        """Check that bonds on a building gain."""
        r = w.reinvestment_relief(70 * L, "land_building", bonds=50 * L)
        assert (r["bonds_exempt"], r["taxable"]) == (50 * L, 20 * L)
        assert r["tax"] == pytest.approx(20 * L * 0.125 * 1.04)
        assert r["saving"] == pytest.approx(50 * L * 0.125 * 1.04)

    def test_bonds_are_capped(self):
        """Check that bonds are capped."""
        r = w.reinvestment_relief(80 * L, "land_building", bonds=80 * L)
        assert r["bonds_exempt"] == 50 * L and r["bonds_over_cap"] == 30 * L and r["taxable"] == 30 * L

    def test_section_54_house_for_house(self):
        """Check that section 54 house for house."""
        r = w.reinvestment_relief(40 * L, "house", new_house=30 * L)
        assert r["house_section"] == "54" and r["house_exempt"] == 30 * L and r["taxable"] == 10 * L
        assert r["house_for_full_exemption"] == 40 * L

    def test_section_54_cap_of_ten_crore(self):
        """Check that section 54 cap of ten crore."""
        r = w.reinvestment_relief(15 * CR, "house", new_house=20 * CR)
        assert r["house_exempt"] == 10 * CR and r["house_over_cap"] == 10 * CR

    def test_54_and_54ec_together_never_exceed_the_gain(self):
        """Check that 54 and 54ec together never exceed the gain."""
        r = w.reinvestment_relief(60 * L, "house", new_house=40 * L, bonds=50 * L)
        assert r["house_exempt"] == 40 * L and r["bonds_exempt"] == 20 * L and r["taxable"] == 0
        assert r["bonds_unused_room"] == 0

    def test_section_54f_is_proportional_to_net_sale(self):
        """Check that section 54f is proportional to net sale."""
        r = w.reinvestment_relief(20 * L, "other", net_sale=50 * L, new_house=25 * L)
        assert r["house_section"] == "54F" and r["house_exempt"] == pytest.approx(10 * L)
        assert r["house_for_full_exemption"] == 50 * L

    def test_54f_investing_all_proceeds_exempts_everything(self):
        """Check that 54f investing all proceeds exempts everything."""
        assert w.reinvestment_relief(20 * L, "other", net_sale=50 * L, new_house=60 * L)["taxable"] == 0

    def test_no_bonds_for_shares_or_gold(self):
        """Check behaviour with no bonds for shares or gold."""
        r = w.reinvestment_relief(20 * L, "other", bonds=20 * L)
        assert not r["bonds_allowed"] and r["bonds_exempt"] == 0 and r["taxable"] == 20 * L

    def test_54f_needs_net_sale_and_sane_inputs(self):
        """Check that 54f needs net sale and sane inputs."""
        with pytest.raises(ValueError, match="net sale"):
            w.reinvestment_relief(20 * L, "other", new_house=10 * L)
        with pytest.raises(ValueError, match="smaller than the gain"):
            w.reinvestment_relief(20 * L, "other", net_sale=10 * L, new_house=10 * L)
        with pytest.raises(ValueError):
            w.reinvestment_relief(0, "house")
        with pytest.raises(ValueError):
            w.reinvestment_relief(10 * L, "car")
        with pytest.raises(ValueError):
            w.reinvestment_relief(float("nan"), "house")

    def test_deadlines(self):
        """Test deadlines."""
        d = w.reinvestment_relief(10 * L, "house", sold_on=date(2026, 8, 31))["deadlines"]
        assert d["bonds_by"] == date(2027, 2, 28)                     # 6 months, clamped to February's last day
        assert (d["house_bought_from"], d["house_bought_by"], d["house_built_by"]) == (date(2025, 8, 31), date(2028, 8, 31), date(2029, 8, 31))

    def test_add_months(self):
        """Test add months."""
        assert w.add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
        assert w.add_months(date(2026, 3, 15), -12) == date(2025, 3, 15)

    def test_caps_come_from_the_rules_file(self):
        """Check that caps come from the rules file."""
        assert w.HOUSE_RELIEF_CAP == RULES["reinvestment"]["house_cap"] and w.BONDS_CAP == RULES["reinvestment"]["bonds_cap"]


# ------------------------------------------------------------ loss set-off

class TestLossSetoff:
    """Tests for loss setoff."""
    def test_published_example(self):
        """Test published example."""
        r = w.loss_setoff(st_gain=1.75 * L, st_loss=42_000, lt_gain=85_000, bf_lt_loss=96_000)
        assert (r["net_st"], r["net_lt"]) == (133_000, 0)
        assert r["carry_forward"] == {"short_term": 0, "long_term": 11_000}

    def test_long_term_loss_never_touches_short_term_gain(self):
        """Check that long term loss never touches short term gain."""
        r = w.loss_setoff(st_gain=2 * L, lt_loss=3 * L)
        assert r["net_st"] == 2 * L and r["carry_forward"]["long_term"] == 3 * L

    def test_short_term_loss_can_absorb_long_term_gain(self):
        """Check that short term loss can absorb long term gain."""
        r = w.loss_setoff(lt_gain=5 * L, st_loss=2 * L)
        assert r["net_lt"] == 3 * L and r["used"]["st_loss_vs_lt"] == 2 * L

    def test_equity_short_loss_goes_to_the_dearer_short_gain_first(self):
        """Check that equity short loss goes to the dearer short gain first."""
        r = w.loss_setoff(st_gain=1 * L, lt_gain=4 * L, st_loss=1.5 * L)
        assert r["net_st"] == 0 and r["net_lt"] == 3.5 * L

    def test_non_equity_low_slab_puts_short_loss_on_long_gain_first(self):
        """Check that non equity low slab puts short loss on long gain first."""
        r = w.loss_setoff(st_gain=1 * L, lt_gain=3 * L, st_loss=1.5 * L, equity=False, slab_pct=5)
        assert r["net_lt"] == 1.5 * L and r["net_st"] == 1 * L

    def test_the_set_off_never_costs_more_than_none(self):
        """Check that the set off never costs more than none."""
        import itertools
        for sg, sl, lg, ll in itertools.product((0, 50_000, 3 * L), repeat=4):
            for eq in (True, False):
                r = w.loss_setoff(st_gain=sg, st_loss=sl, lt_gain=lg, lt_loss=ll, equity=eq)
                assert r["tax"] <= r["tax_without_setoff"] + 1e-6 and r["net_st"] >= 0 and r["net_lt"] >= 0

    def test_losses_are_conserved(self):
        """Check that losses are conserved."""
        r = w.loss_setoff(st_gain=1 * L, st_loss=4 * L, lt_gain=1 * L, lt_loss=2 * L, bf_st_loss=1 * L, bf_lt_loss=1 * L)
        used = sum(r["used"].values())
        assert used + r["carry_forward"]["short_term"] + r["carry_forward"]["long_term"] == pytest.approx(8 * L)
        assert used == pytest.approx(2 * L)                           # all gains absorbed

    def test_the_exemption_applies_after_set_off(self):
        """Check that the exemption applies after set off."""
        r = w.loss_setoff(lt_gain=2 * L, lt_loss=50_000)
        assert r["exemption_used"] == w.LTCG_EXEMPT and r["tax"] == pytest.approx(25_000 * 0.125 * 1.04)

    def test_bad_input(self):
        """Check behaviour with bad input."""
        with pytest.raises(ValueError):
            w.loss_setoff(st_gain=-1)
        with pytest.raises(ValueError):
            w.loss_setoff(st_gain=1, slab_pct=90)


# ------------------------------------------------------------ the replies

@pytest.fixture
def mgr():
    """Provide mgr for the tests.

    Returns:
        The mgr.
    """
    return w.WealthManager(None, today_fn=lambda: TODAY)


class TestReplies:
    """Tests for replies."""
    def test_relief_reply(self, mgr):
        """Check that relief reply.

        Args:
            mgr: The mgr.
        """
        r = mgr.reinvestment_relief({"gain": "70 lakh", "asset": "commercial plot", "bonds": "50 lakh", "sold_on": "2026-08-31"})
        text = r["response"]
        assert r["confidence"] > 0.8 and "54EC" in text and "section 85" in text and "28 Feb 2027" in text
        assert "Capital Gains Account Scheme" in text and "54F also needs" in text

    def test_relief_reply_for_a_house_names_both_section_numbers(self, mgr):
        """Check that relief reply for a house names both section numbers.

        Args:
            mgr: The mgr.
        """
        text = mgr.reinvestment_relief({"gain": "40 lakh", "asset": "flat", "new_house": "30 lakh"})["response"]
        assert "section 54, 82 in the new Act" in text and "54F also needs" not in text

    def test_relief_asks_when_it_lacks_the_basics(self, mgr):
        """Check that relief asks when it lacks the basics.

        Args:
            mgr: The mgr.
        """
        assert mgr.reinvestment_relief({"gain": "10 lakh"})["confidence"] == 0.5

    def test_relief_reports_bad_input(self, mgr):
        """Check that relief reports bad input.

        Args:
            mgr: The mgr.
        """
        assert mgr.reinvestment_relief({"gain": "10 lakh", "asset": "shares", "new_house": "5 lakh"})["confidence"] < 0.5

    def test_setoff_reply(self, mgr):
        """Check that setoff reply.

        Args:
            mgr: The mgr.
        """
        r = mgr.loss_setoff({"st_gain": "1.75 lakh", "st_loss": "42000", "lt_gain": "85000", "bf_lt_loss": "96000"})
        assert r["data"]["carry_forward"]["long_term"] == 11_000 and "8 years" in r["response"]
        assert "can't reduce salary" in r["response"]

    def test_setoff_accepts_negative_numbers_for_losses(self, mgr):
        """Check that setoff accepts negative numbers for losses.

        Args:
            mgr: The mgr.
        """
        r = mgr.loss_setoff({"st_gain": "100000", "st_loss": "-30000"})
        assert r["data"]["net_st"] == 70_000

    def test_setoff_asks_when_empty(self, mgr):
        """Check that setoff asks when empty.

        Args:
            mgr: The mgr.
        """
        assert mgr.loss_setoff({})["confidence"] == 0.5

    def test_review_note_after_the_rules_expire(self):
        """Check that review note after the rules expire."""
        m = w.WealthManager(None, today_fn=lambda: date(2027, 5, 1))
        assert "out of date" in m.loss_setoff({"st_gain": "100000"})["response"]


def test_engine_routes_both_intents():
    """Check that engine routes both intents."""
    from modules.pluto.engine import PlutoEngine
    assert {"reinvestment_relief", "loss_setoff"} <= set(PlutoEngine._WEALTH_INTENTS)
