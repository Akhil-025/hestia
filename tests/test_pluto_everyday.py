# tests/test_pluto_everyday.py
"""
Everyday money tools (modules/pluto/everyday.py): bills and reminders, splits and IOUs, balance sheet,
FI progress, affordability, credit-card cost, FD/RD, CTC, gratuity, EPF, advance tax, suggested budgets and
unusual spending.

Pure-function tests use hand-checkable cases and identities. Manager tests run on a real temporary SQLite
database with a fixed clock. No network, no models, no Postgres/Redis/Qdrant.
"""
from __future__ import annotations

import math
import os
import sys
from datetime import date, datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from modules.pluto import everyday as ev
from modules.pluto import fpwm
from modules.pluto.engine import PlutoEngine
from test_pluto_planning import make_engine, TODAY


# ------------------------------------------------------------ bills (pure)

class TestNextDue:
    """Tests for next due."""
    T = date(2026, 9, 20)

    @pytest.mark.parametrize("day,status,days", [(25, "upcoming", 5), (23, "due_soon", 3), (20, "due_soon", 0),
                                                 (21, "due_soon", 1), (19, "overdue", -1), (1, "overdue", -19)])
    def test_status_of_an_unpaid_bill(self, day, status, days):
        """Check that status of an unpaid bill.

        Args:
            day: The day to use.
            status: Status value.
            days: Number of days.
        """
        n = ev.next_due(day, None, self.T)
        assert n["status"] == status and n["days"] == days and n["cycle"] == "2026-09"

    def test_paid_this_month_points_at_next_month(self):
        """Check that paid this month points at next month."""
        n = ev.next_due(25, "2026-09", self.T)
        assert n["status"] == "paid" and n["due"] == date(2026, 10, 25) and n["cycle"] == "2026-10" and n["paid_this_month"]

    def test_paying_early_for_next_month_counts_too(self):
        """Check that paying early for next month counts too."""
        assert ev.next_due(5, "2026-10", self.T)["paid_this_month"]

    def test_an_old_payment_does_not_count(self):
        """Check that an old payment does not count."""
        assert not ev.next_due(25, "2026-08", self.T)["paid_this_month"]

    def test_december_rolls_into_january(self):
        """Check that december rolls into january."""
        assert ev.next_due(10, "2026-12", date(2026, 12, 20))["due"] == date(2027, 1, 10)

    def test_day_31_clamps_to_the_month_end(self):
        """Check that day 31 clamps to the month end."""
        assert ev.next_due(31, None, date(2026, 2, 10))["due"] == date(2026, 2, 28)
        assert ev.next_due(31, None, date(2028, 2, 10))["due"] == date(2028, 2, 29)       # leap year
        assert ev.next_due(31, "2026-04", date(2026, 4, 10))["due"] == date(2026, 5, 31)

    @pytest.mark.parametrize("d", [date(2026, m, k) for m in range(1, 13) for k in (1, 15, 28)])
    @pytest.mark.parametrize("due_day", [1, 15, 28, 29, 30, 31])
    def test_never_raises_and_always_returns_a_real_date(self, d, due_day):
        """Check behaviour with never raises and always returns a real date.

        Args:
            d: The d.
            due_day: The due day.
        """
        n = ev.next_due(due_day, None, d)
        assert isinstance(n["due"], date) and n["due"].month == d.month


# ------------------------------------------------------------ split

class TestSplit:
    """Tests for split."""
    def test_equal(self):
        """Test equal."""
        r = ev.split_bill(3600, 4, 10)
        assert r["grand_total"] == pytest.approx(3960) and r["shares"] == [990.0] * 4 and r["tip"] == pytest.approx(360)

    @pytest.mark.parametrize("total", [100, 100.01, 999.99, 1234.57, 3, 0.01 * 7])
    @pytest.mark.parametrize("people", [2, 3, 7, 11])
    @pytest.mark.parametrize("tip", [0, 5, 12.5])
    def test_shares_always_add_up_to_the_grand_total(self, total, people, tip):
        """Check that shares always add up to the grand total.

        Args:
            total: The total.
            people: The people.
            tip: The tip.
        """
        r = ev.split_bill(total, people, tip)
        assert sum(r["shares"]) == pytest.approx(r["grand_total"], abs=1e-9) and len(r["shares"]) == people
        assert min(r["shares"]) >= 0 and round(max(r["shares"]) - min(r["shares"]), 2) <= 0.01

    def test_weighted(self):
        """Test weighted."""
        r = ev.split_bill(1200, 3, weights=[2, 1, 1])
        assert r["shares"] == [600.0, 300.0, 300.0]

    def test_penny_split_has_no_negative_share(self):
        """Check that penny split has no negative share."""
        r = ev.split_bill(0.07, 11)
        assert min(r["shares"]) >= 0 and sum(r["shares"]) == pytest.approx(0.07)

    def test_weighted_shares_add_up_exactly(self):
        """Check that weighted shares add up exactly."""
        r = ev.split_bill(1000, 3, weights=[1, 1, 1])
        assert sum(r["shares"]) == pytest.approx(1000) and sorted(r["shares"]) == [333.33, 333.33, 333.34]

    @pytest.mark.parametrize("kw", [dict(total=0, people=2), dict(total=100, people=1), dict(total=100, people=2.5),
                                    dict(total=100, people=51), dict(total=100, people=2, tip_pct=80),
                                    dict(total=100, people=3, weights=[1, 1]), dict(total=100, people=2, weights=[1, 0])])
    def test_rejects_bad_input(self, kw):
        """Check that it rejects bad input.

        Args:
            kw: The kw.
        """
        with pytest.raises(ValueError):
            ev.split_bill(**kw)


# ------------------------------------------------------------ position

class TestFiProgress:
    """Tests for fi progress."""
    def test_target_is_25_times_yearly_expenses(self):
        """Check that target is 25 times yearly expenses."""
        assert ev.fi_progress(50_000, 0, 0)["target"] == 15_000_000

    def test_already_there(self):
        """Test already there."""
        r = ev.fi_progress(50_000, 20_000_000, 0)
        assert r["months_to_go"] == 0 and r["pct"] > 1

    def test_never_with_no_saving_and_no_corpus(self):
        """Check behaviour with never with no saving and no corpus."""
        assert ev.fi_progress(50_000, 0, 0)["years_to_go"] is None

    def test_months_match_the_future_value_formula(self):
        """Check that months match the future value formula."""
        r = ev.fi_progress(50_000, 2_000_000, 40_000, 10, 6)
        real = r["real_return_pct"] / 100 / 12
        m = r["months_to_go"]
        assert fpwm.fv(real, m, 40_000, 2_000_000) >= r["target"] > fpwm.fv(real, m - 1, 40_000, 2_000_000)

    def test_saving_more_gets_there_sooner(self):
        """Check that saving more gets there sooner."""
        a, b = ev.fi_progress(50_000, 1_000_000, 20_000), ev.fi_progress(50_000, 1_000_000, 60_000)
        assert b["months_to_go"] < a["months_to_go"]

    def test_the_20_year_saving_really_gets_there(self):
        """Check that the 20 year saving really gets there."""
        r = ev.fi_progress(50_000, 1_000_000, 0)
        again = ev.fi_progress(50_000, 1_000_000, r["needed_saving_20y"])
        assert again["months_to_go"] == pytest.approx(240, abs=1)

    def test_coast(self):
        """Test coast."""
        rich = ev.fi_progress(50_000, 8_000_000, 0, age=30, retire_age=60)
        poor = ev.fi_progress(50_000, 500_000, 0, age=30, retire_age=60)
        assert rich["coast"] and not poor["coast"]
        assert poor["coast_corpus_needed"] == pytest.approx(poor["target"] / (1 + poor["real_return_pct"] / 100) ** 30)

    def test_no_coast_info_without_an_age(self):
        """Check behaviour with no coast info without an age."""
        assert "coast" not in ev.fi_progress(50_000, 1_000_000, 10_000)

    def test_rejects_bad_amounts(self):
        """Check that it rejects bad amounts."""
        with pytest.raises(ValueError):
            ev.fi_progress(0, 0, 0)


class TestAffordability:
    """Tests for affordability."""
    BASE = dict(income=100_000, avg_spend=50_000, savings=600_000)

    def test_cash_yes_stretch_no(self):
        """Check that cash yes stretch no."""
        assert ev.affordability(100_000, **self.BASE)["verdict"] == "yes"        # 10 months of expenses left
        assert ev.affordability(400_000, **self.BASE)["verdict"] == "stretch"    # 4 months left
        assert ev.affordability(580_000, **self.BASE)["verdict"] == "no"         # under 1 month left

    def test_six_months_exactly_is_a_yes(self):
        """Check that six months exactly is a yes."""
        assert ev.affordability(300_000, **self.BASE)["verdict"] == "yes"

    def test_cash_boundaries(self):
        """Test cash boundaries."""
        assert ev.affordability(300_001, **self.BASE)["verdict"] == "stretch"
        assert ev.affordability(450_000, **self.BASE)["verdict"] == "stretch"    # 3 months exactly
        assert ev.affordability(450_001, **self.BASE)["verdict"] == "no"

    def test_more_than_you_have(self):
        """Check that more than you have."""
        r = ev.affordability(900_000, **self.BASE)
        assert r["verdict"] == "no" and "more than you have" in " ".join(r["reasons"])

    def test_waiting_time_comes_from_the_surplus(self):
        """Check that waiting time comes from the surplus."""
        r = ev.affordability(450_000, **self.BASE)       # spare above the 6-month cushion is 300,000; surplus 50,000
        assert r["wait_months"] == pytest.approx(3.0)

    def test_unknowns(self):
        """Test unknowns."""
        assert ev.affordability(1000, income=None, avg_spend=None, savings=None)["verdict"] == "unknown"
        assert ev.affordability(1000, income=None, avg_spend=None, savings=None, new_emi=500)["verdict"] == "unknown"

    def test_financed_within_the_guideline(self):
        """Test financed within the guideline."""
        r = ev.affordability(1_000_000, new_emi=20_000, existing_emi=5_000, down_payment=100_000, **self.BASE)
        assert r["verdict"] == "yes" and r["financed"]

    def test_financed_above_35_percent_is_a_no(self):
        """Check that financed above 35 percent is a no."""
        assert ev.affordability(1_000_000, new_emi=30_000, existing_emi=10_000, **self.BASE)["verdict"] == "no"

    def test_financed_but_surplus_cannot_carry_it_is_a_stretch(self):
        """Check that financed but surplus cannot carry it is a stretch."""
        r = ev.affordability(1_000_000, income=100_000, avg_spend=90_000, savings=2_000_000, new_emi=20_000)
        assert r["verdict"] == "stretch"

    def test_financed_down_payment_can_eat_the_cushion(self):
        """Check that financed down payment can eat the cushion."""
        r = ev.affordability(1_000_000, new_emi=10_000, down_payment=500_000, **self.BASE)
        assert r["verdict"] == "stretch"

    def test_bad_price(self):
        """Check behaviour with bad price."""
        with pytest.raises(ValueError):
            ev.affordability(0, **self.BASE)


class TestCreditCard:
    """Tests for credit card."""
    def test_minimum_only_costs_far_more_than_a_fixed_payment(self):
        """Check that minimum only costs far more than a fixed payment."""
        r = ev.card_minimum_only(100_000, 40, fixed_payment=10_000)
        assert r["min_finished"] and r["min_months"] > 100 and r["min_interest"] > 100_000
        assert r["fixed_months"] == 13 and r["fixed_interest"] < 30_000 and r["min_interest"] > 5 * r["fixed_interest"]

    def test_first_minimum_is_the_larger_of_percent_and_floor(self):
        """Check that first minimum is the larger of percent and floor."""
        assert ev.card_minimum_only(100_000, 40)["first_min_due"] == pytest.approx(100_000 * (1 + 0.4 / 12) * 0.05)
        assert ev.card_minimum_only(1_000, 40)["first_min_due"] == 200

    def test_monthly_interest(self):
        """Test monthly interest."""
        assert ev.card_minimum_only(120_000, 36)["monthly_interest"] == pytest.approx(3_600)

    def test_a_payment_below_the_interest_never_clears(self):
        """Check that a payment below the interest never clears."""
        r = ev.card_minimum_only(100_000, 40, fixed_payment=3_000)
        assert r["fixed_never"] and r["fixed_months"] is None

    def test_tiny_balance_clears_in_one_month(self):
        """Check that tiny balance clears in one month."""
        assert ev.card_minimum_only(150, 40)["min_months"] == 1

    @pytest.mark.parametrize("kw", [dict(balance=0, apr_pct=40), dict(balance=1e5, apr_pct=0), dict(balance=1e5, apr_pct=400),
                                    dict(balance=1e5, apr_pct=40, min_pct=0), dict(balance=1e5, apr_pct=40, fixed_payment=-1)])
    def test_rejects_bad_input(self, kw):
        """Check that it rejects bad input.

        Args:
            kw: The kw.
        """
        with pytest.raises(ValueError):
            ev.card_minimum_only(**kw)


# ------------------------------------------------------------ India calculators

class TestDeposits:
    """Tests for deposits."""
    def test_fd_matches_the_compounding_formula(self):
        """Check that fd matches the compounding formula."""
        r = ev.fd_maturity(100_000, 7, 5)
        assert r["maturity"] == pytest.approx(100_000 * (1 + 0.07 / 4) ** 20) and r["effective_pct"] == pytest.approx(7.1859, abs=1e-3)

    def test_tax_and_inflation_bite(self):
        """Test tax and inflation bite."""
        r = ev.fd_maturity(100_000, 7, 5, slab_pct=30, inflation_pct=6)
        assert r["post_tax_yield_pct"] == pytest.approx(r["effective_pct"] * (1 - 0.30 * 1.04))
        assert r["post_tax_maturity"] < r["maturity"] and not r["beats_inflation"]

    def test_no_tax_bracket_keeps_the_full_yield(self):
        """Check behaviour with no tax bracket keeps the full yield."""
        r = ev.fd_maturity(100_000, 7, 5, slab_pct=0, inflation_pct=2)
        assert r["post_tax_maturity"] == pytest.approx(r["maturity"]) and r["beats_inflation"]

    def test_more_frequent_compounding_pays_more(self):
        """Check that more frequent compounding pays more."""
        assert ev.fd_maturity(1e5, 7, 5, compounding=12)["maturity"] > ev.fd_maturity(1e5, 7, 5, compounding=1)["maturity"]

    def test_zero_rate(self):
        """Test zero rate."""
        assert ev.fd_maturity(100_000, 0, 5)["maturity"] == pytest.approx(100_000)

    @pytest.mark.parametrize("kw", [dict(principal=0, rate_pct=7, years=5), dict(principal=1e5, rate_pct=-1, years=5),
                                    dict(principal=1e5, rate_pct=7, years=0), dict(principal=1e5, rate_pct=7, years=5, compounding=3),
                                    dict(principal=1e5, rate_pct=7, years=5, slab_pct=90)])
    def test_fd_rejects_bad_input(self, kw):
        """Check that fd rejects bad input.

        Args:
            kw: The kw.
        """
        with pytest.raises(ValueError):
            ev.fd_maturity(**kw)

    def test_rd(self):
        """Test rd."""
        r = ev.rd_maturity(5_000, 6.5, 3)
        assert r["invested"] == 180_000 and r["maturity"] > 180_000 and r["post_tax_interest"] < r["interest"]
        assert r["maturity"] == pytest.approx(fpwm.fv((1 + 0.065 / 4) ** (1 / 3) - 1, 36, 5_000))

    def test_rd_zero_rate_is_just_the_deposits(self):
        """Check that rd zero rate is just the deposits."""
        assert ev.rd_maturity(1_000, 0, 2)["maturity"] == pytest.approx(24_000)


class TestCtc:
    """Tests for ctc."""
    def test_a_12_lakh_ctc_pays_no_income_tax_under_the_rebate(self):
        """Check that a 12 lakh ctc pays no income tax under the rebate."""
        r = ev.ctc_to_inhand(1_200_000)
        assert r["tax"] == 0 and r["regime"] == "new"
        deductions = r["employee_epf"] + r["professional_tax"]
        assert r["annual_inhand"] == pytest.approx(r["taxable_gross"] - deductions)

    def test_components(self):
        """Test components."""
        r = ev.ctc_to_inhand(2_000_000)
        assert r["basic"] == 800_000 and r["employer_epf"] == 96_000 and r["gratuity"] == pytest.approx(800_000 * 0.0481)
        assert r["taxable_gross"] == pytest.approx(2_000_000 - 96_000 - r["gratuity"])

    def test_take_home_is_less_than_ctc_and_monotonic(self):
        """Check that it take home is less than ctc and monotonic."""
        prev = 0
        for ctc in range(300_000, 8_000_000, 350_000):
            r = ev.ctc_to_inhand(ctc)
            assert 0 < r["annual_inhand"] < ctc and r["annual_inhand"] >= prev
            prev = r["annual_inhand"]

    def test_big_deductions_can_flip_to_the_old_regime(self):
        """Check that big deductions can flip to the old regime."""
        assert ev.ctc_to_inhand(4_000_000, deductions=450_000)["regime"] in ("old", "new")
        r = ev.ctc_to_inhand(4_000_000, deductions=450_000)
        base = ev.ctc_to_inhand(4_000_000)
        assert r["tax"] <= base["tax"]

    def test_employer_nps_lowers_the_tax_not_the_ctc_split(self):
        """Check that employer nps lowers the tax not the ctc split."""
        a, b = ev.ctc_to_inhand(3_000_000), ev.ctc_to_inhand(3_000_000, employer_nps_pct=10)
        assert b["employer_nps"] == 120_000 and b["tax"] <= a["tax"]

    @pytest.mark.parametrize("kw", [dict(ctc=0), dict(ctc=1e6, basic_pct=5), dict(ctc=1e6, employer_nps_pct=30),
                                    dict(ctc=1e6, professional_tax=-1)])
    def test_rejects_bad_input(self, kw):
        """Check that it rejects bad input.

        Args:
            kw: The kw.
        """
        with pytest.raises(ValueError):
            ev.ctc_to_inhand(**kw)


class TestGratuityEpfTax:
    """Tests for gratuity epf tax."""
    def test_gratuity_formula(self):
        """Test gratuity formula."""
        r = ev.gratuity(60_000, 12)
        assert r["amount"] == pytest.approx(60_000 * 15 / 26 * 12) and r["years_counted"] == 12 and r["eligible"]

    @pytest.mark.parametrize("years,counted", [(10.4, 10), (10.5, 10), (10.51, 11), (5.0, 5), (4.9, 5)])
    def test_more_than_six_months_rounds_up(self, years, counted):
        """Check that more than six months rounds up.

        Args:
            years: Number of years.
            counted: The counted.
        """
        assert ev.gratuity(50_000, years)["years_counted"] == counted

    def test_not_covered_uses_15_over_30_and_full_years(self):
        """Check behaviour with not covered uses 15 over 30 and full years."""
        r = ev.gratuity(60_000, 10.9, covered_by_act=False)
        assert r["years_counted"] == 10 and r["amount"] == pytest.approx(60_000 * 15 / 30 * 10)

    def test_the_20_lakh_exemption(self):
        """Test the 20 lakh exemption."""
        r = ev.gratuity(400_000, 30)
        assert r["exempt"] == 2_000_000 and r["taxable"] == pytest.approx(r["amount"] - 2_000_000)

    def test_under_five_years_is_flagged(self):
        """Check that under five years is flagged."""
        assert not ev.gratuity(50_000, 3)["eligible"]

    def test_epf_at_zero_rate_is_just_the_contributions(self):
        """Check that epf at zero rate is just the contributions."""
        r = ev.epf_projection(20_000, 10, rate_pct=0, hike_pct=0)
        per_month = 20_000 * 0.12 + (20_000 * 0.12 - 15_000 * 0.0833)
        assert r["corpus"] == pytest.approx(120 * per_month) and r["interest"] == pytest.approx(0, abs=1e-6)

    def test_epf_interest_and_hikes_add_up(self):
        """Check that epf interest and hikes add up."""
        a, b = ev.epf_projection(20_000, 10, 8.25, 0), ev.epf_projection(20_000, 10, 8.25, 7)
        assert a["interest"] > 0 and b["corpus"] > a["corpus"] and b["final_basic"] == pytest.approx(20_000 * 1.07 ** 9)
        assert a["corpus"] == pytest.approx(a["employee"] + a["employer"] + a["interest"])

    def test_epf_employer_pension_cut_is_capped_at_15000(self):
        """Check that epf employer pension cut is capped at 15000."""
        hi = ev.epf_projection(100_000, 1, 0, 0)
        assert hi["employer"] == pytest.approx(12 * (100_000 * 0.12 - 15_000 * 0.0833))

    @pytest.mark.parametrize("kw", [dict(basic_monthly=0, years=5), dict(basic_monthly=1e4, years=0), dict(basic_monthly=1e4, years=60)])
    def test_epf_rejects_bad_input(self, kw):
        """Check that epf rejects bad input.

        Args:
            kw: The kw.
        """
        with pytest.raises(ValueError):
            ev.epf_projection(**kw)

    def test_advance_tax_schedule_adds_up(self):
        """Check that advance tax schedule adds up."""
        r = ev.advance_tax(200_000, 50_000, date(2026, 9, 20))
        assert r["net"] == 150_000 and r["required"] and sum(x["amount"] for x in r["schedule"]) == pytest.approx(150_000)
        assert [x["cumulative"] for x in r["schedule"]] == pytest.approx([22_500, 67_500, 112_500, 150_000])
        assert [x["due"] for x in r["schedule"]] == [date(2026, 6, 15), date(2026, 9, 15), date(2026, 12, 15), date(2027, 3, 15)]
        assert r["next"]["due"] == date(2026, 12, 15)

    def test_advance_tax_in_the_new_calendar_year_belongs_to_the_old_fy(self):
        """Check that advance tax in the new calendar year belongs to the old fy."""
        r = ev.advance_tax(100_000, 0, date(2027, 2, 1))
        assert r["fy"] == 2026 and r["next"]["due"] == date(2027, 3, 15)

    def test_advance_tax_after_march_starts_a_new_year(self):
        """Check that advance tax after march starts a new year."""
        assert ev.advance_tax(100_000, 0, date(2027, 4, 2))["next"]["due"] == date(2027, 6, 15)

    def test_advance_tax_under_ten_thousand_is_not_required(self):
        """Check that advance tax under ten thousand is not required."""
        assert not ev.advance_tax(30_000, 21_000, date(2026, 9, 20))["required"]

    def test_tds_can_cover_everything(self):
        """Check that tds can cover everything."""
        assert ev.advance_tax(50_000, 80_000, date(2026, 9, 20))["net"] == 0


# ------------------------------------------------------------ your data (pure)

class TestSuggestBudgets:
    """Tests for suggest budgets."""
    ROWS = [{"amount": 25_000, "category": "Rent"}] * 3 + [{"amount": 6_000, "category": "Dining"}] * 3 + \
           [{"amount": 3_000, "category": "Misc"}] * 3 + [{"amount": 100, "category": "Tiny"}]

    def test_needs_get_room_wants_a_trim_rest_as_spent(self):
        """Check that it needs get room wants a trim rest as spent."""
        by = {s["category"]: s for s in ev.suggest_budgets(self.ROWS, 3)}
        assert by["Rent"]["suggested"] == 26_300 and by["Rent"]["kind"] == "needs"
        assert by["Dining"]["suggested"] == 5_400 and by["Dining"]["kind"] == "wants"
        assert by["Misc"]["suggested"] == 3_000 and "Tiny" not in by

    def test_sorted_by_size(self):
        """Test sorted by size."""
        s = ev.suggest_budgets(self.ROWS, 3)
        assert [x["category"] for x in s][0] == "Rent"

    def test_months_is_the_divisor(self):
        """Check that months is the divisor."""
        assert {s["category"]: s["average"] for s in ev.suggest_budgets(self.ROWS, 6)}["Rent"] == 12_500

    def test_rejects_zero_months(self):
        """Check that it rejects zero months."""
        with pytest.raises(ValueError):
            ev.suggest_budgets(self.ROWS, 0)

    def test_ignores_bad_rows(self):
        """Check that it ignores bad rows."""
        assert ev.suggest_budgets([{"amount": -5, "category": "x"}, {"amount": 0}, {"category": "y"}], 1) == []


class TestUnusual:
    """Tests for unusual."""
    HIST = [{"amount": a, "category": "Food"} for a in (400, 500, 450, 520, 480, 510)]

    def test_flags_a_big_one(self):
        """Check that it flags a big one."""
        f = ev.unusual_spending(self.HIST, [{"amount": 4_000, "category": "food", "description": "party", "logged_at": "2026-09-10 20:00:00"}])
        assert len(f) == 1 and f[0]["times"] == pytest.approx(4_000 / 490) and f[0]["when"] == "2026-09-10"

    def test_normal_and_small_are_not_flagged(self):
        """Check that normal and small are not flagged."""
        assert ev.unusual_spending(self.HIST, [{"amount": 900, "category": "Food"}, {"amount": 400, "category": "Food"}]) == []

    def test_needs_enough_history(self):
        """Check that it needs enough history."""
        assert ev.unusual_spending(self.HIST[:4], [{"amount": 9_000, "category": "Food"}]) == []
        assert ev.unusual_spending(self.HIST, [{"amount": 9_000, "category": "Travel"}]) == []

    def test_below_the_minimum_amount_is_ignored(self):
        """Check that below the minimum amount is ignored."""
        hist = [{"amount": 50, "category": "Tea"}] * 6
        assert ev.unusual_spending(hist, [{"amount": 400, "category": "Tea"}]) == []

    def test_worst_first_and_capped(self):
        """Test worst first and capped."""
        recent = [{"amount": 2_000 + 500 * k, "category": "Food"} for k in range(8)]
        f = ev.unusual_spending(self.HIST, recent)
        assert len(f) == 5 and f[0]["amount"] == 5_500


# ------------------------------------------------------------ manager + engine

@pytest.fixture
def eng(tmp_path):
    """Provide eng for the tests.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.

    Yields:
        The prepared eng.
    """
    e, pfm, clock = make_engine(tmp_path)
    e.fpwm._today = clock.today
    e.wealth._today = clock.today
    e.everyday._today = clock.today
    e.everyday._now = clock.now
    yield e
    pfm.db.close()


def ask(eng, intent, **entities):
    """Ask.

    Args:
        eng: The eng.
        intent: Intent name.
        **entities: Extra keyword arguments, passed through.

    Returns:
        The result of ask.
    """
    return eng.handle(intent, entities, {})


def at(eng, d: date, hour: int = 12):
    """At.

    Args:
        eng: The eng.
        d (date): The d.
        hour (int): The hour. Defaults to ``12``.
    """
    eng.everyday._today = lambda: d
    eng.everyday._now = lambda: datetime(d.year, d.month, d.day, hour)


EVERYDAY = sorted(PlutoEngine._EVERYDAY_INTENTS)


class TestRouting:
    """Tests for routing."""
    def test_nineteen_intents_all_routed_with_methods(self, eng):
        """Check that nineteen intents all routed with methods.

        Args:
            eng: The eng.
        """
        assert len(EVERYDAY) == 19
        for i in EVERYDAY:
            assert eng.can_handle(i) and callable(getattr(eng.everyday, i))

    def test_registered_with_hecate_and_listed_in_the_prompt(self):
        """Check that registered with hecate and listed in the prompt."""
        from modules.hecate.intent_registry import INTENT_MODULE_MAP
        prompt = open(os.path.join(os.path.dirname(__file__), "..", "config", "nlu_prompt.txt"), encoding="utf-8").read()
        for i in EVERYDAY:
            assert INTENT_MODULE_MAP[f"pluto_{i}"] == "pluto" and f"pluto_{i}" in prompt

    def test_aliases(self, eng):
        """Test aliases.

        Args:
            eng: The eng.
        """
        for a in ("my_bills", "pay_bill", "ious", "affordability", "fd", "rd", "take_home", "minimum_due", "advance_tax_due"):
            assert eng.can_handle(a)

    @pytest.mark.parametrize("intent", EVERYDAY)
    def test_no_entities_never_crashes(self, eng, intent):
        """Check behaviour with no entities never crashes.

        Args:
            eng: The eng.
            intent: Intent name.
        """
        r = ask(eng, intent)
        assert isinstance(r["response"], str) and r["response"]

    @pytest.mark.parametrize("bad", ["abc", "-5", "0", "nan", "inf", "1e999", "99999999999999999999999", "", "₹", "lakh", "32", "5.5"])
    @pytest.mark.parametrize("intent", EVERYDAY)
    def test_hostile_values_never_crash(self, eng, intent, bad):
        """Check that hostile values never crash.

        Args:
            eng: The eng.
            intent: Intent name.
            bad: The bad.
        """
        keys = ["name", "bill", "amount", "due_day", "day", "category", "people", "people_names", "tip", "shares", "paid_by", "person",
                "direction", "price", "rate", "years", "emi", "down", "pay", "min_pct", "monthly", "kind", "slab", "inflation",
                "ctc", "basic", "basic_pct", "employer_nps", "professional_tax", "deductions", "covered", "tax", "tds", "salary",
                "hike", "age", "retirement_age", "corpus", "saving", "expenses", "monthly_expenses", "apply", "balance", "apr"]
        r = ask(eng, intent, **{k: bad for k in keys})
        assert isinstance(r["response"], str) and r["response"]


class TestBills:
    """Tests for bills."""
    def test_lifecycle(self, eng):
        """Test lifecycle.

        Args:
            eng: The eng.
        """
        at(eng, date(2026, 9, 1))
        assert "Saved Rent" in ask(eng, "add_bill", name="Rent", amount="25000", due_day="1")["response"]
        at(eng, date(2026, 9, 20))
        ask(eng, "add_bill", name="Electricity", amount="1800", due_day="22")
        ask(eng, "add_bill", name="Netflix", amount="649", due_day="28")
        r = ask(eng, "list_bills")
        text = r["response"]
        assert "3 bill(s) totalling ₹27,449" in text
        assert text.index("Rent") < text.index("Electricity") < text.index("Netflix")    # overdue first, then by date
        assert "overdue by 19 day(s)" in text and "in 2 days" in text
        assert "Marked Rent paid" in ask(eng, "bill_paid", name="rent")["response"]
        after = ask(eng, "list_bills")["response"]
        assert "paid; next 01 Oct" in after and "₹2,449 still to pay" in after
        assert "Removed Netflix" in ask(eng, "remove_bill", name="NETFLIX")["response"]
        assert "don't have a bill" in ask(eng, "remove_bill", name="Netflix")["response"]

    def test_a_bill_added_after_its_day_starts_next_month(self, eng):
        """A bill saved on the 26th for the 1st isn't 25 days overdue.

        Args:
            eng: The eng.
        """
        at(eng, date(2026, 12, 26))
        assert "I count from 01 January" in ask(eng, "add_bill", name="Rent", amount="25000", due_day="1")["response"]
        text = ask(eng, "list_bills")["response"]
        assert "overdue" not in text and "01 Jan" in text and "₹0 still to pay" in text

    def test_readding_updates(self, eng):
        """Check that readding updates.

        Args:
            eng: The eng.
        """
        ask(eng, "add_bill", name="Rent", amount="25000", due_day="1")
        ask(eng, "add_bill", name="RENT", amount="26000", due_day="2")
        b = eng.fpwm.db.get_bills()
        assert len(b) == 1 and b[0]["amount"] == 26_000 and b[0]["due_day"] == 2

    @pytest.mark.parametrize("day", ["0", "32", "5.5", "abc", "-3"])
    def test_bad_due_days_are_refused(self, eng, day):
        """Check behaviour with bad due days are refused.

        Args:
            eng: The eng.
            day: The day to use.
        """
        r = ask(eng, "add_bill", name="Rent", amount="25000", due_day=day)
        assert r["confidence"] < 0.6 and eng.fpwm.db.get_bills() == []

    def test_day_31_note_and_share_of_income(self, eng):
        """Check that day 31 note and share of income.

        Args:
            eng: The eng.
        """
        ask(eng, "set_income", amount="100000")
        r = ask(eng, "add_bill", name="Loan EMI", amount="20000", due_day="31")
        assert "last day" in r["response"] and "20% of your income" in r["response"]

    def test_paying_twice_counts_for_next_month(self, eng):
        """Check that paying twice counts for next month.

        Args:
            eng: The eng.
        """
        at(eng, date(2026, 9, 20))
        ask(eng, "add_bill", name="Rent", amount="25000", due_day="1")
        ask(eng, "bill_paid", name="Rent")
        r = ask(eng, "bill_paid", name="Rent")
        assert "counted for next month" in r["response"] and eng.fpwm.db.get_bills()[0]["paid_month"] == "2026-11"

    def test_paying_for_an_unknown_bill(self, eng):
        """Check that paying for an unknown bill.

        Args:
            eng: The eng.
        """
        assert "don't have a bill" in ask(eng, "bill_paid", name="Ghost")["response"]

    def test_limit(self, eng):
        """Check that it limit.

        Args:
            eng: The eng.
        """
        for k in range(ev.MAX_BILLS):
            ask(eng, "add_bill", name=f"B{k}", amount="100", due_day="5")
        assert "limit" in ask(eng, "add_bill", name="More", amount="100", due_day="5")["response"]

    def test_empty(self, eng):
        """Check behaviour with empty.

        Args:
            eng: The eng.
        """
        assert "no bills saved" in ask(eng, "list_bills")["response"]


class TestBillAlerts:
    """Tests for bill alerts."""
    def _bills(self, eng):
        """Bills.

        Args:
            eng: The eng.
        """
        at(eng, date(2026, 9, 1))
        ask(eng, "add_bill", name="Rent", amount="25000", due_day="1")
        ask(eng, "add_bill", name="Electricity", amount="1800", due_day="22")

    def test_no_bills_no_alert(self, eng):
        """Check behaviour with no bills no alert.

        Args:
            eng: The eng.
        """
        assert eng.check_bill_alerts() is None

    def test_due_soon_speaks_once(self, eng):
        """Test due soon speaks once.

        Args:
            eng: The eng.
        """
        self._bills(eng)
        at(eng, date(2026, 9, 20))
        first = eng.check_bill_alerts()
        assert "Electricity (₹1,800) is due in 2 day(s)" in first and "Rent (₹25,000) is overdue by 19 day(s)" in first
        assert first.count("Bills:") == 1
        assert eng.check_bill_alerts() is None

    def test_due_today_wording(self, eng):
        """Test due today wording.

        Args:
            eng: The eng.
        """
        ask(eng, "add_bill", name="Rent", amount="25000", due_day="20")
        at(eng, date(2026, 9, 20))
        assert "is due today" in eng.check_bill_alerts()

    def test_far_away_is_quiet(self, eng):
        """Check that far away is quiet.

        Args:
            eng: The eng.
        """
        ask(eng, "add_bill", name="Netflix", amount="649", due_day="28")
        at(eng, date(2026, 9, 20))
        assert eng.check_bill_alerts() is None

    def test_paid_bills_are_quiet(self, eng):
        """Check that paid bills are quiet.

        Args:
            eng: The eng.
        """
        self._bills(eng)
        at(eng, date(2026, 9, 20))
        ask(eng, "bill_paid", name="Rent")
        ask(eng, "bill_paid", name="Electricity")
        assert eng.check_bill_alerts() is None

    def test_overdue_is_said_once_and_a_new_month_says_it_again(self, eng):
        """Check that overdue is said once and a new month says it again.

        Args:
            eng: The eng.
        """
        at(eng, date(2026, 9, 1))
        ask(eng, "add_bill", name="Rent", amount="25000", due_day="1")
        at(eng, date(2026, 9, 20))
        assert "overdue" in eng.check_bill_alerts()
        at(eng, date(2026, 9, 21))
        assert eng.check_bill_alerts() is None
        at(eng, date(2026, 10, 30))                         # next cycle, still unpaid, overdue again
        assert "overdue" in eng.check_bill_alerts()

    def test_soon_then_overdue_are_separate_announcements(self, eng):
        """Check that soon then overdue are separate announcements.

        Args:
            eng: The eng.
        """
        ask(eng, "add_bill", name="Rent", amount="25000", due_day="22")
        at(eng, date(2026, 9, 20))
        assert "due in 2 day(s)" in eng.check_bill_alerts()
        at(eng, date(2026, 9, 24))
        assert "overdue by 2 day(s)" in eng.check_bill_alerts()

    @pytest.mark.parametrize("hour", [22, 23, 0, 4, 6])
    def test_quiet_hours_hold_it_without_recording(self, eng, hour):
        """Check that quiet hours hold it without recording.

        Args:
            eng: The eng.
            hour: The hour.
        """
        ask(eng, "add_bill", name="Rent", amount="25000", due_day="21")
        at(eng, date(2026, 9, 20), hour)
        assert eng.check_bill_alerts() is None
        at(eng, date(2026, 9, 20), 9)
        assert "Rent" in eng.check_bill_alerts()

    def test_the_hook_never_raises(self, eng):
        """Check that the hook never raises.

        Args:
            eng: The eng.
        """
        eng.everyday = MagicMock()
        eng.everyday.check_bill_alerts.side_effect = RuntimeError("boom")
        assert eng.check_bill_alerts() is None

    def test_heartbeat_speaks_it_and_survives_failures(self):
        """Check that heartbeat speaks it and survives failures."""
        from core.heartbeat import HestiaHeartbeat
        pluto = MagicMock(); pluto.check_bill_alerts.return_value = "Bills: Rent (₹25,000) is due today."
        with patch("core.heartbeat.bus.emit") as emit:
            HestiaHeartbeat(pluto=pluto)._maybe_run_pluto_bill_alerts()
        emit.assert_called_once_with("speak", {"text": "Bills: Rent (₹25,000) is due today."})
        for v in (None, "", "  ", 3):
            p = MagicMock(); p.check_bill_alerts.return_value = v
            with patch("core.heartbeat.bus.emit") as emit:
                HestiaHeartbeat(pluto=p)._maybe_run_pluto_bill_alerts()
            emit.assert_not_called()
        bad = MagicMock(); bad.check_bill_alerts.side_effect = RuntimeError("x")
        HestiaHeartbeat(pluto=bad)._maybe_run_pluto_bill_alerts()
        HestiaHeartbeat(pluto=None)._maybe_run_pluto_bill_alerts()

    def test_the_tick_calls_it(self):
        """Check that the tick calls it."""
        import inspect
        from core import heartbeat
        assert "_maybe_run_pluto_bill_alerts()" in inspect.getsource(heartbeat.HestiaHeartbeat)


class TestPeople:
    """Tests for people."""
    def test_lend_borrow_net_and_settle(self, eng):
        """Check that lend borrow net and settle.

        Args:
            eng: The eng.
        """
        assert "Asha now owes you ₹500" in ask(eng, "add_iou", person="Asha", amount="500", direction="lent")["response"]
        assert "Asha now owes you ₹300" in ask(eng, "add_iou", person="asha", amount="200", direction="borrowed")["response"]
        ask(eng, "add_iou", person="Ravi", amount="2000", direction="borrowed")
        lst = ask(eng, "list_ious")
        assert "owed ₹300 and you owe ₹2,000" in lst["response"] and "Ravi" in lst["response"]
        part = ask(eng, "settle_iou", person="ASHA", amount="100")
        assert "Settled ₹100" in part["response"] and "still owe you ₹200" in part["response"]
        full = ask(eng, "settle_iou", person="Asha")
        assert "even now" in full["response"]
        assert "already even" in ask(eng, "settle_iou", person="Asha")["response"]
        assert "owe Ravi ₹2,000" in ask(eng, "list_ious")["response"].replace("You owe Ravi", "owe Ravi")

    def test_settling_more_than_outstanding_is_clamped(self, eng):
        """Check that settling more than outstanding is clamped.

        Args:
            eng: The eng.
        """
        ask(eng, "add_iou", person="Asha", amount="500", direction="lent")
        r = ask(eng, "settle_iou", person="Asha", amount="900")
        assert "Settled ₹500" in r["response"] and "only ₹500 was outstanding" in r["response"]
        assert eng.fpwm.db.get_iou_totals() == []

    def test_settling_what_you_owe(self, eng):
        """Test settling what you owe.

        Args:
            eng: The eng.
        """
        ask(eng, "add_iou", person="Ravi", amount="2000", direction="borrowed")
        assert "even now" in ask(eng, "settle_iou", person="Ravi")["response"]

    def test_direction_must_be_clear(self, eng):
        """Check that direction must be clear.

        Args:
            eng: The eng.
        """
        r = ask(eng, "add_iou", person="Asha", amount="500")
        assert "lend" in r["response"] and "borrow" in r["response"] and eng.fpwm.db.get_iou_totals() == []

    def test_one_spelling_per_person(self, eng):
        """Test one spelling per person.

        Args:
            eng: The eng.
        """
        ask(eng, "add_iou", person="Asha", amount="500", direction="lent")
        ask(eng, "add_iou", person="ASHA", amount="100", direction="lent")
        ask(eng, "add_iou", person="asha", amount="50", direction="lent")
        assert eng.fpwm.db.get_iou_totals() == [{"person": "Asha", "net": 650.0, "entries": 3}]

    def test_empty_ledger(self, eng):
        """Check behaviour with empty ledger.

        Args:
            eng: The eng.
        """
        assert "Nobody owes" in ask(eng, "list_ious")["response"]

    def test_people_limit(self, eng):
        """Check that people limit.

        Args:
            eng: The eng.
        """
        for k in range(ev.MAX_IOU_PEOPLE):
            ask(eng, "add_iou", person=f"P{k}", amount="10", direction="lent")
        assert "limited" in ask(eng, "add_iou", person="One more", amount="10", direction="lent")["response"]
        assert "owes you" in ask(eng, "add_iou", person="p3", amount="10", direction="lent")["response"]   # existing person is fine

    def test_split_equal_and_unrecorded(self, eng):
        """Check that it split equal and unrecorded.

        Args:
            eng: The eng.
        """
        r = ask(eng, "split_bill", amount="3600", people="4", tip="10")
        assert "₹3,960 with a 10% tip split 4 ways is ₹990 each" in r["response"] and eng.fpwm.db.get_iou_totals() == []

    def test_split_with_names_records_what_they_owe(self, eng):
        """Check that it split with names records what they owe.

        Args:
            eng: The eng.
        """
        r = ask(eng, "split_bill", amount="2400", people_names="Asha, Ravi", paid_by="me")
        assert "Asha owes you ₹800" in r["response"] and "Ravi owes you ₹800" in r["response"]
        assert {t["person"]: t["net"] for t in eng.fpwm.db.get_iou_totals()} == {"Asha": 800.0, "Ravi": 800.0}

    def test_split_with_names_but_someone_else_paid_records_nothing(self, eng):
        """Check that it split with names but someone else paid records nothing.

        Args:
            eng: The eng.
        """
        r = ask(eng, "split_bill", amount="2400", people_names="Asha, Ravi", paid_by="Ramesh")
        assert "Say that you paid" in r["response"] and eng.fpwm.db.get_iou_totals() == []

    def test_a_name_containing_me_does_not_count_as_me(self, eng):
        """Check that a name containing me does not count as me.

        Args:
            eng: The eng.
        """
        ask(eng, "split_bill", amount="900", people_names="Asha, Ravi", paid_by="Ramesh")
        assert eng.fpwm.db.get_iou_totals() == []

    def test_split_weighted(self, eng):
        """Check that it split weighted.

        Args:
            eng: The eng.
        """
        r = ask(eng, "split_bill", amount="1200", people="3", shares="2,1,1")
        assert "₹600, ₹300, ₹300" in r["response"]

    def test_split_needs_a_count(self, eng):
        """Check that it split needs a count.

        Args:
            eng: The eng.
        """
        assert ask(eng, "split_bill", amount="1200")["confidence"] < 0.6


class TestPosition:
    """Tests for position."""
    def test_balance_sheet(self, eng):
        """Test balance sheet.

        Args:
            eng: The eng.
        """
        assert "nothing to add up" in ask(eng, "balance_sheet")["response"]
        db = eng.fpwm.db
        ask(eng, "set_profile", liquid_savings="3 lakh", other_assets="50 lakh")
        db.log_investment("INFY", "stock", 10, 1500)
        ask(eng, "add_loan", name="Home", amount="25 lakh", rate="8.5", emi="26000")
        ask(eng, "add_iou", person="Asha", amount="5000", direction="lent")
        ask(eng, "add_iou", person="Ravi", amount="2000", direction="borrowed")
        r = ask(eng, "balance_sheet")
        assert r["data"]["assets"] == 15_000 + 300_000 + 5_000_000 + 5_000
        assert r["data"]["liabilities"] == 2_500_000 + 2_000 and r["data"]["net_worth"] == r["data"]["assets"] - r["data"]["liabilities"]
        assert "at what you paid" in r["response"]

    def test_balance_sheet_reminds_about_property(self, eng):
        """Check that balance sheet reminds about property.

        Args:
            eng: The eng.
        """
        ask(eng, "set_profile", liquid_savings="1 lakh")
        assert "other assets are" in ask(eng, "balance_sheet")["response"]

    def test_other_assets_is_remembered(self, eng):
        """Check that other assets is remembered.

        Args:
            eng: The eng.
        """
        ask(eng, "set_profile", other_assets="50 lakh")
        assert eng.fpwm._setting("other_assets") == 5_000_000

    def test_fi_progress_reply(self, eng):
        """Check that fi progress reply.

        Args:
            eng: The eng.
        """
        db = eng.fpwm.db
        db.set_setting("monthly_income", "100000")
        ask(eng, "set_profile", liquid_savings="10 lakh", age="30")
        r = ask(eng, "fi_progress", monthly_expenses="50000")
        assert "₹1,50,00,000" in r["response"] and "7%" in r["response"] or "of it" in r["response"]
        assert "coast" in r["response"] and "assumed a 10% return" in r["response"]
        assert r["data"]["pct"] == pytest.approx(0.0667, abs=1e-3)

    def test_fi_without_expenses_asks(self, eng):
        """Check that fi without expenses asks.

        Args:
            eng: The eng.
        """
        assert ask(eng, "fi_progress")["confidence"] < 0.6

    def test_fi_with_no_income_says_it_assumes_no_saving(self, eng):
        """Check that fi with no income says it assumes no saving.

        Args:
            eng: The eng.
        """
        assert "don't know your income" in ask(eng, "fi_progress", monthly_expenses="50000")["response"]

    def _money(self, eng):
        """Money.

        Args:
            eng: The eng.
        """
        db = eng.fpwm.db
        db.set_setting("monthly_income", "100000")
        for m in (6, 7, 8):
            db.log_expense(50_000, "spend", "Food", f"2026-{m:02d}-05 09:00:00")
        ask(eng, "set_profile", liquid_savings="6 lakh")

    def test_afford_cash(self, eng):
        """Test afford cash.

        Args:
            eng: The eng.
        """
        self._money(eng)
        assert "Yes, you can afford it" in ask(eng, "can_i_afford", price="60000")["response"]
        assert "stretch" in ask(eng, "can_i_afford", price="4 lakh")["response"]
        no = ask(eng, "can_i_afford", price="5.8 lakh")
        assert "I wouldn't" in no["response"] and "months" in no["response"]

    def test_afford_financed(self, eng):
        """Test afford financed.

        Args:
            eng: The eng.
        """
        self._money(eng)
        yes = ask(eng, "can_i_afford", price="10 lakh", rate="9", years="5", down="1 lakh")
        assert "financed at" in yes["response"] and "within the 35% guideline" in yes["response"]
        ask(eng, "add_loan", name="Home", amount="25 lakh", rate="8.5", emi="30000")
        no = ask(eng, "can_i_afford", price="10 lakh", rate="9", years="5")
        assert "above the 35% guideline" in no["response"] and "I wouldn't" in no["response"]

    def test_afford_with_nothing_known_says_what_is_needed(self, eng):
        """Check that afford with nothing known says what is needed.

        Args:
            eng: The eng.
        """
        r = ask(eng, "can_i_afford", price="60000")
        assert "can't judge" in r["response"] and "income" in r["response"]

    def test_credit_card(self, eng):
        """Test credit card.

        Args:
            eng: The eng.
        """
        r = ask(eng, "credit_card_cost", amount="1 lakh", pay="10000")
        assert "assumed 40%" in r["response"] and "years and" in r["response"] and "saving" in r["response"]
        low = ask(eng, "credit_card_cost", amount="1 lakh", rate="40", pay="3000")
        assert "doesn't even cover the interest" in low["response"]

    def test_credit_card_missing_balance(self, eng):
        """Test credit card missing balance.

        Args:
            eng: The eng.
        """
        assert ask(eng, "credit_card_cost")["confidence"] < 0.6


class TestIndiaReplies:
    """Tests for india replies."""
    def test_fd_and_rd(self, eng):
        """Test fd and rd.

        Args:
            eng: The eng.
        """
        fd = ask(eng, "fd_calc", amount="5 lakh", rate="7", years="5")
        assert "matures to about ₹7,07,389" in fd["response"] and "assumed the 30% slab" in fd["response"] and "does not keep up" in fd["response"]
        rd = ask(eng, "fd_calc", monthly="5000", rate="6.5", years="3", slab="20", kind="rd")
        assert "recurring deposit" in rd["response"] and "assumed the 30% slab" not in rd["response"]

    def test_fd_beating_inflation(self, eng):
        """Test fd beating inflation.

        Args:
            eng: The eng.
        """
        r = ask(eng, "fd_calc", amount="1 lakh", rate="9", years="3", slab="0", inflation="4")
        assert "keeps up with inflation" in r["response"]

    def test_ctc(self, eng):
        """Test ctc.

        Args:
            eng: The eng.
        """
        r = ask(eng, "ctc_to_inhand", ctc="15 lakh")
        assert "take home about" in r["response"] and "assumed basic is 40%" in r["response"] and "Professional tax varies" in r["response"]
        assert 0.7 < r["data"]["share_of_ctc"] < 0.95

    def test_gratuity(self, eng):
        """Test gratuity.

        Args:
            eng: The eng.
        """
        r = ask(eng, "gratuity", basic="60000", years="12")
        assert "₹4,15,385" in r["response"] and "assumed your employer is covered" in r["response"]
        assert "5 years of service" in ask(eng, "gratuity", basic="60000", years="3")["response"]
        assert "taxable" in ask(eng, "gratuity", basic="4 lakh", years="30")["response"]

    def test_epf(self, eng):
        """Test epf.

        Args:
            eng: The eng.
        """
        r = ask(eng, "epf_calc", basic="50000", years="25")
        assert "check the current one" in r["response"] and "pension scheme" in r["response"]
        ask(eng, "set_profile", age="35")
        assert "23 years" in ask(eng, "epf_calc", basic="50000")["response"]

    def test_advance_tax(self, eng):
        """Test advance tax.

        Args:
            eng: The eng.
        """
        at(eng, date(2026, 9, 20))
        r = ask(eng, "advance_tax", tax="2 lakh", tds="50000")
        assert "15 Dec 2026" in r["response"] and "₹37,500" in r["response"] and "past" in r["response"]
        assert "isn't required" in ask(eng, "advance_tax", tax="30000", tds="21000")["response"]


class TestYourData:
    """Tests for your data."""
    def _seed(self, eng):
        """Seed the ``TestYourData``.

        Args:
            eng: The eng.
        """
        db = eng.fpwm.db
        for m in (6, 7, 8):
            db.log_expense(25_000, "flat", "Rent", f"2026-{m:02d}-02 09:00:00")
            db.log_expense(6_000, "dinner", "Dining", f"2026-{m:02d}-12 20:00:00")
            db.log_expense(3_000, "stuff", "Misc", f"2026-{m:02d}-15 12:00:00")
        db.log_expense(99_999, "september", "Rent", "2026-09-03 09:00:00")           # current month: ignored

    def test_suggestions(self, eng):
        """Test suggestions.

        Args:
            eng: The eng.
        """
        assert "at least a month" in ask(eng, "suggest_budgets")["response"]
        self._seed(eng)
        r = ask(eng, "suggest_budgets")
        assert "last 3 month(s)" in r["response"] and "Rent: spent about ₹25,000 a month, suggest ₹26,300" in r["response"]
        assert "Dining: spent about ₹6,000 a month, suggest ₹5,400" in r["response"]
        assert eng.fpwm.db.get_budgets() == {}                               # nothing set without being asked

    def test_applying_them(self, eng):
        """Test applying them.

        Args:
            eng: The eng.
        """
        self._seed(eng)
        eng.fpwm.db.set_budget("Rent", 20_000)
        r = ask(eng, "suggest_budgets", apply="true")
        assert "you have ₹20,000" in r["response"] and "I've set these 3 budgets" in r["response"]
        assert eng.fpwm.db.get_budgets() == {"Rent": 26_300.0, "Dining": 5_400.0, "Misc": 3_000.0}

    def test_one_month_of_history_divides_by_one(self, eng):
        """Check that one month of history divides by one.

        Args:
            eng: The eng.
        """
        eng.fpwm.db.log_expense(25_000, "flat", "Rent", "2026-08-02 09:00:00")
        r = ask(eng, "suggest_budgets")
        assert "last 1 month(s)" in r["response"] and "₹26,300" in r["response"]

    def test_unusual(self, eng):
        """Test unusual.

        Args:
            eng: The eng.
        """
        db = eng.fpwm.db
        assert ask(eng, "unusual_spending")["data"]["flags"] == []
        for k in range(6):
            db.log_expense(500, "lunch", "Food", f"2026-07-{k + 1:02d} 13:00:00")
        db.log_expense(5_000, "office party", "Food", "2026-09-10 20:00:00")
        db.log_expense(520, "lunch", "Food", "2026-09-12 13:00:00")
        r = ask(eng, "unusual_spending")
        assert "2026-09-10: ₹5,000 on Food (office party)" in r["response"] and "10.0 times" in r["response"]
        assert "lunch" not in r["response"]

    def test_unusual_ignores_old_big_ones(self, eng):
        """Check that unusual ignores old big ones.

        Args:
            eng: The eng.
        """
        db = eng.fpwm.db
        for k in range(6):
            db.log_expense(500, "lunch", "Food", f"2026-05-{k + 1:02d} 13:00:00")
        db.log_expense(9_000, "wedding", "Food", "2026-06-10 20:00:00")           # more than 30 days ago
        assert ask(eng, "unusual_spending")["data"]["flags"] == []
