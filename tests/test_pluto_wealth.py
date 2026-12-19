# tests/test_pluto_wealth.py
"""
Wealth tools (modules/pluto/wealth.py): growth, drawdown, debt, tax, schemes, property,
risk profile, 50/30/20, saved goals and loans, valuation ratios and the review scorecard.

Pure-function tests use hand-checkable cases (zero-rate loans, identities, known tax sums).
Manager tests run on a real temporary SQLite database with a fixed clock.
No network, no models, no Postgres/Redis/Qdrant.
"""
from __future__ import annotations

import math
import os
import sys
from datetime import date, timedelta

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from modules.pluto import wealth as w
from modules.pluto import fpwm
from test_pluto_planning import make_engine, TODAY


# ------------------------------------------------------------ growth

class TestGrowth:
    """Tests for growth."""
    def test_cagr(self):
        """Test cagr."""
        r = w.cagr(200_000, 500_000, 6)
        assert r["cagr_pct"] == pytest.approx(16.499, abs=1e-3) and r["total_return_pct"] == pytest.approx(150)

    def test_cagr_of_a_total_loss_is_minus_100(self):
        """Check that cagr of a total loss is minus 100."""
        assert w.cagr(100, 0, 3)["cagr_pct"] == pytest.approx(-100)

    def test_cagr_undoes_compounding(self):
        """Check that cagr undoes compounding."""
        r = w.cagr(100_000, 100_000 * 1.09 ** 7, 7)
        assert r["cagr_pct"] == pytest.approx(9, abs=1e-9)

    @pytest.mark.parametrize("args", [(0, 5, 3), (-1, 5, 3), (5, -1, 3), (5, 5, 0), (5, 5, 99), (float("nan"), 5, 3)])
    def test_cagr_rejects_bad_input(self, args):
        """Check that cagr rejects bad input.

        Args:
            args: Parsed command-line arguments.
        """
        with pytest.raises(ValueError):
            w.cagr(*args)

    def test_doubling_time(self):
        """Test doubling time."""
        d = w.doubling_time(12)
        assert d["rule_of_72"] == 6 and d["exact"] == pytest.approx(6.116, abs=1e-3)
        with pytest.raises(ValueError):
            w.doubling_time(0)

    def test_step_up_of_zero_equals_flat(self):
        """Check that step up of zero equals flat."""
        r = w.step_up_sip(10_000, 10, 12, 0)
        assert r["final"] == pytest.approx(r["flat_final"]) and abs(r["extra_vs_flat"]) < 1e-6

    def test_step_up_beats_flat_and_invests_more(self):
        """Check that step up beats flat and invests more."""
        r = w.step_up_sip(10_000, 10, 12, 10)
        assert r["final"] > r["flat_final"] and r["invested"] > r["flat_invested"]
        # last year's SIP is 10,000 * 1.1^9
        assert r["last_monthly"] == pytest.approx(10_000 * 1.1 ** 9)
        # invested is 12 * sum of the yearly SIPs
        assert r["invested"] == pytest.approx(12 * 10_000 * sum(1.1 ** k for k in range(10)))

    def test_step_up_zero_return_is_just_the_sum(self):
        """Check that step up zero return is just the sum."""
        r = w.step_up_sip(1_000, 2, 0, 10)
        assert r["final"] == pytest.approx(12 * 1_000 + 12 * 1_100)

    def test_lump_sum_vs_sip(self):
        """Check that lump sum vs sip."""
        assert w.sip_vs_lumpsum(600_000, 5, 12)["lump_better"]
        z = w.sip_vs_lumpsum(600_000, 5, 0)
        assert z["lump_final"] == pytest.approx(z["sip_final"]) == pytest.approx(600_000)


# ------------------------------------------------------------ drawdown

class TestSwp:
    """Tests for swp."""
    def test_zero_return_runs_out_exactly(self):
        """Check that zero return runs out exactly."""
        assert w.swp(1_200_000, 10_000, 0, 10)["lasts"]                     # 120 withdrawals, nothing left
        assert w.swp(1_200_000, 10_000, 0, 10)["balance"] == pytest.approx(0, abs=1e-6)
        assert w.swp(1_200_000, 10_000, 0, 11)["ends_at_month"] == 121

    def test_interest_only_withdrawal_never_depletes(self):
        """Monthly rate on 1 crore at 12%/12 is 1,00,000; withdraw less than that."""
        r = w.swp(10_000_000, 90_000, 12, 40)
        assert r["lasts"] and r["balance"] > 10_000_000

    def test_big_withdrawals_deplete(self):
        """Test big withdrawals deplete."""
        r = w.swp(10_000_000, 100_000, 8, 25)
        assert not r["lasts"] and 100 < r["ends_at_month"] < 300

    def test_step_up_shortens_the_life(self):
        """Check that step up shortens the life."""
        a, b = w.swp(10_000_000, 80_000, 8, 40), w.swp(10_000_000, 80_000, 8, 40, 6)
        assert (a["ends_at_month"] or 10 ** 9) > (b["ends_at_month"] or 10 ** 9)

    def test_rejects_silly_input(self):
        """Check that it rejects silly input."""
        with pytest.raises(ValueError):
            w.swp(0, 1, 8, 5)
        with pytest.raises(ValueError):
            w.swp(1e6, 1e4, 8, 500)


# ------------------------------------------------------------ debt

class TestDebt:
    """Tests for debt."""
    def test_amortize_matches_emi_theory(self):
        """Check that amortize matches emi theory."""
        e = fpwm.emi(3_000_000, 8.5, 20)
        a = w.amortize(3_000_000, 8.5, e["emi"])
        assert a["months"] in (240, 241) and a["interest"] == pytest.approx(e["total_interest"], rel=1e-6)

    def test_payment_below_interest_is_flagged(self):
        """Check that payment below interest is flagged."""
        assert w.amortize(1_000_000, 12, 5_000)["never"]

    def test_balance_zero_and_full(self):
        """Test balance zero and full."""
        assert w.loan_balance(1_200_000, 9, 10, 0)["balance"] == pytest.approx(1_200_000)
        assert w.loan_balance(1_200_000, 9, 10, 120)["balance"] == pytest.approx(0, abs=1e-4)

    def test_balance_agrees_with_the_simulation(self):
        """Check that balance agrees with the simulation."""
        lb = w.loan_balance(3_000_000, 8.5, 20, 60)
        sim = w.amortize(3_000_000, 8.5, lb["emi"], max_months=60)
        assert lb["balance"] == pytest.approx(sim["left"], rel=1e-9)
        assert lb["principal_paid"] + lb["balance"] == pytest.approx(3_000_000)
        assert lb["interest_paid"] > lb["principal_paid"] * 2          # early EMIs are mostly interest

    def test_zero_rate_balance(self):
        """Test zero rate balance."""
        assert w.loan_balance(120_000, 0, 1, 6)["balance"] == pytest.approx(60_000)

    def test_balance_months_must_be_within_tenure(self):
        """Check that balance months must be within tenure."""
        with pytest.raises(ValueError):
            w.loan_balance(1e6, 9, 10, 121)

    def test_prepayment_saves_months_and_interest(self):
        """Check that prepayment saves months and interest."""
        r = w.prepayment(3_000_000, 8.5, 20, extra_monthly=5_000)
        assert r["months_saved"] > 60 and r["interest_saved"] > 800_000 and r["new_months"] < r["base_months"]

    def test_lump_sum_early_saves_more_than_late(self):
        """Check that lump sum early saves more than late."""
        early = w.prepayment(3_000_000, 8.5, 20, lump=300_000, lump_after=1)
        late = w.prepayment(3_000_000, 8.5, 20, lump=300_000, lump_after=120)
        assert early["interest_saved"] > late["interest_saved"] > 0

    @pytest.mark.parametrize("kw", [{}, {"extra_monthly": -1}, {"lump": 4_000_000}])
    def test_prepayment_rejects_nonsense(self, kw):
        """Check that prepayment rejects nonsense.

        Args:
            kw: The kw.
        """
        with pytest.raises(ValueError):
            w.prepayment(3_000_000, 8.5, 20, **kw)

    DEBTS = [{"name": "Card", "balance": 500_000, "annual_rate": 18, "emi": 15_000},
             {"name": "Car", "balance": 200_000, "annual_rate": 9, "emi": 8_000}]

    def test_avalanche_never_costs_more_interest_than_snowball(self):
        """Check that avalanche never costs more interest than snowball."""
        for extra in (0, 5_000, 20_000):
            a, s = w.debt_payoff(self.DEBTS, extra, "avalanche"), w.debt_payoff(self.DEBTS, extra, "snowball")
            assert a["paid_off"] and s["paid_off"] and a["interest"] <= s["interest"] + 1e-6

    def test_extra_money_shortens_payoff(self):
        """Test extra money shortens payoff."""
        assert w.debt_payoff(self.DEBTS, 10_000, "avalanche")["months"] < w.debt_payoff(self.DEBTS, 0, "avalanche")["months"]

    def test_single_loan_matches_amortize(self):
        """Check that single loan matches amortize."""
        one = [{"name": "A", "balance": 1_000_000, "annual_rate": 10, "emi": 20_000}]
        a = w.amortize(1_000_000, 10, 20_000)
        p = w.debt_payoff(one, 0, "avalanche")
        assert p["months"] == a["months"] and p["interest"] == pytest.approx(a["interest"], rel=1e-9)

    def test_unpayable_loan_is_reported(self):
        """Check that unpayable loan is reported."""
        bad = [{"name": "A", "balance": 1_000_000, "annual_rate": 24, "emi": 5_000}]
        assert not w.debt_payoff(bad, 0, "snowball")["paid_off"]

    def test_bad_strategy_or_empty(self):
        """Check behaviour with bad strategy or empty."""
        with pytest.raises(ValueError):
            w.debt_payoff(self.DEBTS, 0, "yolo")
        with pytest.raises(ValueError):
            w.debt_payoff([], 0, "avalanche")


# ------------------------------------------------------------ tax

class TestTax:
    """Tests for tax."""
    def test_hra_least_of_three(self):
        """Test hra least of three."""
        r = w.hra_exemption(600_000, 300_000, 240_000, True)
        assert r["exempt"] == 180_000 and r["limiting"] == "rent minus 10% of basic" and r["taxable_hra"] == 120_000

    def test_hra_metro_vs_not(self):
        """Check that hra metro vs not."""
        m, n = w.hra_exemption(600_000, 400_000, 400_000, True), w.hra_exemption(600_000, 400_000, 400_000, False)
        assert m["exempt"] == 300_000 and n["exempt"] == 240_000

    def test_hra_with_low_rent_is_zero(self):
        """Check that hra with low rent is zero."""
        assert w.hra_exemption(600_000, 300_000, 40_000, True)["exempt"] == 0

    def test_capital_gains_long_term_over_exemption(self):
        """Check that capital gains long term over exemption."""
        r = w.capital_gains_tax(0, 200_000)
        assert r["ltcg_taxable"] == 75_000 and r["total"] == pytest.approx(75_000 * 0.125 * 1.04)

    def test_capital_gains_short_and_long(self):
        """Check that capital gains short and long."""
        assert w.capital_gains_tax(80_000, 200_000)["total"] == pytest.approx((80_000 * 0.2 + 75_000 * 0.125) * 1.04)

    def test_long_term_under_the_exemption_is_free(self):
        """Check that long term under the exemption is free."""
        r = w.capital_gains_tax(0, 125_000)
        assert r["total"] == 0 and r["exemption_unused"] == 0
        assert w.capital_gains_tax(0, 50_000)["exemption_unused"] == 75_000

    def test_short_term_loss_offsets_long_term_gain(self):
        """Check that short term loss offsets long term gain."""
        assert w.capital_gains_tax(-50_000, 175_000)["total"] == 0

    def test_long_term_loss_cannot_offset_short_term_gain(self):
        """Check that long term loss cannot offset short term gain."""
        r = w.capital_gains_tax(100_000, -40_000)
        assert r["total"] == pytest.approx(100_000 * 0.2 * 1.04) and r["loss_carried_forward"] == 40_000

    def test_headroom(self):
        """Test headroom."""
        r = w.tax_saving_headroom(100_000, 0, 30)
        assert r["room_80c"] == 50_000 and r["room_nps"] == 50_000
        assert r["tax_saved_if_filled"] == pytest.approx(100_000 * 0.30 * 1.04)

    def test_headroom_over_the_limit(self):
        """Check that headroom over the limit."""
        r = w.tax_saving_headroom(200_000, 0, 20)
        assert r["room_80c"] == 0 and r["over_80c"] == 50_000

    def test_headroom_rejects_a_silly_slab(self):
        """Check that headroom rejects a silly slab."""
        with pytest.raises(ValueError):
            w.tax_saving_headroom(0, 0, 90)


# ------------------------------------------------------------ schemes

class TestSchemes:
    """Tests for schemes."""
    def test_ppf_matches_the_annuity_due_formula(self):
        """Check that ppf matches the annuity due formula."""
        r = w.ppf(150_000, 15, 7.1)
        expect = 150_000 * ((1.071 ** 15 - 1) / 0.071) * 1.071
        assert r["maturity"] == pytest.approx(expect) and r["invested"] == 2_250_000

    def test_ppf_caps_deposits(self):
        """Test ppf caps deposits."""
        r = w.ppf(300_000)
        assert r["capped"] and r["deposit_used"] == 150_000 and r["maturity"] == w.ppf(150_000)["maturity"]

    def test_ppf_zero_rate(self):
        """Test ppf zero rate."""
        assert w.ppf(100_000, 10, 0)["maturity"] == 1_000_000

    def test_nps_split(self):
        """Check that nps split."""
        r = w.nps(5_000, 25, 10, 40, 6)
        assert r["corpus"] == pytest.approx(fpwm.fv(0.10 / 12, 300, 5_000))
        assert r["lump_sum"] + r["annuity_corpus"] == pytest.approx(r["corpus"])
        assert r["monthly_pension"] == pytest.approx(r["annuity_corpus"] * 0.06 / 12)

    def test_nps_rejects_bad_share(self):
        """Check that nps rejects bad share."""
        with pytest.raises(ValueError):
            w.nps(5_000, 25, annuity_pct=120)


# ------------------------------------------------------------ property

class TestProperty:
    """Tests for property."""
    def test_buying_wins_when_the_house_rockets(self):
        """Check that buying wins when the house rockets."""
        assert w.rent_vs_buy(10_000_000, 35_000, 15, appreciation_pct=15)["buy_wins"]

    def test_renting_wins_when_prices_do_not_move_and_rent_is_low(self):
        """Check that renting wins when prices do not move and rent is low."""
        r = w.rent_vs_buy(10_000_000, 25_000, 15, appreciation_pct=0)
        assert not r["buy_wins"] and r["difference"] < 0

    def test_loan_is_gone_after_the_tenure(self):
        """Check that loan is gone after the tenure."""
        assert w.rent_vs_buy(10_000_000, 35_000, 25, loan_years=20)["loan_left"] == 0

    def test_all_cash_purchase_has_no_loan(self):
        """Check that all cash purchase has no loan."""
        r = w.rent_vs_buy(5_000_000, 20_000, 10, down_pct=100)
        assert r["emi"] == 0 and r["loan_left"] == 0

    def test_buying_costs_hurt_the_buyer(self):
        """Check that buying costs hurt the buyer."""
        a, b = w.rent_vs_buy(10_000_000, 35_000, 15), w.rent_vs_buy(10_000_000, 35_000, 15, buying_costs_pct=7)
        assert b["difference"] < a["difference"]

    def test_rent_vs_buy_rejects_bad_input(self):
        """Check that rent vs buy rejects bad input."""
        with pytest.raises(ValueError):
            w.rent_vs_buy(0, 100, 5)
        with pytest.raises(ValueError):
            w.rent_vs_buy(1e7, 100, 5, down_pct=150)
        with pytest.raises(ValueError):
            w.rent_vs_buy(1e7, 100, 5, upkeep_pct=50)

    def test_property_cost(self):
        """Test property cost."""
        r = w.property_cost(8_000_000, 6, 1, 1, 50_000, 30_000)
        assert r["total"] == 8_000_000 + 8_000_000 * 0.08 + 50_000
        assert r["gross_yield_pct"] == pytest.approx(4.5) and r["yield_on_total_pct"] < r["gross_yield_pct"]

    def test_property_cost_without_extras(self):
        """Check that property cost without extras."""
        r = w.property_cost(1_000_000)
        assert r["total"] == 1_000_000 and r["gross_yield_pct"] is None


# ------------------------------------------------------------ profile and budget rule

class TestRiskProfile:
    """Tests for risk profile."""
    def test_young_stable_calm_is_aggressive(self):
        """Check that young stable calm is aggressive."""
        r = w.risk_profile(28, 15, 0, True, 90)
        assert r["label"] == "aggressive" and r["limited_by"] in ("capacity", "tolerance", "both")

    def test_capacity_can_cap_a_bold_person(self):
        """Check that capacity can cap a bold person."""
        r = w.risk_profile(58, 3, 3, False, 90)
        assert r["label"] == "conservative" and r["limited_by"] == "capacity" and r["score"] == r["capacity"]

    def test_tolerance_can_cap_a_rich_person(self):
        """Check that tolerance can cap a rich person."""
        r = w.risk_profile(28, 15, 0, True, 10)
        assert r["label"] == "conservative" and r["limited_by"] == "tolerance"

    def test_allocations_add_to_100_and_move_with_risk(self):
        """Check that allocations add to 100 and move with risk."""
        for label, a in w._ALLOCATIONS.items():
            assert sum(a.values()) == 100
        assert w._ALLOCATIONS["aggressive"]["equity"] > w._ALLOCATIONS["moderate"]["equity"] > w._ALLOCATIONS["conservative"]["equity"]

    @pytest.mark.parametrize("text,score", [("hold", 65), ("I would sell everything", 10), ("buy more", 90),
                                            ("reduce a bit", 35), ("panic", 10), ("no idea", None)])
    def test_reactions(self, text, score):
        """Test reactions.

        Args:
            text: The text to work on.
            score: The score.
        """
        assert w.parse_reaction(text) == score

    @pytest.mark.parametrize("text,val", [("salaried", True), ("variable", False), ("freelance", False),
                                          ("government job", True), ("", None)])
    def test_stability(self, text, val):
        """Test stability.

        Args:
            text: The text to work on.
            val: The val.
        """
        assert w.parse_stability(text) is val

    def test_out_of_range(self):
        """Test out of range."""
        with pytest.raises(ValueError):
            w.risk_profile(5, 10, 0, True, 50)


class TestBudgetRule:
    """Tests for budget rule."""
    ROWS = [{"amount": 25_000, "category": "Rent", "description": "flat"},
            {"amount": 5_000, "category": "Food", "description": "Zomato dinner"},
            {"amount": 3_000, "category": "Misc", "description": "stuff"},
            {"amount": 2_000, "category": "Health", "description": "doctor"}]

    def test_classification(self):
        """Test classification."""
        assert w.classify_spend("Rent") == "needs" and w.classify_spend("Food", "Zomato") == "wants"
        assert w.classify_spend("Misc") == "unsorted" and w.classify_spend("EMI", "car") == "needs"

    def test_shares(self):
        """Test shares."""
        r = w.budget_rule(80_000, self.ROWS)
        assert r["amounts"]["needs"] == 27_000 and r["amounts"]["wants"] == 5_000 and r["amounts"]["unsorted"] == 3_000
        assert r["share"]["savings"] == pytest.approx(45_000 / 80_000)
        assert r["unsorted_top"][0][0] == "Misc" and not r["overspent"]

    def test_overspend_and_ignored_rows(self):
        """Test overspend and ignored rows."""
        r = w.budget_rule(10_000, [{"amount": 20_000, "category": "Rent"}, {"amount": -5, "category": "x"}, {"amount": 0}])
        assert r["overspent"] and r["share"]["savings"] < 0

    def test_needs_an_income(self):
        """Check that it needs an income."""
        with pytest.raises(ValueError):
            w.budget_rule(0, [])


# ------------------------------------------------------------ valuation, review

class TestValuation:
    """Tests for valuation."""
    def test_ratios(self):
        """Test ratios."""
        r = w.valuation_ratios(500, eps=25, book_value=200, dividend=5, net_income=1_000, equity=5_000, earnings_growth_pct=10)
        assert r["pe"] == 20 and r["earnings_yield_pct"] == 5 and r["pb"] == 2.5 and r["roe_pct"] == 20
        assert r["dividend_yield_pct"] == 1 and r["payout_pct"] == 20 and r["peg"] == 2

    def test_loss_making_has_no_pe(self):
        """Check that loss making has no pe."""
        r = w.valuation_ratios(100, eps=-5)
        assert r["pe"] is None

    def test_negative_equity_has_no_roe(self):
        """Check that negative equity has no roe."""
        assert w.valuation_ratios(100, net_income=50, equity=-10)["roe_pct"] is None

    def test_price_must_be_positive(self):
        """Check that price must be positive."""
        with pytest.raises(ValueError):
            w.valuation_ratios(0, eps=1)


class TestReview:
    """Tests for review."""
    def test_worst_problems_come_first(self):
        """Check that worst problems come first."""
        f = w.review_findings({"income": 100_000, "avg_spend": 90_000, "savings": 100_000, "emi": 50_000, "life_cover": 500_000})
        bad = [x["area"] for x in f if x["ok"] is False]
        assert bad[:3] == ["emergency fund", "debt", "insurance"]
        assert [x["priority"] for x in f] == sorted(x["priority"] for x in f)

    def test_healthy_picture_has_nothing_to_fix(self):
        """Check that healthy picture has nothing to fix."""
        f = w.review_findings({"income": 200_000, "avg_spend": 80_000, "savings": 800_000, "emi": 20_000,
                               "life_cover": 30_000_000, "invested": 500_000})
        assert not [x for x in f if x["ok"] is False]

    def test_unknowns_are_reported_as_unknown(self):
        """Check that unknowns are reported as unknown."""
        f = w.review_findings({"income": 100_000, "avg_spend": 50_000})
        assert {x["area"] for x in f if x["ok"] is None} >= {"emergency fund", "insurance"}

    def test_goals_that_do_not_fit_are_flagged(self):
        """Check that goals that do not fit are flagged."""
        f = w.review_findings({"income": 100_000, "avg_spend": 80_000, "goal_sip": 50_000})
        assert any(x["area"] == "goals" and x["ok"] is False for x in f)

    def test_goal_requirement_inflates_over_the_whole_span(self):
        """Check that goal requirement inflates over the whole span."""
        g = {"target_today": 1_000_000, "due_date": "2031-01-01", "inflation": 6, "return_pct": 9, "saved": 0,
             "created_at": "2027-01-01"}
        q = w.goal_requirement(g, date(2029, 1, 1))
        assert q["future_cost"] == pytest.approx(1_000_000 * 1.06 ** (4 * 365 / 365.25 + 0.0), rel=2e-3)
        assert q["left_years"] == pytest.approx(2, abs=0.01) and q["sip"] > 0
        assert fpwm.fv(0.09 / 12, round(q["left_years"] * 12), q["sip"]) == pytest.approx(q["future_cost"], rel=1e-6)

    def test_met_goal_needs_no_sip(self):
        """Check that met goal needs no sip."""
        g = {"target_today": 100_000, "due_date": "2031-01-01", "inflation": 6, "return_pct": 9, "saved": 10_000_000,
             "created_at": "2027-01-01"}
        assert w.goal_requirement(g, date(2028, 1, 1))["sip"] == 0 and w.goal_requirement(g, date(2028, 1, 1))["progress"] == 1.0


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


ALL = sorted(w_ for w_ in __import__("modules.pluto.engine", fromlist=["PlutoEngine"]).PlutoEngine._WEALTH_INTENTS)


class TestRouting:
    """Tests for routing."""
    def test_every_intent_has_a_method_and_is_routed(self, eng):
        """Check that every intent has a method and is routed.

        Args:
            eng: The eng.
        """
        assert len(ALL) == 31
        for i in ALL:
            assert eng.can_handle(i) and callable(getattr(eng.wealth, i))

    def test_every_intent_is_registered_with_hecate_and_listed_in_the_prompt(self):
        """Check that every intent is registered with hecate and listed in the prompt."""
        from modules.hecate.intent_registry import INTENT_MODULE_MAP, canonical_intent
        prompt = open(os.path.join(os.path.dirname(__file__), "..", "config", "nlu_prompt.txt"), encoding="utf-8").read()
        for i in ALL:
            name = canonical_intent(f"pluto_{i}")      # renamed ones (add_goal -> add_target) follow the renames map
            assert INTENT_MODULE_MAP[name] in ("pluto", "ares") and name in prompt

    def test_aliases_route(self, eng):
        """Check that aliases route.

        Args:
            eng: The eng.
        """
        for alias in ("swp", "ltcg", "ppf", "nps", "rent_or_buy", "my_loans", "financial_checkup", "section_80c"):
            assert eng.can_handle(alias)

    @pytest.mark.parametrize("intent", ALL)
    def test_no_entities_never_crashes(self, eng, intent):
        """Check behaviour with no entities never crashes.

        Args:
            eng: The eng.
            intent: Intent name.
        """
        r = ask(eng, intent)
        assert isinstance(r["response"], str) and r["response"]

    @pytest.mark.parametrize("bad", ["abc", "-5", "0", "nan", "inf", "1e999", "99999999999999999999999", "", "₹", "lakh"])
    @pytest.mark.parametrize("intent", ALL)
    def test_hostile_values_never_crash(self, eng, intent, bad):
        """Check that hostile values never crash.

        Args:
            eng: The eng.
            intent: Intent name.
            bad: The bad.
        """
        keys = ["amount", "rate", "years", "months", "price", "rent", "corpus", "withdrawal", "basic", "hra", "start", "end",
                "short_term", "long_term", "age", "horizon", "dependents", "extra", "lump", "after_months", "step", "eps",
                "emi", "balance", "name", "metro", "reaction", "income_type", "deposit", "annuity", "down", "stamp",
                "flows", "value", "kind", "gain", "held_months", "shares", "exercise_price", "fmv", "sale_price", "slab",
                "listed", "cost", "sale", "bought", "bought_year"]
        r = ask(eng, intent, **{k: bad for k in keys})
        assert isinstance(r["response"], str) and r["response"]


class TestGrowthReplies:
    """Tests for growth replies."""
    def test_cagr(self, eng):
        """Test cagr.

        Args:
            eng: The eng.
        """
        r = ask(eng, "cagr", start="2 lakh", end="5 lakh", years="6")
        assert "16.50%" in r["response"] and "doubles" in r["response"]

    def test_doubling(self, eng):
        """Test doubling.

        Args:
            eng: The eng.
        """
        r = ask(eng, "doubling_time", rate="12", inflation="6")
        assert "6.1 years" in r["response"] and "prices double" in r["response"]

    def test_step_up_defaults_are_declared(self, eng):
        """Check that step up defaults are declared.

        Args:
            eng: The eng.
        """
        r = ask(eng, "step_up_sip", amount="10000", years="10")
        assert "assumed a 10% yearly step-up" in r["response"] and "assumed a 12% return" in r["response"]

    def test_sip_vs_lumpsum(self, eng):
        """Test sip vs lumpsum.

        Args:
            eng: The eng.
        """
        assert "Lump sum is ahead" in ask(eng, "sip_vs_lumpsum", amount="6 lakh", years="5")["response"]

    def test_swp(self, eng):
        """Test swp.

        Args:
            eng: The eng.
        """
        assert "lasts" in ask(eng, "swp_plan", corpus="1 crore", withdrawal="60000", years="25", rate="8")["response"]
        r = ask(eng, "swp_plan", corpus="50 lakh", withdrawal="1 lakh", years="30", rate="8")
        assert "runs out after" in r["response"]


class TestLoans:
    """Tests for loans."""
    def test_add_list_remove(self, eng):
        """Check that add list remove.

        Args:
            eng: The eng.
        """
        r = ask(eng, "add_loan", name="Home", amount="25 lakh", rate="8.5", emi="26000")
        assert "Saved Home" in r["response"] and eng.fpwm.db.total_loan_emi() == 26_000
        ask(eng, "add_loan", name="Car", amount="4 lakh", rate="9", years="4")
        lst = ask(eng, "list_loans")
        assert "2 loan(s)" in lst["response"] and "Home" in lst["response"] and "Car" in lst["response"]
        assert "Removed Car" in ask(eng, "remove_loan", name="car")["response"]      # case-insensitive
        assert "don't have a loan" in ask(eng, "remove_loan", name="Car")["response"]

    def test_readding_updates_instead_of_duplicating(self, eng):
        """Check that readding updates instead of duplicating.

        Args:
            eng: The eng.
        """
        ask(eng, "add_loan", name="Home", amount="25 lakh", rate="8.5", emi="26000")
        ask(eng, "add_loan", name="HOME", amount="24 lakh", rate="8.5", emi="26000")
        loans = eng.fpwm.db.get_loans()
        assert len(loans) == 1 and loans[0]["balance"] == 2_400_000

    def test_emi_that_does_not_cover_interest_is_refused(self, eng):
        """Check that emi that does not cover interest is refused.

        Args:
            eng: The eng.
        """
        r = ask(eng, "add_loan", name="Bad", amount="10 lakh", rate="12", emi="5000")
        assert "never end" in r["response"] and eng.fpwm.db.get_loans() == []

    def test_bad_names_are_refused(self, eng):
        """Check behaviour with bad names are refused.

        Args:
            eng: The eng.
        """
        assert eng.fpwm.db.get_loans() == []
        r = ask(eng, "add_loan", name="x" * 200, amount="1 lakh", rate="9", emi="5000")
        assert r["confidence"] < 0.6 and eng.fpwm.db.get_loans() == []

    def test_loan_limit(self, eng):
        """Check that loan limit.

        Args:
            eng: The eng.
        """
        for k in range(w.MAX_LOANS):
            ask(eng, "add_loan", name=f"L{k}", amount="1 lakh", rate="9", emi="5000")
        assert "limit" in ask(eng, "add_loan", name="One more", amount="1 lakh", rate="9", emi="5000")["response"]
        assert len(eng.fpwm.db.get_loans()) == w.MAX_LOANS

    def test_loans_feed_the_emi_guideline(self, eng):
        """Check that loans feed the emi guideline.

        Args:
            eng: The eng.
        """
        ask(eng, "set_income", amount="100000")
        ask(eng, "add_loan", name="Home", amount="25 lakh", rate="8.5", emi="20000")
        r = ask(eng, "emi_calculator", amount="30 lakh", rate="8.5", years="20")
        assert "above the 35% guideline" in r["response"]            # 26,035 + 20,000 = 46%
        ask(eng, "set_profile", monthly_emi="0")                     # a stated figure wins over saved loans
        assert "inside the 35% guideline" in ask(eng, "emi_calculator", amount="30 lakh", rate="8.5", years="20")["response"]

    def test_loans_feed_the_health_score(self, eng):
        """Check that loans feed the health score.

        Args:
            eng: The eng.
        """
        db = eng.fpwm.db
        db.set_setting("monthly_income", "100000")
        for m in (6, 7, 8):
            db.log_expense(40_000, "spend", "Food", f"2026-{m:02d}-05 09:00:00")
        for wk in range(10):
            d = date.fromordinal(TODAY.toordinal() - 7 * wk - 1).isoformat()
            db.log_expense(2_000, "weekly", "Food", f"{d} 10:00:00")
        db.log_investment("INFY", "stock", 10, 1500)
        db.log_investment("HDFC", "stock", 10, 1500)
        before = ask(eng, "financial_health")
        assert "debt burden" not in before["response"]
        ask(eng, "add_loan", name="Home", amount="25 lakh", rate="8.5", emi="45000")
        after = ask(eng, "financial_health")
        assert "debt burden" in after["response"] and after["data"]["score"] < before["data"]["score"]

    def test_loan_balance_and_prepayment_replies(self, eng):
        """Check that loan balance and prepayment replies.

        Args:
            eng: The eng.
        """
        r = ask(eng, "loan_balance", amount="30 lakh", rate="8.5", years="20", after_years="5")
        assert "₹26,43,815" in r["response"] and "180 months to go" in r["response"]
        p = ask(eng, "loan_prepayment", amount="30 lakh", rate="8.5", years="20", extra="5000")
        assert "early" in p["response"] and "prepayment charges" in p["response"]

    def test_debt_payoff(self, eng):
        """Test debt payoff.

        Args:
            eng: The eng.
        """
        assert "Save your loans first" in ask(eng, "debt_payoff")["response"]
        ask(eng, "add_loan", name="Card", amount="5 lakh", rate="18", emi="15000")
        ask(eng, "add_loan", name="Car", amount="2 lakh", rate="9", emi="8000")
        r = ask(eng, "debt_payoff", extra="5000")
        assert "avalanche" in r["response"] and "snowball" in r["response"] and "Avalanche saves" in r["response"]


class TestTaxReplies:
    """Tests for tax replies."""
    def test_hra(self, eng):
        """Test hra.

        Args:
            eng: The eng.
        """
        r = ask(eng, "hra_exemption", basic="6 lakh", hra="3 lakh", rent="2.4 lakh", metro="true")
        assert "₹1,80,000" in r["response"] and "old regime" in r["response"]
        assert "assumed a non-metro" in ask(eng, "hra_exemption", basic="6 lakh", hra="3 lakh", rent="2.4 lakh")["response"]

    def test_capital_gains(self, eng):
        """Test capital gains.

        Args:
            eng: The eng.
        """
        r = ask(eng, "capital_gains_tax", short_term="80000", long_term="2 lakh")
        assert "₹26,390" in r["response"]
        loss = ask(eng, "capital_gains_tax", short_term="-50000", long_term="175000")
        assert "₹0" in loss["response"]

    def test_capital_gains_loss_wording(self, eng):
        """Test capital gains loss wording.

        Args:
            eng: The eng.
        """
        r = ask(eng, "capital_gains_tax", long_term="loss 40000")
        assert "carried forward" in r["response"]

    def test_headroom_counts_logged_investments(self, eng):
        """Check that headroom counts logged investments.

        Args:
            eng: The eng.
        """
        eng.fpwm.db.log_investment("Axis ELSS Fund", "mutual_fund", 100, 1000)       # 1 lakh, logged now
        eng.fpwm.db.log_investment("NPS Tier 1", "pension", 1, 20_000)
        r = ask(eng, "tax_saving_headroom", slab="30")
        assert "₹50,000 of the ₹1,50,000 80C limit" in r["response"] and "₹30,000 of the extra ₹50,000" in r["response"]
        assert "I counted" in r["response"] and "old regime" in r["response"].lower()

    def test_headroom_stated_amounts_override_the_log(self, eng):
        """Check that headroom stated amounts override the log.

        Args:
            eng: The eng.
        """
        eng.fpwm.db.log_investment("ELSS", "mutual_fund", 100, 1000)
        r = ask(eng, "tax_saving_headroom", used="1.5 lakh", nps="50000")
        assert "₹0 of the ₹1,50,000" in r["response"]

    def test_ppf_nps(self, eng):
        """Test ppf nps.

        Args:
            eng: The eng.
        """
        assert "check the current one" in ask(eng, "ppf_calc", amount="1.5 lakh")["response"]
        assert "I counted only ₹1,50,000" in ask(eng, "ppf_calc", amount="3 lakh", rate="7.5")["response"]
        assert "annuity" in ask(eng, "nps_calc", amount="5000", years="25")["response"]
        ask(eng, "set_profile", age="35")
        assert "25 years" in ask(eng, "nps_calc", amount="5000")["response"]


class TestPropertyAndProfileReplies:
    """Tests for property and profile replies."""
    def test_rent_vs_buy_states_its_assumptions(self, eng):
        """Check that rent vs buy states its assumptions.

        Args:
            eng: The eng.
        """
        r = ask(eng, "rent_vs_buy", price="1 crore", rent="35000")
        assert "renting and investing" in r["response"] and "I assumed 20% down" in r["response"]

    def test_property_cost_without_percentages_asks(self, eng):
        """Check that property cost without percentages asks.

        Args:
            eng: The eng.
        """
        assert "tell me the percentages" in ask(eng, "property_cost", price="80 lakh")["response"]
        r = ask(eng, "property_cost", price="80 lakh", stamp="6", registration="1", rent="25000")
        assert "₹85,60,000" in r["response"] and "gross yield" in r["response"]

    def test_risk_profile_asks_for_what_is_missing(self, eng):
        """Check that risk profile asks for what is missing.

        Args:
            eng: The eng.
        """
        r = ask(eng, "risk_profile", age="32")
        assert "horizon" not in r["response"] and "years until you need the money" in r["response"] and r["confidence"] < 0.6

    def test_risk_profile_uses_a_stored_age(self, eng):
        """Check that risk profile uses a stored age.

        Args:
            eng: The eng.
        """
        ask(eng, "set_profile", age="32")
        r = ask(eng, "risk_profile", horizon="15", dependents="1", income_type="salaried", reaction="hold")
        assert "moderate investor" in r["response"] or "aggressive investor" in r["response"]
        assert "illustrative mix" in r["response"]

    def test_budget_rule(self, eng):
        """Test budget rule.

        Args:
            eng: The eng.
        """
        db = eng.fpwm.db
        db.set_setting("monthly_income", "80000")
        assert "no expenses logged" in ask(eng, "budget_rule")["response"]
        db.log_expense(25_000, "flat", "Rent", "2026-08-02 09:00:00")
        db.log_expense(5_000, "Zomato dinner", "Food", "2026-08-09 20:00:00")
        db.log_expense(3_000, "stuff", "Misc", "2026-08-11 12:00:00")
        db.log_expense(9_999, "september", "Rent", "2026-09-03 09:00:00")       # not last month: ignored
        r = ask(eng, "budget_rule")
        assert "August" in r["response"] and "needs 31%" in r["response"] and "wants 6%" in r["response"]
        assert "savings 59%" in r["response"] and "Misc" in r["response"]

    def test_budget_rule_needs_income(self, eng):
        """Check that budget rule needs income.

        Args:
            eng: The eng.
        """
        assert ask(eng, "budget_rule")["confidence"] < 0.6

    def test_valuation(self, eng):
        """Test valuation.

        Args:
            eng: The eng.
        """
        r = ask(eng, "valuation_ratios", price="500", eps="25", book_value="200", dividend="5")
        assert "P/E 20.0" in r["response"] and "P/B 2.50" in r["response"] and "not a buy or sell signal" in r["response"]
        assert "loss-making" in ask(eng, "valuation_ratios", price="100", eps="-5")["response"]


class TestGoals:
    """Tests for goals."""
    def test_lifecycle(self, eng):
        """Test lifecycle.

        Args:
            eng: The eng.
        """
        r = ask(eng, "add_goal", name="Car", amount="10 lakh", years="4")
        assert "Saved goal Car" in r["response"] and "a month at 9%" in r["response"]
        g = eng.fpwm.db.get_goals()[0]
        assert g["due_date"] == (TODAY + timedelta(days=round(4 * 365.25))).isoformat() and g["created_at"] == TODAY.isoformat()
        st = ask(eng, "goal_status")
        assert "Car: 0% saved" in st["response"] and st["data"]["monthly_needed"] > 0
        before = st["data"]["monthly_needed"]
        assert "now holds ₹2,00,000" in ask(eng, "goal_contribute", name="car", amount="2 lakh")["response"]
        assert ask(eng, "goal_status")["data"]["monthly_needed"] < before
        assert "Removed goal Car" in ask(eng, "remove_goal", name="CAR")["response"]
        assert "no goals saved" in ask(eng, "goal_status")["response"]

    def test_status_matches_the_requirement_helper(self, eng):
        """Check that status matches the requirement helper.

        Args:
            eng: The eng.
        """
        ask(eng, "add_goal", name="House", amount="25 lakh", years="6", saved="3 lakh")
        row = ask(eng, "goal_status")["data"]["goals"][0]
        q = w.goal_requirement(eng.fpwm.db.get_goals()[0], TODAY)
        assert row["sip"] == pytest.approx(q["sip"]) and row["future_cost"] == pytest.approx(q["future_cost"])
        assert q["future_cost"] == pytest.approx(2_500_000 * 1.06 ** (6 * 365.25 // 1 / 365.25), rel=1e-3)

    def test_an_old_goal_is_not_understated(self, eng):
        """Check that an old goal is not understated.

        Args:
            eng: The eng.
        """
        ask(eng, "add_goal", name="House", amount="25 lakh", years="6")
        fresh = ask(eng, "goal_status")["data"]["goals"][0]["future_cost"]
        eng.wealth._today = lambda: TODAY + timedelta(days=730)       # two years on, same stored target
        later = ask(eng, "goal_status")["data"]["goals"][0]["future_cost"]
        assert later == pytest.approx(fresh)                          # the due-date cost doesn't shrink as time passes

    def test_unknown_goal_and_bad_amounts(self, eng):
        """Check behaviour with unknown goal and bad amounts.

        Args:
            eng: The eng.
        """
        assert "don't have a goal" in ask(eng, "goal_contribute", name="Nope", amount="100")["response"]
        assert "don't have a goal" in ask(eng, "remove_goal", name="Nope")["response"]
        assert ask(eng, "add_goal", name="X", amount="1 lakh")["confidence"] < 0.6

    def test_goal_past_its_date(self, eng):
        """Test goal past its date.

        Args:
            eng: The eng.
        """
        ask(eng, "add_goal", name="Trip", amount="1 lakh", years="1")
        eng.wealth._today = lambda: TODAY + timedelta(days=800)
        assert "past its date" in ask(eng, "goal_status")["response"]

    def test_goals_too_big_for_income_are_called_out(self, eng):
        """Check that goals too big for income are called out.

        Args:
            eng: The eng.
        """
        db = eng.fpwm.db
        db.set_setting("monthly_income", "50000")
        for m in (6, 7, 8):
            db.log_expense(40_000, "spend", "Food", f"2026-{m:02d}-05 09:00:00")
        ask(eng, "add_goal", name="House", amount="1 crore", years="5")
        assert "more than your spare income" in ask(eng, "goal_status")["response"]

    def test_goal_limit(self, eng):
        """Check that goal limit.

        Args:
            eng: The eng.
        """
        for k in range(w.MAX_GOALS):
            ask(eng, "add_goal", name=f"G{k}", amount="1 lakh", years="3")
        assert "limit" in ask(eng, "add_goal", name="More", amount="1 lakh", years="3")["response"]


class TestReviewReply:
    """Tests for review reply."""
    def test_asks_for_basics_when_empty(self, eng):
        """Check that it asks for basics when empty.

        Args:
            eng: The eng.
        """
        r = ask(eng, "financial_review")
        assert "don't know enough" in r["response"] and r["confidence"] < 0.6

    def test_prioritises_what_to_fix(self, eng):
        """Test prioritises what to fix.

        Args:
            eng: The eng.
        """
        db = eng.fpwm.db
        db.set_setting("monthly_income", "100000")
        for m in (6, 7, 8):
            db.log_expense(60_000, "spend", "Food", f"2026-{m:02d}-05 09:00:00")
        ask(eng, "set_profile", liquid_savings="1 lakh", monthly_emi="50000", life_cover="5 lakh")
        r = ask(eng, "financial_review")
        text = r["response"]
        assert text.index("Savings cover") < text.index("EMIs take") < text.index("Life cover")
        assert "Fix first" in text

    def test_life_cover_is_remembered(self, eng):
        """Check that life cover is remembered.

        Args:
            eng: The eng.
        """
        ask(eng, "set_profile", life_cover="1 crore")
        assert eng.fpwm._setting("life_cover") == 10_000_000


# ================================================================ second batch

from datetime import datetime
from unittest.mock import MagicMock, patch


class TestOtherAssetGains:
    """Tests for other asset gains."""
    def test_debt_fund_bought_after_april_2023_is_slab(self):
        """Check that debt fund bought after april 2023 is slab."""
        r = w.capital_gains_other("debt_fund", 40, 30, gain=200_000, bought=date(2023, 6, 1))
        assert r["method"] == "slab" and r["total"] == pytest.approx(200_000 * 0.30 * 1.04)

    def test_debt_fund_without_a_date_assumes_slab(self):
        """Check that debt fund without a date assumes slab."""
        r = w.capital_gains_other("debt_fund", 40, 30, gain=100_000)
        assert r["method"] == "slab" and "assumed" in r["note"]

    def test_old_debt_fund_long_term_is_12_5(self):
        """Check that old debt fund long term is 12 5."""
        r = w.capital_gains_other("debt_fund", 40, 30, gain=200_000, bought=date(2022, 6, 1))
        assert r["method"].startswith("12.5%") and r["total"] == pytest.approx(200_000 * 0.125 * 1.04)

    def test_old_debt_fund_short_term_is_slab(self):
        """Check that old debt fund short term is slab."""
        assert w.capital_gains_other("debt_fund", 10, 20, gain=100_000, bought=date(2022, 6, 1))["method"] == "slab"

    def test_gold_thresholds(self):
        """Test gold thresholds."""
        assert w.capital_gains_other("gold", 36, 30, gain=100_000)["total"] == pytest.approx(100_000 * 0.125 * 1.04)
        assert w.capital_gains_other("gold", 24, 30, gain=100_000)["total"] == pytest.approx(100_000 * 0.30 * 1.04)

    def test_property_long_term_without_indexation(self):
        """Check that property long term without indexation."""
        r = w.capital_gains_other("property", 60, 30, gain=5_000_000)
        assert r["method"] == "12.5% without indexation" and r["total"] == pytest.approx(5_000_000 * 0.125 * 1.04)

    def test_property_picks_indexation_when_it_is_cheaper(self):
        """Check that property picks indexation when it is cheaper."""
        r = w.capital_gains_other("property", 130, 30, cost=5_000_000, sale=10_000_000,
                                  bought=date(2015, 6, 1), sale_fy=2026)
        indexed = 5_000_000 * 384 / 254
        assert r["method"] == "20% with indexation" and r["taxable_gain"] == pytest.approx(10_000_000 - indexed)
        assert r["total"] == pytest.approx((10_000_000 - indexed) * 0.20 * 1.04)
        flat = w.capital_gains_other("property", 130, 30, gain=5_000_000)["total"]
        assert r["total"] < flat                                         # the lower of the two is used

    def test_property_keeps_12_5_when_indexation_is_dearer(self):
        """A recent purchase barely indexes, so 20% of the indexed gain is more than 12.5% of the plain
        gain.
        """
        r = w.capital_gains_other("property", 30, 30, cost=5_000_000, sale=8_000_000,
                                  bought=date(2024, 5, 1), sale_fy=2026)
        assert r["method"] == "12.5% without indexation"

    def test_no_indexation_for_purchases_after_the_cutoff(self):
        """Check behaviour with no indexation for purchases after the cutoff."""
        r = w.capital_gains_other("property", 30, 30, cost=5_000_000, sale=9_000_000,
                                  bought=date(2024, 9, 1), sale_fy=2026)
        assert r["method"] == "12.5% without indexation"

    def test_short_term_property_is_slab(self):
        """Check that short term property is slab."""
        assert w.capital_gains_other("property", 18, 30, gain=1_000_000)["method"] == "slab"

    def test_loss_pays_nothing(self):
        """Test loss pays nothing."""
        r = w.capital_gains_other("gold", 36, 30, cost=100_000, sale=80_000)
        assert r["total"] == 0 and r["method"] == "loss"

    @pytest.mark.parametrize("kw", [{"kind": "bonds"}, {"held_months": -1}, {"slab_pct": 90}, {"gain": None}])
    def test_rejects_bad_input(self, kw):
        """Check that it rejects bad input.

        Args:
            kw: The kw.
        """
        base = {"kind": "gold", "held_months": 36, "slab_pct": 30, "gain": 100_000}
        base.update(kw)
        with pytest.raises(ValueError):
            w.capital_gains_other(base.pop("kind"), base.pop("held_months"), base.pop("slab_pct"), **base)

    def test_cii_is_strictly_increasing(self):
        """Check that cii is strictly increasing."""
        ys = sorted(w.CII)
        assert all(w.CII[a] < w.CII[b] for a, b in zip(ys, ys[1:])) and w.CII[2001] == 100 and w.CII[2026] == 384

    def test_financial_year(self):
        """Test financial year."""
        assert w.financial_year(date(2026, 3, 31)) == 2025 and w.financial_year(date(2026, 4, 1)) == 2026


class TestEsop:
    """Tests for esop."""
    def test_exercise_only(self):
        """Check that exercise only."""
        r = w.esop_tax(1000, 100, 500, 30)
        assert r["perquisite"] == 400_000 and r["perquisite_tax"] == pytest.approx(400_000 * 0.3 * 1.04)
        assert r["cash_needed_to_exercise"] == pytest.approx(100_000 + r["perquisite_tax"]) and not r["sold"]

    def test_listed_short_term_sale(self):
        """Test listed short term sale."""
        r = w.esop_tax(1000, 100, 500, 30, sale_price=700, held_months=6)
        assert r["gain"] == 200_000 and r["cg_tax"] == pytest.approx(200_000 * 0.20 * 1.04)
        assert r["net_in_hand"] == pytest.approx(700_000 - 100_000 - r["total_tax"])

    def test_listed_long_term_uses_the_exemption(self):
        """Check that listed long term uses the exemption."""
        r = w.esop_tax(1000, 100, 500, 30, sale_price=700, held_months=13)
        assert r["long_term"] and r["cg_tax"] == pytest.approx((200_000 - 125_000) * 0.125 * 1.04)

    def test_unlisted_needs_24_months(self):
        """Check that unlisted needs 24 months."""
        short = w.esop_tax(1000, 100, 500, 30, sale_price=700, held_months=18, listed=False)
        long_ = w.esop_tax(1000, 100, 500, 30, sale_price=700, held_months=25, listed=False)
        assert short["cg_tax"] == pytest.approx(200_000 * 0.30 * 1.04) and long_["cg_tax"] == pytest.approx(200_000 * 0.125 * 1.04)

    def test_sale_below_exercise_day_value_has_no_cg_tax_but_perquisite_stands(self):
        """Check that sale below exercise day value has no cg tax but perquisite stands."""
        r = w.esop_tax(1000, 100, 500, 30, sale_price=400, held_months=3)
        assert r["cg_tax"] == 0 and r["perquisite_tax"] > 0

    def test_underwater_option_has_no_perquisite(self):
        """Check that underwater option has no perquisite."""
        assert w.esop_tax(1000, 600, 500, 30)["perquisite"] == 0

    @pytest.mark.parametrize("kw", [{"shares": 0}, {"fmv_at_exercise": 0}, {"slab_pct": 80}])
    def test_rejects_bad_input(self, kw):
        """Check that it rejects bad input.

        Args:
            kw: The kw.
        """
        base = dict(shares=10, exercise_price=1, fmv_at_exercise=5, slab_pct=30)
        base.update(kw)
        with pytest.raises(ValueError):
            w.esop_tax(**base)

    def test_sale_needs_months_held(self):
        """Check that sale needs months held."""
        with pytest.raises(ValueError):
            w.esop_tax(10, 1, 5, 30, sale_price=9)


class TestXirr:
    """Tests for xirr."""
    def test_one_year_ten_percent(self):
        """Test one year ten percent."""
        r = w.xirr([(date(2024, 1, 1), -100), (date(2024, 12, 31), 110)])      # 365 days
        assert r["xirr_pct"] == pytest.approx(10.0, abs=1e-6) and r["gain"] == 10

    def test_the_answer_zeroes_the_npv(self):
        """Check that the answer zeroes the npv."""
        flows = [(date(2023, 1, 1), -1000), (date(2024, 1, 1), -1000), (date(2025, 1, 1), 2500)]
        r = w.xirr(flows)["xirr_pct"] / 100
        npv = sum(a / (1 + r) ** ((d - date(2023, 1, 1)).days / 365) for d, a in flows)
        assert abs(npv) < 1e-6

    def test_losses_give_a_negative_rate(self):
        """Check that losses give a negative rate."""
        assert w.xirr([(date(2024, 1, 1), -100), (date(2025, 1, 1), 80)])["xirr_pct"] < 0

    def test_order_does_not_matter(self):
        """Check that it order does not matter."""
        a = [(date(2023, 1, 1), -1000), (date(2024, 1, 1), -1000), (date(2025, 1, 1), 2500)]
        assert w.xirr(a)["xirr_pct"] == pytest.approx(w.xirr(list(reversed(a)))["xirr_pct"])

    def test_huge_returns_still_solve(self):
        """Check that huge returns still solve."""
        assert w.xirr([(date(2024, 1, 1), -100), (date(2024, 12, 31), 10_000)])["xirr_pct"] == pytest.approx(9_900, rel=1e-6)

    def test_absurd_annualised_returns_are_refused_with_a_reason(self):
        """Check that absurd annualised returns are refused with a reason."""
        with pytest.raises(ValueError, match="too extreme"):
            w.xirr([(date(2024, 1, 1), -100), (date(2024, 1, 3), 10_000_000)])

    @pytest.mark.parametrize("flows", [[], [(date(2024, 1, 1), -5)], [(date(2024, 1, 1), -5), (date(2025, 1, 1), -5)],
                                       [(date(2024, 1, 1), 5), (date(2025, 1, 1), 5)],
                                       [(date(2024, 1, 1), -5), (date(2024, 1, 1), 9)]])
    def test_rejects_unsolvable_flows(self, flows):
        """Check that it rejects unsolvable flows.

        Args:
            flows: The flows.
        """
        with pytest.raises(ValueError):
            w.xirr(flows)

    def test_parser_signed(self):
        """Test parser signed."""
        flows, guessed = w.parse_cashflows("-10,000 on 2024-01-01, -10000 on 15/06/2024, 25000 on 1 Jan 2025")
        assert flows == [(date(2024, 1, 1), -10_000), (date(2024, 6, 15), -10_000), (date(2025, 1, 1), 25_000)] and not guessed

    def test_parser_unsigned_guesses_and_says_so(self):
        """Check that parser unsigned guesses and says so."""
        flows, guessed = w.parse_cashflows("10000 on 2024-01-01 and 12000 on 2025-01-01")
        assert guessed and flows == [(date(2024, 1, 1), -10_000), (date(2025, 1, 1), 12_000)]

    def test_parser_units_and_garbage(self):
        """Test parser units and garbage."""
        flows, _ = w.parse_cashflows("-1 lakh on 2024-01-01; 1.2 lakh on 2025-01-01")
        assert [a for _, a in flows] == [-100_000, 120_000]
        assert w.parse_cashflows("nothing to see") == ([], False)
        assert w.parse_cashflows(None) == ([], False)

    def test_parser_ignores_impossible_dates(self):
        """Check that parser ignores impossible dates."""
        assert w.parse_cashflows("-100 on 2024-13-45, 50 on 2025-02-30") == ([], False)

    def test_parser_caps_the_list(self):
        """Check that parser caps the list."""
        text = ", ".join(f"-1 on 2024-01-{(k % 28) + 1:02d}" for k in range(600))
        assert len(w.parse_cashflows(text)[0]) <= 501


class TestSurcharge:
    """Tests for surcharge."""
    def test_rates_by_band_and_regime(self):
        """Check that rates by band and regime."""
        assert fpwm.surcharge_rate(4_999_999, "old") == 0 and fpwm.surcharge_rate(5_000_001, "old") == 0.10
        assert fpwm.surcharge_rate(10_000_001, "new") == 0.15 and fpwm.surcharge_rate(20_000_001, "new") == 0.25
        assert fpwm.surcharge_rate(60_000_000, "old") == 0.37 and fpwm.surcharge_rate(60_000_000, "new") == 0.25

    def test_none_up_to_fifty_lakh(self):
        """Check that none up to fifty lakh."""
        assert fpwm.tax_for(5_070_000, "new")["surcharge"] == 0        # taxable exactly 50 lakh

    def test_marginal_relief_just_over_the_threshold(self):
        """Check that marginal relief just over the threshold."""
        a, b = fpwm.tax_for(5_075_000, "new"), fpwm.tax_for(5_075_001, "new")
        assert b["total"] - a["total"] < 2                              # no cliff

    @pytest.mark.parametrize("regime", ["old", "new"])
    def test_tax_never_jumps_by_more_than_the_extra_income(self, regime):
        """At every threshold, an extra rupee of income costs at most a rupee more tax (the point of marginal relief).

        Args:
            regime: The regime.
        """
        prev = fpwm.tax_for(1_000_000, regime, 0)
        step = 250_000
        for gross in range(1_000_000, 80_000_000, step):
            cur = fpwm.tax_for(gross + step, regime, 0)
            assert cur["total"] >= prev["total"] - 1e-6
            prev = cur

    def test_extra_tax_just_above_a_threshold_never_exceeds_the_extra_income(self):
        """10 lakh above the 50-lakh line: tax + surcharge exceeds the line's by no more than the extra
        income.
        """
        regime = "old"
        at = fpwm.tax_for(5_050_000, regime, 0)                         # taxable 50 lakh (std deduction 50,000)
        for extra in (1_000, 20_000, 100_000):
            above = fpwm.tax_for(5_050_000 + extra, regime, 0)
            assert (above["total"] - at["total"]) <= extra * 1.04 + 1e-6

    def test_full_surcharge_well_above_the_threshold(self):
        """Check that full surcharge well above the threshold."""
        t = fpwm.tax_for(9_000_000, "new")
        assert t["surcharge"] == pytest.approx(0.10 * t["slab_tax"])

    def test_new_regime_caps_at_25_percent(self):
        """Check that new regime caps at 25 percent."""
        n, o = fpwm.tax_for(100_000_000, "new"), fpwm.tax_for(100_000_000, "old")
        assert n["surcharge"] == pytest.approx(0.25 * n["slab_tax"]) and o["surcharge"] == pytest.approx(0.37 * o["slab_tax"])

    def test_cess_is_on_tax_plus_surcharge(self):
        """Check that cess is on tax plus surcharge."""
        t = fpwm.tax_for(30_000_000, "new")
        assert t["cess"] == pytest.approx((t["slab_tax"] - t["rebate"] + t["surcharge"]) * 0.04)

    def test_course_mode_and_opt_out_leave_it_off(self):
        """Check that course mode and opt out leave it off."""
        assert fpwm.tax_for(9_000_000, "new", course_mode=True)["surcharge"] == 0
        assert fpwm.tax_for(9_000_000, "new", surcharge=False)["surcharge"] == 0

    def test_existing_slide_numbers_are_unchanged(self):
        """Check that existing slide numbers are unchanged."""
        assert round(fpwm.tax_for(1_200_000, "old", 170_000, course_mode=True)["total"]) == 107_640

    def test_comparison_reply_mentions_it(self, eng):
        """Check that comparison reply mentions it.

        Args:
            eng: The eng.
        """
        r = ask(eng, "compare_tax_regimes", salary="1 crore")
        assert "Surcharge is included" in r["response"]
        assert "Surcharge is included" not in ask(eng, "compare_tax_regimes", salary="12 lakh")["response"]


class TestSecondBatchReplies:
    """Tests for second batch replies."""
    def test_property_gain_reply(self, eng):
        """Check that property gain reply.

        Args:
            eng: The eng.
        """
        r = ask(eng, "capital_gains_other", kind="property", cost="50 lakh", sale="1 crore", bought_year="2015", held_months="132")
        assert "20% with indexation" in r["response"] and "Indexed cost" in r["response"] and "Surcharge is not included" in r["response"]

    def test_debt_fund_and_gold_replies(self, eng):
        """Check that debt fund and gold replies.

        Args:
            eng: The eng.
        """
        d = ask(eng, "capital_gains_other", kind="debt fund", gain="2 lakh", years="3")
        assert "slab" in d["response"] and "assumed a 30% slab" in d["response"]
        g = ask(eng, "capital_gains_other", kind="gold", gain="1 lakh", years="4")
        assert "₹13,000" in g["response"] and "sovereign gold bonds" in g["response"]

    def test_loss_reply(self, eng):
        """Check that loss reply.

        Args:
            eng: The eng.
        """
        assert "so no tax" in ask(eng, "capital_gains_other", kind="gold", cost="1 lakh", sale="80000", years="4")["response"]

    def test_unknown_kind_asks(self, eng):
        """Check behaviour with unknown kind asks.

        Args:
            eng: The eng.
        """
        assert ask(eng, "capital_gains_other", kind="bitcoin", gain="1 lakh", years="2")["confidence"] < 0.6

    def test_esop_reply(self, eng):
        """Check that esop reply.

        Args:
            eng: The eng.
        """
        r = ask(eng, "esop_tax", shares="1000", exercise_price="100", fmv="500", sale_price="700", held_months="6")
        assert "taxed as salary now" in r["response"] and "₹1,24,800" in r["response"] and "₹41,600" in r["response"]
        assert "assumed a 30% slab" in r["response"] and "assumed the shares are listed" in r["response"]

    def test_esop_without_a_sale_asks_for_one(self, eng):
        """Check that esop without a sale asks for one.

        Args:
            eng: The eng.
        """
        assert "Add a sale price" in ask(eng, "esop_tax", shares="100", exercise_price="10", fmv="50", slab="30")["response"]

    def test_xirr_from_stated_flows(self, eng):
        """Test xirr from stated flows.

        Args:
            eng: The eng.
        """
        r = ask(eng, "xirr", flows="-100000 on 2024-01-01, 110000 on 2024-12-31")
        assert "10.0%" in r["response"]
        assert "no signs" in ask(eng, "xirr", flows="100000 on 2024-01-01, 120000 on 2025-01-01")["response"]
        assert "couldn't read" in ask(eng, "xirr", flows="lots of money")["response"]

    def test_xirr_from_logged_investments(self, eng):
        """Test xirr from logged investments.

        Args:
            eng: The eng.
        """
        eng.fpwm.db.log_investment("INFY", "stock", 10, 1000)
        r = ask(eng, "xirr", value="20000")
        assert "logged investments" in r["response"] and "when you logged them" in r["response"]

    def test_xirr_with_nothing_logged(self, eng):
        """Test xirr with nothing logged.

        Args:
            eng: The eng.
        """
        assert "no investments logged" in ask(eng, "xirr", value="1 lakh")["response"].lower()


class TestGoalAlerts:
    """Tests for goal alerts."""
    @pytest.fixture
    def g(self, eng):
        """Provide g for the tests.

        Args:
            eng: The eng.

        Returns:
            The g.
        """
        eng.wealth._now = lambda: datetime(TODAY.year, TODAY.month, TODAY.day, 12)
        return eng

    def _add(self, eng, name, amount, years, saved="0"):
        """Add the ``TestGoalAlerts``.

        Args:
            eng: The eng.
            name: Name to use.
            amount: Amount of money.
            years: Number of years.
            saved (str): The saved. Defaults to ``'0'``.
        """
        ask(eng, "add_goal", name=name, amount=amount, years=years, saved=saved)

    def test_nothing_without_goals(self, g):
        """Check that nothing without goals.

        Args:
            g: The g.
        """
        assert g.check_goal_alerts() is None

    def test_a_fresh_goal_is_quiet(self, g):
        """Check that a fresh goal is quiet.

        Args:
            g: The g.
        """
        self._add(g, "Car", "10 lakh", "4")
        assert g.check_goal_alerts() is None

    def test_due_soon_and_underfunded_speaks_once(self, g):
        """Check that due soon and underfunded speaks once.

        Args:
            g: The g.
        """
        self._add(g, "Trip", "1 lakh", "1", saved="10000")
        g.wealth._now = lambda: datetime(2027, 8, 1, 12)             # about 50 days before the due date
        g.wealth._today = lambda: date(2027, 8, 1)
        first = g.check_goal_alerts()
        assert first and "Trip is due in 50 days" in first and "9% saved" in first
        assert g.check_goal_alerts() is None                          # announced once, and not nagged as "behind" afterwards

    def test_due_soon_but_funded_is_quiet(self, g):
        """Check that due soon but funded is quiet.

        Args:
            g: The g.
        """
        self._add(g, "Trip", "1 lakh", "1", saved="2 lakh")
        g.wealth._now = lambda: datetime(2027, 8, 1, 12)
        g.wealth._today = lambda: date(2027, 8, 1)
        assert g.check_goal_alerts() is None

    def test_past_due_speaks_once(self, g):
        """Test past due speaks once.

        Args:
            g: The g.
        """
        self._add(g, "Trip", "1 lakh", "1")
        g.wealth._now = lambda: datetime(2027, 12, 1, 12)
        g.wealth._today = lambda: date(2027, 12, 1)
        first = g.check_goal_alerts()
        assert first and "passed its date" in first
        assert g.check_goal_alerts() is None

    def test_behind_schedule_speaks_once_a_month(self, g):
        """Check that behind schedule speaks once a month.

        Args:
            g: The g.
        """
        self._add(g, "House", "20 lakh", "4")
        g.wealth._now = lambda: datetime(2028, 3, 10, 12)             # about 1.5 years in, nothing saved
        g.wealth._today = lambda: date(2028, 3, 10)
        first = g.check_goal_alerts()
        assert first and "House is 0% saved" in first
        assert g.check_goal_alerts() is None
        g.wealth._now = lambda: datetime(2028, 4, 10, 12)             # a new month, still behind
        g.wealth._today = lambda: date(2028, 4, 10)
        again = g.check_goal_alerts()
        assert again and "House is 0% saved" in again

    def test_on_track_goal_is_quiet(self, g):
        """Check that on track goal is quiet.

        Args:
            g: The g.
        """
        self._add(g, "House", "20 lakh", "4", saved="12 lakh")
        g.wealth._now = lambda: datetime(2028, 3, 10, 12)
        g.wealth._today = lambda: date(2028, 3, 10)
        assert g.check_goal_alerts() is None

    @pytest.mark.parametrize("hour", [22, 23, 0, 3, 6])
    def test_quiet_hours_hold_the_alert_without_recording_it(self, g, hour):
        """Check that quiet hours hold the alert without recording it.

        Args:
            g: The g.
            hour: The hour.
        """
        self._add(g, "Trip", "1 lakh", "1")
        g.wealth._today = lambda: date(2027, 12, 1)
        g.wealth._now = lambda: datetime(2027, 12, 1, hour)
        assert g.check_goal_alerts() is None
        g.wealth._now = lambda: datetime(2027, 12, 1, 9)
        assert "passed its date" in g.check_goal_alerts()

    def test_quiet_hours_then_morning_delivers_it(self, g):
        """Check that quiet hours then morning delivers it.

        Args:
            g: The g.
        """
        self._add(g, "Trip", "1 lakh", "1")
        g.wealth._today = lambda: date(2027, 12, 1)
        g.wealth._now = lambda: datetime(2027, 12, 1, 23)
        assert g.check_goal_alerts() is None
        g.wealth._now = lambda: datetime(2027, 12, 2, 8)
        assert "passed its date" in g.check_goal_alerts()

    def test_several_goals_share_one_sentence(self, g):
        """Check that several goals share one sentence.

        Args:
            g: The g.
        """
        self._add(g, "Trip", "1 lakh", "1")
        self._add(g, "Bike", "1 lakh", "1")
        g.wealth._today = lambda: date(2027, 12, 1)
        g.wealth._now = lambda: datetime(2027, 12, 1, 9)
        text = g.check_goal_alerts()
        assert "Trip" in text and "Bike" in text and text.count("Goal check:") == 1

    def test_the_hook_never_raises(self, eng):
        """Check that the hook never raises.

        Args:
            eng: The eng.
        """
        eng.wealth = MagicMock()
        eng.wealth.check_goal_alerts.side_effect = RuntimeError("boom")
        assert eng.check_goal_alerts() is None

    def test_heartbeat_speaks_it(self):
        """Test heartbeat speaks it."""
        from core.heartbeat import HestiaHeartbeat
        pluto = MagicMock()
        pluto.check_goal_alerts.return_value = "Goal check: Trip is due in 40 days and is 10% saved."
        with patch("core.heartbeat.bus.emit") as emit:
            HestiaHeartbeat(pluto=pluto)._maybe_run_pluto_goal_alerts()
        emit.assert_called_once_with("speak", {"text": "Goal check: Trip is due in 40 days and is 10% saved."})

    @pytest.mark.parametrize("value", [None, "", "  ", 7])
    def test_heartbeat_silent_when_nothing_to_say(self, value):
        """Check that heartbeat silent when nothing to say.

        Args:
            value: The value to work on.
        """
        from core.heartbeat import HestiaHeartbeat
        pluto = MagicMock(); pluto.check_goal_alerts.return_value = value
        with patch("core.heartbeat.bus.emit") as emit:
            HestiaHeartbeat(pluto=pluto)._maybe_run_pluto_goal_alerts()
        emit.assert_not_called()

    def test_heartbeat_survives_a_failing_hook_and_a_missing_pluto(self):
        """Check that heartbeat survives a failing hook and a missing pluto."""
        from core.heartbeat import HestiaHeartbeat
        pluto = MagicMock(); pluto.check_goal_alerts.side_effect = RuntimeError("x")
        HestiaHeartbeat(pluto=pluto)._maybe_run_pluto_goal_alerts()
        HestiaHeartbeat(pluto=None)._maybe_run_pluto_goal_alerts()

    def test_tick_calls_the_goal_check(self):
        """Check that tick calls the goal check."""
        import inspect
        from core import heartbeat
        assert "_maybe_run_pluto_goal_alerts()" in inspect.getsource(heartbeat.HestiaHeartbeat)


class TestSurchargeMarginalRelief:
    """Tests for surcharge marginal relief."""
    @pytest.mark.parametrize("regime,std", [("old", 50_000), ("new", 75_000)])
    @pytest.mark.parametrize("threshold", [5_000_000, 10_000_000, 20_000_000, 50_000_000])
    @pytest.mark.parametrize("extra", [1, 1_000, 50_000, 400_000])
    def test_extra_income_over_a_threshold_costs_at_most_that_income_in_tax(self, regime, std, threshold, extra):
        """Check that extra income over a threshold costs at most that income in tax.

        Args:
            regime: The regime.
            std: The std.
            threshold: Threshold to compare against.
            extra: The extra.
        """
        at = fpwm.tax_for(threshold + std, regime, 0)
        above = fpwm.tax_for(threshold + std + extra, regime, 0)
        assert at["taxable"] == threshold and above["total"] >= at["total"]
        # marginal relief: tax + surcharge rises by no more than the extra income (plus 4% cess on that)
        assert above["total"] - at["total"] <= extra * 1.04 + 1e-6
