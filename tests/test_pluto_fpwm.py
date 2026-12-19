# tests/test_pluto_fpwm.py
"""
FPWM-course calculators (modules/pluto/fpwm.py) and the health-score measures
that came with them.

The numbers asserted here are the course's own worked examples (slides and the
retirement workbook), so a regression shows up as a departure from the course.
Nothing here touches the network, Ollama, Postgres/Redis/Qdrant or the clock.
"""
from __future__ import annotations

import math
import os
import sys
from datetime import date

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from modules.pluto import fpwm as f
from modules.pluto import planning as pl
from test_pluto_planning import make_engine, exp, TODAY


# ------------------------------------------------------------ module 1

class TestEmergencyAndInflation:
    """Tests for emergency and inflation."""
    def test_six_to_twelve_months(self):
        """Test six to twelve months."""
        r = f.emergency_fund(40_000)
        assert (r["min"], r["max"]) == (240_000, 480_000) and r["status"] == "unknown"

    @pytest.mark.parametrize("saved,status", [(100_000, "short"), (300_000, "adequate"), (600_000, "more than needed")])
    def test_status_against_savings(self, saved, status):
        """Test status against savings.

        Args:
            saved: The saved.
            status: Status value.
        """
        assert f.emergency_fund(40_000, saved)["status"] == status

    def test_gap_to_the_six_month_floor(self):
        """Check that gap to the six month floor."""
        assert f.emergency_fund(40_000, 100_000)["gap_to_min"] == 140_000

    @pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), 10 ** 12])
    def test_rejects_silly_expenses(self, bad):
        """Check that it rejects silly expenses.

        Args:
            bad: The bad.
        """
        with pytest.raises(ValueError):
            f.emergency_fund(bad)

    def test_purchasing_power_slide(self):
        """"1,00,000 today ... about 55,800 after 10 years; costs about 1.79 lakh"."""
        assert round(f.purchasing_power(100_000, 6, 10)) == 55_839
        assert round(f.inflate(100_000, 6, 10)) == 179_085

    def test_real_return_is_nominal_minus_inflation(self):
        """Check that real return is nominal minus inflation."""
        r = f.real_return(5, 6)           # slide: "5% while inflation is 6% -> -1%"
        assert r["real_simple_pct"] == -1 and not r["beats_inflation"]
        assert f.real_return(10, 6)["beats_inflation"]

    def test_engineer_at_60_expenses(self):
        """Slide: 40,000 a month, 6% for 35 years."""
        assert round(f.inflate(40_000, 6, 35)) == 307_443


# ------------------------------------------------------------ module 2

class TestEmi:
    """Tests for emi."""
    def test_home_loan_slide(self):
        """Test home loan slide."""
        e = f.emi(3_000_000, 8.5, 20)
        assert round(e["emi"]) == 26_035 and e["months"] == 240
        assert round(e["total_interest"]) == round(e["emi"] * 240 - 3_000_000)

    def test_shorter_tenure_costs_less_interest(self):
        """Check that shorter tenure costs less interest."""
        a, b = f.emi(3_000_000, 8.5, 20), f.emi(3_000_000, 8.5, 15)
        assert b["emi"] > a["emi"] and b["total_interest"] < a["total_interest"]

    def test_car_loan_options(self):
        """Test car loan options."""
        a, b = f.emi(800_000, 9, 5), f.emi(800_000, 9, 7)
        assert round(a["emi"]) == 16_607 and round(b["emi"]) == 12_871
        assert b["total_interest"] > a["total_interest"]

    def test_zero_rate_is_straight_division(self):
        """Check that zero rate is straight division."""
        assert f.emi(120_000, 0, 1)["emi"] == 10_000

    @pytest.mark.parametrize("args", [(0, 8, 10), (-5, 8, 10), (1e5, -1, 10), (1e5, 80, 10), (1e5, 8, 0),
                                      (1e5, 8, 100), (float("nan"), 8, 10), (1e5, 8, 0.01)])
    def test_rejects_bad_loans(self, args):
        """Check that it rejects bad loans.

        Args:
            args: Parsed command-line arguments.
        """
        with pytest.raises(ValueError):
            f.emi(*args)

    def test_thirty_five_percent_cap(self):
        """Test thirty five percent cap."""
        assert f.emi_burden(30_000, 100_000)["within_cap"]
        assert not f.emi_burden(40_000, 100_000)["within_cap"]
        assert f.emi_burden(1, 100_000)["max_emi"] == 35_000


class TestTax:
    """Tests for tax."""
    def test_slide_old_regime_with_deductions(self):
        """12L gross, 80C 1.5L + 80D 20k, slide's 75k standard deduction -> 1,07,640."""
        t = f.tax_for(1_200_000, "old", 170_000, course_mode=True)
        assert t["taxable"] == 955_000 and round(t["total"]) == 107_640

    def test_slide_new_regime_without_rebate(self):
        """Check that slide new regime without rebate."""
        assert round(f.tax_for(1_200_000, "new", course_mode=True)["total"]) == 54_600

    def test_current_rules_apply_the_87a_rebate(self):
        """Check that current rules apply the 87a rebate."""
        assert f.tax_for(1_200_000, "new")["total"] == 0          # taxable 11.25L
        assert f.tax_for(1_275_000, "new")["total"] == 0          # taxable exactly 12L

    def test_marginal_relief_just_above_the_rebate_limit(self):
        """Check that marginal relief just above the rebate limit."""
        t = f.tax_for(1_300_000, "new")                           # taxable 12.25L
        assert t["slab_tax"] - t["rebate"] == 25_000 and round(t["total"]) == 26_000

    def test_old_regime_rebate_to_five_lakh(self):
        """Check that old regime rebate to five lakh."""
        assert f.tax_for(550_000, "old")["total"] == 0            # taxable 5.0L after 50k
        assert f.tax_for(560_000, "old")["total"] > 0

    def test_deductions_are_ignored_under_the_new_regime(self):
        """Check that deductions are ignored under the new regime."""
        assert f.tax_for(2_000_000, "new", 500_000)["total"] == f.tax_for(2_000_000, "new")["total"]

    def test_slab_edges(self):
        """Test slab edges."""
        assert f.slab_tax(400_000, f._NEW_SLABS) == 0
        assert f.slab_tax(800_000, f._NEW_SLABS) == 20_000
        assert f.slab_tax(2_400_000, f._NEW_SLABS) == 20_000 + 40_000 + 60_000 + 80_000 + 100_000
        assert f.slab_tax(3_400_000, f._NEW_SLABS) == 300_000 + 300_000

    def test_compare_picks_the_cheaper(self):
        """Check that compare picks the cheaper."""
        c = f.compare_regimes(2_500_000, 400_000)
        assert c["better"] in ("old", "new") and c["saving"] == abs(c["old"]["total"] - c["new"]["total"])
        assert f.compare_regimes(1_200_000)["better"] == "new"

    @pytest.mark.parametrize("args", [(0, "new"), (-1, "old"), (float("nan"), "new"), (1e5, "x"), (1e5, "old", -5)])
    def test_rejects_bad_input(self, args):
        """Check that it rejects bad input.

        Args:
            args: Parsed command-line arguments.
        """
        with pytest.raises(ValueError):
            f.tax_for(*args)

    def test_tax_is_monotonic_in_income(self):
        """Check that tax is monotonic in income."""
        prev = -1.0
        for gross in range(100_000, 6_000_000, 97_000):
            t = f.tax_for(gross, "new")["total"]
            assert t >= prev
            prev = t


# ------------------------------------------------------------ module 3

class TestGoals:
    """Tests for goals."""
    def test_horizon_buckets_follow_the_course(self):
        """Check that horizon buckets follow the course."""
        assert f.horizon_bucket(2)["equity_pct"] == 0
        assert f.horizon_bucket(5)["equity_pct"] == 60
        assert f.horizon_bucket(10)["equity_pct"] == 100
        assert f.horizon_bucket(3)["bucket"] == f.horizon_bucket(7)["bucket"] == "medium term"

    def test_goal_inflates_then_solves_for_the_sip(self):
        """Check that goal inflates then solves for the sip."""
        g = f.goal_plan(1_000_000, 5, 6, 9)
        assert round(g["future_cost"]) == 1_338_226
        # the SIP, invested at 9%/12 for 60 months, lands on the future cost
        fvv = f.fv(0.09 / 12, 60, g["monthly_sip"])
        assert fvv == pytest.approx(g["future_cost"], rel=1e-9)

    def test_money_already_saved_lowers_the_sip(self):
        """Check that money already saved lowers the sip."""
        assert f.goal_plan(1_000_000, 5, 6, 9, saved=500_000)["monthly_sip"] < f.goal_plan(1_000_000, 5, 6, 9)["monthly_sip"]

    def test_already_enough_needs_no_sip(self):
        """Check that already enough needs no sip."""
        assert f.goal_plan(100_000, 5, 6, 9, saved=5_000_000)["monthly_sip"] == 0

    def test_default_return_comes_from_the_horizon(self):
        """Check that default return comes from the horizon."""
        g = f.goal_plan(500_000, 12, 6)
        assert g["return_pct"] == 12.0 and g["return_was_default"]

    @pytest.mark.parametrize("args", [(0, 5, 6), (1e5, 0, 6), (1e5, 99, 6), (1e5, 5, 600), (1e5, 5, 6, 900)])
    def test_rejects_bad_goals(self, args):
        """Check that it rejects bad goals.

        Args:
            args: Parsed command-line arguments.
        """
        with pytest.raises(ValueError):
            f.goal_plan(*args)


# ------------------------------------------------------------ module 5

class TestInsurance:
    """Tests for insurance."""
    def test_income_multiple(self):
        """Test income multiple."""
        r = f.insurance_need(1_200_000)       # slide: 1.2 to 1.8 crore
        assert (r["multiple_low"], r["multiple_high"]) == (12_000_000, 18_000_000)

    def test_human_life_value_slide(self):
        """Home loan 50L + education 25L + living 75L = 1.5 cr, less 20L investments = 1.3 cr."""
        r = f.insurance_need(1_200_000, loans=5_000_000, education_goal=2_500_000,
                             living_corpus=7_500_000, existing_investments=2_000_000)
        assert r["needs"] == 15_000_000 and r["hlv_cover"] == 13_000_000

    def test_existing_cover_reduces_the_gap(self):
        """Check that existing cover reduces the gap."""
        r = f.insurance_need(1_200_000, loans=5_000_000, existing_cover=4_000_000)
        assert r["extra_hlv"] == 1_000_000 and r["extra_multiple_low"] == 8_000_000

    def test_investments_cannot_make_need_negative(self):
        """Check that investments cannot make need negative."""
        assert f.insurance_need(1_200_000, loans=100, existing_investments=10_000)["hlv_cover"] == 0

    def test_rejects_bad_income(self):
        """Check that it rejects bad income."""
        with pytest.raises(ValueError):
            f.insurance_need(0)


# ------------------------------------------------------------ module 6

class TestRetirement:
    """Tests for retirement."""
    def test_slide_illustration(self):
        """Test slide illustration."""
        r = f.retirement_plan(30, 60, 90, 100_000, 6, 7, 15)
        assert round(r["expense_at_retirement"]) == 574_349            # FV(6%,30,0,-100000)
        assert r["corpus_needed"] == pytest.approx(86_329_000, rel=1e-3)   # slide: 8.63 crore
        # slide: SIP 12,566 for a target of 8.7 crore; ours targets 8.63 crore
        assert r["monthly_sip"] == pytest.approx(12_566 * 86_329_019 / 87_000_000, rel=1e-3)

    def test_fire_multiples(self):
        """Check that it fire multiples."""
        r = f.retirement_plan(30, 50, 90, 50_000, 6, 7, 12)           # slide: 19.24 lakh a year at 50
        by = {x["name"]: x["corpus"] for x in r["fire"]}
        assert round(r["annual_withdrawal"]) == pytest.approx(1_924_000, abs=500)
        assert by["Lean FIRE"] == pytest.approx(r["annual_withdrawal"] * 25)
        assert by["Standard FIRE"] == pytest.approx(r["annual_withdrawal"] * 33)
        assert by["Fat FIRE"] == pytest.approx(r["annual_withdrawal"] * 50)

    def test_money_already_saved_lowers_the_sip(self):
        """Check that money already saved lowers the sip."""
        a = f.retirement_plan(30, 60, 90, 100_000)
        b = f.retirement_plan(30, 60, 90, 100_000, existing_corpus=2_000_000)
        assert b["monthly_sip"] < a["monthly_sip"]

    def test_later_start_costs_more(self):
        """Check that later start costs more."""
        assert (f.retirement_plan(40, 60, 90, 100_000)["monthly_sip"]
                > f.retirement_plan(30, 60, 90, 100_000)["monthly_sip"])

    @pytest.mark.parametrize("ages", [(60, 50, 90), (30, 60, 55), (0, 60, 90), (30, 60, 200)])
    def test_rejects_impossible_ages(self, ages):
        """Check that it rejects impossible ages.

        Args:
            ages: The ages.
        """
        with pytest.raises(ValueError):
            f.retirement_plan(*ages, 100_000)

    def test_two_bucket_matches_the_workbook(self):
        """Check that two bucket matches the workbook."""
        b = f.two_bucket(30_000_000, 100_000)         # workbook: 12792898 in the income bucket
        assert round(b["income_bucket"]) == 12_792_898
        assert round(b["growth_bucket"]) == 30_000_000 - 12_792_898

    def test_two_bucket_never_exceeds_the_corpus(self):
        """Check that two bucket never exceeds the corpus."""
        b = f.two_bucket(1_000_000, 100_000)
        assert b["income_bucket"] == 1_000_000 and b["growth_bucket"] == 0 and b["covers_all"]

    def test_sustainability_slide(self):
        """Test sustainability slide."""
        s = f.sustainable_withdrawal(50_000_000, 1_800_000, 10)   # slide: 5 cr, 18 lakh withdrawn
        assert s["sustainable"] and s["net"] == 3_200_000
        assert not f.sustainable_withdrawal(30_000_000, 3_600_000, 10)["sustainable"]


class TestTimeValueHelpers:
    """Tests for time value helpers."""
    def test_pmt_and_fv_are_inverse(self):
        """Check that pmt and fv are inverse."""
        for rate in (0.0, 0.005, 0.0125):
            p = f.pmt_for_target(rate, 120, 1_000_000)
            assert f.fv(rate, 120, p) == pytest.approx(1_000_000, rel=1e-9)

    def test_pv_annuity_zero_rate(self):
        """Test pv annuity zero rate."""
        assert f.pv_annuity(0, 12, 100) == 1200

    def test_lump_sum_formula_from_the_formula_sheet(self):
        """Check that lump sum formula from the formula sheet."""
        assert f.fv(0.10, 5, 0, 100_000) == pytest.approx(161_051, abs=1)


# ------------------------------------------------------------ health score

class TestHealthScoreExtras:
    """Tests for health score extras."""
    def test_emergency_fund_score(self):
        """Check that emergency fund score."""
        assert pl.emergency_fund_score(600_000, 100_000)["score"] == 100
        assert pl.emergency_fund_score(300_000, 100_000)["score"] == 50
        assert pl.emergency_fund_score(0, 100_000)["score"] == 0
        assert pl.emergency_fund_score(1, 0) is None

    def test_debt_burden_score_follows_the_35_percent_guide(self):
        """Check that debt burden score follows the 35 percent guide."""
        assert pl.debt_burden_score(0, 100_000)["score"] == 100
        assert pl.debt_burden_score(35_000, 100_000)["score"] == 50
        assert pl.debt_burden_score(70_000, 100_000)["score"] == 0
        assert pl.debt_burden_score(90_000, 100_000)["score"] == 0
        assert pl.debt_burden_score(1, 0) is None

    def test_optional_measures_alone_cannot_make_a_score(self):
        """Check that optional measures alone cannot make a score."""
        r = pl.health_score([pl.emergency_fund_score(600_000, 100_000), pl.debt_burden_score(0, 100_000)])
        assert r["score"] is None

    def test_optional_measures_are_never_reported_missing(self):
        """Check that optional measures are never reported missing."""
        core = [{"name": "savings rate", "score": 80}, {"name": "diversification", "score": 60}]
        assert "emergency fund" not in pl.health_score(core)["missing"]

    def test_core_only_score_is_unchanged(self):
        """Check that core only score is unchanged."""
        core = [{"name": "savings rate", "score": 80}, {"name": "diversification", "score": 60}]
        assert pl.health_score(core)["score"] == round((80 * 0.4 + 60 * 0.3) / 0.7)

    def test_a_weak_emergency_fund_pulls_the_score_down(self):
        """Check that a weak emergency fund pulls the score down."""
        core = [{"name": "savings rate", "score": 80}, {"name": "diversification", "score": 80},
                {"name": "spending steadiness", "score": 80}]
        weak = core + [{"name": "emergency fund", "score": 0, "detail": ""}]
        assert pl.health_score(weak)["score"] < pl.health_score(core)["score"]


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


class TestEngine:
    """Tests for engine."""
    FPWM = ["set_profile", "emergency_fund", "real_return", "emi_calculator", "compare_tax_regimes",
            "goal_plan", "insurance_need", "retirement_plan", "fire_number", "bucket_plan"]

    def test_can_handle_every_intent_and_alias(self, eng):
        """Check that it can handle every intent and alias.

        Args:
            eng: The eng.
        """
        assert all(eng.can_handle(i) for i in self.FPWM)
        assert eng.can_handle("emi") and eng.can_handle("fire") and not eng.can_handle("emi_calculators")

    def test_every_intent_is_registered_with_hecate_and_the_prompt(self):
        """Check that every intent is registered with hecate and the prompt."""
        from modules.hecate.intent_registry import INTENT_MODULE_MAP as INTENT_REGISTRY, canonical_intent
        prompt = open(os.path.join(os.path.dirname(__file__), "..", "config", "nlu_prompt.txt"),
                      encoding="utf-8").read()
        for i in self.FPWM:
            name = canonical_intent(f"pluto_{i}")      # renamed ones (goal_plan -> target_plan) follow the renames map
            assert INTENT_REGISTRY[name] in ("pluto", "ares") and name in prompt

    def test_emi_reply_and_comparison(self, eng):
        """Check that emi reply and comparison.

        Args:
            eng: The eng.
        """
        r = ask(eng, "emi_calculator", amount="30 lakh", rate="8.5", years="20", compare_years="15")
        assert "₹26,035" in r["response"] and "shorter tenure saves" in r["response"]

    def test_emi_missing_pieces_asks(self, eng):
        """Check that emi missing pieces asks.

        Args:
            eng: The eng.
        """
        r = ask(eng, "emi_calculator", amount="30 lakh")
        assert "tenure" in r["response"] and r["confidence"] < 0.6

    def test_emi_checks_the_income_guideline_once_income_is_known(self, eng):
        """Check that emi checks the income guideline once income is known.

        Args:
            eng: The eng.
        """
        ask(eng, "set_income", amount="100000")
        r = ask(eng, "emi_calculator", amount="30 lakh", rate="8.5", years="20")
        assert "inside the 35% guideline" in r["response"]            # 26% of income
        ask(eng, "set_profile", monthly_emi="20000")                   # other EMIs push it to 46%
        r2 = ask(eng, "emi_calculator", amount="30 lakh", rate="8.5", years="20")
        assert "above the 35% guideline" in r2["response"] and "₹35,000" in r2["response"]

    def test_emi_without_income_says_so(self, eng):
        """Check that emi without income says so.

        Args:
            eng: The eng.
        """
        assert "monthly income" in ask(eng, "emi_calculator", amount="30 lakh", rate="8.5", years="20")["response"]

    def test_garbage_emi_is_refused_not_crashed(self, eng):
        """Check that garbage emi is refused not crashed.

        Args:
            eng: The eng.
        """
        r = ask(eng, "emi_calculator", amount="30 lakh", rate="900", years="20")
        assert "can't work that out" in r["response"]

    def test_tax_regime_reply(self, eng):
        """Check that tax regime reply.

        Args:
            eng: The eng.
        """
        r = ask(eng, "compare_tax_regimes", salary="12 lakh", deductions="1.75 lakh")
        assert "new regime is cheaper" in r["response"] and "87A" in r["response"]

    def test_tax_regime_course_mode_matches_the_slide(self, eng):
        """Check that tax regime course mode matches the slide.

        Args:
            eng: The eng.
        """
        r = ask(eng, "compare_tax_regimes", salary="12 lakh", deductions="1.7 lakh", course_mode="true")
        assert "₹1,07,640" in r["response"] and "₹54,600" in r["response"]

    def test_emergency_fund_uses_what_was_saved(self, eng):
        """Check that emergency fund uses what was saved.

        Args:
            eng: The eng.
        """
        ask(eng, "set_profile", liquid_savings="1 lakh")
        r = ask(eng, "emergency_fund", monthly_expenses="40000")
        assert "₹2,40,000 to ₹4,80,000" in r["response"] and "2.5 months" in r["response"] and "short" in r["response"]

    def test_emergency_fund_falls_back_to_logged_spending(self, eng):
        """Check that emergency fund falls back to logged spending.

        Args:
            eng: The eng.
        """
        db = eng.fpwm.db
        for m in (6, 7, 8):                                   # three complete months before the fake "today"
            db.log_expense(30_000, "spend", "Food", f"2026-{m:02d}-10 09:00:00")
        r = ask(eng, "emergency_fund")
        assert "₹30,000" in r["response"] and "₹1,80,000 to ₹3,60,000" in r["response"]

    def test_emergency_fund_with_no_history_asks(self, eng):
        """Check that emergency fund with no history asks.

        Args:
            eng: The eng.
        """
        assert ask(eng, "emergency_fund")["confidence"] < 0.6

    def test_goal_plan(self, eng):
        """Test goal plan.

        Args:
            eng: The eng.
        """
        r = ask(eng, "goal_plan", amount="20 lakh", years="5", goal="car")
        assert "For car" in r["response"] and "medium term" in r["response"] and "I assumed 9%" in r["response"]

    def test_goal_plan_with_a_given_return(self, eng):
        """Check that goal plan with a given return.

        Args:
            eng: The eng.
        """
        r = ask(eng, "goal_plan", amount="10 lakh", years="10", rate="12", inflation="5")
        assert "I assumed" not in r["response"] and "long term" in r["response"]

    def test_insurance(self, eng):
        """Test insurance.

        Args:
            eng: The eng.
        """
        r = ask(eng, "insurance_need", income="12 lakh", loans="50 lakh", education="25 lakh",
                living_corpus="75 lakh", investments="20 lakh")
        assert "₹1,20,00,000 to ₹1,80,00,000" in r["response"] and "₹1,30,00,000" in r["response"]

    def test_insurance_uses_stored_income_times_twelve(self, eng):
        """Check that insurance uses stored income times twelve.

        Args:
            eng: The eng.
        """
        ask(eng, "set_income", amount="100000")
        assert "₹1,20,00,000" in ask(eng, "insurance_need")["response"]

    def test_retirement_plan_from_entities_and_profile(self, eng):
        """Check that retirement plan from entities and profile.

        Args:
            eng: The eng.
        """
        r = ask(eng, "retirement_plan", age="30", monthly_expenses="1 lakh", rate="15")
        assert "₹5,74,349" in r["response"] and "Lean FIRE" in r["response"]
        ask(eng, "set_profile", age="30", retirement_age="55")
        r2 = ask(eng, "retirement_plan", monthly_expenses="1 lakh")
        assert "at 55" in r2["response"]

    def test_retirement_needs_an_age(self, eng):
        """Check that retirement needs an age.

        Args:
            eng: The eng.
        """
        assert ask(eng, "retirement_plan", monthly_expenses="1 lakh")["confidence"] < 0.6

    def test_fire_number_with_and_without_a_horizon(self, eng):
        """Check that it fire number with and without a horizon.

        Args:
            eng: The eng.
        """
        now = ask(eng, "fire_number", monthly_expenses="50000")["response"]
        assert "₹1,50,00,000" in now and "today's prices" in now
        later = ask(eng, "fire_number", monthly_expenses="50000", age="30", retirement_age="50")["response"]
        assert "after 20 years" in later

    def test_bucket_plan(self, eng):
        """Test bucket plan.

        Args:
            eng: The eng.
        """
        r = ask(eng, "bucket_plan", corpus="3 crore", monthly_expenses="1 lakh")
        assert "₹1,27,92,898" in r["response"]

    def test_real_return(self, eng):
        """Check that real return.

        Args:
            eng: The eng.
        """
        r = ask(eng, "real_return", rate="5", inflation="6", amount="1 lakh", years="10")
        assert "-1.00%" in r["response"] and "does not keep up" in r["response"] and "₹55,839" in r["response"]

    def test_profile_saves_and_rejects(self, eng):
        """Check that profile saves and rejects.

        Args:
            eng: The eng.
        """
        r = ask(eng, "set_profile", liquid_savings="3 lakh", monthly_emi="20000", age="30")
        assert "liquid savings ₹3,00,000" in r["response"] and eng.fpwm._setting("age") == 30.0
        bad = ask(eng, "set_profile", age="7")
        assert "couldn't read" in bad["response"] and eng.fpwm._setting("age") == 30.0
        assert ask(eng, "set_profile")["confidence"] < 0.6

    def test_zero_emis_can_be_stated(self, eng):
        """Check that zero emis can be stated.

        Args:
            eng: The eng.
        """
        ask(eng, "set_profile", monthly_emi="20000")
        ask(eng, "set_profile", monthly_emi="none")
        assert eng.fpwm._setting("monthly_emi") == 0.0

    def test_aliases_route(self, eng):
        """Check that aliases route.

        Args:
            eng: The eng.
        """
        assert "EMI" in ask(eng, "loan_emi", amount="1 lakh", rate="10", years="1")["response"]
        assert "FIRE" in ask(eng, "financial_independence", monthly_expenses="40000")["response"]

    def test_scenario_with_inflation_gives_todays_money(self, eng):
        """Check that scenario with inflation gives todays money.

        Args:
            eng: The eng.
        """
        r = ask(eng, "scenario_plan", amount="10000", years="15", rate="12", inflation="6")
        assert "in today's money" in r["response"] and r["data"]["real_final"] < r["data"]["base"]["final"]
        assert "in today's money" not in ask(eng, "scenario_plan", amount="10000", years="15", rate="12")["response"]


class TestHealthEndToEnd:
    """Tests for health end to end."""
    def _seed(self, eng):
        """Seed the ``TestHealthEndToEnd``.

        Args:
            eng: The eng.

        Returns:
            The result of seed.
        """
        db = eng.fpwm.db
        db.set_setting("monthly_income", "100000")
        for m in (6, 7, 8):                                   # three complete months at 40,000
            db.log_expense(40_000, "spend", "Food", f"2026-{m:02d}-05 09:00:00")
        for wk in range(10):                                  # steady weekly spend, so steadiness can be scored
            d = date.fromordinal(TODAY.toordinal() - 7 * wk - 1).isoformat()
            db.log_expense(2_000, "weekly", "Food", f"{d} 10:00:00")
        db.log_investment("INFY", "stock", 10, 1500)
        db.log_investment("HDFC", "stock", 10, 1500)
        return db

    def test_optional_lines_appear_only_once_the_profile_is_set(self, eng):
        """Check that optional lines appear only once the profile is set.

        Args:
            eng: The eng.
        """
        self._seed(eng)
        base = ask(eng, "financial_health")
        assert base["data"]["score"] is not None
        assert "emergency fund" not in base["response"] and "debt burden" not in base["response"]
        ask(eng, "set_profile", liquid_savings="50000", monthly_emi="45000")
        after = ask(eng, "financial_health")
        names = {c["name"]: c for c in after["data"]["components"]}
        assert {"emergency fund", "debt burden"} <= set(names)
        rows = eng.fpwm.db.get_expenses_between("1970-01-01", "2026-09-21")
        avg = pl.monthly_spend_average(rows, TODAY)       # the weekly spend lands in complete months too
        assert avg > 40_000
        assert names["emergency fund"]["score"] == round(50_000 / avg / 6 * 100)
        assert names["debt burden"]["score"] == round(50 * (1 - (0.45 - 0.35) / 0.35))
        assert after["data"]["score"] < base["data"]["score"]

    def test_a_strong_profile_does_not_lower_the_score_below_its_parts(self, eng):
        """Check that a strong profile does not lower the score below its parts.

        Args:
            eng: The eng.
        """
        self._seed(eng)
        ask(eng, "set_profile", liquid_savings="600000", monthly_emi="0")
        r = ask(eng, "financial_health")
        parts = [c["score"] for c in r["data"]["components"]]
        assert min(parts) <= r["data"]["score"] <= max(parts)
