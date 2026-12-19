# tests/test_pluto_rules.py
"""
modules/pluto/rules.py and config/india_rules.yaml: the dated tax and scheme figures Pluto's calculators use.

The YAML shipped in the repo must match the built-in DEFAULTS (so a missing file changes nothing), a broken section must fall
back to its default without taking the others with it, the calculators must really read the figures from here, and replies
must say so once the figures are past their review date.
"""
from __future__ import annotations

import copy
import math
import os
import sys
from datetime import date

import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from modules.pluto import rules as R

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
YAML_PATH = os.path.join(ROOT, "config", "india_rules.yaml")


def _write(tmp_path, data) -> str:
    """Write.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        data: Input data.

    Returns:
        str: The result of write.
    """
    p = tmp_path / "rules.yaml"
    p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return str(p)


def _shipped() -> dict:
    """Return the shipped.

    Returns:
        dict: The shipped.
    """
    with open(YAML_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------ the shipped file

class TestShippedFile:
    """Tests for shipped file."""
    def test_loads_without_problems(self):
        """Check that it loads without problems."""
        rules, problems = R.load_rules(YAML_PATH)
        assert problems == []

    def test_matches_the_built_in_defaults(self):
        """Check that it matches the built in defaults."""
        rules, _ = R.load_rules(YAML_PATH)
        assert rules == R.DEFAULTS, "config/india_rules.yaml and rules.DEFAULTS disagree: update both together"

    def test_every_section_passes_its_validator(self):
        """Check that every section passes its validator."""
        raw = _shipped()
        for name, check in R._VALIDATORS.items():
            assert check(raw[name]), name

    def test_review_date_is_after_as_of(self):
        """Check that review date is after as of."""
        meta = R.DEFAULTS["meta"]
        assert meta["review_by"] > meta["as_of"]

    def test_todays_values_are_pinned(self):
        """The figures the course examples and tests were checked against (FY 2026-27)."""
        it = R.DEFAULTS["income_tax"]
        assert it["cess"] == 0.04
        assert it["new_regime"]["rebate_limit"] == 1_200_000 and it["new_regime"]["standard_deduction"] == 75_000
        assert it["old_regime"]["standard_deduction"] == 50_000
        cg = R.DEFAULTS["capital_gains"]
        assert (cg["equity"]["stcg_rate"], cg["equity"]["ltcg_rate"], cg["equity"]["ltcg_exemption"]) == (0.20, 0.125, 125_000)
        assert cg["cii"][2025] == 376 and cg["cii"][2026] == 384


# ------------------------------------------------------------ loading and fallbacks

class TestLoading:
    """Tests for loading."""
    def test_missing_file_uses_defaults(self, tmp_path):
        """Check behaviour with missing file uses defaults.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        rules, problems = R.load_rules(tmp_path / "nope.yaml")
        assert rules == R.DEFAULTS and "not found" in problems[0]

    def test_unreadable_yaml_uses_defaults(self, tmp_path):
        """Check that unreadable yaml uses defaults.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        p = tmp_path / "bad.yaml"
        p.write_text("meta: [unclosed", encoding="utf-8")
        rules, problems = R.load_rules(p)
        assert rules == R.DEFAULTS and "could not be read" in problems[0]

    def test_a_non_mapping_top_level_uses_defaults(self, tmp_path):
        """Check that a non mapping top level uses defaults.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        p = tmp_path / "list.yaml"
        p.write_text("- 1\n- 2\n", encoding="utf-8")
        assert R.load_rules(p)[0] == R.DEFAULTS

    def test_one_bad_section_falls_back_alone(self, tmp_path):
        """Check that one bad section falls back alone.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        raw = _shipped()
        raw["income_tax"]["cess"] = 0.05                              # a legitimate change...
        raw["schemes"]["ppf"]["default_rate"] = "seven"               # ...next to a broken section
        rules, problems = R.load_rules(_write(tmp_path, raw))
        assert rules["income_tax"]["cess"] == 0.05
        assert rules["schemes"] == R.DEFAULTS["schemes"]
        assert problems == ["section 'schemes' is invalid; using the built-in default"]

    def test_missing_section_is_reported(self, tmp_path):
        """Check behaviour with missing section is reported.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        raw = _shipped()
        del raw["advance_tax"]
        rules, problems = R.load_rules(_write(tmp_path, raw))
        assert rules["advance_tax"] == R.DEFAULTS["advance_tax"] and "missing" in problems[0]

    def test_env_var_selects_the_file(self, tmp_path, monkeypatch):
        """Check that env var selects the file.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        raw = _shipped()
        raw["income_tax"]["cess"] = 0.03
        monkeypatch.setenv(R.ENV_VAR, _write(tmp_path, raw))
        assert R.load_rules()[0]["income_tax"]["cess"] == 0.03

    def test_loading_never_mutates_the_defaults(self, tmp_path):
        """Check that loading never mutates the defaults.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        before = copy.deepcopy(R.DEFAULTS)
        raw = _shipped()
        raw["deductions"]["limit_80c"] = 200_000
        R.load_rules(_write(tmp_path, raw))
        assert R.DEFAULTS == before


class TestValidators:
    """Tests for validators."""
    @pytest.mark.parametrize("slabs", [
        [[400000, 0.0], [300000, 0.1], [None, 0.3]],     # not increasing
        [[400000, 0.0], [800000, 0.1]],                  # last band must be open-ended
        [[400000, 1.5], [None, 0.3]],                    # rate above 100%
        [[None, 0.3]],                                   # too short
        "0-4L nil",
    ])
    def test_bad_slabs(self, slabs):
        """Check behaviour with bad slabs.

        Args:
            slabs: The slabs.
        """
        assert not R._slabs_ok(slabs)

    def test_good_slabs(self):
        """Test good slabs."""
        assert R._slabs_ok([[250000, 0.0], [500000, 0.05], [None, 0.30]])

    def test_cii_must_rise(self):
        """Check that cii must rise."""
        cg = copy.deepcopy(R.DEFAULTS["capital_gains"])
        cg["cii"][2026] = 300
        assert not R._capital_gains_ok(cg)

    def test_advance_tax_must_reach_100_percent(self):
        """Check that advance tax must reach 100 percent."""
        adv = copy.deepcopy(R.DEFAULTS["advance_tax"])
        adv["instalments"][-1][2] = 0.9
        assert not R._advance_tax_ok(adv)

    def test_booleans_are_not_numbers(self):
        """Check that booleans are not numbers."""
        assert not R._num(True) and not R._num(float("nan")) and R._num(0)


# ------------------------------------------------------------ helpers

class TestHelpers:
    """Tests for helpers."""
    def test_slabs_turns_none_into_infinity(self):
        """Check that slabs turns none into infinity."""
        assert R.slabs([[100, 0.0], [None, 0.3]]) == ((100.0, 0.0), (math.inf, 0.3))

    def test_pct(self):
        """Test pct."""
        assert (R.pct(0.125), R.pct(0.2), R.pct(0.04)) == ("12.5%", "20%", "4%")

    def test_stale_note_appears_on_the_review_date(self):
        """Check that stale note appears on the review date."""
        review = R.DEFAULTS["meta"]["review_by"]
        assert R.stale_note(date.fromordinal(review.toordinal() - 1), R.DEFAULTS) is None
        note = R.stale_note(review, R.DEFAULTS)
        assert note and R.DEFAULTS["meta"]["financial_year"] in note and "out of date" in note

    def test_status(self):
        """Test status."""
        s = R.status(date(2026, 12, 15), R.DEFAULTS)
        assert s["financial_year"] == "2026-27" and not s["stale"] and s["days_to_review"] > 0


class TestDatedReply:
    """Tests for dated reply."""
    class _Mgr:
        """Mgr."""
        def __init__(self, today):
            """Initialise the instance.

            Args:
                today: Today's date (injectable for tests).
            """
            self._today = lambda: today

        @R.dated_reply
        def answer(self, entities):
            """Answer the ``_Mgr``.

            Args:
                entities: Entities the NLU extracted for this request.

            Returns:
                Response dict with the reply text under ``response``.
            """
            return {"response": "Tax is ₹1,000.", "data": {}, "confidence": 0.9}

        @R.dated_reply
        def question(self, entities):
            """Return the question.

            Args:
                entities: Entities the NLU extracted for this request.

            Returns:
                Response dict with the reply text under ``response``.
            """
            return {"response": "What is your salary?", "data": {}, "confidence": 0.5}

        @R.dated_reply
        def odd(self, entities):
            """Return the odd.

            Args:
                entities: Entities the NLU extracted for this request.

            Returns:
                The odd.
            """
            return "not a dict"

    def test_no_note_before_review(self):
        """Check behaviour with no note before review."""
        assert self._Mgr(date(2026, 12, 15)).answer({})["response"] == "Tax is ₹1,000."

    def test_note_after_review(self):
        """Check that it note after review."""
        r = self._Mgr(date(2027, 4, 2)).answer({})
        assert r["response"].startswith("Tax is ₹1,000.") and "out of date" in r["response"]

    def test_questions_and_odd_replies_are_left_alone(self):
        """Check that questions and odd replies are left alone."""
        m = self._Mgr(date(2030, 1, 1))
        assert m.question({})["response"] == "What is your salary?"
        assert m.odd({}) == "not a dict"

    def test_a_broken_clock_never_breaks_the_reply(self):
        """Check that a broken clock never breaks the reply."""
        m = self._Mgr(date(2030, 1, 1))
        m._today = lambda: (_ for _ in ()).throw(RuntimeError("no clock"))
        assert m.answer({})["response"] == "Tax is ₹1,000."


# ------------------------------------------------------------ the calculators read these figures

class TestCalculatorsUseTheRules:
    """Tests for calculators use the rules."""
    def test_fpwm(self):
        """Test fpwm."""
        from modules.pluto import fpwm
        it = R.RULES["income_tax"]
        assert fpwm.CESS == it["cess"]
        assert fpwm._NEW_SLABS == R.slabs(it["new_regime"]["slabs"])
        assert fpwm._REBATE["new"] == (it["new_regime"]["rebate_limit"], it["new_regime"]["rebate_max"])
        assert fpwm._SURCHARGE_NEW_CAP == it["surcharge"]["new_regime_cap"]

    def test_wealth(self):
        """Test wealth."""
        from modules.pluto import wealth
        cg = R.RULES["capital_gains"]
        assert (wealth.STCG_RATE, wealth.LTCG_RATE, wealth.LTCG_EXEMPT) == (
            cg["equity"]["stcg_rate"], cg["equity"]["ltcg_rate"], cg["equity"]["ltcg_exemption"])
        assert wealth.CII == {int(k): int(v) for k, v in cg["cii"].items()}
        assert wealth.LIMIT_80C == R.RULES["deductions"]["limit_80c"]

    def test_everyday(self):
        """Test everyday."""
        from modules.pluto import everyday
        sch = R.RULES["schemes"]
        assert everyday.GRATUITY_EXEMPT == sch["gratuity"]["exempt_limit"]
        assert everyday.EPF_DEFAULT_RATE == sch["epf"]["default_rate"]
        assert everyday.ADVANCE_TAX_MIN == R.RULES["advance_tax"]["minimum"]

    def test_advance_tax_dates_come_from_the_instalment_table(self):
        """Check that advance tax dates come from the instalment table."""
        from modules.pluto import everyday
        r = everyday.advance_tax(100_000, 0, date(2026, 5, 1))
        assert [x["due"] for x in r["schedule"]] == [date(2026, 6, 15), date(2026, 9, 15), date(2026, 12, 15), date(2027, 3, 15)]
        assert [round(x["amount"]) for x in r["schedule"]] == [15_000, 30_000, 30_000, 25_000]

    def test_tax_handlers_carry_the_review_note(self):
        """Check that tax handlers carry the review note."""
        from modules.pluto import everyday, fpwm, wealth
        wrapped = [fpwm.FPWMManager.tax_regime, wealth.WealthManager.hra_exemption, wealth.WealthManager.capital_gains_tax,
                   wealth.WealthManager.tax_saving_headroom, wealth.WealthManager.capital_gains_other,
                   wealth.WealthManager.esop_tax, everyday.EverydayManager.ctc_to_inhand, everyday.EverydayManager.gratuity,
                   everyday.EverydayManager.epf_calc, everyday.EverydayManager.advance_tax]
        assert all(hasattr(m, "__wrapped__") for m in wrapped)
