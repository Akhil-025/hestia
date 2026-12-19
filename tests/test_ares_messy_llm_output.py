"""Ares with the kinds of JSON local models actually return: strings where lists were asked for, bare names
where objects were asked for, "3 days" for a number. Every intent used to crash or print a bullet per character."""
from tests.port_fakes import memory_ports
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from test_ares import FakeMemory  # noqa: E402
from modules.ares.engine import AresEngine, _as_days, _as_str_list  # noqa: E402

CASES = [
    ("strategic_plan", {"goal": "Ship v1", "steps": "Write the spec, then build it\nTest it", "risks": "scope creep",
                        "first_milestone": {"description": "spec done", "due_days": "3 days"}},
     ["1. Write the spec, then build it", "2. Test it", "• scope creep", "spec done (due in 3 days)"]),
    ("strategic_plan", {"goal": "x", "steps": ["a", "b"], "first_milestone": "draft the spec"},
     ["draft the spec (due in 3 days)"]),
    ("competitive_analysis", {"position_summary": "ok", "competitors": "Acme\nGlobex", "differentiation": "price"},
     ["COMPETITOR: Acme", "COMPETITOR: Globex"]),
    ("competitive_analysis", {"competitors": [{"name": "Acme", "strengths": "cheap", "vulnerabilities": ["slow"]},
                                              "Globex"]},
     ["+ cheap", "- slow", "COMPETITOR: Globex"]),
    ("contingency_plan", {"primary_assumption": "funding", "trigger_conditions": "runway < 3 months",
                          "fallback_steps": "cut costs; pause hiring"},
     ["• runway < 3 months", "1. cut costs", "2. pause hiring"]),
    ("swot_analysis", {"strengths": "fast team", "weaknesses": [], "opportunities": "AI", "threats": None},
     ["fast team", "AI"]),
    ("decision_support", {"recommendation": "A", "options_analysis": ["Option A", {"option": "B", "pros": "cheap"}],
                          "key_factors": "cost"},
     ["OPTION: Option A", "+ cheap", "• cost"]),
    ("premortem_analysis", {"failure_causes": "ran out of money"}, ["ran out of money"]),
    ("analyse_risk", {"risks": ["vendor lock-in"]}, ["RISK: vendor lock-in"]),
]


@pytest.mark.parametrize("intent,payload,expected", CASES)
def test_messy_output_is_formatted_not_crashed(intent, payload, expected, tmp_path):
    """Check that messy output is formatted not crashed.

    Args:
        intent: Intent name.
        payload: Request or event payload.
        expected: The expected.
        tmp_path: Pytest fixture giving a temporary directory.
    """
    class LLM:
        """LLM."""
        def generate(self, prompt, fmt=None, options=None, **k):
            """Stand-in for ``generate`` used by this test.

            Args:
                prompt: Prompt sent to the language model.
                fmt: The fmt. Optional.
                options: Settings. Optional.
                **k: Extra keyword arguments, passed through.

            Returns:
                The generated result.
            """
            return json.dumps(payload)

    eng = AresEngine(memory=FakeMemory(), ollama_cfg={}, llm=LLM(), db_path=str(tmp_path / "ares.db"))
    memory_ports(eng, FakeMemory())
    entities = {"topic": "my startup", "options": "Option A, B"}
    r = eng.handle(intent, entities, {"raw_query": "help with my startup: Option A or B"})
    assert r["confidence"] >= 0.9, r["response"]
    for bit in expected:
        assert bit in r["response"], (bit, r["response"])
    assert "• r\n" not in r["response"]                 # no bullet-per-character


def test_helpers():
    """Test helpers."""
    assert _as_str_list("- one\n2) two; three") == ["one", "two", "three"]
    assert _as_str_list(["a", {"x": "b", "y": "c"}, "", None]) == ["a", "b, c"]
    assert _as_str_list(None) == [] and _as_str_list(7) == ["7"]
    assert _as_days("about 10 days") == 10 and _as_days("soon") == 3 and _as_days(9999) == 365 and _as_days(0) == 1
