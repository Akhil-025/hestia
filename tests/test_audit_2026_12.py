"""Regressions for the defects found in the December 2026 audit."""
import pytest

from modules.hephaestus import mathlab


@pytest.mark.parametrize("text", ["9**(1*9**9**9)", "9**(-(9**99))", "((9**400)**400)**400", "x**(9**9*9**9)", "2**(500*500)"])
def test_number_towers_are_refused_before_anything_computes_them(text):
    with pytest.raises(ValueError, match="too large|Towers"):
        mathlab.check(text)


@pytest.mark.parametrize("text", ["2**10", "x**2", "exp(-x**2/2)", "10**300", "(x+1)**(1/3)", "2**-3", "1/0"])
def test_ordinary_powers_are_still_read(text):
    mathlab.check(text)


def test_a_refused_note_is_not_listed_as_a_note():
    from modules.hestia.core_module import CoreModule

    class Db:
        def get_by_intent(self, intent, n):
            said = ("Note saved: buy milk", 'Everything is stopped. Say "resume Hestia" to let me act again.',
                    "I'm not changing anything until the rules in the config are right: x.", "What would you like me to note down?")
            return [{"query": f"add a note {i}", "response": r, "intent": intent} for i, r in enumerate(said)]

    core = CoreModule.__new__(CoreModule)
    core._memory = type("M", (), {"db": Db()})()
    assert core._get_notes()["response"] == "Your notes:\n- buy milk"


def test_pages_cannot_be_framed_by_another_site():
    from unittest.mock import MagicMock

    from web_ui import HestiaWebUI

    client = HestiaWebUI(memory=MagicMock(), process_fn=MagicMock()).app.test_client()
    headers = client.get("/api/auth/status", headers={"Host": "127.0.0.1"}).headers
    assert headers["X-Frame-Options"] == "SAMEORIGIN"
    assert headers["X-Content-Type-Options"] == "nosniff"
