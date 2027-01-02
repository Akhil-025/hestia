"""Hestia helps the model on the internet: she prepares the question, lends it her calculators and searches, and checks what it says."""
from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest

from core import aide, api_hub as hub, cloud_gate, free_models, request_origin
from core.skills import classify
from modules.hecate.intent_registry import risk_for
from modules.hestia.core_module import CoreModule
from tests.test_cloud_gate import net  # noqa: F401  (the fixture with three services)


@pytest.fixture
def model(net, monkeypatch):  # noqa: F811
    """A model that gives the answers in ``say`` one after the other; ``got`` holds what it was sent.

    Args:
        net: The three services.
        monkeypatch: Pytest fixture for patching attributes and environment variables.

    Returns:
        ``say``, ``got`` and ``ran``, the abilities that were used.
    """
    m = NS(say=[], got=[], ran=[])

    def send(method, url, **k):
        """Answer a request.

        Args:
            method: Unused.
            url: Unused.
            **k: Holds the body.

        Returns:
            The response.
        """
        m.got.append(k["json"]["messages"][0]["content"])
        doc = {"choices": [{"message": {"content": m.say.pop(0) if m.say else "Fine."}}]}
        return NS(status_code=200, json=lambda: doc, text="x", content=b"x", headers={})
    monkeypatch.setattr(hub, "sender", send)
    monkeypatch.setattr(aide, "run", lambda i, t: (m.ran.append(i), {"hephaestus_fluid_state": "The enthalpy is 2828.3 kJ/kg (gas).", "pluto_share_price": "TCS: ₹4,000.00."}.get(i, "I can't reach it."))[1])
    monkeypatch.setattr(aide, "web", lambda q, since: [{"title": "New chief", "url": "https://www.paper.example/a", "snippet": "Anna Berg took over.", "date": "2026-12-30"}])
    aide.forget()
    yield m
    aide.forget()


def chat(text):
    """Ask as in a talk, as the next request.

    Args:
        text: The words.

    Returns:
        The whole response.
    """
    request_origin.remember_typed(text)
    llm = NS(seen=[], generate=lambda p, *a, **k: (llm.seen.append(p), "here")[1])
    r = CoreModule(memory=NS(personal_context=lambda q: "The user is Rohan Pillai."), ollama_cfg={}, llm=llm)._chat(text)
    return {**r, "local": llm.seen}


def test_the_model_uses_hestias_calculators(model):
    """It asks, she works it out, and the exact value is in its second task."""
    model.say = ["HESTIA: enthalpy of steam at 200 C and 10 bar", "It is about 2828 kJ/kg, because the steam is superheated."]
    r = chat("what is the enthalpy of steam entering a turbine at 200 C and 10 bar")
    assert "2828" in r["response"] and r["data"]["helped"] == ["fluid state"] and model.ran == ["hephaestus_fluid_state"]
    assert "2828.3 kJ/kg" in model.got[1] and "engineer" in model.got[0] and "Today is" in model.got[0]


def test_only_abilities_that_read_public_facts_can_be_asked_for(model):
    """A model, or a page that it read, can't reach mail, files or anything that changes something."""
    model.say = ["HESTIA: check my email\nHESTIA: shut down the laptop\nHESTIA: how much did I spend this month", "Done."]
    chat("why do ball bearings fail early")
    assert model.ran == []
    for intent, example in aide.TOOLS.items():
        assert risk_for(intent) == "READ" and classify(example) == intent, intent


def test_what_is_new_is_looked_up_first(model):
    """The question about today goes out with today's facts, and the sites are named."""
    model.say = ["Anna Berg."]
    r = chat("who is the CEO of the company Siemens Energy")
    assert "Anna Berg took over" in model.got[0] and "paper.example" in r["response"] and len(model.got) == 1


def test_wrong_sums_are_corrected(model):
    """The model gets its slip back; when it stays wrong, the right value is added."""
    model.say = ["The area is 20 × 30 = 500 mm².", "The area is 20 × 30 = 600 mm²."]
    assert chat("how do I find the area of a rectangular bar")["response"] == "The area is 20 × 30 = 600 mm²." and "should be 600" in model.got[1]
    model.say = ["So 20 × 30 = 500.", "So 20 × 30 = 500."]
    assert "should be 600" in chat("how do I find the area of a flat bar")["response"]


@pytest.mark.parametrize("text, wrong", [
    ("5 + 7 = 12", 0), ("5 + 7 = 13", 1), ("3.14 × 10^2 = 314", 0), ("2 × 10^5 × 3 = 6 × 10^5", 0), ("100 / 3 = 33.3", 0), ("100 / 3 ≈ 33", 0), ("1,200 × 12 = 14,400", 0), ("1,200 × 12 = 13,400", 1),
    ("5 kN × 3 m = 15 kNm", 0), ("x^2 + 3 × 4 = 12", 0), ("from 10 - 20 = ok", 0), ("2 + 2 = 4 × 1", 0), ("(3 + 4) × 2 = 14", 0), ("8 / 0 = 1", 0), ("σ = 5000 / 78.5 = 63.7 MPa", 0), ("10 − 4 = 6", 0), ("7 * 8 = 54", 1),
])
def test_only_real_slips_count(text, wrong):
    """Rounding, powers of ten and units are no mistakes.

    Args:
        text: Part of an answer.
        wrong: How many slips it holds.
    """
    assert len(aide.wrong_sums(text)) == wrong


def test_a_follow_up_leans_only_on_the_last_answer_from_outside(model):
    """Directly after it, yes; after something else, from another person, or about you, no."""
    model.say = ["Steel lasts longer.", "Aluminium is lighter."]
    chat("why is steel used for springs")
    assert chat("and for aluminium?")["response"] == "Aluminium is lighter." and "why is steel used for springs" in model.got[1] and "Steel lasts longer." in model.got[1]
    request_origin.remember_typed("what's on my calendar")                        # another request in between
    n = len(model.got)
    assert chat("and for copper?")["response"] == "here" and len(model.got) == n
    chat("why is steel used for springs")
    n = len(model.got)
    for private in ("and what about my salary?", "and for Priya?", "what about my brother?"):
        assert chat(private)["response"] == "here", private
        chat("why is steel used for springs")
    assert not any("salary" in g or "Priya" in g for g in model.got)


def test_nothing_of_yours_comes_in_through_the_help(model, monkeypatch):
    """A result, an example of the menu, and a rule that hold something of yours are left out; the question still goes.

    Args:
        model: The pretended model.
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    monkeypatch.setattr(cloud_gate, "known", lambda: {"India", "Anna Berg"})
    cloud_gate.refresh()
    model.say = ["I don't know."]
    chat("who is the CEO of the company Siemens Energy")
    assert len(model.got) == 1 and "Anna Berg" not in model.got[0] and "India" not in model.got[0]
    aide.answer("why do ball bearings fail", rules="- Put the number first\n- Never mention my brother\n- Write to Priya politely")
    assert "Put the number first" in model.got[-1] and "brother" not in model.got[-1] and "Priya" not in model.got[-1]
    assert aide.harmless("numpy 2.6.0. You have 2.4.6 here. It needs Python 3.12.") == "numpy 2.6.0. It needs Python 3.12."


def test_what_you_agreed_to_goes_to_one_receiver(model):
    """Private text that you allowed isn't searched for, and no menu invites more."""
    aide.answer("write to asha@example.com what is new today", agreed=True)
    assert "HESTIA" not in model.got[0] and "Anna Berg" not in model.got[0]


def test_what_was_found_helps_the_model_here_too(net, monkeypatch):  # noqa: F811
    """When no service answers, the one on this computer gets the facts.

    Args:
        net: The three services.
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    net.down.update(groq=429, googleapis=500, openrouter=503)
    monkeypatch.setattr(aide, "web", lambda q, since: [{"title": "New chief", "url": "https://paper.example/a", "snippet": "Anna Berg took over."}])
    r = chat("who is the CEO of the company Siemens Energy")
    assert r["response"] == "here" and "Anna Berg took over" in r["local"][0]


@pytest.mark.parametrize("text, goes", [("how do I calculate the area of a circle", True), ("how can I install numpy on windows", True), ("how do I calculate my salary after tax", False), ("how do I use this to win her back", False),
                                        ("how do I get over a breakup", False), ("how do I cook dinner for my wife", False)])
def test_a_how_to_goes_out_only_when_anybody_could_ask_it(net, text, goes):  # noqa: F811
    """ "I" alone tells nothing about you; the rest of the sentence may.

    Args:
        net: The three services.
        text: The question.
        goes: Whether it may leave.
    """
    assert (cloud_gate.stays(text) == "") is goes


def test_answers_can_be_read_aloud():
    """Formula marks go, code and prices stay."""
    assert aide.plain(r"## Stress" "\n" r"\( \sigma = \frac{F}{A} \) is **simple**.") == "Stress\n σ = (F)/(A)  is simple."
    assert aide.plain("The force $F$ is $F = m a$.") == "The force F is F = m a."
    assert aide.plain("It costs $5 and then $7.") == "It costs $5 and then $7."
    assert aide.plain("```python\n# **kw\n```") == "```python\n# **kw\n```"
    long = "This is a full sentence. " * 20
    assert aide._whole(long + "And this one is cut o").endswith("sentence.")


def test_a_slow_look_up_is_left_behind(monkeypatch):
    """The answer doesn't wait for it.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    import threading
    hold = threading.Event()
    monkeypatch.setattr(aide, "_WAIT", 0.1)
    monkeypatch.setattr(aide, "web", lambda q, since: hold.wait(5))
    assert aide.fetch(["search the web for x y"])[0][2] == ""
    hold.set()
