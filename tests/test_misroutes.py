"""Requests a small model sent to the wrong ability: its real wrong answers are fed through the whole of understand()."""
import json

import pytest

from core.nlu import HestiaNLU


def understand(text, model_says):
    nlu = HestiaNLU(model="none", prompt_mode="retrieval", max_attempts=1, classifier_first_threshold=1.1)
    reply = json.dumps({"intent": model_says, "entities": {}, "confidence": 0.95, "response": ""})
    nlu._health_check = lambda *a: True                       # Ollama needn't run for this
    nlu._call_ollama_provider = lambda provider, prompt: reply
    return nlu.understand(text)["intent"]


@pytest.mark.parametrize("text, wrong, right", [
    ("in one sentence, why is the sky blue", "metis_summarize_text", "chat"),
    ("say hello in five words", "orpheus_log_words", "chat"),
    ("check pluto health", "pluto_beneish_m", "system_health"),
    ("pluto health check", "pluto_financial_health", "system_health"),
    ("show athena module status", "athena_status", "system_health"),
])
def test_the_misrouted_requests(text, wrong, right):
    assert understand(text, wrong) == right


@pytest.mark.parametrize("text, intent", [
    ("put this in one sentence: the meeting moved to Friday because the hall is being painted", "metis_summarize_text"),
    ("sum this up for me, the meeting moved to Friday", "metis_summarize_text"),
    ("I wrote 500 words today", "orpheus_log_words"),
    ("750 words this morning", "orpheus_log_words"),
    ("log 300 words", "orpheus_log_words"),
])
def test_real_requests_keep_their_ability(text, intent):
    assert understand(text, intent) == intent


def test_no_example_phrase_is_taken_away():
    """Whatever the examples teach for these two abilities is still allowed."""
    import yaml

    from core.slot_extract import guard_unasked_intent

    rows = []
    for path in ("config/nlu_examples.yaml", "config/nlu_examples_extra.yaml", "tests/golden/eval_set.yaml"):
        data = yaml.safe_load(open(path, encoding="utf-8"))
        rows += data if isinstance(data, list) else next((v for v in data.values() if isinstance(v, list)), [])
    lost = [(r.get("utterance") or r.get("text"), r["intent"]) for r in rows
            if isinstance(r, dict) and r.get("intent") in ("metis_summarize_text", "orpheus_log_words")
            and guard_unasked_intent(r["intent"], r.get("utterance") or r.get("text") or "") != r["intent"]]
    assert not lost


@pytest.mark.parametrize("wrong", ["metis_summarize_text", "orpheus_log_words", "orpheus_speak_as", "take_note"])
@pytest.mark.parametrize("text", ["say hello in five words", "say something kind in 10 words or less",
                                  "in one sentence, why is the sky blue"])
def test_a_length_alone_picks_no_ability(text, wrong):
    """The model's choice varies from run to run, so it isn't asked at all."""
    assert understand(text, wrong) == "chat"


@pytest.mark.parametrize("text", ["in one sentence, what is on my calendar", "say this in five words: the hall is shut",
                                  "in one sentence, why did that fail"])
def test_requests_about_your_own_things_are_still_routed(text):
    assert understand(text, "get_notes") != "chat"
