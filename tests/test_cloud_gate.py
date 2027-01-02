"""Nothing about you goes to a language model on the internet, and when one of them gives out the next one, and at last the one here, answers."""
import json
from types import SimpleNamespace as NS

import pytest

from core import api_hub as hub
from core import book as books
from core import cloud_gate, creative, free_models
from core.skills import load
from modules.hestia.core_module import CoreModule

FACTS = [("user_name", "Rohan Pillai"), ("favourite_colour", "blue"), ("guide", "Dr Meera Kulkarni"), ("thesis_topic", "graded flow field stack"), ("college", "Walchand")]


@pytest.fixture
def net(tmp_path, monkeypatch):
    """Three services with keys. ``net.down`` holds those that refuse; ``net.out`` everything that left."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(books, "_open", {})
    monkeypatch.setattr(creative, "_config", {})
    monkeypatch.setattr(hub, "_minute", {})
    for s in hub.SERVICES:
        for e in s.env:
            monkeypatch.delenv(e, raising=False)
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(k, "k" * 24)
    hub.configure({}, None, str(tmp_path / "usage.json"))
    hub._cache.clear()
    free_models.configure({"enabled": True, "order": ["groq", "gemini", "openrouter"]})
    monkeypatch.setattr(cloud_gate, "known", lambda: cloud_gate.phrases(FACTS, ["Asha Deshmukh"]))
    cloud_gate.refresh()
    n = NS(out=[], down={})

    def send(method, url, **k):
        name = next((w for w in ("groq", "googleapis", "openrouter", "pollinations") if w in url), url)
        n.out.append((name, json.dumps(k.get("json"), ensure_ascii=False)))
        code = n.down.get(name, 200)
        doc = {"choices": [{"message": {"content": f"said {name}"}}]}
        return NS(status_code=code, json=lambda: doc, text="x", content=b"x", headers={})
    monkeypatch.setattr(hub, "sender", send)
    yield n
    free_models.configure(None)
    cloud_gate.refresh()


def chat(text):
    """Ask as in a talk; the model on this computer says "here"."""
    llm = NS(generate=lambda p, *a, **k: "here", generate_stream=lambda p, *a, **k: iter(["here"]))
    mem = NS(personal_context=lambda q: "The user is Rohan Pillai and owes 5000.")
    return CoreModule(memory=mem, ollama_cfg={}, llm=llm)._chat(text)["response"]


@pytest.mark.parametrize("text", ["why do ball bearings fail", "explain entropy to me in simple words", "what is FEM and how does it work", "compare steel and aluminium for a bike frame", "can you please tell me how a heat pump works", "why is the sky blue"])
def test_questions_about_the_world_go_out_alone(net, text):
    assert chat(text) == "said groq"
    sent = net.out[0][1]
    assert text in sent and "Rohan" not in sent and "owes" not in sent and "Hestia" not in sent


@pytest.mark.parametrize("text", [
    "why is my salary so low", "what should i do about the noise at home", "how do I tell my mother", "why is Asha angry", "explain what rohan pillai studies", "what is wrong with a graded flow field stack design",
    "who is Dr Meera Kulkarni", "is Walchand a good college", "what is the PAN ABCDE1234F for", "why did the call from 98765 43210 fail", "explain the text in C:\\Users\\pilla\\thesis.docx", "what does report.pdf say", "why does a@b.com bounce",
    "what is 192.168.1.20", "how does it work", "what about steel", "explain that", "why does password: hunter22 fail", "what are symptoms of depression", "hello", "mujhe entropy samjhao", "who can see rohan@okaxis"])
def test_what_is_yours_stays_here(net, text):
    assert chat(text) == "here" and net.out == []


def test_the_next_one_takes_over_and_at_last_the_one_here(net):
    net.down = {"groq": 429}
    assert chat("why do ball bearings fail") == "said googleapis"
    net.out.clear()
    assert chat("why do gears wear out quickly") == "said googleapis" and [n for n, _ in net.out] == ["googleapis"]          # the first one rests, so nobody waits for it
    net.down = {"googleapis": 503}
    assert chat("why do belts slip on pulleys") == "said openrouter"
    net.down = {"openrouter": 500}
    assert chat("why do chains stretch over time") == "here"
    net.out.clear()
    assert chat("why do springs lose their force") == "here" and net.out == []


def test_a_broken_answer_or_no_internet_ends_here(net, monkeypatch):
    monkeypatch.setattr(hub, "sender", lambda *a, **k: (_ for _ in ()).throw(hub.requests.ConnectionError("x")))
    assert chat("why do ball bearings fail") == "here"


def test_without_a_switch_or_key_nothing_changes(net, monkeypatch):
    free_models.configure({})
    assert chat("why do ball bearings fail") == "here"
    free_models.configure({"enabled": True})
    for k in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(k)
    assert chat("why do ball bearings fail") == "here" and net.out == []


def test_if_what_is_known_can_not_be_read_nothing_goes_out(net, monkeypatch):
    def broken():
        raise OSError("locked")
    monkeypatch.setattr(cloud_gate, "known", broken)
    cloud_gate.refresh()
    assert chat("why do ball bearings fail") == "here"
    with pytest.raises(free_models.Private):
        free_models.ask("why do ball bearings fail")
    assert net.out == []


def test_context_of_other_modules_never_streams_out(net):
    core = CoreModule(memory=None, ollama_cfg={}, llm=NS(generate_stream=lambda p, *a, **k: iter(["here"])))
    assert list(core.stream_chat("why do ball bearings fail", "Pluto: 5000 left")) == ["here"] and net.out == []
    assert list(core.stream_chat("why do ball bearings fail")) == ["said groq"]


def test_the_door_refuses_whoever_asks(net):
    with pytest.raises(free_models.Private, match="know about you"):
        free_models.ask("write a poem for Asha Deshmukh")
    from core.model_router import ModelRouter
    paid = ModelRouter({"cloud": {"enabled": True, "key": "k", "url": "https://x.example", "model": "m", "dollars_per_month": 5}}, {}, local=lambda *a, **k: "here", opener=lambda *a, **k: pytest.fail("left"))
    assert paid.ask("Explain step by step why Asha Deshmukh is late", private=False) == "here"
    assert net.out == []


def test_texts_about_you_are_written_here(net, monkeypatch):
    monkeypatch.setattr(creative, "local", lambda p, j: "written here")
    assert creative.write("A poem for my mother's birthday")[0] == "written here" and creative.write("A story about Rohan Pillai")[0] == "written here" and net.out == []
    assert creative.write("A story about a lighthouse")[0] == "said groq"


def ask(text, **more):
    s = load("hestia")
    hit = s.match(text)
    return s.handle(None, hit[0].intent, {"raw_query": text, **more})


def test_asking_the_cloud_by_name_shows_private_text_first(net):
    r = ask("ask the cloud why my boss Asha Deshmukh is angry")
    assert r["needs_confirmation"] and "Asha Deshmukh" in r["response"] and net.out == []
    done = load("hestia").handle(None, r["confirm_intent"], {**r["confirm_entities"], "raw_query": ""})
    assert "said groq" in done["response"] and len(net.out) == 1
    assert "said googleapis" in ask("ask gemini why bearings fail")["response"]


def test_the_switch_and_the_record(net):
    chat("why do ball bearings fail")
    assert "why do ball bearings fail" in ask("what did you send to the cloud")["response"]
    assert ask("switch the cloud off")["data"]["on"] is False
    net.out.clear()
    assert chat("why do gears wear out quickly") == "here" and "switched the cloud off" in ask("ask the cloud why bearings fail")["response"] and net.out == []
    assert ask("turn on the cloud")["data"]["services"][0] == "Groq" and chat("why do gears wear out quickly") == "said groq"


def test_common_words_of_yours_do_not_block_the_world():
    p = {x.lower() for x in cloud_gate.phrases(FACTS)}
    assert "blue" not in p and "rohan" in p and "walchand" in p and "graded flow field stack" in p


def test_your_config_and_names_are_wired():
    import yaml
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    free = yaml.safe_load((root / "config/laptop_config.yaml").read_text(encoding="utf-8"))["models"]["free"]
    assert free["enabled"] is True and free["order"] == ["groq", "gemini", "openrouter"]
    from main import Hestia
    source = (root / "main.py").read_text(encoding="utf-8")
    assert "self.memory." not in source and "self.mnemosyne = " in source                # the wrong name kept every free service unused
    me = NS(mnemosyne=NS(db=NS(get_all_facts=lambda limit, offset: [{"key": "user_name", "value": "Rohan Pillai"}]), _knowledge_store=lambda: NS(people=lambda: [{"name": "Asha"}])), config={"hermes": {"contacts": {"Priya": "p@x.example"}}})
    got = Hestia._about_you(me)
    assert {"Rohan Pillai", "Pillai", "Asha", "Priya", "p@x.example"} <= got


@pytest.mark.parametrize("service,url,body", [
    ("pollinations", "https://image.pollinations.ai/prompt/a%20portrait%20of%20Asha%20Deshmukh", None),
    ("gemini", "https://generativelanguage.googleapis.com/v1beta/models/x:generateContent", {"contents": [{"parts": [{"text": "Say it like a king: Rohan Pillai wins"}]}]}),
    ("groq", "https://api.groq.com/openai/v1/audio/speech", {"model": "m", "input": "call me on 98765 43210"})])
def test_painters_and_speakers_are_behind_the_same_door(net, service, url, body):
    with pytest.raises(ValueError, match="I didn't send that"):
        hub.get(service, url, body=body, ttl=0)
    assert net.out == []


def test_a_voice_on_the_internet_never_reads_what_is_yours(net, tmp_path, monkeypatch):
    import sys
    from modules.orpheus import voices
    monkeypatch.setitem(sys.modules, "edge_tts", NS(Communicate=lambda *a, **k: pytest.fail("left")))
    with pytest.raises(ValueError, match="I didn't send that"):
        voices._edge("Good morning Rohan Pillai", voices.ACTORS["narrator"], "english", tmp_path / "x.mp3")
