"""
tests/test_fast_voice.py

What makes Hestia feel quick: knowing when you have finished, the natural voice, "On it", Hindi and English, the model that stays
loaded, and the big screen with a figure for every god. No real model, voice or microphone is used.
"""
import re
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from core import ack, devanagari, kokoro_voice, live_voice, ollama_client, turn_end
from core.web_live import LiveHub
from scripts import fast_mode

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- when you have finished
def _frames_until_over(sure, wait_ms=990):
    """How long the pause gets.

    Args:
        sure: What the judge says each time.
        wait_ms: The usual pause. Defaults to ``990``.

    Returns:
        Milliseconds of silence.
    """
    ear = turn_end.Listener(30, wait_ms, judge=lambda audio: sure)
    return next(n * 30 for n in range(1, 200) if ear.over(n, lambda: np.zeros(16000)))


def test_a_finished_sentence_ends_early_and_half_a_sentence_gets_time():
    """The pause depends on how the sentence sounds."""
    assert _frames_until_over(0.95) == 210 and _frames_until_over(0.7) == 420 and _frames_until_over(0.5) == 690
    assert _frames_until_over(0.05) > 1400
    assert _frames_until_over(None) == 1020                                  # it can't judge: as before


def test_talking_on_starts_the_pause_again():
    """A pause in the middle isn't added to the next."""
    asked = []
    ear = turn_end.Listener(30, 990, judge=lambda a: asked.append(1) or 0.1)
    for n in range(1, 20):
        assert not ear.over(n, lambda: np.zeros(10))
    assert not ear.over(0, None)
    before = len(asked)
    assert not ear.over(7, lambda: np.zeros(10)) and len(asked) == before + 1


@pytest.mark.parametrize("text,yes", [("remind me to", True), ("log 500 rupees for", True), ("mujhe kal subah ko", True), ("turn the light on", False),
                                      ("what is the time", False), ("who is it for", False), ("add milk", False), ("", False)])
def test_words_that_hang(text, yes):
    """Some words can't end a request.

    Args:
        text: What was heard.
        yes: Whether more must follow.
    """
    assert bool(turn_end.hanging(text)) is yes


def test_the_judge_really_runs():
    """The model is in the repository and gives a number between 0 and 1; too short a sound gives none."""
    pytest.importorskip("onnxruntime")
    assert turn_end.features(np.random.default_rng(0).normal(size=16000) * .1).shape == (80, 800)
    v = turn_end.finished(np.sin(np.arange(16000) / 20).astype(np.float32) * 0.2)
    assert v is not None and 0 <= v <= 1 and turn_end.finished(np.zeros(100)) is None


# ---------------------------------------------------------------- Hindi in Latin letters
@pytest.mark.parametrize("hindi,latin", [("कल सुबह सात बजे याद दिलाना", "kal subah 7 baje yaad dilana"), ("मुझे ५०० रुपये", "mujhe 500 rupaye"),
                                         ("plain English stays", "plain English stays"), ("", "")])
def test_hindi_is_written_the_way_you_type_it(hindi, latin):
    """The rest of Hestia understands Hinglish in Latin letters.

    Args:
        hindi: What Whisper writes.
        latin: What Hestia gets.
    """
    assert devanagari.romanise(hindi) == latin


def test_nothing_in_hindi_letters_is_left():
    """Every letter has a way to be written."""
    assert not re.search(r"[\u0904-\u0939\u0958-\u096f]", devanagari.romanise("मैंने आज दूध पर पचास रुपये खर्च किए और क्षमा ज्ञान श्रीमान ऋषि ड़ ढ़"))


# ---------------------------------------------------------------- the voice
class Engine:
    """Speaks a tone, one second for ten letters."""

    def __init__(self, slow=0.0):
        """Remember what was said.

        Args:
            slow: Seconds that every sentence takes. Defaults to ``0.0``.
        """
        self.said, self.slow = [], slow

    def create(self, text, voice, speed, lang):
        """Make a sound.

        Args:
            text: The words.
            voice: The voice.
            speed: How fast.
            lang: The language.

        Returns:
            Samples and their rate.
        """
        self.said.append((text, voice, lang))
        time.sleep(self.slow)
        return np.full(max(2400, len(text) * 2400), 0.1, dtype=np.float32), 24000


def test_a_long_sentence_begins_early():
    """The first part is short, nothing is lost, and a short one stays whole."""
    long = "You spent 1,000 rupees on food this month, in two entries, one for lunch and one for dinner."
    first, rest = kokoro_voice.pieces(long)
    assert len(first) < 60 and f"{first} {rest}" == long
    assert kokoro_voice.pieces("Reminder set.") == ["Reminder set."] and kokoro_voice.pieces("  ") == []


def test_the_voice_keeps_short_words_and_speaks_hindi():
    """Short words are made once; Hindi letters get the Hindi voice."""
    e = Engine()
    v = kokoro_voice.KokoroVoice(engine=e)
    a, b = v.wav("On it."), v.wav("On it.")
    assert a == b and a[:4] == b"RIFF" and len(e.said) == 1
    v.wav("नमस्ते")
    assert e.said[-1][1:] == ("hf_alpha", "hi")


def test_a_ready_word_does_not_wait_for_a_long_sentence():
    """ "On it" comes at once while a sentence is being made."""
    e = Engine()
    v = kokoro_voice.KokoroVoice(engine=e)
    v.wav("On it.")
    e.slow = 1.0
    v.prepare("This one takes a second.")
    time.sleep(0.1)
    t0 = time.monotonic()
    v._make(v._key("On it.", None, 1.0))
    assert time.monotonic() - t0 < 0.3


def test_a_changed_download_is_thrown_away(tmp_path, monkeypatch):
    """Only exactly the known files are used.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    import requests

    class Reply:
        """A wrong file."""
        def __enter__(self):
            """Open it.

            Returns:
                Itself.
            """
            return self

        def __exit__(self, *a):
            """Close it.

            Args:
                *a: The failure, if any.
            """

        def raise_for_status(self):
            """All is well."""

        def iter_content(self, n):
            """The content.

            Args:
                n: How much at once.

            Returns:
                Blocks of bytes.
            """
            return [b"something else"]
    monkeypatch.setattr(requests, "get", lambda *a, **k: Reply())
    with pytest.raises(RuntimeError, match="deleted"):
        kokoro_voice.download(tmp_path, say=lambda s: None)
    assert list(tmp_path.iterdir()) == [] and not kokoro_voice.installed(tmp_path)


def _tts(monkeypatch, engine):
    """A TTS that speaks with a pretended Kokoro.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
        engine: The pretended engine.

    Returns:
        The TTS and what it played.
    """
    from core import tts as mod
    played = []
    out = MagicMock()
    out.write.side_effect = lambda b: played.append(len(b))
    monkeypatch.setattr(mod, "sd", SimpleNamespace(RawOutputStream=lambda **k: out))
    t = mod.HestiaTTS(engine="kokoro", kokoro=kokoro_voice.KokoroVoice(engine=engine))
    return t, played


def test_hestia_speaks_with_kokoro_and_reads_money_properly(monkeypatch):
    """No stars, links or rupee signs reach the voice.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    e = Engine()
    t, played = _tts(monkeypatch, e)
    t.speak("**Done.** You spent ₹1,000.00 on food.")
    t.wait_until_done()
    said = " ".join(x[0] for x in e.said)
    assert played and "You spent 1,000 rupees on food." in said and "*" not in said and "₹" not in said


def test_a_slow_computer_keeps_its_old_voice(monkeypatch):
    """A voice that would stutter isn't used.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    e = Engine()
    voice = kokoro_voice.KokoroVoice(engine=e)
    monkeypatch.setattr(voice, "warm_up", lambda: 0.4)
    from core import tts as mod
    t = mod.HestiaTTS(engine="kokoro", kokoro=voice)
    for _ in range(100):
        if t.engine != "kokoro":
            break
        time.sleep(0.02)
    assert t.engine == "pyttsx3"


@pytest.mark.parametrize("text,said", [("₹1,000.00", "1,000 rupees"), ("₹500.50 each", "500.50 rupees each"), ("₹1", "1 rupee"), ("₹2 lakh", "2 lakh rupees"), ("₹40 left", "40 rupees left")])
def test_money_aloud(text, said):
    """The unit comes after the number, and nobody says "point zero zero".

    Args:
        text: The words on screen.
        said: The words aloud.
    """
    assert live_voice.speech_text(text) == said


# ---------------------------------------------------------------- "On it"
def test_on_it_only_when_it_takes_long():
    """An answer that is there says nothing before; a late one does, once."""
    said = []
    quick = ack.Ack(said.append, 0.2)
    assert quick.off() is False
    slow = ack.Ack(said.append, 0.02)
    time.sleep(0.2)
    assert slow.off() is True and said == [slow.said] and slow.said in ack.WORDS
    assert ack.Ack(said.append, 0).off() is False
    time.sleep(0.2)
    assert len(said) == 1


def test_the_browser_hears_on_it_and_then_the_answer():
    """The same in the voice chat of the page, and the first sentence comes in parts."""
    def answer(text):
        """Think for a while.

        Args:
            text: The question.

        Yields:
            The answer.
        """
        time.sleep(0.7)
        yield "You spent ₹1,000.00 on food this month, in 2 entries: lunch ₹500.00, lunch ₹500.00."
    turn = live_voice.LiveTurn(answer, lambda s: b"RIFF" + s.encode(), acknowledge=0.2)
    ev = [e for e in turn.events("q") if e["t"] == "audio"]
    assert ev[0].get("ack") and [bool(e.get("ack")) for e in ev] == [True, False, False] and [e["seq"] for e in ev] == [0, 1, 2]
    assert ev[1]["text"] == "You spent ₹1,000.00 on food this month,"


# ---------------------------------------------------------------- hearing Hindi and English
def _ear(languages, **heard):
    """A speech recogniser with a pretended model.

    Args:
        languages: The languages you speak.
        **heard: How sure the model is of each language.

    Returns:
        The recogniser.
    """
    from core.stt import HestiaSTT
    s = HestiaSTT.__new__(HestiaSTT)
    s.languages, s.language, s.model, s.samplerate = languages, "auto", MagicMock(), 16000
    s.model.detect_language.return_value = ("x", 0.5, list(heard.items()))
    s.model.transcribe.return_value = ([SimpleNamespace(text=" कल सुबह")], None)
    return s


def test_only_your_languages_are_heard():
    """Urdu counts as Hindi, and Welsh isn't guessed."""
    a = np.zeros(16000, dtype=np.float32)
    assert _ear(["en", "hi"], cy=0.6, en=0.3, hi=0.1)._spoken(a) == "en"
    assert _ear(["en", "hi"], ur=0.6, en=0.3, hi=0.1)._spoken(a) == "hi"
    assert _ear([], en=1.0)._spoken(a) is None and _ear(["hi"])._spoken(a) == "hi"
    s = _ear(["en", "hi"], hi=0.9)
    a[4000:12000] = np.sin(np.arange(8000) * 0.1) * 0.3             # silence alone isn't read at all
    assert s._transcribe(a) == "kal subah" and s.model.transcribe.call_args.kwargs["language"] == "hi"


# ---------------------------------------------------------------- the model stays loaded
def test_the_model_stays_loaded_and_does_not_think_aloud(monkeypatch):
    """Every request says so; one that frees the memory isn't changed.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    monkeypatch.setattr(ollama_client, "KEEP_ALIVE", "24h")
    assert ollama_client.steady({"model": "m"}) == {"model": "m", "keep_alive": "24h", "think": False}
    assert ollama_client.steady({"keep_alive": 0})["keep_alive"] == 0
    monkeypatch.setattr(ollama_client, "KEEP_ALIVE", None)
    assert "keep_alive" not in ollama_client.steady({})


def _m(model, words, right):
    """A measurement.

    Args:
        model: The model.
        words: Its speed.
        right: How many requests it understood.

    Returns:
        What ``measure`` gives.
    """
    return {"model": model, "words": words, "first": 0.4, "on_card": 100, "right": right}


def test_a_faster_model_must_also_understand():
    """Speed alone isn't enough, and neither is a hair's breadth."""
    old = _m("mistral", 20, 11)
    assert fast_mode.better(old, _m("q", 45, 10))[0] and not fast_mode.better(old, _m("q", 45, 8))[0]
    assert not fast_mode.better(old, _m("q", 21, 12))[0] and not fast_mode.better(old, _m("q", None, None))[0]
    assert fast_mode.better(_m("mistral", None, None), _m("q", 9, 9))[0]


@pytest.fixture
def laptop(tmp_path, monkeypatch):
    """A laptop with a settings file, a pretended Ollama and a pretended voice.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        monkeypatch: Pytest fixture for patching attributes and environment variables.

    Returns:
        The settings file.
    """
    from core import gpu
    cfg = tmp_path / "laptop_config.yaml"
    shutil.copy(ROOT / "config" / "laptop_config.example.yaml", cfg)
    monkeypatch.setattr(fast_mode, "RESULTS", tmp_path / "data" / "fast_mode.json")
    monkeypatch.setattr(ollama_client, "KEEP_ALIVE", None)
    monkeypatch.setattr(gpu, "loaded", lambda h, p: [])
    monkeypatch.setattr(gpu, "free", lambda *a, **k: None)
    monkeypatch.setattr(fast_mode, "pull", lambda *a, **k: True)
    monkeypatch.setattr(fast_mode, "measure", lambda m, h, p, say=print: _m(m, 50 if m == fast_mode.MODEL else 18, 11))
    monkeypatch.setattr(kokoro_voice, "download", lambda *a, **k: None)
    monkeypatch.setattr(kokoro_voice, "KokoroVoice", lambda *a, **k: SimpleNamespace(warm_up=lambda: 3.0))
    return cfg


def test_fast_mode_changes_and_puts_back(laptop, capsys):
    """Measuring changes nothing; --apply changes seven settings and no comment; --undo gives the same file again.

    Args:
        laptop: The settings file.
        capsys: Pytest fixture that captures the output.
    """
    import yaml
    was = laptop.read_bytes()
    assert fast_mode.main(["--config", str(laptop)]) == 0 and laptop.read_bytes() == was
    assert fast_mode.main(["--config", str(laptop), "--apply"]) == 0
    c = yaml.safe_load(laptop.read_text(encoding="utf-8"))
    assert c["ollama"]["model"] == fast_mode.MODEL and c["ollama"]["keep_alive"] == "24h" and c["tts"]["engine"] == "kokoro"
    assert c["stt"]["model_size"] == "small" and c["stt"]["languages"] == ["en", "hi"]
    assert "2.8 times as fast" in capsys.readouterr().out
    assert fast_mode.main(["--config", str(laptop), "--undo"]) == 0 and laptop.read_bytes() == was
    assert fast_mode.main(["--config", str(laptop), "--undo"]) == 1


def test_undo_keeps_what_you_changed_since(laptop):
    """Only what the script changed is put back.

    Args:
        laptop: The settings file.
    """
    import yaml
    fast_mode.main(["--config", str(laptop), "--apply"])
    laptop.write_text(laptop.read_text(encoding="utf-8").replace("rate: 175", "rate: 190", 1), encoding="utf-8")
    assert fast_mode.main(["--config", str(laptop), "--undo"]) == 0
    c = yaml.safe_load(laptop.read_text(encoding="utf-8"))
    assert c["tts"]["rate"] == 190 and c["tts"]["engine"] == "pyttsx3" and c["ollama"]["model"] == "mistral" and c["stt"]["model_size"] == "base.en"


# ---------------------------------------------------------------- the big screen
def test_every_god_has_a_figure_and_a_colour_of_its_own():
    """A new module must get one too."""
    js = (ROOT / "static" / "gods.js").read_text(encoding="utf-8")
    who = {n: (c, s) for n, c, s in re.findall(r"(\w+): \['\w+', '(#[0-9a-f]{6})', '(\w+)'", js)}
    gods = {p.name for p in (ROOT / "modules").iterdir() if p.is_dir() and not p.name.startswith("_")}
    assert set(who) == gods
    assert len({c for c, _ in who.values()}) == len(gods) == len({s for _, s in who.values()})


def test_the_screen_hears_who_is_at_work():
    """The bus tells the open pages which god began, and how the voice stands."""
    class Bus:
        """A small event bus."""
        def __init__(self):
            """Nobody listens yet."""
            self.fns = {}

        def on(self, name, fn):
            """Listen.

            Args:
                name: The event.
                fn: Who listens.
            """
            self.fns[name] = fn

        def off(self, name, fn):
            """Stop.

            Args:
                name: The event.
                fn: Who listened.
            """
            self.fns.pop(name, None)
    hub, bus = LiveHub(), Bus()
    hub.attach_bus(bus)
    sent = []
    hub.publish = lambda type_, **k: sent.append((type_, k))
    bus.fns["at_work"]({"god": "pluto", "doing": "spending report", "on": True, "secret": "x"})
    bus.fns["at_work"]({"type": "voice", "state": "listening"})
    bus.fns["at_work"](None)
    assert sent[:2] == [("work", {"god": "pluto", "doing": "spending report", "on": True}), ("voice", {"state": "listening"})]
    hub.detach_bus()
    assert bus.fns == {}


def test_the_one_who_works_is_named_even_when_it_fails():
    """Whatever happens, the screen is told that the work ended."""
    from modules.hestia.orchestrator import HestiaOrchestrator
    o = HestiaOrchestrator.__new__(HestiaOrchestrator)
    told = []
    o.on_work = lambda *a: told.append(a)
    o._acts = MagicMock(side_effect=ValueError("no"))
    with pytest.raises(ValueError):
        o._act(None, "pluto", "pluto_spending_report", {}, None)
    assert [t[2] for t in told] == [True, False]
    o.on_work = MagicMock(side_effect=RuntimeError("page gone"))
    o._acts = MagicMock(return_value="fine")
    assert o._act(None, "pluto", "x", {}, None) == "fine"


def test_the_page_can_ask_whether_you_have_finished(monkeypatch):
    """A pause is judged by its sound; nothing or too much is refused.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    pytest.importorskip("flask")
    import io
    from web_ui import HestiaWebUI
    monkeypatch.setattr(turn_end, "finished", lambda a: 0.9)
    c = HestiaWebUI(memory=None, process_fn=lambda t: "x", stt=MagicMock()).app.test_client()
    wav = kokoro_voice.KokoroVoice(engine=Engine()).wav("hello")
    assert c.post("/api/voice/turn", data={"audio": (io.BytesIO(wav), "a.wav")}).json == {"sure": 0.9}
    assert c.post("/api/voice/turn").status_code == 400


def test_the_pages_are_sound():
    """The screen has the parts the voice chat needs, and no text that Jinja would take for a comment."""
    page = (ROOT / "templates" / "screen.html").read_text(encoding="utf-8")
    js = (ROOT / "static" / "voice.js").read_text(encoding="utf-8")
    assert "{#" not in page and "/static/gods.js" in page and "/static/voice.js" in page
    assert "/screen" in (ROOT / "static" / "sw.js").read_text(encoding="utf-8")
    assert "/api/voice/turn" in js
