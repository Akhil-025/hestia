"""Hestia understands what you say: no request is thrown away, no first sound is lost, and an unsure reading is tried again."""
from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from core import hearing
from core import stt as stt_module
from core.stt import HestiaSTT
from modules.hestia.hearing_skills import SKILLS
from scripts import hearing_check

ROOT = Path(__file__).resolve().parents[1]
SOUND = (np.sin(np.arange(16000) / 9.0) * 0.02).astype(np.float32)


@pytest.fixture(autouse=True)
def _own(tmp_path, monkeypatch):
    """No test sees the words or names of another.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    monkeypatch.setattr(hearing, "TAUGHT", tmp_path / "hearing.json")
    monkeypatch.setattr(hearing, "known", None)
    monkeypatch.setattr(hearing, "_names", {"people": [], "things": []})
    monkeypatch.setattr(hearing, "_asked", None)


def _part(text, sure=-0.2, empty=0.01, again=1.1):
    """A segment as the speech model gives it.

    Args:
        text: The words.
        sure: The average likelihood.
        empty: How likely it is that nobody spoke.
        again: How much it repeats itself.

    Returns:
        The segment.
    """
    return SimpleNamespace(text=text, avg_logprob=sure, no_speech_prob=empty, compression_ratio=again)


def _ear(*readings, languages=(), heard=None):
    """Speech recognition with a pretended model.

    Args:
        *readings: What the model gives, one after the other.
        languages: Your languages.
        heard: How sure it is of each.

    Returns:
        The recogniser.
    """
    s = HestiaSTT.__new__(HestiaSTT)
    s.languages, s.language, s.model, s.samplerate = list(languages), "auto" if languages else "en", MagicMock(), 16000
    s.model.transcribe.side_effect = [([r], None) for r in readings]
    s.model.detect_language.return_value = ("x", 0.5, list((heard or {}).items()))
    s.noise_filter = MagicMock()
    s.noise_filter.filter.side_effect = lambda a, r: a * 0.5
    return s


@pytest.mark.parametrize("said", ["Open WhatsApp.", "Open Notepad.", "Hestia, open WhatsApp.", "Open Chrome."])
def test_a_request_is_never_taken_for_the_hint(said):
    """These were understood and then thrown away.

    Args:
        said: The request.
    """
    assert _ear(_part(said))._transcribe(SOUND) == said


def test_a_repeated_hint_and_made_up_words_are_dropped():
    """What the model writes when nobody spoke is no request; the same words really spoken are."""
    assert _ear(_part("WhatsApp, YouTube, Spotify, Chrome."))._transcribe(SOUND) == ""
    assert _ear(_part("Thank you.", empty=0.7))._transcribe(SOUND) == ""
    assert _ear(_part("Thank you.", empty=0.05))._transcribe(SOUND) == "Thank you."


def test_a_clear_reading_is_made_once_and_without_the_filter():
    """Being careful costs nothing when it was clear."""
    s = _ear(_part("turn off the light"))
    assert s.transcribe_audio(SOUND) == "turn off the light"
    assert s.model.transcribe.call_count == 1 and not s.noise_filter.filter.called


def test_an_unsure_reading_is_tried_again():
    """The surer of the two counts, and captions don't take the time."""
    s = _ear(_part("turn of the lied", sure=-1.1), _part("turn off the light", sure=-0.4))
    assert s._transcribe(SOUND) == "turn off the light" and s.noise_filter.filter.called
    assert _ear(_part("open the door", sure=-0.9), _part("hope and adore", sure=-1.4))._transcribe(SOUND) == "open the door"
    s = _ear(_part("turn of", sure=-1.1))
    assert s._transcribe(SOUND, careful=False) == "turn of" and s.model.transcribe.call_count == 1


def test_english_with_an_accent_is_not_made_hindi():
    """When it could be either language, both are read; when it is clear, only one."""
    s = _ear(_part("ओपन कैलेंडर", sure=-0.65), _part("Open calendar", sure=-0.3), languages=["en", "hi"], heard={"hi": 0.5, "en": 0.4})
    assert s._transcribe(SOUND) == "Open calendar"
    s = _ear(_part("कल सुबह"), languages=["en", "hi"], heard={"hi": 0.9, "en": 0.05})
    assert s._transcribe(SOUND) == "kal subah" and s.model.transcribe.call_count == 1


def test_a_soft_voice_is_made_louder_and_silence_is_not():
    """Noise isn't blown up."""
    assert 0.35 < np.abs(hearing.level(SOUND)).max() <= 0.55
    quiet = np.full(16000, 0.0004, dtype=np.float32)
    assert hearing.level(quiet) is quiet


def test_the_time_to_begin_does_not_shorten_what_you_say(monkeypatch):
    """You begin after eight seconds and speak for four; all of it is kept, with the moment before.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    voice = [False] * 267 + [True] * 133 + [False] * 5
    s = _ear()
    s.silence_frames, s.smart_end, s.vad = 3, False, MagicMock()
    s.vad.is_speech.side_effect = voice
    clock = iter(np.arange(0, 30, 0.03))
    monkeypatch.setattr(stt_module, "time", SimpleNamespace(time=lambda: next(clock)))
    stream = MagicMock()
    stream.__enter__.return_value.read.side_effect = lambda n: (np.zeros((n, 1), dtype="int16"), False)
    monkeypatch.setattr(stt_module, "sd", SimpleNamespace(InputStream=lambda **k: stream))
    assert len(s._record_until_silence(10)) == 480 * (stt_module.PRE_ROLL + 133 + 4)


def test_she_expects_your_names(monkeypatch):
    """People come first, and a fault leaves the common names.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    monkeypatch.setattr(hearing, "known", lambda: {"people": ["Priya Nair"], "things": ["oneplus 13r"]})
    s = _ear(_part("hello there"))
    s._transcribe(SOUND)
    assert "Priya Nair" in s.model.transcribe.call_args.kwargs["initial_prompt"]
    assert len(hearing.prompt("hi")) > 20 and hearing.prompt("fr") is None
    monkeypatch.setattr(hearing, "known", MagicMock(side_effect=RuntimeError("locked")))
    hearing.refresh()
    assert "WhatsApp" in hearing.prompt("en")


def test_names_are_spelt_as_you_spell_them(monkeypatch):
    """Only the same sound counts: another person's name is never put in.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    monkeypatch.setattr(hearing, "known", lambda: {"people": ["Priya Nair", "Mohit", "Vikram", "Sneha"], "things": []})
    hearing.refresh()
    assert hearing.correct("call Preeya") == "call Priya" and hearing.correct("message Wikram I am late") == "message Vikram I am late"
    for same in ("message Rohit I am late", "call Mum", "text Sachin", "the preeya temple", "call Priya", "tell me a joke"):
        assert hearing.correct(same) == same
    monkeypatch.setattr(hearing, "known", lambda: {"people": ["Priya", "Pria"], "things": []})
    hearing.refresh()
    assert hearing.correct("call Preeya") == "call Preeya"


def _say(intent, text):
    """Say something to Hestia's own module.

    Args:
        intent: Which ability.
        text: The words.

    Returns:
        Her answer.
    """
    return SKILLS.handle(None, intent, {"raw_query": text})["response"]


def test_you_can_teach_her_a_word():
    """Taught, used, shown and forgotten."""
    reply = _say("hear_teach", "when you hear notion bad, I mean Notepad")
    assert "Notepad" in reply and hearing.correct("open notion bad please") == "open Notepad please"
    assert hearing.correct("a notion badly put") == "a notion badly put"
    _say("hear_teach", "when I say Pluto you hear blue toe")
    assert hearing.correct("ask Blue Toe") == "ask Pluto"
    assert "blue toe" in _say("hear_taught", "what words do you correct")
    _say("hear_teach", "stop correcting Notepad")
    assert hearing.taught() == {"blue toe": "Pluto"}
    hearing.TAUGHT.write_text("{", encoding="utf-8")
    assert hearing.correct("ask blue toe") == "ask blue toe"


# ---------------------------------------------------------------- the comparison of models
def test_words_are_counted_by_sound():
    """Another spelling isn't a mistake; another word is."""
    assert hearing_check.wrong("kal subah saat baje mujhe jaga dena", "kal subha 7 baje mujhe jagaa dena") == 0
    assert hearing_check.wrong("Remind me to submit the report at half past nine", "Remind me to submit the report at 9.30.") == 0
    assert hearing_check.wrong("Open WhatsApp", "") == 2 and hearing_check.wrong("Turn off the light", "Turn on the light") == 1


def test_a_larger_model_must_be_worth_it(tmp_path, monkeypatch, capsys):
    """Better and quick is taken, slow or hardly better isn't, and it can be undone.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        monkeypatch: Pytest fixture for patching attributes and environment variables.
        capsys: Pytest fixture that captures the output.
    """
    row = lambda m, w, s: {"model": m, "wrong": w, "seconds": s, "heard": []}                        # noqa: E731
    assert hearing_check.best([row("small", 9, 0.4), row("t", 3, 0.7)], "small")[0] == "t"
    assert hearing_check.best([row("small", 9, 0.4), row("t", 3, 4.0)], "small")[0] == "small"
    assert hearing_check.best([row("small", 4, 0.4), row("t", 3, 0.7)], "small")[0] == "small"
    cfg = tmp_path / "c.yaml"
    shutil.copy(ROOT / "config" / "laptop_config.example.yaml", cfg)
    was = cfg.read_bytes()
    monkeypatch.setattr(hearing_check, "FOLDER", tmp_path / "hearing_check")
    monkeypatch.setattr(hearing_check, "record", lambda c, which: [hearing_check._save(hearing_check.FOLDER / f"{i:02d}.wav", SOUND) for i in which] != [])
    said = lambda m: SimpleNamespace(transcribe_audio=lambda a: "Open" if m == "base.en" else "Open WhatsApp and more")   # noqa: E731
    monkeypatch.setattr(hearing_check, "_ear", lambda c, m: said(m))
    monkeypatch.setattr(hearing_check, "unusable", lambda rows, which: [])
    assert hearing_check.main(["--config", str(cfg)]) == 0 and cfg.read_bytes() == was
    monkeypatch.setattr(hearing_check, "best", lambda rows, now: ("small", "it was better"))
    assert hearing_check.main(["--config", str(cfg), "--apply"]) == 0 and b'model_size: "small"' in cfg.read_bytes()
    assert hearing_check.main(["--config", str(cfg), "--undo"]) == 0 and cfg.read_bytes() == was
    assert hearing_check.main(["--delete"]) == 0 and not hearing_check.FOLDER.exists()
    assert "wrong words" in capsys.readouterr().out


# ---------------------------------------------------------------- what a real laptop showed
GIVEN = "Hestia, open WhatsApp. WhatsApp, YouTube, Spotify, Chrome, Notepad, Calculator, Telegram."


@pytest.mark.parametrize("text, made_up", [
    ("WhatsApp, YouTube, Spotify, Notepad, Calculator, Telegram.", True), ("Open WhatsApp.", False), ("WhatsApp, YouTube.", False), ("Close Chrome, Notepad and Calculator", False)])
def test_a_list_of_her_own_names_is_no_request(text, made_up):
    """The model left out Chrome, and the echo went through as if you had said it.

    Args:
        text: What was understood.
        made_up: Whether nobody said it.
    """
    assert hearing.echo(text, GIVEN) is made_up


def test_words_in_a_loop_and_film_credits_are_dropped():
    """Both came out of recordings without a voice; what people really say stays."""
    loop = "Hi, I'm Hestia, and " + "I'm going to show you how to do it. " * 11
    assert hearing.looping(loop) and not hearing.looping("no no no no no") and not hearing.looping("very very very good, set a timer for ten minutes and ten seconds")
    assert hearing.spoken_parts([_part("Transcription by CastingWords"), _part(loop)]) == []
    assert len(hearing.spoken_parts([_part("Caption this photo"), _part("transcribe the meeting")])) == 2


def test_noise_is_not_read_and_a_soft_voice_is():
    """Even noise goes no further; a voice as soft as on that laptop does."""
    r = np.random.default_rng(1)
    noise = (r.normal(0, 19 / 32768, 32000)).astype(np.float32)
    assert hearing.faint(noise) and hearing.faint(np.zeros(16000, np.float32))
    soft = noise * 0.5
    soft[8000:24000] += (np.sin(np.arange(16000) * 0.1) * 120 / 32768).astype(np.float32)
    assert not hearing.faint(soft) and not hearing.faint(SOUND)
    s = _ear(_part("Thank you."))
    assert s._transcribe(noise) == "" and s.model.transcribe.call_count == 0


def test_bad_recordings_are_named_and_not_counted(tmp_path, monkeypatch, capsys):
    """Sentences that no model understood say something about the recording, not the models; --mend asks for those alone.

    Args:
        tmp_path: A folder.
        monkeypatch: Changes things for the test.
        capsys: What was printed.
    """
    said = [t for _, t in hearing_check.SENTENCES]
    heard = [*said[:1], *["WhatsApp, YouTube."] * 8, *said[9:]]
    monkeypatch.setattr(hearing_check, "FOLDER", tmp_path / "hearing_check")
    asked = []

    def record(c, which):
        """Write a sound for each.

        Args:
            c: The settings.
            which: The numbers.

        Returns:
            bool: True.
        """
        asked.append(list(which))
        for i in which:
            hearing_check._save(hearing_check.FOLDER / f"{i:02d}.wav", SOUND)
        return True
    monkeypatch.setattr(hearing_check, "record", record)
    monkeypatch.setattr(hearing_check, "measure", lambda c, m, which: {"model": m, "wrong": 50, "seconds": 0.5, "heard": [heard[i] for i in which]})
    cfg = tmp_path / "c.yaml"
    cfg.write_text('stt:\n  language: "auto"\n  languages: ["en", "hi"]\n  model_size: "small"\n', encoding="utf-8")
    assert hearing_check.main(["--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "8 of 12 recordings" in out and "0 of" in out and "--mend" in out
    assert hearing_check.main(["--config", str(cfg), "--mend"]) == 0 and asked == [list(range(12)), list(range(1, 9))]
