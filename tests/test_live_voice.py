"""live voice chat (web), real streaming, conversation mode on the desktop, and the Telegram upgrades.
No microphone, speakers, model, ffmpeg or network: fakes throughout."""
from __future__ import annotations

import asyncio
import io
import json
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from core import live_voice as lv


def _wav(seconds=0.5, rate=16000, channels=1, width=2, value=0):
    """Return the wav.

    Args:
        seconds (float): Duration in seconds. Defaults to ``0.5``.
        rate (int): Rate (as a fraction unless noted). Defaults to ``16000``.
        channels (int): The channels. Defaults to ``1``.
        width (int): Width in pixels. Defaults to ``2``.
        value (int): The value to work on. Defaults to ``0``.

    Returns:
        The wav.
    """
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        n = int(seconds * rate)
        if width == 2:
            w.writeframes(np.full(n * channels, value, dtype="<i2").tobytes())
        else:
            w.writeframes(np.full(n * channels, 128 + value, dtype=np.uint8).tobytes())
    return b.getvalue()


# ================================================================= the voice pipeline
class TestAudioIn:
    """Tests for audio in."""
    def test_wav_any_rate_and_channels_to_16k_mono(self):
        """Check that wav any rate and channels to 16k mono."""
        a = lv.decode_audio(_wav(0.5, 48000, 2, value=16384))
        assert len(a) == 8000 and a.dtype == np.float32 and abs(float(a.mean()) - 0.5) < 1e-3

    def test_8bit_wav(self):
        """Test 8bit wav."""
        assert len(lv.decode_audio(_wav(0.25, 16000, 1, 1))) == 4000


class TestSpeechText:
    """Tests for speech text."""
    @pytest.mark.parametrize("text,said", [
        ("The **Nafion 212** membrane [1] is thinner.", "The Nafion 212 membrane is thinner."),
        ("See https://example.com/x?y=1 now", "See the link on screen now"),
        ("- first\n- second", "first second"),
        ("## Result\nMass 91 g ⚠(number 91 not in the cited source)", "Result Mass 91 g"),
        ("Use `pip install x` then ```\ncode\n``` done", "Use pip install x then (code shown on screen) done"),
        ("Saved to C:\\Users\\a\\part.stl ok", "Saved to the file shown on screen ok"),
        ("≈ ₹40 at 25°C", "about 40 rupees at 25 degrees C"),
    ])
    def test_cleanup(self, text, said):
        """Test cleanup.

        Args:
            text: The text to work on.
            said: The said.
        """
        assert lv.speech_text(text) == said


def _stream(chunks, delay=0.0, log=None):
    """Stream.

    Args:
        chunks: Text chunks.
        delay (float): The delay. Defaults to ``0.0``.
        log: Logger to write to. Optional.

    Returns:
        The result of stream.
    """
    def fn(text):
        """Stand-in for ``fn`` used by ``_stream``.

        Args:
            text: The text to work on.

        Yields:
            Each item in turn.
        """
        try:
            for c in chunks:
                if delay:
                    time.sleep(delay)
                yield c
        finally:
            if log is not None:
                log.append("closed")
    return fn


class TestLiveTurn:
    """Tests for live turn."""
    def test_text_then_sentences_as_they_complete(self):
        """Check that text then sentences as they complete."""
        said = []
        turn = lv.LiveTurn(_stream(["Sure. ", "Nafion 212 ", "is thinner, ", "so resistance drops. ", "Anything else?"]),
                           lambda s: said.append(s) or _wav(0.1))
        evs = list(turn.events("which membrane"))
        kinds = [e["t"] for e in evs]
        assert kinds[0] == "text" and kinds[-1] == "done"
        assert kinds.index("audio") < kinds.index("text", 2)          # sentence one plays before the rest is written
        assert said == ["Sure.", "Nafion 212 is thinner, so resistance drops.", "Anything else?"]
        assert [e["seq"] for e in evs if e["t"] == "audio"] == [0, 1, 2]
        assert evs[-1]["text"] == "Sure. Nafion 212 is thinner, so resistance drops. Anything else?"
        assert set(evs[-1]["ms"]) == {"first_text", "first_audio", "total"}

    def test_captions_only(self):
        """Check that captions only."""
        evs = list(lv.LiveTurn(_stream(["Hi. ", "There."]), None).events("x"))
        assert "audio" not in [e["t"] for e in evs]
        evs = list(lv.LiveTurn(_stream(["Hi."]), lambda s: _wav()).events("x", speak=False))
        assert "audio" not in [e["t"] for e in evs]

    def test_cancel_stops_the_model(self):
        """Check that cancel stops the model."""
        log = []
        cancel = threading.Event()
        turn = lv.LiveTurn(_stream([f"word{i}. " for i in range(200)], delay=0.01, log=log), lambda s: _wav(0.05))
        got = []
        for ev in turn.events("x", cancel):
            got.append(ev)
            if len(got) == 3:
                cancel.set()
        deadline = time.time() + 3
        while not log and time.time() < deadline:
            time.sleep(0.02)
        assert log == ["closed"] and "done" not in [e["t"] for e in got]

    def test_abandoned_generator_cancels(self):
        """Test abandoned generator cancels."""
        log = []
        cancel = threading.Event()
        gen = lv.LiveTurn(_stream([f"w{i}. " for i in range(200)], delay=0.01, log=log), None).events("x", cancel)
        next(gen)
        gen.close()                                   # the browser went away
        assert cancel.is_set()
        deadline = time.time() + 3
        while not log and time.time() < deadline:
            time.sleep(0.02)
        assert log == ["closed"]

    def test_error_event(self):
        """Test error event."""
        def boom(text):
            """Stand-in for ``boom`` used by this test.

            Args:
                text: The text to work on.

            Yields:
                Each item in turn.

            Raises:
                RuntimeError: When this point is reached.
            """
            yield "Start. "
            raise RuntimeError("model died")
        evs = list(lv.LiveTurn(boom, None).events("x"))
        assert any(e["t"] == "error" for e in evs)

    def test_symbols_only_sentence_is_not_spoken(self):
        """Check that symbols only sentence is not spoken."""
        said = []
        list(lv.LiveTurn(_stream(["--- \n", "Fine."]), lambda s: said.append(s) or _wav()).events("x"))
        assert said == ["Fine."]

    def test_hear(self):
        """Test hear."""
        turn = lv.LiveTurn(_stream([]), None, lambda a: f"{len(a)} samples")
        assert turn.hear(_wav(0.5, 44100)) == "8000 samples"
        assert turn.hear(_wav(0.05)) == ""
        with pytest.raises(RuntimeError):
            lv.LiveTurn(_stream([]), None).hear(_wav())

    def test_concat_wavs(self):
        """Test concat wavs."""
        out = lv.concat_wavs([_wav(0.1), _wav(0.2), _wav(0.1, rate=22050)])
        with wave.open(io.BytesIO(out)) as w:
            assert w.getnframes() == int(0.3 * 16000)
        assert lv.concat_wavs([]) == b""


# ================================================================= web endpoints
class _TTS:
    """TTS."""
    def __init__(self):
        """Initialise the instance."""
        self.said = []

    def synthesize_wav_bytes(self, s):
        """Synthesize wav bytes.

        Args:
            s: The s.

        Returns:
            The result of synthesize wav bytes.
        """
        self.said.append(s)
        return _wav(0.05)


class _STT:
    """STT."""
    def transcribe_audio(self, a):
        """Transcribe audio.

        Args:
            a: The a.

        Returns:
            The result of transcribe audio.
        """
        return "which membrane did I choose"


class _Owner:
    """Owner."""
    def __init__(self):
        """Initialise the instance."""
        self.trace = None

    def stream(self, text):
        """Stream the ``_Owner``.

        Args:
            text: The text to work on.

        Yields:
            Each item in turn.
        """
        yield "Sure. "
        yield "**Nafion 212**."
        self.trace = {"module": "core", "intent": "chat", "confidence": 0.9, "source": "llm", "reason": "chat"}

    def last_trace(self):
        """Return the last trace.

        Returns:
            The last trace.
        """
        return self.trace


@pytest.fixture
def ui():
    """Provide ui for the tests.

    Returns:
        The ui.
    """
    pytest.importorskip("flask")
    from web_ui import HestiaWebUI
    owner = _Owner()
    tts = _TTS()
    u = HestiaWebUI(memory=None, process_fn=lambda t: "plain", stream_fn=owner.stream, tts=tts, stt=_STT())
    return SimpleNamespace(c=u.app.test_client(), tts=tts, ui=u)


def _events(resp):
    """Return the events.

    Args:
        resp: The resp.

    Returns:
        The events.
    """
    return [json.loads(l) for l in resp.data.decode().splitlines() if l.strip()]


class TestWeb:
    """Tests for web."""
    def test_capabilities(self, ui):
        """Test capabilities.

        Args:
            ui: The ui.
        """
        assert ui.c.get("/api/voice/capabilities").get_json() == {"stt": True, "tts": True, "stream": True, "turn": True}

    def test_converse_audio(self, ui):
        """Test converse audio.

        Args:
            ui: The ui.
        """
        r = ui.c.post("/api/voice/converse", data={"audio": (io.BytesIO(_wav(0.6, 48000)), "u.wav")},
                      content_type="multipart/form-data")
        evs = _events(r)
        assert r.mimetype == "application/x-ndjson"
        assert evs[0] == {"t": "heard", "text": "which membrane did I choose"}
        assert [e["t"] for e in evs].count("audio") == 2 and evs[-1]["t"] == "done"
        assert ui.tts.said == ["Sure.", "Nafion 212."]

    def test_converse_text_without_speech(self, ui):
        """Check that converse text without speech.

        Args:
            ui: The ui.
        """
        evs = _events(ui.c.post("/api/voice/converse", json={"text": "hello", "speak": False}))
        assert evs[0]["text"] == "hello" and "audio" not in [e["t"] for e in evs]

    def test_silence_is_heard_as_nothing(self, ui):
        """Check that silence is heard as nothing.

        Args:
            ui: The ui.
        """
        evs = _events(ui.c.post("/api/voice/converse", data={"audio": (io.BytesIO(_wav(0.05)), "u.wav")},
                                content_type="multipart/form-data"))
        assert evs == [{"t": "heard", "text": ""}, {"t": "done", "text": "", "ms": {}}]

    def test_errors(self, ui):
        """Test errors.

        Args:
            ui: The ui.
        """
        assert ui.c.post("/api/voice/converse", json={}).status_code == 400
        assert ui.c.post("/api/voice/converse", data={"audio": (io.BytesIO(b"not audio at all"), "u.webm")},
                         content_type="multipart/form-data").status_code == 400
        from web_ui import HestiaWebUI
        bare = HestiaWebUI(memory=None, process_fn=lambda t: "x").app.test_client()
        assert bare.post("/api/voice/converse", data={"audio": (io.BytesIO(_wav()), "u.wav")},
                         content_type="multipart/form-data").status_code == 503
        evs = _events(bare.post("/api/voice/converse", json={"text": "hi"}))   # no stream_fn: one piece
        assert evs[-1] == {"t": "done", "text": "x", "ms": evs[-1]["ms"]}

    def test_live_chat_streams_with_trace(self, ui):
        """Check that live chat streams with trace.

        Args:
            ui: The ui.
        """
        r = ui.c.post("/api/chat/stream?live=1", json={"text": "hi"})
        body = r.data.decode()
        reply, trace = body.split("\x1e")
        assert reply == "Sure. **Nafion 212**." and json.loads(trace)["intent"] == "chat"
        assert r.headers["X-Hestia-Live"] == "1"

    def test_old_stream_unchanged(self, ui):
        """Test old stream unchanged.

        Args:
            ui: The ui.
        """
        assert ui.c.post("/api/chat/stream", json={"text": "hi"}).data.decode().strip() == "plain"

    def test_page_has_voice_chat(self):
        """Check that page has voice chat."""
        html = (Path(__file__).resolve().parents[1] / "templates" / "index.html").read_text(encoding="utf-8")
        js = (Path(__file__).resolve().parents[1] / "static" / "voice.js").read_text(encoding="utf-8")
        for needle in ('id="chat-talk"', 'id="vc"', "function renderMarkdown", "/api/chat/stream?live=1"):
            assert needle in html
        for needle in ("/api/voice/converse", "/api/voice/turn", "echoCancellation: true", "const VoiceChat"):
            assert needle in js
        assert html.index('id="vc"') < html.index("/static/voice.js")   # the markup exists before the script runs


# ================================================================= main: streaming and conversation mode
def _hestia(stream=None, dispatch="Done that.", pending=False):
    """Return the hestia.

    Args:
        stream: Stream to read from or write to. Optional.
        dispatch (str): The dispatch. Defaults to ``'Done that.'``.
        pending (bool): If True, pending. Defaults to ``False``.

    Returns:
        The hestia.
    """
    import main as m
    h = m.Hestia.__new__(m.Hestia)
    h._trace_local = threading.local()
    h._try_local_command = lambda t, voice_turn=False: None
    h._run_shortcut = lambda t, run: None
    h._try_multi_intent = lambda t: None
    h.mnemosyne = SimpleNamespace(get_recent=lambda n: [])
    h.nlu = SimpleNamespace(understand=lambda t, c: {"intent": "chat", "entities": {}, "response": ""})
    h.orchestrator = SimpleNamespace(try_stream_chat=lambda t, n: (iter(stream) if stream is not None else None),
                                     dispatch=lambda t, n: dispatch)
    h._log_routing = lambda t, n, ms: {"module": "core", "intent": n.get("intent")}
    h._has_pending_confirmation = lambda: pending
    return h, m


class TestProcessTextStream:
    """Tests for process text stream."""
    def test_chat_streams_and_logs_once(self, monkeypatch):
        """Check that chat streams and logs once.

        Args:
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        h, m = _hestia(stream=["Hel", "lo ", "there."])
        logged = []
        monkeypatch.setattr(m.bus, "emit_sync", lambda topic, data: logged.append((topic, data)))
        assert list(h.process_text_stream("hi")) == ["Hel", "lo ", "there."]
        assert logged == [("interaction_logged", {"query": "hi", "response": "Hello there.", "intent": "chat"})]
        assert h.last_trace() == {"module": "core", "intent": "chat"} and h._last_spoken == "Hello there."

    def test_other_requests_in_one_piece(self, monkeypatch):
        """Check that other requests in one piece.

        Args:
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        h, m = _hestia(stream=None, dispatch="Reminder set for 5 pm.")
        monkeypatch.setattr(m.bus, "emit_sync", lambda *a: None)
        assert list(h.process_text_stream("remind me at 5")) == ["Reminder set for 5 pm."]

    def test_abandoned_stream_still_logs_what_was_said(self, monkeypatch):
        """Check that abandoned stream still logs what was said.

        Args:
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        h, m = _hestia(stream=["One. ", "Two. ", "Three."])
        logged = []
        monkeypatch.setattr(m.bus, "emit_sync", lambda topic, data: logged.append(data["response"]))
        g = h.process_text_stream("count")
        next(g)
        g.close()
        assert logged == ["One."]

    def test_local_commands_and_empty(self, monkeypatch):
        """Test local commands and empty.

        Args:
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        h, m = _hestia()
        h._try_local_command = lambda t, voice_turn=False: "Do not disturb is on."
        assert list(h.process_text_stream("do not disturb")) == ["Do not disturb is on."]
        assert list(h.process_text_stream("   ")) == []


class _VS:
    """VS."""
    def __init__(self):
        """Initialise the instance."""
        self.states = []

    def set_state(self, s):
        """Set state.

        Args:
            s: The s.
        """
        self.states.append(s)


def _voice_loop(utterances, wakes, pending=False, follow_up=6):
    """Run run_voice_loop with a scripted mic. *utterances*: what listen_once returns each call (with the
    start_timeout it was called with recorded); *wakes*: listen_for_wake_word results (raises when exhausted).

    Args:
        utterances: The utterances.
        wakes: The wakes.
        pending (bool): If True, pending. Defaults to ``False``.
        follow_up (int): The follow up. Defaults to ``6``.

    Returns:
        The voice loop.
    """
    h, m = _hestia(pending=pending)
    calls, turns, spoken = [], [], []

    def listen_once(max_duration=10, on_partial=None, start_timeout=None):
        """Stand-in for ``listen_once`` used by ``_voice_loop``.

        Args:
            max_duration (int): Maximum duration. Defaults to ``10``.
            on_partial: The on partial. Optional.
            start_timeout: The start timeout. Optional.

        Returns:
            The result of listen once.
        """
        calls.append(start_timeout)
        return utterances.pop(0) if utterances else ""

    def wake(timeout=30):
        """Stand-in for ``wake`` used by ``_voice_loop``.

        Args:
            timeout (int): Timeout in seconds. Defaults to ``30``.

        Returns:
            The result of wake.

        Raises:
            KeyboardInterrupt: If ``not wakes``.
        """
        if not wakes:
            raise KeyboardInterrupt
        return wakes.pop(0)
    h.stt = SimpleNamespace(listen_once=listen_once)
    h.wake_detector = SimpleNamespace(listen_for_wake_word=wake)
    h.tts = SimpleNamespace(speak=lambda t: spoken.append(t), wait_until_done=lambda: None)
    h._voice_state = _VS()
    h._barge_in_enabled = False
    h.barge_in = None
    h.config = {"conversation": {"follow_up_seconds": follow_up}}
    h._voice_io_errors = {}
    h._speak_held_notifications = lambda: None
    h._shutdown = lambda: None
    h._identify_speaker = lambda: None
    h._speaker_identity = None
    h.process_voice_turn = lambda text: turns.append(text)
    h.run_voice_loop()
    return calls, turns, spoken


class TestConversationMode:
    """Tests for conversation mode."""
    def test_follow_ups_without_the_wake_word(self):
        """Check that follow ups without the wake word."""
        calls, turns, spoken = _voice_loop(["what's on today", "and tomorrow?", ""], [True])
        assert turns == ["what's on today", "and tomorrow?"]
        assert calls == [None, 6.0, 6.0]             # after each answer she listens again, with a time limit
        assert spoken == ["Yes?"]                     # silence ends the conversation without "I didn't catch that"

    def test_thanks_ends_it(self):
        """Test thanks ends it."""
        calls, turns, spoken = _voice_loop(["set a timer for 5 minutes", "thanks, that's all"], [True])
        assert turns == ["set a timer for 5 minutes"]

    def test_yes_answers_a_pending_question(self):
        """Check that yes answers a pending question."""
        calls, turns, _ = _voice_loop(["delete the old reminder", "ok", ""], [True], pending=True)
        assert turns == ["delete the old reminder", "ok"]

    def test_off(self):
        """Test off."""
        calls, turns, _ = _voice_loop(["what's on today", "and tomorrow?"], [True, False], follow_up=0)
        assert turns == ["what's on today"] and calls == [None]

    def test_end_phrases(self):
        """Test end phrases."""
        import main as m
        for t in ("thanks", "Thank you Hestia.", "that's all", "no thanks", "bye", "stop"):
            assert m._END_CONVERSATION_RE.match(t)
        for t in ("no, the other one", "okay so what's the weather", "thanks for the summary, now email it"):
            assert not m._END_CONVERSATION_RE.match(t)


class TestSttStartTimeout:
    """Tests for stt start timeout."""
    def test_no_speech_gives_up_after_start_timeout(self, monkeypatch):
        """Check behaviour with no speech gives up after start timeout.

        Args:
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        import core.stt as stt

        class Stream:
            """Stream."""
            def __enter__(self):
                """Enter the context.

                Returns:
                    The context object.
                """
                return self

            def __exit__(self, *a):
                """Leave the context, cleaning up.

                Args:
                    *a: Extra positional arguments, passed through.

                Returns:
                    True to suppress the exception, otherwise False.
                """
                return False

            def read(self, n):
                """Stand-in for ``read`` used by this test.

                Args:
                    n: How many items to return.

                Returns:
                    The requested value.
                """
                time.sleep(0.002)
                return np.zeros((n, 1), dtype=np.int16), False

        monkeypatch.setattr(stt, "sd", SimpleNamespace(InputStream=lambda **k: Stream()), raising=False)
        s = stt.HestiaSTT.__new__(stt.HestiaSTT)
        s.samplerate, s.silence_frames = 16000, 33
        s.vad = SimpleNamespace(is_speech=lambda b, r: False)
        t0 = time.time()
        out = s._record_until_silence(10, start_timeout=0.2)
        assert len(out) == 0 and time.time() - t0 < 2


# ================================================================= Telegram
import core.telegram_bot as tg


def _bot(**kw):
    """Return the bot.

    Args:
        **kw: Extra keyword arguments, passed through.

    Returns:
        The bot.
    """
    return tg.HestiaTelegramBot(token="t", process_fn=MagicMock(return_value="plain reply"), **kw)


def _msg(text="hi", caption=None):
    """Return the msg.

    Args:
        text (str): The text to work on. Defaults to ``'hi'``.
        caption: The caption. Optional.

    Returns:
        The msg.
    """
    m = MagicMock()
    m.text = text
    m.caption = caption
    sent = MagicMock()
    sent.edit_text = AsyncMock()
    m.reply_text = AsyncMock(return_value=sent)
    m.reply_voice = AsyncMock()
    return m, sent


class TestTelegram:
    """Tests for telegram."""
    def test_live_reply_is_one_message_that_fills_in(self):
        """Check that live reply is one message that fills in."""
        def stream(text):
            """Stand-in for ``stream`` used by this test.

            Args:
                text: The text to work on.

            Yields:
                Each item in turn.
            """
            for w in ["Nafion ", "212 ", "is ", "thinner."]:
                time.sleep(0.4)
                yield w
        bot = _bot(stream_fn=stream)
        m, sent = _msg()
        chat = MagicMock()
        chat.send_action = AsyncMock()
        asyncio.run(bot._answer(m, chat, 1, "which membrane"))
        assert m.reply_text.await_count == 1                  # one message...
        assert sent.edit_text.await_args_list[-1].args[0] == "Nafion 212 is thinner."   # ...edited to the full reply

    def test_fast_reply_and_long_reply(self):
        """Check that fast reply and long reply."""
        bot = _bot(stream_fn=lambda t: iter(["x" * 5000]))
        m, sent = _msg()
        chat = MagicMock()
        chat.send_action = AsyncMock()
        asyncio.run(bot._answer(m, chat, 1, "long"))
        assert sum(len(c.args[0]) for c in m.reply_text.await_args_list) == 5000

    def test_restricted_role_still_refused_when_live(self):
        """Check that restricted role still refused when live."""
        bot = _bot(stream_fn=lambda t: iter(["secret"]), roles={7: "guest"},
                   role_policies={"guest": {"allow_modules": ["chronos"]}}, classify_fn=lambda t: "pluto_networth")
        m, _ = _msg()
        chat = MagicMock()
        chat.send_action = AsyncMock()
        asyncio.run(bot._answer(m, chat, 7, "my net worth"))
        assert "secret" not in str(m.reply_text.await_args_list)

    def test_voice_modes(self):
        """Test voice modes."""
        bot = _bot(tts=object())
        assert bot._wants_voice(1, spoken=True) and not bot._wants_voice(1, spoken=False)
        bot._voice_mode[1] = "on"
        assert bot._wants_voice(1, spoken=False)
        bot._voice_mode[1] = "off"
        assert not bot._wants_voice(1, spoken=True)
        assert not _bot()._wants_voice(1, spoken=True)          # no TTS: text only

    def test_voice_command(self):
        """Test voice command."""
        bot = _bot(tts=object())
        upd = MagicMock()
        upd.effective_chat.id = 1
        upd.message.reply_text = AsyncMock()
        asyncio.run(bot._handle_voice_mode(upd, SimpleNamespace(args=["on"])))
        assert bot.voice_mode(1) == "on" and "Voice replies: on" in upd.message.reply_text.await_args.args[0]

    def test_voice_note_gets_a_voice_note(self, monkeypatch):
        """Check that voice note gets a voice note.

        Args:
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        bot = _bot(tts=object(), stream_fn=lambda t: iter(["Done."]))
        monkeypatch.setattr(bot, "_synthesize_voice_note", lambda text: b"OggS...")
        m, _ = _msg()
        chat = MagicMock()
        chat.send_action = AsyncMock()
        asyncio.run(bot._answer(m, chat, 1, "set a timer", spoken=True))
        assert m.reply_voice.await_count == 1
        m2, _ = _msg()
        asyncio.run(bot._answer(m2, chat, 1, "set a timer", spoken=False))
        assert m2.reply_voice.await_count == 0

    def test_voice_note_text_is_cleaned(self, monkeypatch):
        """Check that voice note text is cleaned.

        Args:
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        said = []
        bot = _bot(tts=SimpleNamespace(synthesize_wav_bytes=lambda s: said.append(s) or b""))
        assert bot._synthesize_voice_note("**Bold** [1] see https://x.y") == b""
        assert said == ["Bold see the link on screen"]

    def test_photo_caption_routes(self):
        """Check that photo caption routes."""
        ident = MagicMock(return_value="A spur gear.")
        bot = _bot(identify_photo_fn=ident, ingest_photo_fn=MagicMock(return_value="Saved."))
        m, _ = _msg(caption="what is this?")
        assert bot._photo_hook(m)("/tmp/p.jpg", "p.jpg") == "A spur gear."
        ident.assert_called_once_with("/tmp/p.jpg", "what is this?")
        for cap in ("calculate everything about this part, next to a credit card", "how heavy is it"):
            assert bot._photo_hook(_msg(caption=cap)[0]) is not bot.ingest_photo_fn
        for cap in (None, "Goa beach, December"):
            assert bot._photo_hook(_msg(caption=cap)[0]) is bot.ingest_photo_fn


def test_main_identify_photo_keeps_a_copy(tmp_path, monkeypatch):
    """Check that main identify photo keeps a copy.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    import main as m
    monkeypatch.chdir(tmp_path)
    h = m.Hestia.__new__(m.Hestia)
    seen = {}
    h.iris = SimpleNamespace(handle=lambda intent, ent, ctx: seen.update(ent) or {"response": "A gear."})
    src = tmp_path / "in.jpg"
    src.write_bytes(b"jpg")
    assert h._identify_photo(str(src), "what is this") == "A gear."
    assert Path(seen["image_path"]).parent == Path("data/iris/uploads") and Path(seen["image_path"]).is_file()
    h.iris = None
    assert "isn't available" in h._identify_photo(str(src))
