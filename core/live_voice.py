"""Live voice conversation for the web UI and Telegram.

One turn of a spoken conversation, as a stream of events the browser plays as they arrive:

    {"t": "heard", "text": "..."}                          what Hestia understood you said
    {"t": "text", "delta": "..."}                          the reply as it is written (for captions)
    {"t": "audio", "seq": n, "text": "...", "wav": b64}    one spoken sentence, ready to play
    {"t": "done", "text": "...", "ms": {...}}              the whole reply, and where the time went
    {"t": "error", "message": "..."}

Latency is the point, so everything overlaps: the reply streams from the model in one thread while sentences are
spoken as soon as each is complete (long ones are cut at a comma), and the browser starts playing sentence one while
sentence two is still being synthesised. If you start talking, the browser stops playback and abandons the request;
``cancel`` stops the model and the turn is logged with what was said so far.

Audio in: 16 kHz mono 16-bit WAV straight from the browser needs nothing extra; anything else (webm/opus, ogg)
goes through ffmpeg as /api/stt does.
"""
from __future__ import annotations

import base64
import io
import logging
import queue
import re
import threading
import time
import wave
from typing import Callable, Iterable, Iterator, Optional

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
_DONE = object()


# ------------------------------------------------------------------ audio in
def decode_audio(raw: bytes) -> "object":
    """Browser audio -> float32 mono samples at 16 kHz (numpy array).

    Args:
        raw (bytes): The recorded sound.

    Returns:
        'object': The parsed audio.

    Raises:
        ValueError: If ``proc.returncode != 0``.
    """
    import numpy as np
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        with wave.open(io.BytesIO(raw), "rb") as wf:
            ch, width, rate, n = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
            frames = wf.readframes(n)
        if width == 2:
            a = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 4:
            a = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
        elif width == 1:
            a = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"unsupported WAV sample width {width}")
        if ch > 1:
            a = a.reshape(-1, ch).mean(axis=1)
        if rate != SAMPLE_RATE and len(a):
            t_new = np.arange(int(len(a) * SAMPLE_RATE / rate)) * (rate / SAMPLE_RATE)
            a = np.interp(t_new, np.arange(len(a)), a).astype(np.float32)
        return a
    import ffmpeg
    proc = (ffmpeg.input("pipe:0").output("pipe:1", format="f32le", acodec="pcm_f32le", ac=1, ar=SAMPLE_RATE)
            .run_async(pipe_stdin=True, pipe_stdout=True, pipe_stderr=True))
    out, err = proc.communicate(input=raw)
    if proc.returncode != 0:
        raise ValueError("could not decode audio: " + (err or b"").decode("utf-8", "ignore")[-300:])
    return np.frombuffer(out, dtype=np.float32)


# ------------------------------------------------------------------ text out, made speakable
_URL = re.compile(r"https?://\S+|www\.\S+")
_MONEY = re.compile(r"₹\s?(\d[\d,]*)(\.\d+)?(?:\s?(lakh|crore|thousand|million)\b)?")
_PATH = re.compile(r"(?:[A-Za-z]:\\|/)[\w\\/.\-]+\.\w{2,5}")


def speech_text(text: str) -> str:
    """What a reply sounds like read aloud: no markdown, citation numbers, warning notes, URLs or file paths.

    Args:
        text (str): The text to work on.

    Returns:
        str: What a reply sounds like read aloud: no markdown, citation numbers, warning notes, URLs
            or file paths.
    """
    t = text or ""
    t = re.sub(r"```.*?```", " (code shown on screen) ", t, flags=re.S)
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", "", t)                    # [1], [2, 3]
    t = re.sub(r"\s*⚠\([^)]*\)", "", t)                                  # ⚠(number not in source)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)                      # [text](link)
    t = _URL.sub("the link on screen", t)
    t = _PATH.sub("the file shown on screen", t)
    t = re.sub(r"^\s{0,3}#{1,6}\s*", "", t, flags=re.M)                 # headings
    t = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", t, flags=re.M)          # list markers
    t = re.sub(r"(\*\*|__|\*|_)(?=\S)(.+?)(?<=\S)\1", r"\2", t)          # bold/italic
    t = t.replace("|", ", ").replace("→", " to ").replace("×", " by ").replace("±", " plus or minus ")
    t = t.replace("≈", " about ").replace("°C", " degrees C")
    t = _MONEY.sub(lambda m: f"{m[1]}{'' if not m[2] or m[2] == '.00' else m[2]} {m[3] or ''}{' ' if m[3] else ''}rupee{'' if m[1] == '1' and not m[3] and (m[2] or '.00') == '.00' else 's'}", t).replace("₹", " rupees ")
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def wav_b64(wav: bytes) -> str:
    """Write sound as text, so that it can travel inside JSON.

    Args:
        wav (bytes): The sound as a WAV file.

    Returns:
        str: The finished text.
    """
    return base64.b64encode(wav).decode("ascii")


# ------------------------------------------------------------------ one turn
class LiveTurn:
    """Runs one conversational turn: text in, events out. *stream_fn* is ``Hestia.process_text_stream``;
    *synthesize* turns a sentence into WAV bytes (``HestiaTTS.synthesize_wav_bytes``) or is None for captions
    only (text chat, or no TTS installed).
    """

    def __init__(self, stream_fn: Callable[[str], Iterable[str]], synthesize: Optional[Callable[[str], bytes]] = None,
                 transcribe: Optional[Callable[[object], str]] = None, acknowledge: float = 0.0) -> None:
        """Initialise the ``LiveTurn``.

        Args:
            stream_fn (Callable[[str], Iterable[str]]): Gives an answer piece by piece while it is
                written.
            synthesize (Optional[Callable[[str], bytes]]): Turns text into sound. Optional.
            transcribe (Optional[Callable[[object], str]]): Turns sound into text. Optional.
            acknowledge (float): After how many seconds without an answer "On it" is said; 0 for never. Defaults to ``0.0``.
        """
        self.stream_fn = stream_fn
        self.acknowledge = acknowledge
        self.synthesize = synthesize
        self.transcribe = transcribe

    def hear(self, raw_audio: bytes) -> str:
        """Turn recorded speech into text.

        Args:
            raw_audio (bytes): The recorded sound.

        Returns:
            str: The finished text.

        Raises:
            RuntimeError: If ``self.transcribe is None``.
        """
        if self.transcribe is None:
            raise RuntimeError("speech recognition isn't available")
        samples = decode_audio(raw_audio)
        if len(samples) < SAMPLE_RATE * 0.2:
            return ""
        return (self.transcribe(samples) or "").strip()

    def events(self, text: str, cancel: Optional[threading.Event] = None, speak: bool = True) -> Iterator[dict]:
        """Answer in a live conversation: text as it is written, and speech for each finished
        sentence.

        Args:
            text (str): The text to work on.
            cancel (Optional[threading.Event]): Set to stop speaking. Optional.
            speak (bool): Whether to add the sound. Defaults to ``True``.

        Yields:
            dict: Each item in turn.
        """
        cancel = cancel or threading.Event()
        t0 = time.monotonic()
        q: "queue.Queue" = queue.Queue()

        def produce():
            """Read the answer from the language model piece by piece until it ends or you
            interrupt.
            """
            gen = None
            try:
                gen = iter(self.stream_fn(text))
                for chunk in gen:
                    if cancel.is_set():
                        break
                    q.put(chunk)
            except Exception as exc:
                logger.exception("live turn failed")
                q.put(exc)
            finally:
                close = getattr(gen, "close", None)
                if callable(close):
                    try:
                        close()             # logs the turn (with whatever was said) in process_text_stream
                    except Exception:
                        logger.debug("closing the reply stream failed", exc_info=True)
                q.put(_DONE)

        threading.Thread(target=produce, daemon=True, name="LiveTurn").start()
        from core.tts import split_speakable
        from core import ack
        from core.kokoro_voice import pieces
        full, buf, seq, waited = [], "", 0, False
        first_text = first_audio = None
        try:
            while True:
                try:
                    item = q.get(timeout=0.25)
                except queue.Empty:
                    if cancel.is_set():
                        return
                    if speak and self.synthesize is not None and not waited and not full and 0 < self.acknowledge <= time.monotonic() - t0:
                        waited = True
                        ev = self._audio(ack.words(), seq)
                        if ev:
                            seq += 1
                            yield {**ev, "ack": True}
                    continue
                if item is _DONE:
                    break
                if isinstance(item, Exception):
                    yield {"t": "error", "message": "Something went wrong while answering."}
                    break
                if cancel.is_set():
                    return
                full.append(item)
                if first_text is None:
                    first_text = time.monotonic() - t0
                yield {"t": "text", "delta": item}
                if speak and self.synthesize is not None:
                    buf += item
                    sentences, buf = split_speakable(buf)
                    for s in (p for one in sentences for p in (pieces(one) if first_audio is None else [one])):
                        ev = self._audio(s, seq)
                        if ev:
                            seq += 1
                            first_audio = first_audio if first_audio is not None else time.monotonic() - t0
                            yield ev
                        if cancel.is_set():
                            return
            if speak and self.synthesize is not None and buf.strip() and not cancel.is_set():
                for s in pieces(buf.strip()) if first_audio is None else [buf.strip()]:         # the beginning of the first sentence, early
                    ev = None if cancel.is_set() else self._audio(s, seq)
                    if ev:
                        seq += 1
                        first_audio = first_audio if first_audio is not None else time.monotonic() - t0
                        yield ev
            ms = {"first_text": round((first_text or 0) * 1000), "first_audio": round((first_audio or 0) * 1000),
                  "total": round((time.monotonic() - t0) * 1000)}
            yield {"t": "done", "text": "".join(full).strip(), "ms": ms}
        finally:
            cancel.set()                    # the browser went away, or we finished: stop the model either way

    def _audio(self, sentence: str, seq: int) -> Optional[dict]:
        """Speak one sentence and wrap it as an event.

        Args:
            sentence (str): The sentence to speak.
            seq (int): The number of the sentence.

        Returns:
            Optional[dict]: A dictionary with ``t``, ``seq``, ``text`` and ``wav``. None when there
                is nothing to give.
        """
        said = speech_text(sentence)
        if not said or not re.search(r"\w", said):
            return None
        try:
            wav = self.synthesize(said)
        except Exception:
            logger.exception("speech synthesis failed for a sentence")
            return None
        if not wav:
            return None
        return {"t": "audio", "seq": seq, "text": sentence, "wav": wav_b64(wav)}


def ogg_voice_note(wav: bytes, ffmpeg_bin: str = "ffmpeg") -> bytes:
    """WAV -> OGG/Opus, the format Telegram plays as a voice note (needs ffmpeg).

    Args:
        wav (bytes): The sound as a WAV file.
        ffmpeg_bin (str): The program that converts sound. Defaults to ``'ffmpeg'``.

    Returns:
        bytes: WAV -> OGG/Opus, the format Telegram plays as a voice note (needs ffmpeg).
    """
    import subprocess
    proc = subprocess.run([ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-c:a", "libopus",
                           "-b:a", "32k", "-ac", "1", "-ar", "48000", "-f", "ogg", "pipe:1"],
                          input=wav, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=60)
    return proc.stdout


def concat_wavs(wavs: list[bytes]) -> bytes:
    """Join WAVs of the same format into one (Telegram voice notes are a single file).

    Args:
        wavs (list[bytes]): The sounds.

    Returns:
        bytes: The data, as bytes.
    """
    wavs = [w for w in wavs if w]
    if not wavs:
        return b""
    out = io.BytesIO()
    params = None
    frames = []
    for w in wavs:
        with wave.open(io.BytesIO(w), "rb") as wf:
            p = (wf.getnchannels(), wf.getsampwidth(), wf.getframerate())
            if params is None:
                params = p
            elif p != params:
                continue
            frames.append(wf.readframes(wf.getnframes()))
    with wave.open(out, "wb") as wo:
        wo.setnchannels(params[0])
        wo.setsampwidth(params[1])
        wo.setframerate(params[2])
        for f in frames:
            wo.writeframes(f)
    return out.getvalue()
