"""Turn speech into text on this computer, with faster-whisper.

Recording stops by itself when you stop speaking. Nothing is sent to the internet.
"""

# core/stt.py

import logging
import threading
import time
from collections import deque
import sys
from typing import Any, Callable, Optional
import numpy as np

from core import hearing
# Voice libraries are optional (text mode works without them): import them if they are there, and say clearly
# what is missing only when this voice component is actually built. sounddevice raises OSError, not
# ImportError, when the PortAudio library itself is missing.
_VOICE_IMPORT_ERRORS: list[str] = []
try:
    import sounddevice as sd
except (ImportError, OSError) as _exc:  # noqa: BLE001
    sd = None  # type: ignore[assignment]
    _VOICE_IMPORT_ERRORS.append(f"sounddevice: {_exc}")
try:
    import webrtcvad
except (ImportError, OSError) as _exc:  # noqa: BLE001
    webrtcvad = None  # type: ignore[assignment]
    _VOICE_IMPORT_ERRORS.append(f"webrtcvad: {_exc}")
try:
    from faster_whisper import WhisperModel
except (ImportError, OSError) as _exc:  # noqa: BLE001
    WhisperModel = None  # type: ignore[assignment]
    _VOICE_IMPORT_ERRORS.append(f"faster_whisper: {_exc}")


def _require_voice_libraries(component: str) -> None:
    """Stop with an instruction when the packages for sound aren't installed.

    Args:
        component (str): The part that needs the package, for the message.

    Raises:
        RuntimeError: If ``_VOICE_IMPORT_ERRORS``.
    """
    if _VOICE_IMPORT_ERRORS:
        raise RuntimeError(f"{component} needs the optional voice libraries; missing: "
                           + "; ".join(_VOICE_IMPORT_ERRORS) + " (pip install -r requirements.txt)")

from core.noise_filter import NoiseFilter


def _cuda_available() -> bool:
    """Best-effort GPU detection.

    Checked via ctranslate2 first since that's the actual inference backend
    faster-whisper uses (a CUDA-capable torch install doesn't guarantee
    ctranslate2 was built with CUDA support, and vice versa isn't needed at
    all — ctranslate2 doesn't require torch). Falls back to torch, then to
    "no GPU" if neither is importable or usable.

    Returns:
        bool: True for yes, False for no.
    """
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        logging.getLogger(__name__).debug("ignored error in _cuda_available", exc_info=True)
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        logging.getLogger(__name__).debug("ignored error in _cuda_available", exc_info=True)
    return False


def _resolve_device(device: str, compute_type: str) -> tuple[str, str]:
    """Resolve a requested (device, compute_type) pair against real hardware.

    - device="auto" picks cuda if available, else cpu.
    - device="cuda" with no usable GPU falls back to cpu instead of letting
      WhisperModel(...) raise and crash startup.
    - float16/bfloat16 compute types aren't supported on CPU, so they're
      downgraded to int8 whenever the resolved device is cpu.

    Args:
        device (str): The device that calculates: ``cpu``, ``cuda`` or ``auto``.
        compute_type (str): How exactly the speech model calculates.

    Returns:
        tuple[str, str]: In this order: ``device`` and ``compute_type``.
    """
    requested_device = device

    if device == "auto":
        device = "cuda" if _cuda_available() else "cpu"
    elif device == "cuda" and not _cuda_available():
        print(
            "[STT] device='cuda' was requested but no usable GPU was detected "
            "(no NVIDIA GPU, or faster-whisper's CUDA backend isn't installed) "
            "— falling back to CPU. Set stt.device to 'cpu' in your config to "
            "skip this check next time."
        )
        device = "cpu"

    if device == "cpu" and compute_type in ("float16", "bfloat16"):
        if requested_device != "cpu":
            print(
                f"[STT] compute_type='{compute_type}' isn't supported on CPU "
                f"— using 'int8' instead."
            )
        compute_type = "int8"
    elif device == "cuda":
        from core.gpu import speech_type
        compute_type = speech_type(compute_type)            # half the memory on a small card

    return device, compute_type


#: How many pieces of 30 ms from before the first speech are kept.
PRE_ROLL = 12


def tidy(text: str) -> str:
    """Take out the commas and stops that Whisper hears in short pauses: "Open, WhatsApp, on phone." is one request.

    Args:
        text (str): What was understood.

    Returns:
        str: The same words, joined where they belong together.
    """
    import re
    t = re.sub(r"^((?:hey |ok )?(?:hestia[,.]? )?(?:please )?(?:open|launch|start|close|call|play|type|click|press|search|show|stop|pause))[,.]\s+(?=\w)", lambda m: m[1] + " ", text.strip(), flags=re.I)
    return re.sub(r"[,.]\s+(?=(?:on|in|to|for|with) (?:my |the )?\w+[.!?]*$)", " ", t, flags=re.I)


class HestiaSTT:
    """Speech-to-text using faster-whisper with VAD and optional noise filtering."""

    def __init__(self, model_size: str = "base.en", device: str = "cuda",
                 compute_type: str = "int8", samplerate: int = 16000,
                 noise_filter: bool = True, silence_frames: int = 33,
                 vad_aggressiveness: int = 2, language: str = "en", lazy: bool = False,
                 languages: Optional[list] = None, smart_end: bool = False):
        """Initialize Whisper model, VAD, and noise filter.

        silence_frames: number of consecutive non-speech 30ms VAD frames that
        must elapse before recording stops (33 frames ≈ 990ms of silence).

        vad_aggressiveness: webrtcvad's 0-3 scale (higher = stricter, fewer
        false positives from background noise). `python main.py
        --calibrate-mic` can recommend a value for your room.

        device: "cuda", "cpu", or "auto". "cuda" degrades gracefully to
        "cpu" when no usable GPU is detected, rather than raising — see
        _resolve_device().

        Args:
            model_size (str): How large a speech model to use. Defaults to ``'base.en'``.
            device (str): "cuda", "cpu", or "auto". "cuda" degrades gracefully to. Defaults to ``'cuda'``.
            compute_type (str): How exactly the speech model calculates. Defaults to ``'int8'``.
            samplerate (int): How many samples a second. Defaults to ``16000``.
            noise_filter (bool): Whether to take steady noise out first. Defaults to ``True``.
            silence_frames (int): Number of consecutive non-speech 30ms VAD frames that. Defaults to ``33``.
            vad_aggressiveness (int): Webrtcvad's 0-3 scale (higher = stricter, fewer. Defaults to ``2``.
            language (str): What you speak: a code such as ``en``, ``hi`` or ``mr``, or ``auto``. A model whose name ends in
                ``.en`` only knows English. Defaults to ``'en'``.
            lazy (bool): If True, load the speech model the first time it is needed, so that a typed session leaves the
                graphics memory to the language model. Defaults to ``False``.
            languages (Optional[list]): With ``language="auto"``, the languages you speak, such as ``["en", "hi"]``. Others are
                never guessed. Optional.
            smart_end (bool): Whether to judge by the sound when you have finished (``core/turn_end.py``). Defaults to ``False``.
        """
        _require_voice_libraries("HestiaSTT")
        self.samplerate, self.model_size = samplerate, model_size
        self.language = "en" if model_size.endswith(".en") else language
        self.silence_frames, self.smart_end = silence_frames, bool(smart_end)
        self.languages = [str(x) for x in languages or []]
        import os

        base_cache = os.path.join(os.getcwd(), "data", "hf_cache")
        hub_cache = os.path.join(base_cache, "hub")

        os.makedirs(hub_cache, exist_ok=True)

        os.environ["HF_HOME"] = base_cache

        device, compute_type = _resolve_device(device, compute_type)

        self._wanted = (model_size, device, compute_type)
        self._model: Any = None
        self._model_lock = threading.Lock()
        if not lazy:
            self.load()

        self.vad = webrtcvad.Vad(max(0, min(3, int(vad_aggressiveness))))  # 0–3 (higher = stricter)
        self.noise_filter = NoiseFilter(enabled=noise_filter)

    def load(self) -> Any:
        """Load the speech model, unless it is loaded already.

        Returns:
            Any: The model.
        """
        with self._model_lock:
            if self._model is None:
                size, device, compute_type = self._wanted
                print(f"Loading Whisper model '{size}' on {device}...")
                try:
                    self._model = WhisperModel(size, device=device, compute_type=compute_type)
                    print("STT ready")
                except Exception as e:
                    print(f"Model load failed: {e}")
                    raise
            return self._model

    @property
    def model(self) -> Any:
        """The speech model, loaded the first time something is said.

        Returns:
            Any: The speech model, loaded the first time something is said.
        """
        return self._model if self._model is not None else self.load()

    @model.setter
    def model(self, value: Any) -> None:
        """Use another model.

        Args:
            value (Any): The model.
        """
        self._model = value

    def listen_once(self, max_duration: int = 10, on_partial: Optional[Callable[[str], None]] = None,
                    start_timeout: Optional[float] = None) -> str:
        """Record an utterance with VAD, apply noise filter, and transcribe.

        on_partial: optional callback invoked with a best-effort partial
        transcript every ~1.2s while still recording (see
        _partial_transcribe_loop for the caveats — it's a periodic
        re-transcription of the buffer-so-far, not true incremental
        decoding). Purely additive: the final return value is always the
        one full-utterance transcription of the complete recording, done
        after silence is detected, same as before. Pass None (the
        default) to skip spinning up the extra background thread
        entirely — existing callers are unaffected.

        Args:
            max_duration (int): Maximum duration. Defaults to ``10``.
            on_partial (Optional[Callable[[str], None]]): Optional callback invoked with a best-effort
                partial.
            start_timeout (Optional[float]): How long to wait until you speak. Optional.

        Returns:
            str: The text.
        """
        kwargs = {"on_partial": on_partial}
        if start_timeout is not None:          # only conversation mode passes it; older callers see no change
            kwargs["start_timeout"] = start_timeout
        audio = self._record_until_silence(max_duration, **kwargs)

        if audio is None or len(audio) == 0:
            return ""

        text = self.transcribe_audio(audio)
        if getattr(self, "smart_end", False):
            from core.turn_end import hanging
            if hanging(text):                                   # "remind me to ...": the rest is still coming
                more = self._record_until_silence(max_duration, start_timeout=2.5)
                if more is not None and len(more):
                    text = f"{text.rstrip(' .…,')} {self.transcribe_audio(more)}".strip()
        return text

    # The raw audio of the last utterance, kept in memory only until the voice
    # loop collects it for speaker identification.
    _last_audio = None

    def take_last_audio(self):
        """Return and clear the last utterance's audio (None if there is none).

        Returns:
            And clear the last utterance's audio (None if there is none).
        """
        audio, self._last_audio = self._last_audio, None
        return audio

    def transcribe_in(self, audio: np.ndarray, language: str) -> str:
        """Speech to text in one language, for captions; nothing is printed or kept.

        Args:
            audio (np.ndarray): The sound.
            language (str): The code, such as ``mr``.

        Returns:
            str: The words.

        Raises:
            ValueError: When the loaded model only knows English.
        """
        if self.model_size.endswith(".en") and language != "en":
            raise ValueError(f"The speech model {self.model_size} only understands English. Set stt.model_size to \"small\" in the configuration")
        segments, _ = self.model.transcribe(audio, language=language, beam_size=2)
        return " ".join(s.text.strip() for s in segments).strip()

    def transcribe_audio(self, audio: np.ndarray) -> str:
        """Transcribe a pre-recorded audio array (float32, normalized to
        [-1, 1]). The noise filter is used only when the first reading was unsure.

        Split out from listen_once() so callers that already have a full
        recorded utterance in hand — notably the voice loop's barge-in
        continuation path (core/barge_in.py's BargeInListener records the
        user's follow-up itself once triggered) — can transcribe it
        directly instead of going through listen_once(), which would open
        a *second*, fresh microphone stream and miss whatever audio
        arrived in the gap before that stream started.

        Args:
            audio (np.ndarray): Audio samples.

        Returns:
            str: The text.
        """
        if audio is None or len(audio) == 0:
            return ""
        self._last_audio = audio
        return self._transcribe(audio)

    def _record_until_silence(
        self, max_duration: int, on_partial: Optional[Callable[[str], None]] = None,
        start_timeout: Optional[float] = None,
    ) -> np.ndarray:
        """Record audio until silence or timeout, return float32 array normalized to [-1, 1].

        start_timeout (conversation mode): give up with nothing if no speech has started within this many
        seconds; once speech starts, max_duration applies as usual.

        Args:
            max_duration (int): Maximum duration.
            on_partial (Optional[Callable[[str], None]]): Gets the words that were understood so
                far. Optional.
            start_timeout (Optional[float]): Give up with nothing if no speech has started within this many.
                Optional.

        Returns:
            np.ndarray: The values, as an array.
        """
        frames = []
        before: deque = deque(maxlen=PRE_ROLL)               # the sound just before you were noticed: a soft "h" or "s" is in it
        silence_counter = 0
        speech_started = False
        start_time = time.time()

        # 30ms frames at 16kHz = 480 samples (webrtcvad requires 10/20/30ms)
        chunk_size = 480
        ear = None
        if getattr(self, "smart_end", False):
            from core.turn_end import Listener
            ear = Listener(30, self.silence_frames * 30)

        partial_thread = None
        partial_stop = threading.Event()
        if on_partial is not None:
            partial_thread = threading.Thread(
                target=self._partial_transcribe_loop,
                args=(frames, partial_stop, on_partial),
                daemon=True,
                name="STTPartialTranscribe",
            )
            partial_thread.start()

        try:
            try:
                with sd.InputStream(samplerate=self.samplerate, channels=1, dtype='int16') as stream:
                    while True:
                        data, _ = stream.read(chunk_size)
                        now = time.time()
                        audio_bytes = data.tobytes()

                        is_speech = self.vad.is_speech(audio_bytes, self.samplerate)

                        if is_speech:
                            if not speech_started:
                                print("[Speech detected]")
                                speech_started = True
                                start_time = now             # the time you took to begin doesn't shorten what you may say
                                frames.extend(before)
                            silence_counter = 0
                            frames.append(data)
                        else:
                            if speech_started:
                                silence_counter += 1
                                frames.append(data)
                            else:
                                before.append(data)

                        # Stop after `silence_frames` consecutive non-speech VAD
                        # frames (each frame is 30ms), i.e. ~silence_frames*30ms
                        # of continuous silence following detected speech.
                        if speech_started and (ear.over(silence_counter, lambda: np.concatenate(frames[-267:]).reshape(-1).astype("float32") / 32768.0) if ear is not None else silence_counter > self.silence_frames):
                            print("[Silence detected → stopping]")
                            break

                        if now - start_time > max_duration:
                            print("[Timeout reached]")
                            break

                        if start_timeout is not None and not speech_started and now - start_time > start_timeout:
                            break

            except Exception as e:
                print(f"Recording error: {e}", file=sys.stderr)
                return np.array([], dtype="float32")
        finally:
            partial_stop.set()
            if partial_thread is not None:
                partial_thread.join(timeout=2.0)

        if not frames:
            return np.array([], dtype="float32")

        audio = np.concatenate(frames).astype("float32") / 32768.0
        return audio

    def _partial_transcribe_loop(
        self,
        frames: list,
        stop_event: threading.Event,
        on_partial: Callable[[str], None],
        interval: float = 1.2,
    ) -> None:
        """Background loop for listen_once(on_partial=...): periodically
        re-transcribes whatever's been recorded so far and reports it,
        so a caller (e.g. a live-caption display) can show recognition
        progress well before the user stops talking.

        Best-effort and approximate by design: faster-whisper has no
        true incremental/streaming decode mode here, so this just re-runs
        a full transcription over the growing buffer each pass — it costs
        real CPU/GPU time on top of the eventual final transcription, and
        wording can change between passes as more context arrives (the
        same way live captions elsewhere sometimes correct themselves).
        Runs on a separate thread so it never blocks the tight audio-read
        loop in _record_until_silence(); never raises — a transcription
        error here is skipped and does not affect the real recording.

        Args:
            frames (list): The pieces of sound.
            stop_event (threading.Event): Set to end the work.
            on_partial (Callable[[str], None]): Gets the words that were understood so far.
            interval (float): How many seconds between two looks. Defaults to ``1.2``.
        """
        last_len = 0
        min_samples = int(self.samplerate * 0.3)
        while not stop_event.wait(interval):
            snapshot = list(frames)  # frames.append() is atomic in CPython
            if not snapshot or len(snapshot) == last_len:
                continue
            last_len = len(snapshot)
            try:
                audio = np.concatenate(snapshot).astype("float32") / 32768.0
                if len(audio) < min_samples:
                    continue
                text = self._transcribe(audio, careful=False)
                if text:
                    on_partial(text)
            except Exception:
                continue

    def _likely(self, audio: np.ndarray) -> list:
        """Your languages, the likeliest first. Whisper alone takes Hindi for Urdu, or a short "yes" for Welsh.

        Args:
            audio (np.ndarray): Audio samples.

        Returns:
            list: Two codes when it could be either, otherwise one; empty lets the model decide.
        """
        mine = getattr(self, "languages", None)
        if not mine:
            return []
        if len(mine) == 1:
            return [mine[0]]
        try:
            _, _, every = self.model.detect_language(audio)
            sure = dict(every)
            # What sounds like Urdu to the model is Hindi here; the difference is only in the writing.
            score = {x: sure.get(x, 0.0) + (sure.get("ur", 0.0) if x == "hi" and "ur" not in mine else 0.0) for x in mine}
            first, second = sorted(mine, key=lambda x: -score[x])[:2]
            return [first, second] if score[second] >= 0.35 * score[first] else [first]
        except Exception:
            logging.getLogger(__name__).debug("the language couldn't be told", exc_info=True)
            return [mine[0]]

    def _spoken(self, audio: np.ndarray) -> Optional[str]:
        """Which of your languages it is.

        Args:
            audio (np.ndarray): Audio samples.

        Returns:
            Optional[str]: The code; None lets the model decide.
        """
        return next(iter(self._likely(audio)), None)

    def _read(self, audio: np.ndarray, language: Optional[str], beam: int = 3) -> tuple:
        """One reading by the model.

        Args:
            audio (np.ndarray): Audio samples.
            language (Optional[str]): The code; None lets the model decide.
            beam (int): How many possibilities it follows at a time. Defaults to ``3``.

        Returns:
            tuple: The words, and how sure it was (None when it didn't say).
        """
        given = hearing.prompt(language)
        segments, _ = self.model.transcribe(audio, language=language, beam_size=beam, initial_prompt=given,
                                            condition_on_previous_text=False, temperature=0.0)
        parts = hearing.spoken_parts(segments)
        text = " ".join(s.text.strip() for s in parts).strip()
        if hearing.echo(text, given) or hearing.looping(text):                                                              # it repeated the names because nobody spoke
            return "", None
        return text, hearing.sureness(parts)

    def _transcribe(self, audio: np.ndarray, careful: bool = True) -> str:
        """Transcribe audio array using Whisper. An unsure reading is tried again in another way, and the surer one counts.

        Args:
            audio (np.ndarray): Audio samples.
            careful (bool): Whether to try again when unsure; captions while you speak don't. Defaults to ``True``.

        Returns:
            str: The text.
        """
        try:
            if hearing.faint(audio, self.samplerate):                                              # made louder, noise turns into invented words
                print("Got: (nothing, the recording is only noise)")
                return ""
            audio = hearing.level(audio)
            could = self._likely(audio) if self.language == "auto" else [self.language]
            language = could[0] if could else None
            text, sure = self._read(audio, language)
            if careful and len(could) > 1 and text:                                                # English with an accent, or Hindi?
                other, how = self._read(audio, could[1])
                if other and sure is not None and how is not None and how > sure + 0.15:
                    language, text, sure = could[1], other, how
            if careful and text and sure is not None and sure < hearing.UNSURE:
                cleaner = getattr(self, "noise_filter", None)
                again = cleaner.filter(audio, self.samplerate) if cleaner is not None else audio     # only now: cleaning also takes parts of words away
                other, how = self._read(again, language, beam=5)
                if other and how is not None and how > sure:
                    text, sure = other, how
            from core.devanagari import romanise
            text = hearing.correct(romanise(tidy(text)))
            print(f"Got: {text}")
            return text
        except Exception as e:
            print(f"Transcription error: {e}", file=sys.stderr)
            return ""