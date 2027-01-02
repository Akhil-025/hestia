"""
modules/orpheus/voices.py

A company of actors: characters from a giant to a small girl, in more than twenty languages. The words are spoken by the voices of
Microsoft Edge, by Groq or Gemini when you ask for an actor who plays a mood, and by the voice of this computer when the internet is
away. The characters are made with pitch, pace and a little sound work, not by copying anybody.
"""
from __future__ import annotations

import base64
import logging
import re
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from core import api_hub as hub
from core import cloud_gate, creative

logger = logging.getLogger(__name__)

#: language: code, female and male voice of Edge
LANGUAGES: dict[str, tuple[str, str, str]] = {
    "english": ("en", "en-US-EmmaNeural", "en-US-AndrewNeural"), "indian english": ("en", "en-IN-NeerjaNeural", "en-IN-PrabhatNeural"), "british english": ("en", "en-GB-SoniaNeural", "en-GB-RyanNeural"), "australian english": ("en", "en-AU-NatashaNeural", "en-AU-WilliamNeural"),
    "hindi": ("hi", "hi-IN-SwaraNeural", "hi-IN-MadhurNeural"), "marathi": ("mr", "mr-IN-AarohiNeural", "mr-IN-ManoharNeural"), "tamil": ("ta", "ta-IN-PallaviNeural", "ta-IN-ValluvarNeural"), "telugu": ("te", "te-IN-ShrutiNeural", "te-IN-MohanNeural"), "gujarati": ("gu", "gu-IN-DhwaniNeural", "gu-IN-NiranjanNeural"),
    "kannada": ("kn", "kn-IN-SapnaNeural", "kn-IN-GaganNeural"), "malayalam": ("ml", "ml-IN-SobhanaNeural", "ml-IN-MidhunNeural"), "bengali": ("bn", "bn-IN-TanishaaNeural", "bn-IN-BashkarNeural"), "urdu": ("ur", "ur-IN-GulNeural", "ur-IN-SalmanNeural"),
    "spanish": ("es", "es-ES-ElviraNeural", "es-ES-AlvaroNeural"), "french": ("fr", "fr-FR-DeniseNeural", "fr-FR-HenriNeural"), "german": ("de", "de-DE-KatjaNeural", "de-DE-ConradNeural"), "italian": ("it", "it-IT-ElsaNeural", "it-IT-DiegoNeural"), "portuguese": ("pt", "pt-BR-FranciscaNeural", "pt-BR-AntonioNeural"),
    "russian": ("ru", "ru-RU-SvetlanaNeural", "ru-RU-DmitryNeural"), "japanese": ("ja", "ja-JP-NanamiNeural", "ja-JP-KeitaNeural"), "korean": ("ko", "ko-KR-SunHiNeural", "ko-KR-InJoonNeural"), "chinese": ("zh", "zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural"), "arabic": ("ar", "ar-SA-ZariyahNeural", "ar-SA-HamedNeural"),
}


@dataclass(frozen=True)
class Actor:
    """How a character speaks."""

    says: str                          # what it is like
    female: bool = False
    pitch: int = 0                     # Hz
    rate: int = 0                      # per cent
    sound: str = ""                    # an ffmpeg filter
    english: str = ""                  # a voice that suits it better in English
    mood: str = ""                     # for actors who play


_BIG = "asetrate=24000*{0},aresample=24000,atempo={1}"
ACTORS: dict[str, Actor] = {
    "narrator": Actor("a warm storyteller", False, 0, -5, "", "en-US-AndrewNeural", "warm, unhurried storytelling"), "narratress": Actor("a warm storyteller, a woman", True, 0, -5, "", "en-US-AvaNeural", "warm, unhurried storytelling"),
    "woman": Actor("a clear woman's voice", True, 0, 0, "", "en-US-EmmaNeural"), "man": Actor("a clear man's voice", False, 0, 0, "", "en-US-BrianNeural"),
    "young woman": Actor("bright and quick", True, 12, 6, "", "en-US-AriaNeural", "bright and lively"), "young man": Actor("light and quick", False, 12, 6, "", "en-US-GuyNeural", "light and lively"),
    "girl": Actor("a small girl", True, 40, 4, "", "en-US-AnaNeural", "a playful child"), "boy": Actor("a small boy", True, 28, 6, "", "en-GB-MaisieNeural", "a cheeky child"),
    "old man": Actor("slow and rough", False, -14, -18, "tremolo=f=5.5:d=0.18,lowpass=f=5200", "en-US-RogerNeural", "a tired, wise old man"), "old woman": Actor("slow and thin", True, -10, -16, "tremolo=f=6:d=0.2,highpass=f=220", "en-US-MichelleNeural", "a kind, frail old woman"),
    "deep": Actor("very low, for trailers", False, -24, -8, "bass=g=6:f=110", "en-US-ChristopherNeural", "a deep, dramatic trailer voice"), "soft": Actor("near and quiet", True, -4, -14, "volume=0.8,lowpass=f=6500", "en-US-JennyNeural", "soft and intimate, almost whispering"),
    "giant": Actor("huge and slow", False, -20, 0, _BIG.format("0.78", "1.06") + ",bass=g=8:f=90,aecho=0.8:0.6:40:0.25", "en-US-ChristopherNeural"), "monster": Actor("growling", False, -20, 0, _BIG.format("0.7", "1.15") + ",acrusher=level_in=1:level_out=1:bits=9:mode=log:aa=1,bass=g=7", "en-US-ChristopherNeural"),
    "goblin": Actor("small and shrill", False, 20, 8, _BIG.format("1.3", "0.86"), "en-US-EricNeural"), "chipmunk": Actor("tiny and fast", True, 30, 0, _BIG.format("1.5", "0.8")), "robot": Actor("flat metal", False, 0, -4, "afftfilt=real='hypot(re,im)*sin(0)':imag='hypot(re,im)*cos(0)':win_size=512:overlap=0.75", "en-US-SteffanNeural"),
    "alien": Actor("from elsewhere", False, 10, -6, "chorus=0.6:0.8:45|60:0.4|0.32:0.25|0.4:2|1.3,flanger=delay=6:depth=5", "en-US-EricNeural"), "ghost": Actor("hollow and far", True, -10, -20, "aecho=0.7:0.75:180|340:0.45|0.3,highpass=f=300", "en-GB-SoniaNeural"),
    "witch": Actor("cracked and sly", True, 22, -6, "tremolo=f=8:d=0.3,highpass=f=350", "en-GB-LibbyNeural", "a sly, cackling witch"), "wizard": Actor("old and grand", False, -18, -12, "aecho=0.8:0.6:70:0.2,bass=g=3", "en-GB-ThomasNeural", "an ancient, grand wizard"), "villain": Actor("cold and slow", False, -16, -14, "bass=g=4:f=130", "en-GB-RyanNeural", "cold, slow and threatening"),
    "hero": Actor("firm and bright", False, 2, 4, "", "en-US-GuyNeural", "brave and determined"), "announcer": Actor("a stadium speaker", False, 6, 4, "aecho=0.8:0.7:120|240:0.35|0.2,acompressor", "en-US-RogerNeural", "an excited stadium announcer"), "radio": Actor("an old radio", False, 0, 4, "highpass=f=350,lowpass=f=3200,acompressor=ratio=6", "en-US-EricNeural", "a 1940s radio host"),
    "telephone": Actor("through a telephone", True, 0, 0, "highpass=f=400,lowpass=f=3000"), "news": Actor("a news reader", True, 0, 6, "", "en-US-JennyNeural", "a neutral news reader"),
}
_ALIKE = (("old woman", r"grandm|granny|dadi|nani|old (?:woman|lady)|elderly woman"), ("old man", r"grandpa|grandf|dada|nana\b|old (?:man|guy)|elderly|baba"), ("girl", r"\b(?:little |small )?girl|daughter|baby|princess"), ("boy", r"\bboy|child|\bkid\b|son\b"), ("deep", r"deep|trailer|bass|baritone|low voice"), ("soft", r"soft|whisper|asmr|calm|gentle|bedtime"),
          ("giant", r"giant|ogre|troll|huge"), ("monster", r"monster|demon|beast|dragon|rakshas"), ("goblin", r"goblin|gnome|elf|imp\b"), ("chipmunk", r"chipmunk|squeaky|mouse|squirrel|cartoon"), ("robot", r"robot|android|machine|computer|cyborg"), ("alien", r"alien"), ("ghost", r"ghost|spirit|spooky|bhoot"), ("witch", r"witch"), ("wizard", r"wizard|sorcerer|sage|rishi"), ("villain", r"villain|evil|killer"), ("hero", r"\bhero\b|warrior|soldier|king\b"),
          ("announcer", r"announcer|stadium|commentator"), ("radio", r"radio"), ("telephone", r"tele(?:phone)?|phone call"), ("news", r"news|anchor"), ("narratress", r"(?:female|woman) (?:narrator|storyteller)|narratress"), ("narrator", r"narrator|storyteller|audiobook"), ("young woman", r"young (?:woman|lady)|teen(?:age)? girl|bright female"), ("young man", r"young (?:man|guy)|teen(?:age)? boy"), ("woman", r"female|wom[ae]n|lady|mother|queen|she\b|soprano|alto"), ("man", r"\bmale|\bman\b|guy|father|he\b|tenor"))


def actor(words: str, default: str = "narrator") -> str:
    """The character that some words describe.

    Args:
        words (str): Such as "a creepy old man".
        default (str): When none fits. Defaults to ``'narrator'``.

    Returns:
        str: The character that some words describe.
    """
    w = (words or "").lower().strip()
    return w if w in ACTORS else next((k for k, rx in _ALIKE if re.search(rx, w)), default)


def language(words: str, default: str = "") -> str:
    """The language that some words name, or that their letters show.

    Args:
        words (str): Any text.
        default (str): When there is no sign. Defaults to ``''``.

    Returns:
        str: Of ``LANGUAGES``, or the default.
    """
    m = re.search(r"\b(" + "|".join(sorted(LANGUAGES, key=len, reverse=True)) + r")\b", (words or "").lower())
    if m:
        return m[1]
    for lo, hi, name in ((0x900, 0x97F, "hindi"), (0x980, 0x9FF, "bengali"), (0xA80, 0xAFF, "gujarati"), (0xB80, 0xBFF, "tamil"), (0xC00, 0xC7F, "telugu"), (0xC80, 0xCFF, "kannada"), (0xD00, 0xD7F, "malayalam"), (0x600, 0x6FF, "urdu"), (0x400, 0x4FF, "russian"), (0x3040, 0x30FF, "japanese"), (0xAC00, 0xD7AF, "korean"), (0x4E00, 0x9FFF, "chinese")):
        if sum(lo <= ord(c) <= hi for c in words or "") >= 3:
            return name
    return default


def pieces(text: str, most: int) -> list[str]:
    """A long text in parts that end with a sentence.

    Args:
        text (str): The text.
        most (int): The most letters in a part.

    Returns:
        list[str]: The parts.
    """
    out, now = [], ""
    for s in re.split(r"(?<=[.!?।\n])\s+", text.strip()):
        while len(s) > most:
            cut = s.rfind(" ", 0, most)
            cut = cut if cut > most // 2 else most
            out += [now, s[:cut].strip()]
            now, s = "", s[cut:].strip()
        if len(now) + len(s) + 1 > most:
            out.append(now)
            now = s
        else:
            now = f"{now} {s}".strip()
    return [p for p in [*out, now] if p]


def _edge(text: str, a: Actor, lang: str, out: Path) -> str:
    """Speak with a voice of Edge.

    Args:
        text (str): The words.
        a (Actor): Who.
        lang (str): Of ``LANGUAGES``.
        out (Path): The mp3 to write.

    Returns:
        str: Who spoke.

    Raises:
        ValueError: When the package or the service is missing.
    """
    try:
        import edge_tts
    except ImportError as exc:
        raise ValueError("The voices of Edge need one package: pip install edge-tts") from exc
    hub.need("edgevoices")
    cloud_gate.guard("edgevoices", text)
    hub.spend("edgevoices")
    _, f, m = LANGUAGES[lang]
    voices = dict.fromkeys((a.english if a.english and lang == "english" else f if a.female else m, f if a.female else m, m if a.female else f))
    for voice in voices:                                          # a name can be retired; then the language's usual voice speaks
        try:
            edge_tts.Communicate(text, voice, rate=f"{a.rate:+d}%", pitch=f"{a.pitch:+d}Hz").save_sync(str(out))
            if out.exists() and out.stat().st_size > 500:
                return "Microsoft Edge voices"
        except Exception as exc:
            logger.info("The Edge voice %s failed (%s).", voice, type(exc).__name__)
            if type(exc).__name__ != "NoAudioReceived":
                break
    raise ValueError("The voices of Edge can't be reached")


def _played(text: str, a: Actor, out: Path) -> str:
    """Speak with an actor that plays a mood: Gemini, or Groq's Orpheus for English.

    Args:
        text (str): The words.
        a (Actor): Who.
        out (Path): The wav to write.

    Returns:
        str: Who spoke.

    Raises:
        ValueError: When neither can.
    """
    why = "That needs a free key from Google Gemini or Groq"
    if hub.ready("gemini"):
        try:
            model = str(creative.setting("gemini_voice_model", "gemini-3.8-flash-lite-tts"))
            d = hub.get("gemini", f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", headers={"x-goog-api-key": hub.key("GEMINI_API_KEY")}, ttl=0, timeout=90, bare=True, largest=40_000_000,
                        body={"contents": [{"parts": [{"text": f"Say it like {a.mood or a.says}: {text}"}]}], "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore" if a.female else "Charon"}}}}})
            pcm = base64.b64decode(d["candidates"][0]["content"]["parts"][0]["inlineData"]["data"])
            with wave.open(str(out), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(24000)
                w.writeframes(pcm)
            return "Google Gemini"
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            why = str(exc) if isinstance(exc, ValueError) else "Gemini gave no sound"
    if hub.ready("groq") and text.isascii():
        parts = []
        for p in pieces(text, 190):                               # the most that Groq takes at once
            parts.append(hub.get("groq", "https://api.groq.com/openai/v1/audio/speech", body={"model": "canopylabs/orpheus-v1-english", "voice": "hannah" if a.female else "troy", "input": p, "response_format": "wav"}, kind="bytes", ttl=0, timeout=60, largest=40_000_000))
        _join(parts, out)
        return "Groq (Orpheus)"
    raise ValueError(why)


def _join(parts: list[bytes], out: Path) -> None:
    """Put wav files one after the other.

    Args:
        parts (list[bytes]): Their content.
        out (Path): The file to write.
    """
    with tempfile.TemporaryDirectory() as d:
        names = []
        for i, b in enumerate(parts):
            p = Path(d) / f"{i}.wav"
            p.write_bytes(b)
            names.append(p)
        (Path(d) / "l.txt").write_text("".join(f"file '{p.as_posix()}'\n" for p in names), encoding="utf-8")
        run(["-f", "concat", "-safe", "0", "-i", str(Path(d) / "l.txt"), str(out)])


def _own(text: str, a: Actor, out: Path) -> str:
    """Speak with the voice of this computer.

    Args:
        text (str): The words.
        a (Actor): Who.
        out (Path): The wav to write.

    Returns:
        str: Who spoke.

    Raises:
        ValueError: When it has none.
    """
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if exe:
        subprocess.run([exe, "-v", "en+f3" if a.female else "en+m3", "-p", str(max(5, min(95, 50 + a.pitch))), "-s", str(160 + a.rate), "-w", str(out), "--stdin"], input=text.encode(), check=True, capture_output=True, timeout=120)
        return "the voice of this computer"
    try:
        import pyttsx3
        e = pyttsx3.init()
        for v in e.getProperty("voices") or []:
            if a.female == bool(re.search(r"zira|heera|hazel|female|susan|kalpana", str(v.name), re.I)):
                e.setProperty("voice", v.id)
                break
        e.setProperty("rate", int(180 * (1 + a.rate / 100)))
        e.save_to_file(text, str(out))
        e.runAndWait()
    except Exception as exc:
        raise ValueError("No voice is there: the internet ones don't answer, and this computer has none") from exc
    if not out.exists() or out.stat().st_size < 1000:
        raise ValueError("The voice of this computer gave no sound")
    return "the voice of this computer"


def run(args: list[str], timeout: float = 1800) -> None:
    """Run ffmpeg.

    Args:
        args (list[str]): Its arguments.
        timeout (float): Seconds. Defaults to ``1800``.

    Raises:
        ValueError: When it is missing or fails.
    """
    exe = shutil.which("ffmpeg")
    if not exe:
        raise ValueError("Songs, voices and films need ffmpeg. On Windows run \"winget install Gyan.FFmpeg\", then start me again")
    r = subprocess.run([exe, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *args], capture_output=True, timeout=timeout)
    if r.returncode:
        logger.warning("ffmpeg failed: %s", r.stderr.decode(errors="replace")[-600:])
        raise ValueError("ffmpeg couldn't put that together; the log says why")


def length(path: Path) -> float:
    """How long a sound or film is.

    Args:
        path (Path): The file.

    Returns:
        float: Seconds; 0 when it can't be read.
    """
    exe = shutil.which("ffprobe")
    if not exe:
        return 0.0
    r = subprocess.run([exe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=60, encoding="utf-8", errors="replace")
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def speak(text: str, out: Path, who: str = "narrator", lang: str = "english", play: bool = False, near: bool = False) -> str:
    """Speak a text into an mp3.

    Args:
        text (str): The words.
        out (Path): The mp3 to write.
        who (str): Of ``ACTORS``. Defaults to ``'narrator'``.
        lang (str): Of ``LANGUAGES``. Defaults to ``'english'``.
        play (bool): Whether an actor should play the mood, which needs a key. Defaults to ``False``.
        near (bool): Whether only the voice of this computer may read it, because the text is yours. Defaults to ``False``.

    Returns:
        str: Who spoke.

    Raises:
        ValueError: When no voice is there.
    """
    a, why = ACTORS[who], []
    words = re.sub(r"[*_#`]+", "", text).strip()
    if not words:
        raise ValueError("There is nothing to say")
    with tempfile.TemporaryDirectory() as d:
        ways = [("p.wav", lambda p: _played(words, a, p))] if play else []
        ways += [("e.mp3", lambda p: _edge(words, a, lang, p))]
        if not play:
            ways.append(("p.wav", lambda p: _played(words, a, p)))
        if near:
            ways = []
        if near or lang.endswith("english"):
            ways.append(("o.wav", lambda p: _own(words, a, p)))
        for name, way in ways:
            raw = Path(d) / name
            try:
                by = way(raw)
            except ValueError as exc:
                why.append(str(exc))
                continue
            sound = a.sound if not (play and name == "p.wav") else ""
            run(["-i", str(raw), "-af", ",".join(x for x in ("aresample=24000", sound, "loudnorm=I=-17:TP=-1.5") if x), "-ar", "44100", "-b:a", "160k", str(out)])
            return by
    raise ValueError("; ".join(dict.fromkeys(w.rstrip(".") for w in why)))
