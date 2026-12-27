"""
tests/test_studio.py

Orpheus's studio and Metis's ideas: what goes to which service, what happens when none answers, films that can really be played, and
what isn't made. No test asks the internet.
"""
from __future__ import annotations

import base64
import io
import json
import re
import shutil
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import api_hub as hub
from core import book, creative, skills, spaces
from core.jobs import Jobs
from modules.metis import muse_skills
from modules.metis.skills import SKILLS as METIS
from modules.orpheus import compose, film, pictures, studio, voices
from modules.orpheus.skills import SKILLS as ORPHEUS

ROOT = Path(__file__).resolve().parent.parent
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg isn't installed")


class Reply:
    """An answer of a service."""

    def __init__(self, body, code=200):
        """Keep it.

        Args:
            body: JSON, text or bytes.
            code: The status.
        """
        self.content = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode()
        self.status_code, self.text = code, self.content.decode(errors="replace")

    def json(self):
        """The body as JSON.

        Returns:
            Any: It.
        """
        return json.loads(self.text)


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    """Empty stores, no keys, no internet and no waiting.

    Args:
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(book, "_open", {})
    for k in ("HF_TOKEN", "GROQ_API_KEY", "GEMINI_API_KEY", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID", "AIHORDE_API_KEY", *(e for s in hub.SERVICES for e in s.env)):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(pictures, "_free_at", {})
    monkeypatch.setattr(pictures.time, "sleep", lambda s: None)
    monkeypatch.setattr(creative, "_config", {})
    monkeypatch.setattr(creative, "local", None)
    monkeypatch.setattr(hub, "_minute", {})
    hub.configure({}, None, str(tmp_path / "usage.json"))
    hub._cache.clear()

    def nobody(*a, **k):
        """No service answers.

        Args:
            *a: Unused.
            **k: Unused.

        Raises:
            ConnectionError: Always.
        """
        raise hub.requests.ConnectionError("offline")
    monkeypatch.setattr(hub, "sender", nobody)


def tone(path, seconds=1.0):
    """Write a short sound.

    Args:
        path: The file.
        seconds: Its length.

    Returns:
        str: Who made it.
    """
    voices.run(["-f", "lavfi", "-i", f"sine=frequency=300:duration={seconds}", str(path)])
    return "a test voice"


@pytest.fixture
def orp(tmp_path, monkeypatch):
    """Orpheus with a studio whose jobs run when a test says so, and with a voice.

    Args:
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.

    Returns:
        OrpheusEngine: The module; ``done()`` runs the jobs, ``told`` holds what was announced.
    """
    from modules.orpheus.engine import OrpheusEngine
    o = OrpheusEngine(db_path=tmp_path / "o.db")
    q = Jobs(str(tmp_path / "jobs.db"))
    o.told = []
    q.tell = o.told.append
    o.studio.attach(q)
    o.studio.script = lambda name: muse_skills.script_for_film({"name": name})
    monkeypatch.setattr(voices, "_edge", lambda text, a, lang, out: tone(out, 0.4 + len(text) / 60))

    def done():
        """Run all jobs.

        Returns:
            dict: The last work.
        """
        while q.run_one():
            pass
        return o.studio.works()[-1]
    o.done = done
    return o


def tell(engine, text, table=ORPHEUS, **more):
    """Say something.

    Args:
        engine: The module.
        text: The words.
        table: Its abilities.
        **more: More details.

    Returns:
        dict: The answer.
    """
    hit = table.match(text)
    assert hit, f"not understood: {text}"
    return table.handle(engine, hit[0].intent, {"raw_query": text, **more})


def jpg(size=(64, 64)):
    """A small picture.

    Args:
        size: Width and height.

    Returns:
        bytes: It.
    """
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", size, (200, 40, 40)).save(b, "JPEG")
    return b.getvalue()


def wav(seconds=5.0):
    """A sound as wav.

    Args:
        seconds: Its length.

    Returns:
        bytes: It.
    """
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x10\x20" * int(8000 * seconds))
    return b.getvalue()


PLAN = {"title": "The Last Lamp", "music": "sad piano", "cast": {"Mira": {"look": "small girl, yellow raincoat", "voice": "girl"}}, "scenes": [
    {"show": "A lighthouse in a storm at night", "say": [{"who": "narrator", "words": "The lamp went out."}]}, {"show": "Mira climbs a stair", "say": [{"who": "Mira", "words": "I am not afraid."}]}, {"show": "The sea at dawn", "say": "Morning came."}]}


# -- who is asked ------------------------------------------------------------------------------------------------------------

def test_a_space_gets_its_parts_by_name(monkeypatch):
    """Parts are filled in by name, unknown ones left out, defaults kept, and the token goes only in its header.

    Args:
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    sent = []
    info = {"named_endpoints": {"/generate": {"parameters": [{"parameter_name": "prompt", "parameter_has_default": False}, {"parameter_name": "steps", "parameter_has_default": True, "parameter_default": 8}, {"parameter_name": "lyrics", "parameter_has_default": False}]}}}

    def send(verb, url, **k):
        """Play the Space.

        Args:
            verb: The method.
            url: The address.
            **k: The rest.

        Returns:
            Reply: Its answer.
        """
        sent.append((verb, url, k))
        assert k["headers"]["X-HF-Authorization"] == "Bearer hf_secret" and "hf_secret" not in url and k["allow_redirects"] is False
        return Reply(info) if url.endswith("/info") else Reply({"event_id": "e1"}) if verb == "POST" else Reply('event: heartbeat\ndata: null\n\nevent: complete\ndata: ["ok"]\n\n')
    monkeypatch.setattr(hub, "sender", send)
    assert spaces.call("victor/ace-step-jam", "generate", lyrics="la", prompt="pop", colour="red") == ["ok"]
    assert sent[1][2]["json"] == {"data": ["pop", 8, "la"]} and sent[1][1] == "https://victor-ace-step-jam.hf.space/gradio_api/call/generate"
    with pytest.raises(ValueError, match="changed"):
        spaces.call("victor/ace-step-jam", "generate", prompt="pop")
    with pytest.raises(ValueError, match="no longer offers"):
        spaces.call("victor/ace-step-jam", "sing", prompt="pop")
    with pytest.raises(ValueError):
        spaces.home("evil.example/x/y")
    monkeypatch.setattr(hub, "sender", lambda verb, url, **k: Reply(info) if url.endswith("/info") else Reply({"event_id": "e"}) if verb == "POST" else Reply('event: error\ndata: "You have exceeded your free GPU quota"\n\n'))
    with pytest.raises(ValueError, match="used up"):
        spaces.call("victor/ace-step-jam", "generate", prompt="a", lyrics="b")


def test_new_texts_go_out_and_yours_stay(monkeypatch, orp):
    """A new story is written by a free model; a text of yours is worked on by the local one, unless you allow it.

    Args:
        monkeypatch: Pytest's monkeypatch.
        orp: Orpheus.
    """
    out, here = [], []
    monkeypatch.setattr(hub, "sender", lambda verb, url, **k: out.append((url, k.get("json"))) or Reply("A tale from afar."))
    monkeypatch.setattr("modules.orpheus.engine.generate", lambda prompt, **k: here.append(prompt) or "Local words.")
    orp.handle("write_story", {"topic": "a fox"}, {})
    assert not out and len(here) == 1                            # without main nothing goes out
    monkeypatch.setattr(creative, "local", lambda p, j: here.append(p) or "Local words.")
    r = orp.handle("write_story", {"topic": "a fox"}, {})
    assert "A tale from afar" in r["response"] and "text.pollinations.ai" in out[0][0] and len(here) == 1
    n = len(out)
    orp.handle("continue_writing", {"text": "My secret diary says"}, {})
    assert len(out) == n and "secret diary" in here[-1]
    creative.configure({"cloud": False})
    orp.handle("write_story", {"topic": "a fox"}, {})
    assert len(out) == n


def test_json_is_found_and_asked_for_twice(monkeypatch):
    """Words around the JSON do no harm; a useless answer is asked again once, then given up.

    Args:
        monkeypatch: Pytest's monkeypatch.
    """
    says = ["Sorry, I can't.", 'Here it is:\n```json\n{"a": [1, 2]}\n``` Enjoy {it}!']
    monkeypatch.setattr(creative, "local", lambda p, j: says.pop(0))
    assert creative.write_json("x", lambda d: len(d["a"]) == 2) == ({"a": [1, 2]}, "the model on this computer")
    monkeypatch.setattr(creative, "local", lambda p, j: '{"b": 1}')
    with pytest.raises(ValueError, match="twice"):
        creative.write_json("x", lambda d: d["a"])
    monkeypatch.setattr(creative, "local", None)
    with pytest.raises(ValueError, match="Ollama"):
        creative.write("x")


def test_pictures_go_down_the_list(monkeypatch, tmp_path):
    """Cloudflare with a key, else Pollinations, else the Horde, else painted; a page instead of a picture isn't taken for one.

    Args:
        monkeypatch: Pytest's monkeypatch.
        tmp_path: A folder.
    """
    from PIL import Image
    asked = []

    def send(verb, url, **k):
        """Play the services.

        Args:
            verb: The method.
            url: The address.
            **k: The rest.

        Returns:
            Reply: Their answers.
        """
        asked.append(url.split("/")[2])
        if "cloudflare" in url:
            return Reply({"result": {"image": base64.b64encode(jpg()).decode()}})
        if "pollinations" in url:
            assert "safe" in k["params"] and max(k["params"]["width"], k["params"]["height"]) <= 768
            return Reply("<!DOCTYPE html>Free limit reached")
        if url.endswith("async"):
            assert k["json"]["nsfw"] is False and k["json"]["r2"] is False and k["headers"]["apikey"] == "0000000000" and k["json"]["params"]["width"] % 64 == 0
            return Reply({"id": "h1"}, 202 if False else 200)
        return Reply({"done": True}) if "check" in url else Reply({"generations": [{"img": base64.b64encode(jpg()).decode()}]})
    monkeypatch.setattr(hub, "sender", send)
    p = tmp_path / "a.jpg"
    assert pictures.picture("a boat", p) == "AI Horde" and Image.open(p).size == (1280, 720) and asked[0] == "image.pollinations.ai"
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "t")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc")
    asked.clear()
    assert pictures.picture("a boat", p, shape="tall") == "Cloudflare Workers AI" and Image.open(p).size == (720, 1280) and len(asked) == 1
    creative.configure({"cloud": False})
    asked.clear()
    assert pictures.picture("a boat on a lake at night", p) == "my own brush" and not asked
    with pytest.raises(ValueError, match="switched off"):
        pictures.picture("a boat", p, paint_too=False)


# -- what isn't made ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("wish", ["paint a nude woman", "make a film about a sexy vampire", "make a song sung by Arijit Singh", "say hello in the voice of Amitabh Bachchan"])
def test_some_things_arent_made(orp, wish):
    """Sexual content and the voices of real people are refused, and nothing is queued.

    Args:
        orp: Orpheus.
        wish: The request.
    """
    hit = ORPHEUS.match(wish)
    if hit:
        r = tell(orp, wish)
        assert r["data"]["status"] == "cannot" and re.search(r"don't (?:make|copy)", r["response"])
    else:
        with pytest.raises(ValueError):
            creative.decent(wish)
    assert not orp.studio.works()
    creative.decent("a song in the voice of An old sailor, sounds like Deep thunder")
    creative.decent("a film about Middlesex and a naked mole".replace("naked ", ""))


# -- the band and the voices -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(compose.STYLES))
def test_the_band_plays_every_style(name, tmp_path):
    """The length is right, it isn't silent, and it doesn't clip.

    Args:
        name: The style.
        tmp_path: A folder.
    """
    import numpy as np
    out = tmp_path / "m.wav"
    r = compose.play(f"{name} music", 11, out, 3)
    with wave.open(str(out)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels())
        assert w.getnframes() == 11 * compose.RATE and w.getnchannels() == 2
    assert 45 <= r["bpm"] <= 185 and np.abs(x).max() < 32767 and np.sqrt((x.astype(float) ** 2).mean()) > 500
    assert compose.style_of(name) == name


def test_the_same_wish_sounds_the_same_and_another_seed_differs(tmp_path):
    """A piece can be made again.

    Args:
        tmp_path: A folder.
    """
    a, b, c = (tmp_path / f"{i}.wav" for i in "abc")
    compose.play("sad piano", 8, a, 1)
    compose.play("sad piano", 8, b, 1)
    compose.play("sad piano", 8, c, 2)
    assert a.read_bytes() == b.read_bytes() != c.read_bytes()
    assert compose.play("jazz at 90 bpm", 5, a)["bpm"] == 90
    for k in set(compose.SOUNDS.values()):
        assert compose.ambience(k, 8, a).stat().st_size > 100_000, k


@needs_ffmpeg
@pytest.mark.parametrize("who", list(voices.ACTORS))
def test_every_character_can_speak(who, tmp_path, monkeypatch):
    """The sound work of each character runs in ffmpeg and leaves something to hear.

    Args:
        who: The character.
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.setattr(voices, "_edge", lambda text, a, lang, out: tone(out, 1.5))
    assert voices.speak("Hello there", tmp_path / "v.mp3", who) == "a test voice"
    assert 1.0 < voices.length(tmp_path / "v.mp3") < 3.2
    assert voices.actor(who) == who


def test_words_find_their_character_and_language():
    """Descriptions, languages by name and by script, and singers."""
    assert [voices.actor(x) for x in ("a creepy old lady", "grandpa", "trailer voice", "tiny squirrel", "female", "zzz")] == ["old woman", "old man", "deep", "chipmunk", "woman", "narrator"]
    assert [voices.language(x) for x in ("एक बार की बात है", "in Tamil please", "hello", "ఒక రోజు")] == ["hindi", "tamil", "", "telugu"]
    assert [studio.singer_of(x) for x in ("a deep female voice", "soprano", "children singing", "a male tenor", "nobody")] == ["alto", "soprano", "child", "tenor", ""]
    assert [studio.seconds_of(x, 60, 300) for x in ("a 2 minute film", "half a minute", "90 seconds", "ten things", "a 3 hour epic")] == [120, 30, 90, 60, 300]
    for n in (40, 200):
        parts = voices.pieces("One two three. " * 40 + "x" * 450, n)
        assert all(len(p) <= n for p in parts) and "".join("".join(parts).split()) == "".join(("One two three. " * 40 + "x" * 450).split())


@needs_ffmpeg
def test_gemini_plays_a_mood_when_asked(monkeypatch, tmp_path):
    """The key goes in its own header, and the raw sound becomes an mp3.

    Args:
        monkeypatch: Pytest's monkeypatch.
        tmp_path: A folder.
    """
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")

    def send(verb, url, **k):
        """Play Gemini.

        Args:
            verb: The method.
            url: The address.
            **k: The rest.

        Returns:
            Reply: Its answer.
        """
        assert k["headers"]["x-goog-api-key"] == "g-key" and "Authorization" not in k["headers"] and "g-key" not in url
        return Reply({"candidates": [{"content": {"parts": [{"inlineData": {"data": base64.b64encode(b"\x10\x20" * 24000).decode()}}]}}]})
    monkeypatch.setattr(hub, "sender", send)
    assert voices.speak("Beware", tmp_path / "v.mp3", "villain", play=True) == "Google Gemini"
    assert voices.length(tmp_path / "v.mp3") > 0.8


# -- works ---------------------------------------------------------------------------------------------------------------------------

@needs_ffmpeg
def test_a_song_with_a_singer(orp, monkeypatch):
    """Words, singer, cover and file; it is announced once, and says who made it.

    Args:
        orp: Orpheus.
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.setenv("HF_TOKEN", "t")
    asked = {}
    monkeypatch.setattr(creative, "local", lambda p, j: json.dumps({"title": "First Rain", "lyrics": "[Verse]\n" + "\n".join(f"line {i} of rain on tin" for i in range(6))}))
    monkeypatch.setattr(spaces, "call", lambda space, end, timeout=0, **v: asked.update(v, space=space) or ["data:audio/wav;base64," + base64.b64encode(wav()).decode()])
    r = tell(orp, "make a sad hindi lofi song about the first rain for a deep female voice, 2 minutes")
    assert r["data"]["kind"] == "song" and "Hugging Face token" not in r["response"]
    w = orp.done()
    assert w["state"] == "ready" and w["name"] == "First Rain" and "ACE-Step 1.5 on Hugging Face" in w["by"] and w["done"] == 100
    assert asked["audio_duration"] == 120.0 and "female alto" in asked["prompt"] and "lo-fi" in asked["prompt"] and "hindi" in asked["prompt"] and "[Verse]" in asked["lyrics"]
    at = orp.studio.folder(w["id"])
    assert all((at / f).exists() for f in w["files"]) and 4 < voices.length(at / "song.mp3") < 6
    assert len(orp.told) == 1 and "First Rain" in orp.told[0]
    assert "by the model on this computer" in tell(orp, "show my songs")["response"]


@needs_ffmpeg
def test_a_song_without_a_singer_is_spoken_and_says_so(orp, monkeypatch):
    """Without a token the words are spoken on the beat over the own band, and the work says so.

    Args:
        orp: Orpheus.
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.setattr(creative, "local", lambda p, j: json.dumps({"title": "Tin Roof", "lyrics": "[Verse]\n" + "\n".join(f"rain on the roof {i}" for i in range(8))}))
    assert "Hugging Face token" in tell(orp, "make a 30 second rap about rain")["response"]
    w = orp.done()
    assert w["state"] == "ready" and "No singer was free" in w["note"] and any("my own band (hiphop" in x for x in w["by"])
    assert 28 < w["seconds"] < 34
    r = tell(orp, "make that song again but as a sad ballad")
    again = orp.done()
    assert again["id"] == r["data"]["work"] != w["id"] and again["lyrics"] == w["lyrics"] and "ballad" in again["style"]


@needs_ffmpeg
def test_a_film_from_story_to_file(orp, monkeypatch):
    """Scenes, voices by the cast, subtitles that fit, a title and an end; the length is the sum of its parts.

    Args:
        orp: Orpheus.
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.setattr(creative, "local", lambda p, j: json.dumps(PLAN))
    who = []
    old = voices.speak
    monkeypatch.setattr(voices, "speak", lambda text, out, a="narrator", lang="english", play=False: who.append(a) or old(text, out, a, lang, play))
    shown = []
    paint = pictures.picture
    monkeypatch.setattr(pictures, "picture", lambda prompt, out, **k: shown.append(prompt) or paint(prompt, out, **k))
    r = tell(orp, "make a short film about a lighthouse")
    assert "film" in r["response"]
    w = orp.done()
    assert w["state"] == "ready", w["note"]
    assert who == ["narrator", "girl", "narrator"] and "yellow raincoat" in shown[1] and "raincoat" not in shown[0]
    at = orp.studio.folder(w["id"])
    srt = (at / "film.srt").read_text(encoding="utf-8")
    assert srt.count("-->") == 3 and "I am not afraid." in srt and srt.index("The lamp") < srt.index("Morning")
    assert 16 < w["seconds"] < 26 and not list(at.glob("part*.mp4"))
    import subprocess
    d = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(at / "film.mp4")], capture_output=True, text=True, check=True, encoding="utf-8", errors="replace").stdout)["streams"]
    v, a = next(s for s in d if s["codec_type"] == "video"), next(s for s in d if s["codec_type"] == "audio")
    assert (v["width"], v["height"], v["codec_name"], v["pix_fmt"]) == (1280, 720, "h264", "yuv420p") and abs(float(v["duration"]) - float(a["duration"])) < 0.2
    assert "simple ones of mine" in w["note"]


@needs_ffmpeg
def test_a_music_video_to_a_song_that_is_there(orp, monkeypatch):
    """The song is used as it is, the pictures fill its whole length, and clips are used where there were any.

    Args:
        orp: Orpheus.
        monkeypatch: Pytest's monkeypatch.
    """
    assert tell(orp, "turn my last song into a music video")["data"]["status"] == "cannot"
    monkeypatch.setattr(creative, "local", lambda p, j: json.dumps({"title": "Tin Roof", "lyrics": "[Verse]\n" + "\n".join(f"rain on the roof {i}" for i in range(8)), "pictures": ["a roof", "a street", "a girl with an umbrella", "the sun"]}))
    tell(orp, "make a 30 second song about rain")
    song = orp.done()
    monkeypatch.setenv("HF_TOKEN", "t")
    clip = Path("clip.mp4").resolve()
    voices.run(["-f", "lavfi", "-i", "testsrc=s=320x240:d=1.5:r=24", "-pix_fmt", "yuv420p", str(clip)])
    monkeypatch.setattr(spaces, "upload", lambda space, p: {"path": "up.jpg"})
    got = []
    monkeypatch.setattr(spaces, "call", lambda space, end, timeout=0, **v: got.append((space, end, v)) or [{"video": {"path": "x.mp4"}}])
    monkeypatch.setattr(spaces, "file_of", lambda space, v: clip.read_bytes())
    r = tell(orp, "turn my last song into a vertical music video")
    w = orp.done()
    assert w["state"] == "ready", w["note"]
    assert w["what"] == "clip" and w["id"] == r["data"]["work"] and abs(w["seconds"] - song["seconds"]) < 0.5 and w["shape"] == "tall"
    assert len(got) == 2 and got[0][1] == "image_to_video" and got[0][2]["mode"] == "image-to-video" and "LTX-Video on Hugging Face" in w["by"]
    assert "spread evenly" in w["note"]


@needs_ffmpeg
def test_film_a_script_of_metis(orp, monkeypatch):
    """Metis writes, Orpheus films it as it is, without asking a model again.

    Args:
        orp: Orpheus.
        monkeypatch: Pytest's monkeypatch.
    """
    assert tell(orp, "turn my last script into a film")["data"]["status"] == "cannot"
    monkeypatch.setattr(creative, "local", lambda p, j: json.dumps(PLAN))
    r = tell(None, "write a screenplay about a lighthouse", METIS)
    assert "MIRA: I am not afraid." in r["response"] and Path(r["data"]["file"]).exists()
    monkeypatch.setattr(creative, "local", None)
    tell(orp, "turn my last script into a film")
    w = orp.done()
    assert w["state"] == "ready" and w["name"] == "The Last Lamp"


@needs_ffmpeg
def test_books_comics_music_and_pictures(orp, monkeypatch):
    """The other works, and a file of yours only after a yes.

    Args:
        orp: Orpheus.
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.setattr(creative, "local", lambda p, j: json.dumps({"title": "Two Hosts", "lines": [{"who": "A", "voice": "man", "words": "Hello."}, {"who": "B", "voice": "woman", "words": "Hi."}] * 2, "panels": [{"show": "a cat at a desk", "words": "I run this place."}] * 5}))
    tell(orp, "make a podcast about black holes")
    w = orp.done()
    assert w["state"] == "ready" and "B: Hi." in (orp.studio.folder(w["id"]) / "words.txt").read_text(encoding="utf-8")
    tell(orp, "make a comic about a cat with 5 panels")
    w = orp.done()
    assert w["files"] == ["comic.png"] and w["name"] == "Two Hosts"
    tell(orp, "compose calm piano background music for 20 seconds")
    w = orp.done()
    assert w["what"] == "music" and 19 < w["seconds"] < 21 and "My own band played it" in w["note"]
    tell(orp, "paint two boats on a lake as an anime wallpaper")
    w = orp.done()
    assert w["what"] == "picture" and w["look"] == "anime" and "painted a simple landscape" in w["note"]
    Path("Documents").mkdir()
    f = Path("Documents/diary.txt").resolve()
    f.write_text("Dear diary, today it rained.", encoding="utf-8")
    monkeypatch.setattr("modules.orpheus.studio_skills.pick", lambda s, ends: f)
    n = len(orp.studio.works())
    ask = tell(orp, "read diary.txt as an audiobook in an old man's voice")
    assert ask["needs_confirmation"] and len(orp.studio.works()) == n
    spoken = []
    monkeypatch.setattr(voices, "_edge", lambda text, a, lang, out: spoken.append((text, a.says)) or tone(out, 1))
    ORPHEUS.handle(orp, ask["confirm_intent"], {"raw_query": "read diary.txt as an audiobook", **ask["confirm_entities"]})
    w = orp.done()
    assert w["state"] == "ready" and spoken == [("Dear diary, today it rained.", voices.ACTORS["old man"].says)] and w["name"] == "Diary"


@needs_ffmpeg
def test_failure_stop_delete_and_full(orp, monkeypatch):
    """A film without a writer fails with a reason; waiting works can be stopped; deleting asks and removes the files; seven are too many.

    Args:
        orp: Orpheus.
        monkeypatch: Pytest's monkeypatch.
    """
    tell(orp, "make a film about a fox")
    w = orp.done()
    assert w["state"] == "failed" and "Ollama" in w["note"] and "failed" in tell(orp, "how far is my film")["response"]
    for _ in range(6):
        tell(orp, "paint a red fox in snow")
    assert "Six works" in tell(orp, "paint a red fox in snow")["response"]
    assert tell(orp, "stop making the picture")["data"]["stopped"] == 6
    orp.done()
    assert [x["state"] for x in orp.studio.works()[1:]] == ["stopped"] * 6
    tell(orp, "paint a blue boat")
    w = orp.done()
    at = orp.studio.home / f"{w['id']:04d}"
    ask = tell(orp, "delete the picture blue boat")
    assert ask["needs_confirmation"] and at.exists()
    ORPHEUS.handle(orp, ask["confirm_intent"], {"raw_query": "delete the picture blue boat", **ask["confirm_entities"]})
    assert not at.exists() and all(x["id"] != w["id"] for x in orp.studio.works())


@needs_ffmpeg
def test_a_broken_work_goes_on_where_it_was(orp, monkeypatch):
    """After a crash, finished parts aren't made again.

    Args:
        orp: Orpheus.
        monkeypatch: Pytest's monkeypatch.
    """
    asked = []
    monkeypatch.setattr(creative, "local", lambda p, j: asked.append(p) or json.dumps(PLAN))
    tell(orp, "make a film about a lamp")
    real = film.join
    monkeypatch.setattr(film, "join", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("power cut")))
    w = orp.done()
    assert w["state"] == "failed" and "log" in w["note"]
    monkeypatch.setattr(film, "join", real)
    assert orp.studio.jobs.again(w["job"])
    assert orp.done()["state"] == "ready" and len(asked) == 1


@needs_ffmpeg
def test_speaking_and_quiet_sounds(orp):
    """A sentence in a character's voice, and rain for as long as asked.

    Args:
        orp: Orpheus.
    """
    r = tell(orp, "say welcome home in a wizard's voice")
    assert r["data"]["actor"] == "wizard" and Path(r["data"]["file"]).exists()
    assert tell(orp, "let a robot say: I am alive")["data"]["actor"] == "robot"
    r = tell(orp, "make 1 minute of rain sounds")
    assert 59 < voices.length(Path(r["data"]["file"])) < 61
    assert "witch" in tell(orp, "which voices do you have")["response"] and "Hugging Face token is missing" in tell(orp, "what can the studio do")["response"]


# -- Metis -----------------------------------------------------------------------------------------------------------------------------

def test_metis_thinks_with_different_techniques(monkeypatch):
    """Each idea comes from another technique; figures and concepts flow into the script.

    Args:
        monkeypatch: Pytest's monkeypatch.
    """
    asked = []

    def answer(p, j):
        """Play the model.

        Args:
            p: The prompt.
            j: Whether JSON is wanted.

        Returns:
            str: An answer.
        """
        asked.append(p)
        if "ideas" in p and "first_step" in p:
            return json.dumps({"ideas": [{"name": f"I{i}", "idea": "x", "first_step": "y", "catch": "z"} for i in range(5)], "best": 2, "why": "short"})
        if "contradiction" in p and "habit" in p:
            return json.dumps({"name": "Oru Vane", "look": "thin, green coat", "voice": "villain", "speaks": "slowly"})
        if "logline" in p and "unlike" in p:
            return json.dumps({"title": "Sold Hours", "logline": "A clockmaker sells time.", "figures": ["Oru: want"]})
        if "episodes" in p:
            return json.dumps({"title": "Room 9", "episodes": [{"title": f"E{i}", "story": "s", "hook": "h"} for i in range(6)]})
        return json.dumps({**PLAN, "lines": ["a", "b", "c", "d"], "best": 9})
    monkeypatch.setattr(creative, "local", answer)
    r = tell(None, "give me 5 ideas for a college tech fest", METIS)
    assert len(r["data"]["ideas"]) == 5 and "begin with number 2" in r["response"] and sum(k in asked[0] for k in muse_skills.TECHNIQUES) >= 5
    tell(None, "create a villain who collects apologies", METIS)
    tell(None, "develop a concept for a film about sold time", METIS)
    tell(None, "write a screenplay about Oru and Sold Hours", METIS)
    assert "green coat" in asked[-1] and "A clockmaker sells time" in asked[-1]
    assert "6. E5" in tell(None, "plan a web series about a haunted hostel with 6 episodes", METIS)["response"]
    assert "favourite" not in tell(None, "give me slogans for a chai stall", METIS)["response"]          # a number that isn't there
    monkeypatch.setattr(creative, "local", None)
    assert len(tell(None, "i'm creatively stuck", METIS)["data"]["pushes"]) == 3
    assert "The Last Lamp: 3 scenes" in tell(None, "show my scripts", METIS)["response"]


# -- the page ----------------------------------------------------------------------------------------------------------------------------

@needs_ffmpeg
def test_the_page_makes_and_gives_out(orp, monkeypatch):
    """Buttons are checked, and only files of a work are given out.

    Args:
        orp: Orpheus.
        monkeypatch: Pytest's monkeypatch.
    """
    from flask import Flask

    from core.studio_web import register
    ui = SimpleNamespace(app=Flask("t", template_folder=str(ROOT / "templates")), devices=None, orpheus=orp, host="127.0.0.1")
    register(ui)
    c = ui.app.test_client()
    assert c.get("/studio").status_code == 200
    d = c.get("/api/studio?choices=1").get_json()
    assert d["works"] == [] and set(d["kinds"]) == set(studio.KINDS) and "choices" not in d
    for bad in ({}, {"do": "make", "kind": "x", "wish": "abc"}, {"do": "make", "kind": "song", "wish": " "}, {"do": "make", "kind": "song", "wish": "rain", "seconds": "many"}, {"do": "stop", "work": 99}, {"do": "clip", "work": None}, {"do": "make", "kind": "picture", "wish": "a nude"}):
        assert c.post("/api/studio", json=bad).status_code == 400, bad
    assert c.post("/api/studio", data="x").status_code == 415
    w = c.post("/api/studio", json={"do": "make", "kind": "picture", "wish": "a boat", "look": "../../x", "shape": "tall"}).get_json()["works"][0]
    assert w["state"] == "waiting"
    orp.done()
    w = c.get("/api/studio").get_json()["works"][0]
    r = c.get(f"/api/studio/{w['id']}/picture1.jpg?save=1")
    assert r.status_code == 200 and "A boat.jpg" in r.headers["Content-Disposition"]
    assert c.get(f"/api/studio/{w['id']}/picture1.jpg", headers={"Range": "bytes=0-9"}).status_code == 206
    (orp.studio.folder(w["id"]) / "text.txt").write_text("private", encoding="utf-8")
    for bad in (f"{w['id']}/text.txt", f"{w['id']}/..%2F..%2Fjobs.db", "99/picture1.jpg"):
        assert c.get(f"/api/studio/{bad}").status_code == 404, bad
    assert c.post("/api/studio", json={"do": "clip", "work": w["id"]}).status_code == 400
    assert c.post("/api/studio", json={"do": "delete", "work": w["id"]}).get_json()["works"] == []
    ui.orpheus = None
    assert c.get("/api/studio").status_code == 404
    t = (ROOT / "templates/studio.html").read_text(encoding="utf-8")
    assert "innerHTML" not in t and "insertAdjacentHTML" not in t


def test_sentences_of_others_stay_with_them():
    """What sounds alike but belongs to another module isn't taken."""
    for t in ("make a video call to Riya", "play a song", "make a list of songs", "make a note about the film", "draw 3 cards", "make a drawing of a bracket in cad", "create a picture of my spending", "combine these pdf files", "give me ideas for dinner", "make a plan for the music", "find a movie about space", "i'm stuck in traffic", "make a party playlist with bollywood", "turn the music down", "say that again", "record a voice note", "write an email to my professor"):
        assert (skills.classify(t) or "").split("_")[0] not in ("orpheus", "metis"), (t, skills.classify(t))
