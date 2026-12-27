"""Tests for "Hey Hestia" on a phone: the wake phrase, what the phone does itself, trust, and the Android app's listening."""
import io
import os
import shutil
import subprocess
import sys
import threading
import types
import wave
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import device_words, skills  # noqa: E402
from core.devices import DeviceHub  # noqa: E402
from core.phone_actions import EVERYTHING, LINKS, read, read_all, with_number  # noqa: E402
from core.request_origin import Asker, asker, remote_origin, request_from  # noqa: E402
from core.wake_phrase import woke  # noqa: E402

AWAY = {"REMOTE_ADDR": "192.168.1.30"}


@pytest.fixture(autouse=True)
def _no_devices():
    """End without connected devices.

    Yields:
        None: Nothing.
    """
    device_words.names([])
    yield
    device_words.names([])


@pytest.mark.parametrize("text,rest", [
    ("Hey Hestia, turn on the lights.", "turn on the lights."), ("Hey, Estia.", ""), ("hey has tia what's the time", "what's the time"), ("Hestia open YouTube", "open YouTube"),
    ("um hey hastia call mom", "call mom"), ("OK Hestia: 5 minute timer", "5 minute timer")])
def test_the_wake_phrase_is_heard_through_misspellings(text, rest):
    """Speech recognition doesn't know the name.

    Args:
        text: What was heard.
        rest: What follows the phrase.
    """
    assert woke(text) == (True, rest)


@pytest.mark.parametrize("text", ["", "Thank you.", "Hey sister, come here", "I told Hestia about it", "Hey Siri", "hysteria is bad", "Hey asked her", "he has tied it", "he has to go", "Hey, Hester", "hey there", "a history lesson"])
def test_other_speech_does_not_wake_her(text):
    """Nor does talking about her.

    Args:
        text: What was heard.
    """
    assert woke(text) == (False, "")


def test_what_a_phone_is_asked_to_do():
    """And what is meant for the house, the laptop or Hestia herself."""
    assert read("call Priya Sharma on speaker", EVERYTHING) == {"do": "call", "who": "Priya Sharma"}
    assert read("send a whatsapp to dad saying reached safely", LINKS) == {"do": "whatsapp", "who": "dad", "text": "reached safely"}
    assert read("set an alarm for 6:30 am", EVERYTHING)["hour"] == 6 and read("set an alarm for 6:30 am", LINKS) is None
    assert read("wake me up at 12 am", EVERYTHING)["hour"] == 0
    assert read("start a timer for an hour and 5 minutes", EVERYTHING)["seconds"] == 3900
    assert read("open calculator", EVERYTHING) and read("open calculator", LINKS) is None and read("open youtube", LINKS)["url"].startswith("https://")
    for t in ("call me later", "open the garage", "open thesis.pdf", "open spotify on my laptop", "play a game", "start my day", "go to sleep", "open my memory web", "set an alarm for 3", "text me the list"):
        assert read(t, EVERYTHING) is None, t


def test_several_things_at_once():
    """Only when each part is for the phone; a message may contain "and"."""
    assert [a["do"] for a in read_all("open youtube and turn on the torch", EVERYTHING)] == ["open", "torch"]
    assert [a["do"] for a in read_all("text mom saying buy milk and call dad", EVERYTHING)] == ["text"]
    assert read_all("open youtube and turn on the fan", EVERYTHING) == [] and read_all("call mom and text dad saying hi", EVERYTHING) == []


def test_links_carry_the_number_and_text_safely():
    """An ampersand in a message must not end it."""
    a = with_number({"do": "text", "who": "x", "text": "tea & cake?"}, "+91 98765-43210")
    assert a["url"] == "sms:+919876543210?&body=tea%20%26%20cake%3F"
    assert with_number({"do": "whatsapp", "who": "x", "text": "hi"}, "9876543210")["url"] == "https://wa.me/919876543210?text=hi"


def test_contacts_are_learned_and_imported(tmp_path):
    """From a sentence or a shared contacts file."""
    hub = DeviceHub(str(tmp_path))
    card = "BEGIN:VCARD\nFN:Priya Sharma\nTEL;TYPE=HOME:0111234567\nTEL;TYPE=CELL:+91 98765 43210\nEND:VCARD\nBEGIN:VCARD\nFN:No Number\nEND:VCARD\nBEGIN:VCARD\nFN:Priya Rao\nitem1.TEL:9000000000\nEND:VCARD\n"
    assert hub.drop("x", stream=io.BytesIO(card.encode()), name="contacts.vcf")["text"] == "2 phone numbers added"
    assert hub.number_of("priya sharma") == ("Priya Sharma", "+919876543210")
    with pytest.raises(ValueError, match="more than one"):
        hub.number_of("Priya")
    assert skills.classify("priya's number is 9876543210") == "phone_number"
    for t in ("I think my locker number is 42", "my roll number is 12345678", "my phone number is 9876543210", "my passport number is 1234567"):
        assert skills.classify(t) != "phone_number", t


def core(hub):
    """Hestia's core module as the skills see it.

    Args:
        hub: The hub.

    Returns:
        The stand-in.
    """
    return types.SimpleNamespace(devices=hub, agent=None, _memory=None)


def test_a_call_starts_at_once_and_a_text_asks_first(tmp_path):
    """A message sent to the wrong person can't be taken back."""
    hub, s = DeviceHub(str(tmp_path)), skills.load("hestia")
    c = core(hub)
    assert skills.classify("call mom") is None                                  # nobody's phone is asking
    with request_from("web", phone=Asker(EVERYTHING, contacts=True)):
        assert "Calling mom" in s.handle(c, "phone_do", {"raw_query": "call mom"})["response"] and asker().todo == [{"do": "call", "who": "mom"}]
    with request_from("web", phone=Asker(EVERYTHING, contacts=True)):
        r = s.handle(c, "phone_do", {"raw_query": "text mom saying I am late"})
        assert r["needs_confirmation"] and asker().todo == []
    with request_from("web", phone=Asker(EVERYTHING, contacts=True)):
        s.handle(c, "phone_do", dict(r["confirm_entities"]))
        assert asker().todo == [{"do": "text", "who": "mom", "text": "I am late"}]
        assert "too long ago" in s.handle(c, "phone_do", dict(r["confirm_entities"]))["response"]
    with request_from("web", phone=Asker(LINKS)):                                # a browser can't look the number up
        assert "I don't have a number for mom" in s.handle(c, "phone_do", {"raw_query": "call mom"})["response"]
        hub.save_contact("mom", "9876543210")
        s.handle(c, "phone_do", {"raw_query": "call mom"})
        assert asker().todo[0]["url"] == "tel:9876543210"


# -- over the web --------------------------------------------------------------------------------------------------------------
class Heard:
    """Speech recognition that knows sentences by their loudness."""

    WORDS = {5: "and now the weather for tomorrow", 10: "What about tomorrow?", 20: "Hey Estia, call Mom"}

    def transcribe_audio(self, a):
        """Recognise.

        Args:
            a: The samples.

        Returns:
            str: The sentence.
        """
        a = np.abs(a)
        loud = float(np.median(a[a > 0.004])) / 0.6745                       # leave out the silence around it
        return self.WORDS[min(self.WORDS, key=lambda k: abs(k / 100 - loud))]


def sound(level, seconds=1.5):
    """Noise as a WAV file.

    Args:
        level: Its loudness.
        seconds: Its length.

    Returns:
        bytes: The file.
    """
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes((np.random.default_rng(1).normal(0, level, int(16000 * seconds)).clip(-1, 1) * 32767).astype("<i2").tobytes())
    return out.getvalue()


def page(hub, said):
    """The web page with speech recognition.

    Args:
        hub: The hub.
        said: Collects what Hestia is asked.

    Returns:
        HestiaWebUI: The page.
    """
    from web_ui import HestiaWebUI

    def ask(text):
        """Answer through the device skills.

        Args:
            text: The request.

        Returns:
            str: The reply.
        """
        said.append((text, remote_origin()))
        s = skills.load("hestia")
        hit = s.match(text)
        return s.handle(core(hub), hit[0].intent, {"raw_query": text})["response"] if hit else f"heard {text}"
    memory = types.SimpleNamespace(db=types.SimpleNamespace(get_recent_interactions=lambda n: []), set_device_location=lambda *a, **k: None)
    return HestiaWebUI(memory=memory, process_fn=ask, devices=hub, stt=Heard(), host="0.0.0.0")


def test_speech_without_the_phrase_goes_nowhere(tmp_path):
    """It isn't told back to the phone and never reaches Hestia."""
    hub, said = DeviceHub(str(tmp_path)), []
    c = page(hub, said).app.test_client()
    d, key = hub.add("Phone", "phone", "ask")
    hub.report(d, {"companion": True, "voice": "android"})
    h = {"Authorization": "Bearer " + key, "Content-Type": "audio/wav"}
    for step in ("check", "wake"):
        assert c.post(f"/api/device/voice?step={step}", data=sound(0.05), headers=h, environ_base=AWAY).get_json() == {"woke": False}
    assert said == [] and c.post("/api/device/voice?step=check", data=sound(0.2), headers=h).get_json() == {"woke": True} and said == []
    r = c.post("/api/device/voice?step=wake", data=sound(0.2), headers=h).get_json()
    assert r["heard"] == "call Mom" and r["say"] == "Calling Mom." and r["do"] == [{"do": "call", "who": "Mom"}] and said == [("call Mom", "web")]
    assert c.post("/api/device/voice?step=talk", data=sound(0.1), headers=h).get_json()["listen"] == 1       # her answer was a question
    _, sync = hub.add("PC", "desktop", "sync")
    assert c.post("/api/device/voice?step=wake", data=sound(0.2), headers={"Authorization": "Bearer " + sync}).status_code == 403


def test_hands_free_in_the_page(tmp_path):
    """The same rules for the web app, which gets links to open."""
    hub, said = DeviceHub(str(tmp_path)), []
    hub.save_contact("mom", "9876543210")
    c = page(hub, said).app.test_client()
    ua = {"User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)"}

    def turn(level, wake):
        """One sentence.

        Args:
            level: Which one.
            wake: The page's step.

        Returns:
            str: The events.
        """
        return c.post("/api/voice/converse", data={"audio": (io.BytesIO(sound(level)), "a.wav"), "wake": wake, "speak": "0"}, headers=ua).text
    assert '"asleep"' in turn(0.05, "check") and '"asleep"' in turn(0.05, "1") and '"awake"' in turn(0.2, "check") and said == []
    assert '"tel:9876543210"' in turn(0.2, "1") and said[0][0] == "call Mom"


def test_an_iphone_shortcut_gets_plain_fields(tmp_path):
    """``say``, ``open`` and ``listen``."""
    hub = DeviceHub(str(tmp_path))
    hub.save_contact("mom", "9876543210")
    c = page(hub, []).app.test_client()
    _, key = hub.add("iPhone voice", "phone", "ask", "automation")
    r = c.post("/api/device/ask?json=1", json={"text": "Hey Hestia call mom"}, headers={"Authorization": "Bearer " + key}).get_json()
    assert (r["say"], r["open"], r["listen"]) == ("Calling Mom.", "tel:9876543210", 0)


def test_only_the_hub_itself_can_trust_a_device(tmp_path):
    """A trusted phone counts as this computer; it can't trust itself."""
    hub, said = DeviceHub(str(tmp_path)), []
    c = page(hub, said).app.test_client()
    d, key = hub.add("Phone", "phone", "owner")
    h = {"Authorization": "Bearer " + key}
    ask = lambda: c.post("/api/chat", json={"text": "hello"}, headers=h, environ_base=AWAY)      # noqa: E731
    ask()
    assert c.post(f"/api/devices/{d.id}", json={"trusted": True}, headers=h).status_code == 403
    assert c.post(f"/api/devices/{d.id}", json={"trusted": True}, environ_base=AWAY).status_code == 401
    hub.report(d, {"trusted": True})
    assert not hub.get(d.id).trusted
    assert c.post(f"/api/devices/{d.id}", json={"trusted": True}).status_code == 200
    ask()
    assert said == [("hello", "web"), ("hello", "")]


# -- the Android app -----------------------------------------------------------------------------------------------------------------
def test_the_app_is_complete_and_has_no_lambdas():
    """Android has no LambdaMetafactory, and this app is built without the tool that would replace lambdas."""
    apk = ROOT / "companion/android/hestia.apk"
    with zipfile.ZipFile(apk) as z:
        names, dex = set(z.namelist()), z.read("classes.dex")
    assert {"AndroidManifest.xml", "classes.dex", "resources.arsc"} <= names
    assert b"LambdaMetafactory" not in dex
    for f in (ROOT / "companion/android/src/local/hestia/voice").glob("*.java"):
        assert f"Llocal/hestia/voice/{f.stem};".encode() in dex, f.name
        assert " -> " not in f.read_text(encoding="utf-8"), f.name


@pytest.mark.skipif(not shutil.which("javac"), reason="needs a Java compiler")
def test_the_apps_ears_against_a_real_server(tmp_path):
    """Its listening and connection run on a computer: only the start of other people's talk is sent, once."""
    import waitress
    hub, said = DeviceHub(str(tmp_path / "hub")), []
    s = waitress.create_server(page(hub, said).app, host="127.0.0.1", port=0, threads=8, asyncore_use_poll=True)
    threading.Thread(target=s.run, daemon=True).start()
    src = ROOT / "companion/android/src/local/hestia/voice"
    env = {k: v for k, v in os.environ.items() if k not in ("JAVA_TOOL_OPTIONS", "_JAVA_OPTIONS")}
    subprocess.run(["javac", "--release", "8", "-nowarn", "-d", str(tmp_path / "c"), str(src / "Ears.java"), str(src / "Hub.java"), str(ROOT / "tests/EarsTest.java")], check=True, capture_output=True, env=env)
    out = subprocess.run(["java", "-cp", str(tmp_path / "c"), "local.hestia.voice.EarsTest", f"http://127.0.0.1:{s.effective_port}", hub.new_code("ask")], capture_output=True, text=True, env=env, timeout=60, encoding="utf-8", errors="replace")
    s.close()
    assert out.returncode == 0, out.stderr
    parts = [p.strip().splitlines() for p in out.stdout.split("-- ")]
    lines = out.stdout.splitlines()
    assert lines[0] == "-- click"                                                    # a click sends nothing
    tv = lines[1:lines.index("-- television")]
    assert tv == ["check 1700 false"], out.stdout
    long = lines[lines.index("-- television") + 1:lines.index("-- long request")]
    assert long[0] == "check 1700 true" and "said false" in long[1] and "call Mom" in long[1]
    short = lines[lines.index("-- long request") + 1:lines.index("-- short request")]
    assert short[0].endswith("true") and "call Mom" in short[1]
    awake = lines[lines.index("-- short request") + 1:lines.index("-- while awake")]
    assert len(awake) == 1 and "said true" in awake[0] and "What about tomorrow?" in awake[0]
    assert lines[-1] == "refused 401" and parts
    assert hub.devices()[0].info["battery"] == 70 and [t for t, _ in said] == ["call Mom", "call Mom", "What about tomorrow?"]
