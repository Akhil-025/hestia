"""Hestia on an Amazon Echo: only Amazon gets in, and nothing private is said."""

import base64
import json
import re
import time
from datetime import datetime, timedelta, timezone

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.x509.oid import NameOID

from core import alexa
from core.alexa import AlexaSkill, Gatekeeper, Refused, certificate_url, model, reply, slug, spoken
from core.request_origin import remote_origin, request_from, request_user, shared_speakers, stays_silent

SKILL = "amzn1.ask.skill.test"
URL = "https://s3.amazonaws.com/echo.api/echo-api-cert-13.pem"
NOW = datetime(2026, 12, 27, 15, 0, tzinfo=timezone.utc)


def key():
    """Make a key."""
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def cert(name, pub, issuer, signer, *, ca=False, san=None, start=NOW - timedelta(days=5), end=NOW + timedelta(days=30)):
    """Make a certificate."""
    b = (x509.CertificateBuilder().subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)]))
         .issuer_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, issuer)])).public_key(pub).serial_number(x509.random_serial_number())
         .not_valid_before(start).not_valid_after(end).add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True))
    if san:
        b = b.add_extension(x509.SubjectAlternativeName([x509.DNSName(san)]), critical=False)
    return b.sign(signer, hashes.SHA256())


@pytest.fixture(scope="module")
def pki():
    """A root, a middle authority and Amazon's signer."""
    rk, mk, sk = key(), key(), key()
    root, mid = cert("Root", rk.public_key(), "Root", rk, ca=True), cert("Middle", mk.public_key(), "Root", rk, ca=True)
    good = cert("Signer", sk.public_key(), "Middle", mk, san=alexa.SIGNER)
    return {"rk": rk, "mk": mk, "sk": sk, "root": root, "mid": mid, "good": good}


def pem(*certs):
    """Write certificates as text."""
    return b"".join(c.public_bytes(serialization.Encoding.PEM) for c in certs)


def body(kind="LaunchRequest", *, at=NOW, skill=SKILL, intent=None, value=None, session="s1", new=True):
    """Write a request as Amazon would."""
    r = {"type": kind, "timestamp": at.strftime("%Y-%m-%dT%H:%M:%SZ")}
    if intent:
        r["intent"] = {"name": intent, "slots": {"request": {"name": "request", "value": value}} if value else {}}
    return {"version": "1.0", "session": {"new": new, "sessionId": session, "application": {"applicationId": skill}}, "context": {"System": {"application": {"applicationId": skill}}}, "request": r}


def sign(sk, raw):
    """Sign a request."""
    return base64.b64encode(sk.sign(raw, padding.PKCS1v15(), hashes.SHA256())).decode()


def keeper(pki, chain=None):
    """The checks, with our own authority as the trusted one."""
    return Gatekeeper(SKILL, fetch=lambda url: pem(*(chain or (pki["good"], pki["mid"]))), roots=lambda: [pki["root"]], clock=NOW.timestamp)


@pytest.fixture(autouse=True)
def tidy():
    """Leave no speaker registered."""
    yield
    shared_speakers.pop("alexa", None)


# -- who gets in ----

def test_a_signed_request_gets_in(pki):
    """Check that a request from Amazon is accepted."""
    raw = json.dumps(body()).encode()
    assert keeper(pki).check(raw, URL, sign(pki["sk"], raw))["request"]["type"] == "LaunchRequest"


@pytest.mark.parametrize("url", ["http://s3.amazonaws.com/echo.api/a.pem", "https://notamazon.com/echo.api/a.pem", "https://s3.amazonaws.com/EcHo.aPi/a.pem", "https://s3.amazonaws.com/invalid.path/a.pem",
                                 "https://s3.amazonaws.com:563/echo.api/a.pem", "https://s3.amazonaws.com/echo.api/../evil/a.pem", "https://s3.amazonaws.com/echo.api/%2e%2e/evil/a.pem", "https://s3.amazonaws.com@evil.com/echo.api/a.pem",
                                 "https://x@s3.amazonaws.com/echo.api/a.pem", "https://s3.amazonaws.com:abc/echo.api/a.pem", "https://s3.amazonaws.com/echo.api/", "", "file:///etc/passwd"])
def test_certificates_from_elsewhere_are_refused(url):
    """Check that only Amazon's certificate address counts."""
    with pytest.raises(Refused):
        certificate_url(url)


@pytest.mark.parametrize("url", [URL, "https://s3.amazonaws.com:443/echo.api/echo-api-cert-13.pem", "https://s3.amazonaws.com/echo.api/../echo.api/echo-api-cert-13.pem", URL + "#x"])
def test_amazons_own_address_is_tidied(url):
    """Check that the allowed spellings lead to the same address."""
    assert certificate_url(url) == URL


def test_every_kind_of_forgery_is_refused(pki):
    """Check signature, age, skill and certificate one after another."""
    raw = json.dumps(body()).encode()
    ok = sign(pki["sk"], raw)
    other = key()
    cases = [
        (keeper(pki), raw + b" ", ok), (keeper(pki), raw, sign(other, raw)), (keeper(pki), raw, ""), (keeper(pki), raw, "###"),
        (keeper(pki, (cert("Signer", pki["sk"].public_key(), "Middle", pki["mk"], san="evil.example"), pki["mid"])), raw, ok),
        (keeper(pki, (cert("Signer", pki["sk"].public_key(), "Middle", pki["mk"], san=alexa.SIGNER, end=NOW - timedelta(days=1)), pki["mid"])), raw, ok),
        (keeper(pki, (cert("Signer", other.public_key(), "Signer", other, san=alexa.SIGNER),)), raw, sign(other, raw)),
        (keeper(pki, (pki["good"],)), raw, ok),
    ]
    weak = cert("Middle", other.public_key(), "Root", pki["rk"], ca=False)          # an ordinary certificate can't vouch for others
    cases.append((keeper(pki, (cert("Signer", other.public_key(), "Middle", other, san=alexa.SIGNER), weak)), raw, sign(other, raw)))
    for g, b, s in cases:
        with pytest.raises(Refused):
            g.check(b, URL, s)
    for wrong in (body(at=NOW - timedelta(seconds=151)), body(at=NOW + timedelta(seconds=151)), body(skill="amzn1.ask.skill.other"), {"request": {}}, []):
        b = json.dumps(wrong).encode()
        with pytest.raises(Refused):
            keeper(pki).check(b, URL, sign(pki["sk"], b))
    with pytest.raises(Refused):
        Gatekeeper("", fetch=lambda u: pem(pki["good"], pki["mid"]), roots=lambda: [pki["root"]], clock=NOW.timestamp).check(raw, URL, ok)


def test_the_server_answers_amazon_only(pki):
    """Check the web address itself."""
    skill = AlexaSkill({"enabled": True, "skill_id": SKILL}, lambda t: "It is " + t, gatekeeper=keeper(pki))
    web = skill.app().test_client()
    raw = json.dumps(body("IntentRequest", intent=slug("what"), value="is the time")).encode()
    head = {"SignatureCertChainUrl": URL, "Signature-256": sign(pki["sk"], raw)}
    assert web.post("/", data=raw, headers=head).get_json()["response"]["outputSpeech"]["text"] == "It is what is the time"
    assert web.post("/", data=raw).status_code == 400
    assert web.get("/").status_code == 405
    assert web.get("/api/history").status_code == 404 and web.post("/api/chat", json={}).status_code == 404
    assert web.post("/", data=b"x" * (alexa.BIG + 1), headers=head).status_code == 413
    assert skill.refused == 1


# -- what it says ----

def ask(skill, start, value, **kw):
    """Say something to the Echo."""
    return skill.handle(body("IntentRequest", intent=slug(start), value=value, **kw))["response"]


def test_words_reach_hestia_with_their_beginning():
    """Check that nothing you said gets lost."""
    heard = []
    skill = AlexaSkill({}, lambda t: heard.append((t, remote_origin(), request_user())) or "Added.")
    out = ask(skill, "remind me", "to call mum at six")
    assert heard == [("remind me to call mum at six", "alexa", "alexa")]
    assert out["outputSpeech"]["text"] == "Added." and out["shouldEndSession"]
    assert not ask(skill, "what's", "next", new=False)["shouldEndSession"]
    assert heard[-1][0] == "what's next"


def test_opening_help_goodbye_and_nonsense():
    """Check the fixed answers."""
    skill = AlexaSkill({}, lambda t: "never")
    assert not skill.handle(body())["response"]["shouldEndSession"]
    assert "Begin with" in skill.handle(body("IntentRequest", intent="AMAZON.HelpIntent"))["response"]["outputSpeech"]["text"]
    assert "didn't catch" in skill.handle(body("IntentRequest", intent="AMAZON.FallbackIntent"))["response"]["outputSpeech"]["text"]
    assert skill.handle(body("IntentRequest", intent="AMAZON.StopIntent"))["response"]["shouldEndSession"]
    assert skill.handle(body("SessionEndedRequest")) == {"version": "1.0", "response": {}}


def test_a_slow_answer_waits_for_a_yes():
    """Check that Alexa's time limit doesn't lose the answer."""
    skill = AlexaSkill({}, lambda t: time.sleep(0.25) or "Here it is.", wait=0.05)
    first = ask(skill, "explain", "entropy")
    assert "takes a moment" in first["outputSpeech"]["text"] and not first["shouldEndSession"]
    time.sleep(0.35)
    assert skill.handle(body("IntentRequest", intent="AMAZON.YesIntent", new=False))["response"]["outputSpeech"]["text"] == "Here it is."


def test_a_yes_only_counts_for_a_question_asked_there():
    """Check that nobody at the Echo confirms what was begun on the laptop."""
    said, waiting = [], [True]
    skill = AlexaSkill({}, lambda t: said.append(t) or "Turn off the lights? Say yes.", pending=lambda: waiting[0])
    assert "nothing to answer" in skill.handle(body("IntentRequest", intent="AMAZON.YesIntent"))["response"]["outputSpeech"]["text"]
    assert said == []
    assert not ask(skill, "turn", "off the lights")["shouldEndSession"]
    assert "nothing to answer" in skill.handle(body("IntentRequest", intent="AMAZON.YesIntent", session="another"))["response"]["outputSpeech"]["text"]
    waiting[0] = False
    skill.handle(body("IntentRequest", intent="AMAZON.YesIntent", new=False))
    assert said == ["turn off the lights", "yes"]


def test_private_modules_stay_silent_everywhere():
    """Check the rule that the orchestrator asks, for every way to a module."""
    skill = AlexaSkill({"allow": ["briefing"]}, str)
    assert not stays_silent("pluto")                                                # on your own devices nothing changes
    with request_from("alexa", user="alexa"):
        assert stays_silent("pluto", "monthly_summary") and stays_silent("hermes") and stays_silent("core", "get_user_info") and stays_silent("core", "plan_approve")
        assert not stays_silent("chronos", "get_time") and not stays_silent("core", "chat") and not stays_silent("core", "briefing")
    AlexaSkill({"keep_private": ["chronos_get_agenda"]}, str)
    with request_from("alexa", user="alexa"):
        assert stays_silent("chronos", "get_agenda") and not stays_silent("chronos", "get_time") and not stays_silent("pluto", "x")
    assert skill.silent("mnemosyne")


def test_the_orchestrator_obeys():
    """Check that a private module isn't even asked, and gives nothing for others to use."""
    from modules.hestia.orchestrator import HestiaOrchestrator

    class Money:
        """A module that must not be asked."""

        def handle(self, *a):
            """Fail."""
            raise AssertionError("asked")

        get_context = handle

    o = HestiaOrchestrator.__new__(HestiaOrchestrator)
    o.policy = o.ledger = None
    o._modules = {"pluto": Money()}
    AlexaSkill({}, str)
    with request_from("alexa", user="alexa"):
        assert o._act(o._modules["pluto"], "pluto", "monthly_summary", {}, None)["refused"]
        assert o._enrich_context({}, ["pluto"]) == ({}, {})


def test_talk_on_an_echo_knows_nothing_about_you():
    """Check that remembered facts don't reach the language model there."""
    from modules.hestia.core_module import CoreModule

    class Memory:
        """Knows a secret."""

        def personal_context(self, q):
            """Give the secret."""
            return "SECRET"

    c = CoreModule.__new__(CoreModule)
    c._memory = Memory()
    AlexaSkill({}, str)
    assert "SECRET" in c._chat_prompt("hello")
    with request_from("alexa", user="alexa"):
        assert "SECRET" not in c._chat_prompt("hello")


def test_what_was_said_elsewhere_isnt_repeated():
    """Check that voice commands such as repeating don't work from an Echo."""
    skill = AlexaSkill({}, lambda t: "SECRET")
    from core.voice_commands import parse_voice_command
    assert parse_voice_command("what did you say") is not None
    assert "SECRET" not in ask(skill, "what", "did you say")["outputSpeech"]["text"]


def test_long_answers_end_after_a_sentence():
    """Check length and signs."""
    t = spoken("**One** sentence here. " * 200)
    assert len(t) < alexa.MOST + 60 and "*" not in t and t.endswith("other devices.")
    assert spoken("") == "Done."
    assert "outputSpeech" not in reply("")["response"]


def test_too_many_requests_are_slowed_down():
    """Check the limit."""
    skill = AlexaSkill({}, lambda t: "Yes.")
    out = [ask(skill, "what", "now")["outputSpeech"]["text"] for _ in range(31)]
    assert out[29] == "Yes." and "at once" in out[30]


# -- the skill at Amazon ----

def test_the_model_keeps_amazons_rules():
    """Check names, samples and the number of intents."""
    m = model()["interactionModel"]["languageModel"]
    names = [i["name"] for i in m["intents"]]
    samples = [s for i in m["intents"] for s in i["samples"]]
    assert m["invocationName"] == "my hestia" and len(names) == len(set(names)) < 250 and len(samples) == len(set(samples))
    assert all(re.fullmatch(r"(?:AMAZON\.)?[A-Za-z_]+", n) for n in names)
    assert all(re.fullmatch(r"[a-z' ]+ \{request\}", s) for s in samples)
    for bad in ("hestia", "the hestia", "my alexa", "My Hestia", "open hestia"):
        with pytest.raises(ValueError):
            model(bad)


def test_most_example_requests_can_be_said_to_an_echo():
    """Check that the beginnings cover what Hestia is asked for."""
    import yaml
    with open("config/nlu_examples.yaml", encoding="utf-8") as f:
        said = [str(e["utterance"]).lower() for e in yaml.safe_load(f)["examples"]]
    known = [s for s in said if any(s.startswith(b + " ") for b in alexa.STARTS)]
    assert len(known) / len(said) > 0.75


def test_the_script_writes_the_file(tmp_path):
    """Check scripts/alexa_skill.py."""
    from scripts.alexa_skill import main
    assert main(["--out", str(tmp_path / "m.json")]) == 0 and json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))["interactionModel"]
    assert main(["--name", "hestia", "--out", str(tmp_path / "n.json")]) == 2


# -- on and off ----

def test_off_unless_you_switch_it_on():
    """Check that nothing is opened by itself, and that the status says what is missing."""
    off, half = AlexaSkill(None, str), AlexaSkill({"enabled": True}, str)
    assert not off.start() and "isn't connected" in off.status()
    assert not half.start() and "skill_id" in half.status()


def test_it_opens_and_closes():
    """Check the real server on this computer."""
    import socket

    import requests
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    skill = AlexaSkill({"enabled": True, "skill_id": SKILL, "port": port}, str)
    assert skill.start() and "No Echo has asked" in skill.status()
    try:
        assert requests.post(f"http://127.0.0.1:{port}/", data=b"{}", timeout=5).status_code == 400
    finally:
        skill.stop()
    assert not skill.running
