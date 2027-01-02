"""The light browser: when it is trusted, what it never gets, and that Chromium always stands behind it."""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace as Ns

import pytest

from core import light_browser as lb
from core.browser_agent import HestiaBrowserAgent

LONG = "Fuel cells turn hydrogen and oxygen into electricity, water and heat, and this page explains how. " * 3


@pytest.fixture
def light(monkeypatch, tmp_path):
    """A light browser whose program is pretended. ``calls`` holds how it was started, ``answer`` what it says."""
    f = tmp_path / "obscura"
    f.write_text("x", encoding="utf-8")
    b = lb.LightBrowser(f)
    b.calls, b.answer = [], {"text": LONG, "url": "https://x.org/a"}

    def run(cmd, **k):
        b.calls.append((cmd, k))
        if isinstance(b.answer, Exception):
            raise b.answer
        k["stdout"].write(b.answer if isinstance(b.answer, bytes) else json.dumps(b.answer).encode())
    monkeypatch.setattr(subprocess, "run", run)
    return b


def test_it_reads_a_page(light):
    assert light.text("https://x.org/a", 50) == " ".join(LONG.split())[:50] and light.state()["read"] == 1


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://x.org", "--help", "javascript:alert(1)", "http://", "https://x.org/a b", "data:text/html,x", "https://x.org/\n--stealth"])
def test_only_web_addresses_get_through(light, url):
    assert light.text(url) is None and not light.calls


@pytest.mark.parametrize("answer", [{"text": "Loading...", "url": "https://x.org"}, {"text": "", "url": "https://x.org"}, {"text": "Just a moment... Performing security verification " + LONG, "url": "https://x.org"},
                                    {"text": "You need to enable JavaScript to run this app. " + LONG, "url": "https://x.org"}, {"text": LONG, "url": "file:///etc/passwd"}, {}, [], b"not json", b"",
                                    subprocess.TimeoutExpired("x", 30), subprocess.CalledProcessError(1, "x"), OSError("blocked")])
def test_what_looks_wrong_goes_to_chromium(light, answer):
    light.answer = answer
    assert light.text("https://x.org/a") is None and light.state()["passed_on"] == 1


def test_a_site_it_cant_read_isnt_asked_again_today(light, monkeypatch):
    light.answer = {"text": "Loading...", "url": "https://x.org"}
    for _ in range(4):
        light.text("https://x.org/a")
    assert len(light.calls) == 2
    now = time.monotonic()
    monkeypatch.setattr(lb.time, "monotonic", lambda: now + 90_000)
    light.text("https://x.org/a")
    assert len(light.calls) == 3


def test_it_gets_no_secrets_and_no_disguise(light, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "secret-1")
    monkeypatch.setenv("OBSCURA_ALLOW_PRIVATE_NETWORK", "1")
    light.text("https://x.org/a")
    cmd, k = light.calls[0]
    assert "secret-1" not in str(k["env"]) and not any(x.startswith("OBSCURA") for x in k["env"])
    assert "--stealth" not in cmd and "--allow-private-network" not in cmd and k.get("shell") is None and k["timeout"]
    assert Path(k["cwd"]).resolve() != Path.cwd().resolve()


def test_a_selector_cant_become_code(light):
    light.answer = ["One", " ", "Two"]
    assert light.elements("https://x.org", 'a"]);fetch("//evil") //') == ["One", "Two"]
    js = light.calls[0][0][light.calls[0][0].index("--eval") + 1]
    assert json.dumps('a"]);fetch("//evil") //') in js
    light.answer = []
    assert light.elements("https://x.org", ".none") is None, "nothing found may be its own fault, so Chromium looks"


def agent(**k):
    """A browser agent whose Chromium is pretended."""
    a = HestiaBrowserAgent(**k)
    a.asked = []
    a._load_text = lambda url, most, wait_ms=0: (a.asked.append(url), ("from chromium", None))[1]
    return a


def test_chromium_stands_behind_it(light):
    a = agent(light=light)
    assert a.fetch_text("https://x.org/a").startswith("Fuel cells") and not a.asked
    light.answer = b""
    assert a.fetch_text("https://x.org/a") == "from chromium" and a.get_page_text("x.org") == "from chromium"
    light.text = lambda *x: 1 / 0
    assert a.fetch_text("https://x.org/a") == "from chromium"
    assert agent().fetch_text("https://x.org/a") == "from chromium"


def test_an_idle_browser_closes_but_not_under_a_page():
    now = [0.0]
    a = HestiaBrowserAgent(idle_timeout_seconds=60, clock=lambda: now[0])
    page, closed = Ns(is_closed=lambda: False), []
    slot = a._slot_for(Ns(close=lambda: closed.append(1), is_connected=lambda: True))
    slot.pages.append(page)
    now[0] = 100.0
    assert a.run_background_jobs() == 0 and not closed
    slot.pages.clear()
    assert a.run_background_jobs() == 1 and closed and a.run_background_jobs() == 0


def installer():
    """The script as a module."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("light_install", Path(__file__).resolve().parents[1] / "scripts" / "light_browser.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def archive(names, kind):
    """An archive with these files."""
    b = io.BytesIO()
    if kind == "zip":
        with zipfile.ZipFile(b, "w") as z:
            for n in names:
                z.writestr(n, "x")
    else:
        with tarfile.open(fileobj=b, mode="w:gz") as t:
            for n in names:
                i = tarfile.TarInfo(n)
                i.size = 1
                t.addfile(i, io.BytesIO(b"x"))
    return b.getvalue()


@pytest.mark.parametrize("kind,file", [("zip", "o.zip"), ("tar", "o.tar.gz")])
def test_only_the_checked_file_is_installed_and_only_its_programs(monkeypatch, tmp_path, kind, file):
    m = installer()
    exe = "obscura.exe" if sys.platform == "win32" else "obscura"
    data = archive([exe, "../evil.txt", "readme.md"], kind)
    monkeypatch.setattr(lb, "FOLDER", tmp_path / "light")
    monkeypatch.setattr(lb, "build", lambda: (file, hashlib.sha256(data).hexdigest()))
    assert m.install(lambda u, f: Path(f).write_bytes(data + b"changed")) == 1 and lb.program() is None
    assert m.install(lambda u, f: Path(f).write_bytes(data)) == 0 and lb.program() is not None
    assert [p.name for p in (tmp_path / "light" / lb.VERSION).iterdir()] == [exe] and not (tmp_path / "light" / "evil.txt").exists()


def test_every_build_has_a_full_fingerprint():
    assert all(len(h) == 64 and "no-render" not in n and "stealth" not in n for n, h in lb.BUILDS.values())
