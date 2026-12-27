"""Hephaestus' workshop: system status, site/port checks, repo health, disk hogs, dev tools, error explainer."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import subprocess
import time
from datetime import datetime, timedelta, timezone

import pytest

from modules.hephaestus import techkit as tk
from modules.hephaestus.engine import HephaestusEngine
from modules.prometheus import site
from modules.prometheus.engine import PrometheusEngine


def _engine(**kw):
    """Return the engine.

    Args:
        **kw: Extra keyword arguments, passed through.

    Returns:
        The engine.
    """
    return HephaestusEngine(**kw)


# --- system --------------------------------------------------------------------------------------------------------

def test_system_status_has_the_basics():
    """Check that system status has the basics."""
    info = tk.system_status()
    assert info["disk"] and info["disk"]["total"] > 0
    assert info["mem"] is None or 0 <= info["mem"]["percent"] <= 100
    text = tk.format_status(info)
    assert "disk" in text


def test_system_status_works_without_psutil(monkeypatch):
    """Check that system status works without psutil.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    monkeypatch.setattr(tk, "psutil", None)
    info = tk.system_status()
    assert info["disk"] and isinstance(info["top_memory"], list)


def test_warnings_for_full_disk_and_low_battery():
    """Check that warnings for full disk and low battery."""
    w = tk.status_warnings({"disk": {"percent": 95.0, "free": 1024 ** 3}, "mem": {"percent": 50},
                            "battery": {"percent": 8, "plugged": False}, "cpu_percent": 10})
    assert any("disk is 95%" in x for x in w) and any("battery" in x for x in w)


def test_engine_answers_system_status_without_a_browser():
    """Check that engine answers system status without a browser."""
    out = _engine().handle("system_status", {"raw_query": "how is my computer doing"}, {})
    assert out["confidence"] > 0.5 and "disk" in out["response"]


# --- network -------------------------------------------------------------------------------------------------------

class _Resp:
    """Resp."""
    def __init__(self, code, url, history=()):
        """Initialise the instance.

        Args:
            code: The code.
            url: URL to fetch or open.
            history: Conversation or value history. Defaults to ``()``.
        """
        self.status_code, self.url, self.history = code, url, list(history)


def test_site_check_up_with_cert_expiring_soon():
    """Check that site check up with cert expiring soon."""
    soon = datetime.now(timezone.utc) + timedelta(days=5, hours=1)
    r = site.check("example.com", get=lambda url, **k: _Resp(200, url), cert=lambda h: soon)
    assert r["ok"] and r["status"] == 200 and r["tls_days_left"] == 5
    assert "renew soon" in site.format_check(r)


def test_site_check_down_reasons():
    """Test site check down reasons."""
    def boom(url, **k):
        """Stand-in for ``boom`` used by this test.

        Args:
            url: URL to fetch or open.
            **k: Extra keyword arguments, passed through.

        Raises:
            ConnectionError: When this point is reached.
        """
        raise ConnectionError("Failed to establish a new connection: [Errno 111] Connection refused")
    r = site.check("http://localhost:9", get=boom)
    assert not r["ok"] and "refused" in r["error"]
    assert "looks down" in site.format_check(r)


def test_site_check_redirect_and_error_status():
    """Check that site check redirect and error status."""
    r = site.check("http://example.com", get=lambda url, **k: _Resp(503, "https://example.com/", [1]))
    assert not r["ok"] and r["redirects"] == 1
    assert "503 Service Unavailable" in site.format_check(r)


def test_engine_site_check_extracts_domain(monkeypatch):
    """Check that engine site check extracts domain.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    seen = {}
    monkeypatch.setattr(site, "check", lambda t: seen.setdefault("t", t) and
                        {"ok": True, "url": "https://" + t, "host": t, "status": 200, "ms": 12, "final_url": t,
                         "redirects": 0})
    out = PrometheusEngine().handle("site_check", {"raw_query": "is github.com up right now?"}, {})
    assert seen["t"] == "github.com" and "is up" in out["response"]


def test_port_check_open_and_closed():
    """Check that port check open and closed."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    try:
        assert tk.port_check("127.0.0.1", port)["open"]
    finally:
        srv.close()
    closed = tk.port_check("127.0.0.1", port)
    assert not closed["open"] and "refused" in closed["why"]
    assert "PostgreSQL" in tk.format_port({"host": "localhost", "port": 5432, "open": False, "why": "refused"})


def test_engine_port_check_parses_port():
    """Check that engine port check parses port."""
    out = _engine().handle("port_check", {"raw_query": "is port 1 open"}, {})
    assert "port 1" in out["response"]
    bad = _engine().handle("port_check", {"raw_query": "is the port open"}, {})
    assert bad["data"].get("needs_clarification")


# --- code ----------------------------------------------------------------------------------------------------------

def _git(cwd, *args):
    """Git.

    Args:
        cwd: The cwd.
        *args: Extra positional arguments, passed through.
    """
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t"})


@pytest.fixture
def repo(tmp_path):
    """Provide repo for the tests.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.

    Returns:
        The repo.
    """
    r = tmp_path / "proj"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    (r / "app.py").write_text("x = 1  # TODO tidy\n# FIXME broken edge case\n", encoding="utf-8")
    _git(r, "add", ".")
    _git(r, "commit", "-q", "-m", "first commit")
    (r / "app.py").write_text("x = 2  # TODO tidy\n# FIXME broken edge case\n", encoding="utf-8")
    (r / "new.txt").write_text("hi", encoding="utf-8")
    return r


def test_repo_health(repo):
    """Test repo health.

    Args:
        repo: The repo.
    """
    h = tk.repo_health(str(repo))
    assert h["git"] and h["branch"] == "main" and h["changed"] == 1 and h["untracked"] == 1
    assert h["markers"]["TODO"] == 1 and h["markers"]["FIXME"] == 1 and h["fixme_at"] == ["app.py:2"]
    text = tk.format_repo(h)
    assert "1 changed file" in text and "first commit" in text and "no upstream" in text


def test_repo_health_respects_repo_roots(repo, tmp_path):
    """Check that repo health respects repo roots.

    Args:
        repo: The repo.
        tmp_path: Pytest fixture giving a temporary directory.
    """
    other = tmp_path / "elsewhere"
    other.mkdir()
    eng = _engine(repo_roots=[str(other)])
    out = eng.handle("repo_health", {"path": str(repo)}, {})
    assert "outside" in out["response"]
    ok = _engine(repo_roots=[str(repo)]).handle("repo_health", {}, {})
    assert "main" in ok["response"]


def test_large_files(tmp_path):
    """Test large files.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    (tmp_path / "big").mkdir()
    (tmp_path / "big" / "movie.bin").write_bytes(b"0" * 200_000)
    (tmp_path / "small.txt").write_text("x", encoding="utf-8")
    r = tk.large_files(str(tmp_path))
    assert r["files"][0]["path"].endswith("movie.bin") and r["folders"][0]["name"] == "big"
    assert "movie.bin" in tk.format_large(r)


# --- dev tools -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,expect", [
    ('format this json {"a":1,"b":[1,2]}', '"b": ['),
    ('validate json {"a":1', "invalid JSON"),
    ("base64 encode hello world", base64.b64encode(b"hello world").decode()),
    ("base64 decode aGVsbG8=", "hello"),
    ("url encode a b&c", "a%20b%26c"),
    ("url decode a%20b%26c", "a b&c"),
    ("sha256 of abc", hashlib.sha256(b"abc").hexdigest()),
    ("md5 hello", hashlib.md5(b"hello").hexdigest()),
    ("explain cron */15 * * * *", "every 15 minutes"),
    ("cron: 30 9 * * 1-5", "09:30"),
    ("chmod 755", "rwxr-xr-x"),
    ("chmod 777", "Anyone can write"),
    ("permissions rw-r--r--", "chmod 644"),
    ("unix time 1700000000", "2023"),
    ("test regex \\d+ on abc 12 de 345", "matches 2 times"),
    ("192.168.1.0/24", "254 usable"),
    ("#ff8800", "rgb(255, 136, 0)"),
    ("rgb(255, 136, 0)", "#ff8800"),
    ("what does http 502 mean", "Bad Gateway"),
    ("1.5 GB in MiB", "1,431"),
])
def test_dev_tool_conversions(text, expect):
    """Test dev tool conversions.

    Args:
        text: The text to work on.
        expect: The expect.
    """
    try:
        out = tk.dev_tool(text)["text"]
    except ValueError as e:
        out = str(e)
    assert expect in out


def test_dev_tool_uuid_and_now():
    """Check that dev tool uuid and now."""
    u = tk.dev_tool("generate a uuid")["result"]
    assert len(u) == 36 and u.count("-") == 4
    assert abs(tk.dev_tool("current unix time now")["result"] - time.time()) < 5


def test_dev_tool_jwt():
    """Test dev tool jwt."""
    def part(d):
        """Stand-in for ``part`` used by this test.

        Args:
            d: The d.

        Returns:
            The part.
        """
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")
    tok = f"{part({'alg': 'HS256'})}.{part({'sub': 'ada', 'exp': 1})}.sig"
    r = tk.dev_tool(f"decode jwt {tok}")
    assert r["result"]["payload"]["sub"] == "ada" and "EXPIRED" in r["text"]


def test_engine_dev_tool_unknown_asks_with_help():
    """Check that engine dev tool unknown asks with help."""
    out = _engine().handle("dev_tool", {"raw_query": "do the thing"}, {})
    assert out["data"].get("needs_clarification") and "base64" in out["response"]


def test_engine_dev_tool_bad_input_is_explained():
    """Check that engine dev tool bad input is explained."""
    out = _engine().handle("dev_tool", {"raw_query": 'validate json {"a":'}, {})
    assert "invalid JSON" in out["response"]


# --- error explainer -----------------------------------------------------------------------------------------------

PY_TB = '''Traceback (most recent call last):
  File "/home/me/proj/app.py", line 12, in <module>
    main()
  File "/home/me/proj/app.py", line 8, in main
    import yaml
ModuleNotFoundError: No module named 'yaml'
'''

LIB_TB = '''Traceback (most recent call last):
  File "/home/me/proj/run.py", line 3, in <module>
    requests.get(url)
  File "/usr/lib/python3/site-packages/requests/api.py", line 73, in get
    raise ConnectionError(e)
requests.exceptions.ConnectionError: HTTPConnectionPool(host='localhost', port=8000): Connection refused
'''


def test_explain_python_traceback():
    """Test explain python traceback."""
    r = tk.explain_error(PY_TB)
    assert r["exception"] == "ModuleNotFoundError" and "line 8" in r["where"]
    assert "pip install yaml" in r["fix"]


def test_explain_points_at_your_code_when_a_library_raises():
    """Check that explain points at your code when a library raises."""
    r = tk.explain_error(LIB_TB)
    assert "run.py, line 3" in r["where"] and "Nothing is listening" in r["meaning"]


@pytest.mark.parametrize("text,needle", [
    ("TypeError: Cannot read properties of undefined (reading 'map')\n    at render (/src/App.js:10:5)",
     "App.js, line 10"),
    ("AttributeError: 'NoneType' object has no attribute 'split'", "is None"),
    ("KeyError: 'user_id'", "'user_id'"),
    ("Error: listen EADDRINUSE: address already in use :::3000", "port is already taken"),
    ("! [rejected] main -> main (non-fast-forward)", "pull --rebase"),
    ("bash: kubectl: command not found", "PATH"),
])
def test_explain_known_errors(text, needle):
    """Test explain known errors.

    Args:
        text: The text to work on.
        needle: The needle.
    """
    assert needle in tk.format_error(tk.explain_error(text))


def test_explain_unknown_asks_for_traceback():
    """Check that explain unknown asks for traceback."""
    assert "Paste the full traceback" in tk.format_error(tk.explain_error("it broke"))


def test_engine_explain_error_strips_the_question():
    """Check that engine explain error strips the question."""
    out = _engine().handle("explain_error",
                           {"raw_query": "what does this error mean: ZeroDivisionError: division by zero"}, {})
    assert "Division by zero" in out["response"]


# --- wiring --------------------------------------------------------------------------------------------------------

def test_every_workshop_intent_is_registered_and_handled():
    """Check that every workshop intent is registered and handled."""
    from modules.hecate.intent_registry import INTENT_MODULE_MAP, risk_for
    eng = _engine()
    for bare in ("machine_status", "port_check", "repo_health", "large_files", "dev_tool",
                 "explain_error"):
        assert INTENT_MODULE_MAP["hephaestus_" + bare] == "hephaestus"
        assert eng.can_handle(bare)
    assert risk_for("prometheus_site_check") == "EXTERNAL"
    assert risk_for("hephaestus_dev_tool") == "READ"


def test_inbox_flags_a_nearly_full_disk(monkeypatch):
    """Check that inbox flags a nearly full disk.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    import shutil
    monkeypatch.setattr(shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(100, 96, 4))
    items = _engine().inbox_items()
    assert items and items[0]["kind"] == "system" and "96%" in items[0]["title"]
