"""
tests/conftest.py

Installs lightweight fake modules into sys.modules for third-party packages
that are hardware-bound (mic/speaker), require native binaries, or hit the
network at *import time* — vosk, webrtcvad, faster_whisper, pyttsx3,
noisereduce, and python-telegram-bot.

This runs before any test module imports code from core/, so
core/wake_word.py, core/stt.py, core/tts.py, core/noise_filter.py, and
core/telegram_bot.py can be imported normally in a CI/sandbox environment
that doesn't have Vosk models, a sound card, or the telegram package
installed.

Individual test files further customize the relevant fake attributes
(e.g. monkeypatching `vosk.Model` to raise) per-test; this file only
guarantees the imports succeed with sane default Mocks.

google-api-python-client / google-auth-oauthlib are deliberately NOT
stubbed here: core/google_agent.py defers those imports to inside
authenticate(), so each test that exercises authenticate() installs its
own scoped fakes (see test_google_agent.py) rather than polluting every
test in the suite.
"""
import os
import sys
import types
from unittest.mock import MagicMock

import pytest

# Some packages (garmin-fit-sdk) bring a folder of their own called "tests"; here the name means this one.
_here = types.ModuleType("tests")
_here.__path__ = [os.path.dirname(os.path.abspath(__file__))]
sys.modules["tests"] = _here


def _install_fake_module(name: str, **attrs) -> types.ModuleType:
    """Create (or fetch) a fake module under `name`, set attrs, register it.

    Args:
        name (str): Name to use.
        **attrs: Extra keyword arguments, passed through.

    Returns:
        types.ModuleType: The result of install fake module.
    """
    mod = sys.modules.get(name) or types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules[name] = mod
    return mod


# ---------------------------------------------------------------------------
# vosk (core/wake_word.py)
# ---------------------------------------------------------------------------
_install_fake_module(
    "vosk",
    Model=MagicMock(name="vosk.Model"),
    KaldiRecognizer=MagicMock(name="vosk.KaldiRecognizer"),
)

# ---------------------------------------------------------------------------
# webrtcvad (core/stt.py)
# ---------------------------------------------------------------------------
_install_fake_module("webrtcvad", Vad=MagicMock(name="webrtcvad.Vad"))

# ---------------------------------------------------------------------------
# faster_whisper (core/stt.py)
# ---------------------------------------------------------------------------
_install_fake_module("faster_whisper", WhisperModel=MagicMock(name="faster_whisper.WhisperModel"))

# ---------------------------------------------------------------------------
# noisereduce (core/noise_filter.py)
# ---------------------------------------------------------------------------
_install_fake_module("noisereduce", reduce_noise=MagicMock(name="noisereduce.reduce_noise"))

# ---------------------------------------------------------------------------
# sounddevice (core/stt.py, core/barge_in.py, core/wake_word.py)
# ---------------------------------------------------------------------------
# sounddevice raises OSError("PortAudio library not found") at IMPORT time
# on any machine without PortAudio installed — CI containers and sandboxes
# included. That made tests/test_main.py, test_stt.py, test_tts.py,
# test_barge_in.py and test_wake_word.py fail at *collection*, so they
# reported as errors rather than running, on exactly the machines most
# likely to be running the suite unattended.
_install_fake_module(
    "sounddevice",
    InputStream=MagicMock(name="sounddevice.InputStream"),
    OutputStream=MagicMock(name="sounddevice.OutputStream"),
    RawInputStream=MagicMock(name="sounddevice.RawInputStream"),
    RawOutputStream=MagicMock(name="sounddevice.RawOutputStream"),
    query_devices=MagicMock(name="sounddevice.query_devices", return_value=[]),
    default=types.SimpleNamespace(device=(0, 0), samplerate=16000),
    play=MagicMock(name="sounddevice.play"),
    stop=MagicMock(name="sounddevice.stop"),
    wait=MagicMock(name="sounddevice.wait"),
    sleep=MagicMock(name="sounddevice.sleep"),
    PortAudioError=type("PortAudioError", (Exception,), {}),
)

# ---------------------------------------------------------------------------
# pyttsx3 (core/tts.py)
# ---------------------------------------------------------------------------
_install_fake_module("pyttsx3", init=MagicMock(name="pyttsx3.init"))

# ---------------------------------------------------------------------------
# modules.pluto — conditional PACKAGE stub
# ---------------------------------------------------------------------------
# Pluto pulls in a long chain of optional, heavyweight backends at import
# time (psycopg2, redis, qdrant_client, polars, xgboost, langgraph, pypfopt,
# langchain_core). They're all in requirements.txt, so on a fully-installed
# dev machine this stub never installs and the real package is used. On a
# machine where any of them is absent — CI, a sandbox, a fresh clone with a
# partial install — main.py cannot be imported at all without it, which
# blocks tests that have nothing to do with Pluto.
# Critically, the stub sets a real __path__, so it behaves as a PACKAGE:
# `from modules.pluto.market_data import ...` still resolves to the real
# submodule on disk. tests/test_main.py previously installed a plain module
# object here with no __path__, which meant that once it had run, every
# modules.pluto submodule import in the same session failed with
# "'modules.pluto' is not a package" — so tests/test_pluto.py errored at
# collection or not depending purely on which file pytest loaded first.
try:  # pragma: no cover - depends on what's installed
    import modules.pluto  # noqa: F401
except Exception:  # ImportError, or anything else raised at import time
    _repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    _pluto_stub = types.ModuleType("modules.pluto")
    _pluto_stub.__path__ = [os.path.join(_repo_root, "modules", "pluto")]
    _pluto_stub.PlutoEngine = type("PlutoEngine", (), {"name": "pluto"})
    sys.modules["modules.pluto"] = _pluto_stub

# ---------------------------------------------------------------------------
# python-telegram-bot (core/telegram_bot.py)
# ---------------------------------------------------------------------------
class _FakeInlineKeyboardButton:
    """Records what the bot put on a button so tests can read it back."""

    def __init__(self, text, callback_data=None, **_kwargs):
        """Initialise the instance.

        Args:
            text: The text to work on.
            callback_data: The callback data. Optional.
            **_kwargs: Extra keyword arguments, passed through.
        """
        self.text = text
        self.callback_data = callback_data


class _FakeInlineKeyboardMarkup:
    """Fake inline keyboard markup used in place of the real one."""
    def __init__(self, inline_keyboard, **_kwargs):
        """Initialise the instance.

        Args:
            inline_keyboard: The inline keyboard.
            **_kwargs: Extra keyword arguments, passed through.
        """
        self.inline_keyboard = inline_keyboard


_telegram = _install_fake_module(
    "telegram",
    Update=MagicMock(name="telegram.Update"),
    InlineKeyboardButton=_FakeInlineKeyboardButton,
    InlineKeyboardMarkup=_FakeInlineKeyboardMarkup,
)
_install_fake_module(
    "telegram.constants",
    ChatAction=types.SimpleNamespace(TYPING="typing", UPLOAD_PHOTO="upload_photo"),
)


class _FakeApplicationBuilder:
    """Chained builder mimicking telegram.ext.ApplicationBuilder's fluent API."""

    def __init__(self):
        """Initialise the instance."""
        self._token = None

    def token(self, token):
        """Return the token.

        Args:
            token: The token.

        Returns:
            The token.
        """
        self._token = token
        return self

    def build(self):
        """Build the ``_FakeApplicationBuilder``.

        Returns:
            The result.
        """
        app = MagicMock(name="telegram.ext.Application")
        app.running = False
        app.add_handler = MagicMock()
        return app


_install_fake_module(
    "telegram.ext",
    ApplicationBuilder=_FakeApplicationBuilder,
    CommandHandler=MagicMock(name="telegram.ext.CommandHandler"),
    MessageHandler=MagicMock(name="telegram.ext.MessageHandler"),
    CallbackQueryHandler=MagicMock(name="telegram.ext.CallbackQueryHandler"),
    ContextTypes=types.SimpleNamespace(DEFAULT_TYPE=MagicMock(name="ContextTypes.DEFAULT_TYPE")),
    filters=types.SimpleNamespace(
        TEXT=MagicMock(name="filters.TEXT"),
        COMMAND=MagicMock(name="filters.COMMAND"),
        VOICE=MagicMock(name="filters.VOICE"),
        LOCATION=MagicMock(name="filters.LOCATION"),
        PHOTO=MagicMock(name="filters.PHOTO"),
        Document=types.SimpleNamespace(ALL=MagicMock(name="filters.Document.ALL")),
    ),
)
# Note: `filters.TEXT & ~filters.COMMAND` is evaluated at HestiaTelegramBot.__init__
# time in telegram_bot.py. MagicMock implements the bitwise dunders
# (__and__, __invert__, etc.) out of the box, so this "just works" without
# any extra configuration here.


import pytest as _pytest


@_pytest.fixture(autouse=True)
def _no_live_api_search(monkeypatch):
    """Unit tests must not hit the network: disable the API/ddgs search tier so the
    browser-path tests exercise the browser (see core/browser_agent._api_search).

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    try:
        from core.browser_agent import HestiaBrowserAgent as BrowserAgent
        monkeypatch.setattr(BrowserAgent, "_api_search", lambda self, q, n=3: [])
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Optional heavy libraries
# A few tests exercise the real library (LightGBM forecasts, a vectorbt backtest, PyPortfolioOpt, a real Chroma index).
# On a machine without it they used to fail, which made a red build mean "something is missing" instead of "something
# broke". They are now skipped, with the reason shown, only when the library genuinely cannot be imported. Where it is
# installed they run as before.
# ---------------------------------------------------------------------------
import importlib.util as _ilu

_NEEDS = {
    "vectorbt": ("tests/test_pluto.py::TestStrategyBacktesterRealRun",),
    "lightgbm": ("tests/test_pluto.py::TestSpendForecasterForecast", "tests/test_pluto_extras.py::TestForecastIntervals"),
    "pypfopt": ("tests/test_pluto.py::TestPortfolioOptimizerOptimize",),
    "chromadb": ("tests/test_iris_embeddings.py::TestImageVectorIndexUpsertQueryDelete",
                 "tests/test_iris_embeddings.py::TestImageVectorIndexFailureHandling",
                 "tests/test_iris_embeddings.py::TestAnalyserEmbedIntegration",
                 "tests/test_iris_embeddings.py::TestIrisEngineSemanticSearch",
                 "tests/test_athena_reingestion.py::test_modified_file_search_reflects_new_content_not_stale_content",
                 "tests/test_mnemosyne.py::test_learn_and_recall_end_to_end"),
}


def pytest_collection_modifyitems(config, items):
    """Pytest collection modifyitems.

    Args:
        config: Configuration mapping.
        items: Items to work on.
    """
    import pytest
    missing = {lib for lib in _NEEDS if _ilu.find_spec(lib) is None}
    if not missing:
        return
    for item in items:
        nid = item.nodeid.replace("\\", "/")
        for lib in missing:
            if any(nid.startswith(prefix) for prefix in _NEEDS[lib]):
                item.add_marker(pytest.mark.skip(reason=f"optional library '{lib}' is not installed"))
                break



# ---------------------------------------------------------------- real chromadb or skip
def _real_chromadb_available() -> bool:
    """True only when the installed chromadb is the real package, not tests/_stubs/chromadb.

    Returns:
        bool: True if so, otherwise False.
    """
    import importlib.util
    spec = importlib.util.find_spec("chromadb")
    return spec is not None and "_stubs" not in (spec.origin or "")


requires_real_chromadb = _pytest.mark.skipif(
    not _real_chromadb_available(),
    reason="needs the real chromadb package (pip install chromadb); the test stub has no similarity search",
)


# ---------------------------------------------------------------- no real internet in unit tests
_LOCAL_HOSTS = ("127.0.0.1", "localhost", "[::1]", "testserver")


@_pytest.fixture(autouse=True)
def _no_real_http(request, monkeypatch):
    """Unit tests must not depend on the internet or third-party uptime. Any real HTTP request made through
    ``requests`` to a non-local host fails fast with ConnectionError, exactly as it would offline, so the code's
    offline path is what gets tested. Tests that mock requests (``patch("...requests.get")``) are unaffected.
    Mark a test ``@pytest.mark.allow_network`` to opt out.

    Args:
        request: The incoming request.
        monkeypatch: Pytest fixture for patching attributes and environment variables.

    Yields:
        The prepared no real http.
    """
    if request.node.get_closest_marker("allow_network"):
        yield
        return
    try:
        import requests
        import requests.sessions
    except ImportError:
        yield
        return
    original = requests.sessions.Session.request

    def guarded(self, method, url, *args, **kwargs):
        """Stand-in for ``guarded`` used by ``_no_real_http``.

        Args:
            method: The method.
            url: URL to fetch or open.
            *args: Extra positional arguments, passed through.
            **kwargs: Extra keyword arguments, passed through.

        Returns:
            The guarded.

        Raises:
            requests.exceptions.ConnectionError: If ``not any((h in str(url) for h in _LOCAL_HOSTS))``.
        """
        if not any(h in str(url) for h in _LOCAL_HOSTS):
            raise requests.exceptions.ConnectionError(f"real network access is blocked in tests: {method} {url}")
        return original(self, method, url, *args, **kwargs)

    monkeypatch.setattr(requests.sessions.Session, "request", guarded)
    # ddgs (web search) and websocket-client have their own HTTP stacks: block those too.
    try:
        import ddgs

        def _no_search(*a, **k):
            """Stand-in for ``_no_search`` used by ``_no_real_http``.

            Args:
                *a: Extra positional arguments, passed through.
                **k: Extra keyword arguments, passed through.

            Raises:
                ConnectionError: When this point is reached.
            """
            raise ConnectionError("real web search is blocked in tests")
        monkeypatch.setattr(ddgs.DDGS, "text", _no_search, raising=False)
        monkeypatch.setattr(ddgs.DDGS, "news", _no_search, raising=False)
    except ImportError:
        pass
    try:
        import websocket
        _orig_ws = websocket.create_connection

        def _ws(url, *a, **k):
            """Stand-in for ``_ws`` used by ``_no_real_http``.

            Args:
                url: URL to fetch or open.
                *a: Extra positional arguments, passed through.
                **k: Extra keyword arguments, passed through.

            Returns:
                The ws.

            Raises:
                ConnectionError: If ``not any((h in str(url) for h in _LOCAL_HOSTS))``.
            """
            if not any(h in str(url) for h in _LOCAL_HOSTS):
                raise ConnectionError(f"real network access is blocked in tests: {url}")
            return _orig_ws(url, *a, **k)
        monkeypatch.setattr(websocket, "create_connection", _ws)
    except ImportError:
        pass
    yield


_NETWORK_OK = {"on": False}


def _install_session_network_block():
    """The per-test fixture above is undone at teardown, so a worker thread that outlives its test (a thread pool still
    draining searches) could reach the real internet afterwards. These wrappers stay for the whole session and only let
    a call through while an ``allow_network`` test is running."""
    try:
        import ddgs

        from ddgs import http_client as _ddgs_http
        _orig_http = _ddgs_http.HttpClient.request

        def _http(self, *a, **k):   # every ddgs engine goes through this client
            """Stand-in for ``_http`` used by ``_install_session_network_block``.

            Args:
                *a: Extra positional arguments, passed through.
                **k: Extra keyword arguments, passed through.

            Returns:
                The http.

            Raises:
                ConnectionError: If ``not _NETWORK_OK['on']``.
            """
            if not _NETWORK_OK["on"]:
                raise ConnectionError("real web search is blocked in tests")
            return _orig_http(self, *a, **k)
        _ddgs_http.HttpClient.request = _http
        for name in ("text", "news", "images", "videos", "books"):
            orig = getattr(ddgs.DDGS, name, None)
            if orig is None:
                continue

            def make(orig):
                """Stand-in for ``make`` used by ``_install_session_network_block``.

                Args:
                    orig: The orig.

                Returns:
                    The result.
                """
                def wrapped(self, *a, **k):
                    """Stand-in for ``wrapped`` used by ``make``.

                    Args:
                        *a: Extra positional arguments, passed through.
                        **k: Extra keyword arguments, passed through.

                    Returns:
                        The wrapped.

                    Raises:
                        ConnectionError: If ``not _NETWORK_OK['on']``.
                    """
                    if not _NETWORK_OK["on"]:
                        raise ConnectionError("real web search is blocked in tests")
                    return orig(self, *a, **k)
                return wrapped
            setattr(ddgs.DDGS, name, make(orig))
    except ImportError:
        pass
    try:
        import requests.sessions

        orig_req = requests.sessions.Session.request

        def req(self, method, url, *a, **k):
            """Stand-in for ``req`` used by ``_install_session_network_block``.

            Args:
                method: The method.
                url: URL to fetch or open.
                *a: Extra positional arguments, passed through.
                **k: Extra keyword arguments, passed through.

            Returns:
                The req.

            Raises:
                requests.exceptions.ConnectionError: If ``not _NETWORK_OK['on'] and (not any((h in str(url)
                    for h in _LOCAL_H...``.
            """
            if not _NETWORK_OK["on"] and not any(h in str(url) for h in _LOCAL_HOSTS):
                raise requests.exceptions.ConnectionError(f"real network access is blocked in tests: {method} {url}")
            return orig_req(self, method, url, *a, **k)
        requests.sessions.Session.request = req
    except ImportError:
        pass


@_pytest.fixture(autouse=True)
def _network_flag(request):
    """Provide network flag for the tests.

    Args:
        request: The incoming request.

    Yields:
        The prepared network flag.
    """
    _NETWORK_OK["on"] = bool(request.node.get_closest_marker("allow_network"))
    yield
    _NETWORK_OK["on"] = False


def pytest_configure(config):
    """Pytest configure.

    Args:
        config: Configuration mapping.
    """
    config.addinivalue_line("markers", "allow_network: let this test make real HTTP requests")
    _install_session_network_block()


@pytest.fixture(autouse=True)
def _no_request_left_over():
    """Forget the last request between tests; the program itself does that with every new request."""
    from core.request_origin import remember_typed

    remember_typed("")
    yield
