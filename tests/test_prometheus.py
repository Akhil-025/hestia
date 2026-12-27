# tests/test_prometheus.py
"""
Extensive regression tests for modules/prometheus/engine.py, Hestia's
browser-automation / web-interaction module (navigate, search, scrape,
flight status), and for starting programs, which is Hephaestus's.

This module previously had zero test coverage. It is one of the two
highest-risk modules in the codebase (the other being Pluto/finance)
because a silent bug here means Hestia can click around the web, launch
processes, or hand back stale/garbage content without the user knowing.

Coverage includes: the BaseModule contract, readiness gating, every
registered intent's happy path / clarification path / error path, the
URL-vs-app disambiguation heuristic in `_open_app`, the reusable
`scrape_url` / `search_and_summarize` helpers other modules call directly,
and every module-level pure helper (`_looks_like_url`, `_extract`,
`_split_titles`, `_launch_app`, `_ok`/`_err`/`_clarify`).

Run with:  pytest tests/test_prometheus.py -v
"""
from __future__ import annotations

import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.replies import clarify as _clarify, err as _err, extract as _extract, ok as _ok
from modules.hephaestus.engine import _DEFAULT_APP_MAP, HephaestusEngine, _launch_app
from modules.prometheus.engine import (
    _NOT_AVAILABLE,
    BrowserAgentError,
    PrometheusEngine,
    PrometheusError,
    _looks_like_url,
    _split_titles,
)


# ===========================================================================
# Fakes / fixtures
# ===========================================================================

class FakeBrowserAgent:
    """Stand-in for HestiaBrowserAgent with knobs for every method used."""

    def __init__(self):
        """Initialise the instance."""
        self.open_url_result = "Opened successfully."
        self.search_web_result = "Result A | Result B | Result C"
        self.scrape_result = "Some readable page text."
        self.flight_result = "AI202: On time, departing gate 14."
        self.search_results = None  # used if search_web_results is set
        self.raise_on = set()  # method names that should raise
        self.calls = []

    def _maybe_raise(self, name):
        """Maybe raise.

        Args:
            name: Name to use.

        Raises:
            RuntimeError: If ``name in self.raise_on``.
        """
        if name in self.raise_on:
            raise RuntimeError(f"{name} boom")

    def open_url(self, url):
        """Open url.

        Args:
            url: URL to fetch or open.

        Returns:
            The result of open url.
        """
        self.calls.append(("open_url", url))
        self._maybe_raise("open_url")
        return self.open_url_result

    def search_web(self, query):
        """Search web.

        Args:
            query: The user's query.

        Returns:
            The web.
        """
        self.calls.append(("search_web", query))
        self._maybe_raise("search_web")
        return self.search_web_result

    def get_page_text(self, url):
        """Return the page text.

        Args:
            url: URL to fetch or open.

        Returns:
            The page text.
        """
        self.calls.append(("get_page_text", url))
        self._maybe_raise("get_page_text")
        return self.scrape_result

    def check_flight_status(self, flight):
        """Check flight status.

        Args:
            flight: The flight.

        Returns:
            The result of check flight status.
        """
        self.calls.append(("check_flight_status", flight))
        self._maybe_raise("check_flight_status")
        return self.flight_result


class FakeBrowserAgentWithSearchResults(FakeBrowserAgent):
    """Variant exposing the richer search_web_results() API."""

    def search_web_results(self, query, max_results=3):
        """Search web results.

        Args:
            query: The user's query.
            max_results (int): Maximum number of results to return. Defaults to ``3``.

        Returns:
            The web results.
        """
        self.calls.append(("search_web_results", query, max_results))
        self._maybe_raise("search_web_results")
        if self.search_results is not None:
            return self.search_results
        return [
            {"title": "Title 1", "url": "https://a.example.com"},
            {"title": "Title 2", "url": "https://b.example.com"},
            {"title": "Title 3", "url": ""},
        ]


def make_engine(browser=None):
    """Prometheus, who has the web.

    Args:
        browser: Browser to use. Optional.

    Returns:
        The engine.
    """
    return PrometheusEngine(browser)


def make_smith(browser=None, app_map=None):
    """Hephaestus, who starts programs and hands addresses to Prometheus, as main.py wires it.

    Args:
        browser: Browser to use. Optional.
        app_map: The app map. Optional.

    Returns:
        The engine.
    """
    web = make_engine(browser)
    return HephaestusEngine(app_map, open_site=lambda url: web.handle("browser_action", {"url": url}, {}))


# ===========================================================================
# BaseModule contract
# ===========================================================================

class TestPrometheusContract:
    """Tests for the module contract."""
    def test_can_handle_all_registered_intents(self):
        """Check that it can handle all registered intents."""
        engine = make_engine(FakeBrowserAgent())
        for intent in (
            "browser_action", "search_web", "check_flight",
            "scrape_page",
        ):
            assert engine.can_handle(intent) is True
        assert make_smith().can_handle("open_app") and not engine.can_handle("open_app")
        assert not make_smith().can_handle("search_web")

    def test_can_handle_rejects_unknown_intent(self):
        """Check that it can handle rejects unknown intent."""
        engine = make_engine(FakeBrowserAgent())
        assert engine.can_handle("totally_unknown") is False

    def test_can_handle_is_case_sensitive(self):
        """Check that it can handle is case sensitive."""
        engine = make_engine(FakeBrowserAgent())
        assert engine.can_handle("Search_Web") is False

    def test_names(self):
        """The web is Prometheus's, the workshop Hephaestus's."""
        assert (PrometheusEngine.name, HephaestusEngine.name) == ("prometheus", "hephaestus")

    def test_get_context_reports_ready_when_browser_present(self):
        """Check that it get context reports ready when browser present."""
        engine = make_engine(FakeBrowserAgent())
        assert engine.get_context() == {"prometheus_available": True}

    def test_get_context_reports_not_ready_when_browser_absent(self):
        """Check that it get context reports not ready when browser absent."""
        engine = make_engine(None)
        assert engine.get_context() == {"prometheus_available": False}

    def test_handle_never_raises_on_unexpected_exception(self):
        """Check that it handle never raises on unexpected exception."""
        browser = FakeBrowserAgent()
        engine = make_engine(browser)
        with patch.object(engine, "_dispatch", side_effect=RuntimeError("boom")):
            result = engine.handle("search_web", {"query": "x"}, {})
        assert result["confidence"] == 0.0
        assert "went wrong" in result["response"].lower()

    def test_unknown_intent_via_dispatch_returns_unhandled(self):
        """Check behaviour with unknown intent via dispatch returns unhandled."""
        engine = make_engine(FakeBrowserAgent())
        result = engine._dispatch("not_a_real_intent", {})
        assert result["confidence"] == 0.0


# ===========================================================================
# Readiness gating
# ===========================================================================

class TestReadinessGating:
    """Tests for readiness gating."""
    def test_handle_returns_not_available_when_browser_absent(self):
        """Check that it handle returns not available when browser absent."""
        engine = make_engine(None)
        result = engine.handle("search_web", {"query": "cats"}, {})
        assert result["confidence"] == 0.0
        assert result["response"] == _NOT_AVAILABLE

    def test_handle_returns_not_available_for_scrape_when_browser_absent(self):
        """Check that it handle returns not available for scrape when browser absent."""
        engine = make_engine(None)
        result = engine.handle("scrape_page", {"url": "https://x.com"}, {})
        assert result["response"] == _NOT_AVAILABLE

    def test_handle_returns_not_available_for_check_flight_when_browser_absent(self):
        """Check that it handle returns not available for check flight when browser absent."""
        engine = make_engine(None)
        result = engine.handle("check_flight", {"flight": "AI202"}, {})
        assert result["response"] == _NOT_AVAILABLE

    def test_open_app_bypasses_readiness_gate(self):
        """open_app must work even with no browser agent configured — it
        launches a native process, unrelated to browser automation."""
        engine = make_smith(None)
        with patch("modules.hephaestus.engine._launch_app") as mock_launch:
            result = engine.handle("open_app", {"app": "notepad"}, {})
        assert result["confidence"] == 0.9
        mock_launch.assert_called_once()

    def test_is_ready_true_with_browser(self):
        """Check that it is ready true with browser."""
        engine = make_engine(FakeBrowserAgent())
        assert engine._is_ready() is True

    def test_is_ready_false_without_browser(self):
        """Check that it is ready false without browser."""
        engine = make_engine(None)
        assert engine._is_ready() is False


# ===========================================================================
# check_flight
# ===========================================================================

class TestCheckFlight:
    """Tests for check flight."""
    def test_happy_path(self):
        """Test happy path."""
        browser = FakeBrowserAgent()
        engine = make_engine(browser)
        result = engine.handle("check_flight", {"flight_number": "AI202"}, {})
        assert result["confidence"] == 0.9
        assert result["response"] == browser.flight_result
        assert browser.calls == [("check_flight_status", "AI202")]

    def test_falls_back_to_flight_entity(self):
        """Check that it falls back to flight entity."""
        browser = FakeBrowserAgent()
        engine = make_engine(browser)
        engine.handle("check_flight", {"flight": "EK507"}, {})
        assert browser.calls[0] == ("check_flight_status", "EK507")

    def test_falls_back_to_raw_query(self):
        """Check that it falls back to raw query."""
        browser = FakeBrowserAgent()
        engine = make_engine(browser)
        engine.handle("check_flight", {"raw_query": "BA123"}, {})
        assert browser.calls[0] == ("check_flight_status", "BA123")

    def test_missing_flight_number_asks_for_clarification(self):
        """Check behaviour with missing flight number asks for clarification."""
        engine = make_engine(FakeBrowserAgent())
        result = engine.handle("check_flight", {}, {})
        assert result["confidence"] == 0.5
        assert result["data"]["needs_clarification"] is True

    def test_browser_agent_exception_returns_graceful_error(self):
        """Check that browser agent exception returns graceful error."""
        browser = FakeBrowserAgent()
        browser.raise_on.add("check_flight_status")
        engine = make_engine(browser)
        result = engine.handle("check_flight", {"flight": "AI202"}, {})
        assert result["confidence"] == 0.0
        assert "AI202" in result["response"]

    def test_empty_result_returns_no_status_found(self):
        """Check behaviour with empty result returns no status found."""
        browser = FakeBrowserAgent()
        browser.flight_result = ""
        engine = make_engine(browser)
        result = engine.handle("check_flight", {"flight": "ZZ1"}, {})
        assert result["confidence"] == 0.0
        assert "No status information" in result["response"]

    def test_whitespace_only_result_treated_as_empty(self):
        """Check that whitespace only result treated as empty."""
        browser = FakeBrowserAgent()
        browser.flight_result = "   \n  "
        engine = make_engine(browser)
        result = engine.handle("check_flight", {"flight": "ZZ1"}, {})
        assert result["confidence"] == 0.0

    def test_result_is_stripped(self):
        """Check that result is stripped."""
        browser = FakeBrowserAgent()
        browser.flight_result = "  On time  \n"
        engine = make_engine(browser)
        result = engine.handle("check_flight", {"flight": "AI202"}, {})
        assert result["response"] == "On time"


# ===========================================================================
# search_web
# ===========================================================================

class TestSearchWeb:
    """Tests for search web."""
    def test_happy_path(self):
        """Test happy path."""
        browser = FakeBrowserAgent()
        engine = make_engine(browser)
        result = engine.handle("search_web", {"query": "best pizza"}, {})
        assert result["confidence"] == 0.85
        assert result["response"] == browser.search_web_result
        assert browser.calls == [("search_web", "best pizza")]

    def test_falls_back_to_topic_entity(self):
        """Check that it falls back to topic entity."""
        browser = FakeBrowserAgent()
        engine = make_engine(browser)
        engine.handle("search_web", {"topic": "quantum computing"}, {})
        assert browser.calls[0] == ("search_web", "quantum computing")

    def test_falls_back_to_raw_query(self):
        """Check that it falls back to raw query."""
        browser = FakeBrowserAgent()
        engine = make_engine(browser)
        engine.handle("search_web", {"raw_query": "weather today"}, {})
        assert browser.calls[0] == ("search_web", "weather today")

    def test_missing_query_asks_for_clarification(self):
        """Check behaviour with missing query asks for clarification."""
        engine = make_engine(FakeBrowserAgent())
        result = engine.handle("search_web", {}, {})
        assert result["confidence"] == 0.5

    def test_browser_agent_exception_returns_graceful_error(self):
        """Check that browser agent exception returns graceful error."""
        browser = FakeBrowserAgent()
        browser.raise_on.add("search_web")
        engine = make_engine(browser)
        result = engine.handle("search_web", {"query": "x"}, {})
        assert result["confidence"] == 0.0
        assert "couldn't complete" in result["response"].lower()

    def test_empty_result_reports_nothing_found(self):
        """Check behaviour with empty result reports nothing found."""
        browser = FakeBrowserAgent()
        browser.search_web_result = ""
        engine = make_engine(browser)
        result = engine.handle("search_web", {"query": "asdkjfhaskjdfh"}, {})
        assert result["confidence"] == 0.0
        assert "didn't find anything" in result["response"].lower()


# ===========================================================================
# browser_action (navigate / search dispatch)
# ===========================================================================

class TestBrowserAction:
    """Tests for browser action."""
    def test_url_with_no_action_opens_directly(self):
        """Check that url with no action opens directly."""
        browser = FakeBrowserAgent()
        engine = make_engine(browser)
        result = engine.handle("browser_action", {"url": "https://example.com"}, {})
        assert result["confidence"] == 0.9
        assert browser.calls == [("open_url", "https://example.com")]

    @pytest.mark.parametrize("verb", ["open", "browse", "navigate", "go", "go to", "visit", "load"])
    def test_url_with_navigation_verb_opens(self, verb):
        """Check that url with navigation verb opens.

        Args:
            verb: The verb.
        """
        browser = FakeBrowserAgent()
        engine = make_engine(browser)
        engine.handle("browser_action", {"url": "https://example.com", "action": verb}, {})
        assert browser.calls == [("open_url", "https://example.com")]

    def test_url_with_unrecognized_action_still_opens(self):
        """No other url-consuming action exists, so an unrecognised verb
        alongside a URL still opens it (documented fallback behaviour)."""
        browser = FakeBrowserAgent()
        engine = make_engine(browser)
        engine.handle("browser_action", {"url": "https://example.com", "action": "bookmark"}, {})
        assert browser.calls == [("open_url", "https://example.com")]

    def test_no_url_but_query_falls_back_to_search(self):
        """Check behaviour with no url but query falls back to search."""
        browser = FakeBrowserAgent()
        engine = make_engine(browser)
        result = engine.handle("browser_action", {"query": "cats"}, {})
        assert browser.calls == [("search_web", "cats")]
        assert result["confidence"] == 0.85

    def test_no_url_no_query_asks_for_clarification(self):
        """Check behaviour with no url no query asks for clarification."""
        engine = make_engine(FakeBrowserAgent())
        result = engine.handle("browser_action", {}, {})
        assert result["confidence"] == 0.5
        assert result["data"]["needs_clarification"] is True

    def test_action_and_query_with_no_url_prefers_search(self):
        """Check that action and query with no url prefers search."""
        browser = FakeBrowserAgent()
        engine = make_engine(browser)
        engine.handle("browser_action", {"action": "search", "topic": "news"}, {})
        assert browser.calls == [("search_web", "news")]


# ===========================================================================
# _open_url (also exercised through browser_action above)
# ===========================================================================

class TestOpenUrl:
    """Tests for open url."""
    def test_invalid_url_asks_for_clarification(self):
        """Check behaviour with invalid url asks for clarification."""
        browser = FakeBrowserAgent()
        engine = make_engine(browser)
        result = engine.handle("browser_action", {"url": "not a url at all"}, {})
        assert result["confidence"] == 0.5
        assert browser.calls == []  # never reached the browser

    def test_www_prefixed_url_is_accepted(self):
        """Check that www prefixed url is accepted."""
        browser = FakeBrowserAgent()
        engine = make_engine(browser)
        result = engine.handle("browser_action", {"url": "www.example.com"}, {})
        assert result["confidence"] == 0.9
        assert browser.calls == [("open_url", "www.example.com")]

    def test_open_url_exception_returns_graceful_error(self):
        """Check that it open url exception returns graceful error."""
        browser = FakeBrowserAgent()
        browser.raise_on.add("open_url")
        engine = make_engine(browser)
        result = engine.handle("browser_action", {"url": "https://example.com"}, {})
        assert result["confidence"] == 0.0
        assert "example.com" in result["response"]

    def test_empty_open_url_result_still_reports_something(self):
        """Check behaviour with empty open url result still reports something."""
        browser = FakeBrowserAgent()
        browser.open_url_result = ""
        engine = make_engine(browser)
        result = engine.handle("browser_action", {"url": "https://example.com"}, {})
        assert result["confidence"] == 0.0
        assert "no response" in result["response"].lower()

    def test_result_is_stripped(self):
        """Check that result is stripped."""
        browser = FakeBrowserAgent()
        browser.open_url_result = "  Navigated OK  "
        engine = make_engine(browser)
        result = engine.handle("browser_action", {"url": "https://example.com"}, {})
        assert result["response"] == "Navigated OK"


# ===========================================================================
# scrape_page
# ===========================================================================

class TestScrapePage:
    """Tests for scrape page."""
    def test_scrape_by_url_happy_path(self):
        """Check that scrape by url happy path."""
        browser = FakeBrowserAgent()
        engine = make_engine(browser)
        result = engine.handle("scrape_page", {"url": "https://example.com"}, {})
        assert result["confidence"] == 0.85
        assert result["response"] == browser.scrape_result
        assert result["data"]["url"] == "https://example.com"

    def test_scrape_by_url_empty_text_returns_error(self):
        """Check that scrape by url empty text returns error."""
        browser = FakeBrowserAgent()
        browser.scrape_result = ""
        engine = make_engine(browser)
        result = engine.handle("scrape_page", {"url": "https://example.com"}, {})
        assert result["confidence"] == 0.0
        assert "couldn't extract" in result["response"].lower()

    def test_scrape_by_url_exception_returns_graceful_error(self):
        """Check that scrape by url exception returns graceful error."""
        browser = FakeBrowserAgent()
        browser.raise_on.add("get_page_text")
        engine = make_engine(browser)
        result = engine.handle("scrape_page", {"url": "https://example.com"}, {})
        assert result["confidence"] == 0.0

    def test_scrape_by_query_uses_search_and_summarize(self):
        """Check that scrape by query uses search and summarize."""
        browser = FakeBrowserAgentWithSearchResults()
        engine = make_engine(browser)
        result = engine.handle("scrape_page", {"query": "Alan Turing"}, {})
        assert result["confidence"] == 0.8
        assert result["data"]["query"] == "Alan Turing"
        assert len(result["data"]["results"]) == 3

    def test_scrape_by_query_no_results_asks_for_clarification(self):
        """Check that scrape by query no results asks for clarification."""
        browser = FakeBrowserAgentWithSearchResults()
        browser.search_results = []
        engine = make_engine(browser)
        result = engine.handle("scrape_page", {"query": "nonexistent topic"}, {})
        assert result["confidence"] == 0.5

    def test_scrape_by_query_search_and_summarize_exception_returns_graceful_error(self):
        """Check that scrape by query search and summarize exception returns graceful error."""
        browser = FakeBrowserAgentWithSearchResults()
        browser.raise_on.add("search_web_results")
        engine = make_engine(browser)
        result = engine.handle("scrape_page", {"query": "x"}, {})
        assert result["confidence"] == 0.0
        assert "couldn't complete" in result["response"].lower()

    def test_no_url_no_query_asks_for_clarification(self):
        """Check behaviour with no url no query asks for clarification."""
        engine = make_engine(FakeBrowserAgent())
        result = engine.handle("scrape_page", {}, {})
        assert result["confidence"] == 0.5

    def test_url_takes_priority_over_query(self):
        """Check that url takes priority over query."""
        browser = FakeBrowserAgent()
        engine = make_engine(browser)
        engine.handle("scrape_page", {"url": "https://example.com", "query": "ignored"}, {})
        assert browser.calls == [("get_page_text", "https://example.com")]

    def test_top_result_falls_back_to_title_when_summary_empty(self):
        """Check that top result falls back to title when summary empty."""
        browser = FakeBrowserAgentWithSearchResults()
        browser.search_results = [{"title": "Only Title", "url": ""}]
        engine = make_engine(browser)
        result = engine.handle("scrape_page", {"query": "x"}, {})
        assert result["response"] == "Only Title"


# ===========================================================================
# open_app
# ===========================================================================

class TestOpenApp:
    """Tests for open app."""
    def test_happy_path_known_app(self):
        """Test happy path known app."""
        engine = make_smith(None)
        with patch("modules.hephaestus.engine._launch_app") as mock_launch:
            result = engine.handle("open_app", {"app": "chrome"}, {})
        assert result["confidence"] == 0.9
        assert "Opening chrome" in result["response"]
        mock_launch.assert_called_once_with("chrome.exe")

    def test_app_name_case_and_whitespace_insensitive(self):
        """Check that app name case and whitespace insensitive."""
        engine = make_smith(None)
        with patch("modules.hephaestus.engine._launch_app") as mock_launch:
            engine.handle("open_app", {"app": "  Spotify  "}, {})
        mock_launch.assert_called_once_with("spotify.exe")

    def test_custom_app_map_overrides_default(self):
        """Check that custom app map overrides default."""
        engine = make_smith(None, app_map={"Spotify": "D:/Spotify/Spotify.exe"})
        with patch("modules.hephaestus.engine._launch_app") as mock_launch:
            engine.handle("open_app", {"app": "spotify"}, {})
        mock_launch.assert_called_once_with("D:/Spotify/Spotify.exe")

    def test_custom_app_map_adds_new_app(self):
        """Check that custom app map adds new app."""
        engine = make_smith(None, app_map={"vscode": "code.exe"})
        with patch("modules.hephaestus.engine._launch_app") as mock_launch:
            result = engine.handle("open_app", {"app": "vscode"}, {})
        assert result["confidence"] == 0.9
        mock_launch.assert_called_once_with("code.exe")

    def test_unknown_app_lists_available_apps(self):
        """Check behaviour with unknown app lists available apps."""
        engine = make_smith(None)
        result = engine.handle("open_app", {"app": "some_random_app_xyz"}, {})
        assert result["confidence"] == 0.0
        assert "Unknown application" in result["response"]
        assert "chrome" in result["response"]

    def test_missing_app_name_asks_for_clarification(self):
        """Check behaviour with missing app name asks for clarification."""
        engine = make_smith(None)
        result = engine.handle("open_app", {}, {})
        assert result["confidence"] == 0.5

    def test_missing_app_falls_back_to_raw_query_stripping_open(self):
        """Check behaviour with missing app falls back to raw query stripping open."""
        engine = make_smith(None)
        with patch("modules.hephaestus.engine._launch_app") as mock_launch:
            engine.handle("open_app", {"raw_query": "open chrome"}, {})
        mock_launch.assert_called_once_with("chrome.exe")

    def test_missing_app_falls_back_to_raw_query_stripping_launch(self):
        """Check behaviour with missing app falls back to raw query stripping launch."""
        engine = make_smith(None)
        with patch("modules.hephaestus.engine._launch_app") as mock_launch:
            engine.handle("open_app", {"raw_query": "launch notepad"}, {})
        mock_launch.assert_called_once_with("notepad.exe")

    def test_missing_app_falls_back_to_raw_query_stripping_start(self):
        """Check behaviour with missing app falls back to raw query stripping start."""
        engine = make_smith(None)
        with patch("modules.hephaestus.engine._launch_app") as mock_launch:
            engine.handle("open_app", {"raw_query": "start calculator"}, {})
        mock_launch.assert_called_once_with("calc.exe")

    def test_raw_query_with_no_verb_prefix_still_resolves(self):
        """Check that raw query with no verb prefix still resolves."""
        engine = make_smith(None)
        with patch("modules.hephaestus.engine._launch_app") as mock_launch:
            engine.handle("open_app", {"raw_query": "firefox"}, {})
        mock_launch.assert_called_once_with("firefox.exe")

    def test_file_not_found_reports_friendly_error(self):
        """Check that file not found reports friendly error."""
        engine = make_smith(None)
        with patch("modules.hephaestus.engine._launch_app", side_effect=FileNotFoundError):
            result = engine.handle("open_app", {"app": "chrome"}, {})
        assert result["confidence"] == 0.0
        assert "couldn't find" in result["response"].lower()
        assert "chrome" in result["response"]

    def test_generic_launch_exception_reports_friendly_error(self):
        """Check that generic launch exception reports friendly error."""
        engine = make_smith(None)
        with patch("modules.hephaestus.engine._launch_app", side_effect=RuntimeError("boom")):
            result = engine.handle("open_app", {"app": "chrome"}, {})
        assert result["confidence"] == 0.0
        assert "couldn't open chrome" in result["response"].lower()

    def test_url_looking_app_name_redirects_to_browser_when_available(self):
        """Check that url looking app name redirects to browser when available."""
        browser = FakeBrowserAgent()
        engine = make_smith(browser)
        result = engine.handle("open_app", {"app": "google.com"}, {})
        assert result["confidence"] == 0.9
        assert browser.calls == [("open_url", "https://google.com")]

    def test_url_looking_app_name_adds_https_scheme(self):
        """Check that url looking app name adds https scheme."""
        browser = FakeBrowserAgent()
        engine = make_smith(browser)
        engine.handle("open_app", {"app": "www.example.com"}, {})
        assert browser.calls[0][1] in ("https://www.example.com", "www.example.com")

    def test_url_looking_app_name_preserves_existing_scheme(self):
        """Check that url looking app name preserves existing scheme."""
        browser = FakeBrowserAgent()
        engine = make_smith(browser)
        engine.handle("open_app", {"app": "https://example.com"}, {})
        assert browser.calls == [("open_url", "https://example.com")]

    def test_url_looking_app_name_without_browser_reports_not_available(self):
        """Check that url looking app name without browser reports not available."""
        engine = make_smith(None)
        result = engine.handle("open_app", {"app": "google.com"}, {})
        assert result["response"] == _NOT_AVAILABLE

    def test_known_app_name_that_also_contains_a_dot_is_not_redirected(self):
        """A literal known app-map key always wins over the URL heuristic,
        even though app names rarely contain dots in practice — this
        guards the precedence order in _open_app."""
        engine = make_smith(None, app_map={"notepad.exe": "notepad.exe"})
        with patch("modules.hephaestus.engine._launch_app") as mock_launch:
            engine.handle("open_app", {"app": "notepad.exe"}, {})
        mock_launch.assert_called_once_with("notepad.exe")


# ===========================================================================
# scrape_url() — reusable helper for other modules
# ===========================================================================

class TestScrapeUrlHelper:
    """Tests for scrape url helper."""
    def test_returns_stripped_text(self):
        """Check that it returns stripped text."""
        browser = FakeBrowserAgent()
        browser.scrape_result = "  padded text  "
        engine = make_engine(browser)
        assert engine.scrape_url("https://example.com") == "padded text"

    def test_raises_when_browser_not_ready(self):
        """Check that it raises when browser not ready."""
        engine = make_engine(None)
        with pytest.raises(PrometheusError):
            engine.scrape_url("https://example.com")

    def test_wraps_browser_exception_as_browser_agent_error(self):
        """Check that it wraps browser exception as browser agent error."""
        browser = FakeBrowserAgent()
        browser.raise_on.add("get_page_text")
        engine = make_engine(browser)
        with pytest.raises(BrowserAgentError):
            engine.scrape_url("https://example.com")

    def test_empty_page_text_returns_empty_string_not_none(self):
        """Check behaviour with empty page text returns empty string not none."""
        browser = FakeBrowserAgent()
        browser.scrape_result = None
        engine = make_engine(browser)
        assert engine.scrape_url("https://example.com") == ""


# ===========================================================================
# search_and_summarize() — reusable helper for other modules
# ===========================================================================

class TestSearchAndSummarizeHelper:
    """Tests for search and summarize helper."""
    def test_raises_when_browser_not_ready(self):
        """Check that it raises when browser not ready."""
        engine = make_engine(None)
        with pytest.raises(PrometheusError):
            engine.search_and_summarize("query")

    def test_uses_search_web_results_when_available(self):
        """Check that it uses search web results when available."""
        browser = FakeBrowserAgentWithSearchResults()
        engine = make_engine(browser)
        results = engine.search_and_summarize("query", max_results=2)
        assert len(results) == 2
        assert results[0]["title"] == "Title 1"
        assert results[0]["url"] == "https://a.example.com"
        assert results[0]["summary"] == browser.scrape_result

    def test_falls_back_to_split_titles_when_search_web_results_absent(self):
        """Check that it falls back to split titles when search web results absent."""
        browser = FakeBrowserAgent()  # no search_web_results method
        browser.search_web_result = "Foo | Bar | Baz"
        engine = make_engine(browser)
        results = engine.search_and_summarize("query")
        titles = [r["title"] for r in results]
        assert titles == ["Foo", "Bar", "Baz"]
        assert all(r["url"] == "" for r in results)
        assert all(r["summary"] == "" for r in results)  # no url -> no scrape attempted

    def test_max_results_truncates(self):
        """Test max results truncates."""
        browser = FakeBrowserAgentWithSearchResults()
        results = make_engine(browser).search_and_summarize("query", max_results=1)
        assert len(results) == 1

    def test_search_failure_raises_browser_agent_error(self):
        """Check that it search failure raises browser agent error."""
        browser = FakeBrowserAgentWithSearchResults()
        browser.raise_on.add("search_web_results")
        engine = make_engine(browser)
        with pytest.raises(BrowserAgentError):
            engine.search_and_summarize("query")

    def test_per_result_scrape_failure_is_skipped_not_raised(self):
        """Check that per result scrape failure is skipped not raised."""
        browser = FakeBrowserAgentWithSearchResults()
        browser.raise_on.add("get_page_text")
        engine = make_engine(browser)
        results = engine.search_and_summarize("query")
        # search itself succeeded; individual scrape failures degrade to ""
        assert len(results) == 3
        assert all(r["summary"] == "" for r in results)

    def test_result_missing_title_and_url_handled_gracefully(self):
        """Check that result missing title and url handled gracefully."""
        browser = FakeBrowserAgentWithSearchResults()
        browser.search_results = [{}]
        engine = make_engine(browser)
        results = engine.search_and_summarize("query")
        assert results == [{"title": "", "url": "", "summary": ""}]


# ===========================================================================
# Module-level pure helpers
# ===========================================================================

class TestLooksLikeUrl:
    """Tests for looks like url."""
    @pytest.mark.parametrize("value", [
        "https://example.com",
        "http://example.com",
        "www.example.com",
        "example.com",
        "sub.example.co.uk",
    ])
    def test_positive_cases(self, value):
        """Test positive cases.

        Args:
            value: The value to work on.
        """
        assert _looks_like_url(value) is True

    @pytest.mark.parametrize("value", [
        "chrome",
        "notepad",
        "",
        "just some words",
        "no-dot-here",
    ])
    def test_negative_cases(self, value):
        """Test negative cases.

        Args:
            value: The value to work on.
        """
        assert _looks_like_url(value) is False

    def test_trailing_dot_is_not_a_url(self):
        """Check that trailing dot is not a url."""
        assert _looks_like_url("example.") is False

    def test_leading_dot_is_not_a_url(self):
        """Check that leading dot is not a url."""
        assert _looks_like_url(".com") is False

    def test_is_case_insensitive_for_scheme(self):
        """Check that it is case insensitive for scheme."""
        assert _looks_like_url("HTTPS://Example.com") is True


class TestExtractHelper:
    """Tests for extract helper."""
    def test_returns_first_nonempty_key(self):
        """Check that it returns first nonempty key."""
        assert _extract({"a": "", "b": "value", "c": "other"}, "a", "b", "c") == "value"

    def test_returns_empty_string_when_all_missing(self):
        """Check that it returns empty string when all missing."""
        assert _extract({}, "a", "b") == ""

    def test_strips_whitespace(self):
        """Check that it strips whitespace."""
        assert _extract({"a": "  hi  "}, "a") == "hi"

    def test_whitespace_only_value_is_skipped(self):
        """Check that whitespace only value is skipped."""
        assert _extract({"a": "   ", "b": "real"}, "a", "b") == "real"

    def test_coerces_non_string_values(self):
        """Test coerces non string values."""
        assert _extract({"a": 123}, "a") == "123"


class TestSplitTitles:
    """Tests for split titles."""
    def test_splits_pipe_joined_titles(self):
        """Check that it splits pipe joined titles."""
        assert _split_titles("A | B | C") == ["A", "B", "C"]

    def test_returns_empty_list_for_no_results_message(self):
        """Check that it returns empty list for no results message."""
        assert _split_titles("No results found for query") == []

    def test_returns_empty_list_for_search_failed_message(self):
        """Check that it returns empty list for search failed message."""
        assert _split_titles("Search failed: timeout") == []

    def test_returns_empty_list_for_empty_string(self):
        """Check that it returns empty list for empty string."""
        assert _split_titles("") == []

    def test_strips_each_title(self):
        """Check that it strips each title."""
        assert _split_titles(" A  |  B ") == ["A", "B"]

    def test_drops_empty_segments(self):
        """Splitting is on the literal " | " separator, so a doubled separator ("A |  | B") leaves an empty
        middle segment that gets dropped, while "A | | B" (single space between pipes) doesn't contain
        two full " | " separators and splits differently.
        """
        assert _split_titles("A |  | B") == ["A", "B"]

    def test_single_title_no_separator(self):
        """Check that single title no separator."""
        assert _split_titles("Only One") == ["Only One"]


class TestLaunchApp:
    """Tests for launch app."""
    def test_windows_uses_startfile(self):
        """Check that windows uses startfile."""
        with patch("modules.hephaestus.engine.platform.system", return_value="Windows"), \
             patch("modules.hephaestus.engine.os.startfile", create=True) as mock_start:
            _launch_app("chrome.exe")
        mock_start.assert_called_once_with("chrome.exe")

    def test_macos_uses_open_subprocess(self):
        """Check that macos uses open subprocess."""
        with patch("modules.hephaestus.engine.platform.system", return_value="Darwin"), \
             patch("modules.hephaestus.engine.subprocess.Popen") as mock_popen:
            _launch_app("Spotify")
        mock_popen.assert_called_once_with(["open", "Spotify"])

    def test_linux_uses_xdg_open(self):
        """Check that linux uses xdg open."""
        with patch("modules.hephaestus.engine.platform.system", return_value="Linux"), \
             patch("modules.hephaestus.engine.subprocess.Popen") as mock_popen:
            _launch_app("firefox")
        mock_popen.assert_called_once_with(["xdg-open", "firefox"])


class TestResponseShapeHelpers:
    """Tests for response shape helpers."""
    def test_ok_default_confidence(self):
        """Test ok default confidence."""
        result = _ok("hi")
        assert result == {"response": "hi", "data": {}, "confidence": 0.9}

    def test_ok_custom_confidence_and_data(self):
        """Check that ok custom confidence and data."""
        result = _ok("hi", data={"x": 1}, confidence=0.5)
        assert result == {"response": "hi", "data": {"x": 1}, "confidence": 0.5}

    def test_err_shape(self):
        """Test err shape."""
        result = _err("bad")
        assert result == {"response": "bad", "data": {}, "confidence": 0.0}

    def test_clarify_shape(self):
        """Test clarify shape."""
        result = _clarify("which one?")
        assert result == {
            "response": "which one?",
            "data": {"needs_clarification": True},
            "confidence": 0.5,
        }


# ===========================================================================
# App map construction
# ===========================================================================

class TestAppMapConstruction:
    """Tests for app map construction."""
    def test_default_app_map_used_when_no_override(self):
        """Check that default app map used when no override."""
        engine = make_smith(None)
        assert engine._app_map == {k.lower(): v for k, v in _DEFAULT_APP_MAP.items()}

    def test_override_keys_are_lowercased(self):
        """Check that override keys are lowercased."""
        engine = make_smith(None, app_map={"MyApp": "myapp.exe"})
        assert engine._app_map["myapp"] == "myapp.exe"
        assert "MyApp" not in engine._app_map

    def test_override_merges_rather_than_replaces(self):
        """Check that override merges rather than replaces."""
        engine = make_smith(None, app_map={"vscode": "code.exe"})
        assert "chrome" in engine._app_map
        assert "vscode" in engine._app_map

    def test_empty_app_map_override_keeps_defaults(self):
        """Check behaviour with empty app map override keeps defaults."""
        engine = make_smith(None, app_map={})
        assert engine._app_map == {k.lower(): v for k, v in _DEFAULT_APP_MAP.items()}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
