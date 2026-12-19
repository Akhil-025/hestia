"""Chronos: the Open-Meteo fetch (both response formats) and reminders when the memory module isn't running.
Both paths were untested (engine.py was 64% covered)."""
import os
import sys
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from modules.chronos import engine as ce  # noqa: E402
from modules.chronos.engine import ChronosEngine  # noqa: E402


def _resp(payload, status=200):
    """Return the resp.

    Args:
        payload: Request or event payload.
        status (int): Status value. Defaults to ``200``.

    Returns:
        The resp.
    """
    r = MagicMock()
    r.json.return_value = payload
    r.raise_for_status.side_effect = None if status < 400 else requests.HTTPError(f"{status}")
    return r


class TestFetchWeather:
    """Tests for fetch weather."""
    def test_legacy_block(self):
        """Check that legacy block."""
        with patch.object(ce.requests, "get", return_value=_resp(
                {"current_weather": {"temperature": 31.2, "windspeed": 9.0, "weathercode": 2}})) as get:
            w = ce._fetch_weather(19.07, 72.88)
        assert w["temperature"] == 31.2 and w["weathercode"] == 2
        params = get.call_args.kwargs["params"]
        assert params["current_weather"] == "true" and "temperature_2m" in params["current"]

    def test_new_current_block_is_mapped_to_the_legacy_shape(self):
        """Check that new current block is mapped to the legacy shape."""
        with patch.object(ce.requests, "get", return_value=_resp(
                {"current": {"temperature_2m": 24.5, "wind_speed_10m": 12.0, "weather_code": 61, "time": "t"}})):
            w = ce._fetch_weather(0, 0)
        assert w == {"temperature": 24.5, "windspeed": 12.0, "weathercode": 61, "time": "t"}

    @pytest.mark.parametrize("payload,status", [({}, 200), ({"current_weather": "x"}, 200), ([1, 2], 200),
                                                ({"current_weather": {"temperature": 1}}, 500)])
    def test_bad_responses_raise_weather_fetch_error(self, payload, status):
        """Check behaviour with bad responses raise weather fetch error.

        Args:
            payload: Request or event payload.
            status: Status value.
        """
        with patch.object(ce.requests, "get", return_value=_resp(payload, status)):
            with pytest.raises(ce.WeatherFetchError):
                ce._fetch_weather(0, 0)

    def test_network_and_json_errors(self):
        """Test network and json errors."""
        with patch.object(ce.requests, "get", side_effect=requests.ConnectionError("down")):
            with pytest.raises(ce.WeatherFetchError):
                ce._fetch_weather(0, 0)
        bad = MagicMock()
        bad.json.side_effect = ValueError("not json")
        with patch.object(ce.requests, "get", return_value=bad):
            with pytest.raises(ce.WeatherFetchError):
                ce._fetch_weather(0, 0)


class TestGetWeather:
    """Tests for get weather."""
    def _engine(self):
        """Return the engine.

        Returns:
            The engine.
        """
        mem = MagicMock()
        mem.get_device_location.return_value = None
        mem.get_preference.return_value = None
        mem.db = None
        return ChronosEngine(local_tz="Asia/Kolkata", proactive_weather=False)

    def test_known_city_reply(self):
        """Check that known city reply."""
        eng = self._engine()
        city = next(iter(eng._coords))
        with patch.object(ce, "_fetch_weather", return_value={"temperature": 30, "windspeed": 5, "weathercode": 0}):
            r = eng._get_weather({"location": city}, {})
        assert f"Currently in {city}" in r["response"] and "30°C" in r["response"]

    def test_unknown_place_says_so_and_uses_the_default(self):
        """Check behaviour with unknown place says so and uses the default."""
        eng = self._engine()
        with patch.object(ce, "_fetch_weather", return_value={"temperature": 20, "windspeed": 3}):
            r = eng._get_weather({"location": "Atlantis"}, {})
        assert "I don't have coordinates for 'Atlantis'" in r["response"] and r["confidence"] == 0.5

    def test_fetch_failure_is_a_clear_error(self):
        """Check that fetch failure is a clear error."""
        eng = self._engine()
        with patch.object(ce, "_fetch_weather", side_effect=ce.WeatherFetchError("x")):
            r = eng._get_weather({}, {})
        assert r["response"] == "I couldn't fetch the weather right now."


class TestBasicReminders:
    """With no memory module, Chronos still sets one-shot reminders (it just can't store repeating ones)."""

    def _engine(self):
        """Return the engine.

        Returns:
            The engine.
        """
        now = datetime(2026, 9, 29, 6, 0, tzinfo=ZoneInfo("Asia/Kolkata")).astimezone(timezone.utc)
        eng = ChronosEngine(memory=None, local_tz="Asia/Kolkata", clock=lambda: now, proactive_weather=False)
        assert eng._svc is None
        return eng

    def test_one_shot(self):
        """Test one shot."""
        r = self._engine()._set_reminder({"raw_query": "remind me to call John at 3 PM tomorrow"})
        assert r["response"].startswith("Reminder set:") and "call John" in r["response"]
        due = datetime.fromisoformat(r["data"]["due"])
        assert (due.month, due.day, due.hour) == (9, 30, 15)

    def test_repeating_needs_memory(self):
        """Check that repeating needs memory."""
        r = self._engine()._set_reminder({"raw_query": "remind me to water the plants every day at 8 am"})
        assert "repeating reminders" in r["response"]

    def test_unparseable_time_asks_again(self):
        """Check that unparseable time asks again."""
        r = self._engine()._set_reminder({"raw_query": "remind me to do the thing at sometime"})
        assert "couldn't understand the reminder time" in r["response"]
