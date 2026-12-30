"""Run with python -m tools.repair_vectorbt from the project root."""
import vectorbt  # preload the real dependency before the Telegram fixture
import pytest
print("vectorbt", vectorbt.__version__)
raise SystemExit(pytest.main(["-q", "tests/test_pluto.py::TestStrategyBacktesterRealRun"]))
