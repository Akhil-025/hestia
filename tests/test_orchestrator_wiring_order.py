# tests/test_orchestrator_wiring_order.py
"""
main.HestiaBuilder.build_orchestrator registers modules in priority order, and the order matters (the first module whose
`can_handle` says yes wins). It is a long function that will eventually be split up; this pins the order for every
combination of optional modules, so that split can be done without changing who handles what.

Like test_chronos_main_wiring.py, every engine except Chronos is a BaseModule-shaped mock, so this needs no Ollama or hardware.
"""
from __future__ import annotations

import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import main  # noqa: E402
from test_chronos_main_wiring import _OTHER_ENGINES, _module_mock  # noqa: E402


def _order(optional: dict):
    """Order.

    Args:
        optional (dict): The optional.

    Returns:
        The result of order.
    """
    def factory(cls_name):
        """Stand-in for ``factory`` used by ``_order``.

        Args:
            cls_name: The cls name.

        Returns:
            The factory.
        """
        return lambda *a, **k: _module_mock(cls_name.replace("Engine", "").lower())

    patches = [patch.object(main, n, side_effect=factory(n)) for n in _OTHER_ENGINES]
    for p in patches:
        p.start()
    try:
        opts = {"athena": None, "iris": None, "google_agent": None, "browser_agent": None, **optional}
        result = main.HestiaBuilder({"chronos": {}}).build_orchestrator(_module_mock("mnemosyne"), opts)
    finally:
        for p in patches:
            p.stop()
    return list(result[0]._modules)


MANDATORY = ["core", "mnemosyne", "chronos", "artemis", "prometheus", "hephaestus", "apollo", "ares", "orpheus", "metis", "dionysus", "pluto", "oracle", "tethys", "charon", "aeolus", "soteria", "demeter"]


def test_mandatory_modules_register_in_priority_order():
    """Check that mandatory modules register in priority order."""
    assert _order({}) == MANDATORY


def test_core_is_always_first_so_chat_fallback_exists():
    """Check that core is always first so chat fallback exists."""
    assert _order({})[0] == "core"
    assert _order({"google_agent": MagicMock()})[0] == "core"


@pytest.mark.parametrize("optional", [
    {"google_agent": MagicMock()},
    {"athena": _module_mock("athena")},
    {"iris": _module_mock("iris")},
    {"athena": _module_mock("athena"), "iris": _module_mock("iris"), "google_agent": MagicMock()},
])
def test_optional_modules_never_reorder_the_mandatory_ones(optional):
    """Check that optional modules never reorder the mandatory ones.

    Args:
        optional: The optional.
    """
    order = _order(optional)
    assert [m for m in order if m in MANDATORY] == MANDATORY
    assert len(order) == len(set(order))


def test_each_optional_module_appears_when_supplied_and_only_then():
    """Check that each optional module appears when supplied and only then."""
    assert "hermes" not in _order({}) and "hermes" in _order({"google_agent": MagicMock()})
    assert "athena" not in _order({}) and "athena" in _order({"athena": _module_mock("athena")})
    assert "iris" not in _order({}) and "iris" in _order({"iris": _module_mock("iris")})


def test_the_full_order_is_exactly_this():
    """Check that the full order is exactly this."""
    full = _order({"athena": _module_mock("athena"), "iris": _module_mock("iris"), "google_agent": MagicMock()})
    assert full == ["core", "mnemosyne", "athena", "iris", "chronos", "artemis", "hermes", "prometheus", "hephaestus", "apollo",
                    "ares", "orpheus", "metis", "dionysus", "pluto", "oracle", "tethys", "charon", "aeolus", "soteria", "demeter"]
