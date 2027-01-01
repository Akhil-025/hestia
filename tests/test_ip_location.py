"""The startup location lookup by internet address can be switched off."""
import inspect

import pytest
import yaml

import main


@pytest.mark.parametrize("config, wanted", [
    ({}, True),
    ({"mnemosyne": None}, True),
    ({"mnemosyne": {"ip_location": True}}, True),
    ({"mnemosyne": {"ip_location": False}}, False),
])
def test_the_setting(config, wanted):
    assert main._ip_location_wanted(config) is wanted


def test_startup_asks_before_looking_up():
    source = inspect.getsource(main)
    assert source.index("if _ip_location_wanted(self.config):") < source.index("target=self.mnemosyne.ensure_device_location_via_ip")


def test_the_example_config_shows_it():
    with open("config/laptop_config.example.yaml", encoding="utf-8") as fh:
        assert yaml.safe_load(fh)["mnemosyne"]["ip_location"] is True
