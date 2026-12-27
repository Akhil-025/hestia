"""Hephaestus's newer abilities, each against a figure from a textbook or from theory."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core import skills
from modules.hephaestus import bench_skills, dynamics_skills, method_skills


@pytest.fixture(autouse=True)
def _folder(tmp_path, monkeypatch):
    """Work in a new folder.

    Args:
        tmp_path: A folder.
        monkeypatch: Pytest's helper.
    """
    monkeypatch.chdir(tmp_path)


def ask(text, engine=None, **more):
    """Ask as Hestia does.

    Args:
        text: The request.
        engine: A stand-in. Optional.
        **more: More entities.

    Returns:
        The reply.
    """
    intent = skills.classify(text)
    assert intent and intent.startswith("hephaestus_"), (text, intent)
    return skills.load("hephaestus").handle(engine or SimpleNamespace(), intent, {"raw_query": text, **more})


@pytest.mark.parametrize("text, key, value, off", [
    ("step response of 10/(s^2+2s+10)", "overshoot", 100 * math.exp(-math.pi / 3), 0.3), ("rankine cycle 80 bar 500 C condenser 0.1 bar", "efficiency", 0.394, 0.002),
    ("otto cycle compression ratio 10", "efficiency", 1 - 10 ** -0.4, 1e-6), ("heat exchanger hot water 80 to 50 C 1 kg/s cold water 20 C 1.5 kg/s U 800", "area_counter", 4.52, 0.03),
    ("size a drone 5 kg with 4 props 15 inch and a 444 Wh battery", "hover_w", (5 * 9.80665) ** 1.5 / math.sqrt(2 * 1.225 * math.pi * 0.381 ** 2) / 0.65 / 0.8, 0.5), ("battery pack for 48 V 20 Ah 40 A with 3.6 V 3.5 Ah 10 A cells", "cells", 78, 0),
    ("simulate mass-spring-damper m=2 k=200 c=5", "period_x", 2 * math.pi / math.sqrt(100 - 1.25 ** 2), 2e-3), ("planetary gearbox for ratio 5", "ratio", 5, 1e-9), ("slider crank crank 40 rod 140", "stroke", 80, 1e-3),
])
def test_figures(text, key, value, off):
    """The result agrees with what is known.

    Args:
        text: The request.
        key: Which figure.
        value: What it must be.
        off: How far it may be off.
    """
    out = ask(text)
    assert out["data"]["status"] == "ok", out["response"]
    assert abs(out["data"][key] - value) <= off, out["data"][key]


def test_moist_air():
    """30 °C and 60%: 16 g of water, dew point 21.4 °C."""
    d = ask("moist air 30 C 60%")["data"]["from"]
    assert abs(d["w"] - 16.1) < 0.1 and abs(d["dew"] - 21.4) < 0.1


@pytest.mark.parametrize("plant, kind", [("1/(s^2+3s+2)", "pid"), ("2/(10s+1) with 2 s delay", "pi"), ("1/s^2", "pid"), ("1/(s-1)", "pid"), ("-2/(s+1)", "pi")])
def test_tuned_loops_hold(plant, kind):
    """The closed loop is stable, ends on target and isn't nervous.

    Args:
        plant: The transfer function.
        kind: The controller.
    """
    d = ask(f"tune a {kind} for {plant}")["data"]
    assert d["status"] == "ok" and d["phase_margin"] > 35 and d["overshoot"] < 35


def test_vibration_finds_imbalance_and_the_bearing(tmp_path):
    """One tone at the speed is imbalance; a row at the outer ring's frequency is the bearing.

    Args:
        tmp_path: A folder.
    """
    t = np.arange(0, 2, 1 / 5000)
    noise = np.random.default_rng(0).normal(size=len(t)) * 0.2
    f = dynamics_skills.bearing_tones(9, 7.94, 39.04, 0, 1500)
    assert abs(f["outer ring"] / 25 - 3.585) < 0.001 and abs(f["inner ring"] / 25 - 5.415) < 0.001 and abs(f["ball"] / 25 - 4.714) < 0.001
    for name, y in {"a.csv": 3 * np.sin(2 * np.pi * 25 * t), "b.csv": sum(2 / k * np.sin(2 * np.pi * f["outer ring"] * k * t) for k in (1, 2, 3))}.items():
        np.savetxt(tmp_path / name, np.c_[t, y + noise], delimiter=",", header="time,acc", comments="")
    a, b = ask("analyse the vibration in a.csv at 1500 rpm"), ask("analyse the vibration in b.csv, bearing 6205 at 1500 rpm")
    assert "imbalance" in a["response"] and abs(a["data"]["velocity_rms"] - 3 / math.sqrt(2) / (2 * math.pi * 25) * 1000) < 0.4
    assert "outer ring" in b["response"] and not any("imbalance" in x for x in b["data"]["found"])


def test_circuits():
    """A divider, an RC at its corner frequency, a bridge that balances, and one that can't be solved."""
    d = ask("solve the circuit: V1 a 0 12; R1 a b 1k; R2 b 0 2k")["data"]
    assert abs(d["nodes"]["b"][0] - 8) < 1e-9 and abs(d["resistor_power"] - 0.048) < 1e-9
    z = complex(*ask("solve the circuit: V1 a 0 10; R1 a b 1k; C1 b 0 1u at 159.1549 Hz")["data"]["nodes"]["b"])
    assert abs(abs(z) - 10 / math.sqrt(2)) < 1e-3
    b = ask("solve the circuit: V1 a 0 5; R1 a b 1k; R2 a c 2k; R3 b 0 3k; R4 c 0 6k; R5 b c 470")["data"]["currents"]["R5"]
    assert abs(b[0]) < 1e-12
    assert "no single answer" in ask("solve the circuit: V1 a 0 10; V2 a 0 5")["response"]


def test_resistors_and_gears():
    """Bands both ways, and tooth numbers that really multiply out."""
    assert ask("yellow violet red gold resistor")["data"]["ohm"] == 4700
    for v in ("4.7k", "10", "1M", "220", "0.47", "91k"):
        bands = ask(f"colour code of {v}")["data"]["bands"]
        assert abs(ask(" ".join(bands))["data"]["ohm"] / bench_skills.si(v) - 1) < 1e-9, (v, bands)
    for r in (1, 2.5, 12.5, 100, 777):
        out = ask(f"gear train for ratio {r}")["data"]
        assert abs(out["ratios"][0] / r - 1) < 1e-3 and all(p >= 17 for s in out["sets"] for p, _ in s)


def test_four_bar():
    """A crank-rocker by Grashof; lengths that don't close are refused."""
    d = ask("four bar ground 100 crank 30 coupler 90 rocker 70")
    assert "crank-rocker" in d["response"] and Path(d["data"]["file"]).stat().st_size > 5000
    assert "never close" in ask("four bar ground 300 crank 30 coupler 90 rocker 70")["response"]


def test_robot_arm_reaches_the_point():
    """Both solutions lead back to the point."""
    for s, e in ask("robot arm 300 and 250 mm to reach 400, 100 with 1 kg")["data"]["solutions"]:
        s, e = math.radians(s), math.radians(e)
        assert abs(300 * math.cos(s) + 250 * math.cos(s + e) - 400) < 1e-6 and abs(300 * math.sin(s) + 250 * math.sin(s + e) - 100) < 1e-6
    assert "reaches from" in ask("robot arm 300 and 250 mm to reach 900, 100")["response"]


def test_orthogonal_arrays():
    """In any two columns every pair of levels comes equally often."""
    for p, k, runs, cols in ((2, 2, 4, 3), (2, 3, 8, 7), (3, 2, 9, 4), (3, 3, 27, 13), (5, 2, 25, 6)):
        a = method_skills.orthogonal(p, k)
        assert a.shape == (runs, cols)
        for i in range(cols):
            for j in range(i):
                assert set(np.bincount(a[:, i] * p + a[:, j], minlength=p * p)) == {runs // p ** 2}


def test_experiments_from_plan_to_result():
    """The plan is filled in, and the factor that was made to matter is found."""
    import openpyxl
    out = ask("make a taguchi plan for speed 100 200 300; feed 0.1 0.2 0.3; depth 1 2 3")
    assert out["data"]["runs"] == 9
    f = out["data"]["file"]
    assert "9 of the 9 runs have no result" in ask(f'evaluate the experiments in "{f}", smaller is better')["response"]
    wb = openpyxl.load_workbook(f)
    for r in wb.active.iter_rows(min_row=2):
        r[-1].value = 3 + 20 * r[3].value - r[2].value / 100
    wb.save(f)
    d = ask(f'evaluate the experiments in "{f}", smaller is better')["data"]
    assert max(d["weights"], key=d["weights"].get) == "feed" and d["best"]["feed"] == 0.1 and d["best"]["speed"] == 300
    assert ask("make a full factorial plan for temperature 60 80; pressure 1 2 3")["data"]["runs"] == 6


def test_weibull():
    """The fit finds the shape the lives were drawn with; parts still running make them longer."""
    x = np.sort(np.random.default_rng(3).weibull(2.5, 400) * 1000)
    d = ask("weibull of " + ", ".join(f"{v:.1f}" for v in x) + " hours")["data"]
    assert abs(d["shape"] - 2.5) < 0.25 and abs(d["scale"] - 1000) < 50
    assert ask("weibull of 120, 190, 230, 310, 400+ hours")["data"]["scale"] > ask("weibull of 120, 190, 230, 310 hours")["data"]["scale"]


def test_fmea_calculates_itself():
    """The risk number is a formula, and unknown things are refused."""
    import openpyxl
    out = ask("make an fmea for a drone with fuel cell stack, battery, motor and propellers")
    ws = openpyxl.load_workbook(out["data"]["file"]).active
    assert ws["I2"].value == "=F2*G2*H2" and out["data"]["parts"] == ["fuel cell stack", "propeller", "battery", "motor"]
    assert "Name the parts" in ask("make an fmea for a poem")["response"]


def test_drawing_hides_what_is_behind():
    """The bore of a tube shows dashed from the side and plain from above."""
    from modules.hephaestus.mech import geometry as geo
    t = np.asarray(geo.tube(24, 12, 30), float)
    _, seen = bench_skills.edges(t, np.array([0, -1.0, 0]))
    _, above = bench_skills.edges(t, np.array([0, 0, 1.0]))
    assert (~seen).sum() > 20 and seen.sum() > 20 and above.sum() > above.size * 0.45
    geo.save_stl(t, "tube.stl")
    out = ask("make a drawing of tube.stl")
    assert out["data"]["size"] == pytest.approx([24, 24, 30], abs=0.1) and Path(out["data"]["file"]).with_suffix(".svg").exists()


def test_printer(monkeypatch):
    """How far a Klipper printer is; cancelling asks first.

    Args:
        monkeypatch: Pytest's helper.
    """
    import requests
    sent = []
    state = {"result": {"status": {"print_stats": {"state": "printing", "filename": "bracket.gcode", "print_duration": 1800}, "display_status": {"progress": 0.5}, "extruder": {"temperature": 210.0}, "heater_bed": {"temperature": 60.0}}}}
    monkeypatch.setattr(requests, "get", lambda url, **k: SimpleNamespace(json=lambda: state, status_code=200))
    monkeypatch.setattr(requests, "post", lambda url, **k: sent.append(url) or SimpleNamespace(status_code=200))
    e = SimpleNamespace(_engineering_cfg={"printer": {"url": "http://192.168.1.50:7125/"}})
    assert "bracket.gcode: 50%" in ask("how is my print doing", e)["response"] and "30 minutes left" in ask("how is my print doing", e)["response"]
    q = ask("cancel the print", e)
    assert q["needs_confirmation"] and not sent
    skills.load("hephaestus").handle(e, q["confirm_intent"], {"raw_query": "cancel the print", **q["confirm_entities"]})
    assert sent == ["http://192.168.1.50:7125/printer/print/cancel"]
    assert "No printer is set up" in ask("how is my print doing")["response"]


def test_serial(monkeypatch):
    """What a board says becomes a table; sending asks first.

    Args:
        monkeypatch: Pytest's helper.
    """
    serial = pytest.importorskip("serial")

    class Port:
        """A board that counts."""

        def __init__(self, *a, **k):
            """Open it.

            Args:
                *a: Ignored.
                **k: Ignored.
            """
            self.n = 0

        def __enter__(self):
            """Itself.

            Returns:
                It.
            """
            return self

        def __exit__(self, *a):
            """Close.

            Args:
                *a: Ignored.
            """

        def readline(self):
            """The next line.

            Returns:
                Bytes.
            """
            self.n += 1
            return f"temp: {20 + self.n % 3} rpm: {self.n}\n".encode() if self.n < 200_050 else b""
    monkeypatch.setattr(serial, "Serial", Port)
    monkeypatch.setattr("time.monotonic", iter(np.arange(0, 1e6, 0.01)).__next__)
    out = ask("read the arduino COM3 at 9600 for 5 seconds")
    assert "temp: from 20 to 22" in out["response"] and Path(out["data"]["file"]).read_text(encoding="utf-8").startswith("time,temp,rpm\n")
    assert ask("send LED ON to the arduino COM3")["needs_confirmation"]
