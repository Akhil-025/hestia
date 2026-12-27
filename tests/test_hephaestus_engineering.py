"""Hephaestus' engineering workshop, checked against textbook and hand-calculated answers."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from modules.hephaestus.mech import cfd, fem, geometry as geo, materials as mats, printing as pr, solve, toolchain as tc
from modules.hephaestus.mech.route import classify
from modules.hephaestus.mech.units import convert, find_quantities, fmt
from modules.hephaestus.mech.workshop import Workshop


def num(text, key):
    """Return the num.

    Args:
        text: The text to work on.
        key: Lookup key.

    Returns:
        The num.
    """
    o = solve(text)
    assert o is not None and not o.clarify, (text, o and o.text)
    return o.data[key]


# --- units & materials -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("q,expect", [
    ("50 psi to MPa", "0.34474 MPa"), ("convert 3/8 in to mm", "9.525 mm"), ("150 ft-lb to N·m", "203.37 N·m"),
    ("100 F to C", "37.778 °C"), ("convert 212 degrees F to degrees C", "100 °C"), ("20 L/min to gpm", "5.2834 gpm"),
    ("7.85 g/cm3 in kg/m3", "7,850 kg/m3"), ("convert 10 kg to N", "98.066 N"),
])
def test_unit_conversions(q, expect):
    """Test unit conversions.

    Args:
        q: The search query.
        expect: The expect.
    """
    assert expect in convert(q)


def test_conversion_refuses_mismatched_dimensions():
    """Check that conversion refuses mismatched dimensions."""
    with pytest.raises(ValueError):
        convert("convert 5 kN to mm")
    assert convert("I ran 5 km in 30 minutes") is None


def test_quantities_parse_with_positions_and_symbols():
    """Check that quantities parse with positions and symbols."""
    qs = find_quantities("Ø20 mm shaft, 5 kN, 200 GPa, 1,500 rpm")
    assert [q.dim for q in qs] == ["L", "F", "P", "rpm"]
    assert qs[0].value == pytest.approx(0.02) and qs[3].value == pytest.approx(1500 * 2 * math.pi / 60)
    assert fmt(120e6, "P") == "120 MPa" and fmt(0.01524, "L") == "15.24 mm" and "psi" in fmt(1e6, "P", imperial=True)


def test_material_lookup_prefers_the_specific_grade():
    """Check that material lookup prefers the specific grade."""
    assert mats.find("4140 steel").key == "4140"
    assert mats.find("7075 aluminium").key == "7075-t6"
    assert mats.find("plain steel").key == "s235"
    assert mats.find("time step 50 ms") is None


def test_material_selection():
    """Test material selection."""
    picks, label = mats.select("lightest metal with yield over 400 MPa")
    assert picks[0].key == "7075-t6" and label == "lowest density"
    assert all(m.yield_ and m.yield_ >= 400e6 and m.category == "metal" for m in picks)


# --- strength & machine elements -------------------------------------------------------------------------------------

E, I_rect = 210e9, 0.05 * 0.1 ** 3 / 12


def test_cantilever_matches_PL3_over_3EI():
    """Check that cantilever matches PL3 over 3 EI."""
    o = solve("cantilever 2 m long, 5 kN at the tip, 50x100 mm, E 210 GPa")
    assert o.data["deflection_m"] == pytest.approx(5000 * 8 / (3 * E * I_rect))
    assert o.data["stress_Pa"] == pytest.approx(120e6)


def test_simply_supported_udl_and_offset_point_load():
    """Check that simply supported udl and offset point load."""
    I = 0.1 * 0.2 ** 3 / 12
    d = num("simply supported beam span 5 m, 5 kN/m udl, 100x200 mm, E 210 GPa", "deflection_m")
    assert d == pytest.approx(5 * 5000 * 5 ** 4 / (384 * 210e9 * I))
    M = num("simply supported beam 4 m span, 10 kN point load 1 m from the left support, 100x200 mm steel", "moment_Nm")
    assert M == pytest.approx(10000 * 1 * 3 / 4)


def test_fixed_fixed_beam():
    """Test fixed fixed beam."""
    I = 0.05 * 0.1 ** 3 / 12
    o = solve("beam fixed at both ends, 3 m span, 12 kN point load, 50x100 mm, E 200 GPa")
    assert o.data["moment_Nm"] == pytest.approx(12000 * 3 / 8)
    assert o.data["deflection_m"] == pytest.approx(12000 * 27 / (192 * 200e9 * I))


def test_shaft_torque_from_power_and_stress():
    """Check that shaft torque from power and stress."""
    o = solve("shaft transmitting 5 kW at 1450 rpm, 25 mm diameter, 1045 steel")
    T = 5000 / (1450 * 2 * math.pi / 60)
    assert o.data["torque_Nm"] == pytest.approx(T)
    assert o.data["shear_Pa"] == pytest.approx(16 * T / (math.pi * 0.025 ** 3))


def test_shaft_minimum_diameter():
    """Test shaft minimum diameter."""
    d = num("shaft 5 kW at 1450 rpm, 1045 steel, minimum diameter", "min_diameter_m")
    T = 5000 / (1450 * 2 * math.pi / 60)
    assert d == pytest.approx((32 * 2 / (math.pi * 530e6) * math.sqrt(0.75 * T ** 2)) ** (1 / 3))


def test_euler_buckling():
    """Test euler buckling."""
    I = math.pi * (0.06 ** 4 - 0.054 ** 4) / 64
    o = solve("steel column 3 m long, pinned both ends, Ø60x3 mm tube, 50 kN load")
    assert o.data["euler_N"] == pytest.approx(math.pi ** 2 * 210e9 * I / 9)
    assert o.data["safety_factor"] == pytest.approx(o.data["euler_N"] / 50e3)
    assert num("flagpole column fixed-free 2 m, Ø40 mm round, steel", "K") == 2.0


def test_pressure_vessel_thin_and_thick():
    """Check that pressure vessel thin and thick."""
    o = solve("pressure vessel cylinder 200 mm ID, 3 mm wall, 20 bar, 304 stainless")
    assert o.data["hoop_Pa"] == pytest.approx(2e6 * 0.1 / 0.003)
    thick = solve("cylinder 40 mm ID, 10 mm wall, 300 bar, 4140 steel")
    ri, ro, p = 0.02, 0.03, 30e6
    assert thick.data["hoop_Pa"] == pytest.approx(p * (ro ** 2 + ri ** 2) / (ro ** 2 - ri ** 2))


def test_von_mises_plane_stress():
    """Test von mises plane stress."""
    o = solve("von Mises for σx 120 MPa, σy 40 MPa, τxy 30 MPa")
    assert o.data["von_mises_Pa"] == pytest.approx(math.sqrt(120 ** 2 - 120 * 40 + 40 ** 2 + 3 * 30 ** 2) * 1e6)


def test_fatigue_goodman():
    """Test fatigue goodman."""
    o = solve("fatigue: alternating 150 MPa, mean 80 MPa, endurance limit 300 MPa, ultimate 1020 MPa, yield 655 MPa")
    assert o.data["goodman"] == pytest.approx(1 / (150 / 300 + 80 / 1020))
    assert o.data["soderberg"] == pytest.approx(1 / (150 / 300 + 80 / 655))


def test_bolt_preload_and_torque():
    """Test bolt preload and torque."""
    o = solve("M10 class 10.9 bolt torque")
    At = math.pi / 4 * (10 - 0.9382 * 1.5) ** 2
    assert o.data["stress_area_mm2"] == pytest.approx(At)
    assert o.data["torque_Nm"] == pytest.approx(0.2 * 0.75 * 830 * At * 0.010)
    assert solve("M8 bolt tightened to 20 N·m").data["preload_N"] == pytest.approx(20 / (0.2 * 0.008))


def test_press_fit_same_material():
    """Test press fit same material."""
    o = solve("press fit 30 mm steel shaft in a steel hub 60 mm OD, 25 µm interference, 40 mm long")
    d, do, delta = 0.03, 0.06, 25e-6
    p = 210e9 * delta / (2 * d ** 3) * (do ** 2 - d ** 2) * d ** 2 / do ** 2
    assert o.data["pressure_Pa"] == pytest.approx(p, rel=1e-6)


def test_thermal_expansion():
    """Test thermal expansion."""
    o = solve("6061 aluminium bar 500 mm long heated from 20 °C to 120 °C")
    assert o.data["expansion_m"] == pytest.approx(23.6e-6 * 0.5 * 100)


def test_spring_rate():
    """Test spring rate."""
    k = num("spring wire 2 mm, OD 20 mm, 8 active coils, 50 N load", "rate_N_per_m")
    assert k == pytest.approx(79.3e9 * 0.002 ** 4 / (8 * 0.018 ** 3 * 8))


def test_gear_geometry():
    """Test gear geometry."""
    o = solve("spur gears module 2, 20 and 60 teeth")
    assert o.data["centre_distance_mm"] == pytest.approx(80) and o.data["ratio"] == pytest.approx(3)
    assert 1.6 < o.data["contact_ratio"] < 1.75


def test_bearing_life():
    """Test bearing life."""
    o = solve("ball bearing C 14 kN, load 2 kN at 1500 rpm")
    assert o.data["L10_mrev"] == pytest.approx(7 ** 3)
    assert o.data["L10_hours"] == pytest.approx(343e6 / (1500 * 60))


def test_missing_input_asks_with_example():
    """Check behaviour with missing input asks with example."""
    o = solve("cantilever beam 2 m long, steel")
    assert o.clarify and "load" in o.text


def test_follow_up_completes_a_pending_calculation():
    """Check that follow up completes a pending calculation."""
    pending = {}
    first = solve("cantilever 2 m long, 50x100 mm steel", pending=pending)
    assert first.clarify and pending
    second = solve("the load is 5 kN", pending=pending)
    assert not second.clarify and second.data["moment_Nm"] == pytest.approx(10000)


# --- fluids & CFD set-up ---------------------------------------------------------------------------------------------

def test_reynolds_and_pipe_drop():
    """Check that reynolds and pipe drop."""
    assert num("Reynolds number for water at 2 m/s in a 50 mm pipe", "Re") == pytest.approx(998.2 * 2 * 0.05 / 1.002e-3)
    o = solve("pressure drop for 20 L/min of water through 10 m of 15 mm copper pipe")
    V = 20e-3 / 60 / (math.pi * 0.015 ** 2 / 4)
    assert o.data["velocity"] == pytest.approx(V)
    assert 0.022 < o.data["f"] < 0.026


def test_colebrook_matches_moody_reference():
    """Check that colebrook matches moody reference."""
    from modules.hephaestus.mech.calcs_fluids import colebrook
    assert colebrook(1e5, 0.0) == pytest.approx(0.0180, abs=3e-4)
    assert colebrook(1e6, 0.001) == pytest.approx(0.0199, abs=4e-4)
    assert colebrook(1000, 0.01) == pytest.approx(0.064)


def test_first_cell_height():
    """Test first cell height."""
    o = solve("first cell height for y+ 1, air at 30 m/s over a 1 m plate")
    Re = 1.204 * 30 / 1.825e-5
    Cf = (2 * math.log10(Re) - 0.65) ** -2.3
    ut = math.sqrt(0.5 * Cf * 30 ** 2)
    assert o.data["first_cell_centre_m"] == pytest.approx(1.825e-5 / (1.204 * ut))


def test_turbulence_inlet():
    """Test turbulence inlet."""
    o = solve("k and omega at the inlet for 10 m/s, 5% intensity, 0.1 m duct")
    k = 1.5 * (10 * 0.05) ** 2
    assert o.data["k"] == pytest.approx(k)
    assert o.data["omega"] == pytest.approx(math.sqrt(k) / (0.09 ** 0.25 * 0.007))


def test_cfl_drag_htc_mach():
    """Test cfl drag htc mach."""
    assert num("time step for Courant 0.8, 20 m/s, 2 mm cells", "dt_s") == pytest.approx(0.8 * 0.002 / 20)
    assert num("drag on a 0.2 m diameter sphere at 30 m/s in air", "drag_N") == pytest.approx(0.5 * 1.204 * 900 * 0.47 * math.pi * 0.01)
    Nu = num("heat transfer coefficient for water at 1.5 m/s in a 10 mm pipe", "Nu")
    Re = 998.2 * 1.5 * 0.01 / 1.002e-3
    assert Nu == pytest.approx(0.023 * Re ** 0.8 * 7 ** 0.4)
    assert num("Mach number at 250 m/s, 15 °C", "mach") == pytest.approx(250 / math.sqrt(1.4 * 287.05 * 288.15))


# --- manufacturing ---------------------------------------------------------------------------------------------------

def test_feeds_and_speeds():
    """Test feeds and speeds."""
    o = solve("feeds and speeds for a 10 mm 3-flute carbide end mill in 6061 aluminium")
    assert o.data["rpm"] == pytest.approx(300 * 1000 / (math.pi * 10))
    assert o.data["flutes"] == 3


def test_threads_and_fits():
    """Test threads and fits."""
    o = solve("tap drill for M8")
    assert o.data["tap_drill_mm"] == pytest.approx(6.8) and o.data["clearance_mm"]["normal"] == 9.0
    f = solve("25 mm H7/g6")
    assert f.data["hole_um"] == [0, 21] and f.data["shaft_um"] == [-20, -7] and f.data["kind"] == "clearance"
    s6 = solve("Ø40 H7/s6")
    assert s6.data["kind"] == "interference" and s6.data["shaft_um"] == [43, 59]
    assert solve("Ø30 H7/k6").data["kind"] == "transition"


def test_tolerance_stack():
    """Test tolerance stack."""
    o = solve("stack-up 10±0.1, 25±0.05, -34.8±0.05")
    assert o.data["nominal"] == pytest.approx(0.2)
    assert o.data["worst_min"] == pytest.approx(0.0, abs=1e-9) and o.data["worst_max"] == pytest.approx(0.4)
    assert o.data["rss"] == pytest.approx(math.sqrt(0.1 ** 2 + 0.05 ** 2 + 0.05 ** 2))


def test_sheet_metal_bend():
    """Test sheet metal bend."""
    o = solve("bend allowance for 2 mm sheet, 2 mm inside radius, 90°, K-factor 0.44, flanges 50 and 30 mm")
    BA = math.pi / 2 * (2 + 0.44 * 2)
    assert o.data["BA_mm"] == pytest.approx(BA)
    assert o.data["flat_mm"] == pytest.approx(80 - (2 * 4 - BA))


def test_roughness_gdt_moulding():
    """Test roughness gdt moulding."""
    assert solve("Ra 1.6 µm surface finish").data["N"] == 7
    tp = solve("true position for x 0.03, y 0.04 with tolerance Ø0.1")
    assert tp.data["true_position"] == pytest.approx(0.1) and tp.data["ok"]
    m = solve("injection moulding ABS, 120x80 mm projected area, 2 mm wall, 2 cavities")
    assert m.data["clamp_t"] == pytest.approx(35e6 * 0.12 * 0.08 * 2 / 9806.65)


# --- FEM -------------------------------------------------------------------------------------------------------------

def test_truss_triangle():
    """Test truss triangle."""
    text, d = fem.run("truss\nnodes: A 0 0, B 4 0, C 2 3\nmembers: A-B, B-C, A-C\nsupports: A pin, B roller\n"
                      "loads: C 10 kN down\nsteel, area 500 mm2")
    forces = {m["member"]: m["axial"] for m in d["members"]}
    L = math.hypot(2, 3)
    assert forces["A-C"] == pytest.approx(-5000 * L / 3) and forces["A-B"] == pytest.approx(5000 * L / 3 * 2 / L)
    assert d["reactions"]["A"][1] == pytest.approx(5000) and d["reactions"]["B"][1] == pytest.approx(5000)


def test_frame_cantilever_and_udl_interior_deflection():
    """Check that frame cantilever and udl interior deflection."""
    _, d = fem.run("frame\nnodes: A 0 0, B 2 0\nmembers: A-B\nsupports: A fixed\nloads: B 0 -5 kN\nE 210 GPa, section 50x100 mm")
    assert d["max_displacement_m"] == pytest.approx(5000 * 8 / (3 * E * I_rect))
    I = 0.1 * 0.2 ** 3 / 12
    _, d = fem.run("frame\nnodes: A 0 0, B 5 0\nmembers: A-B\nsupports: A pin, B roller\nloads: udl A-B -5 kN/m\n"
                   "E 210 GPa, section 100x200 mm")
    assert d["max_displacement_m"] == pytest.approx(5 * 5000 * 625 / (384 * 210e9 * I), rel=1e-3)
    assert max(abs(m["max_moment"]) for m in d["members"]) == pytest.approx(5000 * 25 / 8, rel=1e-3)


def test_portal_frame_equilibrium():
    """Test portal frame equilibrium."""
    _, d = fem.run("frame\nnodes: A 0 0, B 0 3, C 4 3, D 4 0\nmembers: A-B, B-C, C-D\nsupports: A fixed, D fixed\n"
                   "loads: B 10 kN right; udl B-C -8 kN/m\nE 200 GPa, A 5000 mm2, I 50e6 mm4, depth 250 mm")
    R = d["reactions"]
    assert R["A"][0] + R["D"][0] == pytest.approx(-10000)
    assert R["A"][1] + R["D"][1] == pytest.approx(32000)


def test_mechanism_and_bad_models_are_explained():
    """Check that mechanism and bad models are explained."""
    with pytest.raises(fem.ModelError, match="mechanism"):
        fem.run("nodes: A 0 0, B 4 0, C 2 3\nmembers: A-B, B-C\nsupports: A pin\nloads: C 10 kN down\narea 500 mm2")
    with pytest.raises(fem.ModelError, match="isn't a node|no coordinates"):
        fem.run("nodes: A 0 0, B 4 0\nmembers: A-Z\nsupports: A fixed\nloads: B 0 -1 kN\narea 100 mm2")


# --- geometry --------------------------------------------------------------------------------------------------------

def test_stl_roundtrip_and_mass_properties(tmp_path):
    """Check that stl roundtrip and mass properties.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    p = geo.save_stl(geo.box(20, 30, 10), tmp_path / "box.stl")
    t = geo.load(p)
    mp = geo.mass_properties(t)
    assert mp["volume"] == pytest.approx(6000, rel=1e-6) and mp["centroid"] == pytest.approx([10, 15, 5])
    ascii_ = tmp_path / "a.stl"
    ascii_.write_text("solid x\n" + "".join(
        "facet normal 0 0 0\nouter loop\n" + "".join(f"vertex {v[0]} {v[1]} {v[2]}\n" for v in tri) + "endloop\nendfacet\n"
        for tri in geo.box(1, 1, 1)) + "endsolid x\n", encoding="utf-8")
    assert geo.mass_properties(geo.load(ascii_))["volume"] == pytest.approx(1)


def test_obj_reader(tmp_path):
    """Test obj reader.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    (tmp_path / "q.obj").write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n", encoding="utf-8")
    assert len(geo.load(tmp_path / "q.obj")) == 2


def test_checks_and_repair():
    """Test checks and repair."""
    b = geo.box(10, 10, 10)
    assert geo.check(b)["watertight"] and not geo.check(b)["inverted"]
    bad = b.copy()
    bad[:5] = bad[:5][:, [0, 2, 1]]
    assert geo.check(bad)["inconsistent_edges"] > 0
    fixed, notes = geo.repair(np.concatenate([bad, bad[:1]]))
    c = geo.check(fixed)
    assert c["inconsistent_edges"] == 0 and c["duplicate_faces"] == 0 and not c["inverted"] and notes
    holed = b[:-1]
    assert geo.check(holed)["boundary_edges"] == 3


def test_parts_are_watertight_with_right_volume():
    """Check that parts are watertight with right volume."""
    assert geo.mass_properties(geo.cylinder(20, 10))["volume"] == pytest.approx(math.pi * 100 * 10, rel=2e-3)
    t = geo.tube(20, 10, 5)
    assert geo.check(t)["watertight"] and geo.mass_properties(t)["volume"] == pytest.approx(math.pi * 75 * 5, rel=2e-3)
    for bore in (0, 8):
        g = geo.spur_gear(2, 20, 10, bore)
        assert geo.check(g)["watertight"]
    prof = geo.gear_profile(2, 20)
    r = np.hypot(prof[:, 0], prof[:, 1])
    assert r.max() == pytest.approx(22) and r.min() == pytest.approx(17.5)


def test_slicing_and_overhangs():
    """Test slicing and overhangs."""
    sl = geo.slice_layers(geo.tube(20, 10, 5), 0.5)
    assert sl["area"][0] == pytest.approx(math.pi * 75, rel=3e-3)
    tee = np.concatenate([geo.box(10, 10, 20), geo.box(30, 10, 5) + np.array([-10, 0, 20])])
    assert geo.overhangs(tee)["overhang_area"] == pytest.approx(300, rel=1e-6)    # the T's 30x10 underside
    assert geo.best_orientation(tee)[0]["overhang_area"] < geo.overhangs(tee)["overhang_area"]


def test_step_header(tmp_path):
    """Test step header.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    step = tmp_path / "p.step"
    step.write_text("ISO-10303-21;\nHEADER;\nFILE_NAME('bracket','2026-01-01',('me'),('org'),'pre','SOLIDWORKS 2024','');\n"
                    "FILE_SCHEMA(('AP214'));\nENDSEC;\nDATA;\n#1=PRODUCT('Bracket','Bracket','',(#2));\n"
                    "#3=MANIFOLD_SOLID_BREP('',#4);\n#5=ADVANCED_FACE('',(#6),#7,.T.);\n#7=PLANE('',#8);\n"
                    "#9=CYLINDRICAL_SURFACE('',#10,5.);\n#11=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\nENDSEC;\n", encoding="utf-8")
    info = geo.step_info(step)
    assert info["solids"] == 1 and info["faces"] == 1 and info["units"] == "mm"
    assert info["originating_system"] == "SOLIDWORKS 2024" and info["surfaces"] == {"plane": 1, "cylindrical": 1}


# --- printing --------------------------------------------------------------------------------------------------------

def test_print_estimate_for_a_known_block():
    """Check that it print estimate for a known block."""
    s = pr.PrintSettings(infill=1.0, walls=2)
    e = pr.estimate(geo.box(20, 20, 10), s)
    assert e["volume_mm3"] == pytest.approx(4000, rel=0.02)          # 100% infill -> the solid volume
    assert e["layers"] == 50 and e["mass_g"] == pytest.approx(e["volume_mm3"] / 1000 * 1.24)
    hollowish = pr.estimate(geo.box(20, 20, 10), pr.PrintSettings(infill=0.1))
    assert hollowish["volume_mm3"] < e["volume_mm3"]


def test_filament_guide_and_recommendations():
    """Test filament guide and recommendations."""
    assert "240-260" in pr.describe_filament(pr.filament("ASA"))
    assert "ASA" in pr.recommend("best filament for an outdoor bracket")
    assert "TPU" in pr.recommend("something flexible for a gasket")
    assert "food-safe" in pr.recommend("can I print a cup for drinks")


GCODE = """; generated by PrusaSlicer 2.7.1
; filament_type = PETG
M140 S80
M104 S240
M190 S80
M109 S240
G90
M82
G92 E0
G1 Z0.2 F3000
G1 X10 Y10 F6000
G1 X60 Y10 E2.5 F1800
G1 X60 Y60 E5.0
G1 E4.2 F2400
G1 Z0.4 F3000
G1 E5.0
G1 X10 Y60 E7.5 F1800
G2 X10 Y10 I0 J-25 E10.0
"""


def test_gcode_analysis(tmp_path):
    """Test gcode analysis.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    p = tmp_path / "part.gcode"
    p.write_text(GCODE, encoding="utf-8")
    g = pr.analyse_gcode(p, (220, 220, 250))
    assert g["hotend"] == 240 and g["bed"] == 80 and g["layers"] == 2 and g["retracts"] == 1
    assert g["extruded_mm"] == pytest.approx(10.0 - 0.8 + 0.8)
    assert g["print_mm"] == pytest.approx(50 + 50 + 50 + math.pi * 25)
    assert g["warnings"] == []
    p.write_text(GCODE.replace("M104 S240", "M104 S195").replace("M109 S240", "M109 S195"), encoding="utf-8")
    assert any("outside the usual" in w for w in pr.analyse_gcode(p)["warnings"])


# --- CFD logs and meshing --------------------------------------------------------------------------------------------

def _foam_log(n=40, diverge=False):
    """Return the foam log.

    Args:
        n (int): How many items to return. Defaults to ``40``.
        diverge (bool): If True, diverge. Defaults to ``False``.

    Returns:
        The foam log.
    """
    lines = ["/*---*\\ OpenFOAM v2312", "Starting time loop", ""]
    for i in range(1, n + 1):
        r = 1e-1 * 0.8 ** i if not (diverge and i > n // 2) else 1e-3 * 2 ** (i - n // 2)
        lines += [f"Time = {i}", "", f"smoothSolver:  Solving for Ux, Initial residual = {r:.3e}, Final residual = {r / 10:.3e}, No Iterations 2",
                  f"GAMG:  Solving for p, Initial residual = {r * 3:.3e}, Final residual = {r / 30:.3e}, No Iterations 5",
                  f"time step continuity errors : sum local = 1e-06, global = 1e-08, cumulative = 1e-08",
                  f"smoothSolver:  Solving for k, Initial residual = {r:.3e}, Final residual = {r / 10:.3e}, No Iterations 1",
                  "ExecutionTime = 1 s  ClockTime = 1 s", ""]
    if diverge:
        lines += ["bounding k, min: -1.2 max: 30 average: 2", "#0  Foam::error::printStack(Foam::Ostream&)", "Floating point exception (core dumped)"]
    else:
        lines += ["End", ""]
    return "\n".join(lines)


def test_openfoam_log_converged_and_diverged(tmp_path):
    """Check that openfoam log converged and diverged.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    ok = tmp_path / "log.simpleFoam"
    ok.write_text(_foam_log(), encoding="utf-8")
    r = cfd.analyse_log(ok)
    assert r["converged"] and r["times"] == 40 and r["fields"]["Ux"]["orders_dropped"] > 3
    bad = tmp_path / "log.bad"
    bad.write_text(_foam_log(diverge=True), encoding="utf-8")
    r = cfd.analyse_log(bad)
    assert not r["converged"] and ("rising" in r["verdict"] or "diverged" in r["verdict"])
    assert r["bounding"] == {"k": 1} and r["tips"]


CHECKMESH = """checkMesh
Checking geometry...
    Mesh stats
    points:           120000
    faces:            900000
    cells:            300000
    Mesh non-orthogonality Max: 72.4 average: 8.1
   *Number of severely non-orthogonal (> 70 degrees) faces: 15.
    Max skewness = 5.2, 12 highly skew faces detected which may impair the quality of the results
 ***Max skewness = 5.2, 12 highly skew faces
    Max aspect ratio = 45 OK.
    Min volume = 1e-12. Max volume = 1e-06.

Failed 1 mesh checks.
"""


def test_checkmesh(tmp_path):
    """Test checkmesh.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    p = tmp_path / "log.checkMesh"
    p.write_text(CHECKMESH, encoding="utf-8")
    r = cfd.analyse_checkmesh(p)
    assert r["cells"] == 300000 and r["non_ortho_max"] == 72.4 and r["skew_max"] == 5.2 and r["failed"] == 1
    assert any("nNonOrthogonalCorrectors" in w for w in r["warnings"])


def test_gci_matches_roache_example():
    """Check that gci matches roache example."""
    r = cfd.gci([1.234, 1.241, 1.262], cells=[1.2e6, 6e5, 3e5])
    rr = 2 ** (1 / 3)
    p = math.log(0.021 / 0.007) / math.log(rr)
    assert r["order"] == pytest.approx(p, rel=1e-6)
    assert r["extrapolated"] == pytest.approx((rr ** p * 1.234 - 1.241) / (rr ** p - 1))


def test_mesh_sizing_scales_with_size():
    """Check that mesh sizing scales with size."""
    a = cfd.mesh_sizing(1e5, size_mm=2.0)
    b = cfd.mesh_sizing(1e5, size_mm=1.0)
    assert b["elements"] == pytest.approx(8 * a["elements"])
    assert cfd.mesh_sizing(1e5, target_elements=200_000)["elements"] == pytest.approx(200_000)


def test_gmsh_script_for_stl_and_step(tmp_path):
    """Check that gmsh script for stl and step.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    s = cfd.gmsh_script(tmp_path / "p.stl", 2.0)
    assert "ClassifySurfaces" in s and "Mesh.CharacteristicLengthMax = 2;" in s and "Mesh.ElementOrder = 2;" in s
    assert 'SetFactory("OpenCASCADE")' in cfd.gmsh_script(tmp_path / "p.step", 1.0, order=1)


# --- workshop: files, tools, safety ----------------------------------------------------------------------------------

@pytest.fixture
def ws(tmp_path):
    """Provide ws for the tests.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.

    Returns:
        The ws.
    """
    return Workshop({"output_dir": str(tmp_path / "out"), "folders": [str(tmp_path)]})


def test_workshop_generates_inspects_prints_and_meshes(ws, tmp_path):
    """Check that workshop generates inspects prints and meshes.

    Args:
        ws: The ws.
        tmp_path: Pytest fixture giving a temporary directory.
    """
    r = ws.cad_generate({}, "make a spacer OD 12, ID 6.5, 10 mm long in nylon")
    stl = Path(r["data"]["files"][0])
    assert stl.exists() and stl.suffix == ".stl" and "g in Nylon" in r["response"]
    again = ws.cad_generate({}, "make a spacer OD 12, ID 6.5, 10 mm long")
    assert Path(again["data"]["files"][0]) != stl          # never overwrites
    insp = ws.cad_inspect({}, "check it")
    assert "Watertight" in insp["response"]
    est = ws.print_part({}, "how long to print it in PETG")
    assert "PETG" in est["response"] and "filament" in est["response"]
    m = ws.mesh({}, "mesh it with 1 mm elements")
    assert "tetrahedra" in m["response"]


def test_workshop_repairs_into_a_new_file(ws, tmp_path):
    """Check that workshop repairs into a new file.

    Args:
        ws: The ws.
        tmp_path: Pytest fixture giving a temporary directory.
    """
    bad = geo.box(10, 10, 10)
    bad[:5] = bad[:5][:, [0, 2, 1]]
    src = geo.save_stl(bad, tmp_path / "bad.stl")
    before = src.read_bytes()
    r = ws.cad_inspect({}, f"repair {src}")
    out = Path(r["data"]["repaired"])
    assert out.exists() and out != src and src.read_bytes() == before
    assert geo.check(geo.load(out))["inconsistent_edges"] == 0


def test_workshop_respects_roots(tmp_path):
    """Check that workshop respects roots.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    inside, outside = tmp_path / "in", tmp_path / "out_side"
    inside.mkdir()
    outside.mkdir()
    geo.save_stl(geo.box(1, 1, 1), outside / "x.stl")
    w = Workshop({"roots": [str(inside)], "output_dir": str(inside / "o")})
    r = w.cad_inspect({}, f"check {outside / 'x.stl'}")
    assert "outside the folders" in r["response"]


def test_last_file_only_used_when_referred_to(ws):
    """Check that last file only used when referred to.

    Args:
        ws: The ws.
    """
    ws.cad_generate({}, "make a washer OD 20 ID 10.5")
    assert "Best fits" in ws.print_part({}, "best filament for an outdoor bracket")["response"]


def test_slicing_uses_prusaslicer_when_installed(ws, tmp_path, monkeypatch):
    """Check that slicing uses prusaslicer when installed.

    Args:
        ws: The ws.
        tmp_path: Pytest fixture giving a temporary directory.
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    stl = geo.save_stl(geo.box(20, 20, 10), tmp_path / "blk.stl")
    seen = {}

    def fake_run(cmd, cwd, timeout=600):
        """Stand-in for ``fake_run`` used by this test.

        Args:
            cmd: The cmd.
            cwd: The cwd.
            timeout (int): Timeout in seconds. Defaults to ``600``.

        Returns:
            The result of fake run.
        """
        seen["cmd"] = cmd
        Path(cmd[cmd.index("--output") + 1]).write_text(GCODE, encoding="utf-8")
        return 0, "ok"
    monkeypatch.setattr(tc, "which", lambda tool, extra=None: "/usr/bin/prusa-slicer" if tool == "prusaslicer" else None)
    monkeypatch.setattr(tc, "run", fake_run)
    r = ws.print_part({}, f"slice {stl} in PETG at 0.15 mm layer 30% infill")
    assert "Sliced blk.stl" in r["response"] and "--layer-height" in seen["cmd"]
    assert seen["cmd"][seen["cmd"].index("--layer-height") + 1] == "0.15"
    assert seen["cmd"][seen["cmd"].index("--fill-density") + 1] == "30%"


def test_slicing_without_a_slicer_falls_back_to_estimate(ws, tmp_path, monkeypatch):
    """Check that slicing without a slicer falls back to estimate.

    Args:
        ws: The ws.
        tmp_path: Pytest fixture giving a temporary directory.
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    stl = geo.save_stl(geo.box(20, 20, 10), tmp_path / "blk.stl")
    monkeypatch.setattr(tc, "which", lambda tool, extra=None: None)
    r = ws.print_part({}, f"slice {stl}")
    assert "no slicer is installed" in r["response"] and "filament" in r["response"]


def test_step_converted_with_freecad_when_present(ws, tmp_path, monkeypatch):
    """Check that step converted with freecad when present.

    Args:
        ws: The ws.
        tmp_path: Pytest fixture giving a temporary directory.
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    step = tmp_path / "p.step"
    step.write_text("ISO-10303-21;\nHEADER;\nFILE_NAME('p','',(''),(''),'','FreeCAD','');\nFILE_SCHEMA(('AP214'));\nENDSEC;\n"
                    "DATA;\n#1=MANIFOLD_SOLID_BREP('',#2);\nENDSEC;\n", encoding="utf-8")

    def fake_convert(exe, src, out, deflection=0.05, timeout=300):
        """Stand-in for ``fake_convert`` used by this test.

        Args:
            exe: The exe.
            src: Source path or text.
            out: Where to write the output.
            deflection (float): The deflection. Defaults to ``0.05``.
            timeout (int): Timeout in seconds. Defaults to ``300``.

        Returns:
            The result of fake convert.
        """
        geo.save_stl(geo.box(10, 10, 10), out)
        return 0, "VOLUME 1000"
    monkeypatch.setattr(tc, "which", lambda tool, extra=None: "/usr/bin/freecadcmd" if tool == "freecad" else None)
    monkeypatch.setattr(tc, "freecad_step_to_stl", fake_convert)
    r = ws.cad_inspect({}, f"check {step} mass in 6061")
    assert "converted with FreeCAD" in r["response"] and "volume 1.000 cm³" in r["response"]


def test_gmsh_runs_when_installed(ws, tmp_path, monkeypatch):
    """Check that gmsh runs when installed.

    Args:
        ws: The ws.
        tmp_path: Pytest fixture giving a temporary directory.
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    stl = geo.save_stl(geo.box(20, 20, 10), tmp_path / "m.stl")

    def fake_run(cmd, cwd, timeout=600):
        """Stand-in for ``fake_run`` used by this test.

        Args:
            cmd: The cmd.
            cwd: The cwd.
            timeout (int): Timeout in seconds. Defaults to ``600``.

        Returns:
            The result of fake run.
        """
        Path(cmd[cmd.index("-o") + 1]).write_text("$MeshFormat", encoding="utf-8")
        return 0, "Info    : 1234 nodes 5678 elements"
    monkeypatch.setattr(tc, "which", lambda tool, extra=None: "/usr/bin/gmsh" if tool == "gmsh" else None)
    monkeypatch.setattr(tc, "run", fake_run)
    r = ws.mesh({}, f"mesh {stl} with 2 mm elements in gmsh")
    assert "1,234 nodes, 5,678 elements" in r["response"]


def test_cfd_check_from_file_and_pasted_text(ws, tmp_path):
    """Check that cfd check from file and pasted text.

    Args:
        ws: The ws.
        tmp_path: Pytest fixture giving a temporary directory.
    """
    (tmp_path / "log.simpleFoam").write_text(_foam_log(), encoding="utf-8")
    assert "converged" in ws.cfd_check({}, "did my simulation converge? log.simpleFoam")["response"]
    assert "checkMesh" in ws.cfd_check({}, CHECKMESH)["response"]


def test_fem_and_material_and_convert_via_workshop(ws):
    """Check that fem and material and convert via workshop.

    Args:
        ws: The ws.
    """
    assert "Member forces" in ws.fem({}, "truss nodes: A 0 0, B 4 0, C 2 3; members: A-B, B-C, A-C; supports: A pin, B roller; loads: C 10 kN down; area 500 mm2")["response"]
    assert "6061-T6 vs" in ws.material({}, "compare 6061 vs 7075")["response"]
    assert "0.34474 MPa" in ws.convert({}, "50 psi to MPa")["response"]
    assert ws.fem({}, "solve my structure")["data"]["needs_clarification"]


def test_tools_lists_capabilities(ws):
    """Check that tools lists capabilities.

    Args:
        ws: The ws.
    """
    r = ws.tools({}, "what engineering tools do you have")
    assert "FEM" in r["response"] and "tools" in r["data"]


# --- routing ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("q,intent", [
    ("cantilever 2 m long, 5 kN at the tip, 50x100 mm steel", "hephaestus_eng_calc"),
    ("first cell height for y+ 1 air at 30 m/s over 1 m", "hephaestus_fluids_calc"),
    ("tap drill for M8", "hephaestus_mfg_calc"), ("25 mm H7/g6", "hephaestus_mfg_calc"),
    ("convert 3/8 in to mm", "hephaestus_unit_convert"), ("check bracket.stl", "hephaestus_cad_inspect"),
    ("how long to print bracket.stl in PETG", "hephaestus_print_part"), ("check part.gcode", "hephaestus_gcode_check"),
    ("did my simulation converge? log.simpleFoam", "hephaestus_cfd_check"),
    ("make a spacer OD 12 ID 6.5 10 mm long", "hephaestus_cad_generate"),
    ("how many elements for bracket.stl at 2 mm", "hephaestus_mesh_part"),
    ("nodes: A 0 0, B 4 0\nmembers: A-B\nsupports: A fixed\nloads: B 0 -5 kN", "hephaestus_fem_solve"),
])
def test_engineering_routes_deterministically(q, intent):
    """Check that engineering routes deterministically.

    Args:
        q: The search query.
        intent: Intent name.
    """
    assert classify(q) == intent


@pytest.mark.parametrize("q", ["what's the weather", "I ran 5 km in 30 minutes", "convert 100 USD to INR", "drink 2 litres of water",
                               "log my sleep 7 hours", "set a timer for 10 minutes", "my weight is 72 kg", "I lifted 60 kg bench press",
                               "note: buy 2 kg rice", "what is a beam of light", "spring is coming", "what's my blood pressure 120/80",
                               "I want to print the report", "tap on settings", "pressure at work is too much", "the module is broken"])
def test_everyday_requests_are_not_stolen(q):
    """Check that everyday requests are not stolen.

    Args:
        q: The search query.
    """
    assert classify(q) is None


def test_engine_answers_engineering_without_browser(tmp_path):
    """Check that engine answers engineering without browser.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    from modules.hephaestus.engine import HephaestusEngine
    eng = HephaestusEngine(None, engineering={"output_dir": str(tmp_path)})
    r = eng.handle("eng_calc", {"raw_query": "cantilever 2 m long, 5 kN at the tip, 50x100 mm steel"}, {})
    assert "15.24 mm" in r["response"]
    q = eng.handle("eng_calc", {"raw_query": "cantilever 2 m long"}, {})
    assert q["data"]["needs_clarification"]
    for intent in ("eng_calc", "fluids_calc", "mfg_calc", "unit_convert", "material_info", "fem_solve", "cad_inspect",
                   "cad_generate", "mesh_part", "cfd_check", "print_part", "gcode_check", "eng_tools"):
        assert eng.can_handle(intent)


def test_nlu_routes_engineering_before_the_model():
    """Check that nlu routes engineering before the model."""
    from core.nlu import HestiaNLU
    from modules.hecate.intent_registry import ALL_INTENTS
    nlu = HestiaNLU.__new__(HestiaNLU)
    nlu.valid_intents = set(ALL_INTENTS)
    r = HestiaNLU._understand_impl(nlu, "pressure drop for 20 L/min of water through 10 m of 15 mm pipe")
    assert r["intent"] == "hephaestus_fluids_calc" and r["source"] == "engineering"
