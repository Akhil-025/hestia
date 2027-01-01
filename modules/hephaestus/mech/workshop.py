"""
The workshop: turns a Hestia request into an engineering result. One method per intent; each returns
``{"response", "data", "confidence"}`` (plus ``needs_clarification`` when it asks a question).

Files: a path in the request ("check ~/cad/bracket.stl", quoted paths with spaces, OpenFOAM's log.simpleFoam), else
the last file of that kind used in this session ("now slice it"). Relative names are looked for in the configured
engineering folders. When ``engineering.roots`` (or Hephaestus' ``repo_roots``) is set, only files inside them are read.
Outputs are written next to the input (or to ``engineering.output_dir``) and never overwrite an existing file.
"""
from __future__ import annotations

import logging
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import cfd, core, fem, geometry as geo, materials as mats, printing as pr, toolchain as tc
from .units import convert, find_dims, sig

logger = logging.getLogger(__name__)

_EXT = r"stl|obj|step|stp|iges|igs|gcode|gco|bgcode|log|txt|scad|geo|msh|inp|3mf|out"
_PATH_RX = re.compile(r"[\"'“‘]([^\"'”’]+\.(?:" + _EXT + r"))[\"'”’]|((?:[A-Za-z]:[\\/]|~[\\/]|[\\/]|\.{1,2}[\\/])?[\w\-.\\/~:]*?\w\.(?:" + _EXT + r"))(?![\w.])"
                      r"|(\blog\.\w+)", re.I)
_KINDS = {"mesh": (".stl", ".obj", ".3mf"), "step": (".step", ".stp", ".iges", ".igs"), "gcode": (".gcode", ".gco", ".bgcode"),
          "log": (".log", ".txt", ".out", ""), "scad": (".scad",), "geo": (".geo",)}


def _ok(text: str, data: Optional[dict] = None, confidence: float = 0.9) -> dict:
    """Build a normal answer.

    Args:
        text (str): The text to work on.
        data (Optional[dict]): Input data. Optional.
        confidence (float): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

    Returns:
        dict: Response dict with the reply text under ``response``.
    """
    return {"response": text, "data": data or {}, "confidence": confidence}


def _ask(text: str, data: Optional[dict] = None) -> dict:
    """Build a question back to you.

    Args:
        text (str): The text to work on.
        data (Optional[dict]): Input data. Optional.

    Returns:
        dict: Response dict with the reply text under ``response``.
    """
    d = dict(data or {})
    d["needs_clarification"] = True
    return {"response": text, "data": d, "confidence": 0.5}


def _jsonable(x):
    """Turn arrays and the like into values that JSON can hold.

    Args:
        x: The value.

    Returns:
        The simple value.
    """
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist() if x.size <= 64 else f"<{x.size} values>"
    return x


class Workshop:
    """The engineering workshop: calculations, models, meshes, simulations and prints."""
    def __init__(self, config: Optional[dict] = None, repo_roots: Optional[list[str]] = None):
        """Initialise the ``Workshop``.

        Args:
            config (Optional[dict]): Configuration mapping. Optional.
            repo_roots (Optional[list[str]]): The folders with your designs. Optional.
        """
        cfg = config or {}
        self.cfg = cfg
        roots = list(cfg.get("roots") or []) + list(repo_roots or [])
        self.roots = [Path(os.path.realpath(os.path.expanduser(r))) for r in roots]
        self.search_dirs = [Path(os.path.expanduser(d)) for d in (cfg.get("folders") or [])] + self.roots
        self.output_dir = Path(os.path.expanduser(cfg.get("output_dir", "data/engineering")))
        bed = cfg.get("printer_bed_mm") or [220, 220, 250]
        self.print_base = pr.PrintSettings(bed=tuple(float(b) for b in bed),
                                           price_per_kg=float(cfg.get("filament_price_per_kg", 1000)),
                                           currency=str(cfg.get("currency", "INR")),
                                           layer=float(cfg.get("layer_height_mm", 0.2)),
                                           infill=float(cfg.get("infill_percent", 20)) / 100,
                                           filament_d=float(cfg.get("filament_diameter_mm", 1.75)))
        self.tool_paths = cfg.get("tool_paths") or {}
        self.slicer_profile = cfg.get("slicer_profile")
        self.timeout = float(cfg.get("tool_timeout_s", 600))
        self.last: dict[str, Path] = {}
        self.pending: dict = {}

    # ------------------------------------------------------------------ files

    def _allowed(self, p: Path) -> bool:
        """Whether a file lies in a folder that may be read.

        Args:
            p (Path): The file.

        Returns:
            bool: True if a file lies in a folder that may be read, otherwise False.
        """
        if not self.roots:
            return True
        rp = Path(os.path.realpath(p))
        out = Path(os.path.realpath(self.output_dir))
        return any(rp == r or r in rp.parents for r in self.roots + [out])

    def find_file(self, entities: dict, raw: str, kinds: tuple) -> tuple[Optional[Path], Optional[str]]:
        """Find the file that a request means, or the last one used.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.
            kinds (tuple): Which kinds to include.

        Returns:
            tuple[Optional[Path], Optional[str]]: The file that a request means.
        """
        cands = []
        for k in ("path", "file", "filename", "model", "part"):
            v = entities.get(k)
            if isinstance(v, str) and v.strip():
                cands.append(v.strip().strip("\"'"))
        for m in _PATH_RX.finditer(raw or ""):
            cands.append(next(g for g in m.groups() if g))
        exts = tuple(e for k in kinds for e in _KINDS[k])
        for c in cands:
            p = Path(os.path.expanduser(c))
            tries = [p] if p.is_absolute() else [p] + [d / p for d in self.search_dirs] + [self.output_dir / p.name]
            hit = next((t for t in tries if t.is_file()), None)
            if hit is None and not p.is_absolute():
                for d in self.search_dirs:
                    found = next(iter(sorted(d.glob(f"**/{p.name}"))[:1]), None) if d.is_dir() else None
                    if found:
                        hit = found
                        break
            if hit is None:
                if p.suffix.lower() in exts or p.name.startswith("log."):
                    return None, f"I can't find {c}" + (" in your engineering folders" if self.search_dirs else "") + "."
                continue
            if not self._allowed(hit):
                return None, "That file is outside the folders I'm allowed to read (engineering.roots)."
            if exts and hit.suffix.lower() not in exts and not hit.name.startswith("log."):
                continue
            for k in kinds:
                self.last[k] = hit
            return hit, None
        if re.search(r"\b(?:it|this|that|these|them|the (?:same )?(?:part|model|file|mesh|stl|gcode|g-code|log|run|one)|same|again|last)\b",
                     raw or "", re.I):
            for k in kinds:
                if k in self.last and self.last[k].is_file():
                    return self.last[k], None
        return None, None

    def _out_path(self, near: Optional[Path], name: str) -> Path:
        """Choose a free place for a new file, next to the original where possible.

        Args:
            near (Optional[Path]): A file beside which the new one goes.
            name (str): Name to use.

        Returns:
            Path: A free place for a new file.
        """
        base = near.parent if near is not None and os.access(near.parent, os.W_OK) else self.output_dir
        base.mkdir(parents=True, exist_ok=True)
        return tc.unique_path(base / name)

    # ------------------------------------------------------------------ calculators

    def calc(self, entities: dict, raw: str, domain: Optional[str] = None) -> dict:
        """Compute the result.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.
            domain (Optional[str]): The field, such as ``fluids``; None looks in all.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        again = self._changed(text)
        if again:
            entities, domain, text = {}, None, again[0]
        out = core.solve(text, entities, domain, pending=self.pending)
        if again and out is not None:
            out.text = f"With {again[1]}: {out.text}"
        if out is not None and not out.clarify:
            self.last_text = text
        if out is None:
            conv = self._convert(text)
            if conv:
                return conv
            if mats.find(text) and re.search(r"propert|density|modulus|yield|strength|what is|tell me", text, re.I):
                return self.material(entities, raw)
            names = sorted({c.title for c in core.REGISTRY if not domain or c.domain == domain})
            return _ask("Which calculation? I can do: " + ", ".join(names) + ". Give the values with units in one go "
                        "(e.g. \"cantilever 2 m, 5 kN at the tip, 50x100 mm steel\").")
        data = _jsonable(out.data)
        if out.clarify:
            return _ask(out.text, data)
        return _ok(out.text, data, 0.9)

    last_text = ""

    def _changed(self, text: str) -> Optional[tuple[str, str]]:
        """The last calculation with one value changed, for "what if it is 60 mm wide".

        Args:
            text (str): The request.

        Returns:
            Optional[tuple[str, str]]: The new request and what changed in words; None when this isn't such a question.
        """
        m = re.match(r"(?:and |but )*(?:what (?:if|about)|how about|now with|same (?:but )?with|with)\s+(?P<c>.+?)[?.! ]*$", text or "", re.I)
        if not m or not self.last_text:
            return None
        said, old = re.sub(r"^(?:it(?:'s| is| were| was)|the \w+(?: \w+)? (?:is|was|were)|i use|we use|you use|made of|in)\s+", "", m["c"], flags=re.I), self.last_text
        num, new = r"\d+(?:\.\d+)?", old
        section = rf"({num})(\s*[x\u00d7]\s*)({num})(\s*mm)"
        if (v := re.search(rf"({num})\s*mm\s*(?:wide|in width)|width (?:is |of )?({num})", m["c"], re.I)):
            new = re.sub(section, lambda x: f"{v[1] or v[2]}{x[2]}{x[3]}{x[4]}", old, count=1)
        elif (v := re.search(rf"({num})\s*mm\s*(?:high|tall|deep|thick|in height)|(?:height|depth) (?:is |of )?({num})", m["c"], re.I)):
            new = re.sub(section, lambda x: f"{x[1]}{x[2]}{v[1] or v[2]}{x[4]}", old, count=1)
        elif (v := re.search(section, m["c"], re.I)):
            new = re.sub(section, lambda x: v[0], old, count=1)
        else:
            swaps = 0
            for q in re.finditer(rf"{num}\s*(?P<u>[kM]?N/m\b|[kM]?N\b|[MG]Pa\b|[km]?W\b|rpm\b|m/s\b|bar\b|m\b|mm\b|V\b|A/cm2)", said):
                old_q = re.search(rf"(?<![\w.x\u00d7]){num}\s*{re.escape(q['u'])}(?!/)\b(?!\s*[x\u00d7])", new)
                if old_q:
                    new, swaps = new[:old_q.start()] + q[0] + new[old_q.end():], swaps + 1
            mat = mats.find(said) if not swaps else None
            if mat is not None:
                was = r"\b(?:\d{4}(?:-T\d+)?\s+)?(?:(?:stainless|mild|structural|carbon)\s+)?(?:steel|alumini?um|titanium|copper|brass|bronze|cast iron|iron|abs|pla|nylon)\b(?:\s+[A-Z]?\d{3,4}(?:-T\d+)?)?"
                new = re.sub(was, said, old, count=1, flags=re.I) if re.search(was, old, re.I) else f"{old}, {said}"
        return (new, said) if new != old else None

    def _text(self, entities: dict, raw: str) -> str:
        """Take your own words, as they are more complete than what was read out of them.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            str: Your own words.
        """
        t = str(entities.get("text") or entities.get("query") or "")
        return raw if raw and (not t or len(raw) >= len(t)) else (t or raw or "")

    def _convert(self, text: str) -> Optional[dict]:
        """Convert a quantity; None when the text names none.

        Args:
            text (str): The text to work on.

        Returns:
            Optional[dict]: Response dict with the reply text under ``response``.
        """
        try:
            res = convert(text)
        except ValueError as exc:
            return _ok(f"Can't convert that: {exc}.", {"error": str(exc)}, 0.6)
        return _ok(res, {"conversion": res}) if res else None

    def convert(self, entities: dict, raw: str) -> dict:
        """Convert a quantity into another unit.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        r = self._convert(text)
        if r:
            return r
        return _ask("What should I convert? For example \"50 psi to MPa\", \"3/8 in to mm\", \"120 ft-lb to N·m\".")

    def material(self, entities: dict, raw: str) -> dict:
        """Answer requests about materials, also comparing two.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        f = pr.filament(text) if re.search(r"filament|print|nozzle|bed temp", text, re.I) else None
        if f:
            return _ok(pr.describe_filament(f), {"filament": f.name})
        if re.search(r"\b(?:best|which|lightest|stiffest|strongest|select|choose|recommend|suggest|cheapest|highest|lowest)\b", text, re.I):
            picks, label = mats.select(text)
            if not picks:
                return _ok("No material in my table meets all of that; relax one requirement.", {}, 0.7)
            lines = [f"{m.name} (ρ {m.density:,.0f} kg/m³, E {m.E / 1e9:g} GPa, "
                     + (f"yield {m.yield_ / 1e6:g} MPa" if m.yield_ else f"UTS {m.uts / 1e6:g} MPa") + f", to ~{m.max_temp_c:g} °C)"
                     for m in picks]
            return _ok(f"Best by {label}: " + "; ".join(lines) + ". Typical values; check supplier data.",
                       {"materials": [m.key for m in picks], "ranked_by": label})
        found = []
        for chunk in re.split(r"\bvs\.?\b|\bversus\b|\bor\b|\band\b|,|\bcompared (?:to|with)\b", text, flags=re.I):
            m = mats.find(chunk)
            if m and m not in found:
                found.append(m)
        if not found:
            return _ask("Which material? I know common steels (S235, 1018, 1045, 4140, 304, 316, 17-4PH, tool steel), "
                        "aluminium (6061, 6082, 7075, 5052), titanium, brass, bronze, copper, cast irons, plastics "
                        "(ABS, PLA, PETG, nylon, POM, PC, PEEK, HDPE, PTFE, acrylic) and composites.")
        if len(found) == 1:
            return _ok(mats.describe(found[0]), {"material": found[0].key})
        a, b = found[:2]
        def ratio(x, y):
            """How many times larger one value is than another.

            Args:
                x: The first material's value.
                y: The second material's value.

            Returns:
                How many times larger one value is than another.
            """
            return f"{x / y:.2f}×" if y else "n/a"
        text_out = (f"{a.name} vs {b.name}: density {a.density:,.0f} vs {b.density:,.0f} kg/m³ ({ratio(a.density, b.density)}), "
                    f"E {a.E / 1e9:g} vs {b.E / 1e9:g} GPa, yield {(a.yield_ or 0) / 1e6:g} vs {(b.yield_ or 0) / 1e6:g} MPa, "
                    f"UTS {a.uts / 1e6:g} vs {b.uts / 1e6:g} MPa, specific strength "
                    f"{(a.yield_ or a.uts) / a.density / 1e3:.0f} vs {(b.yield_ or b.uts) / b.density / 1e3:.0f} kN·m/kg, "
                    f"specific stiffness {a.E / a.density / 1e6:.1f} vs {b.E / b.density / 1e6:.1f} MN·m/kg, "
                    f"expansion {a.alpha * 1e6:g} vs {b.alpha * 1e6:g} µm/m·K, max service ~{a.max_temp_c:g} vs {b.max_temp_c:g} °C.")
        return _ok(text_out, {"materials": [a.key, b.key]})

    # ------------------------------------------------------------------ FEM

    def fem(self, entities: dict, raw: str) -> dict:
        """Solve a truss or frame that is described in words.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        # "nodes A 0 0, B 4 0; members A-B" is as clear as with colons.
        text = re.sub(r"\b(nodes|joints|members|elements|supports|loads?)\s+(?=[A-Za-z0-9])", lambda m: ("loads" if m[1].lower().startswith("load") else m[1]) + ": ", self._text(entities, raw), flags=re.I)
        if not re.search(r"nodes?\s*[:=]|joints?\s*[:=]", text, re.I):
            return _ask("Describe the structure like this (metres and kN unless you say mm/N):\n"
                        "truss | frame\nnodes: A 0 0, B 4 0, C 2 3\nmembers: A-B, B-C, A-C\nsupports: A pin, B roller\n"
                        "loads: C 10 kN down  (or 'C 0 -10 kN', 'moment B 2 kN·m', 'udl A-B -5 kN/m' on frames)\n"
                        "steel, area 500 mm2  (frames also need I or a section such as 100x200 mm)")
        try:
            try:
                out, data = fem.run(text)
            except fem.ModelError as exc:
                n, b = (len(re.findall(r"[A-Za-z]\w*\s+-?\d", (re.search(r"(?:nodes|joints)\s*[:=]([^;\n]*)", text, re.I) or [""] * 2)[1])), len(re.findall(r"\w+\s?-\s?\w+", (re.search(r"(?:members|elements)\s*[:=]([^;\n]*)", text, re.I) or [""] * 2)[1])))
                r = 2 * len(re.findall(r"\bpin", text, re.I)) + len(re.findall(r"\broller", text, re.I))
                if "member area" not in str(exc) or re.search(r"\bframe\b|udl|moment", text, re.I) or b + r != 2 * n:
                    raise
                # Statically determinate: the forces follow from the geometry alone, so a missing section only hides the displacements.
                out, data = fem.run(text + "\nsteel, area 1000 mm2")
                out += "\nYou named no section, so I took 1000 mm\u00b2 of steel. The support and member forces don't depend on that; stresses and displacements do."
        except fem.ModelError as exc:
            return _ask(f"I can't solve that model yet: {exc}.")
        return _ok(out, _jsonable(data), 0.9)

    # ------------------------------------------------------------------ CAD

    def cad_inspect(self, entities: dict, raw: str) -> dict:
        """Check a CAD file.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        path, err = self.find_file(entities, text, ("mesh", "step"))
        if err:
            return _ok(err, {}, 0.6)
        if path is None:
            return _ask("Which CAD file? Give me the path to an STL, OBJ or STEP file.")
        if path.suffix.lower() in _KINDS["step"]:
            return self._step(path, text)
        try:
            tris = geo.load(path)
        except (geo.MeshError, OSError) as exc:
            return _ok(f"I couldn't read {path.name}: {exc}.", {}, 0.5)
        return self._mesh_report(path, tris, text)

    def _mesh_report(self, path: Path, tris: np.ndarray, text: str, origin: str = "") -> dict:
        """Say how large, heavy and sound a model is.

        Args:
            path (Path): Filesystem path to work on.
            tris (np.ndarray): The triangles of the shape.
            text (str): The text to work on.
            origin (str): Where the shape came from. Defaults to ``''``.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        mp = geo.mass_properties(tris)
        ck = geo.check(tris)
        q = geo.quality(tris)
        sx, sy, sz = mp["size"]
        mat = mats.find(text)
        parts = [f"{path.name}{origin}: {ck['faces']:,} triangles, {sx:.2f} × {sy:.2f} × {sz:.2f} mm (assuming mm)"]
        if ck["watertight"]:
            parts.append(f"volume {mp['volume'] / 1000:,.3f} cm³, surface {mp['area'] / 100:,.2f} cm², centroid "
                         f"({', '.join(f'{c:.2f}' for c in mp['centroid'])}) mm")
            if mat:
                parts.append(f"mass in {mat.name} {mp['volume'] * 1e-9 * mat.density * 1000:,.1f} g")
        else:
            parts.append(f"surface {mp['area'] / 100:,.2f} cm² (volume unreliable: the mesh isn't closed)")
        problems = []
        if ck["boundary_edges"]:
            problems.append(f"{ck['boundary_edges']} open edges (holes)")
        if ck["nonmanifold_edges"]:
            problems.append(f"{ck['nonmanifold_edges']} non-manifold edges")
        if ck["inconsistent_edges"]:
            problems.append(f"{ck['inconsistent_edges']} edges with inconsistent normals")
        if ck["inverted"]:
            problems.append("normals point inwards")
        if ck["degenerate_faces"]:
            problems.append(f"{ck['degenerate_faces']} degenerate faces")
        if ck["duplicate_faces"]:
            problems.append(f"{ck['duplicate_faces']} duplicate faces")
        if ck["shells"] > 1:
            problems.append(f"{ck['shells']} separate shells")
        text_out = ", ".join(parts) + ". "
        text_out += ("Checks: " + "; ".join(problems) + ". ") if problems else "Watertight and manifold: ready to print or mesh. "
        text_out += f"Triangles: edges {q['edge_min']:.3g}-{q['edge_max']:.3g} mm, mean aspect {q['aspect_mean']:.2f}"
        if q["slivers"] > 0.05 * ck["faces"]:
            text_out += (f"; {q['slivers']} slivers (normal for CAD exports and fine for printing, but remesh before using "
                         "it as an FE or CFD surface mesh)")
        text_out += "."
        data = dict(file=str(path), mass_properties=mp, checks=ck, quality=q)
        if re.search(r"\b(?:repair|fix|heal|clean)\b", text, re.I) and (problems or ck["inverted"]):
            fixed, notes = geo.repair(tris)
            out = self._out_path(path, f"{path.stem}-repaired.stl")
            geo.save_stl(fixed, out, path.stem)
            ck2 = geo.check(fixed)
            text_out += f" Repaired: {', '.join(notes) or 'merged vertices'}; saved {out}."
            if ck2["boundary_edges"]:
                text_out += (f" {ck2['boundary_edges']} open edges remain - holes need filling in MeshLab, Meshmixer or "
                             "PrusaSlicer's 'Fix with Netfabb'.")
            data.update(repaired=str(out), repaired_checks=ck2)
        elif problems:
            text_out += " Say \"repair it\" and I'll fix what can be fixed automatically."
        return _ok(text_out, _jsonable(data))

    def _step(self, path: Path, text: str) -> dict:
        """Say what is in a STEP file.

        Args:
            path (Path): Filesystem path to work on.
            text (str): The text to work on.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            info = geo.step_info(path)
        except (geo.MeshError, OSError) as exc:
            return _ok(f"I couldn't read {path.name}: {exc}.", {}, 0.5)
        sys_ = info.get("originating_system") or info.get("preprocessor") or "unknown CAD"
        text_out = (f"{path.name}: STEP ({info.get('schema', '?')}) from {sys_}, units {info.get('units', 'unspecified')}, "
                    f"{info['solids']} solid(s), {info['faces']} faces, {info['products']} product(s)")
        if info["assemblies"]:
            text_out += f", an assembly of {info['assemblies']} part instances"
        if info["product_names"]:
            text_out += f" ({', '.join(info['product_names'][:5])})"
        if info["surfaces"]:
            text_out += "; surfaces: " + ", ".join(f"{v} {k}" for k, v in info["surfaces"].items())
        text_out += "."
        exe = tc.which("freecad", self.tool_paths)
        if exe:
            out = self._out_path(path, f"{path.stem}.stl")
            code, log = tc.freecad_step_to_stl(exe, path, out, timeout=self.timeout)
            if code == 0 and out.exists():
                rep = self._mesh_report(out, geo.load(out), text, " (converted with FreeCAD)")
                rep["response"] = text_out + " " + rep["response"]
                rep["data"]["step"] = info
                self.last["mesh"] = out
                return rep
            text_out += f" FreeCAD conversion failed: {log.strip()[-200:]}"
        else:
            text_out += " For volume, mass and mesh checks export an STL, or install FreeCAD and I'll convert it."
        return _ok(text_out, _jsonable({"file": str(path), "step": info}))

    def cad_generate(self, entities: dict, raw: str) -> dict:
        """Make a simple part from words and save it.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        t = text.lower()
        params = [core.Param("d", ("L",), r"diameter|dia\b|ø|⌀|\bod\b|outer|outside", positional=True),
                  core.Param("id", ("L",), r"inner|\bid\b|inside|bore|hole"),
                  core.Param("h", ("L",), r"length|long|height|tall|high|thick|thickness|width|wide|face", positional=True),
                  core.Param("m", ("1", "L"), r"module|\bmod\b|\bm\s*="),
                  core.Param("pcd", ("L",), r"bolt circle|pcd|pitch circle|\bbc\b"),
                  core.Param("hole", ("L",), r"holes?|bolt holes?|for m\d"), core.Param("n", ("1",), r"holes?|bolts?|count")]
        vals, _ = core.extract(params, text, entities)
        dims = find_dims(text)
        name = "part"
        scad = None
        tris = None
        mm = lambda v: None if v is None else v * 1e3
        try:
            if re.search(r"\bgear\b|\bpinion\b|\bsprocket\b", t):
                m = vals.get("m")
                teeth = re.search(r"(\d+)\s*(?:teeth|tooth|t\b)", t)
                if not m or not teeth:
                    return _ask("For a gear I need the module and tooth count (e.g. 'spur gear module 2, 30 teeth, 10 mm thick, 8 mm bore').")
                m = m * 1e3 if m < 0.05 else m
                z = int(teeth.group(1))
                width = mm(vals.get("h")) or 10.0
                bore = mm(vals.get("id")) or 0.0
                pa = 20.0
                tris = geo.spur_gear(m, z, width, bore, pa)
                name = f"gear_m{m:g}_z{z}"
                scad = _scad_gear(m, z, width, bore, pa)
                desc = f"spur gear module {m:g}, {z} teeth, {width:g} mm wide" + (f", Ø{bore:g} bore" if bore else "")
            elif re.search(r"\b(?:tube|spacer|bushing|bush|sleeve|washer|ring|standoff)\b", t):
                od, id_ = mm(vals.get("d")), mm(vals.get("id"))
                h = mm(vals.get("h"))
                if dims and len(dims[0][0]) >= 2 and not (od and id_):
                    v = [x * 1e3 for x in dims[0][0]]
                    od, id_ = v[0], v[1]
                    h = h or (v[2] if len(v) > 2 else None)
                if re.search(r"\bwasher\b", t) and h is None:
                    h = 1.6
                if not (od and id_ and h):
                    return _ask("For a tube/spacer I need outer diameter, inner diameter and length (e.g. 'spacer OD 12, ID 6.5, 10 mm long').")
                tris = geo.tube(od, id_, h)
                name = f"spacer_{od:g}x{id_:g}x{h:g}"
                scad = f"$fn=128;\ndifference() {{\n  cylinder(d={od:g}, h={h:g});\n  translate([0,0,-1]) cylinder(d={id_:g}, h={h + 2:g});\n}}\n"
                desc = f"tube OD {od:g} × ID {id_:g} × {h:g} mm"
            elif re.search(r"\bflange\b", t):
                od, pcd, hole, n, bore = mm(vals.get("d")), mm(vals.get("pcd")), mm(vals.get("hole")), vals.get("n"), mm(vals.get("id"))
                th = mm(vals.get("h")) or 10.0
                n = int(n or (re.search(r"(\d+)\s*(?:x\s*)?(?:bolt )?holes", t) and int(re.search(r"(\d+)\s*(?:x\s*)?(?:bolt )?holes", t).group(1))) or 4)
                if not (od and pcd):
                    return _ask("For a flange I need the outside diameter and bolt circle (e.g. 'flange OD 120, PCD 90, 4 holes 9 mm, bore 40, 12 mm thick').")
                hole = hole or 9.0
                scad = (f"$fn=96;\ndifference() {{\n  cylinder(d={od:g}, h={th:g});\n" + (f"  translate([0,0,-1]) cylinder(d={bore:g}, h={th + 2:g});\n" if bore else "") +
                        f"  for (i=[0:{n - 1}]) rotate([0,0,i*360/{n}]) translate([{pcd / 2:g},0,-1]) cylinder(d={hole:g}, h={th + 2:g});\n}}\n")
                name = f"flange_{od:g}_pcd{pcd:g}"
                desc = f"flange Ø{od:g}, {n}×Ø{hole:g} on PCD {pcd:g}" + (f", bore {bore:g}" if bore else "") + f", {th:g} mm thick"
            elif re.search(r"\b(?:l[- ]?bracket|angle bracket|bracket)\b", t):
                if not dims:
                    return _ask("For an L-bracket give leg × leg × width and thickness (e.g. 'L-bracket 40x40x30 mm, 4 mm thick, 5.5 mm holes').")
                a, b = dims[0][0][0] * 1e3, dims[0][0][1] * 1e3
                w = dims[0][0][2] * 1e3 if len(dims[0][0]) > 2 else 20.0
                th = mm(vals.get("h")) if vals.get("h") and vals["h"] < min(a, b) * 1e-3 else 4.0
                hole = mm(vals.get("hole")) or mm(vals.get("id")) or 5.5
                scad = (f"$fn=48;\nt={th:g}; a={a:g}; b={b:g}; w={w:g}; hd={hole:g};\ndifference() {{\n  union() {{\n"
                        "    cube([a, w, t]);\n    cube([t, w, b]);\n"
                        "    // gusset\n    translate([t, w/2-t/2, t]) rotate([90,0,0]) translate([0,0,-t]) linear_extrude(t) polygon([[0,0],[min(a,b)/3,0],[0,min(a,b)/3]]);\n  }\n"
                        "  translate([a*0.65, w/2, -1]) cylinder(d=hd, h=t+2);\n  translate([-1, w/2, b*0.65]) rotate([0,90,0]) cylinder(d=hd, h=t+2);\n}\n")
                name = f"bracket_{a:g}x{b:g}x{w:g}"
                desc = f"L-bracket {a:g} × {b:g} mm legs, {w:g} mm wide, {th:g} mm thick, Ø{hole:g} holes"
            elif re.search(r"\b(?:plate|block|box|cube|cuboid|slab)\b", t) or (dims and len(dims[0][0]) == 3):
                if not dims or len(dims[0][0]) < 3:
                    return _ask("Give the three sizes (e.g. 'plate 100x60x5 mm', optionally 'with 4 holes 6.5 mm').")
                x, y, z = (v * 1e3 for v in dims[0][0])
                holes = re.search(r"(\d+)\s*(?:x\s*)?holes?", t)
                hole = mm(vals.get("hole")) or mm(vals.get("id"))
                if holes or hole:
                    k = int(holes.group(1)) if holes else 4
                    hole = hole or 6.5
                    inset = max(hole * 1.5, min(x, y) * 0.12)
                    pts = [(inset, inset), (x - inset, inset), (x - inset, y - inset), (inset, y - inset)][:k] if k <= 4 else \
                        [(inset + i * (x - 2 * inset) / (k // 2 - 1), yy) for yy in (inset, y - inset) for i in range(k // 2)]
                    scad = (f"$fn=48;\ndifference() {{\n  cube([{x:g}, {y:g}, {z:g}]);\n" +
                            "".join(f"  translate([{px:g}, {py:g}, -1]) cylinder(d={hole:g}, h={z + 2:g});\n" for px, py in pts) + "}\n")
                    name = f"plate_{x:g}x{y:g}x{z:g}_{k}holes"
                    desc = f"plate {x:g} × {y:g} × {z:g} mm with {k} × Ø{hole:g} holes"
                else:
                    tris = geo.box(x, y, z)
                    scad = f"cube([{x:g}, {y:g}, {z:g}]);\n"
                    name = f"block_{x:g}x{y:g}x{z:g}"
                    desc = f"block {x:g} × {y:g} × {z:g} mm"
            elif re.search(r"\b(?:cylinder|rod|pin|disc|disk|shaft|puck|dowel)\b", t):
                d, h = mm(vals.get("d")), mm(vals.get("h"))
                if dims and not (d and h):
                    v = [x * 1e3 for x in dims[0][0]]
                    d, h = v[0], v[1]
                if not (d and h):
                    return _ask("For a cylinder I need diameter and length (e.g. 'cylinder Ø20 x 50 mm').")
                tris = geo.cylinder(d, h)
                scad = f"$fn=128;\ncylinder(d={d:g}, h={h:g});\n"
                name = f"cylinder_{d:g}x{h:g}"
                desc = f"cylinder Ø{d:g} × {h:g} mm"
            else:
                return _ask("What part? I can make blocks/plates (with holes), cylinders/pins, tubes/spacers/washers, "
                            "spur gears, flanges and L-brackets, as STL plus an editable OpenSCAD file.")
        except geo.MeshError as exc:
            return _ok(f"Can't make that: {exc}.", {}, 0.6)
        files = []
        scad_path = self._out_path(None, f"{name}.scad")
        scad_path.write_text("// Generated by Hestia / Hephaestus - edit the numbers and re-render in OpenSCAD\n" + scad, encoding="utf-8")
        files.append(scad_path)
        stl_path = None
        if tris is not None:
            stl_path = geo.save_stl(tris, self._out_path(None, f"{name}.stl"), name)
        else:
            exe = tc.which("openscad", self.tool_paths)
            if exe:
                cand = self._out_path(None, f"{name}.stl")
                code, log = tc.run([exe, "-o", str(cand), str(scad_path)], scad_path.parent, self.timeout)
                if code == 0 and cand.exists():
                    stl_path = cand
                    tris = geo.load(cand)
        if stl_path:
            files.insert(0, stl_path)
            self.last["mesh"] = stl_path
        text_out = f"Made a {desc}: " + ", ".join(str(f) for f in files) + "."
        data = {"files": [str(f) for f in files], "part": name}
        if tris is not None:
            mp = geo.mass_properties(tris)
            mat = mats.find(text)
            text_out += f" Volume {mp['volume'] / 1000:,.2f} cm³"
            if mat:
                text_out += f", {mp['volume'] * 1e-6 * mat.density:,.1f} g in {mat.name}"
            text_out += "."
            data["volume_mm3"] = mp["volume"]
        elif stl_path is None:
            text_out += " Open the .scad in OpenSCAD (F6, then export STL), or install OpenSCAD and I'll render it."
        # Keep it as the next version of its design, so you can compare or go back later.
        try:
            from .designs import design_name
            design = str(entities.get("design") or "").strip().lower() or design_name(text, name)
            v = self.designs.add(design, text, desc, [str(f) for f in files], scad, data.get("volume_mm3"))
            data.update({"design": design, "version": v})
            text_out += f" Saved as {design} v{v}."
        except Exception:                                  # versioning is a bonus; the part is already made
            logging.getLogger(__name__).debug("could not record the design version", exc_info=True)
        return _ok(text_out, data)

    # ------------------------------------------------------------------ design versions

    @property
    def designs(self):
        """The design book (``designs.json`` in the output folder), opened on first use.

        Returns:
            DesignBook: The book.
        """
        if getattr(self, "_designs", None) is None:
            from .designs import DesignBook
            self._designs = DesignBook(self.output_dir / "designs.json")
        return self._designs

    def design_history(self, entities: dict, raw: str) -> dict:
        """List a design's versions ("show the versions of the pump mount"), or every design.

        Args:
            entities (dict): ``design``. Optional.
            raw (str): The user's words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        names = self.designs.names()
        if not names:
            return _ok("No designs yet. Generate a part (\"make a flange OD 120, PCD 90\") and I'll keep its versions.",
                       {"designs": []}, 0.8)
        want = str(entities.get("design") or "")
        if not want and re.search(r"\b(?:all|every|list)\b.*\bdesigns?\b|^\s*(?:my )?designs\??\s*$", raw or "", re.I):
            return _ok("Your designs: " + "; ".join(f"{n} ({len(self.designs.versions(n))} versions)" for n in names[:15]),
                       {"designs": names})
        design = self.designs.find(f"of {want}" if want else raw)
        if design is None:
            return _ok(self.designs.unknown(raw or ""), {"designs": names}, 0.6)
        vs = self.designs.versions(design)
        lines = [f"v{v['v']} ({v['at'][:10]}): {v['desc']}" for v in vs[-10:]]
        return _ok(f"{design}:\n" + "\n".join(lines), {"design": design, "versions": [
            {k: v[k] for k in ("v", "at", "desc", "files", "volume_mm3")} for v in vs]})

    def design_compare(self, entities: dict, raw: str) -> dict:
        """What changed between two versions of a design (the last two when none are named).

        Args:
            entities (dict): ``design``, ``from_version`` and ``to_version``. Optional.
            raw (str): The user's words ("compare v1 and v3 of the bracket").

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from .designs import compare
        design = self.designs.find(f"of {entities['design']}" if entities.get("design") else raw)
        vs = self.designs.versions(design) if design else []
        if len(vs) < 2:
            return _ok(f"{design or 'That design'} has only one version so far." if vs else "No designs yet.", {}, 0.7)
        nums = [int(x) for x in re.findall(r"\bv(?:ersion)?\s*(\d+)", raw or "", re.I)]
        a = int(entities.get("from_version") or (nums[0] if len(nums) > 1 else len(vs) - 1))
        b = int(entities.get("to_version") or (nums[1] if len(nums) > 1 else len(vs)))
        if not (1 <= a <= len(vs) and 1 <= b <= len(vs)):
            return _ok(f"{design} has versions 1 to {len(vs)}.", {}, 0.6)
        lines = compare(vs[a - 1], vs[b - 1])
        body = "\n".join(f"- {x}" for x in lines) if lines else "- no differences in the numbers"
        return _ok(f"{design} v{a} -> v{b}:\n{body}", {"design": design, "from": a, "to": b, "changes": lines})

    def design_revert(self, entities: dict, raw: str) -> dict:
        """Go back to an earlier version: its OpenSCAD source is written out again as a new file.

        Args:
            entities (dict): ``design`` and ``version``. Optional.
            raw (str): The user's words ("go back to v2 of the pump mount").

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        design = self.designs.find(f"of {entities['design']}" if entities.get("design") else raw)
        vs = self.designs.versions(design) if design else []
        if not vs:
            return _ok(self.designs.unknown(raw or ""), {}, 0.6)
        m = re.search(r"\bv(?:ersion)?\s*(\d+)", raw or "", re.I)
        v = int(entities.get("version") or (m.group(1) if m else max(1, len(vs) - 1)))
        if not 1 <= v <= len(vs):
            return _ok(f"{design} has versions 1 to {len(vs)}.", {}, 0.6)
        old = vs[v - 1]
        path = self._out_path(None, f"{re.sub(r'[^a-z0-9]+', '_', design)}_v{v}_restored.scad")
        path.write_text("// Restored by Hestia / Hephaestus from " + f"{design} v{v}\n" + old["scad"], encoding="utf-8")
        nv = self.designs.add(design, f"restore v{v}", old["desc"], [str(path)], old["scad"], old.get("volume_mm3"))
        return _ok(f"Restored {design} v{v} ({old['desc']}) as v{nv}: {path}.",
                   {"design": design, "restored": v, "version": nv, "files": [str(path)]})

    # ------------------------------------------------------------------ meshing & CFD

    def mesh(self, entities: dict, raw: str) -> dict:
        """Mesh a part, estimate the elements, or judge the convergence of several meshes.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        if re.search(r"converg|\bgci\b|richardson|grid independen|mesh independen", text, re.I):
            return self._gci(text)
        path, err = self.find_file(entities, text, ("mesh", "step"))
        if err:
            return _ok(err, {}, 0.6)
        vol = area = None
        model = path
        if path is not None and path.suffix.lower() in _KINDS["mesh"]:
            tris = geo.load(path)
            mp = geo.mass_properties(tris)
            vol, area = mp["volume"], mp["area"]
            if not geo.check(tris)["watertight"]:
                return _ok(f"{path.name} isn't watertight, so it can't be volume-meshed yet; say \"repair {path.name}\" first.", {}, 0.7)
        size = None
        m = re.search(r"(\d+(?:\.\d+)?)\s*mm\s*(?:elements?|mesh|cells?|size)|(?:element|mesh|cell) size\s*(?:of\s*)?(\d+(?:\.\d+)?)\s*mm", text, re.I)
        if m:
            size = float(m.group(1) or m.group(2))
        target = None
        m = re.search(r"([\d.]+)\s*(k|thousand|m|million)?\s*(?:elements|cells|tets)", text, re.I)
        if m and not size:
            target = float(m.group(1)) * {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6}.get((m.group(2) or "").lower(), 1)
        if vol is None:
            from .units import find_quantities
            vq = [q for q in find_quantities(text) if q.dim == "V"]
            if vq:
                vol = vq[0].value * 1e9
        if vol is None:
            if path is not None:
                return _ok(f"{path.name} is a STEP file; give me an STL of it (or install FreeCAD) to size the mesh, or I can "
                           "still write a gmsh script: say \"write a gmsh script for it with 2 mm elements\".", {}, 0.7) \
                    if not re.search(r"gmsh|script|\.geo", text, re.I) else self._gmsh(path, size or 2.0, text, None)
            return _ask("Which part? Give me an STL/STEP path, or the volume (e.g. 'mesh size for 250 cm3 at 2 mm elements').")
        s = cfd.mesh_sizing(vol, area, size, target)
        text_out = (f"{'For ' + path.name if path else 'For that volume'} ({vol / 1000:,.1f} cm³): at {s['size_mm']:.3g} mm "
                    f"expect ~{s['elements']:,.0f} tetrahedra, ~{s['nodes_linear']:,.0f} nodes linear / "
                    f"~{s['nodes_quadratic']:,.0f} quadratic (~{s['dof_quadratic'] / 1e6:.2g} M DOF, roughly "
                    f"{max(s['memory_gb'], 0.1):.1f} GB for a direct structural solve).")
        if area:
            text_out += f" About {s['surface_triangles']:,.0f} surface triangles."
        text_out += " Use at least 2-3 quadratic elements through thin walls and refine at fillets and holes; check convergence with 3 meshes."
        data = _jsonable(s)
        if path is not None and (re.search(r"gmsh|script|\.geo|mesh it|generate", text, re.I) or tc.which("gmsh", self.tool_paths)):
            g = self._gmsh(path, s["size_mm"], text, None)
            text_out += " " + g["response"]
            data.update(g["data"])
        return _ok(text_out, data)

    def _gmsh(self, path: Path, size: float, text: str, _unused) -> dict:
        """Mesh a part with Gmsh.

        Args:
            path (Path): Filesystem path to work on.
            size (float): How large it is.
            text (str): The text to work on.
            _unused: Not used; there because every tool is called in the same way.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        order = 1 if re.search(r"linear|first[- ]order|tet4|c3d4", text, re.I) else 2
        try:
            script = cfd.gmsh_script(path, size, order)
        except ValueError as exc:
            return _ok(str(exc), {}, 0.6)
        geo_path = self._out_path(path, f"{path.stem}.geo")
        geo_path.write_text(script.replace(f'Merge "{path.name}"', f'Merge "{path}"'), encoding="utf-8")
        data = {"geo": str(geo_path)}
        exe = tc.which("gmsh", self.tool_paths)
        if not exe:
            return _ok(f"Wrote the gmsh script {geo_path} (gmsh isn't installed here; run: gmsh \"{geo_path.name}\" -3).", data)
        msh = self._out_path(path, f"{path.stem}.msh")
        code, log = tc.run([exe, str(geo_path), "-3", "-o", str(msh)], geo_path.parent, self.timeout)
        m = re.findall(r"(\d+)\s+nodes\s+(\d+)\s+elements", log)
        if code == 0 and msh.exists():
            data["msh"] = str(msh)
            stats = f" ({int(m[-1][0]):,} nodes, {int(m[-1][1]):,} elements)" if m else ""
            return _ok(f"Meshed with gmsh: {msh}{stats}.", data)
        return _ok(f"gmsh failed: {log.strip()[-300:]}", data, 0.6)

    def _gci(self, text: str) -> dict:
        """Judge from results on three meshes how exact they are.

        Args:
            text (str): The text to work on.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        pairs = re.findall(r"([-\d.eE]+)\s*(?:at|with|for|on|@)\s*([\d.,]+)\s*([kKmM]|thousand|million)?\s*(cells|elements|nodes|mm)", text)
        if len(pairs) < 3:
            return _ask("Give three results with their meshes, finest first or any order, e.g. 'mesh convergence: 1.234 at "
                        "1.2M cells, 1.241 at 600k cells, 1.262 at 300k cells' (or '... at 1 mm, ... at 2 mm, ... at 4 mm').")
        vals, sizes, cells = [], [], []
        for v, n, mult, unit in pairs[:3]:
            vals.append(float(v))
            num = float(n.replace(",", "")) * {"k": 1e3, "K": 1e3, "thousand": 1e3, "m": 1e6, "M": 1e6, "million": 1e6}.get(mult or "", 1)
            (sizes if unit == "mm" else cells).append(num)
        try:
            r = cfd.gci(vals, sizes=sizes if len(sizes) == 3 else None, cells=cells if len(cells) == 3 else None)
        except (ValueError, ZeroDivisionError) as exc:
            return _ok(f"Can't compute the GCI: {exc}.", {}, 0.6)
        text_out = (f"Observed order of convergence {r['order']:.2f}; extrapolated (mesh-independent) value {r['extrapolated']:.6g}. "
                    f"GCI on the fine mesh {r['gci_fine'] * 100:.2f}% (so the fine result {r['fine']:.6g} is within about "
                    f"±{r['gci_fine'] * abs(r['fine']):.3g}), medium {r['gci_medium'] * 100:.2f}%. Asymptotic ratio "
                    f"{r['asymptotic_ratio']:.3f} (≈1 means you are in the asymptotic range).")
        if r["oscillating"]:
            text_out += " The results oscillate rather than converge monotonically; treat the GCI with caution."
        if r["gci_fine"] < 0.02:
            text_out += " Under 2%: the fine mesh is good enough for most engineering work."
        return _ok(text_out, _jsonable(r))

    def cfd_check(self, entities: dict, raw: str) -> dict:
        """Read the log of a CFD run.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        path, err = self.find_file(entities, text, ("log",))
        if err:
            return _ok(err, {}, 0.6)
        tmp = None
        if path is None:
            if "Solving for" in text or "Checking geometry" in text:
                handle, name = tempfile.mkstemp(suffix=".log")
                os.close(handle)                      # Windows can't delete a file that is still open
                tmp = Path(name)
                tmp.write_text(text, encoding="utf-8")
                path = tmp
            else:
                return _ask("Which log? Give me the path to the solver log (e.g. log.simpleFoam) or checkMesh output, or paste it.")
        try:
            content_head = path.read_text(encoding="utf-8", errors="ignore")[:20000]
            if "Checking geometry" in content_head or "checkMesh" in content_head and "Solving for" not in content_head:
                r = cfd.analyse_checkmesh(path)
                return _ok(cfd.format_checkmesh(r), _jsonable(r))
            r = cfd.analyse_log(path)
            return _ok(cfd.format_log(r), _jsonable(r))
        except (ValueError, OSError) as exc:
            return _ok(f"I couldn't analyse that log: {exc}.", {}, 0.5)
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)

    # ------------------------------------------------------------------ printing

    def print_part(self, entities: dict, raw: str) -> dict:
        """Estimate or slice a print.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        path, err = self.find_file(entities, text, ("mesh",))
        if err:
            return _ok(err, {}, 0.6)
        fil = pr.filament(text)
        if path is None:
            if fil and not re.search(r"best|which|recommend|should i", text, re.I):
                return _ok(pr.describe_filament(fil), {"filament": fil.name})
            return _ok(pr.recommend(text), {"advice": "filament"}, 0.85)
        try:
            tris = geo.load(path)
        except (geo.MeshError, OSError) as exc:
            return _ok(f"I couldn't read {path.name}: {exc}.", {}, 0.5)
        ck = geo.check(tris)
        s = pr.settings_from_text(text, self.print_base)
        m = re.search(r"(\d+(?:\.\d+)?)\s*°", text)
        if re.search(r"overhang", text, re.I) and m:
            s.overhang = float(m.group(1))
        notes = []
        if not ck["watertight"]:
            notes.append("the mesh isn't watertight, so the numbers are rough (say \"repair it\" first)")
        if re.search(r"\borient|orientation|which way|support", text, re.I):
            opts = geo.best_orientation(tris, s.overhang)
            best = opts[0]
            cur = next(o for o in opts if o["name"] == "as modelled")
            text_o = (f"Best orientation for {path.name}: {best['name']} - {best['overhang_area']:.0f} mm² of overhang "
                      f"(support ~{best['support_volume'] * 0.15 / 1000:.1f} cm³), {best['bed_contact']:.0f} mm² on the bed, "
                      f"{best['height']:.1f} mm tall. As modelled: {cur['overhang_area']:.0f} mm² overhang, "
                      f"{cur['bed_contact']:.0f} mm² on the bed.")
            data = {"orientations": _jsonable([{k: v for k, v in o.items() if k != "rotation"} for o in opts])}
            if best["name"] != "as modelled" and re.search(r"\b(?:save|rotate|write|export)\b", text, re.I):
                R = np.array(best["rotation"])
                rot = tris @ R.T
                rot = rot - np.array([rot[:, :, 0].min(), rot[:, :, 1].min(), rot[:, :, 2].min()])
                out = geo.save_stl(rot, self._out_path(path, f"{path.stem}-oriented.stl"), path.stem)
                text_o += f" Saved the rotated part as {out}."
                data["oriented"] = str(out)
                tris = rot
            if not re.search(r"\b(?:slice|gcode|g-code|estimate|time|cost|how long|filament)\b", text, re.I):
                return _ok(text_o, data)
            notes.insert(0, text_o)
        if re.search(r"\b(?:slice|gcode|g-code)\b", text, re.I):
            exe = tc.which("prusaslicer", self.tool_paths)
            if exe:
                out = self._out_path(path, f"{path.stem}.gcode")
                code, log = tc.run(pr.slicer_command(exe, path, out, s, fil, self.slicer_profile), path.parent, self.timeout)
                if code == 0 and out.exists():
                    g = pr.analyse_gcode(out, s.bed)
                    self.last["gcode"] = out
                    resp = (f"Sliced {path.name} with {Path(exe).stem} ({s.layer:g} mm layers, {s.infill * 100:.0f}% infill, "
                            f"{s.walls} walls{', ' + fil.name if fil else ''}): {out}. " + _gcode_text(g, self.print_base))
                    return _ok(" ".join(notes + [resp]), _jsonable({"gcode": str(out), **g}))
                notes.append(f"the slicer failed ({log.strip()[-200:]}); here is my own estimate instead")
            else:
                notes.append("no slicer is installed (PrusaSlicer or SuperSlicer; set engineering.tool_paths.prusaslicer "
                             "if it is somewhere unusual), so this is my own layer-by-layer estimate")
        e = pr.estimate(tris, s, fil)
        cur = "₹" if e["currency"].upper() == "INR" else e["currency"] + " "
        resp = (f"{path.name} in {e['filament']} at {s.layer:g} mm layers, {s.infill * 100:.0f}% infill, {s.walls} walls: "
                f"~{pr.fmt_time(e['time_s'])}, {e['filament_m']:.1f} m of filament ({e['mass_g']:.0f} g, ~{cur}{e['cost']:.0f}), "
                f"{e['layers']} layers" + (f", including ~{e['support_mm3'] / 1000:.1f} cm³ of support" if e["support_mm3"] > 1 else "") +
                ". Within ±25% of a slicer's figure.")
        if e["warnings"]:
            resp += " Watch out: " + "; ".join(e["warnings"]) + "."
        if not fil:
            resp += " (Assumed PLA; name the filament for its weight and settings.)"
        return _ok(" ".join(notes + [resp]) if notes else resp, _jsonable(e))

    def gcode(self, entities: dict, raw: str) -> dict:
        """Check a G-code file.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        path, err = self.find_file(entities, text, ("gcode",))
        if err:
            return _ok(err, {}, 0.6)
        if path is None:
            return _ask("Which G-code file? Give me its path.")
        try:
            g = pr.analyse_gcode(path, self.print_base.bed)
        except (ValueError, OSError) as exc:
            return _ok(f"I couldn't analyse {path.name}: {exc}.", {}, 0.5)
        return _ok(f"{path.name}: " + _gcode_text(g, self.print_base), _jsonable(g))

    # ------------------------------------------------------------------ tools

    def tools(self, entities: dict, raw: str) -> dict:
        """Say which engineering programs are there and what they allow.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        d = tc.detect(self.tool_paths)
        have = [k for k, v in d["tools"].items() if v]
        missing = [k for k, v in d["tools"].items() if not v]
        py = [k for k, v in d["python"].items() if v]
        text = ("Engineering workshop: calculators for strength, machine elements, fluids/CFD set-up and manufacturing; "
                "a 2D truss/frame FEM solver; STL/OBJ/STEP inspection and repair; part generation; mesh sizing and "
                "convergence (GCI); OpenFOAM log and checkMesh analysis; 3D-print estimates, orientation and G-code checks. ")
        text += ("External tools found: " + ", ".join(have) + ". ") if have else "No external CAD/CAE tools found. "
        if py:
            text += "Python packages: " + ", ".join(py) + ". "
        if missing:
            text += ("Optional, not installed: " + ", ".join(missing) + " (OpenSCAD renders brackets/flanges, gmsh meshes, "
                     "PrusaSlicer slices, FreeCAD converts STEP).")
        return _ok(text.strip(), {"tools": d["tools"], "python": d["python"]})


def _gcode_text(g: dict, base: pr.PrintSettings) -> str:
    """Say what a G-code file will do.

    Args:
        g (dict): What the print file holds.
        base (pr.PrintSettings): What to start from.

    Returns:
        str: The finished text.
    """
    text = (f"{pr.fmt_time(g['time_s'])} ({g['time_from']}), {g['filament_m']:.2f} m of filament"
            + (f" ({g['filament_g']:.0f} g)" if g.get("filament_g") else "") + f", {g['layers']} layers")
    if g["hotend"]:
        text += f", hotend {g['hotend']:.0f} °C"
    if g["bed"]:
        text += f", bed {g['bed']:.0f} °C"
    if g["bounds"]:
        (x0, y0, z0), (x1, y1, z1) = g["bounds"]
        text += f", printing area X {x0:.0f}-{x1:.0f} Y {y0:.0f}-{y1:.0f} up to Z {z1:.1f} mm"
    text += f", {g['retracts']:,} retractions"
    if g.get("slicer"):
        text += f"; from {g['slicer']}"
    text += "."
    if g["warnings"]:
        text += " Problems: " + "; ".join(g["warnings"]) + "."
    return text


def _scad_gear(m: float, z: int, width: float, bore: float, pa: float) -> str:
    """Write a gear as an OpenSCAD script.

    Args:
        m (float): The size of the teeth (the module) in millimetres.
        z (int): How many teeth.
        width (float): The width of the gear in millimetres.
        bore (float): The width of the hole in millimetres.
        pa (float): The angle of the teeth in degrees.

    Returns:
        str: A gear as an OpenSCAD script.
    """
    pts = geo.gear_profile(m, z, pa)
    poly = ",".join(f"[{x:.4f},{y:.4f}]" for x, y in pts)
    body = f"linear_extrude(height={width:g}) polygon(points=[{poly}]);"
    if bore:
        return f"$fn=96;\n// module {m:g}, {z} teeth, {pa:g}° pressure angle\ndifference() {{\n  {body}\n  translate([0,0,-1]) cylinder(d={bore:g}, h={width + 2:g});\n}}\n"
    return f"// module {m:g}, {z} teeth, {pa:g}° pressure angle\n{body}\n"
