"""
Deterministic routing for engineering requests, used by the NLU before any model call (and so with Ollama down).
Conservative by design: it only answers when the signal is unmistakable - a CAD/G-code/solver-log file, a structure
written as nodes and members, a unit conversion between engineering units, or a calculator keyword together with a
number carrying an engineering unit. Everything else returns None and goes through the normal NLU.
"""
from __future__ import annotations

import re
from typing import Optional

_FILE = re.compile(r"\.(stl|obj|3mf|step|stp|iges|igs|gcode|gco|bgcode)\b|\blog\.\w*foam\w*\b|\bcheckmesh\b", re.I)
_ENG_DIMS = {"L", "A", "V", "L4", "F", "Fl", "P", "E", "W", "Vel", "D", "Q", "mu", "nu", "rpm", "temp", "kth", "h", "mflow", "Acc"}


def classify(text: str) -> Optional[str]:
    """Recognise an engineering request by its words, files and units.

    Args:
        text (str): The text to work on.

    Returns:
        Optional[str]: An engineering request by its words. None when there is nothing to give.
    """
    t = (text or "").strip()
    if len(t) < 6 or re.match(r"(?:show|give me|search with) (?:the |me the )?scores\b", t, re.I):       # that is about finding documents
        return None
    low = t.lower()
    if re.search(r"\b(?:nodes?|joints?)\s*(?:[:=]|\s[a-z]\d? -?\d)", low) and re.search(r"\b(?:members?|elements?|bars?)\s*(?:[:=]|\s[a-z]\d?\s?-\s?[a-z])", low):
        return "hephaestus_fem_solve"
    m = _FILE.search(t)
    if m:
        ext = (m.group(1) or "").lower()
        if ext in ("gcode", "gco", "bgcode"):
            return "hephaestus_gcode_check"
        if not ext:
            return "hephaestus_cfd_check"
        if re.search(r"\bprint|filament|slice|slicing|layer|infill|orient|support|nozzle", low):
            return "hephaestus_print_part"
        if re.search(r"\bmesh(?:ing)?\b(?! check)|elements|gmsh|tetra|\bfea\b|\bfem\b", low) and not re.search(r"\b(?:check|repair|fix)\b", low):
            return "hephaestus_mesh_part"
        return "hephaestus_cad_inspect"
    if re.search(r"\b(?:did|has|is) (?:my|the) (?:simulation|cfd|run|solver|case)\b.*\b(?:converge|diverge|crash)", low) or \
            re.search(r"\bsolving for \w+, initial residual\b", low):
        return "hephaestus_cfd_check"
    if re.search(r"\b(?:make|create|generate|model|design|draw)\b.{0,30}\b(?:gear|spacer|washer|bushing|flange|bracket|"
                 r"standoff|sleeve)\b", low) and re.search(r"\d", low):
        return "hephaestus_cad_generate"
    from .units import convert, find_quantities
    if re.search(r"\b(?:to|in|into|as)\s+\S+(?:\s\S+)?\s*\??$", low):
        try:
            if convert(t):
                return "hephaestus_unit_convert"
        except ValueError:
            if re.search(r"\bconvert\b", low):
                return "hephaestus_unit_convert"
    qs = [q for q in find_quantities(t) if q.dim in _ENG_DIMS]
    from . import core
    calc = core.detect(t)
    if calc is None:
        return None
    hits = sum(1 for k in calc.keys if re.search(k, t, re.I))
    if not qs and hits < 2 and calc.name not in ("threads", "fits", "stackup", "gdt", "roughness"):
        return None
    strong = {"threads": r"\bM\d+(?:\.\d+)?\b|#\d+-\d+|\b\d+/\d+-\d+\b",
              "fits": r"\b[A-Z]{1,2}\d{1,2}\s*/\s*[a-z]{1,2}\d{1,2}\b|\bIT\s?\d{1,2}\b",
              "stackup": r"±|\+/-", "gdt": r".", "roughness": r"\d"}
    if calc.name in strong and re.search(strong[calc.name], t):
        return {"mech": "hephaestus_eng_calc", "fluids": "hephaestus_fluids_calc", "mfg": "hephaestus_mfg_calc"}[calc.domain]
    if qs or hits >= 2:
        return {"mech": "hephaestus_eng_calc", "fluids": "hephaestus_fluids_calc", "mfg": "hephaestus_mfg_calc"}[calc.domain]
    return None
