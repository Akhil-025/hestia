"""Hephaestus' engineering workshop: mechanical design, FEM, CFD set-up, CAD files, manufacturing and 3D printing."""
from . import calcs_mech, calcs_fluids, calcs_fuelcell, calcs_mfg  # noqa: F401  (registers the calculators)
from .core import REGISTRY, solve  # noqa: F401
