"""
modules/hephaestus/mech/units.py

Shared unit and quantity parsing now lives in ``core/units.py``, because several modules use it and modules may
not import each other. This name is kept so existing imports keep working; it is the same module object.
"""
import sys as _sys

import core.units as _shared

_sys.modules[__name__] = _shared
