"""
modules/mnemosyne/dates.py

Shared date-range parsing now lives in ``core/dates.py``, because several modules use it and modules may
not import each other. This name is kept so existing imports keep working; it is the same module object.
"""
import sys as _sys

import core.dates as _shared

_sys.modules[__name__] = _shared
