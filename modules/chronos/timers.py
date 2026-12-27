"""
modules/chronos/timers.py

Timers, stopwatches and countdowns now live in ``core/timers.py``, because the kitchen (Demeter) has timers too and modules may
not import each other. This name is kept so existing imports keep working; it is the same module object.
"""
import sys as _sys

import core.timers as _shared

_sys.modules[__name__] = _shared
