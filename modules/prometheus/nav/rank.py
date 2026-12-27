"""
modules/prometheus/nav/rank.py

Shared text ranking (BM25, stemming, term extraction) now lives in ``core/text_rank.py``, because several modules use it and modules may
not import each other. This name is kept so existing imports keep working; it is the same module object.
"""
import sys as _sys

import core.text_rank as _shared

_sys.modules[__name__] = _shared
