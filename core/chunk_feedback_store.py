"""
core/chunk_feedback_store.py

Retrieval feedback belongs to Athena's library, so the store lives in ``modules/athena/feedback_store.py``. This name is kept so existing imports keep working; it is the same module object.
"""
import sys as _sys

import modules.athena.feedback_store as _moved

_sys.modules[__name__] = _moved
