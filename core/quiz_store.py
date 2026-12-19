"""
core/quiz_store.py

Quiz questions and attempts are learning state, which Mnemosyne owns, so the store lives in ``modules/mnemosyne/quiz_store.py``. This name is kept so existing imports keep working; it is the same module object.
"""
import sys as _sys

import modules.mnemosyne.quiz_store as _moved

_sys.modules[__name__] = _moved
