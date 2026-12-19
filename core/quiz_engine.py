"""
core/quiz_engine.py

Quizzes are part of Mnemosyne's learning loop, so the engine lives in ``modules/mnemosyne/quiz_engine.py``. This name is kept so existing imports keep working; it is the same module object.
"""
import sys as _sys

import modules.mnemosyne.quiz_engine as _moved

_sys.modules[__name__] = _moved
