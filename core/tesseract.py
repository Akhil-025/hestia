"""The program that reads text in pictures, loaded only when a picture has to be read.

``pytesseract`` brings pandas with it, some 350 MB that a day without a scan never needs.
"""
from __future__ import annotations

import logging
import os
import platform
import shutil
from typing import Any

logger = logging.getLogger(__name__)
_WINDOWS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def reader() -> Any:
    """``pytesseract``, told where the Tesseract program is.

    Returns:
        Any: The ``pytesseract`` package.
    """
    import pytesseract
    env = os.environ.get("TESSERACT_CMD")
    found = env if env and os.path.isfile(env) else shutil.which("tesseract") or (_WINDOWS if platform.system() == "Windows" and os.path.isfile(_WINDOWS) else None)
    inner = getattr(pytesseract, "pytesseract", None)
    if found and inner is not None:
        inner.tesseract_cmd = found
    elif not found:
        logger.warning("Tesseract not found, so text in pictures can't be read. Install Tesseract or set the TESSERACT_CMD environment variable.")
    return pytesseract
