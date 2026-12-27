"""
core/image_formats.py

Lets Pillow open HEIC/HEIF photos (what iPhones save) when ``pillow-heif`` is
installed. Call ``enable_heic()`` before ``Image.open``; it is cheap to repeat.
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

HEIC_EXTENSIONS = frozenset({".heic", ".heif"})
_enabled: Optional[bool] = None


def enable_heic() -> bool:
    """Register the HEIC reader with Pillow once.

    Returns:
        bool: Whether HEIC photos can be opened.
    """
    global _enabled
    if _enabled is None:
        try:
            from pillow_heif import register_heif_opener
            register_heif_opener()
            _enabled = True
        except Exception:
            logger.info("HEIC photos can't be read: run `pip install pillow-heif` to add support.")
            _enabled = False
    return _enabled
