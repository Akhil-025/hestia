"""
Text in photos: screenshots, documents, whiteboards, signs, receipts, slides, labels.

Tesseract (via pytesseract, if both are installed) reads the text locally and fast; otherwise the vision model is asked
to transcribe it. The text is stored with the photo, so "the photo of the whiteboard that says deadline" or "the
screenshot with the error message" is found by search.
"""
from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

TEXTUAL = re.compile(r"\b(?:screenshot|screen|document|page|paper|text|sign|signboard|receipt|bill|invoice|whiteboard|"
                     r"blackboard|chalkboard|notes?|handwrit\w*|poster|banner|label|menu|slide|presentation|book|letter|"
                     r"certificate|form|ticket|card|chart|diagram|table|spreadsheet|code|terminal|error|notice|billboard|"
                     r"newspaper|magazine|packag\w*|board)\b", re.I)


def tesseract_available() -> bool:
    """Return the tesseract available.

    Returns:
        bool: True if so, otherwise False.
    """
    try:
        import pytesseract
    except ImportError:
        return False
    if shutil.which("tesseract"):
        return True
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def looks_textual(caption: str = "", tags: str = "", path: str = "") -> bool:
    """Return whether it looks textual.

    Args:
        caption (str): The caption. Defaults to ``''``.
        tags (str): Tags to attach. Defaults to ``''``.
        path (str): Filesystem path to work on. Defaults to ``''``.

    Returns:
        bool: True if so, otherwise False.
    """
    name = Path(path).name.lower() if path else ""
    return bool(TEXTUAL.search(f"{caption} {tags}")) or bool(re.search(r"screenshot|screen ?shot|scan|whatsapp image|img-\d+-wa", name))


def clean(text: str) -> str:
    """Clean.

    Args:
        text (str): The text to work on.

    Returns:
        str: The cleaned value.
    """
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in (text or "").splitlines()]
    lines = [ln for ln in lines if ln and sum(ch.isalnum() for ch in ln) >= max(2, len(ln) // 4)]
    out = "\n".join(lines).strip()
    return "" if out.upper() in ("NONE", "NO TEXT", "NO TEXT.") else out


def tesseract_text(path: str, lang: str = "eng") -> str:
    """Return the tesseract text.

    Args:
        path (str): Filesystem path to work on.
        lang (str): Language code. Defaults to ``'eng'``.

    Returns:
        str: The tesseract text.
    """
    import pytesseract
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("L")
        if im.width < 1200:
            f = 1200 / max(1, im.width)
            im = im.resize((int(im.width * f), int(im.height * f)))
        im = ImageOps.autocontrast(im)
        return clean(pytesseract.image_to_string(im, lang=lang, config="--psm 3"))


VISION_PROMPT = ("Transcribe all readable text in this image exactly as written, line by line, keeping numbers and "
                 "punctuation. Do not describe the image. If there is no readable text, reply NONE.")


def read_text(path: str, vision: Optional[Callable[[str, str], str]] = None, lang: str = "eng") -> tuple[str, str]:
    """(text, engine) where engine is 'tesseract', 'vision' or ''.

    Args:
        path (str): Filesystem path to work on.
        vision (Optional[Callable[[str, str], str]]): The vision. Optional.
        lang (str): Language code. Defaults to ``'eng'``.

    Returns:
        tuple[str, str]: The text.
    """
    if tesseract_available():
        try:
            t = tesseract_text(path, lang)
            if t:
                return t, "tesseract"
        except Exception:
            logger.info("tesseract failed on %s", path, exc_info=True)
    if vision is not None:
        try:
            t = clean(vision(path, VISION_PROMPT) or "")
            if t:
                return t, "vision"
        except Exception:
            logger.info("vision OCR failed on %s", path, exc_info=True)
    return "", ""


_RECEIPT_TOTAL = re.compile(r"\b(?:grand\s+total|total|amount\s+due|net\s+amount|balance\s+due)\b[^\n\d]{0,20}\d", re.I)


def looks_like_receipt(text: str) -> bool:
    """Return whether OCR text reads like a receipt or bill (a "Total" line with an amount).

    Args:
        text (str): Text read from an image.

    Returns:
        bool: True if so, otherwise False.
    """
    return bool(text) and bool(_RECEIPT_TOTAL.search(text))
