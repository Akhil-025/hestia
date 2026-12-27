"""
modules/athena/pdf_processor.py

PDF text extraction (with OCR fallback) and semantic chunking.
Fixed for Hestia integration: config import is now relative.
"""

import io
import logging
import os
import platform
import re
import shutil
from typing import Any, Dict, List, Optional

import fitz  # pymupdf
import numpy as np
from PIL import Image
from modules.athena.vision import VisionModel
from modules.athena.config import get_config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OCR_FAILED_MARKER = "[OCR_FAILED_PAGE]"

SUPPORTED_EXTENSIONS = frozenset({
    ".pdf", ".docx", ".pptx", ".txt", ".md", ".epub",
})

_OCR_DPI                    = 300
_BLANK_PAGE_STD_THRESHOLD   = 2.0
_MIN_OCR_WORDS              = 5
_MIN_TEXT_CHARS_FOR_DIGITAL = 200

_MIN_PARAGRAPH_CHARS = 20
_MAX_HEADING_CHARS  = 120


# ---------------------------------------------------------------------------
# Tesseract configuration
# ---------------------------------------------------------------------------

def _configure_tesseract() -> None:
    """Find the program that reads text in pictures."""
    import pytesseract

    env_path = os.environ.get("TESSERACT_CMD")
    if env_path and os.path.isfile(env_path):
        pytesseract.pytesseract.tesseract_cmd = env_path
        return

    found = shutil.which("tesseract")
    if found:
        pytesseract.pytesseract.tesseract_cmd = found
        return

    if platform.system() == "Windows":
        win_default = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.path.isfile(win_default):
            pytesseract.pytesseract.tesseract_cmd = win_default
            return

    logger.warning(
        "Tesseract not found — OCR will fail. "
        "Install Tesseract or set the TESSERACT_CMD environment variable."
    )


try:
    _configure_tesseract()
except Exception:
    logging.getLogger(__name__).debug("ignored error in <module>", exc_info=True)


# ---------------------------------------------------------------------------
# PDFProcessor
# ---------------------------------------------------------------------------

class PDFProcessor:

    """PDF processor."""
    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> None:
        """Initialise the ``PDFProcessor``.

        Args:
            chunk_size (Optional[int]): How long a passage is, in characters. Optional.
            chunk_overlap (Optional[int]): How much two passages share, in characters. Optional.
        """
        import torch

        config = get_config()
        self.chunk_size: int    = chunk_size    or config.chunk_size
        self.chunk_overlap: int = chunk_overlap or config.chunk_overlap
        self.use_gpu: bool      = torch.cuda.is_available()
        if self.use_gpu:
            torch.cuda.set_device(0)
        self._ocr_reader: Any   = None
        self.vision_model: VisionModel = VisionModel()

        logger.info(
            "PDFProcessor: chunk_size=%d, overlap=%d, GPU=%s",
            self.chunk_size, self.chunk_overlap, self.use_gpu,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_text_from_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        """Read a PDF's text; pages without any are read as pictures.

        Args:
            file_path (str): Path of the file to work on.

        Returns:
            List[Dict[str, Any]]: The parsed text from pdf.
        """
        pages = self._extract_pymupdf(file_path)
        has_digital_text = any(
            len(p["text"]) > _MIN_TEXT_CHARS_FOR_DIGITAL for p in pages
        )
        if not has_digital_text:
            try:
                pages = self._extract_ocr(file_path)
            except Exception:
                logger.warning("OCR failed for %s — using sparse digital text", file_path)
        return pages

    def process_pdf(
        self, file_path: str,
        chunk_size: Optional[int] = None, chunk_overlap: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Read a PDF and cut it into passages.

        Args:
            file_path (str): Path of the file to work on.
            chunk_size (Optional[int]): How long a passage is, in characters. Optional.
            chunk_overlap (Optional[int]): How much two passages share, in characters. Optional.

        Returns:
            List[Dict[str, Any]]: A PDF and cut it into passages.
        """
        pages = self.extract_text_from_pdf(file_path)
        all_chunks: List[Dict[str, Any]] = []

        for page in pages:
            if page["text"] == OCR_FAILED_MARKER:
                continue
            chunks = self.semantic_chunking(
                page["text"], chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            for idx, chunk_text in enumerate(chunks, start=1):
                if len(chunk_text.strip()) < 20:
                    continue
                all_chunks.append({
                    "text":         chunk_text,
                    "file_name":    page["file_name"],
                    "file_path":    page["file_path"],
                    "page_number":  page["page_number"],
                    "chunk_number": idx,
                    "total_chunks": len(chunks),
                    "total_pages":  page["total_pages"],
                })

        # Tables and figure captions as their own chunks.
        all_chunks.extend(self._structured_chunks(file_path))

        logger.info("Created %d chunks for %s", len(all_chunks), os.path.basename(file_path))
        return all_chunks

    @staticmethod
    def _structured_chunks(file_path: str) -> List[Dict[str, Any]]:
        """Table/figure chunks for *file_path*; [] if disabled or anything goes wrong.

        Args:
            file_path (str): Where the file is.

        Returns:
            List[Dict[str, Any]]: The entries, each a ``Dict``.
        """
        cfg = get_config()
        want_tables = getattr(cfg, "extract_tables", True)
        want_figures = getattr(cfg, "index_figure_captions", True)
        if not (want_tables or want_figures):
            return []
        try:
            from modules.athena.pdf_structures import extract_structures
            return extract_structures(
                file_path, extract_tables=want_tables, index_figures=want_figures,
                max_pages=getattr(cfg, "max_structure_pages", 300),
            )
        except Exception:
            logger.warning("Table/figure extraction failed for %s; continuing without it.",
                           os.path.basename(file_path), exc_info=True)
            return []

    # ------------------------------------------------------------------
    # Extraction backends
    # ------------------------------------------------------------------

    def _extract_pymupdf(self, file_path: str) -> List[Dict[str, Any]]:
        """Read the text that is stored in a PDF.

        Args:
            file_path (str): Path of the file to work on.

        Returns:
            List[Dict[str, Any]]: The parsed pymupdf.
        """
        pages: List[Dict[str, Any]] = []
        with fitz.open(file_path) as doc:
            total = len(doc)
            for i, page in enumerate(doc, start=1):
                text = self.clean_text(page.get_text("text") or "")
                if text:
                    pages.append(self._make_page(text, i, file_path, total))
        return pages

    def _extract_ocr(self, file_path: str) -> List[Dict[str, Any]]:
        """Read the pages of a scanned PDF as pictures.

        Args:
            file_path (str): Path of the file to work on.

        Returns:
            List[Dict[str, Any]]: The parsed ocr.
        """
        pages: List[Dict[str, Any]] = []
        # Language is decided once per document (first non-blank
        # page); reset so a previous document's language never leaks in.
        self._ocr_lang = None
        with fitz.open(file_path) as doc:
            total = len(doc)
            for i, page in enumerate(doc, start=1):
                pix = page.get_pixmap(dpi=_OCR_DPI)
                pil_img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")

                img_np = np.array(pil_img)
                img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-5)
                img_np = (img_np * 255).astype("uint8")
                img_np = (img_np > 150).astype("uint8") * 255
                pil_img = Image.fromarray(img_np)

                if self._is_blank_page(pil_img):
                    continue

                if self._ocr_lang is None:
                    self._ocr_lang = self._pick_ocr_language(pil_img)

                cleaned = self._tesseract_ocr(pil_img)

                if self.use_gpu:
                    gpu_text = self._easyocr_fallback(pil_img, page_number=i)
                    if gpu_text:
                        cleaned = gpu_text

                vision_text = self._vision_describe(pil_img)
                combined = cleaned + "\n\n[VISUAL]\n" + vision_text
                pages.append(self._make_page(combined, i, file_path, total))

                logger.debug("[OCR] Page %d: %s", i, cleaned[:200])

        return pages

    def _pick_ocr_language(self, image: Image.Image) -> str:
        """Auto-detect the document language unless disabled in config.

        Args:
            image (Image.Image): The image to work on.

        Returns:
            str: The text.
        """
        from modules.athena.ocr_language import DEFAULT_LANG, auto_ocr_language

        if not getattr(get_config(), "ocr_auto_language", True):
            return DEFAULT_LANG
        lang = auto_ocr_language(self._tesseract_text, image)
        if lang != DEFAULT_LANG:
            logger.info("OCR language auto-detected: %s", lang)
        return lang

    def _tesseract_text(self, image: Image.Image, lang: str) -> str:
        """Raw Tesseract call for *lang*; raises on failure (callers decide how to cope).

        Args:
            image (Image.Image): The image to work on.
            lang (str): The language, as a short code.

        Returns:
            str: Raw Tesseract call for *lang*; raises on failure (callers decide how to cope).
        """
        import pytesseract

        return pytesseract.image_to_string(image, config=f"--oem 3 --psm 4 -l {lang}")

    def _tesseract_ocr(self, image: Image.Image) -> str:
        """Read a picture's text with Tesseract.

        Args:
            image (Image.Image): The image to work on.

        Returns:
            str: A picture's text with Tesseract.
        """
        try:
            lang = getattr(self, "_ocr_lang", None) or "eng"
            return self.clean_text(self._tesseract_text(image, lang))
        except Exception:
            logger.debug("Tesseract failed", exc_info=True)
            return ""

    def _easyocr_fallback(self, image: Image.Image, page_number: int) -> str:
        """Read a picture's text with EasyOCR when Tesseract can't.

        Args:
            image (Image.Image): The image to work on.
            page_number (int): The number of the page.

        Returns:
            str: A picture's text with EasyOCR when Tesseract can't.
        """
        if self._ocr_reader is None:
            import easyocr
            logger.info("Loading EasyOCR on GPU …")
            self._ocr_reader = easyocr.Reader(["en"], gpu=True)
        try:
            img_np = np.array(image)
            results = self._ocr_reader.readtext(img_np, detail=0, batch_size=8)
            return self.clean_text(" ".join(results))
        except Exception:
            logger.warning("EasyOCR failed on page %d", page_number, exc_info=True)
            return ""
    
    def _vision_describe(self, image):
        """Have a vision model describe a page that holds no text.

        Args:
            image: The image to work on.

        Returns:
            The description.
        """
        try:
            return self.vision_model.describe(image)
        except Exception:
            return ""

    # ------------------------------------------------------------------
    # Text cleaning & chunking
    # ------------------------------------------------------------------

    @staticmethod
    def clean_text(text: str) -> str:
        """Remove addresses, odd characters and needless spaces.

        Args:
            text (str): The text to work on.

        Returns:
            str: The cleaned text.
        """
        if not text:
            return ""
        text = re.sub(r"https?://\S+", " ", text)
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def semantic_chunking(
        self, text: str, chunk_size: Optional[int] = None, chunk_overlap: Optional[int] = None,
    ) -> List[str]:
        """Split *text* into semantically-grouped chunks around headings.

        *chunk_size*/*chunk_overlap* override the instance defaults for
        this call only (a caller resolves a per-document-
        type value via `AthenaConfig.chunk_config_by_type` and passes it
        here, rather than every document in the whole index sharing one
        global chunk size).

        Args:
            text (str): The text.
            chunk_size (Optional[int]): How long a passage is, in characters. Optional.
            chunk_overlap (Optional[int]): How much two passages share, in characters. Optional.

        Returns:
            List[str]: The parts.
        """
        size = chunk_size if chunk_size is not None else self.chunk_size
        overlap = chunk_overlap if chunk_overlap is not None else self.chunk_overlap

        heading_re = re.compile(
            r"^(?:[A-Z][A-Z\s]{3,}"
            r"|(?:\d+\.)+\s+\w"
            r"|[IVXLC]+\.\s+\w"
            r").{0,80}$",
            re.MULTILINE,
        )

        sentences = re.split(r'[.?!]\s+', text)

        lines = [s.strip() for s in sentences if len(s.strip()) > 20]

        paragraphs = []
        buffer = ""

        for line in lines:
            TARGET_SIZE = 300

            if len(buffer) < TARGET_SIZE:
                buffer += " " + line
            else:
                paragraphs.append(buffer.strip())
                buffer = line

        if buffer:
            paragraphs.append(buffer.strip())

        chunks: List[str] = []
        current_chunk     = ""
        current_heading   = ""

        for para in paragraphs:
            if heading_re.match(para) and len(para) < _MAX_HEADING_CHARS:
                current_heading = para
                continue

            candidate = f"{current_heading}\n{para}" if current_heading else para

            if not current_chunk:
                current_chunk = candidate
            elif len(current_chunk) + len(candidate) < size:
                current_chunk += "\n\n" + candidate
            else:
                chunks.append(current_chunk.strip())
                # Carry forward up to `overlap` characters from the END of
                # the chunk just closed, not the whole last paragraph
                # unconditionally — this is what makes chunk_overlap an
                # actual, tunable number rather than dead config (it was
                # previously stored on the instance and never read
                # anywhere in this method).
                tail = current_chunk[-overlap:].strip() if overlap > 0 else ""
                current_chunk = (
                    f"{current_heading}\n{tail}\n\n{candidate}"
                    if current_heading and tail
                    else f"{tail}\n\n{candidate}" if tail
                    else candidate
                )

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_page(text: str, page_number: int, file_path: str, total_pages: int) -> Dict[str, Any]:
        """Build a page.

        Args:
            text (str): The text to work on.
            page_number (int): The number of the page.
            file_path (str): Path of the file to work on.
            total_pages (int): How many pages there are.

        Returns:
            Dict[str, Any]: A dictionary with ``text``, ``page_number``, ``file_name``,
                ``file_path`` and ``total_pages``.
        """
        return {
            "text":        text,
            "page_number": page_number,
            "file_name":   os.path.basename(file_path),
            "file_path":   file_path,
            "total_pages": total_pages,
        }

    @staticmethod
    def _is_blank_page(pil_img: Image.Image) -> bool:
        """Return whether blank page.

        Args:
            pil_img (Image.Image): The page as a picture.

        Returns:
            bool: True if blank page, otherwise False.
        """
        return float(np.array(pil_img).std()) < _BLANK_PAGE_STD_THRESHOLD


# ---------------------------------------------------------------------------
# File-discovery utilities
# ---------------------------------------------------------------------------

def get_supported_files(data_dir: Optional[str] = None) -> List[Dict[str, str]]:
    """List the files of a folder that can be read.

    Args:
        data_dir (Optional[str]): Path of the data folder. Optional.

    Returns:
        List[Dict[str, str]]: The files of a folder that can be read.
    """
    if data_dir is None:
        data_dir = str(get_config().data_dir)

    if not os.path.exists(data_dir):
        os.makedirs(data_dir, exist_ok=True)
        logger.warning("Created data directory: %s", data_dir)
        return []

    files: List[Dict[str, str]] = []
    for root, _, filenames in os.walk(data_dir):
        for fname in filenames:
            if os.path.splitext(fname)[1].lower() not in SUPPORTED_EXTENSIONS:
                continue
            full = os.path.join(root, fname)
            rel  = os.path.relpath(full, data_dir)
            parts = rel.split(os.sep)
            files.append({
                "full_path":     full,
                "file_name":     fname,
                "subject":       parts[0] if len(parts) > 1 else "Unknown",
                "module":        parts[1] if len(parts) > 2 else "General",
                "relative_path": rel,
            })

    logger.info("Found %d supported files in %s", len(files), data_dir)
    return files





def get_organization_structure(data_dir: Optional[str] = None) -> Dict[str, Dict[str, List[str]]]:
    """Group a folder's files by subject and module.

    Args:
        data_dir (Optional[str]): Path of the data folder. Optional.

    Returns:
        Dict[str, Dict[str, List[str]]]: What was collected, with ``str`` keys.
    """
    if data_dir is None:
        data_dir = str(get_config().data_dir)

    files = get_supported_files(data_dir)
    structure: Dict[str, Dict[str, List[str]]] = {}
    for f in files:
        structure.setdefault(f["subject"], {}).setdefault(f["module"], []).append(f["file_name"])
    return structure