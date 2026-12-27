"""
modules/athena/config.py

Self-contained config for Athena when running inside Hestia.
No external config.json required — all defaults are sensible.
Override any value by passing kwargs to AthenaConfig().
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Root of the Athena module (modules/athena/)
_MODULE_DIR = Path(__file__).parent

# Hestia project root (two levels up: modules/athena → modules → hestia/)
_PROJECT_ROOT = _MODULE_DIR.parent.parent


@dataclass
class AthenaConfig:
    """── Storage ────────────────────────────────────────────────────────────── ChromaDB lives inside
    Hestia's data folder, not Athena's old location.
    """
    chroma_persist_dir: str = str(_PROJECT_ROOT / "data" / "athena" / "chroma_db")
    data_dir: str           = str(_PROJECT_ROOT / "data" / "athena" / "documents")
    cache_dir: str          = str(_PROJECT_ROOT / "data" / "athena" / "cache")

    # ── Embedding ────────────────────────────────────────────────────────────
    embedding_model: str  = "all-MiniLM-L6-v2"
    embed_batch_size: int = 32

    # ── Chunking ─────────────────────────────────────────────────────────────
    # Global fallback, used for any extension not in chunk_config_by_type
    # below (or when a caller doesn't ask for a type-specific value).
    chunk_size: int    = 1000
    chunk_overlap: int = 200

    # A dense academic PDF and a one-page markdown note
    # shouldn't chunk the same way. Keyed by file extension (lowercase,
    # with the leading dot); values are (chunk_size, chunk_overlap) in
    # characters. An extension not listed here falls back to the plain
    # chunk_size/chunk_overlap fields above — see
    # MergedLocalRAG._resolve_chunk_config, the single place that does
    # that lookup+fallback so it's not duplicated per call site.
    chunk_config_by_type: dict[str, tuple[int, int]] = field(default_factory=lambda: {
        ".pdf": (1200, 200),   # dense academic content; larger context per chunk
        ".docx": (1000, 150),
        ".epub": (1000, 150),
        ".txt": (600, 80),
        ".md": (600, 80),
        ".pptx": (500, 60),    # short bullet-point text per slide
    })

    # ── OCR ──────────────────────────────────────────────────────────────────
    # Detect each scanned document's language and OCR with the
    # matching installed Tesseract pack (falls back to English). Set False to
    # always use English, the earlier behaviour.
    ocr_auto_language: bool = True

    # ── PDF structure ─────────────────────────────────────
    # Index tables as labelled-row chunks and figure captions as their own
    # chunks. Turning either off skips that extraction on the next ingest.
    extract_tables: bool = True
    index_figure_captions: bool = True
    max_structure_pages: int = 300      # bounds ingest time on huge PDFs

    # ── Retrieval ────────────────────────────────────────────────────────────
    default_search_results: int = 10
    max_chunks_local: int       = 5
    max_chunks_cloud: int       = 3
    enable_bm25: bool           = True

    # Local answers are written from up to answer_max_sources passages (answer_max_chars in total, whole
    # sentences, same-page chunks merged) with an 8k-token context, and every cited sentence is checked against its
    # passage. False restores the old short prompt.
    grounded_answers: bool  = True
    answer_max_chars: int   = 9000
    answer_max_sources: int = 8
    semantic_weight: float      = 0.7   # 0.0 = pure BM25, 1.0 = pure semantic

    def __post_init__(self) -> None:
        """Ensure all directories exist at startup."""
        for attr in ("chroma_persist_dir", "data_dir", "cache_dir"):
            Path(getattr(self, attr)).mkdir(parents=True, exist_ok=True)


# ── Paths helper (used by llm_cache.py) ──────────────────────────────────────
class _Paths:
    """The folders that Athena uses."""
    def __init__(self, cfg: AthenaConfig) -> None:
        """Initialise the ``_Paths``.

        Args:
            cfg (AthenaConfig): Configuration mapping.
        """
        self._cfg = cfg

    @property
    def CACHE_DIR(self) -> Path:
        """The folder for remembered answers.

        Returns:
            Path: The folder for remembered answers.
        """
        return Path(get_config().cache_dir)


# ── Module-level singletons ───────────────────────────────────────────────────
_config: AthenaConfig | None = None


def get_config() -> AthenaConfig:
    """Return the module-level AthenaConfig singleton.

    Returns:
        AthenaConfig: The module-level AthenaConfig singleton.
    """
    global _config
    if _config is None:
        _config = AthenaConfig()
    return _config


def set_config(cfg: AthenaConfig) -> None:
    """Replace the singleton (useful for testing or custom paths).

    Args:
        cfg (AthenaConfig): Configuration mapping.
    """
    global _config
    _config = cfg


# Singleton paths object — matches the old `from config import paths` usage
paths = _Paths(get_config())
