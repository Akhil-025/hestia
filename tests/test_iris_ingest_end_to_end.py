"""Iris ingestion end to end: DuplicateDetector.find_duplicates had lost its `def` line, so every ingest raised
AttributeError and was counted as an error. These tests drive the real FileIngestor over real image files."""
import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from modules.iris.config import IrisConfig  # noqa: E402
from modules.iris.db import IrisDB  # noqa: E402
from modules.iris.ingestion import DuplicateDetector, FileIngestor  # noqa: E402

PIL = pytest.importorskip("PIL.Image")


def _cfg(tmp_path):
    """Return the cfg.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.

    Returns:
        The cfg.
    """
    return IrisConfig(db_path=str(tmp_path / "iris.db"), source_dir=str(tmp_path / "photos"),
                      output_dir=str(tmp_path / "out"), cache_dir=str(tmp_path / "cache"),
                      chroma_dir=str(tmp_path / "chroma"))


def _photo(path, colour, size=(64, 48), pattern="stripes"):
    """Return the photo.

    Args:
        path: Filesystem path to work on.
        colour: The colour.
        size: The size. Defaults to ``(64, 48)``.
        pattern (str): Pattern to match. Defaults to ``'stripes'``.

    Returns:
        The photo.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    img = PIL.new("RGB", size, colour)
    w, h = size
    for x in range(w):
        for y in range(h):
            on = (x // 8) % 2 == 0 if pattern == "stripes" else (x < w // 2) == (y < h // 2)
            if on:
                img.putpixel((x, y), (255 - colour[0], 255 - colour[1], 255 - colour[2]))
    img.save(path)
    return path


def test_the_detector_has_find_duplicates():
    """Check that the detector has find duplicates."""
    assert asyncio.iscoroutinefunction(DuplicateDetector.find_duplicates)


def test_a_folder_of_new_photos_is_ingested(tmp_path):
    """Check that a folder of new photos is ingested.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    cfg = _cfg(tmp_path)
    _photo(tmp_path / "photos" / "a.png", (200, 30, 30))
    _photo(tmp_path / "photos" / "b.png", (30, 30, 200), size=(80, 80), pattern="quadrants")
    ing = FileIngestor(cfg, IrisDB(cfg.db_path))
    stats = asyncio.run(ing.process_directory(tmp_path / "photos"))
    assert stats["errors"] == 0, stats
    assert stats["ingested"] == 2


def test_an_exact_copy_is_skipped_as_a_duplicate(tmp_path):
    """Check that an exact copy is skipped as a duplicate.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    cfg = _cfg(tmp_path)
    a = _photo(tmp_path / "photos" / "a.png", (200, 30, 30))
    db = IrisDB(cfg.db_path)
    asyncio.run(FileIngestor(cfg, db).process_directory(tmp_path / "photos"))
    (tmp_path / "more").mkdir()
    (tmp_path / "more" / "copy.png").write_bytes(a.read_bytes())
    stats = asyncio.run(FileIngestor(cfg, db).process_directory(tmp_path / "more"))
    assert stats["errors"] == 0 and stats["ingested"] == 0 and stats["duplicates_skipped"] == 1


def test_find_duplicates_orders_path_hash_then_perceptual(tmp_path):
    """Check that it find duplicates orders path hash then perceptual.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    db = IrisDB(str(tmp_path / "iris.db"))
    from pathlib import Path
    old, new = Path("/p/a.jpg"), Path("/p/new.jpg")                      # stored as str(Path), with backslashes on Windows
    db.insert_file(str(old), "hashA", perceptual_hash="ffff0000ffff0000", file_size=1, file_type="image",
                   mime_type="image/jpeg")
    det = DuplicateDetector(db, perceptual_hash_threshold=12)
    assert asyncio.run(det.find_duplicates(old, "zzz")) == [(0, str(old), 1.0)]
    assert asyncio.run(det.find_duplicates(new, "hashA")) == [(0, str(new), 1.0)]
    assert asyncio.run(det.find_duplicates(new, "other", None)) == []


def test_athena_keeps_same_named_files_in_different_folders_apart():
    """local_rag.py had two list_document_sources methods; the older one (keyed on file name + subject) silently
    replaced the newer one (keyed on path), merging different files that share a name."""
    import inspect
    from modules.athena.local_rag import MergedLocalRAG as LocalRAG
    src = inspect.getsource(LocalRAG)
    assert src.count("def list_document_sources(") == 1

    class _Coll:
        """Coll."""
        def get(self, include=None, where=None):
            """Stand-in for ``get`` used by this test.

            Args:
                include: Whether to include. Optional.
                where: The where. Optional.

            Returns:
                The requested value.
            """
            return {"metadatas": [
                {"file_name": "notes.pdf", "file_path": "/a/notes.pdf", "subject": "x"},
                {"file_name": "notes.pdf", "file_path": "/b/notes.pdf", "subject": "x"},
                {"file_name": "notes.pdf", "file_path": "/a/notes.pdf", "subject": "x"},
            ]}
    rag = LocalRAG.__new__(LocalRAG)
    rag._collection = _Coll()
    paths = [d["file_path"] for d in rag.list_document_sources()]
    assert paths == ["/a/notes.pdf", "/b/notes.pdf"]


def test_hermes_alias_table_has_no_duplicate_keys():
    """Check that hermes alias table has no duplicate keys."""
    import ast
    import pathlib
    src = (pathlib.Path(__file__).resolve().parent.parent / "modules" / "hermes" / "engine.py").read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Dict):
            keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
            assert len(keys) == len(set(keys)), [k for k in keys if keys.count(k) > 1]
