"""
modules/iris/ingestion.py

Iris ingestion and deduplication using IrisDB (sqlite3, no ORM).
"""
import hashlib
import asyncio
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import os
import time

from .db import IrisDB
from .config import IrisConfig

logger = logging.getLogger(__name__)

# --- Helpers ---
def get_file_type(path: Path) -> str:
    """Sort a file into photo, video, audio or other.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        str: The group it belongs to.
    """
    ext = path.suffix.lower()
    if ext in {'.jpg','.jpeg','.png','.gif','.bmp','.tiff','.tif',
               '.webp','.heic','.heif','.raw','.nef','.cr2','.arw',
               '.dng','.orf','.sr2'}: return 'image'
    if ext in {'.mp4','.mov','.avi','.mkv','.webm','.flv','.wmv',
               '.m4v','.mpg','.mpeg','.3gp','.mts','.m2ts'}: return 'video'
    if ext in {'.mp3','.wav','.flac','.m4a','.aac','.ogg','.wma'}: return 'audio'
    return 'other'

# --- Dataclasses ---
@dataclass
class FileInfo:
    """File info record."""
    path: Path
    size: int
    mtime: datetime
    hash: str
    perceptual_hash: Optional[str] = None
    is_duplicate: bool = False
    duplicate_of: Optional[str] = None
    error: Optional[str] = None

# --- Duplicate Detection ---
class DuplicateDetector:
    """Duplicate detector."""
    def __init__(self, db: IrisDB, perceptual_hash_threshold: int = 12):
        """Initialise the ``DuplicateDetector``.

        Args:
            db (IrisDB): Database handle.
            perceptual_hash_threshold (int): How different two fingerprints of the same picture may
                be. Defaults to ``12``.
        """
        self.db = db
        # Combined ahash+phash Hamming distance at/under which two images
        # count as near-duplicates. See IrisConfig.perceptual_hash_threshold
        # for the rationale/tuning notes.
        self.perceptual_hash_threshold = perceptual_hash_threshold

    async def compute_file_hash(self, file_path: Path) -> str:
        """Fingerprint a file, to find exact copies.

        Args:
            file_path (Path): Path of the file to work on.

        Returns:
            str: The computed file hash.
        """
        sha256_hash = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for byte_block in iter(lambda: f.read(65536), b""):
                    sha256_hash.update(byte_block)
            return sha256_hash.hexdigest()
        except Exception as e:
            logger.error(f"Error computing hash for {file_path}: {e}")
            raise

    async def compute_perceptual_hash(self, file_path: Path) -> Optional[str]:
        """Perceptual hashes are for stills. A video (or audio file) isn't an image PIL can open, so skip
        it quietly rather than log an error per file; videos are still caught by the exact-hash check.

        Args:
            file_path (Path): Path of the file to work on.

        Returns:
            Optional[str]: The computed perceptual hash.
        """
        if get_file_type(file_path) != "image":
            return None
        try:
            import imagehash
            from PIL import Image
            from core.image_formats import enable_heic
            enable_heic()
            with Image.open(file_path) as img:
                if img.mode not in ["RGB", "L"]:
                    img = img.convert("RGB")
                ahash = str(imagehash.average_hash(img))
                phash = str(imagehash.phash(img))
                return f"{ahash}:{phash}"
        except ImportError:
            logger.warning("imagehash not installed, perceptual hashing disabled")
            return None
        except Exception as e:
            logger.error(f"Error computing perceptual hash for {file_path}: {e}")
            return None

    @staticmethod
    def _hash_distance(hash_a: str, hash_b: str) -> Optional[int]:
        """Combined Hamming distance between two 'ahash:phash' strings, as
        produced by compute_perceptual_hash. Returns None if either string
        isn't in that format or imagehash isn't installed (perceptual
        matching is then skipped rather than raising — matches the "degrade
        gracefully" behaviour compute_perceptual_hash already uses).

        Args:
            hash_a (str): The first picture's fingerprint.
            hash_b (str): The second picture's fingerprint.

        Returns:
            Optional[int]: Combined Hamming distance between two 'ahash:phash' strings, as produced
                by compute_perceptual_hash. None if ``ImportError`` is caught or ``(ValueError,
                TypeError)`` is caught.
        """
        try:
            import imagehash
            a_ahash, a_phash = hash_a.split(":", 1)
            b_ahash, b_phash = hash_b.split(":", 1)
            return (
                (imagehash.hex_to_hash(a_ahash) - imagehash.hex_to_hash(b_ahash))
                + (imagehash.hex_to_hash(a_phash) - imagehash.hex_to_hash(b_phash))
            )
        except ImportError:
            return None
        except (ValueError, TypeError) as e:
            logger.debug(f"Could not compare perceptual hashes {hash_a!r}/{hash_b!r}: {e}")
            return None

    def find_all_duplicate_groups(self) -> list[dict]:
        """Scan the ENTIRE already-ingested library for duplicate/near-
        duplicate groups — a cleanup tool, distinct from the at-ingest
        check above (which only ever compares one incoming file against
        what's already in the DB).

        This also catches a real gap the at-ingest path has: two near-
        identical files ingested in the SAME batch are processed
        concurrently (see FileIngestor._process_batch's asyncio.gather),
        so neither has been written to the DB yet when the other's
        find_duplicates() runs — both get inserted as if unique. A full-
        library scan afterward is the only way to catch that pair.

        Returns a list of {"kind": "exact"|"near", "files": [...],
        "similarity": float} groups, largest groups first. "exact" groups
        share a file_hash; "near" groups are within
        perceptual_hash_threshold of each other. A file can appear in at
        most one group (the first/strongest one found) — this reports
        duplicate CLUSTERS for cleanup, not every pairwise relationship.

        Returns:
            list[dict]: A list of {"kind".
        """
        groups: list[dict] = []
        grouped_ids: set[int] = set()

        # 1. Exact duplicates — group by file_hash.
        by_hash: dict[str, list[tuple[int, str]]] = {}
        for file_id, path, file_hash in self.db.get_all_file_hashes():
            if file_hash:
                by_hash.setdefault(file_hash, []).append((file_id, path))
        for file_hash, entries in by_hash.items():
            if len(entries) > 1:
                groups.append({
                    "kind": "exact",
                    "files": [{"id": i, "path": p} for i, p in entries],
                    "similarity": 1.0,
                })
                grouped_ids.update(i for i, _ in entries)

        # 2. Near-duplicates via perceptual hash — greedy clustering: for
        # each not-yet-grouped file, gather every other not-yet-grouped
        # file within the threshold. O(n^2) comparisons, which is fine
        # for a personal library (thousands, not millions, of photos) —
        # the same trade-off find_duplicates already makes at ingest time.
        candidates = [
            (i, p, h) for i, p, h in self.db.get_perceptual_hashes()
            if i not in grouped_ids
        ]
        seen: set[int] = set()
        for idx, (file_id, path, phash) in enumerate(candidates):
            if file_id in seen:
                continue
            cluster = [(file_id, path, 1.0)]
            for other_id, other_path, other_hash in candidates[idx + 1:]:
                if other_id in seen:
                    continue
                distance = self._hash_distance(phash, other_hash)
                if distance is not None and distance <= self.perceptual_hash_threshold:
                    similarity = round(
                        1.0 - (distance / (self.perceptual_hash_threshold * 2)), 3
                    )
                    cluster.append((other_id, other_path, similarity))
            if len(cluster) > 1:
                seen.update(i for i, _, _ in cluster)
                groups.append({
                    "kind": "near",
                    "files": [{"id": i, "path": p, "similarity": s} for i, p, s in cluster],
                    "similarity": min(s for _, _, s in cluster),
                })

        groups.sort(key=lambda g: len(g["files"]), reverse=True)
        return groups

    async def find_duplicates(
        self, file_path: Path, file_hash: str, perceptual_hash: Optional[str] = None
    ) -> List[Tuple[int, str, float]]:
        """Already-stored files that *file_path* duplicates, as ``[(id, path, similarity)]`` (empty if it is new).

        Checked in order: the same path, the same content hash (similarity 1.0), then the closest perceptual hash
        within ``perceptual_hash_threshold``. (This method's ``def`` line had been lost, leaving its body unreachable
        after ``find_all_duplicate_groups``; every ingest then failed with AttributeError.)

        Args:
            file_path (Path): Where the file is.
            file_hash (str): The fingerprint of the file's content.
            perceptual_hash (Optional[str]): The picture's fingerprint, by which similar pictures
                are found. Optional.

        Returns:
            List[Tuple[int, str, float]]: The entries, each a ``Tuple``.
        """
        # 0. If exact path exists, treat as already ingested
        if self.db.file_exists(str(file_path)):
            return [(0, str(file_path), 1.0)]
        duplicates = []
        # 1. Exact hash
        if self.db.file_exists_by_hash(file_hash):
            duplicates.append((0, str(file_path), 1.0))
            return duplicates
        # 2. Perceptual hash — catches visually-similar-but-not-identical
        # files (re-saves, resizes, screenshots of the same photo) that
        # slip past the exact-hash check above. Linear scan over every
        # stored perceptual hash: sqlite has no Hamming-distance operator to
        # index on, and for a personal photo library (thousands, not
        # millions, of files) this is fast enough to run per ingested file.
        if perceptual_hash:
            best_match: Optional[Tuple[int, str]] = None
            best_distance: Optional[int] = None
            for row_id, row_path, row_hash in self.db.get_perceptual_hashes():
                if row_path == str(file_path) or not row_hash:
                    continue
                distance = self._hash_distance(perceptual_hash, row_hash)
                if distance is None:
                    continue
                if distance <= self.perceptual_hash_threshold and (
                    best_distance is None or distance < best_distance
                ):
                    best_distance = distance
                    best_match = (row_id, row_path)
            if best_match is not None:
                # 0 distance -> 1.0 similarity; scales down to ~0.5 at the
                # threshold itself, so "just barely a match" reads as such.
                similarity = 1.0 - (best_distance / (self.perceptual_hash_threshold * 2))
                duplicates.append((best_match[0], best_match[1], round(similarity, 3)))
        return duplicates

# --- File Ingestor ---
class FileIngestor:
    """File ingestor."""
    def __init__(self, config: IrisConfig, db: IrisDB):
        """Initialise the ``FileIngestor``.

        Args:
            config (IrisConfig): Configuration mapping.
            db (IrisDB): Database handle.
        """
        self.config = config
        self.db = db
        self.duplicate_detector = DuplicateDetector(
            db, perceptual_hash_threshold=getattr(config, "perceptual_hash_threshold", 12)
        )
        self.stats: Dict[str, int] = {"ingested": 0, "duplicates_skipped": 0, "errors": 0, "total_size": 0}
        self.stats["failed_files"] = []
        self.retry_queue: List[Tuple[Path, int]] = []
        # Paths currently sitting in the retry queue. Their initial failure
        # is not yet counted in stats["errors"] — that only happens once
        # the retry path resolves (success = no error counted at all;
        # permanent failure = counted exactly once).
        self._pending_retry: set = set()

    async def process_directory(self, directory: Path, recursive: bool = True) -> Dict:
        """Take in the media of a folder.

        Args:
            directory (Path): Directory to work in.
            recursive (bool): Whether to look into folders inside the folder. Defaults to ``True``.

        Returns:
            Dict: The ``Dict``.
        """
        logger.info(f"Processing directory: {directory}")
        self.stats = {"ingested": 0, "duplicates_skipped": 0, "errors": 0, "total_size": 0, "failed_files": []}
        self.retry_queue = []
        self._pending_retry = set()
        file_paths = self._find_media_files(directory, recursive)
        logger.info(f"Found {len(file_paths)} files to process")
        batch_size = self.config.batch_size
        for i in range(0, len(file_paths), batch_size):
            batch = file_paths[i : i + batch_size]
            logger.info(f"Processing batch {i // batch_size + 1}/{(len(file_paths) + batch_size - 1) // batch_size}")
            await self._process_batch(batch)
        while self.retry_queue:
            await self.retry_failed_files()
        logger.info(
            "[INGEST] SUMMARY — ingested=%d, duplicates=%d, errors=%d, total_size=%d bytes",
            self.stats["ingested"], self.stats["duplicates_skipped"], self.stats["errors"], self.stats["total_size"]
        )
        return self.stats.copy()

    def _find_media_files(self, directory: Path, recursive: bool) -> List[Path]:
        """Find the media in a folder, the newest first.

        Args:
            directory (Path): Directory to work in.
            recursive (bool): Whether to look into folders inside the folder.

        Returns:
            List[Path]: The media in a folder.
        """
        media_extensions = {
            ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".tif",
            ".webp", ".heic", ".heif", ".raw", ".nef", ".cr2", ".arw",
            ".dng", ".orf", ".sr2",
            ".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv", ".wmv",
            ".m4v", ".mpg", ".mpeg", ".3gp", ".mts", ".m2ts",
            ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".wma",
        }
        files: List[Path] = []
        if recursive:
            for ext in media_extensions:
                files.extend(directory.rglob(f"*{ext}"))
                files.extend(directory.rglob(f"*{ext.upper()}"))
        else:
            for ext in media_extensions:
                files.extend(directory.glob(f"*{ext}"))
                files.extend(directory.glob(f"*{ext.upper()}"))
        filtered_files = [f for f in files if f.is_file() and os.access(f, os.R_OK) and not f.name.startswith(('.', '~')) and f.name not in ["Thumbs.db", "desktop.ini", ".DS_Store"]]
        seen = set()
        unique_files = []
        for fp in filtered_files:
            key = str(fp.resolve())
            if key not in seen:
                seen.add(key)
                unique_files.append(fp)
        unique_files.sort(key=lambda x: x.stat().st_mtime)
        return unique_files

    async def _process_batch(self, file_paths: List[Path]):
        """Take in several files at once.

        Args:
            file_paths (List[Path]): Where the files are.
        """
        tasks = [self._process_single_file(fp) for fp in file_paths]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for file_path, result in zip(file_paths, results):
            if isinstance(result, Exception):
                logger.error(f"Error processing {file_path}: {result}")
                self.retry_queue.append((file_path, 1))
                self._pending_retry.add(str(file_path))
                self.stats["failed_files"].append(str(file_path))
                continue
            if result is not None:
                self._update_stats(result)

    async def retry_failed_files(self):
        """Try again the files that failed."""
        if not self.retry_queue:
            return
        current_queue = self.retry_queue
        self.retry_queue = []
        for file_path, attempt in current_queue:
            delay_map = {1: 3, 2: 10, 3: 30}
            delay = delay_map.get(attempt, 30)
            logger.info(f"[RETRY] Attempt {attempt} for {file_path} after {delay}s")
            await asyncio.sleep(delay)
            try:
                result = await self._process_single_file(file_path)
                if result is not None:
                    self._update_stats(result)
                    # Succeeded on retry — no longer a failure, and it was
                    # never counted as an error in the first place.
                    self._pending_retry.discard(str(file_path))
                    if str(file_path) in self.stats["failed_files"]:
                        self.stats["failed_files"].remove(str(file_path))
            except Exception as e:
                logger.error(f"[RETRY] Error processing {file_path}: {e}")
                if attempt < 3:
                    self.retry_queue.append((file_path, attempt + 1))
                else:
                    logger.error(f"[RETRY] Permanent failure for {file_path}")
                    self._pending_retry.discard(str(file_path))
                    self.stats["errors"] += 1
                    if str(file_path) not in self.stats["failed_files"]:
                        self.stats["failed_files"].append(str(file_path))

    async def _process_single_file(self, file_path: Path) -> Optional[FileInfo]:
        """Take in one file, unless it is known.

        Args:
            file_path (Path): Path of the file to work on.

        Returns:
            Optional[FileInfo]: The ``FileInfo``.
        """
        start = time.time()
        logger.info(f"[INGEST] START {file_path}")
        if self.db.file_exists(str(file_path)):
            logger.info(f"[INGEST] SKIP (already in DB) {file_path}")
            stat = file_path.stat()
            duration = (time.time() - start) * 1000
            file_info = FileInfo(
                path=file_path,
                size=stat.st_size,
                mtime=datetime.fromtimestamp(stat.st_mtime),
                hash="",
                is_duplicate=True,
                duplicate_of=str(file_path),
            )
            logger.info(f"[INGEST] DONE {file_path} ({duration:.1f} ms) [DUPLICATE-PATH]")
            return file_info
        try:
            stat = file_path.stat()
            file_info = FileInfo(
                path=file_path,
                size=stat.st_size,
                mtime=datetime.fromtimestamp(stat.st_mtime),
                hash="",
            )
            file_info.hash = await self.duplicate_detector.compute_file_hash(file_path)
            file_info.perceptual_hash = await self.duplicate_detector.compute_perceptual_hash(file_path)
            logger.info(f"[INGEST] HASH  {file_info.hash[:12]}")
            logger.info(f"[INGEST] PHASH {file_info.perceptual_hash}")
            duplicates = await self.duplicate_detector.find_duplicates(file_path, file_info.hash, file_info.perceptual_hash)
            if duplicates:
                file_info.is_duplicate = True
                file_info.duplicate_of = duplicates[0][1]
                logger.info(f"[INGEST] DUPLICATE {file_path} → {file_info.duplicate_of}")
                duration = (time.time() - start) * 1000
                logger.info(f"[INGEST] DONE {file_path} ({duration:.1f} ms) [DUPLICATE]")
                return file_info
            logger.info(f"[INGEST] UNIQUE {file_path}")
            await self._ingest_file(file_info)
            duration = (time.time() - start) * 1000
            logger.info(f"[INGEST] DONE {file_path} ({duration:.1f} ms) [INGESTED]")
            return file_info
        except Exception as e:
            logger.error(f"Error processing file {file_path}: {e}")
            return FileInfo(
                path=file_path,
                size=0,
                mtime=datetime.now(),
                hash="",
                error=str(e),
            )

    async def _ingest_file(self, file_info: FileInfo):
        """Save a new file and queue it for a description.

        Args:
            file_info (FileInfo): What is known about the file.
        """
        file_type = get_file_type(file_info.path)
        mime_type = self._guess_mime_type(file_info.path)
        file_id = self.db.insert_file(
            str(file_info.path),
            file_info.hash,
            file_info.perceptual_hash,
            file_info.size,
            file_type,
            mime_type,
        )
        self.db.enqueue(file_id, task_type="analyze", priority=0)
        logger.info(f"Ingested file: {file_info.path} (ID: {file_id})")

    def _guess_mime_type(self, file_path: Path) -> str:
        """The media type of a file.

        Args:
            file_path (Path): Path of the file to work on.

        Returns:
            str: The media type of a file.
        """
        mime_types = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
            ".bmp": "image/bmp",
            ".tiff": "image/tiff",
            ".webp": "image/webp",
            ".heic": "image/heic",
            ".mp4": "video/mp4",
            ".mov": "video/quicktime",
            ".avi": "video/x-msvideo",
            ".mkv": "video/x-matroska",
            ".mp3": "audio/mpeg",
            ".wav": "audio/wav",
            ".flac": "audio/flac",
        }
        ext = file_path.suffix.lower()
        return mime_types.get(ext, "application/octet-stream")

    def _update_stats(self, file_info: FileInfo):
        """Count a file as new, known or failed.

        Args:
            file_info (FileInfo): What is known about the file.
        """
        if file_info.error:
            self.stats["errors"] += 1
        elif file_info.is_duplicate:
            self.stats["duplicates_skipped"] += 1
        else:
            self.stats["ingested"] += 1
            self.stats["total_size"] += file_info.size