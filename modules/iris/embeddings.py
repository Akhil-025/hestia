"""

modules/iris/embeddings.py

CLIP-based semantic image search for Iris, replacing the caption-only
search noted as a limitation in README.md's roadmap ("CLIP-based
semantic image search"). Both `sentence-transformers` and `chromadb`
were already in requirements.txt and `chroma_dir` was already wired
up in config/laptop_config.yaml — this was clearly planned but never
actually built; this file builds it.

Two pieces:
  - ClipEmbedder: wraps a sentence-transformers CLIP model
    ("clip-ViT-B-32") to embed both images and text queries into the
    same vector space, so "find photos of a dog on a beach" can be
    compared directly against image embeddings without needing a
    caption to have mentioned "dog" or "beach".
  - ImageVectorIndex: a thin wrapper around a persistent Chroma
    collection at `IrisConfig.chroma_dir`, storing one embedding per
    ingested image keyed by Iris's own file_id.

Both degrade to a clearly-flagged "unavailable" state (never raise
past their public methods) if `sentence-transformers`/`torch` or
`chromadb` aren't installed, or if the CLIP model can't be downloaded
(offline machine, first run with no cached weights, etc.) — Iris as a
whole must keep working on caption/tag search alone in that case.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_CLIP_MODEL_NAME = "clip-ViT-B-32"
_COLLECTION_NAME = "iris_images"
_MIN_FREE_GB_FOR_CLIP = 3.0


def filter_hits(
    hits: "list[tuple[int, float]]",
    max_distance: Optional[float] = None,
    relative_margin: Optional[float] = None,
) -> "list[tuple[int, float]]":
    """Drop poor semantic matches.

    A nearest-neighbour search always returns *something*: ask for "submarine"
    in a library with no submarines and you still get the ten photos least
    unlike one. Two optional cut-offs, both on cosine distance (lower =
    closer), both off unless set:

      max_distance     drop anything farther than this, absolutely;
      relative_margin  drop anything farther than (best hit + margin), so the
                       list keeps only the hits comparable to the best one.

    *hits* must be ascending by distance, as ImageVectorIndex.query returns
    them. Order is preserved.

    Args:
        hits ('list[tuple[int, float]]'): *hits* must be ascending by distance, as ImageVectorIndex.query
            returns them.
        max_distance (Optional[float]): Maximum distance. Optional.
        relative_margin (Optional[float]): The relative margin. Optional.

    Returns:
        'list[tuple[int, float]]': The result of filter hits.
    """
    out = list(hits)
    if max_distance is not None:
        out = [h for h in out if h[1] <= max_distance]
    if relative_margin is not None and out:
        limit = out[0][1] + relative_margin
        out = [h for h in out if h[1] <= limit]
    return out


class ClipEmbedder:
    """
    Lazily-loaded CLIP text/image encoder. The model is not loaded at
    construction time (import + first-run weight download can take
    several seconds to minutes) — only on first actual `embed_*` call,
    so IrisEngine.__init__ stays fast and doesn't fail Iris entirely if
    the model can't be loaded on a given machine.
    """

    def __init__(self, model_name: str = _CLIP_MODEL_NAME):
        """Initialise the ``ClipEmbedder``.

        Args:
            model_name (str): The model name. Defaults to ``_CLIP_MODEL_NAME``.
        """
        self._model_name = model_name
        self._model = None
        self._load_failed = False

    @property
    def available(self) -> bool:
        """True once a working model is loaded; does not itself trigger a load.

        Returns:
            bool: True if so, otherwise False.
        """
        return self._model is not None

    def _ensure_loaded(self) -> bool:
        """Ensure loaded.

        Returns:
            bool: True if so, otherwise False.
        """
        if self._model is not None:
            return True
        if self._load_failed:
            return False
        # Loading CLIP needs ~2-3 GB free. When memory is short the native
        # loader aborts the whole process (seen: "memory allocation ... failed"
        # and Hestia silently exiting), which no try/except can catch — so
        # check first and degrade to caption/tag search instead.
        try:
            import psutil
            free_gb = psutil.virtual_memory().available / 1024 ** 3
            if free_gb < _MIN_FREE_GB_FOR_CLIP:
                logger.warning(
                    "[Iris] Only %.1f GB RAM free (< %.1f GB); not loading the CLIP "
                    "model now. Close some apps and try again.", free_gb, _MIN_FREE_GB_FOR_CLIP)
                return False
        except ImportError:
            pass
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
            logger.info("[Iris] CLIP model %r loaded.", self._model_name)
            return True
        except Exception as e:
            self._load_failed = True
            logger.warning(
                "[Iris] CLIP model unavailable (%s) — semantic image search "
                "disabled; falling back to caption/tag search only.", e
            )
            return False

    def embed_image(self, path: "str | Path") -> Optional[list[float]]:
        """Embed image.

        Args:
            path ('str | Path'): Filesystem path to work on.

        Returns:
            Optional[list[float]]: The result of embed image.
        """
        if not self._ensure_loaded():
            return None
        try:
            from PIL import Image
            with Image.open(path) as img:
                if img.mode not in ("RGB", "L"):
                    img = img.convert("RGB")
                vector = self._model.encode(img, convert_to_numpy=True)
            return vector.tolist()
        except Exception as e:
            logger.warning("[Iris] Failed to embed image %s: %s", path, e)
            return None

    def embed_text(self, text: str) -> Optional[list[float]]:
        """Embed text.

        Args:
            text (str): The text to work on.

        Returns:
            Optional[list[float]]: The result of embed text.
        """
        if not text or not text.strip():
            return None
        if not self._ensure_loaded():
            return None
        try:
            vector = self._model.encode(text, convert_to_numpy=True)
            return vector.tolist()
        except Exception as e:
            logger.warning("[Iris] Failed to embed text query %r: %s", text, e)
            return None


class ImageVectorIndex:
    """Persistent Chroma-backed store of one CLIP embedding per Iris file_id."""

    def __init__(self, chroma_dir: "str | Path"):
        """Initialise the ``ImageVectorIndex``.

        Args:
            chroma_dir ('str | Path'): Path of the chroma folder.
        """
        self._chroma_dir = str(chroma_dir)
        self._client = None
        self._collection = None
        self._init_failed = False

    @property
    def available(self) -> bool:
        """The available.

        Returns:
            bool: True if so, otherwise False.
        """
        return self._ensure_client()

    def _ensure_client(self) -> bool:
        """Ensure client.

        Returns:
            bool: True if so, otherwise False.
        """
        if self._collection is not None:
            return True
        if self._init_failed:
            return False
        try:
            import chromadb
            Path(self._chroma_dir).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=self._chroma_dir)
            self._collection = self._client.get_or_create_collection(_COLLECTION_NAME)
            return True
        except Exception as e:
            self._init_failed = True
            logger.warning("[Iris] Chroma vector index unavailable: %s", e)
            return False

    def upsert(self, file_id: int, embedding: list[float]) -> bool:
        """Upsert the ``ImageVectorIndex``.

        Args:
            file_id (int): Identifier of the file.
            embedding (list[float]): Embedding vector.

        Returns:
            bool: True if so, otherwise False.
        """
        if not self._ensure_client():
            return False
        try:
            self._collection.upsert(
                ids=[str(file_id)],
                embeddings=[embedding],
                metadatas=[{"file_id": file_id}],
            )
            return True
        except Exception as e:
            logger.warning("[Iris] Failed to store embedding for file_id=%s: %s", file_id, e)
            return False

    def query(self, embedding: list[float], top_k: int = 10) -> list[tuple[int, float]]:
        """Return [(file_id, distance), ...] nearest neighbours, ascending distance.

        Args:
            embedding (list[float]): Embedding vector.
            top_k (int): How many top-ranked items to return. Defaults to ``10``.

        Returns:
            list[tuple[int, float]]: The requested value.
        """
        if not self._ensure_client():
            return []
        try:
            count = self._collection.count()
            if count == 0:
                return []
            result = self._collection.query(
                query_embeddings=[embedding], n_results=min(top_k, count)
            )
        except Exception as e:
            logger.warning("[Iris] Vector query failed: %s", e)
            return []

        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        out: list[tuple[int, float]] = []
        for raw_id, dist in zip(ids, distances):
            try:
                out.append((int(raw_id), float(dist)))
            except (TypeError, ValueError):
                continue
        return out

    def get_all_embeddings(self) -> list[tuple[int, list[float]]]:
        """Every (file_id, embedding) pair currently stored — used by album
        auto-organization to cluster the whole library.
        Chroma's collection.get() with no query returns everything, so
        this is a full scan; fine for a personal photo library's size.

        Returns:
            list[tuple[int, list[float]]]: The all embeddings.
        """
        if not self._ensure_client():
            return []
        try:
            count = self._collection.count()
            if count == 0:
                return []
            result = self._collection.get(include=["embeddings"], limit=count)
        except Exception as e:
            logger.warning("[Iris] get_all_embeddings failed: %s", e)
            return []

        ids = result.get("ids") or []
        embeddings = result.get("embeddings")
        if embeddings is None:
            return []
        out: list[tuple[int, list[float]]] = []
        for raw_id, vector in zip(ids, embeddings):
            try:
                out.append((int(raw_id), list(vector)))
            except (TypeError, ValueError):
                continue
        return out

    def indexed_ids(self) -> set:
        """The file_ids that already have an embedding ( re-index).

        Returns:
            set: The indexed ids.
        """
        if not self._ensure_client():
            return set()
        try:
            count = self._collection.count()
            if count == 0:
                return set()
            result = self._collection.get(include=[], limit=count)
        except Exception as e:
            logger.warning("[Iris] indexed_ids failed: %s", e)
            return set()
        ids = set()
        for raw in (result.get("ids") or []):
            try:
                ids.add(int(raw))
            except (TypeError, ValueError):
                continue
        return ids

    def get_embedding(self, file_id: int) -> Optional[list]:
        """The stored embedding for one file, or None ( find-similar).

        Args:
            file_id (int): Identifier of the file.

        Returns:
            Optional[list]: The embedding.
        """
        if not self._ensure_client():
            return None
        try:
            result = self._collection.get(ids=[str(file_id)], include=["embeddings"])
        except Exception as e:
            logger.warning("[Iris] get_embedding failed for file_id=%s: %s", file_id, e)
            return None
        embeddings = result.get("embeddings")
        # Chroma may hand back a numpy array, whose truth value is ambiguous.
        if embeddings is None or len(embeddings) == 0:
            return None
        return [float(x) for x in embeddings[0]]

    def delete(self, file_id: int) -> None:
        """Delete the ``ImageVectorIndex``.

        Args:
            file_id (int): Identifier of the file.
        """
        if not self._ensure_client():
            return
        try:
            self._collection.delete(ids=[str(file_id)])
        except Exception as e:
            logger.warning("[Iris] Failed to delete embedding for file_id=%s: %s", file_id, e)
