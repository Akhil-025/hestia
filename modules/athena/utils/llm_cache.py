"""
modules/athena/utils/llm_cache.py

LLM response caching — fixed for Hestia (relative config import).
"""
import hashlib
import json
import logging

from modules.athena.config import paths

logger = logging.getLogger(__name__)


def question_hash(question: str, context_ids: list) -> str:
    """Name a question with its sources, to find its answer again.

    Args:
        question (str): The user's question.
        context_ids (list): The passages that the answer is based on.

    Returns:
        str: A question with its sources.
    """
    key = question + "|" + "|".join(context_ids or [])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def load_cached_answer(qhash: str):
    """Read a remembered answer.

    Args:
        qhash (str): The question's fingerprint.

    Returns:
        A remembered answer. None when there is nothing to give.
    """
    cache_file = paths.CACHE_DIR / f"{qhash}.json"
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("Cache read error for %s: %s", qhash, e)
    return None


def save_cached_answer(qhash: str, payload: dict):
    """Remember an answer.

    Args:
        qhash (str): The question's fingerprint.
        payload (dict): Request or event payload.
    """
    cache_file = paths.CACHE_DIR / f"{qhash}.json"
    try:
        cache_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as e:
        logger.warning("Cache write error for %s: %s", qhash, e)