"""
Working with individual documents in your library (on top of the existing index, nothing re-ingested):

* ``documents``        what's indexed, optionally filtered by words in the name or subject
* ``resolve``          which document a request means ("the Nafion paper", "fuel_cell_review.pdf", "doc 3")
* ``chunks_of``        a document's passages in reading order
* ``search_in``        ranked passages inside one document (semantic + keyword)
* ``summarise``        a structured, cited summary of one document
* ``extract_values``   every reported number near the words you asked about, with unit, page and context, as a table
* ``remove``           take a document out of the index
"""
from __future__ import annotations

import logging
import re
import statistics
from pathlib import Path
from typing import Any, Optional

from modules.athena.models import SourceDocument
from core.text_rank import BM25, stem, terms

logger = logging.getLogger(__name__)


def _src(text: str, md: dict, score: float = 0.0) -> SourceDocument:
    """Wrap a stored passage as a source.

    Args:
        text (str): The text to work on.
        md (dict): What is known about the passage.
        score (float): How well it fits. Defaults to ``0.0``.

    Returns:
        SourceDocument: The ``SourceDocument``.
    """
    return SourceDocument(text=text or "", file_name=md.get("file_name", "unknown"), file_path=md.get("file_path", ""),
                          page_number=int(md.get("page_number") or md.get("page") or 0), subject=md.get("subject"),
                          module=md.get("module"),
                          chunk_number=md.get("chunk_number") if md.get("chunk_number") is not None else md.get("chunk_index"),
                          score=score)


def documents(rag, filter_text: str = "") -> list[dict]:
    """List the documents, perhaps only those that fit some words.

    Args:
        rag: Retrieval index.
        filter_text (str): Words that the document's name or title must hold. Defaults to ``''``.

    Returns:
        list[dict]: The documents.
    """
    try:
        docs = rag.list_document_sources()
    except Exception:
        docs = []
    counts = {}
    try:
        for f in rag.list_files():
            counts[(f["file_name"], f.get("subject"))] = f.get("chunk_count", 0)
    except Exception:
        logger.debug("list_files failed", exc_info=True)
    for d in docs:
        d["chunks"] = counts.get((d["file_name"], d.get("subject")), 0)
    words = {stem(t) for t in terms(filter_text)} - {"document", "doc", "paper", "pdf", "file", "librari", "about", "have", "indexed", "athena"}
    if words:
        def hay(d):
            """The words by which a document is found.

            Args:
                d: The document.

            Returns:
                The words by which a document is found.
            """
            return {stem(t) for t in terms(re.sub(r"[_\-.]", " ", f"{d['file_name']} {d.get('subject', '')} {d.get('module', '')}"))}
        docs = [d for d in docs if words & hay(d)]
    return docs


def resolve(rag, text: str, docs: Optional[list[dict]] = None) -> tuple[Optional[dict], list[dict]]:
    """(best document, alternatives). Matches a file name, words of it, or 'document N' from the last listing.

    Args:
        rag: Retrieval index.
        text (str): The text to work on.
        docs (Optional[list[dict]]): Documents to work on. Optional.

    Returns:
        tuple[Optional[dict], list[dict]]: (best document, alternatives).
    """
    docs = docs if docs is not None else documents(rag)
    if not docs:
        return None, []
    t = text or ""
    m = re.search(r"([\w\-. ()]+\.(?:pdf|docx?|pptx?|txt|md|epub|html?))", t, re.I)
    if m:
        name = m.group(1).strip().lower()
        exact = [d for d in docs if d["file_name"].lower() == name or d["file_name"].lower().endswith(name)]
        if exact:
            return exact[0], exact[1:]
    m = re.search(r"\b(?:doc(?:ument)?|paper|file|book)\s*#?\s*(\d+)\b", t, re.I)
    if m and 1 <= int(m.group(1)) <= len(docs):
        return docs[int(m.group(1)) - 1], []
    q = {stem(w) for w in terms(t)} - {"summari", "summar", "document", "paper", "pdf", "file", "book", "chapter", "say",
                                        "said", "what", "doe", "tell", "about", "explain", "key", "point", "result", "main",
                                        "read", "ask", "the", "in", "from", "remov", "delet", "drop", "forget", "librari"}
    if not q:
        return None, []
    scored = []
    for d in docs:
        name_words = {stem(w) for w in terms(re.sub(r"[_\-.]", " ", Path(d["file_name"]).stem))}
        hit = len(q & name_words)
        if hit:
            scored.append((hit / max(1, len(name_words)) + hit, d))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        return None, []
    best = scored[0]
    alts = [d for s, d in scored[1:4] if s >= best[0] * 0.8]
    return best[1], alts


def chunks_of(rag, doc: dict, limit: int = 2000) -> list[SourceDocument]:
    """Read all passages of a document, in order.

    Args:
        rag: Retrieval index.
        doc (dict): The document to work on.
        limit (int): Maximum number of items to return. Defaults to ``2000``.

    Returns:
        list[SourceDocument]: All passages of a document.
    """
    where = {"file_name": doc["file_name"]}
    if doc.get("subject"):
        where = {"$and": [{"file_name": doc["file_name"]}, {"subject": doc["subject"]}]}
    try:
        raw = rag._collection.get(where=where, include=["documents", "metadatas"], limit=limit)
    except Exception:
        logger.exception("reading chunks of %s failed", doc.get("file_name"))
        return []
    texts = raw.get("documents") or []
    metas = raw.get("metadatas") or []
    out = [_src(t, m or {}) for t, m in zip(texts, metas)]
    out = [s for s in out if not doc.get("file_path") or not s.file_path or s.file_path == doc["file_path"]]
    out.sort(key=lambda s: (s.page_number or 0, s.chunk_number if s.chunk_number is not None else 0))
    return out


def search_in(rag, query: str, doc: dict, n: int = 8) -> list[SourceDocument]:
    """Search within one document.

    Args:
        rag: Retrieval index.
        query (str): The user's query.
        doc (dict): The document to work on.
        n (int): How many items to return. Defaults to ``8``.

    Returns:
        list[SourceDocument]: The entries, each a ``SourceDocument``.
    """
    chunks = chunks_of(rag, doc)
    if not chunks:
        return []
    kw = BM25([c.text for c in chunks]).score(query)
    top_kw = max(kw) or 1.0
    sem = {}
    try:
        where = {"file_name": doc["file_name"]}
        raw = rag._collection.query(query_embeddings=rag._embed([query]), n_results=min(len(chunks), n * 3), where=where,
                                    include=["documents", "metadatas", "distances"])
        for d, dist in zip((raw.get("documents") or [[]])[0], (raw.get("distances") or [[]])[0]):
            sem[d] = 1.0 / (1.0 + float(dist))
    except Exception:
        logger.debug("semantic search inside %s unavailable; keyword only", doc.get("file_name"), exc_info=True)
    for c, k in zip(chunks, kw):
        c.score = 0.5 * sem.get(c.text, 0.0) + 0.5 * (k / top_kw)
    return sorted(chunks, key=lambda c: -c.score)[:n]


_SECTION = re.compile(r"\b(abstract|summary|introduction|conclusions?|results|discussion|findings|method(?:s|ology)?|"
                      r"limitations?|future work|recommendations?)\b", re.I)


def summary_passages(chunks: list[SourceDocument], budget: int = 10000) -> list[SourceDocument]:
    """The opening, the conclusions/results/methods sections, then an even spread of the rest.

    Args:
        chunks (list[SourceDocument]): Text chunks.
        budget (int): How many characters may be used. Defaults to ``10000``.

    Returns:
        list[SourceDocument]: The opening, the conclusions/results/methods sections, then an even
            spread of the rest.
    """
    if not chunks:
        return []
    picked, used = [], 0

    def take(c):
        """Take a passage, if it still fits.

        Args:
            c: The passage.
        """
        nonlocal used
        if c in picked or used + len(c.text) > budget:
            return
        picked.append(c)
        used += len(c.text)
    for c in chunks[:2]:
        take(c)
    for c in chunks:
        if _SECTION.search(c.text[:300]):
            take(c)
    step = max(1, len(chunks) // 8)
    for c in chunks[::step]:
        take(c)
    picked.sort(key=lambda s: (s.page_number or 0, s.chunk_number or 0))
    for i, c in enumerate(picked):
        c.score = 1.0 - i / (len(picked) + 1)
    return picked


def summarise(answerer, doc: dict, chunks: list[SourceDocument]):
    """Summarise a document from its most telling passages.

    Args:
        answerer: Asks the language model to write from the passages.
        doc (dict): The document to work on.
        chunks (list[SourceDocument]): Text chunks.

    Returns:
        The text.
    """
    from modules.athena.grounded import Packed
    passages = summary_passages(chunks)
    packed = [Packed(i, c.file_name, c.file_path, [c.page_number], c.text, c.score, c.subject) for i, c in enumerate(passages, 1)]
    task = ("Write a structured summary with these headings: TL;DR (2 sentences); What it is about; How (method, data or "
            "approach); Key findings (with the exact numbers); Limitations; Useful for. Cite pages with [n].")
    old = answerer.words
    answerer.words = 380
    try:
        return answerer.answer(f"Summarise the document {doc['file_name']}", [], task, packed=packed)
    finally:
        answerer.words = old


_PER = re.compile(r"^\s*(/\s*[A-Za-z%°µ][\w²³^\-]*|\s+per\s+[a-z]+)")


def extract_values(chunks: list[SourceDocument], query: str, limit: int = 40,
                   fallback_all: bool = False) -> tuple[list[dict], dict]:
    """Numbers with units reported near the query's words. Returns (rows, stats per unit). With *fallback_all*, when
    nothing is near the query's words every value with a unit is returned (used when one document is named).

    Args:
        chunks (list[SourceDocument]): Text chunks.
        query (str): The user's query.
        limit (int): Maximum number of items to return. Defaults to ``40``.
        fallback_all (bool): With *fallback_all*, when nothing is near the query's words every value with a
            unit is returned (used when one document is named). Defaults to ``False``.

    Returns:
        tuple[list[dict], dict]: The parsed values.
    """
    rows = _extract(chunks, query)
    if not rows and fallback_all:
        rows = _extract(chunks, "")
    return _finish(rows, limit)


def _extract(chunks: list[SourceDocument], query: str) -> list[dict]:
    """Find values with units near the words of a question.

    Args:
        chunks (list[SourceDocument]): Text chunks.
        query (str): The user's query.

    Returns:
        list[dict]: The parsed value.
    """
    from core.units import find_quantities
    q = {stem(t) for t in terms(query)} - {"extract", "value", "number", "report", "all", "list", "paper", "document",
                                            "find", "show", "my", "from", "table", "every", "reported", "valu"}
    rows = []
    for c in chunks:
        text = re.sub(r"\s+", " ", c.text)
        for qty in find_quantities(text):
            if not qty.unit or qty.dim in ("1",) and qty.unit != "%":
                continue
            lo, hi = max(0, qty.start - 140), min(len(text), qty.end + 80)
            ctx = text[lo:hi]
            ctx_words = {stem(t) for t in terms(ctx)}
            if q and not (q & ctx_words):
                continue
            unit = qty.unit
            per = _PER.match(text[qty.end:qty.end + 16])   # "250 Wh/kg", "3 L per hour": keep the denominator
            if per:
                unit = unit + re.sub(r"\s+per\s+", "/", per.group(1)).replace(" ", "")
            rows.append(dict(value=qty.number, unit=unit, si=qty.value, dim=qty.dim, file=c.file_name,
                             page=c.page_number, context=("…" if lo else "") + ctx.strip() + ("…" if hi < len(text) else ""),
                             hits=len(q & ctx_words)))
    return rows


def _finish(rows: list[dict], limit: int) -> tuple[list[dict], dict]:
    """Sort the values, drop repeats and work out their range and median.

    Args:
        rows (list[dict]): Database rows.
        limit (int): Maximum number of items to return.

    Returns:
        tuple[list[dict], dict]: In this order: ``uniq`` and ``stats``.
    """
    rows.sort(key=lambda r: (-r["hits"], r["file"], r["page"]))
    seen, uniq = set(), []
    for r in rows:
        k = (r["file"], r["page"], r["value"], r["unit"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    uniq = uniq[:limit]
    stats = {}
    by_unit: dict[str, list[dict]] = {}
    for r in uniq:
        by_unit.setdefault(r["unit"], []).append(r)
    for unit, rs in by_unit.items():
        vals = [r["value"] for r in rs]
        stats[unit] = dict(n=len(vals), min=min(vals), max=max(vals), median=statistics.median(vals))
    return uniq, stats


def remove(rag, doc: dict) -> int:
    """Remove a document from the library.

    Args:
        rag: Retrieval index.
        doc (dict): The document to work on.

    Returns:
        int: The number.
    """
    n = rag._delete_file_chunks({"file_name": doc["file_name"], "subject": doc.get("subject") or "unknown"})
    try:
        rag._rebuild_bm25()
    except Exception:
        logger.debug("BM25 rebuild after removal failed", exc_info=True)
    return n
