"""
modules/athena/engine.py

AthenaEngine — the single public entry point Hestia calls.
"""
from core.answers import OK, UNAVAILABLE, UNKNOWN, answer, inside_data
import json
import logging
import os
import re
from pathlib import Path

from typing import Any, Optional

from modules.base import BaseModule
from modules.athena.local_rag import MergedLocalRAG
from modules.athena.hestia_llm_adapter import HestiaLLMAdapter
from modules.athena.services.query_service import QueryService

logger = logging.getLogger(__name__)

_SCORE_TOGGLE_RE = re.compile(
    r"\b(?:turn|switch)\s+(on|off)\s+(?:the\s+)?(?:retrieval\s+|search\s+)?(?:scores?|score breakdown|debug)\b", re.I)
_SCORE_ONCE_RE = re.compile(
    r"^\s*debug(?:\s+search)?\b[\s:,-]*|\b(?:search\s+)?(?:show|with|include)\s+(?:me\s+)?(?:the\s+)?"
    r"(?:retrieval\s+|search\s+)?(?:scores?|score breakdown)\b(?:\s+(?:for|on|about))?[\s:,-]*", re.I)


def _format_score_breakdown(sources: list, metrics) -> str:
    """Spoken/typed form of the per-source semantic + BM25 scores.

    Args:
        sources (list): The sources.
        metrics: The figures that were measured.

    Returns:
        str: The formatted score breakdown.
    """
    def f(v):
        """Write a score with two decimals, or "n/a".

        Args:
            v: The value.

        Returns:
            A score with two decimals.
        """
        return "n/a" if v is None else f"{float(v):.2f}"
    lines = ["Retrieval scores:"]
    for i, s in enumerate(sources[:5], 1):
        page = f", page {s.get('page')}" if s.get("page") else ""
        lines.append(f"{i}. {s.get('file_name') or 'source'}{page}: semantic {f(s.get('semantic_score'))}, "
                     f"BM25 {f(s.get('bm25_score'))}, combined {f(s.get('score'))}")
    if isinstance(metrics, dict):
        extras = ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}"
                           for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool))
        if extras:
            lines.append(f"({extras})")
    return "\n".join(lines)


class AthenaEngine(BaseModule): 
    """Athena engine."""
    SKILLS = "modules.athena.skills"
    name = "athena"
    QUERIES = {"evidence_bundle": "query_evidence_bundle", "library_documents": "query_library_documents", "passages": "query_passages",
               "reference_for": "query_reference_for",
               "find_file": "query_find_file"}

    _INTENTS = {
        # Every document on the laptop and connected drives
        "athena_scan_laptop", "scan_laptop", "athena_scan_status", "scan_status",
        "athena_find_anywhere", "find_anywhere", "athena_add_found", "add_found",
        "athena_search",
        "query_documents",
        "search_documents",
        # HestiaOrchestrator._strip_module_prefix() strips "athena_" off
        # "athena_search" before dispatch, turning it into "search" — add
        # the stripped form too or can_handle() rejects it and the query
        # silently falls back to chat.
        "search",
        # Ingestion — previously Athena had no way to be triggered by voice
        # / chat / Hecate's text-trigger tier at all (unlike Iris, which
        # has a matching "iris_ingest"/"ingest" pair). Without this, users
        # had no way to get documents into the RAG index short of calling
        # the private _ingest() method directly from a Python shell, so
        # every search silently returned "No relevant information found".
        "athena_ingest",
        "ingest_documents",
        "ingest",
        # Status / stats — same rationale: expose stats() as a dispatchable
        # intent so "how many documents have I indexed" etc. can reach it,
        # matching Iris's "status" intent.
        "athena_status",
        "status",
        # Dry preview of what a re-ingest would find, with
        # nothing actually written to the index.
        "athena_check_updates",
        "check_updates",
        # Mark a previously-returned source as (ir)relevant.
        "athena_mark_feedback",
        "mark_feedback",
        # Synthesis over already-ingested
        # content, and a bibliography of what a search/synthesis drew on.
        "athena_literature_review",
        "literature_review",
        "athena_research_gaps",
        "research_gaps",
        "athena_compare_documents",
        "compare_documents",
        "athena_get_citations",
        "get_citations",
        # Translate an already-ingested document.
        "athena_translate_document",
        "translate_document",
        # Export a report (pdf/latex/pptx) and
        # draft a research methodology.
        "athena_generate_report",
        "generate_report",
        "athena_methodology",
        "methodology",
        # Which indexed papers cite which, drawn as a graph.
        "athena_citation_graph",
        "citation_graph",
        # One document at a time (modules/athena/library.py)
        "athena_library", "library",
        "athena_summarize_document", "summarize_document",
        "athena_ask_document", "ask_document",
        "athena_extract_values", "extract_values",
        "athena_remove_document", "remove_document",
        "watch_papers",
        # What you are reading, and where your documents disagree (modules/athena/reading.py).
        "athena_reading_update", "reading_update",
        "athena_reading_list", "reading_list",
        "athena_find_disagreements", "find_disagreements",
    }

    def __init__(self, hestia_llm) -> None:
        """Initialise the ``AthenaEngine``.

        Args:
            hestia_llm: Hestia's language model.
        """
        self.rag           = MergedLocalRAG()
        self.llm           = HestiaLLMAdapter(hestia_llm)
        self.query_service = QueryService(self.rag, self.llm)
        # Shares the same rag + llm adapter, so
        # nothing here needs its own connection/config.
        from modules.athena.services.synthesis_service import SynthesisService
        self.synthesis = SynthesisService(self.rag, self.llm)
        # The sources of the most recent search, so a follow-up like "the second
        # source wasn't relevant" or "give me a bibliography" has
        # something to refer to. Single user, so one list on the engine.
        self._last_sources: list = []
        self._citation_graphs = None        # built lazily: reading PDFs is slow
        self._reading = None                # what you are reading; opened on first use
        # Session toggle for the semantic/BM25 score breakdown.
        self._debug_scores: bool = False
        # Paper discovery (modules/athena/papers_service.py); configure_papers() turns it on.
        self.papers = None

    def can_handle(self, intent: str) -> bool:
        """Return whether this module handles *intent*.

        Args:
            intent (str): Intent name.

        Returns:
            bool: True if this module handles *intent*, otherwise False.
        """
        return intent in self._INTENTS

    def query_evidence_bundle(self, params: dict) -> dict:
        """Passages on a topic with their document and page.

        Args:
            params (dict): What to ask about.

        Returns:
            dict: A state, the time and the values.
        """
        topic = str(params.get("query") or "").strip()
        if not topic:
            return answer(UNKNOWN, "No topic was given")
        try:
            found = self.rag.search(topic, n_results=int(params.get("n") or 5))
        except Exception:
            return answer(UNAVAILABLE, "The library can't be searched now")
        items = []
        for number, (text, meta) in enumerate(zip(getattr(found, "documents", []) or [], getattr(found, "metadatas", []) or []), 1):
            meta = meta or {}
            items.append({"id": f"E{number}", "document": meta.get("file_name") or meta.get("source"), "page": meta.get("page"), "excerpt": str(text)[:600]})
        items = [i for i in items if i["document"]]
        return answer(items=items) if items else answer(UNKNOWN, "No passage with a known document", items=[])

    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Normalise: accept both the "athena_"-prefixed intent (as emitted by the NLU / used by Hecate's
        Tier-1.5 direct routing) and the stripped form HestiaOrchestrator._strip_module_prefix()
        actually passes to handle() for every normal dispatch. Branching on the prefixed form only would
        mean the ordinary dispatch path never matches anything here, even though can_handle() already
        reported True for that exact intent.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        canonical = intent[len("athena_"):] if intent.startswith("athena_") else intent

        if canonical == "reading_update":
            return self._handle_reading_update(entities, context)

        if canonical == "reading_list":
            return self._handle_reading_list(entities)

        if canonical == "find_disagreements":
            return self._handle_find_disagreements(entities, context)

        if canonical == "watch_papers":
            if self.papers is None:
                return {"response": "Paper monitoring is off. Set athena.papers.enabled in laptop_config.yaml "
                                    "to turn it on.", "data": {}, "confidence": 0.5}
            return self.papers.handle(entities, str(entities.get("raw_query") or context.get("raw_query") or ""))

        if canonical in ("ingest", "ingest_documents"):
            return self._handle_ingest(entities, context)

        if canonical == "check_updates":
            return self._handle_check_updates(entities)

        if canonical == "mark_feedback":
            return self._handle_mark_feedback(entities)

        if canonical == "literature_review":
            return self._handle_literature_review(entities)

        if canonical == "research_gaps":
            return self._handle_research_gaps(entities)

        if canonical == "compare_documents":
            return self._handle_compare_documents(entities, context)

        if canonical == "get_citations":
            return self._handle_get_citations(entities)

        if canonical == "translate_document":
            return self._handle_translate_document(entities)

        if canonical == "generate_report":
            return self._handle_generate_report(entities, context)

        if canonical == "methodology":
            return self._handle_methodology(entities, context)

        if canonical == "citation_graph":
            return self._handle_citation_graph(entities, context)

        if canonical == "status":
            return self._handle_status()

        if canonical in ("scan_laptop", "scan_status", "find_anywhere", "add_found"):
            return self._handle_laptop(canonical, entities, context)

        if canonical in ("library", "summarize_document", "ask_document", "extract_values", "remove_document"):
            return self._handle_document(canonical, entities, context)

        return self._handle_search(entities, context)

    # ------------------------------------------------------------------
    # The whole laptop
    # ------------------------------------------------------------------

    def _scout(self):
        """The search over the whole laptop, opened on first use.

        Returns:
            The search over the whole laptop, opened on first use.
        """
        sc = getattr(self, "_scout_obj", None)
        if sc is None:
            from modules.athena.scout import get_scout
            sc = self._scout_obj = get_scout()
        return sc

    def start_background_tasks(self) -> None:
        """Keeps the laptop index fresh, but only after you have asked for a first scan."""
        try:
            from modules.athena.scout import ScoutConfig
            from pathlib import Path as _P
            if _P(ScoutConfig.load().db_path).exists():
                self._scout().start_auto()
        except Exception:
            logger.debug("laptop scan auto-start skipped", exc_info=True)

    _NOT_COVERED = re.compile(r"documents? don'?t (?:cover|mention)|no relevant information|couldn'?t find|"
                              r"not (?:in|covered by) (?:your|the) documents|isn'?t covered", re.I)

    def _laptop_hint(self, query: str, answer: str, sources: list) -> dict | None:
        """When the library has no good answer, say where else on the laptop the words appear (milliseconds).

        Args:
            query (str): The user's query.
            answer (str): The text of the answer.
            sources (list): The sources.

        Returns:
            dict | None: A dictionary with ``text`` and ``hits``. None when there is nothing to
                give.
        """
        if sources and not self._NOT_COVERED.search(answer or ""):
            return None
        try:
            from pathlib import Path as _P
            from modules.athena.scout import ScoutConfig
            if not _P(ScoutConfig.load().db_path).exists():
                return None
            hits = [h for h in self._scout().search(query, limit=8) if h.status == "indexed"][:3]
        except Exception:
            logger.debug("laptop hint failed", exc_info=True)
            return None
        if not hits:
            return None
        self._last_found = hits
        lines = [f"- {h.name}: …{h.snippet[:160]}… ({h.where})" for h in hits]
        return {"text": "Outside your library, these files on your laptop mention it:\n" + "\n".join(lines)
                        + "\nAsk \"search my whole laptop for ...\" for an answer from them, or \"add those to my library\".",
                "hits": [h.path for h in hits]}

    @staticmethod
    def _age(ts: float) -> str:
        """Say how long ago a file was changed.

        Args:
            ts (float): The time.

        Returns:
            str: The finished text.
        """
        import time as _t
        days = (_t.time() - (ts or 0)) / 86400
        if days < 1:
            return "today"
        if days < 60:
            return f"{int(days)} day(s) ago"
        if days < 730:
            return f"{int(days / 30)} month(s) ago"
        return f"{int(days / 365)} year(s) ago"

    def _handle_laptop(self, op: str, entities: dict, context: dict) -> dict:
        """Answer requests about files anywhere on the laptop: scan, find, open, ask.

        Args:
            op (str): What should be done.
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw = str(entities.get("raw_query") or entities.get("query") or context.get("raw_query") or "")
        sc = self._scout()
        if op == "scan_laptop" and re.search(r"\b(stop|pause|cancel|halt)\b", raw, re.I):
            return {"response": "Stopped the laptop scan; what's indexed stays searchable." if sc.stop()
                    else "No laptop scan is running.", "data": {}, "confidence": 0.9}
        if op == "scan_status" or (op == "scan_laptop" and sc.running):
            st = sc.status()
            by = st["by_status"]
            pr = st["progress"]
            roots = ", ".join(f"{r['root']}{'' if r['connected'] else ' (not connected)'} ({r['files']:,})" for r in st["roots"][:8])
            head = (f"Scanning now: {pr['phase']}, {pr['walked']:,} files found, {pr['read']:,} read"
                    + (f", {pr['queued']:,} waiting" if pr.get("queued") else "") + ". " if st["running"] else "")
            if not st["files"]:
                return {"response": head or "Nothing scanned yet. Say \"scan my laptop\" to start.", "data": st, "confidence": 0.9}
            return {"response": head + f"Index: {by.get('indexed', 0):,} documents searchable by content, "
                                f"{st['files']:,} files by name, {by.get('dup', 0):,} duplicates read once, "
                                f"{by.get('secret', 0):,} secret-looking files left out. Drives: {roots}.",
                    "data": st, "confidence": 0.95}
        if op == "scan_laptop":
            from modules.athena.scout import discover_roots
            m = re.search(r"\b(?:scan|index|search through|go through)\s+(?:the\s+)?(?:folder|drive)?\s*([A-Za-z]:\\[^\s,]*|/[^\s,]+|~[^\s,]*)", raw)
            roots = None
            if m and os.path.isdir(os.path.expanduser(m.group(1))):
                roots = [(os.path.expanduser(m.group(1)), "custom")]
            found = roots or discover_roots(sc.cfg)
            sc.start(roots)
            names = ", ".join(r for r, _ in found[:8])
            return {"response": f"Scanning {names} in the background. Names are searchable within minutes; reading every "
                                "document takes longer (it slows down when you're busy and pauses on battery). "
                                "System, program and hidden folders and anything that looks like a password or key are "
                                "skipped, and nothing leaves this laptop. Ask \"how's the laptop scan going\" any time.",
                    "data": {"roots": [r for r, _ in found]}, "confidence": 0.95}
        if op == "add_found":
            hits = getattr(self, "_last_found", None) or []
            if not hits:
                return {"response": "Search your laptop first (\"search my whole laptop for ...\"), then I can add what I find.",
                        "data": {}, "confidence": 0.6}
            added, total = [], 0
            for h in hits:
                if not os.path.isfile(h.path):
                    continue
                n, status = self.rag.ingest_file({"full_path": h.path, "file_name": h.name, "subject": "Laptop",
                                                  "module": "General", "relative_path": h.name})
                if n or status in ("unchanged", "skipped"):
                    added.append(h.name)
                    total += n
            if getattr(self.rag, "enable_bm25", False):
                try:
                    self.rag._rebuild_bm25()
                except Exception:
                    logger.debug("bm25 rebuild after adding laptop files failed", exc_info=True)
            return {"response": (f"Added {len(added)} file(s) to your library ({total} passages): {', '.join(added)}. "
                                 "They stay where they are on disk.") if added else "I couldn't add those files (moved or unreadable).",
                    "data": {"added": added}, "confidence": 0.9}
        # find_anywhere
        q = re.sub(r"^(?:please\s+)?(?:search|look|check|find|dig)\s+(?:through\s+|in\s+|on\s+|across\s+)?(?:my\s+|the\s+)?"
                   r"(?:whole|entire|full)?\s*(?:laptop|computer|pc|drives?|disks?|storage|everything)\s*(?:for|about)?\s*[:,]?\s*",
                   "", raw, flags=re.I).strip() or raw
        names_only = bool(re.search(r"\b(?:file|files)\s+(?:called|named)\b|\bwhere(?:'s| is)\s+my\b.*\.(?:\w{2,5})\b", raw, re.I))
        if not sc.has_index and not sc.running:
            return {"response": "I haven't scanned your laptop yet. Say \"scan my laptop\" and I'll index every document on it "
                                "and on connected drives (in the background, on this machine only).",
                    "data": {"needs_scan": True}, "confidence": 0.8}
        hits = sc.search(q, limit=25, names_only=names_only)
        if not hits:
            st = sc.status()
            return {"response": f"Nothing on your laptop mentions that ({st['by_status'].get('indexed', 0):,} documents and "
                                f"{st['files']:,} file names searched"
                                + ("; the scan is still running, so ask again later" if st["running"] else "") + ").",
                    "data": {"hits": []}, "confidence": 0.7}
        self._last_found = [h for h in hits if h.status == "indexed"][:5]
        with_text = self._last_found
        sources = []
        for h in with_text:
            sources.extend(sc.passages(h, q, k=2))
        listing = "\n".join(f"- {h.name} ({self._age(h.mtime)}) - {h.where}" for h in hits[:8])
        if not sources:
            return {"response": f"Files on your laptop that match:\n{listing}", "data": {"hits": [h.path for h in hits]},
                    "confidence": 0.8}
        g = self._answerer().answer(q, sources, task="Answer from files found on the user's laptop.")
        return {"response": f"{g.full()}\n\nFound in:\n{listing}\nSay \"add those to my library\" to keep them in Athena.",
                "data": {"hits": [h.path for h in hits], "verification": g.stats, "model_used": g.model_used},
                "confidence": 0.9}

    # ------------------------------------------------------------------
    # One document at a time
    # ------------------------------------------------------------------

    def _answerer(self):
        """The part that answers only from sources.

        Returns:
            The part that answers only from sources.
        """
        from modules.athena.grounded import GroundedAnswerer
        return GroundedAnswerer(self.llm)

    def _handle_document(self, op: str, entities: dict, context: dict) -> dict:
        """Answer requests about one document: summarise, ask, extract values, remove.

        Args:
            op (str): What should be done.
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from modules.athena import library as lib
        raw = str(entities.get("raw_query") or entities.get("query") or context.get("raw_query") or "")
        if op == "library":
            filt = re.sub(r"\b(?:what|which|list|show|my|all|the|documents?|papers?|files?|pdfs?|books?|do|i|have|in|indexed|"
                          r"library|athena|are|there|about|on)\b", " ", raw, flags=re.I).strip()
            docs = lib.documents(self.rag, filt)
            self._last_docs = docs
            if not docs:
                return {"response": ("Nothing in your library matches that." if filt else
                                     "Your library is empty. Put files in your documents folder and say \"ingest my documents\"."),
                        "data": {"documents": []}, "confidence": 0.8}
            lines = [f"{i}. {d['file_name']}" + (f" ({d['subject']})" if d.get("subject") not in (None, "unknown") else "")
                     + (f" - {d['chunks']} passages" if d.get("chunks") else "") for i, d in enumerate(docs[:40], 1)]
            more = f"\n…and {len(docs) - 40} more." if len(docs) > 40 else ""
            return {"response": f"{len(docs)} document(s){' about ' + filt if filt else ''}:\n" + "\n".join(lines) + more
                    + "\nSay \"summarise doc 2\" or \"in doc 2, what ...\".",
                    "data": {"documents": [d["file_name"] for d in docs]}, "confidence": 0.95}
        if op == "extract_values":
            scoped = re.search(r"\b(?:in|from|inside)\s+(?:the\s+|my\s+)?(?:[\w\-. ()]+\.(?:pdf|docx?|pptx?|txt|md|epub)|"
                               r"(?:doc(?:ument)?|paper|file)\s*#?\s*\d+)", raw, re.I)
            doc = None
            if scoped:
                doc, _ = lib.resolve(self.rag, scoped.group(0), getattr(self, "_last_docs", None))
            pool = lib.chunks_of(self.rag, doc) if doc else [c for d in lib.documents(self.rag) for c in lib.chunks_of(self.rag, d)]
            rows, stats = lib.extract_values(pool, re.sub(re.escape(scoped.group(0)), " ", raw) if scoped else raw,
                                             fallback_all=doc is not None)
            if not rows:
                return {"response": "I found no numbers with units near those words" + (f" in {doc['file_name']}." if doc else " in your documents."),
                        "data": {"rows": [], "document": doc["file_name"] if doc else None}, "confidence": 0.7}
            lines = ["| Value | Where | Context |", "|---|---|---|"]
            for r in rows[:25]:
                ctx = r["context"].replace("|", "/")[:140]
                lines.append(f"| {r['value']:g} {r['unit']} | {r['file']} p.{r['page']} | {ctx} |")
            summ = "; ".join(f"{u}: {v['n']} value(s), {v['min']:g}-{v['max']:g} (median {v['median']:g})" for u, v in stats.items())
            return {"response": "\n".join(lines) + f"\n{summ}." + (" (More below the first 25.)" if len(rows) > 25 else ""),
                    "data": {"rows": rows, "stats": stats, "document": doc["file_name"] if doc else None}, "confidence": 0.9}
        docs = getattr(self, "_last_docs", None) if re.search(r"\b(?:doc(?:ument)?|paper|file)\s*#?\s*\d+\b", raw, re.I) else None
        doc, alts = lib.resolve(self.rag, entities.get("document") or raw, docs)
        if doc is None:
            names = [d["file_name"] for d in lib.documents(self.rag)][:8]
            return {"response": "Which document? " + ("Your library has: " + ", ".join(names) + "." if names else
                                                      "Your library is empty - ingest some documents first."),
                    "data": {"needs_clarification": True}, "confidence": 0.5}
        note = f" (I picked {doc['file_name']}; also possible: {', '.join(a['file_name'] for a in alts)})" if alts else ""
        if op == "remove_document":
            if not entities.get("confirmed"):
                return {"response": f"Remove {doc['file_name']} from your library index? The file itself stays on disk.",
                        "data": {"document": doc["file_name"]}, "confidence": 0.9, "needs_confirmation": True,
                        "confirm_intent": "remove_document",
                        "confirm_entities": {"document": doc["file_name"], "confirmed": True, "raw_query": doc["file_name"]},
                        "confirm_label": f"remove {doc['file_name']}"}
            n = lib.remove(self.rag, doc)
            return {"response": f"Removed {doc['file_name']} ({n} passages) from the index. It comes back on the next ingest "
                                "unless you move it out of your documents folder.", "data": {"removed": n}, "confidence": 0.95}
        chunks = lib.chunks_of(self.rag, doc)
        if not chunks:
            return {"response": f"{doc['file_name']} has no readable passages in the index.", "data": {}, "confidence": 0.6}
        if op == "summarize_document":
            g = lib.summarise(self._answerer(), doc, chunks)
            self._remember_sources([dict(text=p.text, file_name=p.file_name, file_path=p.file_path, page=p.pages[0])
                                    for p in g.packed])
            return {"response": f"{doc['file_name']}{note}:\n" + g.full(),
                    "data": {"document": doc["file_name"], "verification": g.stats, "model_used": g.model_used},
                    "confidence": 0.9}
        q = re.sub(r"^\s*(?:in|from|according to|inside)\s+(?:the\s+)?[^,?]*?(?:\.(?:pdf|docx?|pptx?|txt|md|epub))?\s*[,:]\s*", "", raw, flags=re.I)
        q = q or raw
        hits = lib.search_in(self.rag, q, doc, 8)
        g = self._answerer().answer(q, hits)
        self._remember_sources([dict(text=p.text, file_name=p.file_name, file_path=p.file_path, page=p.pages[0]) for p in g.packed])
        return {"response": f"From {doc['file_name']}{note}:\n" + g.full(),
                "data": {"document": doc["file_name"], "verification": g.stats, "model_used": g.model_used},
                "confidence": 0.9}

    def _handle_search(self, entities: dict, context: dict) -> dict:
        """Search your documents and answer from what is found, with sources.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        query = (
            entities.get("query")
            or entities.get("raw_query")
            or context.get("raw_query", "")
        )
        if not query:
            return {"response": "What would you like me to look up?", "data": {}, "confidence": 0.0}

        # "debug" (or "show_scores") in entities opts into
        # the semantic/BM25 score breakdown per source and the retrieval
        # metrics — off by default because it roughly doubles the field
        # count of what's usually a short list of sources, and most
        # callers just want the answer.
        debug = bool(entities.get("debug") or entities.get("show_scores") or self._debug_scores)

        # natural-language switches ("turn on retrieval scores") and a
        # one-off ("show scores for X") - an alias sets the intent only, so the
        # phrase has to be read out of the query here.
        raw_text = str(entities.get("raw_query") or context.get("raw_query") or query)
        toggle = _SCORE_TOGGLE_RE.search(raw_text)
        if toggle:
            self._debug_scores = toggle.group(1).lower() == "on"
            state = "on" if self._debug_scores else "off"
            return {"response": f"Retrieval score breakdown is {state}.",
                    "data": {"debug_scores": self._debug_scores}, "confidence": 0.95}
        if _SCORE_ONCE_RE.search(raw_text) or _SCORE_ONCE_RE.search(query):
            debug = True
        cleaned = _SCORE_ONCE_RE.sub(" ", query).strip(" ,:-")
        if cleaned != query:
            query = cleaned
            if not query:
                return {"response": "What should I look up?", "data": {}, "confidence": 0.0}

        # "find the graph that shows X" / "which table lists Y"
        # is answered from figure/table chunks directly (no LLM synthesis).
        from modules.athena.pdf_structures import infer_content_type
        content_type = entities.get("content_type") or infer_content_type(query)
        if content_type in ("figure", "table"):
            structured = self._handle_structured_search(query, content_type, debug)
            if structured is not None:
                self._remember_sources((structured.get("data") or {}).get("sources"))
                return structured

        try:
            result = self.query_service.execute(query)
            data: dict = {
                "sources": [s.to_dict(include_score_breakdown=debug) for s in result.sources],
            }
            if debug and result.metrics is not None:
                data["metrics"] = result.metrics
            self._remember_sources(data["sources"])
            answer = result.answer
            elsewhere = self._laptop_hint(query, answer, data["sources"])
            if elsewhere:
                answer = f"{answer}\n\n{elsewhere['text']}"
                data["laptop_hits"] = elsewhere["hits"]
            if debug and data["sources"]:
                answer = f"{answer}\n\n{_format_score_breakdown(data['sources'], result.metrics)}"
            return {
                "response":   answer,
                "data":       data,
                "confidence": 0.9,
            }
        except Exception:
            logger.exception("Athena query failed for query=%r", query[:80])
            return {"response": "I had trouble searching your documents.", "data": {}, "confidence": 0.0}

    def _handle_structured_search(self, query: str, content_type: str, debug: bool) -> dict | None:
        """Figure/table lookup. Returns None to fall back to a normal search when
        the request can't be served this way (an error occurred).

        Args:
            query (str): The user's query.
            content_type (str): The kind of content, such as ``table`` or ``figure``.
            debug (bool): Whether to add how the results were rated.

        Returns:
            dict | None: Response dict with the reply text under ``response``.
        """
        noun = "figure" if content_type == "figure" else "table"
        try:
            if not self.rag.has_content_type(content_type):
                return {
                    "response": (
                        f"No {noun}s are indexed yet. Re-index your PDFs "
                        "(say \"ingest documents\") so I can find them."
                    ),
                    "data": {"sources": []}, "confidence": 0.4,
                }
            found = self.rag.search_by_content_type(query, content_type, n_results=3)
            if not found.results:
                return {"response": f"I couldn't find a {noun} matching that.",
                        "data": {"sources": []}, "confidence": 0.4}
            lines = []
            for r in found.results:
                m = r.metadata
                lines.append(f"{m.get('file_name', 'a document')}, page {m.get('page_number', '?')}: "
                             + r.document.split("\n", 1)[0])
            sources = [
                {"text": r.document, "file_name": r.metadata.get("file_name"),
                 "file_path": r.metadata.get("file_path"), "page": r.metadata.get("page_number"),
                 "subject": r.metadata.get("subject"), "module": r.metadata.get("module"),
                 "chunk_number": r.metadata.get("chunk_number"), "score": r.score,
                 **({"semantic_score": r.semantic_score} if debug else {})}
                for r in found.results
            ]
            return {"response": f"Best matching {noun}(s): " + " | ".join(lines),
                    "data": {"sources": sources, "content_type": content_type}, "confidence": 0.85}
        except Exception:
            logger.exception("Structured %s search failed; falling back to normal search.", noun)
            return None

    def _handle_ingest(self, entities: dict, context: dict) -> dict:
        """Read the documents of a folder into the library.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        data_dir = entities.get("data_dir") or entities.get("path")
        try:
            stats = self._ingest(data_dir)
            files = stats.get("total_files", 0)
            chunks = stats.get("total_chunks", 0)
            new = stats.get("new_files", 0)
            updated = stats.get("updated_files", 0)
            unchanged = stats.get("unchanged_files", 0)
            if files == 0:
                response = (
                    "No new documents to ingest — add files to your Athena "
                    "documents folder and try again."
                )
            elif new == 0 and updated == 0:
                # Every file was already up to date — say so
                # plainly rather than "processed N files" implying work
                # was done when nothing actually changed.
                response = f"Everything's already up to date ({unchanged} file(s) unchanged)."
            else:
                parts = []
                if new:
                    parts.append(f"{new} new")
                if updated:
                    parts.append(f"{updated} updated")
                if unchanged:
                    parts.append(f"{unchanged} unchanged")
                response = (
                    f"Ingestion complete: {', '.join(parts)} file(s), "
                    f"{chunks} chunk(s) added."
                )
            return {"response": response, "data": stats, "confidence": 1.0}
        except Exception:
            logger.exception("Athena ingestion failed for data_dir=%r", data_dir)
            return {
                "response": "I had trouble ingesting your documents.",
                "data": {},
                "confidence": 0.0,
            }

    def _remember_sources(self, sources) -> None:
        """Remember the sources of the last answer, for a citation or your feedback.

        Args:
            sources: The sources.
        """
        if isinstance(sources, list):
            self._last_sources = [s for s in sources if isinstance(s, dict)]

    _FEEDBACK_REQUIRED = ("file_name", "subject", "module", "page_number", "chunk_number")
    _ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3,
                 "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "last": -1}

    def _resolve_feedback_source(self, entities: dict):
        """The chunk a feedback request means: a complete metadata dict if the caller
        supplied one (a web UI holding a source dict), else one of the last
        search's sources picked by 1-based `index`, an ordinal word in the
        request ("the second source"), or a file name. Returns (metadata, None),
        or (None, question) when it can't tell which source was meant.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            The chunk a feedback request means: a complete metadata dict if the caller supplied one
                (a web UI holding a source dict), else one of the last search's sources picked by
                1-based `index`, an ordinal word in the request ("the second source"), or a file
                name.
        """
        e = dict(entities)
        if "page_number" not in e and e.get("page") is not None:
            e["page_number"] = e["page"]       # search results say "page", feedback said "page_number"
        if all(k in e for k in self._FEEDBACK_REQUIRED):
            return e, None
        sources = self._last_sources
        if not sources:
            return None, ("I need the source's file, subject, module, page, and chunk to record that.")
        raw = " ".join(str(entities.get(k) or "") for k in ("raw_query", "source", "which")).lower()
        idx = None
        v = entities.get("index")
        if isinstance(v, int) and not isinstance(v, bool):
            idx = v
        elif isinstance(v, str) and v.strip().lstrip("-").isdigit():
            idx = int(v)
        if idx is None:
            m = re.search(r"\b(?:source|result|number|no\.?|#)\s*(\d+)\b", raw) or re.search(r"\b(\d+)(?:st|nd|rd|th)\b", raw)
            if m:
                idx = int(m.group(1))
        if idx is None:
            m = re.search(r"\b(first|second|third|fourth|fifth|last|1st|2nd|3rd|4th|5th)\b", raw)
            if m:
                idx = self._ORDINALS[m.group(1)]
        chosen = None
        if idx is not None:
            n = len(sources)
            if idx == -1:
                chosen = sources[-1]
            elif 1 <= idx <= n:
                chosen = sources[idx - 1]
            else:
                return None, f"I only showed {n} source(s). Which one do you mean?"
        else:
            name = str(entities.get("file_name") or "").lower()
            if name:
                hits = [s for s in sources if name in str(s.get("file_name") or "").lower()]
                if len({h.get("file_name") for h in hits}) == 1:
                    chosen = hits[0]
            elif len(sources) == 1:
                chosen = sources[0]
        if chosen is None:
            return None, "Which source - the first, second, third? Or give me its file name."
        meta = {"file_name": chosen.get("file_name"), "subject": chosen.get("subject"),
                "module": chosen.get("module"), "page_number": chosen.get("page"),
                "chunk_number": chosen.get("chunk_number")}
        return {k: v for k, v in meta.items() if v is not None}, None

    @staticmethod
    def _feedback_polarity(entities: dict) -> bool:
        """Read whether you called a source useful; None when it isn't clear.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            bool: True for yes, False for no.
        """
        if "relevant" in entities:
            v = entities["relevant"]
            return v.strip().lower() in ("true", "yes", "1", "relevant") if isinstance(v, str) else bool(v)
        raw = str(entities.get("raw_query") or "").lower()
        if re.search(r"\b(?:not|n't|isn'?t|wasn'?t|irrelevant|useless|unhelpful|wrong|bad)\b", raw):
            return False
        return bool(re.search(r"\b(?:relevant|useful|helpful|good|right)\b", raw))

    def _handle_mark_feedback(self, entities: dict) -> dict:
        """Mark a previously-returned source as relevant or not. Works
        from a complete metadata dict, or - the path a person actually has -
        from the sources of the last search: "the second source wasn't relevant".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        metadata, question = self._resolve_feedback_source(entities)
        if metadata is None:
            return {"response": question, "data": {}, "confidence": 0.0}
        relevant = self._feedback_polarity(entities)
        try:
            self.rag.mark_feedback(metadata, relevant)
        except Exception:
            logger.exception("mark_feedback failed for entities=%r", entities)
            return {"response": "I couldn't record that feedback.", "data": {}, "confidence": 0.0}

        verb = "relevant" if relevant else "not relevant"
        name = metadata.get("file_name")
        what = f"the source from {name}" if name else "that source"
        return {
            "response": f"Noted — I'll treat {what} as {verb} going forward.",
            "data": {"file_name": name, "relevant": relevant}, "confidence": 0.9,
        }

    def _handle_literature_review(self, entities: dict) -> dict:
        """Write an overview of what your papers say on a subject.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        subject = str(entities.get("subject") or entities.get("topic") or "").strip()
        if not subject:
            named = re.search(r"\breview (?:of the literature )?(?:on|about|of|for) (.+?)[?.! ]*$", str(entities.get("raw_query") or entities.get("query") or ""), re.I)
            subject = named[1].strip() if named else ""
        if not subject:
            return {"response": "Which subject should I review?", "data": {}, "confidence": 0.0}
        try:
            result = self.synthesis.generate_literature_review(subject)
        except Exception:
            logger.exception("literature_review failed for subject=%r", subject)
            return {"response": "I had trouble generating that review.", "data": {}, "confidence": 0.0}
        return {"response": result["review"], "data": result, "confidence": 0.85}

    def _handle_research_gaps(self, entities: dict) -> dict:
        """Name questions that your papers on a subject leave open.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        subject = (entities.get("subject") or entities.get("topic") or "").strip()
        if not subject:
            return {"response": "Which subject should I look for gaps in?", "data": {}, "confidence": 0.0}
        try:
            result = self.synthesis.detect_research_gaps(subject)
        except Exception:
            logger.exception("research_gaps failed for subject=%r", subject)
            return {"response": "I had trouble analyzing that.", "data": {}, "confidence": 0.0}
        return {"response": result["gaps"], "data": result, "confidence": 0.85}

    def _handle_compare_documents(self, entities: dict, context: dict) -> dict:
        """Compare documents on a question.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        question = entities.get("query") or entities.get("question") or context.get("raw_query", "")
        file_names = entities.get("file_names") or entities.get("files") or []
        if isinstance(file_names, str):
            file_names = [f.strip() for f in file_names.split(",") if f.strip()]
        if len(file_names) < 2:
            return {
                "response": "Tell me which two or more documents to compare (by file name).",
                "data": {}, "confidence": 0.0,
            }
        try:
            result = self.synthesis.compare_documents(
                question or "How do these documents compare?",
                file_names, subject=entities.get("subject"),
            )
        except Exception:
            logger.exception("compare_documents failed for files=%r", file_names)
            return {"response": "I had trouble comparing those documents.", "data": {}, "confidence": 0.0}
        return {"response": result["answer"], "data": result, "confidence": 0.85}

    def _handle_get_citations(self, entities: dict) -> dict:
        """A bibliography for the sources of the MOST RECENT search this
        engine ran, or an explicit list passed in `entities["sources"]`
        (the shape a caller already holding a prior search response's
        `data["sources"]` can pass directly). File-based citations only —
        see modules/athena/services/citation_service.py's module
        docstring for why real academic metadata isn't available.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from modules.athena.services.citation_service import CitationRegistry

        sources = entities.get("sources") or self._last_sources
        if not sources:
            return {
                "response": "I don't have a recent search to build a bibliography from.",
                "data": {}, "confidence": 0.0,
            }
        registry = CitationRegistry()
        registry.add_sources(sources)
        fmt = (entities.get("format") or "apa").lower()
        text = registry.to_bibtex() if fmt == "bibtex" else registry.to_apa_style()
        if not text:
            return {"response": "No citable sources found.", "data": {}, "confidence": 0.5}
        return {
            "response": text,
            "data": {"format": fmt, "count": len(registry)},
            "confidence": 0.9,
        }

    # ------------------------------------------------------------------
    # Generated files
    # ------------------------------------------------------------------

    def _export_dir(self) -> str:
        """The folder where reports are saved.

        Returns:
            str: The folder where reports are saved.
        """
        from pathlib import Path
        from modules.athena.config import get_config
        return str(Path(get_config().data_dir).parent / "exports")

    def _handle_generate_report(self, entities: dict, context: dict) -> dict:
        """Write a report with sources and save it as Word, PDF or LaTeX.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from modules.athena import generation as gen

        raw = (entities.get("raw_query") or context.get("raw_query") or "")
        subject = (entities.get("subject") or entities.get("topic") or "").strip()
        fmt_entity = entities.get("format")
        if not subject or not fmt_entity:
            parsed_subject, parsed_fmt = gen.parse_report_request(raw)
            subject = subject or parsed_subject
            fmt_entity = fmt_entity or parsed_fmt
        if not subject:
            return {"response": "Which subject should the report cover?", "data": {}, "confidence": 0.0}
        try:
            fmt = gen.normalise_format(fmt_entity)
            model = gen.build_report_from_subject(self.synthesis, subject, entities.get("title"))
            outline_fn = (lambda m: gen.outline_with_llm(self.llm, m)) if fmt == "pptx" else None
            files = gen.render(model, fmt, self._export_dir(), subject, outline_fn)
        except gen.GenerationError as exc:
            return {"response": str(exc), "data": {}, "confidence": 0.3}
        except Exception:
            logger.exception("generate_report failed for subject=%r", subject)
            return {"response": "I had trouble creating that report.", "data": {}, "confidence": 0.0}
        return {
            "response": f"Your {fmt.upper() if fmt != 'latex' else 'LaTeX'} report on {subject} is ready: "
                        + ", ".join(files),
            "data": {"format": fmt, "files": files, "subject": subject,
                     "references": len(model.references)},
            "confidence": 0.9,
        }

    def _handle_methodology(self, entities: dict, context: dict) -> dict:
        """Draft how a question could be studied, and save it.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from modules.athena import generation as gen

        raw = (entities.get("raw_query") or context.get("raw_query") or "")
        question = (entities.get("question") or entities.get("topic") or entities.get("query") or "").strip()
        fmt_entity = entities.get("format")
        if not question:
            question = gen.parse_methodology_request(raw)
        if not fmt_entity:
            fmt_entity = gen.parse_report_request(raw)[1]
        try:
            fmt = gen.normalise_format(fmt_entity)
            method = gen.generate_methodology(self.llm, question)
            model = gen.methodology_to_report(method)
            outline_fn = (lambda m: gen.deterministic_outline(m)) if fmt == "pptx" else None
            files = gen.render(model, fmt, self._export_dir(), "methodology-" + question, outline_fn)
        except gen.GenerationError as exc:
            return {"response": str(exc), "data": {}, "confidence": 0.3}
        except Exception:
            logger.exception("methodology failed for question=%r", question[:80])
            return {"response": "I had trouble drafting that methodology.", "data": {}, "confidence": 0.0}
        return {
            "response": f"Methodology drafted: {method['research_question']} "
                        f"(design: {method['design']}). File: " + ", ".join(files),
            "data": {"methodology": method, "format": fmt, "files": files},
            "confidence": 0.85,
        }

    # ------------------------------------------------------------------
    # Citation graph
    # ------------------------------------------------------------------

    def _citation_service(self):
        """The part that finds out which of your papers cite each other, opened on first use.

        Returns:
            The part that finds out which of your papers cite each other, opened on first use.
        """
        if self._citation_graphs is None:
            from pathlib import Path
            from modules.athena.config import get_config
            from modules.athena.services.citation_graph_service import CitationGraphService
            cache = str(Path(get_config().cache_dir) / "citation_parse.json")
            self._citation_graphs = CitationGraphService(self.rag, cache)
        return self._citation_graphs

    def citation_graph(self, subject: str | None = None) -> dict:
        """The citation graph as a dict (nodes, links, stats) - what the web API serves.

        Args:
            subject (str | None): Subject line. Optional.

        Returns:
            dict: The citation graph as a dict (nodes, links, stats) - what the web API serves.
        """
        return self._citation_service().build(subject or None)

    def citation_graph_html(self, subject: str | None = None, focus: str | None = None) -> str:
        """The citation graph as a page.

        Args:
            subject (str | None): Subject line. Optional.
            focus (str | None): What to put in the middle. Optional.

        Returns:
            str: The citation graph as a page.
        """
        from modules.athena.citation_graph_view import render_html
        from modules.athena.services.citation_graph_service import find_node
        graph = self.citation_graph(subject)
        node, _ = find_node(graph, focus or "")
        return render_html(graph, node["id"] if node else None)

    def _handle_citation_graph(self, entities: dict, context: dict) -> dict:
        """Say which of your papers cite each other.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from datetime import date
        from modules.athena.citation_graph_view import write_graph_files
        from modules.athena.services import citation_graph_service as cg

        raw = str(entities.get("raw_query") or context.get("raw_query") or "")
        subject = str(entities.get("subject") or entities.get("topic") or "").strip()
        focus = str(entities.get("focus") or entities.get("paper") or entities.get("file_name") or "").strip()
        if not subject and not focus and raw:
            subject, focus = cg.parse_graph_request(raw)
        formats = ["html", "json"] + (["dot"] if re.search(r"\b(?:dot|graphviz)\b", raw, re.I)
                                      or str(entities.get("format") or "").lower() in ("dot", "graphviz") else [])
        try:
            if subject:
                known = {f["subject"].lower(): f["subject"] for f in self.rag.list_files()}
                if subject.lower() not in known:
                    have = ", ".join(sorted(known.values())) or "none yet"
                    return {"response": f"I don't have a subject called {subject}. Your subjects: {have}.",
                            "data": {}, "confidence": 0.3}
                subject = known[subject.lower()]
            graph = self.citation_graph(subject)
            node, candidates = cg.find_node(graph, focus) if focus else (None, [])
            if focus and node is None:
                names = "; ".join(c["label"] for c in candidates[:4])
                return {"response": ("Which paper do you mean: " + names + "?") if candidates
                        else f"I couldn't find a paper matching {focus}.", "data": {}, "confidence": 0.3}
            files = write_graph_files(graph, self._export_dir(), "citation-graph-" + (subject or "all"),
                                      date.today().isoformat(), tuple(formats), node["id"] if node else None)
        except Exception:
            logger.exception("citation_graph failed for subject=%r", subject)
            return {"response": "I had trouble building the citation graph.", "data": {}, "confidence": 0.0}
        text = cg.describe(graph, node)
        if graph["stats"]["documents"]:
            text += " Saved: " + ", ".join(files)
        return {"response": text, "data": {"files": files, "stats": graph["stats"], "subject": subject,
                                           "focus": node["file_name"] if node else None},
                "confidence": 0.9 if graph["stats"]["documents"] else 0.5}

    def _reading_store(self):
        """Return the reading-state store, opening it on first use.

        Returns:
            The reading-state store.
        """
        if self._reading is None:
            from modules.athena.config import get_config
            from modules.athena.reading import ReadingStore
            self._reading = ReadingStore(Path(get_config().cache_dir) / "reading.db")
        return self._reading

    def _library_files(self) -> list[str]:
        """Return the file names in the library.

        Returns:
            list[str]: File names.
        """
        try:
            return sorted({f.get("file_name") for f in self.rag.list_files(None) if f.get("file_name")})
        except Exception:
            logger.debug("library listing failed", exc_info=True)
            return []

    def _handle_reading_update(self, entities: dict, context: dict) -> dict:
        """Record where you are in a document ("I'm on page 40 of the PEM review", "mark X as read").

        Args:
            entities (dict): ``file_name`` (or ``title``), and ``page``, ``percent`` or ``state``.
            context (dict): Conversation context.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from modules.athena.reading import STATES, match_file
        raw = str(entities.get("raw_query") or context.get("raw_query") or "")
        name = str(entities.get("file_name") or entities.get("title") or entities.get("document") or "").strip()
        if not name:
            m = re.search(r"\b(?:of|reading|read|finished|started|paused?)\s+(?:the\s+)?(.+?)(?:\s+as\s+\w+)?$",
                          raw, re.I)
            name = m.group(1).strip(" .") if m else ""
        files = self._library_files()
        file_name = match_file(name, files) or (name if name in files else None)
        if not file_name:
            return {"response": f"I couldn't tell which document \"{name}\" is." if name
                    else "Which document?", "data": {"candidates": files[:10]}, "confidence": 0.4}
        page = entities.get("page")
        if page is None:
            m = re.search(r"\bpage\s+(\d+)\b", raw, re.I)
            page = m.group(1) if m else None
        percent = entities.get("percent")
        if percent is None:
            m = re.search(r"\b(\d{1,3})\s*%", raw)
            percent = m.group(1) if m else None
        state = str(entities.get("state") or "").lower() or None
        if state is None:
            if re.search(r"\b(?:finished|done with|read it)\b|\bas read\b", raw, re.I):
                state = "read"
            elif re.search(r"\b(?:pause|paused|put .* aside|stopped)\b", raw, re.I):
                state = "paused"
        if state is not None and state not in STATES:
            state = None
        try:
            page_n = int(page) if page is not None else None
            pct = float(percent) if percent is not None else None
        except (TypeError, ValueError):
            page_n, pct = None, None
        row = self._reading_store().set(file_name, state, page_n, pct)
        where = f", page {row['page']}" if row.get("page") else (f", {row['percent']:.0f}%" if row.get("percent") else "")
        return {"response": f"{file_name}: {row['state']}{where}.", "data": {"reading": row}, "confidence": 0.9}

    def _handle_reading_list(self, entities: dict) -> dict:
        """What you are reading, what you finished, and what in the library you haven't opened.

        Args:
            entities (dict): ``state`` to list one kind only. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        rows = self._reading_store().all()
        tracked = {r["file_name"] for r in rows}
        want = str(entities.get("state") or "").lower()
        unread = [f for f in self._library_files() if f not in tracked]
        lines = []
        for st, label in (("reading", "Reading"), ("paused", "Put aside"), ("read", "Finished")):
            if want and want != st:
                continue
            items = [r for r in rows if r["state"] == st]
            if items:
                lines.append(f"{label}: " + "; ".join(
                    r["file_name"] + (f" (p. {r['page']})" if r.get("page") else
                                      f" ({r['percent']:.0f}%)" if r.get("percent") else "") for r in items[:8]))
        if (not want or want == "unread") and unread:
            lines.append(f"Not opened yet ({len(unread)}): " + "; ".join(unread[:8]))
        if not lines:
            return {"response": "Nothing tracked yet. Tell me \"I'm reading <document>\".", "data": {},
                    "confidence": 0.7}
        return {"response": "\n".join(lines), "data": {"reading": rows, "unread": unread}, "confidence": 0.9}

    def _handle_find_disagreements(self, entities: dict, context: dict) -> dict:
        """Where documents in your library disagree about a topic, with the passages that clash.

        Args:
            entities (dict): ``topic`` (or ``query``).
            context (dict): Conversation context.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from modules.athena.reading import find_disagreements
        topic = str(entities.get("topic") or entities.get("query") or "").strip()
        if not topic:
            raw = str(entities.get("raw_query") or context.get("raw_query") or "")
            m = re.search(r"\b(?:about|on|regarding)\s+(.+?)\??$", raw, re.I)
            topic = m.group(1).strip() if m else ""
        if not topic:
            return {"response": "About what? For example: \"do my documents disagree about membrane humidity?\"",
                    "data": {}, "confidence": 0.4}
        try:
            res = self.rag.search(topic, n_results=12)
        except Exception:
            logger.exception("find_disagreements: search failed")
            return {"response": "I couldn't search the library right now.", "data": {}, "confidence": 0.0}
        hits = [(str((r.metadata or {}).get("file_name") or "?"), r.document) for r in getattr(res, "results", [])
                if r.document]
        if len({f for f, _ in hits}) < 2:
            return {"response": f"Only one document in the library talks about {topic}, so there's nothing to "
                                "compare.", "data": {"conflicts": []}, "confidence": 0.7}

        def _llm_json(prompt: str):
            """Ask the model and parse its JSON.

            Args:
                prompt (str): What the language model is asked.

            Returns:
                Any: The parsed reply.
            """
            return json.loads(self.synthesis._call_llm(prompt, "{}") or "{}")

        found = find_disagreements(topic, hits, _llm_json)
        if not found:
            return {"response": f"I didn't find documents contradicting each other about {topic}.",
                    "data": {"conflicts": [], "files": sorted({f for f, _ in hits})}, "confidence": 0.75}
        lines = [f"- {c['file_a']} says \"{c['claim_a']}\", but {c['file_b']} says \"{c['claim_b']}\""
                 + (f" ({c['why']})" if c["why"] else "") for c in found[:6]]
        return {"response": f"Where your documents disagree about {topic}:\n" + "\n".join(lines),
                "data": {"conflicts": found}, "confidence": 0.8}

    def _handle_translate_document(self, entities: dict) -> dict:
        """Translate a document of the library.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        file_name = (entities.get("file_name") or entities.get("file") or "").strip()
        target_language = (entities.get("target_language") or entities.get("language") or "").strip()
        if not file_name or not target_language:
            return {
                "response": "Which document, and which language should I translate it into?",
                "data": {}, "confidence": 0.0,
            }
        # Athena finds the text; translating it is writing, which is Metis's (metis_translate_text).
        try:
            chunks = self.rag.get_chunks_for_file(file_name, subject=entities.get("subject"), limit=60, strict=True)
        except ValueError as exc:
            return {"response": str(exc), "data": {}, "confidence": 0.0}
        except Exception:
            logger.exception("translate_document: could not read %r", file_name)
            chunks = []
        if not chunks:
            return {"response": f"I don't have \"{file_name}\" ingested to translate.",
                    "data": {"file_name": file_name, "target_language": target_language}, "confidence": 0.5}
        res = self.actions.request("metis_translate_text",
                                   {"text": "\n".join(chunks), "target_language": target_language},
                                   label=f"translate {file_name[:40]} into {target_language}")
        if res is None:
            return {"response": "Translation is done by Metis, which isn't available right now.",
                    "data": {}, "confidence": 0.0}
        if res.get("proposed"):
            return {"response": res["response"], "data": {"plan_id": res["proposed"]}, "confidence": 0.6}
        data = dict(res.get("data") or {}, file_name=file_name)
        return {"response": res.get("response", ""), "data": data, "confidence": res.get("confidence", 0.85)}

    def _handle_check_updates(self, entities: dict) -> dict:
        """"What's new since I last checked" — a dry preview,
        no ingestion performed.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        data_dir = entities.get("data_dir") or entities.get("path")
        try:
            changes = self.rag.get_changes_since_last_check(data_dir)
        except Exception:
            logger.exception("Athena check-updates failed for data_dir=%r", data_dir)
            return {"response": "I couldn't check for updates.", "data": {}, "confidence": 0.0}

        new_files = changes.get("new_files", [])
        updated_files = changes.get("updated_files", [])
        if not new_files and not updated_files:
            response = f"No changes — all {changes.get('unchanged_count', 0)} file(s) are up to date."
        else:
            parts = []
            if new_files:
                parts.append(f"{len(new_files)} new file(s): {', '.join(new_files[:5])}")
            if updated_files:
                parts.append(f"{len(updated_files)} updated file(s): {', '.join(updated_files[:5])}")
            response = "; ".join(parts) + ". Say \"ingest documents\" to index them."
        return {"response": response, "data": changes, "confidence": 0.9}

    def _handle_status(self) -> dict:
        """Say how many documents and passages the library holds.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            s = self.stats()
            chunks = s.get("total_chunks", 0)
            subjects = s.get("subjects", [])
            if chunks == 0:
                response = "Your document index is empty — nothing has been ingested yet."
            else:
                response = (
                    f"Your document index has {chunks} chunk(s) across "
                    f"{len(subjects)} subject(s): {', '.join(subjects) or 'none'}."
                )
            return {"response": response, "data": s, "confidence": 0.9}
        except Exception:
            logger.exception("Athena status check failed")
            return {"response": "I couldn't check your document index.", "data": {}, "confidence": 0.0}

    def configure_papers(self, cfg: dict, db_path: str, llm: Any = None) -> None:
        """Turn on paper discovery for the topics you follow.

        Args:
            cfg (dict): The ``athena.papers`` settings (``enabled``, ``sources``, ``docs_dir`` and limits).
            db_path (str): SQLite file for followed topics and papers already seen.
            llm (Any): Language model used to score relevance. Optional.
        """
        from modules.athena.papers_service import PaperDiscovery
        self.papers = PaperDiscovery(cfg, db_path, llm=llm, ingest=self._ingest,
                                     publish=lambda e, p: self.events.publish(e, p))
        if self.papers.paper_monitor is None:
            self.papers = None

    def run_background_jobs(self, now: Optional[float] = None) -> dict:
        """Run Athena's scheduled work (the daily paper check).

        Args:
            now (Optional[float]): Current time as a Unix timestamp. Optional.

        Returns:
            dict: What ran, such as ``{"papers": 2}``.
        """
        return self.papers.run_background_jobs(now) if self.papers is not None else {}

    def query_passages(self, params: dict) -> list[str]:
        """Library passages about a topic, for other modules through the Query Port (quizzes, reviews).

        Args:
            params (dict): ``query`` (the topic) and optional ``n`` (default 6).

        Returns:
            list[str]: Passage texts, best first.
        """
        q = str(params.get("query") or "").strip()
        if not q:
            return []
        res = self.rag.search(q, n_results=int(params.get("n") or 6))
        return [d for d in getattr(res, "documents", []) if d][: int(params.get("n") or 6)]

    def query_find_file(self, params: dict) -> Optional[str]:
        """Find a file on the laptop by exact name, using the laptop-wide index.

        Args:
            params (dict): ``name``, the file name to look for.

        Returns:
            Optional[str]: The full path, or None when the index has no such file.
        """
        name = str(params.get("name") or "").strip()
        if not name:
            return None
        from pathlib import Path as _P
        from modules.athena.scout import ScoutConfig, get_scout
        if not _P(ScoutConfig.load().db_path).exists():
            return None
        for h in get_scout().search(f'"{_P(name).stem}"', limit=10, names_only=True):
            if h.name.lower() == name.lower() and _P(h.path).is_file():
                return str(h.path)
        return None

    def query_library_documents(self, params: dict) -> list[dict]:
        """Documents in the library, for other modules through the Query Port.

        Args:
            params (dict): May hold ``subject`` to list one subject only.

        Returns:
            list[dict]: ``file_name``, ``subject``, ``module`` and ``chunk_count`` of each document.
        """
        subject = params.get("subject") or None
        return [{k: f.get(k) for k in ("file_name", "subject", "module", "chunk_count")}
                for f in self.rag.list_files(subject)]

    def query_reference_for(self, params: dict) -> Optional[dict]:
        """What the library knows about a source someone wants to cite, for other modules through the Query Port.

        Args:
            params (dict): ``source``: free text naming the work (a title, DOI, arXiv id or file name).

        Returns:
            Optional[dict]: The matching document's ``file_name``, ``subject``, ``title``, ``authors``, ``year``,
                ``doi`` and ``arxiv_id``, or None when no single document matches.
        """
        try:
            return self._citation_service().identity_for(str(params.get("source") or ""))
        except Exception:
            logger.debug("reference_for failed", exc_info=True)
            return None

    def get_context(self) -> dict:
        """Tell the other modules how full the library is.

        Returns:
            dict: A dictionary with ``athena_chunks``, ``athena_subjects``, ``athena_modules`` and
                ``athena_ready``.
        """
        try:
            s = self.stats()
            return {
                "athena_chunks":   s.get("total_chunks", 0),
                "athena_subjects": s.get("subjects", []),
                "athena_modules":  s.get("modules", []),
                "athena_ready":    s.get("total_chunks", 0) > 0,
            }
        except Exception:
            return {}

    def _query(self, q: str) -> str:
        """Run the full RAG pipeline and return the answer string.

        Args:
            q (str): The search query.

        Returns:
            str: The text.
        """
        result = self.query_service.execute(q)
        return result.answer

    def _ingest(self, data_dir: str | None = None) -> dict:
        """Ingest all documents under data_dir (or the configured default).

        Args:
            data_dir (str | None): Path of the data folder. Optional.

        Returns:
            dict: A dictionary with the details.
        """
        result = self.rag.ingest_directory(data_dir)
        if isinstance(result, dict) and (result.get("new_files") or result.get("updated_files")):
            self.events.publish("document_ingested", {
                "new_files": int(result.get("new_files") or 0),
                "updated_files": int(result.get("updated_files") or 0),
                "total_chunks": int(result.get("total_chunks") or 0),
                "folder": str(data_dir or ""),
            })
        return result

    def ingest_status(self) -> dict:
        """Live progress of the current (or most recent) ingestion.

        Returns:
            dict: A dictionary with the details.
        """
        return self.rag.progress.snapshot()

    def start_ingest_background(self, data_dir: str | None = None) -> bool:
        """Run an ingestion on a worker thread so the web UI isn't blocked for
        minutes. Returns False, starting nothing, if one is already running.
        Progress is read via ingest_status().

        Args:
            data_dir (str | None): Path of the data folder. Optional.

        Returns:
            bool: True if that was done, otherwise False.
        """
        import threading

        # Atomic claim: checking progress.running alone would let two quick
        # calls both pass before either thread has marked itself running.
        flag = self.__dict__.setdefault("_bg_ingest_flag", threading.Lock())
        if not flag.acquire(blocking=False):
            return False
        if self.rag.progress.snapshot()["running"] or self.rag._ingest_lock.locked():
            flag.release()
            return False

        # Mark the run as started NOW, before the thread is scheduled, so a
        # status poll right after this call never sees "idle".
        self.rag.progress.start(0)

        def _run() -> None:
            """Read the documents in the background."""
            try:
                self._ingest(data_dir)
            except Exception as exc:
                logger.exception("Background Athena ingestion failed for data_dir=%r", data_dir)
                self.rag.progress.finish(error=type(exc).__name__)
            finally:
                flag.release()

        threading.Thread(target=_run, daemon=True, name="AthenaIngest").start()
        return True

    def search_sources(self, query: str, n: int = 8) -> list[dict]:
        """Matching document passages, with no answer written.

        ``handle("search ...")`` retrieves and then asks the language model to
        write an answer. The web UI's cross-module search only wants the
        passages themselves, quickly, so this stops after retrieval.

        Args:
            query (str): The user's query.
            n (int): How many items to return. Defaults to ``8``.

        Returns:
            list[dict]: Matching document passages, with no answer written.
        """
        from modules.athena.models import SearchResults

        if not query or not query.strip():
            return []
        response = self.rag.search(query, n_results=max(1, int(n)))
        docs = SearchResults.from_rag_response(response).to_source_documents()
        return [d.to_dict() for d in docs]

    def stats(self) -> dict:
        """Return ChromaDB collection stats.

        Returns:
            dict: ChromaDB collection stats.
        """
        return self.rag.get_collection_stats()
