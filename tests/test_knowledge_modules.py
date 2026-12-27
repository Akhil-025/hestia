"""Athena grounded answers and one-document tools, Mnemosyne recall without a vector store and personal chat
context, Iris text-in-photos, photo questions and place names. No network, no Ollama, no Tesseract needed."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import citations
from modules.athena import grounded, library as lib
from modules.athena.models import SourceDocument


def S(text, name="fc.pdf", page=1, score=0.5, chunk=0, path=""):
    """Return the s.

    Args:
        text: The text to work on.
        name (str): Name to use. Defaults to ``'fc.pdf'``.
        page (int): Page to work on. Defaults to ``1``.
        score (float): The score. Defaults to ``0.5``.
        chunk (int): One text chunk. Defaults to ``0``.
        path (str): Filesystem path to work on. Defaults to ``''``.

    Returns:
        The s.
    """
    return SourceDocument(text=text, file_name=name, file_path=path or f"/docs/{name}", page_number=page,
                          subject="energy", module=None, chunk_number=chunk, score=score)


# ---------------------------------------------------------------- citations
class TestCitations:
    """Tests for citations."""
    SRC = {1: "The membrane was Nafion 212 and the cell reached a peak power density of 0.82 W/cm2 at 80 C.",
           2: "Platinum loading on the cathode was 0.4 mg/cm2."}

    def test_supported_sentence_kept_clean(self):
        """Test supported sentence kept clean."""
        text, st = citations.verify("The cell reached a peak power density of 0.82 W/cm2 at 80 C [1].", self.SRC)
        assert "⚠" not in text and st["supported"] == 1 and st["flagged"] == 0

    def test_wrong_number_flagged(self):
        """Test wrong number flagged."""
        text, st = citations.verify("The cell reached a peak power density of 1.2 W/cm2 [1].", self.SRC)
        assert "number 1.2 not in the cited source" in text and st["flagged"] == 1

    def test_unrelated_claim_flagged(self):
        """Test unrelated claim flagged."""
        text, st = citations.verify("Graphene bipolar plates halved the stack weight and cost [2].", self.SRC)
        assert "not clearly in the cited source" in text

    def test_bad_reference_removed(self):
        """Check behaviour with bad reference removed."""
        text, st = citations.verify("Platinum loading on the cathode was 0.4 mg/cm2 [7][2].", self.SRC)
        assert "[7]" not in text and "[2]" in text and st["bad_refs"] == 1

    def test_note(self):
        """Check that it note."""
        assert citations.note({"flagged": 2}).startswith("(⚠ 2")
        assert citations.note({"flagged": 0}) == ""

    def test_web_answer_engine_uses_it(self):
        """Check that web answer engine uses it."""
        from modules.prometheus.nav import answer
        import inspect
        assert "citations" in inspect.getsource(answer.AnswerEngine.verify)


# ---------------------------------------------------------------- grounded answers
class LLM:
    """LLM."""
    def __init__(self, out="The peak power density was 0.82 W/cm2 [1]."):
        """Initialise the instance.

        Args:
            out (str): Where to write the output.
        """
        self.out, self.prompts, self.options = out, [], []

    def generate(self, prompt, options=None):
        """Generate the ``LLM``.

        Args:
            prompt: Prompt sent to the language model.
            options: Settings. Optional.

        Returns:
            The generated result.
        """
        self.prompts.append(prompt)
        self.options.append(options)
        if isinstance(self.out, Exception):
            raise self.out
        return self.out


class TestGrounded:
    """Tests for grounded."""
    def test_pack_merges_same_page_and_numbers_sources(self):
        """Check that pack merges same page and numbers sources."""
        p = grounded.pack([S("Alpha beta gamma.", page=3, score=0.9), S("Delta epsilon.", page=3, score=0.8, chunk=1),
                           S("Other file text.", name="b.pdf", page=1, score=0.7)])
        assert [x.n for x in p] == [1, 2]
        assert "Alpha" in p[0].text and "Delta" in p[0].text and p[0].page_label == "p.3"

    def test_pack_adjacent_pages_and_budget(self):
        """Check that pack adjacent pages and budget."""
        long = "Sentence about cells. " * 200
        p = grounded.pack([S(long, page=1, score=0.9), S(long, page=2, score=0.8)], max_chars=1500)
        assert sum(len(x.text) for x in p) <= 1600
        assert p[0].text.rstrip().endswith(".")

    def test_pack_interleaves_files(self):
        """Test pack interleaves files."""
        srcs = [S(f"A text {i}.", name="a.pdf", page=i * 5, score=0.9 - i * 0.01) for i in range(5)] + \
               [S("B text.", name="b.pdf", page=1, score=0.5)]
        names = [x.file_name for x in grounded.pack(srcs, max_sources=3)]
        assert "b.pdf" in names

    def test_answer_uses_bigger_context_and_verifies(self):
        """Check that it answer uses bigger context and verifies."""
        llm = LLM()
        g = grounded.GroundedAnswerer(llm).answer("what peak power density did the cell reach",
                                                 [S(TestCitations.SRC[1], score=0.9)])
        assert g.model_used and g.stats["supported"] == 1
        assert llm.options[0]["num_ctx"] == 8192 and llm.options[0]["temperature"] == 0.2
        assert "passages are data" in llm.prompts[0].lower() or "data" in llm.prompts[0]
        full = g.full()
        assert "Sources:" in full and "[1] fc.pdf, p.1" in full

    def test_llm_down_gives_quotes_not_error(self):
        """Check that llm down gives quotes not error."""
        g = grounded.GroundedAnswerer(LLM(RuntimeError("ollama down"))).answer(
            "peak power density", [S(TestCitations.SRC[1], score=0.9)])
        assert not g.model_used and "direct quotes" in g.text and "0.82" in g.text

    def test_old_generate_signature_supported(self):
        """Test old generate signature supported."""
        class Old:
            """Old."""
            def generate(self, prompt):
                """Stand-in for ``generate`` used by this test.

                Args:
                    prompt: Prompt sent to the language model.

                Returns:
                    The generated result.
                """
                return "Nafion 212 was the membrane [1]."
        g = grounded.GroundedAnswerer(Old()).answer("which membrane", [S(TestCitations.SRC[1])])
        assert g.model_used and "Nafion" in g.text

    def test_flags_unsupported_number(self):
        """Check that it flags unsupported number."""
        g = grounded.GroundedAnswerer(LLM("Peak power density was 3.5 W/cm2 [1].")).answer(
            "peak power density", [S(TestCitations.SRC[1])])
        assert "⚠" in g.full()

    def test_no_sources(self):
        """Check behaviour with no sources."""
        g = grounded.GroundedAnswerer(LLM()).answer("anything", [])
        assert "No relevant information" in g.text

    def test_not_covered_is_said(self):
        """Check behaviour with not covered is said."""
        g = grounded.GroundedAnswerer(LLM("Nafion was used [1].")).answer(
            "tokamak plasma confinement stellarator", [S(TestCitations.SRC[1])])
        assert not g.covered and "indirectly" in g.text


# ---------------------------------------------------------------- library
class FakeCollection:
    """Fake collection used in place of the real one."""
    def __init__(self, rows):
        """Initialise the instance.

        Args:
            rows: Database rows.
        """
        self.rows = rows  # list of (text, meta)

    def get(self, where=None, include=None, limit=None):
        """Return the value.

        Args:
            where: The where. Optional.
            include: Whether to include. Optional.
            limit: Maximum number of items to return. Optional.

        Returns:
            The requested value.
        """
        def ok(m):
            """Stand-in for ``ok`` used by ``get``.

            Args:
                m: The m.

            Returns:
                The ok.
            """
            conds = where.get("$and", [where]) if where else []
            return all(m.get(k) == v for c in conds for k, v in c.items())
        sel = [(t, m) for t, m in self.rows if ok(m)]
        return {"documents": [t for t, _ in sel], "metadatas": [m for _, m in sel]}

    def query(self, **kw):
        """Query the ``FakeCollection``.

        Args:
            **kw: Extra keyword arguments, passed through.

        Raises:
            RuntimeError: When this point is reached.
        """
        raise RuntimeError("no embeddings in tests")


class FakeRAG:
    """Fake RAG used in place of the real one."""
    def __init__(self):
        """Initialise the instance."""
        meta = lambda f, p, c: {"file_name": f, "file_path": f"/docs/{f}", "page_number": p, "subject": "energy",
                                "chunk_number": c}
        self._collection = FakeCollection([
            ("Abstract. We test a PEM fuel cell with Nafion 212. Peak power density was 0.82 W/cm2.", meta("pemfc_review.pdf", 1, 0)),
            ("Results. Efficiency was 52 % at 0.6 V; at higher load the power density fell to 0.65 W/cm2.", meta("pemfc_review.pdf", 4, 1)),
            ("Conclusions. Water management limits performance above 1.5 A/cm2.", meta("pemfc_review.pdf", 6, 2)),
            ("Battery packs for UAVs reach 250 Wh/kg.", meta("uav_batteries.pdf", 2, 0)),
        ])
        self.deleted = []

    def list_document_sources(self):
        """List document sources.

        Returns:
            The document sources.
        """
        return [{"file_name": "pemfc_review.pdf", "subject": "energy", "file_path": "/docs/pemfc_review.pdf"},
                {"file_name": "uav_batteries.pdf", "subject": "energy", "file_path": "/docs/uav_batteries.pdf"}]

    def list_files(self):
        """List files.

        Returns:
            The files.
        """
        return [{"file_name": "pemfc_review.pdf", "subject": "energy", "chunk_count": 3},
                {"file_name": "uav_batteries.pdf", "subject": "energy", "chunk_count": 1}]

    def _embed(self, texts):
        """Embed the ``FakeRAG``.

        Args:
            texts: The texts.

        Returns:
            The result of embed.
        """
        return [[0.0]]

    def _delete_file_chunks(self, spec):
        """Delete file chunks.

        Args:
            spec: The spec.

        Returns:
            The result of delete file chunks.
        """
        self.deleted.append(spec)
        return 3

    def _rebuild_bm25(self):
        """Rebuild bm25."""
        pass


class TestLibrary:
    """Tests for library."""
    def test_documents_and_filter(self):
        """Test documents and filter."""
        rag = FakeRAG()
        assert [d["file_name"] for d in lib.documents(rag)] == ["pemfc_review.pdf", "uav_batteries.pdf"]
        assert [d["file_name"] for d in lib.documents(rag, "uav")] == ["uav_batteries.pdf"]
        assert lib.documents(rag)[0]["chunks"] == 3

    def test_resolve(self):
        """Check that it resolve."""
        rag = FakeRAG()
        assert lib.resolve(rag, "summarise pemfc_review.pdf")[0]["file_name"] == "pemfc_review.pdf"
        assert lib.resolve(rag, "summarise doc 2")[0]["file_name"] == "uav_batteries.pdf"
        assert lib.resolve(rag, "what does the batteries paper say")[0]["file_name"] == "uav_batteries.pdf"
        assert lib.resolve(rag, "summarise it")[0] is None

    def test_chunks_sorted_and_keyword_search(self):
        """Check that chunks sorted and keyword search."""
        rag = FakeRAG()
        doc = lib.resolve(rag, "pemfc_review.pdf")[0]
        ch = lib.chunks_of(rag, doc)
        assert [c.page_number for c in ch] == [1, 4, 6]
        hits = lib.search_in(rag, "water management", doc, 2)
        assert "Water management" in hits[0].text

    def test_extract_values(self):
        """Test extract values."""
        rag = FakeRAG()
        rows, stats = lib.extract_values(lib.chunks_of(rag, lib.resolve(rag, "pemfc_review.pdf")[0]), "power density")
        vals = sorted(r["value"] for r in rows)
        assert 0.82 in vals and 0.65 in vals
        assert any(v["n"] >= 2 for v in stats.values())

    def test_remove(self):
        """Check that it remove."""
        rag = FakeRAG()
        assert lib.remove(rag, {"file_name": "uav_batteries.pdf", "subject": "energy"}) == 3
        assert rag.deleted[0]["file_name"] == "uav_batteries.pdf"


def athena():
    """Return the athena.

    Returns:
        The athena.
    """
    from modules.athena.engine import AthenaEngine
    e = AthenaEngine.__new__(AthenaEngine)
    e.rag = FakeRAG()
    e.llm = LLM("Water management limits performance above 1.5 A/cm2 [1].")
    e._remember_sources = lambda *a, **k: None
    return e


class TestAthenaHandlers:
    """Tests for athena handlers."""
    def test_registered(self):
        """Test registered."""
        from modules.athena.engine import AthenaEngine
        e = AthenaEngine.__new__(AthenaEngine)
        for i in ("athena_library", "summarize_document", "ask_document", "athena_extract_values", "remove_document"):
            assert e.can_handle(i)

    def test_library(self):
        """Test library."""
        r = athena()._handle_document("library", {"raw_query": "what documents do I have"}, {})
        assert "2 document(s)" in r["response"] and "1. pemfc_review.pdf" in r["response"]

    def test_ask_document(self):
        """Check that it ask document."""
        r = athena()._handle_document("ask_document", {"raw_query": "in pemfc_review.pdf, what limits performance?"}, {})
        assert r["response"].startswith("From pemfc_review.pdf") and "Sources:" in r["response"]
        assert r["data"]["verification"]["supported"] == 1

    def test_summarise(self):
        """Test summarise."""
        r = athena()._handle_document("summarize_document", {"raw_query": "summarise the pemfc review"}, {})
        assert "pemfc_review.pdf" in r["response"] and r["data"]["model_used"]

    def test_which_document(self):
        """Test which document."""
        r = athena()._handle_document("summarize_document", {"raw_query": "summarise it"}, {})
        assert r["data"]["needs_clarification"] and "pemfc_review.pdf" in r["response"]

    def test_extract_values_library_and_scoped(self):
        """Check that extract values library and scoped."""
        e = athena()
        r = e._handle_document("extract_values", {"raw_query": "extract all power density values from my papers"}, {})
        assert "| Value |" in r["response"] and "0.82" in r["response"]
        r2 = e._handle_document("extract_values", {"raw_query": "list energy density values in uav_batteries.pdf"}, {})
        assert r2["data"]["document"] == "uav_batteries.pdf" and "250 Wh/kg" in r2["response"]

    def test_remove_needs_confirmation(self):
        """Check that it remove needs confirmation."""
        e = athena()
        r = e._handle_document("remove_document", {"raw_query": "remove uav_batteries.pdf from my library"}, {})
        assert r["needs_confirmation"] and r["confirm_intent"] == "remove_document" and not e.rag.deleted
        r2 = e.handle(r["confirm_intent"], r["confirm_entities"], {})
        assert "Removed uav_batteries.pdf" in r2["response"] and e.rag.deleted


# ---------------------------------------------------------------- Mnemosyne
class MemDB:
    """Mem DB."""
    def __init__(self):
        """Initialise the instance."""
        self.facts = [
            {"key": "user_name", "value": "Arjun", "created_at": "2026-01-01", "source": "user", "confidence": 1.0},
            {"key": "favourite_cad_tool", "value": "SolidWorks", "created_at": "2026-01-02", "source": "user", "confidence": 1.0},
            {"key": "thesis_topic", "value": "PEM fuel cell UAV", "created_at": "2026-01-03", "source": "user", "confidence": 1.0},
        ]

    def get_all_facts(self, n):
        """Return the all facts.

        Args:
            n: How many items to return.

        Returns:
            The all facts.
        """
        return self.facts

    def get_recent_summaries(self, n):
        """Return the recent summaries.

        Args:
            n: How many items to return.

        Returns:
            The recent summaries.
        """
        return [{"id": 7, "topic": "printer", "content": "We tuned the Prusa retraction to 0.8 mm.", "created_at": "x"}]

    def get_fact(self, key):
        """Return the fact.

        Args:
            key: Lookup key.

        Returns:
            The fact.
        """
        return next((f for f in self.facts if f["key"] == key), None)

    def get_recent_interactions(self, n):
        """Return the recent interactions.

        Args:
            n: How many items to return.

        Returns:
            The recent interactions.
        """
        return [{"query": "hi", "response": "Hello Arjun"}]


def mnemo():
    """Return the mnemo.

    Returns:
        The mnemo.
    """
    from modules.mnemosyne.engine import MnemosyneEngine
    m = MnemosyneEngine.__new__(MnemosyneEngine)
    m.db = MemDB()
    m.vector_store = None
    m.get_top_facts_scored = lambda n: []
    return m


class TestMnemosyne:
    """Tests for mnemosyne."""
    def test_keyword_recall_without_vector_store(self):
        """Check that keyword recall without vector store."""
        hits = mnemo()._keyword_recall("which CAD tool do I like", 3)
        assert hits and hits[0]["text"] == "SolidWorks" and 0.5 <= hits[0]["score"] <= 1.0

    def test_keyword_recall_summaries(self):
        """Test keyword recall summaries."""
        hits = mnemo()._keyword_recall("prusa retraction", 3)
        assert any(h["metadata"]["type"] == "summary" for h in hits)

    def test_keyword_recall_nothing(self):
        """Test keyword recall nothing."""
        assert mnemo()._keyword_recall("zebra quantum", 3) == []

    def test_personal_context(self):
        """Test personal context."""
        ctx = mnemo().personal_context("what's my favourite CAD tool")
        assert "The user's name is Arjun." in ctx and "SolidWorks" in ctx and "Recent conversation" in ctx

    def test_core_chat_prompt_uses_memory(self):
        """Check that core chat prompt uses memory."""
        from modules.hestia.core_module import CoreModule
        c = CoreModule.__new__(CoreModule)
        c._memory = mnemo()
        p = c._chat_prompt("what's my favourite CAD tool")
        assert "SolidWorks" in p and "Never invent personal details" in p and p.rstrip().endswith("Hestia:")

    def test_core_chat_prompt_without_memory(self):
        """Check that core chat prompt without memory."""
        from modules.hestia.core_module import CoreModule
        c = CoreModule.__new__(CoreModule)
        c._memory = None
        prompt = c._chat_prompt("hi")
        assert prompt.startswith("You are Hestia. Answer concisely in 1-2 sentences.") and prompt.endswith("\n\nQuestion: hi")
        assert "never say that you did" in prompt       # chat can't search or save, so it must not claim to


# ---------------------------------------------------------------- Iris
@pytest.fixture
def irisdb(tmp_path):
    """Provide irisdb for the tests.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.

    Returns:
        The irisdb.
    """
    from modules.iris.db import IrisDB
    db = IrisDB(str(tmp_path / "iris.db"))
    from PIL import Image
    paths = []
    for i, name in enumerate(["receipt.png", "beach.jpg", "whiteboard.jpg"]):
        p = tmp_path / name
        Image.new("RGB", (40, 30), (200, 200, 200)).save(p)
        paths.append(p)
        fid = db.insert_file(str(p), f"h{i}", f"p{i}", 100, "image", "image/png")
        db._conn.execute("UPDATE files SET caption=? WHERE id=?",
                         (["a printed receipt", "people on a beach", "a whiteboard with notes"][i], fid))
    db._conn.execute("UPDATE files SET gps_lat=15.55, gps_lon=73.75 WHERE id=2")
    db._conn.commit()
    return db


class TestIrisOCR:
    """Tests for iris OCR."""
    def test_looks_textual(self):
        """Test looks textual."""
        from modules.iris import ocr
        assert ocr.looks_textual("a printed receipt", "", "x.jpg")
        assert ocr.looks_textual("", "", "Screenshot 2026-01-01.png")
        assert not ocr.looks_textual("a dog on grass", "dog, grass", "IMG_1.jpg")

    def test_read_text_falls_back_to_vision(self, monkeypatch):
        """Check that it read text falls back to vision.

        Args:
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        from modules.iris import ocr
        monkeypatch.setattr(ocr, "tesseract_available", lambda: False)
        text, eng = ocr.read_text("x.png", lambda p, prompt: "TOTAL  12.50\n\n\nThank you")
        assert eng == "vision" and "TOTAL" in text

    def test_read_text_prefers_tesseract(self, monkeypatch):
        """Check that it read text prefers tesseract.

        Args:
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        from modules.iris import ocr
        monkeypatch.setattr(ocr, "tesseract_available", lambda: True)
        monkeypatch.setattr(ocr, "tesseract_text", lambda p, lang="eng": "INVOICE 42")
        assert ocr.read_text("x.png", lambda *a: "nope") == ("INVOICE 42", "tesseract")

    def test_nothing_available(self, monkeypatch):
        """Test nothing available.

        Args:
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        from modules.iris import ocr
        monkeypatch.setattr(ocr, "tesseract_available", lambda: False)
        assert ocr.read_text("x.png", None) == ("", "")


class TestIrisDB:
    """Tests for iris DB."""
    def test_text_and_place_methods(self, irisdb):
        """Test text and place methods.

        Args:
            irisdb: The irisdb.
        """
        irisdb.set_ocr_text(1, "INVOICE 42 total 12.50", "tesseract")
        assert [r["id"] for r in irisdb.search_files_by_text("invoice total")] == [1]
        assert irisdb.search_files_by_text("invoice banana") == []
        assert {r["id"] for r in irisdb.files_needing_ocr(10, False)} == {2, 3}
        assert [r["id"] for r in irisdb.files_needing_place()] == [2]
        irisdb.set_location_name(2, "Calangute, Goa, IN")
        assert irisdb.distinct_places() == ["Calangute, Goa, IN"]
        assert [r["id"] for r in irisdb.search_files_by_place("Goa")] == [2]
        assert irisdb.files_needing_place() == []
        assert irisdb.latest_file()["id"] in (1, 2, 3)

    def test_place_cache(self, irisdb):
        """Test place cache.

        Args:
            irisdb: The irisdb.
        """
        irisdb.set_place_cache(15.55, 73.75, "Calangute, Goa, IN")
        assert irisdb.get_place_cache(15.55, 73.75) == "Calangute, Goa, IN"


class TestPlaces:
    """Tests for places."""
    def test_offline_package(self, irisdb, monkeypatch):
        """Test offline package.

        Args:
            irisdb: The irisdb.
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        from modules.iris.places import Places
        p = Places(irisdb)
        p._rg_checked, p._rg = True, SimpleNamespace(
            search=lambda pts, mode=1, verbose=False: [{"name": "Calangute", "admin1": "Goa", "cc": "IN"}])
        assert p.available and p.name(15.551, 73.752) == "Calangute, Goa, IN"
        assert irisdb.get_place_cache(15.55, 73.75) == "Calangute, Goa, IN"

    def test_offline_only_by_default(self, irisdb):
        """Check that offline only by default.

        Args:
            irisdb: The irisdb.
        """
        from modules.iris.places import Places
        p = Places(irisdb)
        p._rg_checked, p._rg = True, None
        assert not p.available and p.name(1.0, 2.0) is None

    def test_online_uses_cache_second_time(self, irisdb):
        """Check that online uses cache second time.

        Args:
            irisdb: The irisdb.
        """
        from modules.iris.places import Places
        calls = []

        def get(url, **kw):
            """Stand-in for ``get`` used by this test.

            Args:
                url: URL to fetch or open.
                **kw: Extra keyword arguments, passed through.

            Returns:
                The requested value.
            """
            calls.append(url)
            return SimpleNamespace(status_code=200, json=lambda: {"address": {"city": "Pune", "state": "Maharashtra",
                                                                              "country_code": "in"}}, raise_for_status=lambda: None)
        p = Places(irisdb, online=True, http_get=get)
        p._rg_checked, p._rg = True, None
        first = p.name(18.52, 73.85)
        assert first and "Pune" in first
        assert Places(irisdb, online=True, http_get=get).name(18.52, 73.85) == first and len(calls) == 1


def iris(irisdb, vision=None):
    """Return the iris.

    Args:
        irisdb: The irisdb.
        vision: The vision. Optional.

    Returns:
        The iris.
    """
    from modules.iris.iris_engine import IrisEngine
    e = IrisEngine.__new__(IrisEngine)
    e.db = irisdb
    e.config = SimpleNamespace(ocr_lang="eng", places_online=False, ocr_on_analyse=True)
    e.analyser = SimpleNamespace(vision_prompt=vision) if vision else None
    return e


class TestIrisEngine:
    """Tests for iris engine."""
    def test_can_handle(self, irisdb):
        """Check that it can handle.

        Args:
            irisdb: The irisdb.
        """
        e = iris(irisdb)
        for i in ("iris_read_text", "ask_photo", "iris_scan_text", "resolve_places"):
            assert e.can_handle(i)

    def test_read_text_photo_number(self, irisdb, monkeypatch):
        """Check that it read text photo number.

        Args:
            irisdb: The irisdb.
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        from modules.iris import ocr
        monkeypatch.setattr(ocr, "tesseract_available", lambda: False)
        e = iris(irisdb, vision=lambda p, prompt: "TOTAL 12.50")
        r = e.handle("iris_read_text", {"raw_query": "read the text in photo 1"}, {})
        assert "TOTAL 12.50" in r["response"] and r["data"]["engine"] == "vision"
        assert irisdb.search_files_by_text("total")[0]["id"] == 1

    def test_read_text_needs_target(self, irisdb):
        """Check that it read text needs target.

        Args:
            irisdb: The irisdb.
        """
        r = iris(irisdb).handle("read_text", {"raw_query": "read the text"}, {})
        assert r["data"]["needs_clarification"]

    def test_ask_photo(self, irisdb):
        """Check that it ask photo.

        Args:
            irisdb: The irisdb.
        """
        seen = {}

        def vision(path, prompt):
            """Stand-in for ``vision`` used by this test.

            Args:
                path: Filesystem path to work on.
                prompt: Prompt sent to the language model.

            Returns:
                The vision.
            """
            seen["prompt"] = prompt
            return "Three people."
        r = iris(irisdb, vision).handle("ask_photo", {"raw_query": "in photo 2, how many people are there?"}, {})
        assert r["response"].endswith("Three people.") and "how many people" in seen["prompt"]

    def test_ask_photo_without_vision(self, irisdb):
        """Check that it ask photo without vision.

        Args:
            irisdb: The irisdb.
        """
        r = iris(irisdb).handle("ask_photo", {"raw_query": "in photo 2, how many people?"}, {})
        assert "vision model" in r["response"]

    def test_scan_text(self, irisdb, monkeypatch):
        """Test scan text.

        Args:
            irisdb: The irisdb.
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        from modules.iris import ocr
        monkeypatch.setattr(ocr, "tesseract_available", lambda: False)
        r = iris(irisdb, vision=lambda p, prompt: "MEETING NOTES" if "whiteboard" in p else "").handle(
            "scan_text", {"raw_query": "make the text in my photos searchable"}, {})
        assert r["data"]["read"] == 2 and r["data"]["with_text"] == 1   # receipt + whiteboard, not the beach
        again = iris(irisdb).handle("scan_text", {"raw_query": "scan my screenshots"}, {})
        assert again["data"]["read"] == 0

    def test_resolve_places_needs_geocoder(self, irisdb, monkeypatch):
        """Check that it resolve places needs geocoder.

        Args:
            irisdb: The irisdb.
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        import modules.iris.places as places
        monkeypatch.setattr(places.Places, "_offline", lambda self: None)
        r = iris(irisdb).handle("resolve_places", {"raw_query": "name the places"}, {})
        assert "reverse_geocoder" in r["response"]

    def test_resolve_places(self, irisdb, monkeypatch):
        """Check that it resolve places.

        Args:
            irisdb: The irisdb.
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        import modules.iris.places as places
        fake = SimpleNamespace(search=lambda pts, mode=1, verbose=False: [{"name": "Calangute", "admin1": "Goa", "cc": "IN"}])
        monkeypatch.setattr(places.Places, "_offline", lambda self: fake)
        r = iris(irisdb).handle("resolve_places", {"raw_query": "name the places in my photos"}, {})
        assert r["data"]["named"] == 1 and "Calangute" in r["response"]

    def test_search_helpers(self, irisdb):
        """Check that it search helpers.

        Args:
            irisdb: The irisdb.
        """
        irisdb.set_ocr_text(1, "INVOICE 42", "tesseract")
        irisdb.set_location_name(2, "Calangute, Goa, IN")
        e = iris(irisdb)
        assert [r["id"] for r in e._text_matches('find the screenshot that says "invoice 42"', 5)] == [1]
        assert [r["id"] for r in e._place_matches("photos from goa", 5)] == [2]
        assert e._place_matches("photos of my dog", 5) == []
