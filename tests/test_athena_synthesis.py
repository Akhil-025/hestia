# tests/test_athena_synthesis.py
"""
Tests for modules/athena/services/synthesis_service.py and the corresponding AthenaEngine intent handlers.
"""
import os
import sys
import shutil
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from test_athena import _ensure_stubs, make_engine  # noqa: E402
_ensure_stubs()

from modules.athena.services.synthesis_service import SynthesisService  # noqa: E402


class _FakeRAG:
    """Controls exactly what list_files/get_chunks_for_file return."""

    def __init__(self, files_by_subject=None, chunks_by_file=None):
        """Initialise the instance.

        Args:
            files_by_subject: The files by subject. Optional.
            chunks_by_file: Path of the chunks by. Optional.
        """
        self.files_by_subject = files_by_subject or {}
        self.chunks_by_file = chunks_by_file or {}

    def list_files(self, subject=None):
        """List files.

        Args:
            subject: Subject line. Optional.

        Returns:
            The files.
        """
        return self.files_by_subject.get(subject, [])

    def get_chunks_for_file(self, file_name, subject=None, limit=15):
        """Return the chunks for file.

        Args:
            file_name: The file name.
            subject: Subject line. Optional.
            limit (int): Maximum number of items to return. Defaults to ``15``.

        Returns:
            The chunks for file.
        """
        return self.chunks_by_file.get(file_name, [])


class _FakeAI:
    """Fake AI used in place of the real one."""
    def __init__(self, response="A synthesized response.", error=None):
        """Initialise the instance.

        Args:
            response (str): Response to inspect. Defaults to ``'A synthesized response.'``.
            error: The error. Optional.
        """
        self.response = response
        self.error = error
        self.prompts = []

    def generate(self, prompt):
        """Generate the ``_FakeAI``.

        Args:
            prompt: Prompt sent to the language model.

        Returns:
            The generated result.
        """
        self.prompts.append(prompt)
        return {"text": self.response, "error": self.error}


class _ExplodesAI:
    """Explodes AI."""
    def generate(self, prompt):
        """Generate the ``_ExplodesAI``.

        Args:
            prompt: Prompt sent to the language model.

        Raises:
            RuntimeError: When this point is reached.
        """
        raise RuntimeError("ollama down")


# ---------------------------------------------------------------------------
# generate_literature_review
# ---------------------------------------------------------------------------

def test_literature_review_with_no_ingested_files_says_so():
    """Check that literature review with no ingested files says so."""
    rag = _FakeRAG()
    service = SynthesisService(rag, _FakeAI())
    result = service.generate_literature_review("thermodynamics")
    assert "don't have any documents" in result["review"]
    assert result["sources"] == []


def test_literature_review_gathers_all_files_under_the_subject():
    """Check that literature review gathers all files under the subject."""
    rag = _FakeRAG(
        files_by_subject={"thermo": [{"file_name": "a.pdf"}, {"file_name": "b.pdf"}]},
        chunks_by_file={"a.pdf": ["Content A about entropy."], "b.pdf": ["Content B about enthalpy."]},
    )
    ai = _FakeAI(response="Both papers discuss thermodynamic properties.")
    service = SynthesisService(rag, ai)
    result = service.generate_literature_review("thermo")
    assert result["review"] == "Both papers discuss thermodynamic properties."
    assert set(result["sources"]) == {"a.pdf", "b.pdf"}
    assert "a.pdf" in ai.prompts[0]
    assert "Content A" in ai.prompts[0]


def test_literature_review_survives_llm_failure():
    """Check that literature review survives llm failure."""
    rag = _FakeRAG(
        files_by_subject={"thermo": [{"file_name": "a.pdf"}]},
        chunks_by_file={"a.pdf": ["Content A."]},
    )
    service = SynthesisService(rag, _ExplodesAI())
    result = service.generate_literature_review("thermo")
    assert "trouble generating" in result["review"]


def test_literature_review_survives_an_llm_error_field():
    """Check that literature review survives an llm error field."""
    rag = _FakeRAG(
        files_by_subject={"thermo": [{"file_name": "a.pdf"}]},
        chunks_by_file={"a.pdf": ["Content A."]},
    )
    ai = _FakeAI(response="", error="connection refused")
    service = SynthesisService(rag, ai)
    result = service.generate_literature_review("thermo")
    assert "trouble generating" in result["review"]


def test_literature_review_skips_files_with_no_actual_content():
    """Check that literature review skips files with no actual content."""
    rag = _FakeRAG(
        files_by_subject={"thermo": [{"file_name": "empty.pdf"}, {"file_name": "a.pdf"}]},
        chunks_by_file={"empty.pdf": [], "a.pdf": ["Real content here."]},
    )
    service = SynthesisService(rag, _FakeAI())
    result = service.generate_literature_review("thermo")
    assert result["sources"] == ["a.pdf"]


# ---------------------------------------------------------------------------
# detect_research_gaps
# ---------------------------------------------------------------------------

def test_research_gaps_with_no_ingested_files_says_so():
    """Check that research gaps with no ingested files says so."""
    rag = _FakeRAG()
    service = SynthesisService(rag, _FakeAI())
    result = service.detect_research_gaps("thermo")
    assert "don't have any documents" in result["gaps"]


def test_research_gaps_prompt_instructs_against_inventing_gaps():
    """Check that research gaps prompt instructs against inventing gaps."""
    rag = _FakeRAG(
        files_by_subject={"thermo": [{"file_name": "a.pdf"}]},
        chunks_by_file={"a.pdf": ["Content."]},
    )
    ai = _FakeAI(response="No gaps mentioned in the sources.")
    service = SynthesisService(rag, ai)
    service.detect_research_gaps("thermo")
    assert "do not invent gaps" in ai.prompts[0].lower() or "SOURCES THEMSELVES" in ai.prompts[0]


def test_research_gaps_survives_llm_failure():
    """Check that research gaps survives llm failure."""
    rag = _FakeRAG(
        files_by_subject={"thermo": [{"file_name": "a.pdf"}]},
        chunks_by_file={"a.pdf": ["Content."]},
    )
    service = SynthesisService(rag, _ExplodesAI())
    result = service.detect_research_gaps("thermo")
    assert "trouble analyzing" in result["gaps"]


# ---------------------------------------------------------------------------
# compare_documents
# ---------------------------------------------------------------------------

def test_compare_documents_with_two_real_files():
    """Check that compare documents with two real files."""
    rag = _FakeRAG(chunks_by_file={
        "a.pdf": ["Method A uses finite elements."],
        "b.pdf": ["Method B uses finite differences."],
    })
    ai = _FakeAI(response="A uses FEM while B uses FDM.")
    service = SynthesisService(rag, ai)
    result = service.compare_documents("compare methods", ["a.pdf", "b.pdf"])
    assert result["answer"] == "A uses FEM while B uses FDM."
    assert set(result["compared"]) == {"a.pdf", "b.pdf"}
    assert result["missing"] == []


def test_compare_documents_reports_missing_files():
    """Check that compare documents reports missing files."""
    rag = _FakeRAG(chunks_by_file={"a.pdf": ["Content A."]})
    service = SynthesisService(rag, _FakeAI())
    result = service.compare_documents("compare", ["a.pdf", "nonexistent.pdf"])
    assert "nonexistent.pdf" in result["missing"]
    assert "I need at least two" in result["answer"]


def test_compare_documents_requires_at_least_two_with_content():
    """Check that compare documents requires at least two with content."""
    rag = _FakeRAG(chunks_by_file={"a.pdf": ["Content A."]})
    service = SynthesisService(rag, _FakeAI())
    result = service.compare_documents("compare", ["a.pdf"])
    assert "at least two" in result["answer"]


def test_compare_documents_prompt_includes_both_file_names():
    """Check that compare documents prompt includes both file names."""
    rag = _FakeRAG(chunks_by_file={
        "a.pdf": ["Content A."], "b.pdf": ["Content B."],
    })
    ai = _FakeAI()
    service = SynthesisService(rag, ai)
    service.compare_documents("compare", ["a.pdf", "b.pdf"])
    assert "a.pdf" in ai.prompts[0]
    assert "b.pdf" in ai.prompts[0]


def test_compare_documents_survives_llm_failure():
    """Check that compare documents survives llm failure."""
    rag = _FakeRAG(chunks_by_file={
        "a.pdf": ["Content A."], "b.pdf": ["Content B."],
    })
    service = SynthesisService(rag, _ExplodesAI())
    result = service.compare_documents("compare", ["a.pdf", "b.pdf"])
    assert "trouble comparing" in result["answer"]


# ---------------------------------------------------------------------------
# End-to-end via AthenaEngine (real ingestion, fake LLM from test_athena)
# ---------------------------------------------------------------------------

def _write_and_ingest(engine, tmp, subfolder, filename, text):
    """Write and ingest.

    Args:
        engine: The engine under test or in use.
        tmp: The tmp.
        subfolder: The subfolder.
        filename: Name of the file.
        text: The text to work on.
    """
    path = os.path.join(tmp, "documents", subfolder, filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    engine.handle("ingest", {}, {})


def test_literature_review_intent_end_to_end():
    """Check that literature review intent end to end."""
    tmp = tempfile.mkdtemp()
    try:
        engine = make_engine(tmp)
        _write_and_ingest(
            engine, tmp, "Bio", "notes.txt",
            "The mitochondria is the powerhouse of the cell and produces ATP through respiration.",
        )
        result = engine.handle("literature_review", {"subject": "Bio"}, {})
        assert result["confidence"] > 0
        assert result["response"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_literature_review_intent_without_subject_asks_for_one():
    """Check that literature review intent without subject asks for one."""
    tmp = tempfile.mkdtemp()
    try:
        engine = make_engine(tmp)
        result = engine.handle("literature_review", {}, {})
        assert result["confidence"] == 0.0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_compare_documents_intent_requires_two_file_names():
    """Check that compare documents intent requires two file names."""
    tmp = tempfile.mkdtemp()
    try:
        engine = make_engine(tmp)
        result = engine.handle("compare_documents", {"file_names": ["a.pdf"]}, {})
        assert result["confidence"] == 0.0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_compare_documents_intent_accepts_comma_separated_string():
    """Check that compare documents intent accepts comma separated string."""
    tmp = tempfile.mkdtemp()
    try:
        engine = make_engine(tmp)
        result = engine.handle(
            "compare_documents", {"file_names": "a.pdf, b.pdf", "query": "compare"}, {}
        )
        # Neither file is actually ingested, so this reports missing —
        # the point here is just that the comma-separated string parsed
        # into two names rather than being treated as a single one.
        assert result["data"].get("missing") == ["a.pdf", "b.pdf"] or "at least two" in result["response"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_get_citations_intent_with_no_sources_says_so():
    """Check that it get citations intent with no sources says so."""
    tmp = tempfile.mkdtemp()
    try:
        engine = make_engine(tmp)
        result = engine.handle("get_citations", {}, {})
        assert result["confidence"] == 0.0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_get_citations_intent_builds_a_bibliography_from_passed_sources():
    """Check that it get citations intent builds a bibliography from passed sources."""
    tmp = tempfile.mkdtemp()
    try:
        engine = make_engine(tmp)
        result = engine.handle("get_citations", {
            "sources": [{"file_name": "a.pdf", "page": 3}, {"file_name": "b.pdf", "page": 1}],
        }, {})
        assert "a.pdf" in result["response"]
        assert "b.pdf" in result["response"]
        assert result["data"]["count"] == 2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_get_citations_intent_supports_bibtex_format():
    """Check that it get citations intent supports bibtex format."""
    tmp = tempfile.mkdtemp()
    try:
        engine = make_engine(tmp)
        result = engine.handle("get_citations", {
            "sources": [{"file_name": "a.pdf"}], "format": "bibtex",
        }, {})
        assert "@misc" in result["response"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_new_intents_dispatchable_prefixed_and_stripped():
    """Check that new intents dispatchable prefixed and stripped."""
    tmp = tempfile.mkdtemp()
    try:
        engine = make_engine(tmp)
        for intent in (
            "literature_review", "athena_literature_review",
            "research_gaps", "athena_research_gaps",
            "compare_documents", "athena_compare_documents",
            "get_citations", "athena_get_citations",
        ):
            assert engine.can_handle(intent), f"can_handle() rejected {intent!r}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# translate_document
# ---------------------------------------------------------------------------

def test_translate_document_with_no_ingested_file_says_so():
    """Check that translate document with no ingested file says so."""
    rag = _FakeRAG()
    service = SynthesisService(rag, _FakeAI())
    result = service.translate_document("nope.pdf", "Spanish")
    assert "don't have" in result["translation"]
    assert result["chunks_translated"] == 0


def test_translate_document_translates_and_reports_target_language():
    """Check that translate document translates and reports target language."""
    rag = _FakeRAG(chunks_by_file={"notes.pdf": ["Hello, this is a test."]})
    ai = _FakeAI(response="Hola, esto es una prueba.")
    service = SynthesisService(rag, ai)
    result = service.translate_document("notes.pdf", "Spanish")
    assert result["translation"] == "Hola, esto es una prueba."
    assert result["target_language"] == "Spanish"
    assert result["chunks_translated"] == 1


def test_translate_document_prompt_names_the_target_language():
    """Check that translate document prompt names the target language."""
    rag = _FakeRAG(chunks_by_file={"notes.pdf": ["Hello."]})
    ai = _FakeAI()
    service = SynthesisService(rag, ai)
    service.translate_document("notes.pdf", "French")
    assert "French" in ai.prompts[0]


def test_translate_document_groups_many_small_chunks_into_fewer_calls():
    """Check that translate document groups many small chunks into fewer calls."""
    rag = _FakeRAG(chunks_by_file={"notes.pdf": ["Short chunk."] * 5})
    ai = _FakeAI()
    service = SynthesisService(rag, ai)
    result = service.translate_document("notes.pdf", "German")
    # Five tiny chunks well under the per-piece size limit should be
    # grouped into a single LLM call, not five separate ones.
    assert result["chunks_translated"] == 1
    assert len(ai.prompts) == 1


def test_translate_document_survives_partial_llm_failure():
    """Check that translate document survives partial llm failure."""
    rag = _FakeRAG(chunks_by_file={"notes.pdf": ["x" * 5000, "y" * 5000]})  # forces 2 pieces

    class _PartialFailAI:
        """Partial fail AI."""
        def __init__(self):
            """Initialise the instance."""
            self.calls = 0

        def generate(self, prompt):
            """Stand-in for ``generate`` used by this test.

            Args:
                prompt: Prompt sent to the language model.

            Returns:
                The generated result.

            Raises:
                RuntimeError: If ``self.calls == 1``.
            """
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("ollama down")
            return {"text": "translated second piece", "error": None}

    service = SynthesisService(rag, _PartialFailAI())
    result = service.translate_document("notes.pdf", "Spanish")
    assert "translation failed" in result["translation"]
    assert "translated second piece" in result["translation"]


def test_translate_document_intent_missing_fields_asks_for_them():
    """Check that translate document intent missing fields asks for them."""
    tmp = tempfile.mkdtemp()
    try:
        engine = make_engine(tmp)
        result = engine.handle("translate_document", {"file_name": "notes.pdf"}, {})
        assert result["confidence"] == 0.0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_translate_document_intent_end_to_end():
    """Check that translate document intent end to end."""
    tmp = tempfile.mkdtemp()
    try:
        engine = make_engine(tmp)
        _write_and_ingest(
            engine, tmp, "Bio", "notes.txt",
            "The mitochondria is the powerhouse of the cell and produces ATP.",
        )
        from tests.port_fakes import RecordingActions
        engine.actions = RecordingActions({"metis_translate_text": lambda e: {
            "response": "La mitocondria...", "data": {"translation": "La mitocondria...",
                                                      "target_language": e["target_language"]}}})
        result = engine.handle(
            "translate_document", {"file_name": "notes.txt", "target_language": "Spanish"}, {}
        )
        assert result["response"]
        assert result["data"]["target_language"] == "Spanish"
        intent, sent = engine.actions.requested[0]          # Athena found the text; Metis translated it
        assert intent == "metis_translate_text" and "mitochondria" in sent["text"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_translate_document_intent_dispatchable_prefixed_and_stripped():
    """Check that translate document intent dispatchable prefixed and stripped."""
    tmp = tempfile.mkdtemp()
    try:
        engine = make_engine(tmp)
        for intent in ("translate_document", "athena_translate_document"):
            assert engine.can_handle(intent)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
