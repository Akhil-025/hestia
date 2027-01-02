"""
modules/metis/engine.py

MetisEngine: writing-assistance module (grammar/spelling correction,
clarity, style, tone, rewriting, content drafting, summarising, citation
formatting, consistency checks, readability, and writing stats).

Scope boundary
--------------
Metis owns *editing and utilitarian content generation* — it takes the
user's own text (or a content-generation brief) and returns corrected,
rewritten, or drafted text. It deliberately does NOT own:
  - Poems, lyrics, brainstorming, or creative prompts — that's Orpheus's
    territory (artistic/fictional creative writing). Routing the same verb
    ("write me a ...") to two different gods would be ambiguous, so the
    boundary is: fiction/verse -> Orpheus, everything else -> Metis.
  - Actually sending email or creating calendar events — that's Hermes.
    Metis can *draft* an email's text (`draft_content` with
    content_type="email"), but never transmits anything; the user (or a
    future explicit hand-off to Hermes) does that.
  - True web-scale plagiarism detection — that needs a live index of the
    web, which this module has no access to. `check_plagiarism` is
    intentionally honest about that limitation rather than pretending to
    scan the internet locally.

Writing-workflow features
-------------------------
- ``writing_session`` chains an Orpheus draft into a Metis critique and
  (optionally) a polish pass in one command; ``polish_text`` runs the same
  pass on text you supply. Orpheus can also request the pass itself via
  ``polish_pass()`` (see ``attach_orpheus``).
- ``learn_style`` builds a profile of the user's own voice from pasted
  samples (measured habits plus a short LLM summary). Rewrite / correct /
  clarity / draft / expand / shorten then respect it, unless the request
  says ``use_style: false``.
- shorten / expand / summarise / draft accept exact targets
  (``target_words``, ``max_words``, ``min_words``, ``target_grade``) and
  verify the result, retrying once if it missed.
- ``export_session`` writes a session or any saved item to .md / .txt.
- ``check_plagiarism`` spot-checks distinctive passages against a web
  search when one is attached, and reports the sources it found.

Design notes (mirrors modules/orpheus/engine.py conventions)
--------------------------------------------------------------
- All LLM calls are isolated behind typed helpers that never raise;
  failures produce graceful response dicts rather than propagating
  exceptions.
- JSON parsing is strict: the raw string is validated against an expected
  shape before use, so a malformed LLM response never crashes a handler.
- DB persistence is fire-and-forget: a failure there must never withhold
  the actual writing output from the user.
- Prompts, defaults, and valid option sets are module-level constants so
  they can be audited and changed without touching business logic.
- Every public method conforms to the BaseModule response contract:
  {response: str, data: dict, confidence: float}.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from core.llm_shape import fit, shape_of
from core.ollama_client import generate
from core.text_export import (
    DEFAULT_EXPORT_DIR,
    VERSE_TYPES,
    normalise_format,
    render_document,
    safe_stem,
    slugify,
    write_export,
)
from modules.base import BaseModule
from .analysis import (
    LengthTarget,
    compute_style_stats,
    count_words,
    describe_style_stats,
    distinctive_phrases,
    ease_label,
    normalise_for_match,
    parse_length_target,
    text_metrics,
)
from .db import MetisDB

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "metis" / "metis.db"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_MODEL = "mistral"
_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 11434

_VALID_TONES: frozenset[str] = frozenset(
    {"friendly", "professional", "confident", "empathetic",
     "diplomatic", "persuasive", "formal", "casual", "neutral"}
)
_VALID_REWRITE_GOALS: frozenset[str] = frozenset(
    {"clarity", "professionalism", "confidence", "politeness",
     "simplicity", "engagement", "formal", "casual"}
)
_VALID_CONTENT_TYPES: frozenset[str] = frozenset(
    {"email", "blog", "report", "social_post", "cover_letter",
     "job_application", "marketing_copy", "product_description",
     "meeting_agenda", "project_plan", "presentation_outline", "essay"}
)
_VALID_CITATION_STYLES: frozenset[str] = frozenset({"apa", "mla", "chicago"})
_VALID_LENGTHS: frozenset[str] = frozenset({"short", "medium", "long"})

_DEFAULT_TONE = "neutral"
_DEFAULT_REWRITE_GOAL = "clarity"
_DEFAULT_CONTENT_TYPE = "email"
_DEFAULT_CITATION_STYLE = "apa"
_DEFAULT_LENGTH = "medium"

_MEMORY_KEY_MAX_LEN = 40
_MEMORY_VALUE_MAX_LEN = 500
_INPUT_PREVIEW_MAX_LEN = 200
# Notes/critique-only intents don't persist a rewritten body worth
# resurfacing later, so only these write to Mnemosyne (fire-and-forget,
# same as Orpheus's _persist for poems/lyrics).
_MEMORY_WORTHY_TYPES: frozenset[str] = frozenset({"rewrite", "draft", "citation"})

# Style profile
_MIN_STYLE_SAMPLE_WORDS = 40
_MAX_STYLE_SAMPLE_CHARS = 20_000
_MAX_STYLE_SAMPLES = 200
_STYLE_NOTES_INPUT_CHARS = 3_000
_TRUE_WORDS: frozenset[str] = frozenset({"true", "yes", "y", "on", "1", "enable", "enabled"})
_FALSE_WORDS: frozenset[str] = frozenset({"false", "no", "n", "off", "0", "disable", "disabled", "none"})

# Writing session / polish
_MAX_POLISH_ISSUES = 5
_SESSION_KIND_TO_ORPHEUS: dict[str, str] = {
    "poem": "write_poem",
    "lyrics": "generate_lyrics",
    "story": "write_story",
}
_SESSION_KIND_ALIASES: dict[str, str] = {
    "poem": "poem", "poetry": "poem", "haiku": "poem", "sonnet": "poem",
    "verse": "poem", "limerick": "poem", "ode": "poem",
    "lyrics": "lyrics", "lyric": "lyrics", "song": "lyrics", "songs": "lyrics",
    "story": "story", "stories": "story", "tale": "story", "fable": "story",
    "fiction": "story", "narrative": "story",
}
# Entities forwarded to Orpheus for the draft step.
_SESSION_PASSTHROUGH: tuple[str, ...] = (
    "style", "tone", "length", "rhyme", "genre", "pov", "point_of_view",
    "rhyme_scheme", "structure",
)

# Plagiarism spot-check
_DEFAULT_PLAGIARISM_PHRASES = 4
_MAX_PLAGIARISM_PHRASES = 6
_MAX_PLAGIARISM_TEXT_CHARS = 20_000
_PLAGIARISM_RESULTS_PER_PHRASE = 3
_MAX_PLAGIARISM_FETCHES = 6

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_CORRECT_PROMPT = """\
You are Metis, a meticulous copy editor.{style_block}
Correct grammar, spelling, punctuation, subject-verb agreement, verb tense \
consistency, pronoun usage, and sentence structure in the text below. \
Do not change the meaning, tone, or voice — fix errors only.

Text:
{text}

Respond with ONLY valid JSON in this structure:
{{
  "corrected": "the fully corrected text",
  "changes": [
    {{"type": "grammar|spelling|punctuation|sentence_structure", \
"original": "short original fragment", "suggestion": "short corrected fragment"}}
  ]
}}
If there are no errors, return the text unchanged in "corrected" and an \
empty "changes" list. JSON only."""

_CLARITY_PROMPT = """\
You are Metis, a clarity editor.{style_block}
Simplify complex sentences, remove unnecessary words, and reduce wordiness \
in the text below, without losing meaning.

Text:
{text}

Respond with ONLY valid JSON:
{{
  "revised": "the clearer version of the text",
  "notes": ["short note on one specific simplification made"]
}}
JSON only."""

_STYLE_PROMPT = """\
You are Metis, a writing-style coach.{style_block}
Review the text below for vocabulary, sentence variety, active vs. passive \
voice, word choice, and stylistic consistency.

Text:
{text}

Respond with ONLY valid JSON:
{{
  "suggestions": [
    {{"category": "vocabulary|sentence_variety|voice|word_choice|consistency", \
"issue": "short description", "suggestion": "concrete fix"}}
  ],
  "revised": "the text rewritten applying the suggestions"
}}
JSON only."""

_TONE_DETECT_PROMPT = """\
You are Metis, a tone analyst.
Identify the emotional/professional tone of the text below and suggest the \
single target tone (from: friendly, professional, confident, empathetic, \
diplomatic, persuasive, formal, casual, neutral) that would best serve it \
if the writer wanted to improve reception.

Text:
{text}

Respond with ONLY valid JSON:
{{
  "detected_tone": "the tone as currently written",
  "description": "one sentence describing how it reads",
  "suggested_target": "one of the target tones listed above"
}}
JSON only."""

_TONE_SHIFT_PROMPT = """\
You are Metis, a tone editor.{style_block}
Rewrite the text below so it reads as {target_tone}, preserving its \
core meaning and factual content.

Text:
{text}

Write only the rewritten text. No explanation, no preamble."""

_REWRITE_PROMPT = """\
You are Metis, a rewriting assistant.{style_block}
Rewrite the text below to optimise for: {goal}.

Text:
{text}

Write only the rewritten text. No explanation, no preamble."""

_DRAFT_PROMPT = """\
You are Metis, a professional writing assistant.{style_block}
Draft a {content_type} based on this brief: {brief}
Desired tone: {tone}
Desired length: {length}
{target_block}
Write only the drafted content. No explanation, no preamble."""

_SUMMARY_PROMPT = """\
You are Metis, a summarisation assistant.
Summarise the text below at {length} length, preserving the key points.

Text:
{text}
{target_block}
Write only the summary. No explanation, no preamble."""

_EXPAND_PROMPT = """\
You are Metis, a writing assistant.{style_block}
Expand the text below with relevant supporting detail, examples, or \
context, roughly {length} in additional length. Keep the original voice.

Text:
{text}
{target_block}
Write only the expanded text. No explanation, no preamble."""

_SHORTEN_PROMPT = """\
You are Metis, a writing assistant.{style_block}
Shorten the text below to a {length} length while preserving its key \
meaning and tone.

Text:
{text}
{target_block}
Write only the shortened text. No explanation, no preamble."""

_OUTLINE_PROMPT = """\
You are Metis, an outlining assistant.
Generate an outline for: {topic}
Desired length: {length}

Respond with ONLY valid JSON:
{{
  "title": "outline title",
  "sections": [
    {{"heading": "section heading", "points": ["point 1", "point 2"]}}
  ]
}}
JSON only."""

_CONSISTENCY_PROMPT = """\
You are Metis, a consistency checker.
Check the text below for inconsistencies in capitalization, hyphenation, \
numbers, dates, formatting, and terminology (e.g. the same term spelled \
or capitalised two different ways).

Text:
{text}

Respond with ONLY valid JSON:
{{
  "issues": [
    {{"category": "capitalization|hyphenation|numbers|dates|formatting|terminology", \
"description": "what's inconsistent", "examples": ["example 1", "example 2"]}}
  ]
}}
If there are none, return an empty "issues" list. JSON only."""

_READABILITY_PROMPT = """\
You are Metis, a readability analyst.
Assess the text below for reading ease, sentence length variation, \
paragraph flow, transitions, and redundancy.

Text:
{text}

Respond with ONLY valid JSON:
{{
  "reading_ease": "easy|medium|difficult",
  "sentence_variety": "low|medium|high",
  "issues": ["short issue description"],
  "suggestions": ["short actionable suggestion"]
}}
JSON only."""

# Translation is done piece by piece so each call fits the model's context.
_TRANSLATE_PIECE_CHARS = 3000
_TRANSLATE_MAX_PIECES = 20

_CITATION_PROMPT = """\
You are Metis, a citation assistant.
Generate a citation in {style} style for this source: {source}

Respond with ONLY valid JSON:
{{
  "reference_entry": "the full reference-list / bibliography entry",
  "in_text": "the in-text / parenthetical citation form"
}}
If key details are missing, make reasonable placeholder assumptions and \
note them inside "reference_entry" in [brackets]. JSON only."""

_STYLE_NOTES_PROMPT = """\
You are Metis, a writing-voice analyst.
Read the writing samples below, all by the same person, and describe how \
this person writes so that an editor could imitate their voice. Describe \
habits (sentence rhythm, formality, humour, typical openings, favourite \
constructions, punctuation quirks) — do not summarise what the samples are \
about.

Samples:
{samples}

Respond with ONLY valid JSON:
{{
  "voice_summary": "two sentences describing this person's voice",
  "signature_traits": ["short trait", "short trait"],
  "avoid": ["thing this writer would never do, e.g. 'stiff corporate phrasing'"]
}}
Give 3-6 signature_traits and 0-3 avoid items. JSON only."""

_POLISH_CRITIQUE_PROMPT = """\
You are Metis, a tough but fair editor giving ONE round of feedback.
{kind_note}
Text:
{text}

List only concrete, fixable weaknesses (clichés, vague or flat wording, \
awkward rhythm, repetition, unclear passages, weak opening or ending). Do \
not list nitpicks. If the text is already strong, say so.

Respond with ONLY valid JSON:
{{
  "verdict": "good|needs_work",
  "issues": ["specific issue and where it occurs"]
}}
Give at most {max_issues} issues. If verdict is "good", issues may be empty. JSON only."""

_POLISH_REVISE_PROMPT = """\
You are Metis, an editor applying feedback.{style_block}
{kind_note}
Revise the text below to fix ONLY these issues:
{issues}

Keep everything that isn't a problem exactly as written.

Text:
{text}

Write only the full revised text. No explanation, no preamble."""

_POLISH_KIND_NOTES: dict[str, tuple[str, str]] = {
    "creative": (
        "This is a piece of creative writing (verse, lyrics or fiction). "
        "Judge it as art: protect its voice, imagery, form, line breaks and "
        "any section labels. Do not flatten it into plain prose.",
        "This is creative writing. Preserve its voice, imagery, form, line "
        "breaks and section labels. Do not turn it into plain prose.",
    ),
    "prose": (
        "This is functional writing (email, essay, report, etc.).",
        "This is functional writing. Keep the meaning and facts unchanged.",
    ),
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OllamaConfig:
    """Ollama config record."""
    model: str = _DEFAULT_MODEL
    host: str = _DEFAULT_HOST
    port: int = _DEFAULT_PORT

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "OllamaConfig":
        """Build an instance from dict.

        Args:
            cfg (dict[str, Any]): Configuration mapping.

        Returns:
            'OllamaConfig': An instance from dict.
        """
        return cls(
            model=str(cfg.get("model", _DEFAULT_MODEL)),
            host=str(cfg.get("host", _DEFAULT_HOST)),
            port=int(cfg.get("port", _DEFAULT_PORT)),
        )


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class MetisError(Exception):
    """Base exception for MetisEngine failures."""


class LLMResponseError(MetisError):
    """Raised when the LLM returns an empty or unparseable response."""


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class MetisEngine(BaseModule):
    """
    Writing-assistance module: correction, clarity, style, tone, rewriting,
    content drafting, summarising/expanding/shortening, outlining, citation
    formatting, consistency checks, readability, and writing stats — all
    backed by a local LLM via Ollama.

    Parameters
    ----------
    ollama_cfg:
        Dict with optional keys ``model``, ``host``, ``port``.
    memory:
        Optional Mnemosyne memory engine for persisting notable output
        (rewrites, drafts, citations).
    db_path:
        Override the default SQLite database path (useful in tests).
    llm:
        Optional pre-built HestiaLLM instance (preferred path, same as
        Orpheus) — falls back to ``core.ollama_client.generate`` if absent.
    export_dir:
        Directory ``export_session`` writes into (default ``data/exports``).
    """
    SKILLS = "modules.metis.skills"

    name = "metis"

    QUERIES = {"film_script": "query_film_script", "voice_profile": "query_voice_profile"}

    _INTENTS: frozenset[str] = frozenset(
        {
            "correct_text",
            "improve_clarity",
            "suggest_style",
            "detect_tone",
            "rewrite_text",
            "draft_content",
            "summarize_text",
            "expand_text",
            "shorten_text",
            "generate_outline",
            "check_plagiarism",
            "generate_citation",
            # Translation is writing: any text, or a library document Athena hands over.
            "translate_text",
            # The wording of an email Hermes is about to send (Hermes sends; Metis writes, in your voice).
            "compose_email",
            # Writing projects with a word target and a date (modules/metis/projects.py).
            "project_start", "project_log", "project_status",
            "check_consistency",
            "readability_report",
            "writing_stats",
            "polish_text",
            "writing_session",
            "learn_style",
            "show_style_profile",
            "clear_style_profile",
            "export_session",
            # technical/academic checks, British/American spelling, proofreading a whole file
            "technical_check",
            "convert_spelling",
            "proofread_file",
        }
    )

    def __init__(
        self,
        ollama_cfg: Optional[dict[str, Any]] = None,
        memory: Any = None,
        db_path: Optional[Path] = None,
        llm: Optional[Any] = None,
        export_dir: Optional[Path | str] = None,
    ) -> None:
        """Initialise the ``MetisEngine``.

        Args:
            ollama_cfg (Optional[dict[str, Any]]): Dict with optional keys ``model``, ``host``, ``port``.
            memory (Any): Optional Mnemosyne memory engine for persisting notable output (rewrites, drafts,
                citations).
            db_path (Optional[Path]): Override the default SQLite database path (useful in tests).
            llm (Optional[Any]): Optional pre-built HestiaLLM instance (preferred path, same as Orpheus) —
                falls back to ``core.ollama_client.generate`` if absent.
            export_dir (Optional[Path | str]): Directory ``export_session`` writes into (default
                ``data/exports``).
        """
        self._cfg = OllamaConfig.from_dict(ollama_cfg or {})
        self._llm_instance = llm  # HestiaLLM | None — preferred path
        self._search_fn: Any = None     # plagiarism spot-check; optional
        self._fetch_fn: Any = None
        self._export_dir = Path(export_dir) if export_dir else DEFAULT_EXPORT_DIR
        resolved = (db_path or _DB_PATH).resolve()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self.db = MetisDB(str(resolved))
        from .projects import ProjectStore
        self.projects = ProjectStore(resolved.with_name("projects.db"))
        logger.info(
            "MetisEngine ready (model=%s, db=%s).", self._cfg.model, resolved
        )

    # ------------------------------------------------------------------
    # BaseModule interface
    # ------------------------------------------------------------------

    def query_voice_profile(self, params: dict) -> dict:
        """How you write, as learned from your own texts, for a module that writes in your name.

        Args:
            params (dict): Unused.

        Returns:
            dict: ``guide`` (a passage for a prompt, "" when nothing was learned) and ``samples`` (how many texts it rests on).
        """
        profile = self._load_profile()
        try:
            count = len(self.db.get_style_samples()) if profile else 0
        except Exception:
            logger.debug("counting style samples failed", exc_info=True)
            count = 0
        return {"guide": _style_clause(profile).strip() if profile else "", "samples": count}

    def query_film_script(self, params: dict) -> Optional[dict]:
        """A saved script in the form that can be filmed.

        Args:
            params (dict): ``name``; the newest when empty.

        Returns:
            Optional[dict]: The script, or None.
        """
        from .muse_skills import script_for_film
        return script_for_film(params)

    def can_handle(self, intent: str) -> bool:
        """Return whether this module handles *intent*.

        Args:
            intent (str): Intent name.

        Returns:
            bool: True if this module handles *intent*, otherwise False.
        """
        return intent in self._INTENTS

    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Process the intent and return a response dict.

        Never raises; all errors produce a graceful response dict.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            return self._dispatch(intent, entities)
        except Exception:
            logger.exception("MetisEngine.handle() raised for intent=%s.", intent)
            return _err("Something went wrong in the writing module.")

    def get_context(self) -> dict:
        """Return a lightweight context snapshot for NLU enrichment.

        Returns:
            dict: A dictionary with ``metis_recent_types`` and ``metis_total_items``.
        """
        try:
            recent = self.db.get_all(limit=3)
            stats = self.db.get_stats()
            return {
                "metis_recent_types": [r["type"] for r in recent],
                "metis_total_items": stats.get("total", 0),
            }
        except Exception:
            logger.exception("get_context() failed.")
            return {}

    # ------------------------------------------------------------------
    # Wiring (called once from main.py)
    # ------------------------------------------------------------------

    def attach_orpheus(self, orpheus: Any) -> None:
        """Kept so older wiring still runs; it does nothing.

        ``writing_session`` asks Orpheus to draft through a plan step, so Metis
        keeps no reference to Orpheus.

        Args:
            orpheus (Any): Ignored.
        """

    def attach_web_search(self, search_fn: Any, fetch_fn: Any = None) -> None:
        """Give ``check_plagiarism`` a way to look passages up.

        *search_fn(query, max_results=N)* must return a list of
        ``{"title": ..., "url": ...}`` dicts (``HestiaBrowserAgent
        .search_web_results`` fits). *fetch_fn(url)* — optional — returns a
        page's text (``get_page_text``) and lets Metis confirm that a
        passage really appears on the page a search returned, instead of
        reporting every search hit as a match.

        Args:
            search_fn (Any): Searches the web.
            fetch_fn (Any): Reads a page. Optional.
        """
        self._search_fn = search_fn
        self._fetch_fn = fetch_fn

    # ------------------------------------------------------------------
    # Dispatcher (private)
    # ------------------------------------------------------------------

    def _dispatch(self, intent: str, entities: dict) -> dict:
        """Route *intent* to the handler that answers it.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if intent == "correct_text":
            return self._correct_text(entities)
        if intent == "improve_clarity":
            return self._improve_clarity(entities)
        if intent == "suggest_style":
            return self._suggest_style(entities)
        if intent == "detect_tone":
            return self._detect_tone(entities)
        if intent == "rewrite_text":
            return self._rewrite_text(entities)
        if intent == "translate_text":
            return self._translate_text(entities)
        if intent == "compose_email":
            return self._compose_email(entities)
        if intent in ("project_start", "project_log", "project_status"):
            return self._project(intent, entities)
        if intent == "draft_content":
            return self._draft_content(entities)
        if intent == "summarize_text":
            return self._summarize_text(entities)
        if intent == "expand_text":
            return self._expand_text(entities)
        if intent == "shorten_text":
            return self._shorten_text(entities)
        if intent == "generate_outline":
            return self._generate_outline(entities)
        if intent == "check_plagiarism":
            return self._check_plagiarism(entities)
        if intent == "generate_citation":
            return self._generate_citation(entities)
        if intent == "check_consistency":
            return self._check_consistency(entities)
        if intent == "readability_report":
            return self._readability_report(entities)
        if intent == "writing_stats":
            return self._writing_stats()
        if intent == "polish_text":
            return self._polish_text(entities)
        if intent == "writing_session":
            return self._writing_session(entities)
        if intent == "learn_style":
            return self._learn_style(entities)
        if intent == "show_style_profile":
            return self._show_style_profile()
        if intent == "clear_style_profile":
            return self._clear_style_profile()
        if intent == "export_session":
            return self._export_session(entities)
        if intent == "technical_check":
            return self._technical_check(entities)
        if intent == "convert_spelling":
            return self._convert_spelling(entities)
        if intent == "proofread_file":
            return self._proofread_file(entities)
        return _err(f"Unknown intent: {intent!r}")

    # ------------------------------------------------------------------
    # Deterministic checks, spelling variety, whole-file proofreading
    # ------------------------------------------------------------------

    _CMD = re.compile(r"^\s*(?:please\s+)?(?:check|review|scan|lint|proof ?read|look at|go through|convert|change|switch|"
                      r"make|turn|fix|correct|put)\b[^:\n]{0,120}?(?::|\n|$)", re.I)

    def _payload(self, entities: dict) -> str:
        """The text the request is about: an explicit entity, else what follows the command ("...: <text>").

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            str: The text the request is about: an explicit entity, else what follows the command
                ("...: <text>").
        """
        text = _extract(entities, "text", "content")
        if text:
            return text
        raw = _extract(entities, "raw_query", "query")
        m = self._CMD.match(raw)
        if m and m.end() < len(raw):
            rest = raw[m.end():].strip()
            if len(rest.split()) >= 3:
                return rest
        return "" if m else raw

    def _doc_text(self, entities: dict) -> tuple[str, Optional[Path]]:
        """The text to work on: a file's, or what stands in the request.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            tuple[str, Optional[Path]]: The text to work on: a file's, or what stands in the
                request.
        """
        from modules.metis import document as doc
        raw = _extract(entities, "raw_query", "query", "path", "file")
        path = doc.find_path(_extract(entities, "path", "file") or raw) or self._find_doc_by_name(raw)
        if path is not None:
            return doc.full_text(doc.read_paragraphs(path)), path
        return self._payload(entities), None

    def _find_doc_by_name(self, raw: str) -> Optional[Path]:
        """'proofread chapter3.docx' with no folder: look it up in Athena's laptop index, then the usual folders.

        Args:
            raw (str): Your own words.

        Returns:
            Optional[Path]: The ``Path``. None if ``not m``.
        """
        from modules.metis import document as doc
        m = re.search(r"([\w\- ()]+\.(?:docx|md|markdown|txt|tex))\b", raw or "", re.I)
        if not m:
            return None
        name = m.group(1).strip()
        found = self.queries.ask("athena", "find_file", {"name": name}, default=None)   # Athena's laptop index
        if found and Path(found).is_file():
            return Path(found)
        return doc.find_path(name, roots=("~/Documents", "~/Desktop", "~/Downloads"))

    def _technical_check(self, entities: dict) -> dict:
        """Check a technical text: units, symbols, references and abbreviations.

        Say, for example: "check my thesis paragraph for units, acronyms and references: The PEMFC
        ran at 5kN".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from modules.metis import checks
        raw = _extract(entities, "raw_query", "query")
        if re.search(r"\bfix (?:the |my )?units?\b", raw, re.I) and not self._payload(entities).strip(" .") \
                or re.fullmatch(r"\s*(?:please\s+)?fix (?:the |my |all the )?units?\s*\.?\s*", raw or "", re.I):
            text = getattr(self, "_last_checked", "")
            if not text:
                return _clarify("Which text? Paste it after \"fix the units:\".")
            fixed, n = checks.fix_units(text)
            self._last_checked = fixed
            return _ok(f"Fixed {n} unit(s):\n\n{fixed}" if n else "The units were already fine.",
                       data={"fixed": fixed, "count": n}, confidence=0.95)
        text, path = self._doc_text(entities)
        if not text.strip():
            return _clarify("Paste the text (or give the file, e.g. \"check C:\\thesis\\chapter3.docx\").")
        self._last_checked = text
        formal = not re.search(r"\b(?:informal|casual|blog|email)\b", raw, re.I)
        issues = checks.technical_check(text, formal=formal)
        head = f"{path.name}: " if path else ""
        data = {"issues": [i.__dict__ for i in issues], "file": str(path) if path else None,
                "spelling": checks.spelling_mix(text)}
        if re.search(r"\bfix\b", raw, re.I) and not path:
            fixed, n = checks.fix_units(text)
            data["fixed"] = fixed
            return _ok(head + checks.format_report(issues) + (f"\n\nWith the {n} unit fix(es) applied:\n\n{fixed}" if n else ""),
                       data=data, confidence=0.95)
        return _ok(head + checks.format_report(issues), data=data, confidence=0.95)

    def _convert_spelling(self, entities: dict) -> dict:
        """Answer requests such as "convert this to British English: we analyzed the color".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from modules.metis import checks
        raw = _extract(entities, "raw_query", "query")
        to = "us" if re.search(r"\b(?:american|us|u\.s\.)\b", raw, re.I) and \
            not re.search(r"\bfrom american\b", raw, re.I) else "uk"
        if re.search(r"\b(?:british|uk|indian|commonwealth|australian|oxford)\b", raw, re.I) and \
                not re.search(r"\bfrom (?:british|uk|indian)\b", raw, re.I):
            to = "uk"
        text, path = self._doc_text(entities)
        if not text.strip():
            text = getattr(self, "_last_checked", "")
        if not text.strip():
            return _clarify("Which text? For example: \"convert to British English: we analyzed the color...\"")
        out, changes = checks.convert_spelling(text, to)
        variety = "British" if to == "uk" else "American"
        if not changes:
            return _ok(f"Already consistent {variety} spelling; nothing to change.", data={"changes": []}, confidence=0.9)
        uniq = list(dict.fromkeys(f"{a} → {b}" for a, b in changes))
        note = ("" if to == "us" else " (-ise endings, as is usual in Indian and British English; words whose spelling "
                "changes their meaning, like programme/program, are left alone)")
        if path is not None:
            from modules.metis import document as doc
            dest = doc._unique(path.with_name(f"{path.stem} ({variety} spelling){path.suffix}"))
            if path.suffix.lower() == ".docx":
                import docx
                d = docx.Document(str(path))
                for p in d.paragraphs:
                    for r in p.runs:
                        r.text = checks.convert_spelling(r.text, to)[0]
                d.save(str(dest))
            else:
                dest.write_text(checks.convert_spelling(path.read_text(encoding="utf-8", errors="replace"), to)[0],
                                encoding="utf-8")
            return _ok(f"{len(changes)} spelling(s) changed to {variety}{note}: {', '.join(uniq[:12])}. Saved as "
                       f"{dest}; the original is unchanged.", data={"changes": uniq, "file": str(dest)}, confidence=0.95)
        self._last_checked = out
        return _ok(f"{out}\n\n({len(changes)} change(s) to {variety} spelling{note}: {', '.join(uniq[:12])})",
                   data={"converted": out, "changes": uniq}, confidence=0.95)

    def _proofreader(self):
        """The proofreader for whole documents, made on first use.

        Returns:
            The proofreader for whole documents, made on first use.
        """
        pr = getattr(self, "_proof", None)
        if pr is None:
            from modules.metis.document import Proofreader

            def correct(paragraph: str):
                """Correct one paragraph.

                Args:
                    paragraph (str): One paragraph of your text.

                Returns:
                    The value of ``str(out) if out else None``.
                """
                result = self._llm_json(_CORRECT_PROMPT.format(text=paragraph, style_block=""))
                out = result.get("corrected") if isinstance(result, dict) else None
                return str(out) if out else None

            def announce(text: str):
                """Tell you that a document is done.

                Args:
                    text (str): The text to work on.
                """
                try:
                    from core.event_bus import bus
                    bus.emit("speak", {"text": text})
                except Exception:
                    logger.debug("could not announce proofreading result", exc_info=True)
            pr = self._proof = Proofreader(correct, announce)
        return pr

    def _proofread_file(self, entities: dict) -> dict:
        """Correct a whole document.

        Say, for example: "proofread C:/Users/me/Documents/chapter3.docx".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from modules.metis import document as doc
        raw = _extract(entities, "raw_query", "query")
        pr = self._proofreader()
        if re.search(r"\b(?:how(?:'s| is)|status|progress|done yet|finished)\b", raw, re.I) and pr.job is not None:
            return _ok(pr.summary(), data={"status": pr.job.status}, confidence=0.9)
        if pr.running:
            return _ok("I'm still on the last one. " + pr.summary(), data={"status": pr.job.status}, confidence=0.8)
        path = doc.find_path(_extract(entities, "path", "file") or raw) or self._find_doc_by_name(raw)
        if path is None:
            return _clarify("Which file? Give its path, for example \"proofread C:\\Users\\me\\Documents\\chapter3.docx\" "
                            "(Word, Markdown, text or LaTeX).")
        if path.suffix.lower() not in doc.SUPPORTED:
            return _err(f"I can proofread Word, Markdown, text and LaTeX files, not {path.suffix}.")
        paras = doc.read_paragraphs(path)
        n = sum(1 for p in paras if p.kind == "body" and len(p.text.strip()) >= pr.min_chars)
        pr.start(path, background=not _truthy(entities.get("wait"), False))
        if pr.job.status == "done" or pr.job.status == "failed":
            return _ok(pr.summary(), data={"status": pr.job.status, "file": str(pr.job.out_file)}, confidence=0.9)
        return _ok(f"Proofreading {path.name} ({n} paragraphs) in the background. Your original stays as it is; I'll "
                   "write an edited copy and a report of every change next to it, and tell you when it's done. "
                   "Corrections that would change a number, unit or citation are refused.",
                   data={"status": "started", "paragraphs": n, "file": str(path)}, confidence=0.9)

    # ------------------------------------------------------------------
    # LLM helpers (private) — identical contract to OrpheusEngine's
    # ------------------------------------------------------------------

    def _llm_text(self, prompt: str) -> str:
        """Ask the language model for text.

        Args:
            prompt (str): Prompt sent to the language model.

        Returns:
            str: The finished text.

        Raises:
            LLMResponseError: If ``not result or not result.strip()``.
        """
        if self._llm_instance is not None:
            result = self._llm_instance.generate(prompt)
        else:
            result = generate(
                prompt, model=self._cfg.model,
                host=self._cfg.host, port=self._cfg.port,
            )
        if not result or not result.strip():
            raise LLMResponseError("LLM returned an empty text response.")
        return result.strip()

    def _llm_json(self, prompt: str) -> dict[str, Any]:
        """Ask the language model for JSON.

        Args:
            prompt (str): Prompt sent to the language model.

        Returns:
            dict[str, Any]: What was collected, with ``str`` keys.

        Raises:
            LLMResponseError: When the wrapped operation fails.
        """
        from core.repair_shared import shared_llm_json
        return shared_llm_json(self, prompt, generate, LLMResponseError, fit, shape_of)

    # ------------------------------------------------------------------
    # Persistence helpers (private)
    # ------------------------------------------------------------------

    def _persist(self, key: str, content: str) -> None:
        """Fire-and-forget Mnemosyne persistence, same as Orpheus._persist.

        Args:
            key (str): Lookup key.
            content (str): Content to work on.
        """
        safe_key = "metis_" + key[:_MEMORY_KEY_MAX_LEN].replace(" ", "_").lower()
        # Mnemosyne owns facts: report it and let Mnemosyne store it.
        self.events.publish("fact.observed", {"key": safe_key, "value": content[:_MEMORY_VALUE_MAX_LEN]})

    def _save(self, type_: str, content: str, title: str, input_text: str,
               metadata: dict) -> Optional[int]:
        """Fire-and-forget DB write. Never withholds output on failure.

        Returns the new row id (or None if the write failed) so callers
        that need to refer back to the item — sessions, exports — can.

        Args:
            type_ (str): Which kind it is.
            content (str): Content to work on.
            title (str): Title text.
            input_text (str): Your text.
            metadata (dict): More about the work, as JSON.

        Returns:
            Optional[int]: The new row id .
        """
        item_id = _safe_db(
            self.db.save, type_, content,
            title=title,
            input_preview=input_text[:_INPUT_PREVIEW_MAX_LEN],
            input_chars=len(input_text),
            output_chars=len(content),
            metadata=json.dumps(metadata),
        )
        if type_ in _MEMORY_WORTHY_TYPES:
            self._persist(f"{type_}_{title}", content)
        return item_id

    # ------------------------------------------------------------------
    # Style profile helpers
    # ------------------------------------------------------------------

    def _load_profile(self) -> Optional[dict]:
        """The stored voice profile as a dict, or None (never raises).

        Returns:
            Optional[dict]: The stored voice profile as a dict, or None (never raises).
        """
        try:
            row = self.db.get_style_profile()
            if not row:
                return None
            profile = json.loads(row["profile_json"])
            return profile if isinstance(profile, dict) else None
        except Exception:
            logger.exception("_load_profile() failed; continuing without a style profile.")
            return None

    def _style_block(self, entities: dict) -> str:
        """Prompt text asking the model to respect the user's learned voice.

        Empty when there is no profile, or when the request opted out with
        ``use_style: false``. Always safe to interpolate: the templates
        place it directly after the role line.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            str: Prompt text asking the model to respect the user's learned voice.
        """
        if "use_style" in entities and not _truthy(entities.get("use_style"), default=True):
            return ""
        profile = self._load_profile()
        return _style_clause(profile) if profile else ""

    # ------------------------------------------------------------------
    # Length-target helper
    # ------------------------------------------------------------------

    def _generate_with_target(
        self, prompt: str, target: Optional[LengthTarget]
    ) -> tuple[str, bool, int]:
        """Generate text and, if a target is set, check it and retry once.

        Returns ``(text, target_met, attempts)``. The retry tells the model
        exactly how it missed. If the retry is no closer, the first attempt
        is kept. A target that still can't be hit is reported by the caller,
        never hidden and never enforced by truncating the text.

        Args:
            prompt (str): Prompt sent to the language model.
            target (Optional[LengthTarget]): The target to act on.

        Returns:
            tuple[str, bool, int]: The generated with target.
        """
        text = self._llm_text(prompt)
        if target is None or not target.is_set:
            return text, True, 1
        issue = target.violation(text)
        if not issue:
            return text, True, 1

        retry_prompt = (
            f"{prompt}\n\nYour previous attempt was:\n{text}\n\n"
            f"Problem: {issue} Rewrite it so it satisfies every hard "
            f"requirement above. Write only the text."
        )
        try:
            second = self._llm_text(retry_prompt)
        except LLMResponseError:
            logger.warning("_generate_with_target: retry failed; keeping first attempt.")
            return text, False, 1
        best = second if target.score(second) <= target.score(text) else text
        return best, not target.violation(best), 2

    # ------------------------------------------------------------------
    # Intent handlers (private)
    # ------------------------------------------------------------------

    def _correct_text(self, entities: dict) -> dict:
        """Correct text.

        Say, for example: "can you check my spelling on this paragraph".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = _extract(entities, "text", "content", "raw_query")
        missing = _collect_missing(("text", text, "What text should I correct?"))
        if missing:
            return _clarify(missing)

        style_block = self._style_block(entities)
        try:
            result = self._llm_json(
                _CORRECT_PROMPT.format(text=text, style_block=style_block)
            )
        except LLMResponseError:
            logger.exception("_correct_text: LLM call failed.")
            return _err("I had trouble correcting that. Please try again.")

        corrected = result.get("corrected") if isinstance(result, dict) else None
        if not corrected or not str(corrected).strip():
            logger.warning("_correct_text: LLM returned no corrected text.")
            return _err("The correction came back empty. Please try again.")

        changes = [c for c in (result.get("changes") or []) if isinstance(c, dict)]
        # What actually changed, word by word (the model's own list can miss edits or describe ones it didn't make)
        from modules.metis import checks
        edits = checks.word_diff(text, str(corrected))
        derived = not changes and bool(edits)
        if derived:
            changes = [{"type": "edit", "original": e["old"], "suggestion": e["new"]} for e in edits]
        response = _format_corrections(corrected, changes)
        if edits and len(edits) <= 15 and not derived:
            response += "\n\nExactly what changed: " + checks.format_diff(edits)

        self._save("correction", corrected, "Correction", text,
                    {"num_changes": len(edits)})

        return _ok(response,
                    data={"corrected": corrected, "changes": changes, "edits": edits,
                          "style_applied": bool(style_block)},
                    confidence=0.93)

    def _improve_clarity(self, entities: dict) -> dict:
        """Answer requests such as "simplify this sentence, it's too wordy".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = _extract(entities, "text", "content", "raw_query")
        missing = _collect_missing(("text", text, "What text should I clarify?"))
        if missing:
            return _clarify(missing)

        style_block = self._style_block(entities)
        try:
            result = self._llm_json(
                _CLARITY_PROMPT.format(text=text, style_block=style_block)
            )
        except LLMResponseError:
            logger.exception("_improve_clarity: LLM call failed.")
            return _err("I had trouble simplifying that. Please try again.")

        revised = result.get("revised") if isinstance(result, dict) else None
        if not revised or not str(revised).strip():
            return _err("The clarity pass came back empty. Please try again.")

        notes = [n for n in (result.get("notes") or []) if isinstance(n, str)]
        response = revised if not notes else (
            revised + "\n\n" + "\n".join(f"  • {n}" for n in notes)
        )

        self._save("clarity", revised, "Clarity pass", text, {"num_notes": len(notes)})

        return _ok(response,
                    data={"revised": revised, "notes": notes,
                          "style_applied": bool(style_block)},
                    confidence=0.92)

    def _suggest_style(self, entities: dict) -> dict:
        """Answer requests such as "give me style suggestions for this paragraph".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = _extract(entities, "text", "content", "raw_query")
        missing = _collect_missing(("text", text, "What text should I review for style?"))
        if missing:
            return _clarify(missing)

        style_block = self._style_block(entities)
        try:
            result = self._llm_json(
                _STYLE_PROMPT.format(text=text, style_block=style_block)
            )
        except LLMResponseError:
            logger.exception("_suggest_style: LLM call failed.")
            return _err("I had trouble reviewing that. Please try again.")

        suggestions = [s for s in (result.get("suggestions") or []) if isinstance(s, dict)]
        revised = result.get("revised") if isinstance(result, dict) else ""
        response = _format_style_suggestions(suggestions, revised)

        self._save("style", revised or text, "Style review", text,
                    {"num_suggestions": len(suggestions)})

        return _ok(response,
                    data={"suggestions": suggestions, "revised": revised,
                          "style_applied": bool(style_block)},
                    confidence=0.9)

    def _detect_tone(self, entities: dict) -> dict:
        """Answer requests such as "what tone does this email come across as".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = _extract(entities, "text", "content", "raw_query")
        missing = _collect_missing(("text", text, "What text should I analyse the tone of?"))
        if missing:
            return _clarify(missing)

        target = entities.get("target_tone", "")
        target = _normalise(target, _VALID_TONES, "") if target else ""

        try:
            detect = self._llm_json(_TONE_DETECT_PROMPT.format(text=text))
        except LLMResponseError:
            logger.exception("_detect_tone: LLM call failed.")
            return _err("I had trouble reading the tone there. Please try again.")

        # `or`, not a .get() default: a model that answers {"detected_tone": null} must not print "None".
        detect = detect if isinstance(detect, dict) else {}
        detected = str(detect.get("detected_tone") or "unclear")
        description = str(detect.get("description") or "")
        suggested = str(detect.get("suggested_target") or "")

        # Only shift tone when the caller explicitly asked for a target —
        # detection alone shouldn't silently also rewrite the user's text.
        rewritten = ""
        if target:
            try:
                rewritten = self._llm_text(
                    _TONE_SHIFT_PROMPT.format(
                        target_tone=target, text=text,
                        style_block=self._style_block(entities),
                    )
                )
            except LLMResponseError:
                logger.exception("_detect_tone: tone-shift LLM call failed.")

        response = f"Detected tone: {detected}."
        if description:
            response += f" {description}"
        if target and rewritten:
            response += f"\n\nRewritten to sound more {target}:\n\n{rewritten}"
        elif suggested:
            response += f" A more {suggested} tone might land better here."

        self._save("tone", rewritten or detected, "Tone analysis", text,
                    {"detected": detected, "target": target})

        return _ok(
            response,
            data={"detected_tone": detected, "suggested_target": suggested,
                  "rewritten": rewritten},
            confidence=0.9,
        )

    def _rewrite_text(self, entities: dict) -> dict:
        """Answer requests such as "rewrite this to sound more confident".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = _extract(entities, "text", "content", "raw_query")
        goal = _normalise(entities.get("goal", ""), _VALID_REWRITE_GOALS, _DEFAULT_REWRITE_GOAL)
        missing = _collect_missing(("text", text, "What text should I rewrite?"))
        if missing:
            return _clarify(missing)

        style_block = self._style_block(entities)
        try:
            rewritten = self._llm_text(
                _REWRITE_PROMPT.format(goal=goal, text=text, style_block=style_block)
            )
        except LLMResponseError:
            logger.exception("_rewrite_text: LLM call failed.")
            return _err("I had trouble rewriting that. Please try again.")

        self._save("rewrite", rewritten, f"Rewrite ({goal})", text,
                    {"goal": goal, "style_applied": bool(style_block)})

        return _ok(rewritten,
                    data={"rewritten": rewritten, "goal": goal,
                          "style_applied": bool(style_block)},
                    confidence=0.93)

    def _draft_content(self, entities: dict) -> dict:
        """Answer requests such as "draft an email asking my landlord to fix the heater".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        brief = _extract(entities, "brief", "topic", "raw_query")
        content_type = _normalise(
            entities.get("content_type") or entities.get("type", ""),
            _VALID_CONTENT_TYPES, _DEFAULT_CONTENT_TYPE,
        )
        tone = _normalise(entities.get("tone", ""), _VALID_TONES, _DEFAULT_TONE)
        length = _normalise(entities.get("length", ""), _VALID_LENGTHS, _DEFAULT_LENGTH)

        missing = _collect_missing(
            ("brief", brief, "What should the content be about?"),
        )
        if missing:
            return _clarify(missing)
        target, target_problem = parse_length_target(entities)
        if target_problem:
            return _clarify([target_problem])

        style_block = self._style_block(entities)
        try:
            draft, met, attempts = self._generate_with_target(
                _DRAFT_PROMPT.format(
                    content_type=content_type.replace("_", " "),
                    brief=brief, tone=tone, length=length,
                    style_block=style_block,
                    target_block=_target_block(target),
                ),
                target,
            )
        except LLMResponseError:
            logger.exception("_draft_content: LLM call failed.")
            return _err("I had trouble drafting that. Please try again.")

        title = f"{content_type.replace('_', ' ').title()} — {brief[:40]}"

        self._save("draft", draft, title, brief,
                    {"content_type": content_type, "tone": tone, "length": length,
                     "style_applied": bool(style_block)})

        return _ok(
            f"{title}\n\n{draft}" + _target_footer(draft, target, met),
            data={"title": title, "draft": draft, "content_type": content_type,
                  "style_applied": bool(style_block),
                  **_target_data(draft, brief, target, met, attempts)},
            confidence=0.92,
        )

    def _summarize_text(self, entities: dict) -> dict:
        """Answer requests such as "summarize this article for me".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = _extract(entities, "text", "content", "raw_query")
        if not _extract(entities, "text", "content"):
            # Only the raw command was supplied ("summarize my recent work and
            # highlight gaps"). Summarising that sentence made the model invent
            # a summary; ask for real text instead.
            cmd = re.sub(r"(?i)^\s*(?:please\s+)?(?:summari[sz]e|tl;?dr|sum up|give me a summary of)\b[:\s]*",
                         "", text or "")
            if len(cmd.split()) < 25:
                text = ""
        length = _normalise(entities.get("length", ""), _VALID_LENGTHS, "short")
        missing = _collect_missing(("text", text, "What text should I summarise? Paste it here."))
        if missing:
            return _clarify(missing)
        target, target_problem = parse_length_target(entities)
        if target_problem:
            return _clarify([target_problem])

        try:
            summary, met, attempts = self._generate_with_target(
                _SUMMARY_PROMPT.format(
                    length=length, text=text, target_block=_target_block(target)
                ),
                target,
            )
        except LLMResponseError:
            logger.exception("_summarize_text: LLM call failed.")
            return _err("I had trouble summarising that. Please try again.")

        self._save("summary", summary, "Summary", text, {"length": length})

        return _ok(summary + _target_footer(summary, target, met),
                    data={"summary": summary,
                          **_target_data(summary, text, target, met, attempts)},
                    confidence=0.93)

    def _expand_text(self, entities: dict) -> dict:
        """Answer requests such as "expand this paragraph with more detail".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = _extract(entities, "text", "content", "raw_query")
        length = _normalise(entities.get("length", ""), _VALID_LENGTHS, _DEFAULT_LENGTH)
        missing = _collect_missing(("text", text, "What text should I expand?"))
        if missing:
            return _clarify(missing)
        target, target_problem = parse_length_target(entities)
        if target_problem:
            return _clarify([target_problem])

        style_block = self._style_block(entities)
        try:
            expanded, met, attempts = self._generate_with_target(
                _EXPAND_PROMPT.format(
                    length=length, text=text, style_block=style_block,
                    target_block=_target_block(target),
                ),
                target,
            )
        except LLMResponseError:
            logger.exception("_expand_text: LLM call failed.")
            return _err("I had trouble expanding that. Please try again.")

        self._save("expansion", expanded, "Expanded text", text, {"length": length})

        return _ok(expanded + _target_footer(expanded, target, met),
                    data={"expanded": expanded, "style_applied": bool(style_block),
                          **_target_data(expanded, text, target, met, attempts)},
                    confidence=0.9)

    def _shorten_text(self, entities: dict) -> dict:
        """Shorten a text to a wanted length.

        Say, for example: "shorten this to fit in a tweet" or "cut this down to under 100 words".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = _extract(entities, "text", "content", "raw_query")
        length = _normalise(entities.get("length", ""), _VALID_LENGTHS, "short")
        missing = _collect_missing(("text", text, "What text should I shorten?"))
        if missing:
            return _clarify(missing)
        target, target_problem = parse_length_target(entities)
        if target_problem:
            return _clarify([target_problem])

        style_block = self._style_block(entities)
        try:
            shortened, met, attempts = self._generate_with_target(
                _SHORTEN_PROMPT.format(
                    length=length, text=text, style_block=style_block,
                    target_block=_target_block(target),
                ),
                target,
            )
        except LLMResponseError:
            logger.exception("_shorten_text: LLM call failed.")
            return _err("I had trouble shortening that. Please try again.")

        self._save("shortened", shortened, "Shortened text", text, {"length": length})

        return _ok(shortened + _target_footer(shortened, target, met),
                    data={"shortened": shortened, "style_applied": bool(style_block),
                          **_target_data(shortened, text, target, met, attempts)},
                    confidence=0.9)

    def _generate_outline(self, entities: dict) -> dict:
        """Answer requests such as "give me an outline for a report on renewable energy".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        topic = _extract(entities, "topic", "raw_query")
        length = _normalise(entities.get("length", ""), _VALID_LENGTHS, _DEFAULT_LENGTH)
        missing = _collect_missing(("topic", topic, "What should the outline be about?"))
        if missing:
            return _clarify(missing)

        try:
            result = self._llm_json(_OUTLINE_PROMPT.format(topic=topic, length=length))
        except LLMResponseError:
            logger.exception("_generate_outline: LLM call failed.")
            return _err("I had trouble outlining that. Please try again.")

        sections = [s for s in (result.get("sections") or []) if isinstance(s, dict)]
        if not sections:
            return _err("The outline came back empty. Please try again.")

        title = result.get("title") or topic.title()
        response = _format_outline(title, sections)

        self._save("outline", response, title, topic, {"num_sections": len(sections)})

        return _ok(response, data={"title": title, "sections": sections}, confidence=0.92)

    def _check_plagiarism(self, entities: dict) -> dict:
        """Spot-check a text's most distinctive passages and report sources.

        Metis has no web-scale index, so this never claims an originality
        score. What it does instead:

        - pick a few distinctive passages (uncommon words, names, numbers);
        - if a web search is attached, look each one up as an exact-phrase
          query and, when page fetching is available, confirm the passage
          really appears on the returned page;
        - report the *sources* it found — title, URL and whether the match
          was confirmed — rather than a bare similarity number.

        With no search attached it says so honestly and hands back the
        passages as ready-made quoted queries for a manual check.

        Say, for example: "is this plagiarized".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = _extract(entities, "text", "content", "raw_query")
        missing = _collect_missing(("text", text, "What text should I check?"))
        if missing:
            return _clarify(missing)

        try:
            wanted = int(entities.get("max_phrases", _DEFAULT_PLAGIARISM_PHRASES))
        except (TypeError, ValueError):
            wanted = _DEFAULT_PLAGIARISM_PHRASES
        wanted = max(1, min(wanted, _MAX_PLAGIARISM_PHRASES))
        phrases = distinctive_phrases(text[:_MAX_PLAGIARISM_TEXT_CHARS], k=wanted)

        if self._search_fn is None or not phrases:
            return self._plagiarism_unsupported(text, phrases)

        sources: list[dict[str, Any]] = []
        matched_phrases: set[str] = set()
        checked = 0
        fetches = 0
        any_results = False
        for phrase in phrases:
            try:
                results = self._search_fn(
                    f'"{phrase}"', max_results=_PLAGIARISM_RESULTS_PER_PHRASE
                )
            except Exception:
                logger.exception("_check_plagiarism: search failed for one passage.")
                continue
            checked += 1
            any_results = any_results or bool(results)
            for hit in (results or [])[:_PLAGIARISM_RESULTS_PER_PHRASE]:
                if not isinstance(hit, dict):
                    continue
                url = str(hit.get("url") or "").strip()
                title = str(hit.get("title") or "").strip()
                status = "possible"
                if self._fetch_fn is not None and url and fetches < _MAX_PLAGIARISM_FETCHES:
                    fetches += 1
                    try:
                        page = self._fetch_fn(url) or ""
                        if normalise_for_match(phrase) in normalise_for_match(page):
                            status = "confirmed"
                        elif page.strip():
                            # The engine returned it, but the passage isn't
                            # on the page: a false lead, so don't report it.
                            continue
                    except Exception:
                        logger.debug("_check_plagiarism: could not fetch %r.", url)
                sources.append({"phrase": phrase, "title": title,
                                "url": url, "status": status})
                matched_phrases.add(phrase)

        if checked == 0:
            return self._plagiarism_unsupported(text, phrases, search_failed=True)

        response = _format_plagiarism(checked, sources, matched_phrases)
        if not any_results:
            # Zero hits for every passage is also what an unavailable
            # browser looks like from here, so don't over-claim.
            response += ("\n\nEvery search came back empty. That can mean the "
                         "passages are unique — or that web search isn't working "
                         "right now (e.g. the browser isn't available).")
        self._save("plagiarism_check", response, "Plagiarism spot-check", text,
                    {"checked": checked, "matched": len(matched_phrases)})

        return _ok(
            response,
            data={
                "supported": True,
                "phrases_checked": checked,
                "phrases_matched": len(matched_phrases),
                "match_ratio": round(len(matched_phrases) / checked, 2),
                "sources": sources,
            },
            confidence=0.75,
        )

    def _plagiarism_unsupported(self, text: str, phrases: list[str],
                                search_failed: bool = False) -> dict:
        """Honest fallback: no live search available (or it failed).

        Args:
            text (str): The text to work on.
            phrases (list[str]): The phrases.
            search_failed (bool): Whether the search itself didn't work. Defaults to ``False``.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        response = (
            "I don't have a live web index to run a real plagiarism scan against, "
            "so I can't give you a reliable originality score. If you're worried "
            "about a specific passage, I can search the web for a distinctive "
            "sentence from it to spot-check for matches — or I can help make sure "
            "any borrowed material is properly cited instead."
        )
        if search_failed:
            response = ("I tried to search the web for your text's most distinctive "
                        "passages but the searches didn't work. ") + response
        if phrases:
            response += (
                "\n\nTo check by hand, paste these passages into a search engine "
                "with the quotes:\n" + "\n".join(f'  • "{p}"' for p in phrases)
            )
        self._save("plagiarism_check", response, "Plagiarism check (limited)", text,
                    {"phrases": len(phrases)})
        return _ok(
            response,
            data={"supported": False, "phrases": phrases,
                  "queries": [f'"{p}"' for p in phrases]},
            confidence=0.6,
        )

    def _generate_citation(self, entities: dict) -> dict:
        """Answer requests such as "give me an APA citation for this article".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        source = _extract(entities, "source", "raw_query")
        style = _normalise(entities.get("style", ""), _VALID_CITATION_STYLES,
                            _DEFAULT_CITATION_STYLE)
        missing = _collect_missing(("source", source, "What source should I cite?"))
        if missing:
            return _clarify(missing)

        # When the source is a document in your library, Athena knows its real title, authors,
        # year and DOI; cite from those instead of letting the model guess.
        known = self.queries.ask("athena", "reference_for", {"source": source}, default=None)
        if isinstance(known, dict) and known.get("title"):
            facts = {k: known.get(k) for k in ("title", "authors", "year", "doi", "arxiv_id") if known.get(k)}
            source = f"{source} (known details from the library: {json.dumps(facts, ensure_ascii=False)})"
        try:
            result = self._llm_json(_CITATION_PROMPT.format(style=style, source=source))
        except LLMResponseError:
            logger.exception("_generate_citation: LLM call failed.")
            return _err("I had trouble generating that citation. Please try again.")

        entry = result.get("reference_entry") if isinstance(result, dict) else None
        in_text = result.get("in_text", "") if isinstance(result, dict) else ""
        if not entry:
            return _err("The citation came back empty. Please try again.")

        response = f"{style.upper()} reference entry:\n{entry}"
        if in_text:
            response += f"\n\nIn-text: {in_text}"

        self._save("citation", entry, f"Citation ({style})", source, {"style": style})

        return _ok(response, data={"reference_entry": entry, "in_text": in_text,
                                     "style": style}, confidence=0.85)

    def _project(self, intent: str, entities: dict) -> dict:
        """Start a writing project, log words to it, or say where your projects stand.

        Say, for example: "wrote 800 words on the thesis report" or "start a writing project: thesis
        report, 15000 words by 1 March".

        Args:
            intent (str): ``project_start``, ``project_log`` or ``project_status``.
            entities (dict): ``name``, ``target_words``, ``due``, ``words``.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from datetime import date as _date
        from core.dates import future_day
        from .projects import status_line
        raw = str(entities.get("raw_query") or "")
        today = _date.today()
        if intent == "project_start":
            name = str(entities.get("name") or "").strip()
            if not name:
                m = re.search(r"(?:project|start(?:ing)?)\s*[:\-]?\s*(?:called\s+)?(?:the\s+|my\s+)?([a-z][\w '\-]{2,60}?)"
                              r"(?:,|\s+(?:of|with|at|for|by|due)\b|\s+\d|$)", raw, re.I)
                name = m.group(1).strip() if m else ""
            if not name:
                return _clarify(["What's the project called?"])
            target = entities.get("target_words")
            if target is None:
                m = re.search(r"(\d[\d,]*)\s*(?:k\b|thousand)?\s*words", raw, re.I)
                target = int(m.group(1).replace(",", "")) * (1000 if m and re.search(r"\d\s*(?:k\b|thousand)", m.group(0)) else 1) if m else 0
            due = None
            m = re.search(r"\b(?:by|due|before)\s+(.+?)(?:[,.]|$)", raw, re.I)
            when = str(entities.get("due") or (m.group(1) if m else ""))
            if when:
                due = future_day(when, today)
            p = self.projects.start(name, int(target or 0), due)
            return _ok("Started " + status_line(p, today), data={"project": p}, confidence=0.9)
        if intent == "project_log":
            words = entities.get("words")
            if words is None:
                m = re.search(r"(\d[\d,]*)\s*words", raw, re.I)
                words = int(m.group(1).replace(",", "")) if m else None
            p = self.projects.match(str(entities.get("name") or raw))
            if words is None or p is None:
                return _clarify(["How many words, and on which project?"])
            p = self.projects.log(p["name"], int(words))
            return _ok(f"Logged {int(words):,} words. " + status_line(p, today), data={"project": p}, confidence=0.9)
        projects = self.projects.active()
        if not projects:
            return _ok("No writing projects yet. Try \"start a writing project: thesis report, 15000 words by 1 March\".",
                       data={"projects": []}, confidence=0.8)
        return _ok("\n".join(status_line(p, today) for p in projects), data={"projects": projects})

    def _compose_email(self, entities: dict) -> dict:
        """Write the subject and body of a short email, in your learned voice when there is one.

        Hermes asks for this before it shows you a draft to send. Nothing is sent here.

        Say, for example: "word an email asking Priya to move our meeting to Friday".

        Args:
            entities (dict): ``instruction``, and optionally ``name`` (recipient's first name), ``subject``
                and ``tone``.

        Returns:
            dict: Response dict; ``data`` holds ``subject`` and ``body``.
        """
        instruction = str(entities.get("instruction") or "").strip()
        if not instruction:
            return _clarify(["What should the email say?"])
        name, tone = str(entities.get("name") or "").strip(), str(entities.get("tone") or "").strip()
        prompt = (self._style_block(entities)
                  + "Write a short, polite email for the user based on this "
                  f"instruction: {instruction!r}.\n"
                  + (f"Recipient first name: {name}.\n" if name else "")
                  + (f"Tone: {tone}.\n" if tone else "")
                  + "Do not invent facts, dates or names that are not in the instruction. Reply ONLY with "
                  'JSON: {"subject": "...", "body": "..."}')
        try:
            data = self._llm_json(prompt)
        except LLMResponseError:
            return _err("I couldn't word that email just now.")
        body = str((data or {}).get("body") or "").strip()
        if not body:
            return _err("The email came back empty.")
        subject = str(data.get("subject") or entities.get("subject") or "").strip()
        return _ok(body, data={"subject": subject, "body": body}, confidence=0.85)

    def _translate_text(self, entities: dict) -> dict:
        """Translate text into another language, in pieces small enough for the model.

        Say, for example: "translate this into French: good morning, everyone" or "translate into
        Marathi: the meeting is moved to Friday".

        Args:
            entities (dict): ``text`` (or ``content``) and ``target_language`` (or ``language``).

        Returns:
            dict: Response dict with the reply text under ``response``; ``data`` holds ``translation``,
                ``target_language`` and ``pieces``.
        """
        text = _extract(entities, "text", "content")
        lang = str(entities.get("target_language") or entities.get("language") or "").strip()
        missing = _collect_missing(("text", text, "What should I translate?"),
                                   ("target_language", lang, "Which language should I translate it into?"))
        if missing:
            return _clarify(missing)
        pieces, buf = [], ""
        for para in re.split(r"\n\s*\n|\n", text):
            if len(buf) + len(para) > _TRANSLATE_PIECE_CHARS and buf:
                pieces.append(buf)
                buf = para
            else:
                buf = f"{buf}\n{para}" if buf else para
        if buf:
            pieces.append(buf)
        out, failed = [], 0
        for piece in pieces[:_TRANSLATE_MAX_PIECES]:
            try:
                out.append(self._llm_text(f"Translate the following text into {lang}. Return ONLY the "
                                          f"translation, no commentary or preamble.\n\n{piece}").strip())
            except LLMResponseError:
                failed += 1
                out.append("[translation failed for this section]")
        if failed == len(out):
            return _err("I had trouble translating that. Please try again.")
        translation = "\n\n".join(out)
        note = (f"\n\n(I translated the first {_TRANSLATE_MAX_PIECES} sections; the rest was too long.)"
                if len(pieces) > _TRANSLATE_MAX_PIECES else "")
        return _ok(translation + note, data={"translation": translation, "target_language": lang,
                                             "pieces": len(out)}, confidence=0.85 if not failed else 0.6)

    def _check_consistency(self, entities: dict) -> dict:
        """Answer requests such as "check this document for consistent capitalization and
        terminology".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = _extract(entities, "text", "content", "raw_query")
        missing = _collect_missing(("text", text, "What text should I check for consistency?"))
        if missing:
            return _clarify(missing)

        try:
            result = self._llm_json(_CONSISTENCY_PROMPT.format(text=text))
        except LLMResponseError:
            logger.exception("_check_consistency: LLM call failed.")
            return _err("I had trouble checking that. Please try again.")

        issues = [i for i in (result.get("issues") or []) if isinstance(i, dict)]
        response = _format_consistency(issues)

        self._save("consistency", response, "Consistency check", text,
                    {"num_issues": len(issues)})

        return _ok(response, data={"issues": issues}, confidence=0.88)

    def _readability_report(self, entities: dict) -> dict:
        """Say how easy a text is to read.

        Say, for example: "how readable is this piece".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = _extract(entities, "text", "content", "raw_query")
        missing = _collect_missing(("text", text, "What text should I assess?"))
        if missing:
            return _clarify(missing)

        try:
            result = self._llm_json(_READABILITY_PROMPT.format(text=text))
        except LLMResponseError:
            logger.exception("_readability_report: LLM call failed.")
            return _err("I had trouble assessing readability. Please try again.")

        metrics = text_metrics(text)
        response = _format_readability(result if isinstance(result, dict) else {}, metrics)

        self._save("readability", response, "Readability report", text, {})

        data = dict(result) if isinstance(result, dict) else {}
        data["metrics"] = metrics
        return _ok(response, data=data, confidence=0.88)

    def _writing_stats(self) -> dict:
        """Say what you had Metis do so far.

        Say, for example: "how much writing have I had you help with".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            stats = self.db.get_stats()
        except Exception:
            logger.exception("_writing_stats: DB read failed.")
            return _err("I couldn't fetch your writing stats right now.")

        response = _format_stats(stats)
        return _ok(response, data=stats, confidence=0.97)

    # ------------------------------------------------------------------
    # Polish pass and writing session
    # ------------------------------------------------------------------

    def polish_pass(
        self,
        text: str,
        kind: str = "prose",
        entities: Optional[dict] = None,
        revise: bool = True,
    ) -> dict[str, Any]:
        """One round of critique, then (optionally) one revision.

        This is the public hook Orpheus calls for its polish-pass toggle and
        that ``writing_session`` / ``polish_text`` use. It never raises.

        Returns a dict with:
          ok        False if a step failed (see ``reason``); True otherwise
          polished  the revised text (the input unchanged if nothing to fix)
          changed   whether ``polished`` differs from the input
          issues    the concrete weaknesses the critique found
          verdict   "good" (nothing worth fixing) or "needs_work"

        ``kind="creative"`` tells the model to protect voice, imagery and
        line breaks, and skips the personal style profile: a poem should
        not be edited toward the user's email voice. Only a single round
        is ever run — the critique loop is deliberately not iterative.

        Args:
            text (str): The text to work on.
            kind (str): Kind of item. Defaults to ``'prose'``.
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.
            revise (bool): Whether to correct the text or only judge it. Defaults to ``True``.

        Returns:
            dict[str, Any]: One round of critique, then (optionally) one revision.
        """
        entities = entities or {}
        text = (text or "").strip()
        if not text:
            return {"ok": False, "polished": "", "changed": False,
                    "issues": [], "verdict": "good",
                    "reason": "there was no text to polish"}

        kind = kind if kind in _POLISH_KIND_NOTES else "prose"
        critique_note, revise_note = _POLISH_KIND_NOTES[kind]

        try:
            critique = self._llm_json(
                _POLISH_CRITIQUE_PROMPT.format(
                    kind_note=critique_note, text=text, max_issues=_MAX_POLISH_ISSUES,
                )
            )
        except LLMResponseError:
            logger.exception("polish_pass: critique step failed.")
            return {"ok": False, "polished": text, "changed": False,
                    "issues": [], "verdict": "good",
                    "reason": "the critique step failed"}
        if not isinstance(critique, dict):
            return {"ok": False, "polished": text, "changed": False,
                    "issues": [], "verdict": "good",
                    "reason": "the critique came back malformed"}

        issues = _str_list(critique.get("issues"), _MAX_POLISH_ISSUES)
        # The listed issues are the ground truth: a model that says
        # "needs_work" with nothing concrete gives us nothing to apply.
        verdict = "needs_work" if issues else "good"
        result: dict[str, Any] = {"ok": True, "polished": text, "changed": False,
                                   "issues": issues, "verdict": verdict}
        if not issues or not revise:
            return result

        style_block = self._style_block(entities) if kind == "prose" else ""
        try:
            revised = self._llm_text(
                _POLISH_REVISE_PROMPT.format(
                    style_block=style_block, kind_note=revise_note,
                    issues="\n".join(f"- {i}" for i in issues), text=text,
                )
            )
        except LLMResponseError:
            logger.exception("polish_pass: revision step failed.")
            return {**result, "ok": False, "reason": "the revision step failed"}

        # A revision that gutted or ballooned the piece is the model
        # ignoring "fix only these issues" — keep the original instead.
        before, after = count_words(text), count_words(revised)
        if before >= 10 and not (0.5 * before <= after <= 2.5 * before):
            return {**result, "ok": False,
                    "reason": "the revision drifted too far from the draft, so I kept the original"}

        result["polished"] = revised
        result["changed"] = revised.strip() != text
        return result

    def _polish_text(self, entities: dict) -> dict:
        """Polish a text without changing what it says.

        Say, for example: "polish this paragraph".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = _extract(entities, "text", "content", "raw_query")
        missing = _collect_missing(("text", text, "What text should I polish?"))
        if missing:
            return _clarify(missing)

        kind = str(entities.get("kind", "")).strip().lower()
        kind = kind if kind in _POLISH_KIND_NOTES else "prose"
        result = self.polish_pass(text, kind=kind, entities=entities)
        if not result["ok"]:
            return _err(f"I couldn't polish that: {result.get('reason', 'something went wrong')}.")

        if result["changed"]:
            issues = result["issues"]
            response = result["polished"]
            if issues:
                response += "\n\nWhat I fixed:\n" + "\n".join(f"  • {i}" for i in issues)
        else:
            response = "That already reads well — I'd leave it as it is."

        self._save("polish", result["polished"], "Polish pass", text,
                    {"changed": result["changed"], "num_issues": len(result["issues"]),
                     "kind": kind})
        return _ok(
            response,
            data={"polished": result["polished"], "changed": result["changed"],
                  "issues": result["issues"], "verdict": result["verdict"], "ok": True},
            confidence=0.9,
        )

    def _writing_session(self, entities: dict) -> dict:
        """One command: Orpheus drafts, Metis critiques once and polishes.

        The original Orpheus draft is always kept (as version 1 of the
        creation); the polished text is added as version 2, so the session
        never costs you the draft.

        Say, for example: "start a writing session for a short story about a lighthouse keeper".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        topic = _extract(entities, "topic", "brief", "subject", "raw_query")
        kind = _session_kind(entities)
        missing = _collect_missing(
            ("topic", topic, "What should it be about?"),
            ("kind", kind, "Should I write a poem, a story, or song lyrics?"),
        )
        if missing:
            return _clarify(missing)

        # Fiction and verse are Orpheus's: it drafts (and, if asked, gets Metis's polish
        # pass and keeps both versions). Metis records the session and its notes.
        do_polish = _truthy(entities.get("polish"), default=True)
        o_entities: dict[str, Any] = {"topic": topic, "polish": do_polish}
        for key in _SESSION_PASSTHROUGH:
            if entities.get(key):
                o_entities[key] = entities[key]
        drafted = self.actions.request("orpheus_" + _SESSION_KIND_TO_ORPHEUS[kind], o_entities,
                                       label=f"draft a {kind} about {topic[:40]}")
        if drafted is None:
            return _err(
                "I couldn't start the writing session, because the draft didn't come. "
                "That usually means my language model isn't answering: check that Ollama is running, and try again."
            )
        if drafted.get("proposed"):
            return _ok(drafted["response"], data={"plan_id": drafted["proposed"]}, confidence=0.6)

        data = drafted.get("data", {}) if isinstance(drafted, dict) else {}
        if data.get("needs_clarification"):
            return drafted
        draft = str(data.get(kind) or "").strip()
        if not draft:
            return _err(
                (drafted.get("response") if isinstance(drafted, dict) else "")
                or "I couldn't get a draft started. Please try again."
            )
        creation_id = data.get("creation_id")
        title = f"Writing session — {kind}: {topic[:40]}"

        info = data.get("polish") or {}
        if do_polish:
            issues = list(info.get("issues") or [])
            result = {"ok": bool(info.get("applied")), "reason": info.get("reason"),
                      "issues": issues, "verdict": "needs_work" if issues else "good"}
        else:   # critique only: Metis reads the draft itself and changes nothing
            result = self.polish_pass(draft, kind="creative", entities=entities, revise=False)
            issues = list(result.get("issues", []))
        final = draft
        changed = bool(info.get("changed"))
        if changed and creation_id is not None:   # the unpolished draft is Orpheus's version 1
            versions = self.queries.ask("orpheus", "creation_versions", {"creation_id": creation_id}, default=[]) or []
            if versions and versions[0].get("content"):
                draft = str(versions[0]["content"])

        session_id = self._save(
            "session", final, title, topic,
            {"kind": kind, "topic": topic, "draft": draft, "issues": issues,
             "verdict": result.get("verdict", "good"), "polished": changed,
             "orpheus_creation_id": creation_id},
        )

        lines = [title, "", final]
        if issues:
            lines += ["", "Metis's notes:"] + [f"  • {i}" for i in issues]
        lines += ["", _session_status(result, changed, do_polish, creation_id)]
        return _ok(
            "\n".join(lines).strip(),
            data={"session_id": session_id, "title": title, "kind": kind,
                  "topic": topic, "draft": draft, "final": final,
                  "issues": issues, "verdict": result.get("verdict", "good"),
                  "polished": changed, "creation_id": creation_id},
            confidence=0.9,
        )

    # ------------------------------------------------------------------
    # Style profile
    # ------------------------------------------------------------------

    def _learn_style(self, entities: dict) -> dict:
        """Learn your writing style from a text of yours.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = _extract(entities, "text", "content", "sample", "raw_query")
        if not text:
            return _clarify([
                "Paste a sample of your own writing — a few paragraphs works "
                "best — and I'll learn your voice from it."
            ])
        text = text[:_MAX_STYLE_SAMPLE_CHARS]
        n_words = count_words(text)
        if n_words < _MIN_STYLE_SAMPLE_WORDS:
            return _ok(
                f"That's only {n_words} words — I need at least "
                f"{_MIN_STYLE_SAMPLE_WORDS} to say anything real about your style. "
                "Paste a longer sample.",
                data={"needs_more": True, "words": n_words}, confidence=0.6,
            )

        try:
            existing = self.db.get_style_samples()
            if len(existing) >= _MAX_STYLE_SAMPLES:
                return _ok(
                    f"I'm already holding {_MAX_STYLE_SAMPLES} samples. Say "
                    "'forget my writing style' to start over.",
                    data={"at_limit": True}, confidence=0.6,
                )
            self.db.add_style_sample(text, label=_extract(entities, "label", "name"),
                                     word_count=n_words)
            samples = self.db.get_style_samples()
        except Exception:
            logger.exception("_learn_style: DB operation failed.")
            return _err("I couldn't save that sample right now.")

        profile, notes_ok = self._build_profile(samples)
        try:
            self.db.save_style_profile(json.dumps(profile), len(samples))
        except Exception:
            logger.exception("_learn_style: could not save profile.")
            return _err("I couldn't save your style profile right now.")

        response = (
            f"Learned from your sample ({n_words} words). "
            f"I now have {len(samples)} sample(s), ~{profile['total_words']} words in total.\n\n"
            + _format_style_profile(profile)
        )
        if not notes_ok:
            response += ("\n\n(I couldn't get a written summary of your voice this "
                         "time, so this is based on measurements only.)")
        return _ok(response, data={"profile": profile, "samples": len(samples),
                                    "summary_available": notes_ok}, confidence=0.9)

    def _build_profile(self, samples: list[dict]) -> tuple[dict, bool]:
        """Measure every sample; add an LLM voice summary from the latest few.

        Args:
            samples (list[dict]): Your texts.

        Returns:
            tuple[dict, bool]: What was measured.
        """
        texts = [str(x["text"]) for x in samples]
        stats = compute_style_stats(texts)
        profile: dict[str, Any] = {
            "sample_count": len(texts),
            "total_words": stats.get("total_words", 0),
            "stats": stats,
            "traits": describe_style_stats(stats),
            "voice_summary": "",
            "signature_traits": [],
            "avoid": [],
        }
        recent = "\n\n---\n\n".join(texts[-3:])[-_STYLE_NOTES_INPUT_CHARS:]
        try:
            notes = self._llm_json(_STYLE_NOTES_PROMPT.format(samples=recent))
        except LLMResponseError:
            logger.exception("_build_profile: voice-summary call failed.")
            return profile, False
        if not isinstance(notes, dict):
            return profile, False
        profile["voice_summary"] = str(notes.get("voice_summary") or "").strip()[:400]
        profile["signature_traits"] = _str_list(notes.get("signature_traits"), 6)
        profile["avoid"] = _str_list(notes.get("avoid"), 3)
        return profile, bool(profile["voice_summary"] or profile["signature_traits"])

    def _show_style_profile(self) -> dict:
        """Answer requests such as "what's my writing style profile".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        profile = self._load_profile()
        if not profile:
            return _ok(
                "I haven't learned your writing style yet. Paste a sample of your "
                "own writing and say 'learn my writing style'.",
                data={"has_profile": False}, confidence=0.8,
            )
        return _ok(
            f"Your writing voice (from {profile.get('sample_count', 0)} sample(s), "
            f"~{profile.get('total_words', 0)} words)\n\n" + _format_style_profile(profile)
            + "\n\nI apply this when I correct, rewrite, clarify, draft, expand or "
              "shorten your text. Say 'forget my writing style' to reset it.",
            data={"has_profile": True, "profile": profile}, confidence=0.95,
        )

    def _clear_style_profile(self) -> dict:
        """Answer requests such as "forget my writing style".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            removed = self.db.clear_style()
        except Exception:
            logger.exception("_clear_style_profile: DB operation failed.")
            return _err("I couldn't clear your style profile right now.")
        if not removed:
            return _ok("There was no style profile to clear.",
                        data={"removed": 0}, confidence=0.8)
        return _ok(f"Done — I've forgotten your writing style and deleted {removed} "
                    "sample(s).", data={"removed": removed}, confidence=0.95)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def _export_session(self, entities: dict) -> dict:
        """Write a writing session (or any saved Metis item) to .md or .txt.

        Picks, in order: the item ``session_id`` / ``id`` names; otherwise
        the latest writing session; otherwise the latest item of any kind.

        Say, for example: "export that writing session as a text file".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw_id = entities.get("session_id")
        if raw_id in (None, ""):
            raw_id = entities.get("id")
        try:
            if raw_id not in (None, ""):
                item_id = _to_int(raw_id)
                if item_id is None or item_id < 1:
                    return _clarify(["Which session do you mean? Give me its number."])
                item = self.db.get_item(item_id)
                if item is None:
                    return _ok(f"I can't find a saved item numbered {item_id}.",
                                data={"found": False}, confidence=0.7)
            else:
                item = self.db.get_latest("session")
                if item is None:
                    recent = self.db.get_all(limit=1)
                    item = recent[0] if recent else None
                if item is None:
                    return _ok("There's nothing to export yet.",
                                data={"found": False}, confidence=0.7)
        except Exception:
            logger.exception("_export_session: DB read failed.")
            return _err("I couldn't look that up right now.")

        try:
            meta = json.loads(item.get("metadata") or "{}")
            if not isinstance(meta, dict):
                meta = {}
        except (TypeError, ValueError):
            meta = {}

        fmt = normalise_format(entities.get("format") or entities.get("file_format"))
        title = item.get("title") or str(item.get("type", "")).title() or "Metis export"
        kind = str(meta.get("kind") or "")

        sections: list[tuple[str, str]] = []
        if item.get("type") == "session":
            if meta.get("polished") and meta.get("draft"):
                sections.append(("Original draft", str(meta["draft"])))
            issues = _str_list(meta.get("issues"), _MAX_POLISH_ISSUES)
            if issues:
                sections.append(("Metis's notes", "\n".join(f"- {i}" for i in issues)))

        doc = render_document(
            title, str(item.get("content") or ""), fmt,
            meta=[("Type", str(item.get("type", ""))), ("Kind", kind),
                  ("Created", str(item.get("logged_at", "")))],
            sections=sections,
            preserve_lines=kind in VERSE_TYPES or kind == "poem",
        )

        requested = _extract(entities, "filename", "file_name", "name")
        stem = safe_stem(requested, "") if requested else ""
        stem = stem or f"metis-{item['id']}-{slugify(title, 'session')}"
        try:
            path = write_export(self._export_dir, stem, fmt, doc)
        except OSError:
            logger.exception("_export_session: could not write export file.")
            return _err("I couldn't write the export file. Check the export folder is writable.")

        return _ok(f"Exported '{title}' to {path}",
                    data={"path": str(path), "format": fmt, "item_id": item["id"]},
                    confidence=0.92)


# ---------------------------------------------------------------------------
# Module-level pure helpers
# ---------------------------------------------------------------------------

def _extract(entities: dict, *keys: str) -> str:
    """Return the first non-empty value found under any of *keys*.

    Args:
        entities (dict): Entities the NLU extracted for this request.
        *keys (str): The names of the details to try, in this order.

    Returns:
        str: The parsed value.
    """
    for key in keys:
        value = entities.get(key, "")
        if value and str(value).strip():
            return str(value).strip()
    return ""


def _truthy(value: Any, default: bool = False) -> bool:
    """Interpret a loosely-typed flag from NLU entities; unknown -> *default*.

    Args:
        value (Any): The value to work on.
        default (bool): What to give when nothing fits. Defaults to ``False``.

    Returns:
        bool: True for yes, False for no.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    word = str(value or "").strip().lower()
    if word in _TRUE_WORDS:
        return True
    if word in _FALSE_WORDS:
        return False
    return default


def _to_int(value: Any) -> Optional[int]:
    """Parse 12, "12" or "session 12" to an int; None if there isn't one.

    Args:
        value (Any): The value to work on.

    Returns:
        Optional[int]: What was understood; see above.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    import re
    m = re.search(r"\d+", str(value or ""))
    return int(m.group()) if m else None


def _str_list(value: Any, limit: int) -> list[str]:
    """Keep only non-empty strings from an LLM-supplied list, capped at *limit*.

    Args:
        value (Any): The value to work on.
        limit (int): How many to give at most.

    Returns:
        list[str]: The entries, each a ``str``.
    """
    if not isinstance(value, list):
        return []
    out = [str(v).strip() for v in value if isinstance(v, str) and v.strip()]
    return out[:limit]


def _session_kind(entities: dict) -> str:
    """Resolve poem / lyrics / story from entities, or from words in raw_query.

    Args:
        entities (dict): Entities the NLU extracted for this request.

    Returns:
        str: The text.
    """
    for key in ("kind", "type", "form", "medium", "content_type"):
        word = str(entities.get(key, "")).strip().lower()
        if word in _SESSION_KIND_ALIASES:
            return _SESSION_KIND_ALIASES[word]
    import re
    for token in re.findall(r"[a-z]+", str(entities.get("raw_query", "")).lower()):
        if token in _SESSION_KIND_ALIASES:
            return _SESSION_KIND_ALIASES[token]
    return ""


def _session_status(result: dict, changed: bool, do_polish: bool,
                    creation_id: Any) -> str:
    """One-line footer saying what the session did with the draft.

    Args:
        result (dict): Result to inspect.
        changed (bool): Whether the text was changed.
        do_polish (bool): Whether to improve the style after correcting.
        creation_id (Any): Identifier of the creation.

    Returns:
        str: One-line footer saying what the session did with the draft.
    """
    ref = f" (creation #{creation_id})" if creation_id is not None else ""
    if not result.get("ok"):
        reason = result.get("reason") or "it couldn't run"
        return f"(Polish pass skipped: {reason}. Draft kept as written{ref}.)"
    if changed:
        return (f"(Polished from the original draft — the draft is saved as "
                f"version 1{ref}.)")
    if not do_polish:
        return f"(Critique only — draft left as written{ref}.)"
    return f"(Metis found nothing worth changing. Draft saved{ref}.)"


def _style_clause(profile: dict) -> str:
    """Build the prompt fragment that carries a learned voice profile.

    Starts with a newline and has no trailing newline, so the templates can
    place it right after the role line; returns "" when the profile has
    nothing usable in it.

    Args:
        profile (dict): How you write.

    Returns:
        str: The prompt fragment that carries a learned voice profile.
    """
    summary = str(profile.get("voice_summary") or "").strip()
    traits = _str_list(profile.get("signature_traits"), 6) + _str_list(profile.get("traits"), 8)
    avoid = _str_list(profile.get("avoid"), 3)
    if not (summary or traits):
        return ""
    lines = ["", "Match the user's personal writing voice and do not flatten it "
                 "into a generic style. Only change what the task requires."]
    if summary:
        lines.append(f"Voice: {summary}")
    if traits:
        lines.append("Habits to keep: " + "; ".join(traits) + ".")
    if avoid:
        lines.append("This writer would not: " + "; ".join(avoid) + ".")
    return "\n".join(lines)


def _format_style_profile(profile: dict) -> str:
    """Write what is typical for your way of writing.

    Args:
        profile (dict): How you write.

    Returns:
        str: The formatted style profile.
    """
    lines: list[str] = []
    summary = str(profile.get("voice_summary") or "").strip()
    if summary:
        lines += [summary, ""]
    traits = _str_list(profile.get("traits"), 12)
    if traits:
        lines.append("Measured habits:")
        lines += [f"  • {t}" for t in traits]
    signature = _str_list(profile.get("signature_traits"), 6)
    if signature:
        lines += ["", "Signature traits:"] + [f"  • {t}" for t in signature]
    avoid = _str_list(profile.get("avoid"), 3)
    if avoid:
        lines += ["", "Would not: " + "; ".join(avoid)]
    return "\n".join(lines).strip() or "Not enough text yet to say much."


def _target_block(target: Optional[LengthTarget]) -> str:
    """Prompt fragment for a length target ("" when none).

    Args:
        target (Optional[LengthTarget]): The target to act on.

    Returns:
        str: Prompt fragment for a length target ("" when none).
    """
    return target.instructions() if target is not None and target.is_set else ""


def _describe_target(target: LengthTarget) -> str:
    """Say the wanted length and level in words.

    Args:
        target (LengthTarget): The target to act on.

    Returns:
        str: The text.
    """
    parts: list[str] = []
    if target.target_words is not None:
        parts.append(f"about {target.target_words} words")
    if target.min_words is not None:
        parts.append(f"at least {target.min_words} words")
    if target.max_words is not None:
        parts.append(f"at most {target.max_words} words")
    if target.grade is not None:
        parts.append(f"grade {target.grade:g} reading level")
    return " and ".join(parts)


def _target_footer(text: str, target: Optional[LengthTarget], met: bool = True) -> str:
    """Short, honest note on whether a requested target was hit.

    Args:
        text (str): The text to work on.
        target (Optional[LengthTarget]): The target to act on.
        met (bool): Whether the wanted length was reached. Defaults to ``True``.

    Returns:
        str: The text.
    """
    if target is None or not target.is_set:
        return ""
    m = text_metrics(text)
    measured = f"{m['words']} words"
    if target.grade is not None:
        measured += f", grade {m['grade']:g}"
    if met:
        return f"\n\n({measured} — target met.)"
    return (f"\n\n({measured} — I couldn't quite reach {_describe_target(target)}; "
            "ask me to try again or loosen the target.)")


def _target_data(output: str, source: str, target: Optional[LengthTarget],
                 met: bool, attempts: int) -> dict[str, Any]:
    """Structured target results for `data` (empty when no target was set).

    Args:
        output (str): Where to write the output.
        source (str): Where the data came from.
        target (Optional[LengthTarget]): The target to act on.
        met (bool): Whether the wanted length was reached.
        attempts (int): How many tries went into the work.

    Returns:
        dict[str, Any]: A dictionary with ``target``, ``target_met``, ``attempts``,
            ``output_words``, ``input_words`` and ``reading_grade``.
    """
    if target is None or not target.is_set:
        return {}
    m = text_metrics(output)
    return {
        "target": target.as_dict(),
        "target_met": met,
        "attempts": attempts,
        "output_words": m["words"],
        "input_words": count_words(source),
        "reading_grade": m["grade"],
    }


def _format_plagiarism(checked: int, sources: list[dict],
                       matched: set[str]) -> str:
    """Render the spot-check outcome, sources first, with honest caveats.

    Args:
        checked (int): How many sentences were compared.
        sources (list[dict]): The sources.
        matched (set[str]): The sentences that were found elsewhere.

    Returns:
        str: The formatted plagiarism.
    """
    caveat = (
        "This only samples a few passages — it isn't a full scan, so no matches "
        "doesn't prove the text is original, and a match can just be a quotation "
        "or a common phrase. If anything here is borrowed, cite it (I can format "
        "the citation for you)."
    )
    if not sources:
        return (f"I spot-checked {checked} distinctive passage(s) against a web "
                f"search and found no matching pages.\n\n{caveat}")
    lines = [f"I spot-checked {checked} distinctive passage(s) against a web "
             f"search; {len(matched)} of {checked} turned up elsewhere:", ""]
    by_phrase: dict[str, list[dict]] = {}
    for src in sources:
        by_phrase.setdefault(src["phrase"], []).append(src)
    for phrase, hits in by_phrase.items():
        lines.append(f'  “{phrase}”')
        for hit in hits:
            label = hit.get("title") or hit.get("url") or "(untitled)"
            status = "confirmed on the page" if hit["status"] == "confirmed" else \
                "search match, not verified"
            url = f" — {hit['url']}" if hit.get("url") else ""
            lines.append(f"      → {label}{url} ({status})")
    lines += ["", caveat]
    return "\n".join(lines)


def _normalise(value: str, valid: frozenset[str], default: str) -> str:
    """Return *value* if it is in *valid* (case-insensitive), else *default*.

    Args:
        value (str): The value.
        valid (frozenset[str]): The allowed words.
        default (str): What to give when nothing fits.

    Returns:
        str: The cleaned value.
    """
    stripped = str(value).strip().lower()
    if not stripped:
        return default
    if stripped in valid:
        return stripped
    for v in valid:
        if stripped.startswith(v) or v.startswith(stripped):
            return v
    logger.debug("_normalise: %r not in valid set; using default %r.", value, default)
    return default


def _collect_missing(*checks: tuple[str, str, str]) -> list[str]:
    """List the questions for whatever is missing.

    Args:
        *checks (tuple[str, str, str]): What is needed: the detail, its question and its value.

    Returns:
        list[str]: The questions for whatever is missing.
    """
    return [question for _, value, question in checks if not value]


def _clarify(questions: list[str] | str) -> dict:
    """Build a question back to you.

    Args:
        questions (list[str] | str): The questions to ask you, or one.

    Returns:
        dict: Response dict with the reply text under ``response``.
    """
    return {
        "response": questions if isinstance(questions, str) else " ".join(questions),
        "data": {"needs_clarification": True},
        "confidence": 0.6,
    }


def _format_corrections(corrected: str, changes: list[dict]) -> str:
    """Write the corrected text and what was changed.

    Args:
        corrected (str): The corrected text.
        changes (list[dict]): The changes that were made.

    Returns:
        str: The formatted corrections.
    """
    if not changes:
        return f"No errors found.\n\n{corrected}"
    lines = [corrected, "", f"Changes ({len(changes)}):"]
    for c in changes:
        ctype = c.get("type", "edit")
        original = c.get("original", "")
        suggestion = c.get("suggestion", "")
        lines.append(f"  • [{ctype}] \"{original}\" → \"{suggestion}\"")
    return "\n".join(lines)


def _format_style_suggestions(suggestions: list[dict], revised: str) -> str:
    """Write the text in your style, with what was changed.

    Args:
        suggestions (list[dict]): What could be better.
        revised (str): The text in your style.

    Returns:
        str: The formatted style suggestions.
    """
    if not suggestions:
        return revised or "No style issues found."
    lines = ["Style suggestions:"]
    for s in suggestions:
        category = s.get("category", "style")
        issue = s.get("issue", "")
        fix = s.get("suggestion", "")
        lines.append(f"  • [{category}] {issue} → {fix}")
    if revised:
        lines += ["", "Revised:", revised]
    return "\n".join(lines)


def _format_outline(title: str, sections: list[dict]) -> str:
    """Write an outline as text.

    Args:
        title (str): Title text.
        sections (list[dict]): The parts of the outline.

    Returns:
        str: The formatted outline.
    """
    lines = [title, ""]
    for i, section in enumerate(sections, start=1):
        heading = section.get("heading", f"Section {i}")
        lines.append(f"{i}. {heading}")
        for point in section.get("points") or []:
            lines.append(f"   - {point}")
    return "\n".join(lines).strip()


def _format_consistency(issues: list[dict]) -> str:
    """Write where a text contradicts itself or changes its spelling.

    Args:
        issues (list[dict]): What was found.

    Returns:
        str: The formatted consistency.
    """
    if not issues:
        return "No consistency issues found."
    lines = [f"Consistency issues ({len(issues)}):"]
    for issue in issues:
        category = issue.get("category", "general")
        description = issue.get("description", "")
        examples = issue.get("examples") or []
        lines.append(f"  • [{category}] {description}")
        for ex in examples:
            lines.append(f"      e.g. {ex}")
    return "\n".join(lines)


def _format_readability(result: dict, metrics: Optional[dict] = None) -> str:
    """Write how easy a text is to read.

    Args:
        result (dict): Result to inspect.
        metrics (Optional[dict]): The figures that were measured. Optional.

    Returns:
        str: The formatted readability.
    """
    ease = result.get("reading_ease", "unknown")
    variety = result.get("sentence_variety", "unknown")
    issues = [i for i in (result.get("issues") or []) if isinstance(i, str)]
    suggestions = [s for s in (result.get("suggestions") or []) if isinstance(s, str)]

    lines: list[str] = []
    if metrics and metrics.get("words"):
        lines += [
            f"Measured: {metrics['words']} words, {metrics['sentences']} sentence(s), "
            f"{metrics['avg_sentence_words']:g} words per sentence on average",
            f"Flesch reading ease {metrics['reading_ease']:g} "
            f"({ease_label(metrics['reading_ease'])}), grade level ≈ {metrics['grade']:g}",
            "",
        ]
    lines += [f"Reading ease: {ease}", f"Sentence variety: {variety}"]
    if issues:
        lines.append("")
        lines.append("Issues:")
        lines += [f"  • {i}" for i in issues]
    if suggestions:
        lines.append("")
        lines.append("Suggestions:")
        lines += [f"  • {s}" for s in suggestions]
    return "\n".join(lines)


def _format_stats(stats: dict) -> str:
    """Write how often each ability was used.

    Args:
        stats (dict): The figures.

    Returns:
        str: The formatted stats.
    """
    total = stats.get("total", 0)
    by_type = stats.get("by_type", {})
    if not total:
        return "No writing activity logged yet."
    lines = [f"Total writing items: {total}", ""]
    for type_, counts in sorted(by_type.items()):
        lines.append(
            f"  • {type_}: {counts['count']} "
            f"(≈{counts['input_chars']} chars in / {counts['output_chars']} chars out)"
        )
    return "\n".join(lines)


def _safe_db(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Call a DB function, logging and swallowing any exception.

    Returns the function's result (e.g. the new row id), or None on failure.

    Args:
        fn (Any): Function to call.
        *args (Any): Extra positional arguments, passed through.
        **kwargs (Any): Extra keyword arguments, passed through.

    Returns:
        Any: The function's result . None if ``Exception`` is caught.
    """
    try:
        return fn(*args, **kwargs)
    except Exception:
        logger.exception("DB write failed (fn=%s); writing output unaffected.", fn)
        return None


def _ok(response: str, data: Optional[dict[str, Any]] = None,
        confidence: float = 0.9) -> dict[str, Any]:
    """Build a normal answer.

    Args:
        response (str): Response to inspect.
        data (Optional[dict[str, Any]]): Input data. Optional.
        confidence (float): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

    Returns:
        dict[str, Any]: Response dict with the reply text under ``response``.
    """
    return {"response": response, "data": data or {}, "confidence": confidence}


def _err(response: str) -> dict[str, Any]:
    """Build an answer for something that didn't work.

    Args:
        response (str): Response to inspect.

    Returns:
        dict[str, Any]: Response dict with the reply text under ``response``.
    """
    return {"response": response, "data": {}, "confidence": 0.0}
