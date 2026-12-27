"""Proofread a whole document file: Word (.docx), Markdown, plain text, or LaTeX (text paragraphs only).

The original is never touched. Metis writes an edited copy next to it ("<name> (Hestia edits).docx") and a report
("<name> - edit report.md") listing every change word by word, plus the technical-writing check of the whole
document. A correction is only applied when it is a correction: one that changes a number, a unit, a citation or
an equation reference, or that grows or shrinks the paragraph by more than a quarter, is rejected and the paragraph is
left as it was. In Word files, a paragraph whose words carry mixed formatting (some bold, a different font) is left
untouched and its suggestion goes in the report, so no formatting is lost.

It runs in the background (a chapter can take a few minutes on a local model) and announces when it's done.
"""
from __future__ import annotations

import logging
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import checks

logger = logging.getLogger(__name__)

SUPPORTED = (".docx", ".md", ".markdown", ".txt", ".tex")


@dataclass
class Para:
    """Para record."""
    index: int
    text: str
    kind: str = "body"            # body | heading | code | table | math | references | skip
    uniform: bool = True          # docx: every run formatted the same


def _runs_uniform(p) -> bool:
    """Whether a paragraph has one format throughout, so that it can be changed safely.

    Args:
        p: The paragraph.

    Returns:
        bool: True if a paragraph has one format throughout, so that it can be changed safely,
            otherwise False.
    """
    keys = set()
    for r in p.runs:
        if not r.text:
            continue
        f = r.font
        keys.add((r.bold, r.italic, r.underline, f.name, f.size, f.superscript, f.subscript,
                  getattr(f.color, "rgb", None) if f.color is not None and f.color.type is not None else None,
                  r.style.name if r.style is not None else None))
    return len(keys) <= 1


def read_paragraphs(path: Path) -> list[Para]:
    """Read a document's paragraphs.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        list[Para]: A document's paragraphs.
    """
    ext = path.suffix.lower()
    if ext == ".docx":
        import docx
        d = docx.Document(str(path))
        out, refs = [], False
        for i, p in enumerate(d.paragraphs):
            style = (p.style.name if p.style is not None else "") or ""
            text = p.text
            kind = "body"
            if re.match(r"(?i)heading|title|subtitle|caption|toc", style):
                kind = "heading"
                if re.match(r"(?i)^\s*(references|bibliography)\s*$", text):
                    refs = True
            elif refs:
                kind = "references"
            elif re.search(r"(?i)code|equation|math", style) or "<m:oMath" in p._p.xml:
                kind = "math"
            out.append(Para(i, text, kind, _runs_uniform(p)))
        return out
    raw = path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"(\n\s*\n)", raw)
    out, refs, fence = [], False, False
    idx = 0
    for b in blocks:
        if not b.strip():
            out.append(Para(idx, b, "skip"))
            idx += 1
            continue
        s = b.strip()
        kind = "body"
        if s.startswith("```") or fence:
            kind = "code"
            if s.count("```") % 2 == 1:
                fence = not fence
        elif re.match(r"^#{1,6}\s", s) or (ext == ".tex" and re.match(r"\\(?:sub)*section|\\chapter", s)):
            kind = "heading"
            if re.search(r"(?i)\b(references|bibliography)\b", s):
                refs = True
        elif refs:
            kind = "references"
        elif s.startswith("|") or s.startswith("$$") or (ext == ".tex" and ("\\" in s or "$" in s)):
            kind = "math" if "$" in s or "\\" in s else "table"
        elif ext == ".tex" and s.startswith("%"):
            kind = "skip"
        out.append(Para(idx, b, kind))
        idx += 1
    return out


def full_text(paras: list[Para]) -> str:
    """Join the paragraphs that are text.

    Args:
        paras (list[Para]): The paragraphs.

    Returns:
        str: The paragraphs that are text.
    """
    return "\n".join(p.text for p in paras if p.kind != "skip") if paras else ""


_KEEP = re.compile(r"\d+(?:[.,]\d+)?|\[\d+(?:[-–,]\s*\d+)*\]|\b(?:Fig|Figure|Table|Eq|Equation)s?\.?\s*\(?\d+\)?")


def safe_correction(before: str, after: str) -> tuple[bool, str]:
    """Is *after* a correction of *before*, not a rewrite? (numbers, citations and references untouched)

    Args:
        before (str): Is *after* a correction of *before*, not a rewrite?
        after (str): Is *after* a correction of *before*, not a rewrite?

    Returns:
        tuple[bool, str]: The values, in a fixed order: ``bool``, ``str``.
    """
    if not after or not after.strip():
        return False, "empty"
    if after.strip() == before.strip():
        return False, "unchanged"
    a, b = len(before.split()), len(after.split())
    if a and abs(b - a) / a > 0.25:
        return False, f"changed the length too much ({a} -> {b} words)"
    if sorted(_KEEP.findall(before)) != sorted(_KEEP.findall(after)):
        return False, "would have changed a number, citation or reference"
    return True, ""


@dataclass
class Job:
    """Job record."""
    path: Path
    status: str = "starting"
    total: int = 0
    done: int = 0
    applied: int = 0
    suggested: int = 0
    rejected: int = 0
    out_file: Optional[Path] = None
    report: Optional[Path] = None
    error: Optional[str] = None
    started: float = field(default_factory=time.time)
    finished: Optional[float] = None


class Proofreader:
    """*correct(text) -> corrected text or None* is Metis' copy editor (one paragraph at a time)."""

    def __init__(self, correct: Callable[[str], Optional[str]], notify: Optional[Callable[[str], None]] = None,
                 min_chars: int = 40, max_paragraphs: int = 400) -> None:
        """Initialise the ``Proofreader``.

        Args:
            correct (Callable[[str], Optional[str]]): Corrects one paragraph; None leaves it as it
                is.
            notify (Optional[Callable[[str], None]]): Gets the messages. Optional.
            min_chars (int): Minimum chars. Defaults to ``40``.
            max_paragraphs (int): Maximum paragraphs. Defaults to ``400``.
        """
        self.correct = correct
        self.notify = notify
        self.min_chars = min_chars
        self.max_paragraphs = max_paragraphs
        self.job: Optional[Job] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def running(self) -> bool:
        """Whether a document is being proofread.

        Returns:
            bool: True if a document is being proofread, otherwise False.
        """
        return bool(self._thread and self._thread.is_alive())

    def start(self, path: Path, background: bool = True) -> Job:
        """Begin to correct a document, usually in the background.

        Args:
            path (Path): Filesystem path to work on.
            background (bool): Whether to work in the background and return at once. Defaults to
                ``True``.

        Returns:
            Job: The ``Job``.
        """
        self.job = Job(Path(path))
        if background:
            self._thread = threading.Thread(target=self._run_safe, daemon=True, name="MetisProofread")
            self._thread.start()
        else:
            self._run_safe()
        return self.job

    def _run_safe(self) -> None:
        """Proofread in the background and tell you when it is done."""
        job = self.job
        try:
            self._run(job)
        except Exception as exc:
            logger.exception("proofreading failed")
            job.status, job.error = "failed", type(exc).__name__
        finally:
            job.finished = time.time()
        if self.notify:
            try:
                self.notify(self.summary())
            except Exception:
                logger.debug("proofread notify failed", exc_info=True)

    def _run(self, job: Job) -> None:
        """Correct a document, paragraph by paragraph.

        Args:
            job (Job): The work to do.
        """
        paras = read_paragraphs(job.path)
        todo = [p for p in paras if p.kind == "body" and len(p.text.strip()) >= self.min_chars][: self.max_paragraphs]
        job.total = len(todo)
        job.status = "proofreading"
        edits: dict[int, str] = {}
        notes: list[str] = []
        for p in todo:
            before = p.text.strip()
            try:
                after = self.correct(before)
            except Exception:
                logger.debug("paragraph correction failed", exc_info=True)
                after = None
            job.done += 1
            if after is None:
                continue
            ok, why = safe_correction(before, after)
            if not ok:
                if why not in ("unchanged", "empty"):
                    job.rejected += 1
                    notes.append(f"### Paragraph {p.index + 1}: not changed\nThe suggestion {why}, so the paragraph "
                                 f"was left as it was.\n")
                continue
            diff = checks.format_diff(checks.word_diff(before, after.strip()), limit=30)
            if p.uniform:
                edits[p.index] = after.strip()
                job.applied += 1
                notes.append(f"### Paragraph {p.index + 1}\n{diff}\n")
            else:
                job.suggested += 1
                notes.append(f"### Paragraph {p.index + 1}: suggested only (mixed formatting kept)\n{diff}\n\n"
                             f"> {after.strip()}\n")
        job.status = "writing"
        job.out_file = self._write_copy(job.path, paras, edits)
        new_paras = [Para(p.index, edits.get(p.index, p.text), p.kind) for p in paras]
        issues = checks.technical_check(full_text(new_paras))
        job.report = job.path.with_name(f"{job.path.stem} - edit report.md")
        job.report = _unique(job.report)
        job.report.write_text(
            f"# Edits to {job.path.name}\n\n{job.applied} paragraph(s) corrected, {job.suggested} suggested only, "
            f"{job.rejected} suggestion(s) rejected as rewrites, of {job.total} checked. The original is unchanged; the "
            f"corrected copy is {job.out_file.name}.\n\n## Corrections\n\n" + ("\n".join(notes) or "None needed.\n")
            + "\n## Technical-writing check of the corrected copy\n\n" + checks.format_report(issues, 20) + "\n",
            encoding="utf-8")
        job.status = "done"

    def _write_copy(self, src: Path, paras: list[Para], edits: dict[int, str]) -> Path:
        """Save a copy with the corrections; the original stays.

        Args:
            src (Path): Source path or text.
            paras (list[Para]): The paragraphs.
            edits (dict[int, str]): The new text for each paragraph that changed.

        Returns:
            Path: The ``Path``.
        """
        dest = _unique(src.with_name(f"{src.stem} (Hestia edits){src.suffix}"))
        if src.suffix.lower() == ".docx":
            import docx
            d = docx.Document(str(src))
            for i, p in enumerate(d.paragraphs):
                if i in edits:
                    runs = [r for r in p.runs if r.text]
                    if runs:
                        lead = re.match(r"^\s*", p.text).group(0)
                        tail = re.search(r"\s*$", p.text).group(0)
                        runs[0].text = lead + edits[i] + tail
                        for r in runs[1:]:
                            r.text = ""
            d.save(str(dest))
        else:
            parts = []
            for p in paras:
                if p.index in edits:
                    lead = re.match(r"^\s*", p.text).group(0)
                    tail = re.search(r"\s*$", p.text).group(0)
                    parts.append(lead + edits[p.index] + tail)
                else:
                    parts.append(p.text)
            dest.write_text("".join(parts), encoding="utf-8")
        return dest

    def summary(self) -> str:
        """Say how far the proofreading is, or what came of it.

        Returns:
            str: The finished text.
        """
        j = self.job
        if j is None:
            return "No proofreading has been started."
        if j.status == "failed":
            return f"Proofreading {j.path.name} failed ({j.error})."
        if j.status != "done":
            return f"Proofreading {j.path.name}: {j.done} of {j.total} paragraphs checked so far."
        mins = (j.finished - j.started) / 60 if j.finished else 0
        return (f"Finished proofreading {j.path.name} ({mins:.1f} min): {j.applied} paragraph(s) corrected"
                + (f", {j.suggested} suggestion(s) where formatting is mixed" if j.suggested else "")
                + (f", {j.rejected} rewrite(s) refused" if j.rejected else "")
                + f". Edited copy: {j.out_file}. Report with every change: {j.report}. Your original is unchanged.")


def _unique(path: Path) -> Path:
    """Find a free name by adding a number.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        Path: A free name by adding a number.
    """
    if not path.exists():
        return path
    for i in range(2, 1000):
        cand = path.with_name(f"{path.stem} {i}{path.suffix}")
        if not cand.exists():
            return cand
    return path


_PATH = re.compile(r"""(?:"([^"]+\.(?:docx|md|markdown|txt|tex))"|'([^']+\.(?:docx|md|markdown|txt|tex))'|"""
                   r"""((?:[A-Za-z]:[\\/]|~[\\/]|/|\.{1,2}[\\/])?[^\s"'<>|*?]+\.(?:docx|md|markdown|txt|tex)))""", re.I)


def find_path(text: str, roots: tuple = ()) -> Optional[Path]:
    """A document path in *text* that exists: absolute, ~, relative, or just a name found under *roots*.

    Args:
        text (str): Your text.
        roots (tuple): The folders to go through. Defaults to ``()``.

    Returns:
        Optional[Path]: A document path in *text* that exists: absolute, ~, relative, or just a name
            found under *roots*. None when there is nothing to give.
    """
    for m in _PATH.finditer(text or ""):
        raw = next(g for g in m.groups() if g)
        # unquoted names with spaces ("my chapter.docx"): also try the match with up to 4 words before it
        before = (text or "")[:m.start()].split()
        cands = [raw] + [" ".join(before[-k:] + [raw]) for k in range(1, min(4, len(before)) + 1)] \
            if not (m.group(1) or m.group(2)) else [raw]
        for c in cands:
            p = Path(c).expanduser()
            if p.is_file():
                return p.resolve()
        for c in reversed(cands):
            name = Path(c).name
            for r in roots:
                base = Path(r).expanduser()
                hits = list(base.rglob(name)) if base.is_dir() else []
                if hits:
                    return max(hits, key=lambda h: h.stat().st_mtime)
    return None
