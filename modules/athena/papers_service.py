"""
modules/athena/papers_service.py

Paper discovery for Athena: watching arXiv (and IEEE, when a key is set) for
the topics you follow, downloading new papers into the library, indexing them
and announcing them with a ``paper.discovered`` event. Mnemosyne listens to that
event to keep the digest in your notes and to remember what you follow.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

_PAPERS_RE = re.compile(r"(?:watch|follow|stop watching|unwatch)\s+(?:arxiv\s+)?(?:for\s+)?(?P<t>.+)", re.I)


def _ok(response: str, data: Optional[dict] = None, confidence: float = 0.9) -> dict:
    """Build a normal answer.

    Args:
        response (str): Response to inspect.
        data (Optional[dict]): Input data. Optional.
        confidence (float): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

    Returns:
        dict: Response dict with the reply text under ``response``.
    """
    return {"response": response, "data": data or {}, "confidence": confidence}


def _text(entities: dict, *names: str) -> str:
    """Read the first detail that holds text.

    Args:
        entities (dict): Entities the NLU extracted for this request.
        *names (str): The names to try, in this order.

    Returns:
        str: The first detail that holds text.
    """
    for n in names:
        v = entities.get(n)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _arg_from_raw(kind: str, raw: str, group: str = "t") -> str:
    """Pull the topic out of a request such as "watch arXiv for transformers".

    Args:
        kind (str): Kind of argument; only ``papers`` is used here.
        raw (str): The user's text.
        group (str): Regex group to return. Defaults to ``'t'``.

    Returns:
        str: The topic, or an empty string.
    """
    m = _PAPERS_RE.search(raw or "")
    return m.group(group).strip(" .?!,\"'") if m else ""


class PaperDiscovery:
    """Watch research sources for followed topics and bring new papers into the library."""

    def __init__(self, cfg: dict, db_path: str, llm: Any = None,
                 ingest: Callable[[Optional[str]], Any] = lambda d: None,
                 publish: Callable[[str, dict], Any] = lambda e, p: None) -> None:
        """Set up discovery; the monitor itself starts only when ``cfg["enabled"]`` is true.

        Args:
            cfg (dict): The ``athena.papers`` settings.
            db_path (str): SQLite file for followed topics and papers already seen.
            llm (Any): Language model used to score relevance. Optional.
            ingest (Callable[[Optional[str]], Any]): Athena's ingest, called on the papers folder after a check.
                Defaults to a function that does nothing.
            publish (Callable[[str, dict], Any]): Athena's event publisher. Defaults to a function that does nothing.
        """
        self._cfg = dict(cfg or {})
        self._db_path = str(db_path)
        self._llm = llm
        self._ingest = ingest
        self._publish = publish
        self.paper_monitor = None
        self._configure_papers()

    def handle(self, entities: dict, raw: str) -> dict:
        """Answer a ``watch_papers`` request.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): The user's text.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        return self._papers_intent(entities, raw)

    def run_background_jobs(self, now: Optional[float] = None) -> dict:
        """Check for new papers once a day per topic.

        Args:
            now (Optional[float]): Current time as a Unix timestamp. Optional.

        Returns:
            dict: ``{"papers": n}`` when a check ran, otherwise ``{}``.
        """
        import time as _time
        now = _time.time() if now is None else now
        if self.paper_monitor is None or not self._papers_due(now):
            return {}
        try:
            return {"papers": len(self.check_papers().get("new", []))}
        except Exception:
            logger.exception("Background paper check failed.")
            return {}

    def _configure_papers(self) -> None:
        """Prepare the watch for new papers from the settings."""
        pc = self._cfg
        if not pc.get("enabled"):
            self.paper_monitor = None
            return
        try:
            from modules.athena.papers import ArxivSource, PaperMonitor
            sources = self._paper_sources(pc, ArxivSource)
            self.paper_monitor = PaperMonitor(
                self._db_path, self._papers_dir(), llm=self._llm,
                max_new_per_query=int(pc.get("max_new_per_query", 5)),
                lookback_days=int(pc.get("lookback_days", 14)),
                sources=sources,
            )
        except Exception:
            logger.exception("Athena: paper monitor could not start; disabled.")
            self.paper_monitor = None

    @staticmethod
    def _paper_sources(pc: dict, arxiv_cls) -> list:
        """Sources named in ``papers.sources`` (default arXiv only).

        IEEE is added only when asked for AND ``IEEE_API_KEY`` is set; a missing
        key is a warning, not an error, so arXiv monitoring keeps working. An
        unknown source name is ignored with a warning.

        Args:
            pc (dict): The settings for papers.
            arxiv_cls: The class that asks arXiv, passed in for tests.

        Returns:
            list: Sources named in ``papers.sources`` (default arXiv only).
        """
        import os
        wanted = pc.get("sources") or ["arxiv"]
        if isinstance(wanted, str):
            wanted = [wanted]
        out: list = []
        for name in (str(w).strip().lower() for w in wanted):
            if name == "arxiv":
                out.append(arxiv_cls())
            elif name == "ieee":
                key = os.environ.get("IEEE_API_KEY", "").strip()
                if not key:
                    logger.warning("papers.sources lists ieee but IEEE_API_KEY is not set; IEEE skipped.")
                    continue
                from modules.athena.ieee_source import DEFAULT_DAILY_LIMIT, IeeeSource
                limit = int((pc.get("ieee") or {}).get("daily_limit", DEFAULT_DAILY_LIMIT))
                out.append(IeeeSource(key, daily_limit=limit))
            else:
                logger.warning("papers.sources: unknown source %r ignored.", name)
        return out or [arxiv_cls()]

    def _paper_source_label(self) -> str:
        """"arXiv", or "arXiv and IEEE" - how the intent names what it watches.

        Returns:
            str: The text.
        """
        names = {"arxiv": "arXiv", "ieee": "IEEE"}
        pm = self.paper_monitor
        labels = [names.get(s.name, s.name) for s in (pm.sources if pm else [])] or ["arXiv"]
        return " and ".join(labels)

    def _papers_dir(self) -> str:
        """The folder in which found papers are saved.

        Returns:
            str: The folder in which found papers are saved.
        """
        explicit = self._cfg.get("docs_dir")
        if explicit:
            return str(explicit)
        try:   # default: a subfolder of the library, so the next ingest picks the papers up
            from modules.athena.config import get_config as athena_config
            return str(Path(athena_config().data_dir) / "arxiv")
        except Exception:
            return str(Path(self._db_path).parent / "papers")

    def _papers_intent(self, entities: dict, raw: str) -> dict:
        """Answer requests about watched papers: add, stop, list and look now.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        pm = self.paper_monitor
        if pm is None:
            return _ok("Paper monitoring is off. Set athena.papers.enabled in laptop_config.yaml "
                       "to turn it on.", confidence=0.5)
        low = (raw or "").lower()
        action = _text(entities, "action").lower()
        topic = _text(entities, "topic", "subject")
        if not topic and not action:
            topic = _arg_from_raw("papers", raw)
        if not action:
            if any(w in low for w in ("stop watching", "unwatch", "stop following", "remove")):
                action = "remove"
            elif any(w in low for w in ("check", "any new", "new papers", "look for new", "fetch")):
                action = "check"
            elif any(w in low for w in ("list", "what am i watching", "which topics", "my interests")):
                action = "list"
            else:
                action = "add" if topic else "list"

        if action == "list":
            items = pm.list_interests()
            if not items:
                return _ok("You're not watching any research topics yet. Say 'watch arXiv for' a topic.", confidence=0.6)
            return _ok("Watching: " + "; ".join(i["query"] for i in items) + ".", data={"interests": items})
        if action == "add":
            if not topic:
                return _ok("Which research topic should I watch?", confidence=0.3)
            added = pm.add_interest(topic)
            if added:
                self._publish("topic_followed", {"topic": topic})
            return _ok(f"Now watching {self._paper_source_label()} for {topic}." if added
                       else f"I'm already watching {topic}.")
        if action == "remove":
            if not topic:
                return _ok("Which topic should I stop watching?", confidence=0.3)
            removed = pm.remove_interest(topic)
            if removed:
                self._publish("topic_unfollowed", {"topic": topic})
            return _ok(f"Stopped watching {topic}." if removed else f"I wasn't watching {topic}.")

        result = self.check_papers()
        new = result.get("new", [])
        quota = result.get("quota_skipped") or []
        note = (f" The daily limit for {' and '.join(q.upper() if q == 'ieee' else q for q in quota)} "
                f"is used up, so I'll try that again tomorrow.") if quota else ""
        if result.get("errors") and not new:
            return _ok(f"I couldn't reach {self._paper_source_label()} just now. I'll try again later.{note}",
                       confidence=0.3)
        if not new:
            return _ok(f"No new papers matching your topics.{note}", data={"new": 0})
        titles = "; ".join(p.title for p in new[:5]) + ("…" if len(new) > 5 else "")
        return _ok(f"{len(new)} new paper(s), added to your documents: {titles}.{note}",
                   data={"new": [p.paper_id for p in new]})

    def check_papers(self) -> dict:
        """Fetch new papers, index them into the library and announce them. Never raises.

        Returns:
            dict: New papers.
        """
        if self.paper_monitor is None:
            return {"new": [], "errors": 0}
        try:
            result = self.paper_monitor.check()
        except Exception:
            logger.exception("Paper check failed.")
            return {"new": [], "errors": 1}
        new = result.get("new", [])
        if new:
            try:
                self._ingest(self._papers_dir())
            except Exception:
                logger.exception("Ingest after the paper check failed; the files are picked up by the next ingest.")
            try:
                from modules.athena.papers import digest_markdown
                self._publish("paper_discovered", {
                    "count": len(new), "titles": [p.title for p in new[:20]],
                    "digest": digest_markdown(new),
                    "sources": [s.name for s in self.paper_monitor.sources]})
            except Exception:
                logger.exception("Announcing new papers failed; continuing.")
        return result

    def _papers_due(self, now_ts: float) -> bool:
        """Whether a day has passed since the last look.

        Args:
            now_ts (float): The present time in seconds.

        Returns:
            bool: True if a day has passed since the last look, otherwise False.
        """
        interests = self.paper_monitor.list_interests()
        if not interests:
            return False
        stamps = [i["last_checked"] for i in interests if i.get("last_checked")]
        if len(stamps) < len(interests):
            return True                      # an interest that was never checked
        try:
            oldest = min(datetime.fromisoformat(s) for s in stamps)
        except ValueError:
            return True
        if oldest.tzinfo is None:
            oldest = oldest.replace(tzinfo=timezone.utc)
        return now_ts - oldest.timestamp() >= 24 * 3600
