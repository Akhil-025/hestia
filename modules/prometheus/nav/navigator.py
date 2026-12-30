"""
Navigator: Hestia's answer to an AI browser. One method per intent, each returning
``{"response", "data", "confidence"}`` (plus ``needs_confirmation`` / ``needs_clarification`` when needed).

Everything runs on this computer: searches go out, but pages are read, ranked, summarised and remembered locally by
your own model, and nothing you browse is sent to an AI company.
"""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional

from . import compare as cmp, history as hist, media, tabs as tabmod, textools
from .agent import Policy, WebAgent
from .answer import Answer, AnswerEngine, Source, _ask_llm
from .extract import Page
from .fetch import Fetcher, PageStore, load_blocklist
from .rank import BM25, chunk, sentences, terms
from .search import Searcher
from .tasks import TaskManager, describe_schedule, parse_schedule

logger = logging.getLogger(__name__)

_URL = re.compile(r"https?://[^\s<>\"')\]]+|\b(?:www\.)[^\s<>\"')\]]+|\b[a-z0-9-]+\.(?:com|in|org|net|io|co|dev|ai|edu|gov|app|me)(?:/[^\s<>\"')\]]*)?", re.I)
_FOLLOW = re.compile(r"^\s*(?:and|also|so|but|then|what about|how about|why|how come|tell me more|more on|more about|explain|"
                     r"elaborate|go deeper|compare|which|what else|is that|are they|does it|do they|is it|and what|why not)\b|"
                     r"\b(?:it|they|them|that|those|these|this one|the first|the second|the latter|the former)\b", re.I)


def _ok(text: str, data: Optional[dict] = None, confidence: float = 0.9, **extra) -> dict:
    """Build a normal answer.

    Args:
        text (str): The text to work on.
        data (Optional[dict]): Input data. Optional.
        confidence (float): How sure the answer is, from 0 to 1. Defaults to ``0.9``.
        **extra: Extra keyword arguments, passed through.

    Returns:
        dict: Response dict with the reply text under ``response``.
    """
    return {"response": text, "data": data or {}, "confidence": confidence, **extra}


def _ask(text: str, data: Optional[dict] = None) -> dict:
    """Build a question back to you.

    Args:
        text (str): The text to work on.
        data (Optional[dict]): Input data. Optional.

    Returns:
        dict: Response dict with the reply text under ``response``.
    """
    d = dict(data or {})
    d["needs_clarification"] = True
    return {"response": text, "data": d, "confidence": 0.5}


class Navigator:
    """Everything about the web that needs several steps: answers with sources, research, tabs,
    videos and tasks.
    """
    def __init__(self, config: Optional[dict] = None, llm=None, browser_agent=None, data_dir: str = "data",
                 searcher: Optional[Searcher] = None, fetcher: Optional[Fetcher] = None, link: Any = None,
                 tasks: Optional[TaskManager] = None, driver_factory: Optional[Callable] = None,
                 history_files: Optional[Callable] = None, http_get: Optional[Callable] = None, sync_wait: float = 25.0):
        """Initialise the ``Navigator``.

        Args:
            config (Optional[dict]): Configuration mapping. Optional.
            llm: Language-model client. Optional.
            browser_agent: Controls a browser without a window. Optional.
            data_dir (str): Path of the data folder. Defaults to ``'data'``.
            searcher (Optional[Searcher]): Searches the web. Optional.
            fetcher (Optional[Fetcher]): Reads web pages. Optional.
            link (Any): The connection to your browser. Optional.
            tasks (Optional[TaskManager]): The tasks. Optional.
            driver_factory (Optional[Callable]): Makes the browser control; for tests. Optional.
            history_files (Optional[Callable]): Finds your browser's history; for tests. Optional.
            http_get (Optional[Callable]): Fetches an address; for tests. Optional.
            sync_wait (float): How many seconds to wait before a task goes to the background.
                Defaults to ``25.0``.
        """
        cfg = config or {}
        self.cfg = cfg
        self.llm = llm
        self.data_dir = Path(data_dir)
        self.blocklist = load_blocklist(cfg.get("blocklist_file"))
        browser_text = None
        if browser_agent is not None and hasattr(browser_agent, "fetch_text"):
            browser_text = lambda url: browser_agent.fetch_text(url, max_chars=200_000)
        self.store = PageStore(self.data_dir / "web_pages.db")
        self.fetcher = fetcher or Fetcher(browser_text=browser_text, store=self.store, blocklist=self.blocklist)
        bsearch = getattr(browser_agent, "search_web_results", None)
        self.searcher = searcher or Searcher(cfg.get("searxng_url"), browser_search=bsearch,
                                             region=cfg.get("search_region", "in-en"))
        self.engine = AnswerEngine(self.searcher, self.fetcher.get, llm, str(self.data_dir / "research"))
        self.cdp_url = cfg.get("cdp_url", "http://127.0.0.1:9222")
        self.link = link if link is not None else tabmod.BrowserLink(self.cdp_url)
        self.policy = Policy(self.data_dir / "web_agent_policy.json")
        self._driver_factory = driver_factory
        self._history_files = history_files
        if http_get is None:
            import requests
            http_get = requests.get
        self.http_get = http_get
        self.sync_wait = sync_wait
        self.thread: dict = {}
        self.last_page: Optional[Page] = None
        self.tasks = tasks or TaskManager(self.data_dir / "web_tasks.db", {}, int(cfg.get("max_background_tasks", 2)))
        self.tasks.runners.update({"ask": self._run_ask, "research": self._run_research, "agent": self._run_agent,
                                   "brief": self._run_brief})

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _text(entities: dict, raw: str) -> str:
        """Take your own words, as they are more complete than what was read out of them.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            str: Your own words.
        """
        t = str(entities.get("text") or entities.get("query") or entities.get("question") or "")
        return raw if raw and (not t or len(raw) >= len(t)) else (t or raw or "")

    def _format(self, a: Answer, show_sources: int = 6) -> str:
        """Write an answer with its sources and what to be careful about.

        Args:
            a (Answer): The answer.
            show_sources (int): Whether to show sources. Defaults to ``6``.

        Returns:
            str: The formatted text.
        """
        out = a.text.strip()
        if a.sources:
            out += "\n\nSources:\n" + a.sources_block(show_sources)
        notes = []
        v = a.verification or {}
        if v.get("flagged"):
            notes.append(f"⚠ {v['flagged']} statement(s) didn't match their cited source - check those")
        if v.get("injection_blocked"):
            notes.append(f"ignored {v['injection_blocked']} hidden instruction(s) planted in a page")
        if notes:
            out += "\n(" + "; ".join(notes) + ".)"
        return out

    def _connected(self) -> bool:
        """Whether your browser is connected.

        Returns:
            bool: True if your browser is connected, otherwise False.
        """
        try:
            return bool(self.link.available())
        except Exception:
            return False

    def _schedule_and_background(self, text: str) -> tuple[Optional[str], bool]:
        """Read whether something should be repeated or done in the background.

        Args:
            text (str): The text to work on.

        Returns:
            tuple[Optional[str], bool]: The values, in a fixed order: ``Optional[str]``, ``bool``.
        """
        return parse_schedule(text), bool(re.search(r"\b(?:in the background|background task|while i|let me know when|"
                                                     r"get back to me|notify me when|ping me when)\b", text, re.I))

    def _submit(self, kind: str, title: str, payload: dict, schedule: Optional[str]) -> dict:
        """Begin a task in the background, or plan it.

        Args:
            kind (str): Kind of item.
            title (str): Title text.
            payload (dict): Request or event payload.
            schedule (Optional[str]): When it is repeated.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        t = self.tasks.submit(kind, title, payload, schedule)
        if schedule:
            return _ok(f"Scheduled task #{t.id}: {title} - {describe_schedule(schedule)}. Results go to your Hestia inbox; "
                       f"say \"cancel task {t.id}\" to stop it.", {"task": t.id, "schedule": schedule})
        return _ok(f"Started task #{t.id} in the background: {title}. I'll put the result in your Hestia inbox; ask "
                   f"\"how's task {t.id}\" any time.", {"task": t.id})

    # ------------------------------------------------------------------ ask the web
    def ask(self, entities: dict, raw: str) -> dict:
        """Answer a question from the web.

        Say, for example: "what's the real-world range of the Tata Nexon EV, with sources" or "who
        is the current prime minister of India".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        if not text.strip():
            return _ask("What would you like me to find out?")
        try:
            schedule, bg = self._schedule_and_background(text)
        except ValueError as exc:
            return _ask(str(exc))
        if re.search(r"\bdeep research\b|\bin[- ]depth\b|\bfull report\b|\bresearch report\b|\bliterature review\b", text, re.I):
            return self.deep_research(entities, raw)
        mode = "pro" if re.search(r"\b(?:pro search|thorough|detailed|comprehensive|everything about|compare|vs\.?|versus|pros and cons)\b",
                                  text, re.I) else "quick"
        if schedule:
            q = re.sub(r"\b(?:every|each)\s+\w+(?:\s+at\s+\S+(?:\s*[ap]m)?)?|\b(?:daily|weekly|hourly)\b(?:\s+at\s+\S+)?", "", text, flags=re.I).strip(" ,.")
            kind = "brief" if re.search(r"\bnews|brief|headlines|update", text, re.I) else "ask"
            return self._submit(kind, q, {"question": q, "mode": mode}, schedule)
        if bg:
            return self._submit("ask", text, {"question": text, "mode": "pro"}, None)
        history, prior, extra = "", None, None
        th = self.thread
        if th and time.time() - th.get("t", 0) < 900 and len(text.split()) <= 14 and _FOLLOW.search(text):
            _ans = re.sub(r'\[\d+\]', '', th['a'].text)[:700]
            history = f"Q: {th['q']}\nA: {_ans}"
            prior = th["a"].sources[:4]
            q = f"{text} (context: {th['q']})"
        else:
            q = text
        pages = self._pages_from_request(text)
        if pages:
            extra = pages
        a = self.engine.ask(q, mode, history=history, prior_sources=prior, extra_pages=extra)
        a.question = text
        self.thread = {"q": text, "a": a, "t": time.time()}
        return _ok(self._format(a), a.to_data(), 0.92 if a.sources else 0.5)

    def deep_research(self, entities: dict, raw: str) -> dict:
        """Research a subject in depth, in the background.

        Say, for example: "do deep research on solid-state batteries for EVs".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: A dictionary with the details.
        """
        text = self._text(entities, raw)
        q = re.sub(r"^\s*(?:please\s+)?(?:do|run|start)?\s*(?:a\s+)?(?:deep research|research report|full report|in[- ]depth research)"
                   r"\s*(?:on|into|about|for)?\s*", "", text, flags=re.I).strip() or text
        try:
            schedule, _ = self._schedule_and_background(text)
        except ValueError as exc:
            return _ask(str(exc))
        return self._submit("research", f"deep research: {q[:80]}", {"question": q}, schedule)

    def fact_check(self, entities: dict, raw: str) -> dict:
        """Check whether a statement is true.

        Say, for example: "fact check: the Great Wall of China is visible from space".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        claim = textools.inline_text(text) or text
        if re.fullmatch(r"\s*(?:fact[- ]?check|verify)\s+(?:this|that|it|the selection|what i (?:copied|selected))\s*\??", text, re.I):
            sel = self._selection()
            if not sel:
                return _ask("Which claim? Quote it, select it in your browser, or copy it, then ask again.")
            claim = sel[:500]
        a = self.engine.fact_check(claim)
        return _ok(self._format(a), a.to_data(), 0.9 if a.sources else 0.5)

    # ------------------------------------------------------------------ pages and tabs
    def _pages_from_request(self, text: str) -> list[Page]:
        """The pages that a request means: addresses or open tabs.

        Args:
            text (str): The text to work on.

        Returns:
            list[Page]: The pages that a request means: addresses or open tabs.
        """
        urls = [u if u.startswith("http") else "https://" + u for u in _URL.findall(text)]
        out = []
        for u in urls[:6]:
            p = self.fetcher.get(u)
            if p is not None and p.text:
                out.append(p)
        if out:
            return out
        if re.search(r"\b(?:this|current|the open|my current)\s+(?:page|tab|article|site|video|doc)\b|@\w|\btabs?\b|\bon (?:this|the) page\b", text, re.I):
            return [p for p, _ in self._tab_pages(text)]
        return []

    def _tab_pages(self, text: str) -> list[tuple[Page, str]]:
        """The text of the tab you are looking at.

        Args:
            text (str): The text to work on.

        Returns:
            list[tuple[Page, str]]: The text of the tab you are looking at.
        """
        if self._connected():
            try:
                tabs = self.link.tabs()
                active = self.link.active(tabs) if re.search(r"\bthis|current|here\b", text, re.I) else None
                chosen = tabmod.pick(tabs, text, active) or ([active] if active else [])
                out = []
                for t in chosen[:8]:
                    page, sel = self.link.read(t)
                    if page.text and len(page.text) < 300:
                        fetched = self.fetcher.get(t.url)
                        if fetched and len(fetched.text) > len(page.text):
                            page = fetched
                    self.store.add(page)
                    out.append((page, sel))
                if out:
                    self.last_page = out[0][0]
                return out
            except Exception:
                logger.info("reading tabs failed", exc_info=True)
        if self.last_page is not None and re.search(r"\b(?:this|that|the)\s+(?:page|article)\b", text, re.I):
            return [(self.last_page, "")]
        return []

    def _selection(self) -> str:
        """What you marked in the browser, or copied.

        Returns:
            str: What you marked in the browser, or copied.
        """
        if self._connected():
            try:
                tabs = self.link.tabs()
                act = self.link.active(tabs)
                if act:
                    _, sel = self.link.read(act)
                    if sel:
                        return sel
            except Exception:
                logger.debug("selection read failed", exc_info=True)
        return textools.clipboard() or ""

    def page(self, entities: dict, raw: str) -> dict:
        """Say what is on a page, or answer a question about it.

        Say, for example: "summarise this page".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        if _URL.search(text):
            pages = [(p, "") for p in self._pages_from_request(text)]
        else:
            pages = self._tab_pages(text)
            if not pages and self.last_page is not None and not self._connected():
                pages = [(self.last_page, "")]
        if not pages:
            link = _URL.search(text)
            if link:
                return _ask(f"I couldn't read {link[0]}. The site may be down, refuse programs, or need a sign-in.")
            if not self._connected():
                return _ask("Which page? Give me a link, or connect your browser so I can see your tabs:\n"
                            + tabmod.setup_instructions())
            return _ask("Which page or tab? Say 'this page', '@site', 'tab 3' or paste a link.")
        question = re.sub(r"\b(?:summari[sz]e|tl;?dr|this|the|current|page|tab|article|site|on|in|of|for me|please|what does|"
                          r"say about|tell me about|tabs?|@\w+|https?://\S+)\b", " ", text, flags=re.I)
        wants_summary = bool(re.search(r"summari|tl;?dr|gist|key points|what is (?:this|it) about|overview|recap", text, re.I)) \
            or len(terms(question)) < 2
        sources, extra = [], []
        for i, (p, sel) in enumerate(pages[:6], 1):
            body = (sel + "\n\n" if sel and re.search(r"selected|selection|highlighted", text, re.I) else "") + p.text
            cs = chunk(body) or [body[:1500]]
            if wants_summary:
                keep = cs[:3] + ([c for c in cs[3:]][: max(0, 6 - 3)] if len(pages) == 1 else [])
            else:
                sc = BM25(cs).score(text)
                keep = [cs[k] for k in sorted(range(len(cs)), key=lambda k: -sc[k])[:4]]
            sources.append(Source(i, p.url, p.title or p.domain, p.domain, p.published, keep, body))
        if len(pages) == 1:
            self.last_page = pages[0][0]
        task = ("Summarise this page: what it is, the key points and any numbers, and anything the reader should "
                "watch out for." if wants_summary and len(pages) == 1 else
                "Summarise each page in a line or two, then what they have in common and how they differ." if wants_summary
                else text)
        out, used = self.engine.write(task, sources, 220 if len(pages) == 1 else 320)
        out, stats = self.engine.verify(out, sources)
        a = Answer(text, out, sources, "page", "page", used, stats)
        return _ok(self._format(a, 6), {**a.to_data(), "pages": [p.url for p, _ in pages]})

    def tabs(self, entities: dict, raw: str) -> dict:
        """List, find, open or close tabs in your browser.

        Say, for example: "close my duplicate tabs".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        if not self._connected():
            return _ok("I can't see your browser yet. " + tabmod.setup_instructions(), {"connected": False}, 0.7)
        tabs = self.link.tabs()
        t = text.lower()
        if not tabs:
            return _ok("No tabs are open in the connected browser.", {"tabs": []})
        if re.search(r"\b(?:close|remove|kill)\b.*\bduplicat|\bduplicat\w*\b.*\bclose", t) or re.search(r"\bdedupe?\b", t):
            dup = tabmod.duplicates(tabs)
            closed = [d for d in dup if self.link.close(d.id)]
            return _ok(f"Closed {len(closed)} duplicate tab(s)" + (": " + ", ".join(d.title[:40] for d in closed[:6]) if closed else "") + ".",
                       {"closed": [d.url for d in closed]})
        if re.search(r"\b(?:close|remove|kill)\b", t) and not entities.get("confirmed"):
            target = tabmod.pick(tabs, text) or [tb for _, tb in tabmod.find(tabs, re.sub(r"\b(?:close|tabs?|the|all|my|remove|kill)\b", " ", t))]
            if not target:
                return _ask("Which tabs should I close? (e.g. 'close the youtube tabs', 'close tab 4', 'close duplicates')")
            names = ", ".join(tb.title[:35] for tb in target[:6]) + ("..." if len(target) > 6 else "")
            return {"response": f"Close {len(target)} tab(s): {names}?", "data": {"to_close": [tb.id for tb in target]},
                    "confidence": 0.9, "needs_confirmation": True, "confirm_intent": "browser_tabs",
                    "confirm_entities": {"confirmed": True, "close_ids": [tb.id for tb in target], "raw_query": "close tabs"},
                    "confirm_label": f"close {len(target)} tab(s)"}
        if entities.get("confirmed") and entities.get("close_ids"):
            ids = list(entities["close_ids"])
            n = sum(1 for i in ids if self.link.close(i))
            return _ok(f"Closed {n} tab(s).", {"closed": n})
        if re.search(r"\b(?:organi[sz]e|group|sort|tidy|clean up)\b", t):
            groups = tabmod.organise(tabs)
            dup = tabmod.duplicates(tabs)
            lines = [f"{name} ({len(ts)}): " + "; ".join(tb.title[:40] for tb in ts[:4]) + ("…" if len(ts) > 4 else "")
                     for name, ts in sorted(groups.items(), key=lambda kv: (kv[0] == "other", -len(kv[1])))]
            msg = f"{len(tabs)} tabs in {len(groups)} groups:\n" + "\n".join(lines)
            if dup:
                msg += f"\n{len(dup)} duplicate(s) - say \"close duplicate tabs\"."
            return _ok(msg, {"groups": {k: [tb.url for tb in v] for k, v in groups.items()}, "duplicates": len(dup)})
        m = re.search(r"\b(?:open|new tab(?: with| for)?)\s+(https?://\S+|\S+\.\w{2,}\S*)", text, re.I)
        if m:
            url = m.group(1) if m.group(1).startswith("http") else "https://" + m.group(1)
            ok = self.link.open(url)
            return _ok(f"Opened {url} in a new tab." if ok else "The browser didn't accept the new tab.", {"opened": ok})
        if re.search(r"\b(?:switch|go|jump)\s+to\b|\bfind (?:the|my)\b.*\btab\b|\bwhich tab\b", t):
            q = re.sub(r"\b(?:switch|go|jump|to|find|the|my|tab|which|has|had|was|with|that)\b", " ", t)
            hits = tabmod.find(tabs, q)
            if not hits:
                return _ok("No tab matches that.", {})
            best = hits[0][1]
            if re.search(r"\b(?:switch|go|jump)\b", t):
                self.link.activate(best.id)
                return _ok(f"Switched to tab {best.index}: {best.title}.", {"tab": best.url})
            return _ok("Matching tabs: " + "; ".join(f"{tb.index}. {tb.title[:50]} ({tb.domain})" for _, tb in hits[:5]) + ".",
                       {"tabs": [tb.url for _, tb in hits[:5]]})
        listing = "\n".join(f"{tb.index}. {tb.title[:60]} - {tb.domain}" for tb in tabs[:30])
        dup = tabmod.duplicates(tabs)
        return _ok(f"{len(tabs)} open tabs in {self.link.browser_name() or 'your browser'}:\n{listing}"
                   + (f"\n({len(dup)} duplicates)" if dup else ""), {"tabs": [dict(i=tb.index, title=tb.title, url=tb.url) for tb in tabs]})

    def history(self, entities: dict, raw: str) -> dict:
        """Find pages that you visited.

        Say, for example: "find that article about heat pumps I read last week".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        since, label = hist.time_window(text)
        q = re.sub(r"\b(?:find|search|look (?:for|up)|my|browsing|history|that|the|which|what|was|page|site|website|article|"
                   r"link|i|read|saw|visited|opened|looked at|about|on|in|from|for|last|this|week|month|yesterday|today|"
                   r"earlier|ago|days?|weeks?|months?)\b", " ", text, flags=re.I)
        files = self._history_files() if self._history_files else hist.history_files(self.cfg.get("history_dirs"))
        visits = hist.search(q, since, files) if self.cfg.get("read_browser_history", True) else []
        own = self.store.search(q, 5, since)
        if not visits and not own:
            where = f"{len(files)} browser profile(s)" if files else "no browser history files (none found on this computer)"
            return _ok(f"Nothing in {label} matches that (searched {where} and the pages I've read for you).",
                       {"searched": len(files)}, 0.7)
        from datetime import datetime
        lines = [f"{datetime.fromtimestamp(v.when):%d %b %H:%M} - {v.title[:70] or v.url} ({v.url[:80]}) [{v.browser}]" for v in visits[:8]]
        text_out = f"From your browsing ({label}):\n" + "\n".join(lines) if lines else ""
        if own:
            text_out += ("\n" if text_out else "") + "Pages I read for you that mention it:\n" + "\n".join(
                f"- {o['title'][:70]} ({o['url'][:80]}): {o['snippet'][:140]}" for o in own[:4])
        return _ok(text_out, {"visits": [dict(url=v.url, title=v.title, when=v.when, browser=v.browser) for v in visits],
                              "pages": own})

    def compare(self, entities: dict, raw: str) -> dict:
        """Compare products or pages.

        Say, for example: "compare my open tabs".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        pages = self._pages_from_request(text)
        if len(pages) < 2 and self._connected() and re.search(r"\btabs?\b|@", text, re.I):
            pages = [p for p, _ in self._tab_pages(text if re.search(r"\btabs? \d|@|last \d", text, re.I) else "all my tabs")]
        if len(pages) < 2:
            m = re.search(r"\bcompare\s+(.+?)\s+(?:vs\.?|versus|and|with|or)\s+(.+?)(?:\s+for\s+(.+))?\s*\??$", text, re.I)
            if m:
                return self.ask({}, f"compare {m.group(1)} vs {m.group(2)}" + (f" for {m.group(3)}" if m.group(3) else "") + " pros and cons")
            return _ask("Give me two or more product links, or say 'compare my tabs' / 'compare tabs 2, 3 and 5'.")
        tbl, data = cmp.table(pages)
        need = re.search(r"\bfor\s+(.{3,80}?)\s*\??$", text, re.I)
        verdict = _ask_llm(self.llm, (
            "Using only the table and page excerpts, say in 3-4 sentences which option is the better buy"
            + (f" for: {need.group(1)}" if need else "") + ", and the main trade-off. Cite pages as [1], [2] in the order given.\n\n"
            + tbl + "\n\n" + "\n\n".join(f"[{i}] {p.title}\n{p.text[:1500]}" for i, p in enumerate(pages, 1))))
        return _ok(tbl + (f"\n\n{verdict}" if verdict else ""), data)

    def video(self, entities: dict, raw: str) -> dict:
        """Sum up a video, or answer a question about it.

        Say, for example: "summarise this video https://youtu.be/dQw4w9WgXcQ".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        vid = media.video_id(text)
        if not vid and self._connected():
            try:
                act = self.link.active()
                vid = media.video_id(act.url) if act else None
            except Exception:
                vid = None
        if not vid:
            return _ask("Which video? Paste the YouTube link, or open it in your connected browser and say 'summarise this video'.")
        try:
            segs, title = media.transcript(vid, self.http_get)
        except Exception as exc:
            return _ok(f"I couldn't get that video's transcript ({type(exc).__name__}).", {"video": vid}, 0.5)
        if not segs:
            return _ok("That video has no captions I can read, so I can't summarise it.", {"video": vid}, 0.6)
        chs = media.chapters(segs, 6)
        url = f"https://youtu.be/{vid}"
        question = re.sub(r"https?://\S+|\b(?:summari[sz]e|this|the|video|youtube|please|what does|say about)\b", " ", text, flags=re.I)
        asking = len(terms(question)) >= 2 and not re.search(r"summari|tl;?dr|key points|gist", text, re.I)
        ctx = "\n".join(f"[{media.fmt_ts(s)}] {t[:1800]}" for s, t in chs)
        if asking:
            out = _ask_llm(self.llm, f"Answer from this video transcript only, citing timestamps like [12:30].\nQuestion: {question.strip()}\n\nTranscript:\n{ctx}")
        else:
            out = _ask_llm(self.llm, "Summarise this video: one-line gist, then 4-7 key points each with the timestamp "
                                     f"where it's discussed like [12:30].\n\nTranscript:\n{ctx}")
        if not out:
            pts = []
            for s, t in chs:
                sents = [x for x in sentences(t) if 40 < len(x) < 300] or [t[:200]]
                sc = BM25(sents).score(question if asking else (title or t[:200]))
                pts.append(f"[{media.fmt_ts(s)}] {sents[max(range(len(sents)), key=lambda i: sc[i])]}")
            out = "Key moments (direct quotes; no language model running):\n" + "\n".join(pts)
        dur = media.fmt_ts(segs[-1][0])
        return _ok(f"{title or 'Video'} ({dur}) - {url}\n{out}", {"video": vid, "title": title, "duration": segs[-1][0]})

    def text_tool(self, entities: dict, raw: str) -> dict:
        """Do something with a text you marked, copied or typed.

        Say, for example: "translate what I copied into Hindi".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        op = textools.detect_op(text)
        body = textools.inline_text(text) or self._selection()
        if not body:
            return _ask("Which text? Select it in your connected browser, copy it, or put it in quotes after your request.")
        if op == "factcheck":
            return self.fact_check({}, f'"{body[:600]}"')
        out = _ask_llm(self.llm, textools.prompt_for(op, body, text), temperature=0.3)
        if not out:
            if op == "summarize":
                sents = sentences(body)
                sc = BM25(sents).score(" ".join(terms(body)[:30]))
                top = sorted(sorted(range(len(sents)), key=lambda i: -sc[i])[:4])
                out = "Key sentences (no language model running):\n" + "\n".join(f"• {sents[i]}" for i in top)
            else:
                return _ok("That needs the local model (Ollama), which isn't responding right now.", {"op": op}, 0.5)
        return _ok(out, {"op": op, "chars": len(body)})

    # ------------------------------------------------------------------ agent and tasks
    def agent(self, entities: dict, raw: str) -> dict:
        """Do something on websites for you.

        Say, for example: "go online and find the cheapest flight from Delhi to Goa next Friday
        across a few sites".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        goal = re.sub(r"^\s*(?:hey hestia,?\s*)?(?:please\s+)?(?:can you\s+)?(?:go (?:online|to the web) and\s+|on the web,?\s*|"
                      r"use the browser (?:to\s+)?|browse (?:to\s+)?)", "", text, flags=re.I).strip() or text
        if self.llm is None:
            return _ok("Web tasks need the local model (Ollama) running to plan the steps.", {}, 0.5)
        try:
            schedule, bg = self._schedule_and_background(text)
        except ValueError as exc:
            return _ask(str(exc))
        if schedule:
            return self._submit("agent", goal[:100], {"goal": goal}, schedule)
        t = self.tasks.submit("agent", goal[:100], {"goal": goal})
        if bg:
            return _ok(f"Working on it in the background as task #{t.id}. I'll ask here or in your inbox if I need approval.",
                       {"task": t.id})
        t = self.tasks.wait(t.id, self.sync_wait)
        return self._report(t)

    def _report(self, t) -> dict:
        """Write how far a task is, what it asks or what came out.

        Args:
            t: The task.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if t is None:
            return _ok("That task disappeared.", {}, 0.5)
        if t.status == "waiting":
            return {"response": f"Task #{t.id}: {t.question} (yes / no)", "data": {"task": t.id}, "confidence": 0.9,
                    "needs_confirmation": True, "confirm_intent": "agent_continue",
                    "confirm_entities": {"task": t.id, "approve": True, "raw_query": "yes"}, "confirm_label": t.question}
        if t.status in ("done", "failed", "cancelled", "interrupted", "scheduled") and t.result:
            self.tasks.mark_seen([t.id])
            return _ok(f"Task #{t.id} ({t.status}): {t.result}", {"task": t.id, **t.data})
        return _ok(f"Still working on task #{t.id} ({t.progress or t.status}). I'll put the result in your inbox.",
                   {"task": t.id, "status": t.status})

    def agent_continue(self, entities: dict, raw: str) -> dict:
        """Answer the question of a waiting task with yes or no.

        Say, for example: "approve task 3".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        tid = entities.get("task")
        m = re.search(r"\b(?:task\s*#?\s*)(\d+)", text, re.I)
        if m:
            tid = int(m.group(1))
        approve = entities.get("approve")
        if approve is None:
            approve = not re.search(r"\b(?:no|don't|do not|deny|decline|stop|cancel|never)\b", text, re.I)
        dom_rule = re.search(r"\b(always|never)\b.*?\b(?:on|for|at)\s+([\w.-]+\.\w{2,})", text, re.I)
        if dom_rule:
            self.policy.set(dom_rule.group(2).lower(), dom_rule.group(1).lower())
        t = self.tasks.decide(int(tid) if tid else None, bool(approve))
        if t is None:
            return _ok("No web task is waiting for approval.", {}, 0.6)
        t = self.tasks.wait(t.id, self.sync_wait)
        return self._report(t)

    def task_list(self, entities: dict, raw: str) -> dict:
        """List the tasks and their results.

        Say, for example: "how are my background tasks".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        if re.search(r"\bwhat did (?:the |my )?(?:web )?agent do\b|\bagent (?:log|history|activity)\b", text, re.I):
            log = self.agent_log(40)
            acts = [e for e in log if "action" in e or "approval" in e][-12:]
            if not acts:
                return _ok("The web agent hasn't done anything yet.", {})
            lines = []
            for e in acts:
                if "approval" in e:
                    lines.append(f"asked: {e['approval']} -> {'yes' if e.get('granted') else 'no'}")
                else:
                    a = e["action"]
                    lines.append(f"{a.get('action')} {a.get('url') or a.get('text') or a.get('id', '')} on {str(e.get('url', ''))[:60]}")
            return _ok("The web agent's latest steps:\n" + "\n".join(lines), {"log": acts})
        m = re.search(r"\btask\s*#?\s*(\d+)", text, re.I)
        if m:
            t = self.tasks.get(int(m.group(1)))
            if t is None:
                return _ok(f"There's no task {m.group(1)}.", {}, 0.6)
            if t.status in ("running", "queued"):
                return _ok(f"Task #{t.id} is {t.status}: {t.progress or 'working'}.", {"task": t.id})
            return self._report(t)
        ts = self.tasks.list(include_old=bool(re.search(r"\ball\b|history|old", text, re.I)))
        if not ts:
            return _ok("No background tasks. Say \"in the background, research ...\" or \"every morning at 8 brief me on ...\".", {})
        lines = []
        for t in ts[:12]:
            extra = (f" - {describe_schedule(t.schedule)}" if t.schedule else "") + \
                    (f" - waiting: {t.question}" if t.status == "waiting" else f" - {t.progress}" if t.status == "running" else "")
            new = " (new)" if not t.seen and t.result else ""
            lines.append(f"#{t.id} {t.status}{new}: {t.title[:70]}{extra}")
        return _ok("Background tasks:\n" + "\n".join(lines) + "\nSay \"show task N\" for a result.",
                   {"tasks": [dict(id=t.id, status=t.status, title=t.title) for t in ts]})

    def task_cancel(self, entities: dict, raw: str) -> dict:
        """End a task.

        Say, for example: "cancel background task 4".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        m = re.search(r"\b(\d+)\b", text)
        if not m:
            active = [t for t in self.tasks.list() if t.status in ("running", "waiting", "queued", "scheduled")]
            if len(active) == 1:
                tid = active[0].id
            else:
                return _ask("Which task? " + ", ".join(f"#{t.id} {t.title[:40]}" for t in active[:6]) if active else "There are no running tasks.")
        else:
            tid = int(m.group(1))
        t = self.tasks.cancel(tid)
        return _ok(f"Cancelled task #{tid}." if t else f"There's no task {tid}.", {"task": tid})

    def connect(self, entities: dict, raw: str) -> dict:
        """Connect Hestia with your browser, or say how.

        Say, for example: "connect to my browser".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = self._text(entities, raw)
        m = re.search(r"\b(always|never|reset|ask)\b.*?\b([\w-]+(?:\.[\w-]+)+)", text, re.I)
        if m and re.search(r"\b(?:agent|allow|let|trust|block|site|on)\b", text, re.I):
            rule = {"reset": "ask"}.get(m.group(1).lower(), m.group(1).lower())
            self.policy.set(m.group(2).lower(), rule)
            return _ok(f"Web agent on {m.group(2)}: " + {"always": "allowed without asking for ordinary steps (payments still ask)",
                                                          "never": "blocked", "ask": "asks before sensitive steps"}[rule] + ".",
                       {"site": m.group(2), "rule": rule})
        if self._connected():
            n = len(self.link.tabs())
            pol = ", ".join(f"{k}: {v}" for k, v in self.policy.rules.items()) or "default (ask before sensitive steps)"
            return _ok(f"Connected to {self.link.browser_name() or 'your browser'} with {n} tabs open. Agent permissions: {pol}.",
                       {"connected": True, "tabs": n})
        return _ok(tabmod.setup_instructions(), {"connected": False}, 0.8)

    # ------------------------------------------------------------------ background runners
    def _run_ask(self, task, ctx):
        """Answer a question as a background task.

        Args:
            task: The task.
            ctx: Conversation context (recent turns, user details and similar).

        Returns:
            The value of ``(self._format(a), a.to_data())``.
        """
        a = self.engine.ask(task.payload["question"], task.payload.get("mode", "pro"))
        return self._format(a), a.to_data()

    def _run_brief(self, task, ctx):
        """Collect news on a subject as a background task.

        Args:
            task: The task.
            ctx: Conversation context (recent turns, user details and similar).

        Returns:
            The value of ``(self._format(a), a.to_data())``.
        """
        a = self.engine.ask(task.payload["question"] + " latest news", "pro", focus="news", timelimit="d")
        return self._format(a), a.to_data()

    def _run_research(self, task, ctx):
        """Research a subject as a background task.

        Args:
            task: The task.
            ctx: Conversation context (recent turns, user details and similar).

        Returns:
            What came out of it.
        """
        a = self.engine.deep_research(task.payload["question"], progress=ctx.progress)
        return (f"{a.text}\n\nFull report: {a.report_path} ({len(a.sources)} sources)", a.to_data())

    def _run_agent(self, task, ctx):
        """Act on websites as a background task; anything final waits for your yes.

        Args:
            task: The task.
            ctx: Conversation context (recent turns, user details and similar).

        Returns:
            What came out of it.
        """
        if self._driver_factory is not None:
            driver = self._driver_factory()
        else:
            try:
                from .agent import PlaywrightDriver
                mode = self.cfg.get("agent_browser", "own")
                driver = PlaywrightDriver(self.cdp_url if mode == "yours" and self._connected() else None,
                                          headless=bool(self.cfg.get("agent_headless", True)), blocklist=self.blocklist)
            except ImportError:
                return ("The web agent drives a real browser through Playwright, which isn't installed: run "
                        "`pip install playwright` then `playwright install chromium`.", {"status": "failed"})
            except Exception as exc:
                return (f"I couldn't start a browser for the agent ({type(exc).__name__}: {str(exc)[:150]}). If you use "
                        "agent_browser: yours, check your browser is running with the debugging port.", {"status": "failed"})
        try:
            agent = WebAgent(self.llm, driver, self.policy, approve=ctx.approve, log_path=self.data_dir / "web_agent_log.jsonl",
                             max_steps=int(self.cfg.get("agent_max_steps", 25)), progress=ctx.progress, cancelled=ctx.cancelled)
            urls = _URL.findall(task.payload["goal"])
            run = agent.run(task.payload["goal"], urls[0] if urls and urls[0].startswith("http") else None)
        finally:
            try:
                driver.close()
            except Exception:
                logger.debug("driver close failed", exc_info=True)
        text = run.answer
        if run.status == "needs_user":
            text = f"Needs you: {run.question}"
        return text, {"status": run.status, "steps": len(run.steps), "sites": sorted(run.sites)}

    def inbox_items(self) -> list[dict]:
        """Tasks that wait for you or are done, for the inbox.

        Returns:
            list[dict]: Tasks that wait for you or are done, for the inbox.
        """
        out = []
        for t in self.tasks.list():
            if t.status == "waiting":
                out.append({"key": f"webtask:{t.id}:wait", "kind": "web_task", "priority": 2,
                            "title": f"Task #{t.id} needs approval: {t.question[:140]}"})
            elif not t.seen and t.result:
                out.append({"key": f"webtask:{t.id}:{t.runs}", "kind": "web_task", "priority": 1,
                            "title": f"Task #{t.id} {t.status}: {t.title[:80]}", "detail": t.result[:200]})
        return out

    def agent_log(self, limit: int = 10) -> list[dict]:
        """What the agent did on websites.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``10``.

        Returns:
            list[dict]: What the agent did on websites.
        """
        import json
        p = self.data_dir / "web_agent_log.jsonl"
        try:
            lines = p.read_text(encoding="utf-8").splitlines()[-limit:]
        except OSError:
            return []
        return [json.loads(x) for x in lines if x.strip()]
