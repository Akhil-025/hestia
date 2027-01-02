"""
core/platform.py

Holds together what runs underneath Hestia's modules: the job queue, the log of consequences, the rules and the emergency
stop, the vault, the choice of language model, workflows, tools from other programs, and the prompt history. ``main.py``
builds one ``Platform``; the words for it are in ``modules/hestia/platform_skills.py``.

It also does the work that takes longer than an answer: goals split into parts that depend on each other, objectives watched
for weeks, searches repeated every day, the evening review and the encrypted backup.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Optional

from core import api_hub, free_models, pv_project
from core.book import Book
from core.evidence import check
from core.jobs import GiveUp, Jobs, Step
from core.ledger import Ledger
from core.mcp_client import MCP
from core.model_router import ModelRouter
from core.policy import Policy
from core.prompts import Prompts
from core.resources import Resources
from core.untrusted import fence
from core.vault import Vault
from core.workflows import Workflows

logger = logging.getLogger(__name__)

EVENING = {"What you did today": "what did I get done today", "Still open": "what are my overdue tasks", "Tomorrow": "what is on my agenda tomorrow", "Deadlines": "which of my goals are at risk", "Promises": "what did I promise people by email", "Weather tomorrow": "what is the weather tomorrow"}
MORNING = {"Today": "what is on my agenda today", "Weather": "what is the weather today", "To do": "what's on my to do list", "First": "what should I do next", "Bills": "which bills are due this week", "Promises": "what did I promise people by email", "How you are": "how ready am I today"}


class Platform:
    """Everything underneath the modules."""

    def __init__(self, config: dict, *, understand: Callable[[str], dict], call: Callable[[str, dict, str], Optional[dict]], risk: Callable[[str], str], tell: Callable[[str], None], root: str = ".", local: Optional[Callable] = None) -> None:
        """Build the parts.

        Args:
            config (dict): The whole config.
            understand (Callable[[str], dict]): Turns words into ``intent`` and ``entities``.
            call (Callable[[str, dict, str], Optional[dict]]): Carries out an intent for a role (``agent`` or ``job``).
            risk (Callable[[str], str]): The risk of an intent.
            tell (Callable[[str], None]): Speaks to you.
            root (str): Hestia's folder. Defaults to ``'.'``.
            local (Optional[Callable]): Asks a local model. Optional.
        """
        self.root, data = Path(root), Path(root) / "data"
        self.vault = Vault(str(data / "vault"), keychain=bool((config.get("vault") or {}).get("keychain", True)))
        self.config = self.vault.fill(config)
        api_hub.configure(self.config.get("apis"), self.vault, str(data / "apis/usage.json"))
        free_models.configure((self.config.get("models") or {}).get("free"))
        self._understand, self._call, self._risk, self.tell = understand, call, risk, tell
        self.ledger = Ledger(str(data / "ledger"))
        self.policy = Policy((self.config.get("policy") or {}).get("rules"), str(data / "hecate/stopped.json"))
        self.resources = Resources(self.config.get("resources"))
        self.models = ModelRouter(self.config.get("models"), self.config.get("ollama"), str(data / "hecate/model_usage.json"), local=local)
        self.prompts = Prompts(root)
        self.mcp = MCP((self.config.get("mcp") or {}).get("servers"))
        self.book = Book(str(data / "hecate/book.db"), ("team_run", "lesson"))
        self.jobs = Jobs(str(data / "hecate/jobs.db"), workers=int((self.config.get("jobs") or {}).get("workers", 2)), ready=self._ready)
        self.workflows = Workflows(str(self.root / "workflows"), str(data / "hecate/workflows.json"), look=understand, run=lambda i, e: call(i, e, "job") or {}, risk=risk, tell=tell)
        self.agent: Any = None
        self.jobs.tell = tell
        for name, fn in (("workflow", self.workflows.work), ("goal", self._goal), ("objective", self._objective), ("watch", self._watch), ("brief", self._brief), ("backup", self._backup), ("pv", pv_project.work)):
            self.jobs.kind(name, fn)
        self.policy.on_stop(self.jobs.cancel)
        self.minutely: list[Callable[[], str]] = []                 # asked once a minute whether there is something to say
        self._off = threading.Event()

    # -- the background ---------------------------------------------------------------
    def _ready(self) -> str:
        """Why jobs should wait.

        Returns:
            str: The reason, or empty.
        """
        return "stopped" if self.policy.stopped else self.resources.busy()

    def start(self) -> None:
        """Work on jobs and look at the clock from now on."""
        self.prompts.save("start")
        self.jobs.start()
        threading.Thread(target=self._clock, name="hestia-clock", daemon=True).start()

    def stop(self) -> None:
        """End the background work; unfinished jobs go on next time."""
        self._off.set()
        self.jobs.stop()
        self.mcp.close()

    def _clock(self) -> None:
        """Queue what is due, once a minute."""
        while not self._off.wait(60.0):
            try:
                if not self.policy.stopped:
                    self.tick(datetime.now())
                for ask in self.minutely:                           # reminders go on even after an emergency stop
                    if said := ask():
                        self.tell(said)
            except Exception:
                logger.exception("The clock for jobs stumbled.")

    def tick(self, now: datetime) -> list[int]:
        """Queue what is due.

        Args:
            now (datetime): The time.

        Returns:
            list[int]: The new jobs.
        """
        out = [self.run_workflow(n) for n in self.workflows.due(now)]
        for r in self.book.all("objective") + self.book.all("watch"):
            if not r.get("off") and now.timestamp() - float(r.get("last") or 0) >= float(r.get("every") or 86400) and (not r.get("until") or now.date().isoformat() <= r["until"]):
                self.book.change(r["id"], last=now.timestamp())
                kind = "watch" if r.get("query") else "objective"
                out.append(self.jobs.add(kind, r["name"], once=f"{kind} {r['id']}", tries=2, record=r["id"]))
        cfg, day = self.config.get("briefings") or {}, now.date().isoformat()
        for name in ("evening", "morning"):
            at = str(cfg.get(name) or "")
            if re.fullmatch(r"\d{1,2}:\d\d", at) and 0 <= (now - now.replace(hour=int(at.split(":")[0]), minute=int(at.split(":")[1]), second=0)).total_seconds() < 1800 and not self.book.all("done", f"{name} {day}"):
                self.book.add("done", f"{name} {day}")
                out.append(self.jobs.add("brief", f"{name} briefing", tries=1, part=name))
        b = self.config.get("backup") or {}
        last = self.book.one("done", "encrypted backup")
        if b.get("encrypted") and now.timestamp() - (last["changed"] if last else 0) > float(b.get("every_days", 7)) * 86400:
            self.book.put("done", "encrypted backup", at=day)
            out.append(self.jobs.add("backup", "encrypted backup", tries=3, once="backup"))
        return out

    def event(self, name: str) -> None:
        """Start the workflows that wait for an event.

        Args:
            name (str): The event.
        """
        if not self.policy.stopped:
            for w in self.workflows.on_event(name):
                self.run_workflow(w)

    def run_workflow(self, name: str, **inputs: Any) -> int:
        """Queue a workflow.

        Args:
            name (str): Its name.
            **inputs (Any): Values for its inputs.

        Returns:
            int: The job.
        """
        full, row = self.workflows.find(name)
        return self.jobs.add("workflow", full, once=f"workflow {full}", tries=2, name=full, mark=row["mark"], inputs=inputs)

    # -- goals ----------------------------------------------------------------------------
    def split(self, goal: str) -> list[dict]:
        """Divide a goal into parts that depend on each other.

        Args:
            goal (str): What you want to have done.

        Returns:
            list[dict]: ``id``, ``goal`` and ``after``; the goal itself when no model answers or the parts make no sense.
        """
        alone = [{"id": "1", "goal": goal, "after": []}]
        try:
            text = self.models.ask("Divide this goal into 2 to 6 parts that can each be answered by looking something up. Say which parts need the result of others. "
                                   "Reply with JSON only: {\"parts\": [{\"id\": \"1\", \"goal\": \"...\", \"after\": []}]}. If it is simple, give one part.\n\nGoal: " + goal, fmt="json", hard=True, timeout=90, private=False)
            rows = json.loads(re.search(r"\{.*\}", text, re.S)[0])["parts"]                                   # type: ignore[index]
            parts = [{"id": str(p["id"]), "goal": str(p["goal"])[:400], "after": [str(a) for a in p.get("after") or []]} for p in rows][:6]
        except (RuntimeError, ValueError, KeyError, TypeError):
            return alone
        return parts if parts and order(parts) else alone

    def _goal(self, step: Step) -> dict:
        """Work towards a goal as a job. Finished parts are kept, so a restart goes on where it stopped.

        Args:
            step (Step): The job; ``goal`` in its details.

        Returns:
            dict: ``answer``, ``confidence``, ``weak`` and ``say``.

        Raises:
            GiveUp: Without the agent.
        """
        from core.agent import Work
        goal, limits = str(step.data["goal"]), constraints(str(step.data["goal"]))
        if self.agent is None:
            raise GiveUp("The agent is switched off (agent.enabled)")
        parts = step.once("parts", lambda: self.split(goal))
        have: dict[str, dict] = {}
        for level in order(parts) or []:
            def one(p: dict) -> dict:
                """Work on one part.

                Args:
                    p (dict): The part.

                Returns:
                    dict: Its ``answer`` and what it was made from.
                """
                known = "\n".join(f"Known: {have[a]['answer'][:600]}" for a in p["after"] if a in have)
                w = self.agent.work(Work("\n".join(x for x in (p["goal"], known, limits["text"]) if x)))
                return {"answer": w.answer, "sources": [s.result for s in w.steps if s.ok], "changes": [c["label"] for c in w.changes]}
            done = step.together({p["id"]: (lambda p=p: one(p)) for p in level}, most=2)
            for k, v in done.items():
                have[k] = v if isinstance(v, dict) else {"answer": "", "sources": [], "changes": [], "failed": str(v)}
        sources = [s for v in have.values() for s in v["sources"]]
        answer = have[parts[0]["id"]]["answer"] if len(parts) == 1 else step.once("answer", lambda: self._join(goal, parts, have, limits["text"]))
        proof = check(answer, sources + [v["answer"] for v in have.values()] if len(parts) > 1 else sources) if sources else {"confidence": 0.0, "label": "unsupported", "weak": []}
        note = "" if proof["label"] == "well supported" else f"\n(How sure: {proof['label']}{'; I found nothing behind: ' + '; '.join(proof['weak'][:2]) if proof['weak'] else ''})"
        failed = [p["goal"] for p in parts if have[p["id"]].get("failed")]
        late = f"\nThis had to be ready by {limits['deadline']}." if limits["deadline"] and date.today().isoformat() > limits["deadline"] else ""
        return {"answer": answer, "confidence": proof["confidence"], "weak": proof["weak"], "parts": [{**p, "answer": have[p["id"]]["answer"][:800]} for p in parts],
                "say": f"I finished \"{goal[:80]}\". {answer}{note}{late}" + (f"\nI couldn't work out: {'; '.join(failed)}" if failed else "")}

    def _join(self, goal: str, parts: list[dict], have: dict, limits: str) -> str:
        """Make one answer from the parts.

        Args:
            goal (str): What you want to have done.
            parts (list[dict]): The parts.
            have (dict): Their results.
            limits (str): What has to be respected.

        Returns:
            str: The answer; the parts one after the other when no model answers or it adds figures of its own.
        """
        from core.agent import invented
        facts = "\n".join(f"- {p['goal']}: {have[p['id']]['answer']}" for p in parts)
        try:
            out = self.models.ask(f"Answer the goal in at most 150 words, using only these findings. Keep every figure as it is.\nGoal: {goal}\n{limits}\n{fence(facts, 'findings', 8000)}", hard=True, timeout=120).strip()
            if out and not invented(out, goal + facts):
                return out
        except RuntimeError:
            logger.info("No model to join the parts; they are given as they are.")
        return facts

    def _objective(self, step: Step) -> dict:
        """Look at a long-term objective again, and speak only when something changed.

        Args:
            step (Step): The job; ``record`` in its details.

        Returns:
            dict: ``answer`` and, after a change, ``say``.

        Raises:
            GiveUp: When it was deleted.
        """
        r = next((x for x in self.book.all("objective") if x["id"] == step.data["record"]), None)
        if r is None:
            raise GiveUp("It is no longer watched")
        got = self._goal(Step(self.jobs, step.number, {"goal": r["goal"]}))
        new, old = got["answer"], str(r.get("answer") or "")
        same = bool(old) and check(new, [old])["confidence"] >= 0.75
        self.book.change(r["id"], answer=new, history=([*(r.get("history") or []), {"at": time.time(), "answer": new[:500]}])[-60:])
        return {"answer": new, **({} if same else {"say": f"About \"{r['name']}\": {new}"})}

    # -- repeated searches ------------------------------------------------------------------
    def _watch(self, step: Step) -> dict:
        """Search again for scholarships, jobs or conferences and report only what is new.

        Args:
            step (Step): The job; ``record`` in its details.

        Returns:
            dict: ``new`` results and ``say``.

        Raises:
            GiveUp: When it was deleted.
            RuntimeError: When the search fails.
        """
        r = next((x for x in self.book.all("watch") if x["id"] == step.data["record"]), None)
        if r is None:
            raise GiveUp("It is no longer watched")
        found = self.search(str(r["query"]))
        seen = set(r.get("seen") or [])
        new = [x for x in found if hashlib.sha1(x["url"].split("?")[0].encode()).hexdigest()[:12] not in seen][:8]
        self.book.change(r["id"], seen=[*seen, *(hashlib.sha1(x["url"].split("?")[0].encode()).hexdigest()[:12] for x in found)][-500:], found=[*new, *(r.get("found") or [])][:100])
        lines = "\n".join(f"- {x['title']}{' (deadline mentioned: ' + x['deadline'] + ')' if x['deadline'] else ''}: {x['url']}" for x in new[:5])
        return {"new": new, **({"say": f"New for \"{r['name']}\":\n{lines}"} if new else {})}

    def search(self, query: str) -> list[dict]:
        """Search the web.

        Args:
            query (str): What to look for.

        Returns:
            list[dict]: ``title``, ``url``, ``text`` and a ``deadline`` found in it.

        Raises:
            RuntimeError: When the search can't be reached.
        """
        try:
            from ddgs import DDGS
            with self.resources.slot("network", 60):
                rows = list(DDGS().text(query, max_results=20))
        except Exception as exc:
            raise RuntimeError(f"the web search isn't reachable ({type(exc).__name__})") from exc
        return [{"title": str(x.get("title") or "")[:140], "url": str(x.get("href") or ""), "text": str(x.get("body") or "")[:400], "deadline": deadline(f"{x.get('title')} {x.get('body')}")} for x in rows if x.get("href")]

    # -- briefings and backups -----------------------------------------------------------------
    def brief(self, part: str = "evening", together: Optional[Callable[[dict], dict]] = None) -> str:
        """A morning briefing or an evening review from what every module knows.

        Args:
            part (str): ``morning`` or ``evening``. Defaults to ``'evening'``.
            together (Optional[Callable[[dict], dict]]): Runs the questions side by side. Optional.

        Returns:
            str: The briefing; a question nobody can answer is left out.
        """
        asks = {**(EVENING if part == "evening" else MORNING), **((self.config.get("briefings") or {}).get(f"{part}_questions") or {})}

        def ask(q: str) -> str:
            """Ask one question.

            Args:
                q (str): The question.

            Returns:
                str: The answer, or empty.
            """
            r = self._understand(q) or {}
            intent = str(r.get("intent") or "")
            if not intent or intent in ("chat", "unknown", "clarify_intent") or self._risk(intent) != "READ":
                return ""
            got = self._call(intent, {**(r.get("entities") or {}), "raw_query": q}, "job") or {}
            text = str(got.get("response") or "").strip()
            return "" if got.get("error") or float(got.get("confidence", 1)) < 0.4 or re.match(r"(?:I (?:couldn't|can't|don't have)|Something went wrong|No .{0,40}(?:configured|connected))", text) else text[:700]
        work = {k: (lambda q=q: ask(str(q))) for k, q in asks.items() if q}
        got = together(work) if together else {k: f() for k, f in work.items()}
        rows = [f"{k}\n{v}" for k, v in got.items() if isinstance(v, str) and v]
        return "\n\n".join(rows) if rows else "I have nothing to report yet."

    def _brief(self, step: Step) -> dict:
        """Give a briefing as a job.

        Args:
            step (Step): The job; ``part`` in its details.

        Returns:
            dict: ``say``.
        """
        part = str(step.data.get("part") or "evening")
        text = self.brief(part, lambda w: step.together(w, 3))
        return {"say": ("Good morning.\n\n" if part == "morning" else "Your day in review.\n\n") + text}

    def phrase(self) -> str:
        """The recovery phrase for encrypted backups, made on first use.

        Returns:
            str: The recovery phrase for encrypted backups, made on first use.
        """
        from core import safe_backup
        words = self.vault.get("backup phrase")
        if not words:
            words = safe_backup.phrase()
            self.vault.put("backup phrase", words, "opens the encrypted backups")
        return words

    def _backup(self, step: Step) -> dict:
        """Make an encrypted backup as a job.

        Args:
            step (Step): The job.

        Returns:
            dict: The file.
        """
        from core import safe_backup
        b = self.config.get("backup") or {}
        folder = Path(str(b.get("folder") or self.root / "data/exports/encrypted")).expanduser()
        with self.resources.slot("heavy"):
            return safe_backup.make(self.root.resolve(), folder, self.phrase(), int(b.get("keep_encrypted", 8)))


def order(parts: list[dict]) -> list[list[dict]]:
    """Parts in the order their dependencies allow.

    Args:
        parts (list[dict]): ``id`` and ``after``.

    Returns:
        list[list[dict]]: Groups; those in a group don't depend on each other. Empty when they wait for each other in a circle.
    """
    left, done, out = {p["id"]: p for p in parts}, set(), []
    if len(left) != len(parts) or any(a not in left for p in parts for a in p["after"]):
        return []
    while left:
        now = [p for p in left.values() if set(p["after"]) <= done]
        if not now:
            return []
        out.append(now)
        done |= {p["id"] for p in now}
        for p in now:
            del left[p["id"]]
    return out


def constraints(goal: str) -> dict:
    """The limits named in a goal.

    Args:
        goal (str): What you want to have done.

    Returns:
        dict: ``budget``, ``deadline``, ``hours`` and ``text`` that reminds a model of them.
    """
    from core.skills import day, number
    b = re.search(r"\b(?:under|below|within|at most|max(?:imum)?(?: of)?|budget (?:of|is)|not more than|less than)\s*(?:rs\.?|₹|inr|rupees|\$)?\s*(\d[\d,.]*\s*(?:k|lakhs?|crores?|thousand)?)\s*(rupees|rs|inr|dollars)?(?!\s*(?:hours?|days?|weeks?|months?|minutes?|%|percent|km|kg))", goal, re.I)
    d = re.search(r"\b(?:by|before|until)\s+([\w ,]{3,25})", goal, re.I)
    h = re.search(r"(\d+(?:\.\d+)?)\s*hours?\s*(?:a|per|each|every)\s*(day|week)", goal, re.I)
    when = day(d[1], date.today()) if d else None
    out: dict[str, Any] = {"budget": number(b[1]) if b else None, "deadline": when.isoformat() if when else None, "hours": (float(h[1]), h[2].lower()) if h else None}
    rows = [f"never plan to spend more than {out['budget']:,.0f}" if out["budget"] else "", f"everything must be finished by {out['deadline']}" if when else "", f"there are only {h[1]} hours a {h[2]}" if h else ""]
    out["text"] = "Limits: " + "; ".join(r for r in rows if r) + "." if any(rows) else ""
    return out


def deadline(text: str) -> str:
    """A date that a text calls a deadline.

    Args:
        text (str): The text.

    Returns:
        str: The date as written, or empty.
    """
    months = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
    m = re.search(rf"(?:deadline|last date|apply by|closes?(?: on)?|due(?: by)?|submission)[^.\n]{{0,40}}?(\d{{1,2}}(?:st|nd|rd|th)?\s+{months},?\s*(?:\d{{4}})?|{months}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s*(?:\d{{4}})?|\d{{4}}-\d\d-\d\d|\d{{1,2}}[/.]\d{{1,2}}[/.]\d{{4}})", text or "", re.I)
    return m[1].strip(" ,") if m else ""
