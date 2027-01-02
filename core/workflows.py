"""
core/workflows.py

Workflows you write down instead of programming: YAML files in ``workflows/``, or made on the Work page.

    name: rain check
    when: {at: "07:30", days: [mon, tue, wed, thu, fri]}     # or {every: 2h}, {event: apollo.workout_logged}, or leave it out
    steps:
      - {id: weather, do: "will it rain today"}
      - {if: "{{weather}} contains rain", do: "remind me to take an umbrella at 8 am"}
      - together:
          - {id: day, do: "what is on my agenda today"}
          - {id: money, do: "how much can I spend today"}
      - {tell: "{{day}} {{money}}"}

A step that only looks something up always runs. A step that changes something runs only after you approved this exact text of
the workflow; editing the file takes the approval away. Steps that delete or send something also need ``allow: [DESTRUCTIVE]``
or ``allow: [EXTERNAL]`` in the file, so you see it when you approve.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from core.outcome import PROVEN, consequential, outcome
from core.jobs import GiveUp, Step

logger = logging.getLogger(__name__)
_KEYS = {"name", "about", "when", "allow", "steps", "on_error", "inputs"}
_STEP = {"id", "do", "if", "tell", "wait", "together", "for_each", "intent", "with"}
_DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_OPS = re.compile(r"^(?P<a>.*?)\s*(?P<op>contains|lacks|==|!=|>=|<=|>|<|matches|is empty|is not empty)\s*(?P<b>.*)$", re.S)


def problems(doc: Any) -> list[str]:
    """What is wrong with a workflow.

    Args:
        doc (Any): The parsed file.

    Returns:
        list[str]: One sentence for each mistake.
    """
    if not isinstance(doc, dict):
        return ["A workflow is a list of settings with name and steps"]
    out = [f"\"{k}\" isn't something a workflow has" for k in sorted(set(map(str, doc)) - _KEYS)]
    if not str(doc.get("name") or "").strip():
        out.append("It needs a name")
    if not isinstance(doc.get("steps"), list) or not doc["steps"]:
        out.append("It needs steps")
    for a in doc.get("allow") or []:
        if a not in ("EXTERNAL", "DESTRUCTIVE"):
            out.append(f"allow can hold EXTERNAL and DESTRUCTIVE, not {a}")
    if doc.get("on_error", "stop") not in ("stop", "go on"):
        out.append("on_error is \"stop\" or \"go on\"")
    out += _when(doc.get("when"))
    seen: set[str] = set(map(str, doc.get("inputs") or []))

    def look(steps: Any, where: str, deep: int = 0) -> None:
        """Check a list of steps.

        Args:
            steps (Any): The steps.
            where (str): Their place, for the message.
            deep (int): How deep they are nested. Defaults to ``0``.
        """
        made = set()
        for i, s in enumerate(steps if isinstance(steps, list) else [], 1):
            at = f"{where}{i}"
            if not isinstance(s, dict):
                out.append(f"Step {at} must have do, tell, wait or together")
                continue
            out.extend(f"Step {at}: \"{k}\" isn't known" for k in sorted(set(map(str, s)) - _STEP))
            if sum(k in s for k in ("do", "intent", "tell", "wait", "together")) != 1:
                out.append(f"Step {at} needs exactly one of do, intent, tell, wait and together")
            for ref in re.findall(r"\{\{\s*([\w-]+)", json.dumps(s, default=str)):
                if ref not in seen and ref != "item" and "together" not in s:
                    out.append(f"Step {at} uses {{{{{ref}}}}}, which no earlier step makes")
            if "together" in s:
                if deep:
                    out.append(f"Step {at}: together can't be inside together")
                look(s["together"], f"{at}.", deep + 1)
            if s.get("id"):
                if str(s["id"]) in seen | made:
                    out.append(f"Step {at}: the id {s['id']} is used twice")
                made.add(str(s["id"])) if deep else seen.add(str(s["id"]))
        seen.update(made)
    look(doc.get("steps"), "")
    return out


def _when(when: Any) -> list[str]:
    """What is wrong with a trigger.

    Args:
        when (Any): The trigger.

    Returns:
        list[str]: The mistakes.
    """
    if when is None:
        return []
    if not isinstance(when, dict) or len({"at", "every", "event"} & set(when)) != 1 or set(when) - {"at", "every", "event", "days", "dates"}:
        return ["when needs one of at, every and event"]
    if "at" in when and not re.fullmatch(r"(?:[01]?\d|2[0-3]):[0-5]\d", str(when["at"])):
        return ["when.at is a time in quotes, such as \"07:30\""]
    if "every" in when and not _span(when["every"]):
        return ["when.every is a time such as 30m, 2h or 1d, and at least 5m"]
    if any(str(d).lower()[:3] not in _DAYS for d in when.get("days") or []):
        return ["when.days holds mon, tue, wed, thu, fri, sat and sun"]
    if not isinstance(when.get("dates", []), list) or any(not isinstance(d, int) or isinstance(d, bool) or not 1 <= d <= 31 for d in when.get("dates") or []):
        return ["when.dates holds days of the month, such as [1, 15]"]
    return []


def _span(text: Any) -> float:
    """A length of time.

    Args:
        text (Any): Such as "2h".

    Returns:
        float: Seconds; 0 when it isn't one or is shorter than five minutes.
    """
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([smhd])", str(text).strip())
    s = float(m[1]) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[m[2]] if m else 0.0
    return s if s >= 300 else 0.0


def fill(text: Any, have: dict) -> str:
    """Put earlier results into a text.

    Args:
        text (Any): The text with ``{{id}}``.
        have (dict): The results.

    Returns:
        str: The text.
    """
    return re.sub(r"\{\{\s*([\w-]+)\s*\}\}", lambda m: str(have.get(m[1], "")), str(text))


def true(cond: str, have: dict) -> bool:
    """Whether a condition holds. Only comparisons are possible; nothing in it is run.

    Args:
        cond (str): Such as ``{{weather}} contains rain and {{day}} is not empty``.
        have (dict): Earlier results.

    Returns:
        bool: True if so.

    Raises:
        ValueError: When it can't be read.
    """
    for part in re.split(r"\s+or\s+", cond):
        if all(_one(p, have) for p in re.split(r"\s+and\s+", part)):
            return True
    return False


def _one(cond: str, have: dict) -> bool:
    """Whether one comparison holds.

    Args:
        cond (str): The comparison.
        have (dict): Earlier results.

    Returns:
        bool: True if so.

    Raises:
        ValueError: When it can't be read.
    """
    m = _OPS.match(cond.strip())
    if not m:
        return bool(fill(cond, have).strip())
    a, b, op = fill(m["a"], have).strip(), fill(m["b"], have).strip().strip("\"'"), m["op"]
    if op in ("contains", "lacks"):
        return (b.lower() in a.lower()) == (op == "contains")
    if op in ("is empty", "is not empty"):
        return (not a) == (op == "is empty")
    if op == "matches":
        return bool(re.search(b[:200], a[:5000], re.I))
    if op in ("==", "!="):
        return (a.lower() == b.lower()) == (op == "==")
    x, y = (re.search(r"-?\d[\d,]*(?:\.\d+)?", t) for t in (a, b))
    if not x or not y:
        raise ValueError(f"There is no number to compare in \"{cond}\"")
    p, q = float(x[0].replace(",", "")), float(y[0].replace(",", ""))
    return {">": p > q, "<": p < q, ">=": p >= q, "<=": p <= q}[op]


class Workflows:
    """The files, their approval, their triggers and their runs."""

    def __init__(self, folder: str = "workflows", state_file: str = "data/hecate/workflows.json", *, look: Callable[[str], dict], run: Callable[[str, dict], dict], risk: Callable[[str], str], tell: Callable[[str], None] = print, clock: Callable[[], datetime] = datetime.now) -> None:
        """Open the folder.

        Args:
            folder (str): Where the files are. Defaults to ``'workflows'``.
            state_file (str): Approvals and last runs. Defaults to ``'data/hecate/workflows.json'``.
            look (Callable[[str], dict]): Understands a request: ``intent`` and ``entities``.
            run (Callable[[str, dict], dict]): Carries out an intent.
            risk (Callable[[str], str]): The risk of an intent.
            tell (Callable[[str], None]): Says something to you. Defaults to printing.
            clock (Callable[[], datetime]): The time. Defaults to the system's.
        """
        self.folder, self._state_file, self._look, self._run, self._risk, self.tell, self._clock = Path(folder), Path(state_file), look, run, risk, tell, clock
        try:
            self._state = json.loads(self._state_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._state = {}

    def _save(self) -> None:
        """Write approvals and last runs."""
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        self._state_file.write_text(json.dumps(self._state, indent=1), encoding="utf-8")

    def all(self) -> dict[str, dict]:
        """Every workflow.

        Returns:
            dict[str, dict]: Name to ``doc``, ``file``, ``mark``, ``problems``, ``approved``, ``changes`` and ``last``.
        """
        out = {}
        for f in sorted(self.folder.glob("*.y*ml")) if self.folder.is_dir() else []:
            text = f.read_text(encoding="utf-8")
            try:
                doc = yaml.safe_load(text)
                bad = problems(doc)
            except yaml.YAMLError as exc:
                doc, bad = {"name": f.stem}, [f"It isn't valid YAML: {str(exc).splitlines()[0]}"]
            name = str((doc or {}).get("name") or f.stem) if isinstance(doc, dict) else f.stem
            mark = hashlib.sha256(text.encode()).hexdigest()
            st = self._state.get(name, {})
            out[name] = {"doc": doc, "file": f.name, "mark": mark, "problems": bad, "approved": st.get("approved") == mark, "last": st.get("last"), "off": bool(st.get("off"))}
        return out

    def find(self, name: str) -> tuple[str, dict]:
        """A workflow by its name.

        Args:
            name (str): The name or a part of it.

        Returns:
            tuple[str, dict]: Its name and itself.

        Raises:
            ValueError: When there is none.
        """
        rows, w = self.all(), " ".join(name.lower().split())
        hit = next((k for k in rows if k.lower() == w), None) or next((k for k in rows if w and w in k.lower()), None)
        if hit is None:
            raise ValueError(f"There is no workflow called {name}." + (f" I know {', '.join(rows)}" if rows else " Make one on the Work page"))
        return hit, rows[hit]

    def write(self, doc: dict) -> str:
        """Save a workflow; an existing one with this name is replaced and needs a new approval.

        Args:
            doc (dict): The workflow.

        Returns:
            str: Its name.

        Raises:
            ValueError: When something is wrong with it.
        """
        bad = problems(doc)
        if bad:
            raise ValueError(bad[0])
        self.folder.mkdir(parents=True, exist_ok=True)
        old = self.all().get(str(doc["name"]))
        file = old["file"] if old else (re.sub(r"[^a-z0-9]+", "-", str(doc["name"]).lower()).strip("-") or "workflow") + ".yaml"
        (self.folder / file).write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return str(doc["name"])

    def drop(self, name: str) -> str:
        """Delete a workflow.

        Args:
            name (str): Its name.

        Returns:
            str: The full name.
        """
        full, row = self.find(name)
        (self.folder / row["file"]).unlink()
        self._state.pop(full, None)
        self._save()
        return full

    def effects(self, doc: dict) -> list[dict]:
        """The steps that change something.

        Args:
            doc (dict): The workflow.

        Returns:
            list[dict]: ``ask``, ``intent`` and ``risk`` of each.
        """
        out = []
        flat = [x for s in doc["steps"] for x in (s.get("together") or [s])]
        for s in flat:
            if s.get("do") or s.get("intent"):
                ask = str(s.get("do") or s["intent"])
                intent = str(s.get("intent") or (self._look(re.sub(r"\{\{.*?\}\}", "something", ask)) or {}).get("intent") or "")
                risk = self._risk(intent) if intent and intent not in ("chat", "unknown") else "READ"
                if risk != "READ":
                    out.append({"ask": ask, "intent": intent, "risk": risk})
        return out

    def approve(self, name: str) -> str:
        """Approve a workflow as it is written now.

        Args:
            name (str): Its name.

        Returns:
            str: The full name.

        Raises:
            ValueError: When something is wrong with it.
        """
        full, row = self.find(name)
        if row["problems"]:
            raise ValueError(f"{full} has a mistake: {row['problems'][0]}")
        self._state.setdefault(full, {})["approved"] = row["mark"]
        self._state[full].pop("off", None)
        self._save()
        return full

    def switch(self, name: str, on: bool) -> str:
        """Let a workflow start by itself or not.

        Args:
            name (str): Its name.
            on (bool): Whether it may.

        Returns:
            str: The full name.
        """
        full, _ = self.find(name)
        self._state.setdefault(full, {})["off"] = not on
        self._save()
        return full

    # -- running ------------------------------------------------------------------
    def due(self, now: Optional[datetime] = None) -> list[str]:
        """Workflows whose time has come.

        Args:
            now (Optional[datetime]): The time; the clock's when omitted. Optional.

        Returns:
            list[str]: Their names; each is given once for each time.
        """
        now, out = now or self._clock(), []
        for name, row in self.all().items():
            when, st = (row["doc"] or {}).get("when") or {}, self._state.setdefault(name, {})
            if row["problems"] or row["off"] or not when or "event" in when:
                continue
            if when.get("days") and _DAYS[now.weekday()] not in [str(d).lower()[:3] for d in when["days"]]:
                continue
            if when.get("dates") and now.day not in when["dates"]:
                continue
            last = float(st.get("fired") or 0)
            if "at" in when:
                h, m = map(int, str(when["at"]).split(":"))
                at = now.replace(hour=h, minute=m, second=0, microsecond=0).timestamp()
                go = 0 <= now.timestamp() - at < 1800 and last < at        # half an hour late is still fine, more is not
            else:
                go = now.timestamp() - last >= _span(when["every"])
            if go:
                st["fired"] = now.timestamp()
                out.append(name)
        if out:
            self._save()
        return out

    def on_event(self, event: str) -> list[str]:
        """Workflows that start with an event.

        Args:
            event (str): Its name.

        Returns:
            list[str]: Their names.
        """
        return [n for n, r in self.all().items() if not r["problems"] and not r["off"] and ((r["doc"] or {}).get("when") or {}).get("event") == event]

    def work(self, step: Step) -> dict:
        """Run a workflow as a job: finished steps are kept when it is interrupted.

        Args:
            step (Step): The job; ``name`` and ``inputs`` in its details.

        Returns:
            dict: ``results`` by step.

        Raises:
            GiveUp: When it can't work as written.
        """
        name, row = self.find(step.data["name"])
        if row["problems"]:
            raise GiveUp(f"{name} has a mistake: {row['problems'][0]}")
        if step.data.get("mark") not in (None, row["mark"]):
            raise GiveUp(f"{name} was changed while it ran")
        doc, have = row["doc"], dict(step.data.get("inputs") or {})
        allow, go_on = set(doc.get("allow") or []), doc.get("on_error", "stop") == "go on"

        def do(s: dict, key: str) -> str:
            """Do one step of a workflow, unless its condition isn't met.

            Args:
                s (dict): The step.
                key (str): Its place, to save it under.

            Returns:
                str: Its result.
            """
            if s.get("if") and not true(str(s["if"]), have):
                return ""
            if "wait" in s:
                until = float(step.once(f"{key} wait", lambda: time.time() + (_span(s["wait"]) or float(re.sub(r"[^\d.]", "", str(s["wait"])) or 0))))
                while time.time() < until:
                    step.alive()
                    time.sleep(min(5.0, max(0.0, until - time.time())))
                return ""
            if "tell" in s:
                step.once(key, lambda: self.tell(fill(s["tell"], have)))
                return fill(s["tell"], have)
            items = [x.strip() for x in re.split(r"[\n;]+", fill(s["for_each"], have)) if x.strip()][:50] if s.get("for_each") else [None]
            out = []
            for i, item in enumerate(items):
                here = {**have, "item": item} if item is not None else have
                out.append(str(step.once(f"{key} {i}", lambda here=here, mark=f"{key} {i}": self._act(name, s, here, row["approved"], allow, lambda: step.begin(mark)))))
            return "\n".join(out)

        for i, s in enumerate(doc["steps"], 1):
            try:
                if "together" in s:
                    if s.get("if") and not true(str(s["if"]), have):
                        continue
                    parts = {str(p.get("id") or f"{i}.{k}"): p for k, p in enumerate(s["together"], 1)}
                    done = step.together({k: (lambda p=p, k=k: do(p, f"{i}.{k} inner")) for k, p in parts.items()})
                    bad = next((v for v in done.values() if isinstance(v, Exception)), None)
                    have.update({k: ("" if isinstance(v, Exception) else v) for k, v in done.items()})
                    if bad:
                        raise bad
                else:
                    out = do(s, str(i))
                    if s.get("id"):
                        have[str(s["id"])] = out
            except (GiveUp, ValueError) as exc:
                if not go_on:
                    raise GiveUp(f"step {i}: {exc}") from exc
                logger.info("Workflow %s goes on after step %s failed: %s", name, i, exc)
        self._state.setdefault(name, {})["last"] = time.time()
        self._save()
        return {"results": have}

    def _act(self, name: str, s: dict, have: dict, approved: bool, allow: set, begin: Callable[[], None] = lambda: None) -> str:
        """Carry out a request.

        Args:
            name (str): The workflow.
            s (dict): The step.
            have (dict): Earlier results.
            approved (bool): Whether you approved this text.
            allow (set): Risks the file allows.
            begin (Callable[[], None]): Called just before something that must not be repeated.

        Returns:
            str: The answer.

        Raises:
            GiveUp: When it isn't allowed or not understood.
        """
        if s.get("intent"):
            intent, entities = str(s["intent"]), {k: fill(v, have) for k, v in (s.get("with") or {}).items()}
        else:
            ask = fill(s["do"], have)
            r = self._look(ask) or {}
            intent, entities = str(r.get("intent") or ""), {**(r.get("entities") or {}), "raw_query": ask}
        if not intent or intent in ("unknown", "clarify_intent"):
            raise GiveUp(f"I don't understand \"{s.get('do') or intent}\"")
        risk = self._risk(intent) if intent != "chat" else "READ"
        if risk != "READ" and not approved:
            raise GiveUp(f"it wants to change something. Say \"approve workflow {name}\" first")
        if risk in ("EXTERNAL", "DESTRUCTIVE") and risk not in allow:
            raise GiveUp(f"it wants to {'send something out' if risk == 'EXTERNAL' else 'delete something'}, and the file doesn't allow {risk}")
        strict = risk != "READ" and consequential(intent)
        if strict:
            begin()
            try:
                out = self._run(intent, entities) or {}
            except Exception as exc:
                raise GiveUp(f"\"{s.get('do') or intent}\" stopped part-way and may have happened. Check before repeating it") from exc
            if out.get("needs_confirmation"):
                raise GiveUp(f"\"{s.get('do') or intent}\" needs your own yes each time")
            if outcome(out, writes=True, proof=intent in PROVEN) != "done":
                raise GiveUp(f"I can't confirm that \"{s.get('do') or intent}\" happened. Check before repeating it")
            return str(out.get("response") or "Done.")
        out = self._run(intent, entities) or {}
        if out.get("error") or not out.get("response"):
            raise ValueError(str(out.get("error") or "no answer"))
        if out.get("needs_confirmation"):
            raise GiveUp(f"\"{s.get('do') or intent}\" needs your own yes each time")
        if risk != "READ" and outcome(out, writes=True) == "failed":
            raise ValueError(str(out["response"])[:300])                 # nothing was changed, so the steps after it have nothing to build on
        return str(out["response"])
