"""
modules/hestia/platform_skills.py

Words for what runs underneath: long goals and jobs, things to keep an eye on, workflows, the emergency stop and the log of
consequences, model choice and cost, tools from other programs, backups, briefings and repairs. The work itself is in
``core/platform.py`` and the files it holds together.
"""
from __future__ import annotations

import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from core.book import book
from core.request_origin import remote_origin
from core.skills import confirm, listed, number, plural, Skills

SKILLS = Skills("hestia")


def _p(core: Any) -> Any:
    """The platform.

    Args:
        core (Any): Hestia's core module.

    Returns:
        Any: The platform.

    Raises:
        ValueError: When it isn't running.
    """
    p = getattr(core, "platform", None)
    if p is None:
        raise ValueError("The background services aren't running")
    return p


def _when(t: Any) -> str:
    """A time in words.

    Args:
        t (Any): Seconds since 1970.

    Returns:
        str: Such as "26 Dec 09:30".
    """
    return datetime.fromtimestamp(float(t)).strftime("%d %b %H:%M") if t else "never"


# -- long goals and jobs --------------------------------------------------------------------------------------------------
@SKILLS.add("job_start", r"(?:work on|start working on|research) (?P<goal>.{8,}?) in the background", r"(?:start a )?background (?:goal|job|research)\s*[:,]?\s*(?P<goal2>.{8,})", r"take your time (?:and|to) (?P<goal3>.{8,})")
def job_start(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Work on a goal as a job that survives a restart.

    Say, for example: "research hydrogen storage options in the background".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``goal``.

    Returns:
        tuple[str, dict]: The text to say, and the data behind it.
    """
    from core.platform import constraints
    goal = m.get("goal") or m.get("goal2") or m.get("goal3") or text
    n = _p(core).jobs.add("goal", goal[:80], tries=3, goal=goal)
    lim = constraints(goal)["text"]
    return f"I'm on it (job {n}). I'll tell you when it's done, also after a restart." + (f" {lim}" if lim else ""), {"job": n}


@SKILLS.add("job_list", r"(?:show|list|what are)(?: me)?(?: my| your| the)? (?:background )?jobs", r"what are you (?:working on|doing) (?:in the background|right now)", r"(?:how is|what about|status of|show) job (?P<n>\d+)")
def job_list(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Jobs and how they are doing.

    Say, for example: "what are you working on in the background".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``n`` for one job.

    Returns:
        tuple[str, dict]: Jobs and how they are doing.
    """
    p = _p(core)
    if m.get("n"):
        j = p.jobs.get(int(m["n"]))
        if j is None:
            raise ValueError(f"There is no job {m['n']}")
        said = (j["result"] or {}).get("answer") or (j["result"] or {}).get("say") if isinstance(j["result"], dict) else ""
        return f"Job {j['id']}, {j['title']}: {j['state']}" + (f" after {plural(j['tries'], 'try') if j['tries'] == 1 else str(j['tries']) + ' tries'}" if j["tries"] else "") + (f". {j['error']}" if j["error"] and j["state"] != "done" else "") + (f"\n{said}" if said else ""), {"job": j}
    rows = p.jobs.list(most=12)
    if not rows:
        return "No jobs yet. Say \"work on ... in the background\".", {"jobs": []}
    why = p._ready()
    return "\n".join(f"- {j['id']}: {j['title']} ({j['state']}{', ' + _when(j['ended']) if j['ended'] else ''})" for j in rows) + (f"\nNew ones wait because {why}." if why and any(j["state"] == "waiting" for j in rows) else ""), {"jobs": rows}


@SKILLS.add("job_cancel", r"(?:cancel|stop|abort) job (?P<n>\d+)", r"cancel all (?:my |your |the )?(?:background )?jobs")
def job_cancel(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Cancel one job or all.

    Say, for example: "cancel job 3".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``n``.

    Returns:
        tuple[str, dict]: How many.
    """
    n = _p(core).jobs.cancel(int(m["n"]) if m.get("n") else None)
    return (f"Cancelled {plural(n, 'job')}." if n else "Nothing was waiting or running."), {"cancelled": n}


@SKILLS.add("job_retry", r"(?:try|run|start) job (?P<n>\d+) again", r"retry job (?P<n2>\d+)")
def job_retry(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Try a job again from where it stopped.

    Say, for example: "try job 3 again".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``n``.

    Returns:
        tuple[str, dict]: Whether it runs.
    """
    n = int(m.get("n") or m.get("n2") or 0)
    if not _p(core).jobs.again(n):
        raise ValueError(f"Job {n} didn't fail and wasn't cancelled")
    return f"Job {n} goes on where it stopped.", {"job": n}


@SKILLS.add("job_estimate", r"(?:how much (?:would|will) it cost|how long (?:would|will) it take|what would it take)(?: you)? to (?:work on|research|figure out) (?P<goal>.{6,})", r"estimate the cost of (?:working on|researching|figuring out) (?P<goal2>.{6,})")
def job_estimate(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Time, tokens and money for a goal before starting.

    Say, for example: "estimate the cost of researching hydrogen storage options".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``goal``.

    Returns:
        tuple[str, dict]: The text to say, and the data behind it.
    """
    p, goal = _p(core), m.get("goal") or m.get("goal2") or text
    steps = int(getattr(p.agent, "max_steps", 8))
    one = p.models.choose(goal + " " + "x" * 9000, hard=True, answer=120)
    low, high = 2 * one.seconds, steps * one.seconds
    return (f"About {low / 60:.0f} to {high / 60:.0f} minutes: 2 to {steps} steps of about {one.tokens_in + one.tokens_out:,} tokens with {one.model}. "
            + (f"It would cost up to ${steps * one.dollars:.2f}." if one.dollars else "It costs nothing, because the model runs here."), {"tokens": steps * (one.tokens_in + one.tokens_out), "dollars": steps * one.dollars, "seconds": [low, high]})


@SKILLS.add("answer_check", r"how sure are you(?: about (?:that|it))?", r"(?:check|verify) (?:that|your (?:last )?answer)(?: against (?:your|the) (?:sources|facts))?", r"what is that based on")
def answer_check(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Check the last answer against what it was made from.

    Say, for example: "check your last answer against the sources".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: Each claim with its backing.
    """
    from core.evidence import check
    w = getattr(getattr(core, "agent", None), "last", None)
    if w is None or not w.answer:
        raise ValueError("I can check answers that I worked out in steps (\"figure out ...\"). My other answers come straight from one module")
    r = check(w.answer, [s.result for s in w.steps if s.ok])
    lines = [f"- {'✓' if c.label == 'supported' else '?' if c.label == 'partly' else '✗'} {c.text}" + (f"\n  from: \"{c.quote[:140]}\"" if c.quote else "\n  I found nothing behind this.") for c in r["claims"][:8]]
    return f"{r['label'].capitalize()} ({r['confidence']:.0%}).\n" + "\n".join(lines), {"confidence": r["confidence"], "weak": r["weak"]}


# -- keeping an eye on things ------------------------------------------------------------------------------------------------
_EVERY = r"(?: (?P<every>every (?:day|week|month|\d+ (?:days?|hours?|weeks?))|daily|weekly|monthly))?(?: until (?P<until>.+))?"


def _span(words: str) -> float:
    """How often, in seconds.

    Args:
        words (str): Such as "every 3 days".

    Returns:
        float: The seconds; a day when nothing is said.
    """
    w = (words or "").lower()
    n = number(w, 1) or 1
    return float(max(3600, n * (3600 if "hour" in w else 604800 if "week" in w else 2592000 if "month" in w else 86400)))


@SKILLS.add("objective_add", rf"(?:keep an eye on|monitor|keep track of whether|watch over) (?:whether |if |how )?(?P<goal>(?!my (?:laptop|computer|disk|price|paper))(?!.*(?:\w\.(?:org|com|in|net|edu|io)\b|https?:))(?=.*\b(?:my|i|we|our)\b).+?){_EVERY}")
def objective_add(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Look at something again and again, and speak when it changes.

    Say, for example: "keep an eye on my sleep every day".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``goal``, ``every`` and ``until``.

    Returns:
        tuple[str, dict]: What is watched.
    """
    from datetime import date

    from core.skills import day
    p, goal, every = _p(core), (m.get("goal") or text).strip(), _span(m.get("every", ""))
    until = day(m["until"], date.today()) if m.get("until") else None
    n = p.book.add("objective", goal[:80], goal=goal, every=every, until=until.isoformat() if until else "", last=0)
    return f"I'll look at \"{goal}\" {m.get('every') or 'every day'}{f' until {until:%d %B}' if until else ''} and tell you when something changes.", {"id": n}


@SKILLS.add("opportunity_watch", rf"(?:watch for|look out for|keep looking for|alert me (?:to|about)|track)(?: new)? (?P<q>.*\b(?:scholarships?|internships?|jobs?|openings?|vacanc(?:y|ies)|conferences?|grants?|fellowships?|calls? for papers|competitions?|hackathons?|admissions?|journals?)\b.*?){_EVERY}")
def opportunity_watch(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Search for opportunities every day and report what is new.

    Say, for example: "watch for internships in fuel cells".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``q``, ``every`` and ``until``.

    Returns:
        tuple[str, dict]: What is watched.
    """
    from datetime import date

    from core.skills import day
    p, q = _p(core), (m.get("q") or text).strip()
    until = day(m["until"], date.today()) if m.get("until") else None
    n = p.book.add("watch", q[:80], query=f"{q} {date.today().year} apply deadline", every=_span(m.get("every", "")), until=until.isoformat() if until else "", last=0)
    return f"I'll search for {q} {m.get('every') or 'every day'} and tell you about new ones, with the deadline if the result names one. Check it on the page itself.", {"id": n}


@SKILLS.add("watching_list", r"what are you (?:watching|monitoring|keeping an eye on)(?: for me)?", r"(?:show|list) (?:my |the )?(?:opportunit(?:y|ies)|things you(?:'re| are) watching)(?: you found)?", r"what (?:opportunities|scholarships|internships|jobs|conferences) (?:have|did) you f(?:ou|i)nd")
def watching_list(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """What is watched and what came of it.

    Say, for example: "what are you watching for me".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: What is watched and what came of it.
    """
    p, out = _p(core), []
    for r in p.book.all("objective"):
        out.append(f"- {r['name']}, last looked {_when(r.get('last'))}" + (f": {str(r['answer'])[:160]}" if r.get("answer") else ""))
    for r in p.book.all("watch"):
        out.append(f"- Search for {r['name']}, last {_when(r.get('last'))}: {plural(len(r.get('found') or []), 'result')}" + "".join(f"\n  {x['title']}{' (deadline ' + x['deadline'] + ')' if x.get('deadline') else ''}: {x['url']}" for x in (r.get("found") or [])[:4]))
    return ("\n".join(out) if out else "I'm not watching anything. Say \"keep an eye on my thesis progress\" or \"watch for PhD scholarships in fuel cells\"."), {"count": len(out)}


def _watched(name: str) -> Any:
    """What is watched under a name.

    Args:
        name (str): What you called it.

    Returns:
        Any: The record, or None.
    """
    w, b = name.lower().replace("for ", "", 1).strip(), book("hecate")
    return next((r for r in b.all("objective") + b.all("watch") if w and (w in r["name"].lower() or r["name"].lower() in w)), None)


@SKILLS.add("watching_stop", r"stop (?:watching|monitoring|keeping an eye on|looking for|tracking) (?P<name>.+)", check=lambda m: _watched(m.get("name", "")) is not None)
def watching_stop(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Stop watching something.

    Say, for example: "stop watching internships in fuel cells".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``name``.

    Returns:
        tuple[str, dict]: What was stopped.
    """
    r = _watched(m.get("name") or text)
    if r is None:
        raise ValueError(f"I'm not watching anything called {m.get('name')}")
    _p(core).book.drop(r["id"])
    return f"I stopped watching \"{r['name']}\".", {"id": r["id"]}


# -- briefings ---------------------------------------------------------------------------------------------------------------
@SKILLS.add("briefing", r"(?:give me |show me |read me )?(?:my |the |a )?(?P<part>evening|end of day|full(?: morning| daily)?|daily)(?: (?:briefing|brief|review|summary|report))", r"(?:review|sum up|wrap up) my day(?P<part2>)", r"brief me")
def briefing(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """The morning briefing or the evening review, now.

    Say, for example: "give me my evening review" or "prepare my day".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``part``.

    Returns:
        tuple[str, dict]: The morning briefing or the evening review, now.
    """
    late = re.search(r"evening|end of day|review|sum up|wrap up", text, re.I) or (m.get("part", "").lower() == "daily" or "brief me" in text.lower()) and datetime.now().hour >= 17
    part = "evening" if late else "morning"
    return _p(core).brief(part), {"part": part}


# -- the emergency stop and the log ----------------------------------------------------------------------------------------------
@SKILLS.add("safety_stop", r"emergency stop", r"stop (?:everything|all agents|all (?:your )?(?:work|actions))(?: now)?", r"(?:hestia )?(?:halt|freeze)(?: everything)?")
def safety_stop(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Halt all agents and jobs and refuse every change.

    Say, for example: "emergency stop".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: What was halted.
    """
    p = _p(core)
    n = p.policy.stop(remote_origin() or "owner")
    p.ledger.write("safety_stop", who=remote_origin() or "owner", allowed="yes", outcome=f"halted {n}")
    return f"Stopped. I halted {plural(n, 'job')}, and I won't change, send or delete anything until you say \"resume Hestia\". I can still answer questions.", {"halted": n}


@SKILLS.add("safety_resume", r"resume hestia", r"(?:lift|end|release) the (?:emergency )?stop", r"you (?:may|can) act again")
def safety_resume(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """End the emergency stop.

    Say, for example: "end the emergency stop".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: Whether it was on.
    """
    p = _p(core)
    was = p.policy.resume()
    p.ledger.write("safety_resume", who=remote_origin() or "owner", allowed="yes", outcome="done")
    return ("I can act again. The jobs I halted stay cancelled; say \"try job 3 again\" for one you still want." if was else "I wasn't stopped."), {"was_stopped": was}


@SKILLS.add("safety_log", r"(?:show|open)(?: me)? (?:the |your )?(?:audit|action|activity) log(?: (?:for|about) (?P<find>.+))?", r"what (?:have you|did you) (?:change|do|send|delete)d?(?: today| lately| recently)?", r"(?:check|verify) (?:the |your )?(?:audit |action )?log(?P<check>)", r"has the log been (?:changed|tampered with)")
def safety_log(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """What Hestia did that had consequences, and whether the log is untouched.

    Say, for example: "show me the audit log".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``find``.

    Returns:
        tuple[str, dict]: The lines.
    """
    log = _p(core).ledger
    state = log.check()
    good = f"The log is intact ({plural(state['lines'], 'line')})." if state["ok"] else f"The log was tampered with: {state['why']} (line {state['at']})."
    if re.search(r"\b(?:check|verify|tampered|been changed)\b", text, re.I):
        return good, state
    rows = log.lines(12, m.get("find", ""))
    if not rows:
        return "I haven't changed anything" + (f" about {m['find']}" if m.get("find") else "") + ". " + good, state
    return "\n".join(f"- {_when(r['at'])} {r['action'].replace('_', ' ')} for {r['who']}: {r['outcome']}" for r in rows) + f"\n{good}", {"lines": rows, **state}


@SKILLS.add("safety_rules", r"(?:show|what are) (?:me )?(?:my|the|your) (?:permission|safety|access) rules", r"who (?:is allowed|may|can) (?:to )?do what")
def safety_rules(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """The rules about who may do what.

    Say, for example: "what are your safety rules".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The rules about who may do what.
    """
    pol = _p(core).policy
    if pol.mistakes:
        return "The rules in the config have a mistake, so I refuse every change until it is fixed: " + "; ".join(pol.mistakes), {"mistakes": pol.mistakes}
    fixed = "Always: agents only look things up and ask before a change; guests only reach the part of the house you gave them; other devices can't change this computer unless you trusted them."
    rows = [f"- {r['do'].capitalize()} {', '.join(f'{k} {v}' for k, v in r.items() if k not in ('do', 'why'))}" + (f": {r['why']}" if r.get("why") else "") for r in pol.rules]
    return fixed + ("\nYour rules, the first that fits counts:\n" + "\n".join(rows) if rows else "\nYou set no rules of your own (policy.rules in the config)."), {"rules": pol.rules}


# -- workflows -----------------------------------------------------------------------------------------------------------------------
@SKILLS.add("workflow_list", r"(?:show|list|what are)(?: me)? (?:my |the )?workflows", r"which workflows do I have")
def workflow_list(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """List your workflows with when they start.

    Say, for example: "list my workflows".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: Your workflows with when they start.
    """
    rows = _p(core).workflows.all()
    if not rows:
        return "No workflows yet. Make one on the Work page, or say \"record a workflow\", do the steps, and then \"save the workflow as morning routine\".", {"workflows": []}
    out = []
    for name, r in rows.items():
        when = (r["doc"] or {}).get("when") or {}
        start = f"at {when['at']}" if "at" in when else f"every {when['every']}" if "every" in when else f"on {when['event']}" if "event" in when else "when you say so"
        out.append(f"- {name}: {start}" + (f" (mistake: {r['problems'][0]})" if r["problems"] else "") + (" (switched off)" if r["off"] else "") + ("" if r["approved"] else " (may only look things up until you approve it)"))
    return "\n".join(out), {"workflows": list(rows)}


@SKILLS.add("workflow_run", r"(?:run|start|do) (?:the |my )?workflow (?P<name>.+)", r"(?:run|start) (?:the |my )?(?P<name2>(?!record|new |a ).+) workflow")
def workflow_run(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Start a workflow.

    Say, for example: "run the workflow rain check".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``name``.

    Returns:
        tuple[str, dict]: The job.
    """
    p = _p(core)
    name, row = p.workflows.find(m.get("name") or m.get("name2") or "")
    if row["problems"]:
        raise ValueError(f"{name} has a mistake: {row['problems'][0]}")
    n = p.run_workflow(name)
    return f"{name} is running (job {n}).", {"job": n}


@SKILLS.add("workflow_approve", r"approve (?:the |my )?workflow (?P<name>.+)", r"approve (?:the |my )?(?P<name2>.+) workflow")
def workflow_approve(core: Any, text: str, m: dict) -> Any:
    """Let a workflow change things, after showing what it would change.

    Say, for example: "approve the workflow rain check".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``name``.

    Returns:
        Any: A question first, then the approval.

    Raises:
        ValueError: When it changed between the question and the yes.
    """
    w = _p(core).workflows
    name, row = w.find(m.get("name") or m.get("name2") or "")
    if row["problems"]:
        raise ValueError(f"{name} has a mistake: {row['problems'][0]}")
    if m.get("sure"):
        if m.get("mark") != row["mark"]:
            raise ValueError(f"{name} was changed in the meantime. Ask again")
        return f"{w.approve(name)} is approved as it is written now. If the file changes, I ask again.", {}
    acts = w.effects(row["doc"])
    if not acts:
        return f"{name} only looks things up, so it needs no approval.", {}
    return confirm("workflow_approve", {"name": name, "mark": row["mark"]}, f"{name} would do this by itself each time:\n" + "\n".join(f"- {a['ask']}{' (sends something out)' if a['risk'] == 'EXTERNAL' else ' (deletes something)' if a['risk'] == 'DESTRUCTIVE' else ''}" for a in acts) + "\n", f"approve the workflow {name}")


@SKILLS.add("workflow_switch", r"(?:switch|turn) (?P<on>on|off) (?:the |my )?workflow (?P<name>.+)", r"(?P<p>pause|resume) (?:the |my )?workflow (?P<name2>.+)")
def workflow_switch(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Let a workflow start by itself, or not.

    Say, for example: "turn off the workflow rain check".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``name`` and ``on``.

    Returns:
        tuple[str, dict]: Its state.
    """
    on = (m.get("on") or m.get("p") or "").lower() in ("on", "resume")
    return f"{_p(core).workflows.switch(m.get('name') or m.get('name2') or '', on)} {'starts by itself again' if on else 'no longer starts by itself'}.", {"on": on}


@SKILLS.add("workflow_delete", r"delete (?:the |my )?workflow (?P<name>.+)", r"delete (?:the |my )?(?P<name2>.+) workflow")
def workflow_delete(core: Any, text: str, m: dict) -> Any:
    """Delete a workflow after your yes.

    Say, for example: "delete the workflow rain check".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``name``.

    Returns:
        Any: A question first.
    """
    w = _p(core).workflows
    if m.get("sure"):
        return f"{w.drop(m['name'])} is deleted.", {}
    name, _ = w.find(m.get("name") or m.get("name2") or "")
    return confirm("workflow_delete", {"name": name}, f"This deletes the workflow {name}.", f"delete the workflow {name}")


@SKILLS.add("workflow_record", r"(?:start )?record(?:ing)? (?:a |the |my )?(?:new )?workflow", r"watch what I (?:do|say) and (?:learn|remember) it")
def workflow_record(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Start remembering your requests for a workflow.

    Say, for example: "start recording a workflow".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: What to do next.
    """
    core._recording = time.time()
    return "I'm recording. Ask me for the steps one after the other, then say \"save the workflow as\" and a name.", {}


def said_since(core: Any, since: float) -> list[str]:
    """Your requests since a moment, without those about workflows.

    Args:
        core (Any): Hestia's core module.
        since (float): The moment.

    Returns:
        list[str]: Oldest first.
    """
    rows = core._memory.db.get_recent_interactions(60) if core._memory is not None else []
    out = []
    for r in rows:
        t = str(r.get("pushed_at") or r.get("timestamp") or "")
        try:
            from datetime import timezone
            at = datetime.fromisoformat(t.replace("Z", "").replace(" ", "T")).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
        q = str(r.get("query") or r.get("user_text") or "").strip()
        if at >= since - 1 and q and not re.search(r"\bworkflow\b|watch what I", q, re.I) and not re.fullmatch(r"(?:yes|no|ok|okay|thanks?|stop)\W*", q, re.I):
            out.append(q)
    return out


@SKILLS.add("workflow_save", r"save (?:the |this |that )?(?:workflow|recording|routine) as (?P<name>.+)", r"stop recording and save (?:it )?as (?P<name2>.+)")
def workflow_save(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Make a workflow from what you asked for while recording.

    Say, for example: "save the recording as morning routine".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``name``.

    Returns:
        tuple[str, dict]: A workflow from what you asked for while recording.
    """
    since = getattr(core, "_recording", None)
    if since is None:
        raise ValueError("I'm not recording. Say \"record a workflow\" first")
    steps = said_since(core, since)
    if not steps:
        raise ValueError("You haven't asked for anything since I started recording")
    name = _p(core).workflows.write({"name": m.get("name") or m.get("name2"), "about": "Recorded from your requests", "steps": [{"id": f"s{i}", "do": s} for i, s in enumerate(steps, 1)] + [{"tell": "\n".join(f"{{{{s{i}}}}}" for i in range(1, len(steps) + 1))}]})
    core._recording = None
    return f"Saved {name} with {plural(len(steps), 'step')}: {listed(steps)}. Say \"run workflow {name}\"; if it should change things by itself, say \"approve workflow {name}\" first.", {"steps": steps}


def repeated(rows: list[tuple[float, str]], least: int = 3) -> list[tuple[tuple[str, ...], int]]:
    """Requests you often make right after each other.

    Args:
        rows (list[tuple[float, str]]): Time and request, oldest first.
        least (int): On how many days at least. Defaults to ``3``.

    Returns:
        list[tuple[tuple[str, ...], int]]: The sequences and on how many days, most useful first.
    """
    days: dict[tuple[str, ...], set] = defaultdict(set)
    clean = [(t, " ".join(re.sub(r"[^\w\s']", " ", q.lower()).split())) for t, q in rows]
    for i in range(len(clean)):
        for n in (4, 3, 2):
            part = clean[i:i + n]
            if len(part) == n and part[-1][0] - part[0][0] < 900 and len({q for _, q in part}) == n and all(len(q.split()) > 1 for _, q in part):
                days[tuple(q for _, q in part)].add(time.strftime("%Y%m%d", time.localtime(part[0][0])))
    good = sorted(((k, len(v)) for k, v in days.items() if len(v) >= least), key=lambda x: -(x[1] * len(x[0])))
    out: list[tuple[tuple[str, ...], int]] = []
    for k, n in good:
        if not any(set(k) <= set(o) for o, _ in out):
            out.append((k, n))
    return out[:5]


@SKILLS.add("workflow_suggest", r"(?:what|which) (?:of my )?(?:requests|routines|habits) (?:could|can|should) (?:you|I|we) (?:automate|turn into (?:a )?workflows?)", r"suggest (?:some |a )?(?:workflows?|automations?|skills?)(?: for me)?", r"what do I ask you (?:again and again|repeatedly|every day)")
def workflow_suggest(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Suggest workflows from what you keep asking for.

    Say, for example: "suggest some workflows for me".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The suggestions; nothing is made without you.
    """
    from datetime import timezone
    rows = []
    for r in core._memory.db.get_recent_interactions(3000) if core._memory is not None else []:
        try:
            at = datetime.fromisoformat(str(r.get("pushed_at") or r.get("timestamp") or "").replace("Z", "").replace(" ", "T")).replace(tzinfo=timezone.utc).timestamp()
            rows.append((at, str(r.get("query") or r.get("user_text") or "")))
        except ValueError:
            continue
    got = repeated(rows)
    if not got:
        top = Counter(" ".join(q.lower().split()) for _, q in rows if len(q.split()) > 1).most_common(3)
        return "I see no fixed sequence yet." + (f" You ask most often: {listed([f'{chr(34)}{q}{chr(34)} ({n} times)' for q, n in top if n > 2])}." if top and top[0][1] > 2 else ""), {"suggestions": []}
    return "You often ask these together:\n" + "\n".join(f"- {' → '.join(k)} (on {n} days)" for k, n in got) + "\nSay \"record a workflow\", ask for them once, and save it with a name.", {"suggestions": [list(k) for k, _ in got]}


# -- models, tools, secrets -----------------------------------------------------------------------------------------------------------
@SKILLS.add("model_choice", r"(?:which|what) (?:language )?model (?:are you using|do you use|answers|would you use)(?: for (?P<q>.+))?", r"how much (?:have|did) (?:the )?(?:cloud|internet) models? cost(?: me)?(?: this month)?")
def model_choice(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Which model would answer, why, and what was spent.

    Say, for example: "which model are you using".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``q``, a question to judge.

    Returns:
        tuple[str, dict]: Which model would answer, why, and what was spent.
    """
    r = _p(core).models
    if m.get("q"):
        c = r.choose(m["q"], private=False)
        return f"I would use {c.model} ({'on the internet' if c.tier == 'cloud' else 'here'}), because {c.why}. About {c.seconds:.0f} seconds{f', ${c.dollars:.4f}' if c.dollars else ''}.", {"tier": c.tier, "model": c.model}
    out = f"Simple questions go to {r.model('small')}, hard ones to {r.model('large')}, both on your own computer."
    return out + (f" The one on the internet, {r.model('cloud')}, only gets what you send it with \"ask the internet model\" and the wording of background goals, and nothing that sounds personal; that cost ${r.spent():.2f} this month of ${float(r.cloud.get('dollars_per_month', 0)):.2f}." if r.cloud.get("enabled") else " Nothing goes to a model on the internet."), {"spent": r.spent()}


@SKILLS.add("model_ask", r"ask the (?P<w>internet|cloud|big|large) model\s*(?::|,|to|about|for)?\s*(?P<q>.{4,})")
def model_ask(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Put one question to a particular model. Only these words are sent, nothing from your memory.

    Say, for example: "ask the internet model to compare three hydrogen storage methods".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``w``, which model, and ``q``.

    Returns:
        tuple[str, dict]: Its answer.

    Raises:
        ValueError: When it isn't set up, the question sounds personal, the budget is used up or nothing answers.
    """
    r, q = _p(core).models, m.get("q") or text
    net = (m.get("w") or "large").lower() in ("internet", "cloud")
    if net:
        if not (r.cloud.get("enabled") and r.cloud.get("key")):
            raise ValueError("No model on the internet is set up. It goes under models.cloud in the configuration")
        c = r.choose(q, private=False, hard=True, answer=700)
        if c.tier != "cloud":
            raise ValueError(f"I didn't send that: {c.why}")
    try:
        out = r.ask(q, private=not net, hard=True, answer=700, timeout=180).strip()
    except RuntimeError:
        raise ValueError("No model answers right now") from None
    return out, {"internet": net}


@SKILLS.add("tool_list", r"(?:show|list|which|what)(?: me)?(?: my| the)? (?:mcp|external|connected) tools(?: do (?:I|you) have)?")
def tool_list(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Tools from other programs.

    Say, for example: "which mcp tools do you have".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: Tools from other programs.
    """
    mcp = _p(core).mcp
    if not mcp.servers:
        return "No other program is connected. Add one under mcp.servers in the config.", {"tools": []}
    rows = mcp.tools()
    lost = [s for s in mcp.servers if s not in {r["server"] for r in rows}]
    return ("\n".join(f"- {r['server']}: {r['name']}{'' if r['read_only'] else ' (asks first)'}. {r['about'][:90]}" for r in rows) + (f"\nNot answering: {listed(lost)}." if lost else "")).strip(), {"tools": rows}


@SKILLS.add("tool_use", r"use (?:the )?(?:mcp )?tool (?P<tool>[\w.-]+)(?: (?:from|on|of) (?P<server>[\w.-]+))?(?: (?:with|for|to)\s+(?P<args>.+))?")
def tool_use(core: Any, text: str, m: dict) -> Any:
    """Use a tool from another program.

    Say, for example: "use the mcp tool read_file".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``tool``, ``server`` and ``args`` such as ``path=D:/a.txt``.

    Returns:
        Any: Its answer; a question first unless you marked it as read-only.
    """
    import json
    p = _p(core)
    rows = [t for t in p.mcp.tools() if t["name"].lower() == (m.get("tool") or "").lower() and (not m.get("server") or t["server"].lower() == m["server"].lower())]
    if not rows:
        raise ValueError(f"No connected program has a tool called {m.get('tool')}. Say \"list external tools\"")
    t, given = rows[0], m.get("args") or ""
    try:
        args = json.loads(given) if given.strip().startswith("{") else {k: v.strip().strip("\"'") for k, v in re.findall(r"(\w+)\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s,;]+)", given)}
    except ValueError:
        raise ValueError("I couldn't read the details. Write them like path=notes.txt") from None
    need = list(t["inputs"].get("required") or [])
    if not args and given and len(need) == 1:
        args = {need[0]: given}
    kinds = {k: (v or {}).get("type") for k, v in (t["inputs"].get("properties") or {}).items()}
    args = {k: (float(v) if kinds.get(k) == "number" else int(float(v)) if kinds.get(k) == "integer" else str(v).lower() in ("true", "yes") if kinds.get(k) == "boolean" else v) if isinstance(v, str) else v for k, v in args.items()}
    if not t["read_only"] and not m.get("sure"):
        return confirm("tool_use", {"tool": t["name"], "server": t["server"], "args": json.dumps(args)}, f"This runs {t['name']} of {t['server']} with {', '.join(f'{k} = {v}' for k, v in args.items()) or 'nothing'}.", f"use {t['name']}")
    out = p.mcp.use(t["server"], t["name"], args)
    return f"{t['server']} answered:\n{out[:3000]}", {"text": out}


@SKILLS.add("vault_list", r"(?:what|which)(?: secrets| passwords| keys)? (?:is|are) in (?:the|my) vault", r"(?:list|show) (?:my |the )?(?:vault|stored secrets)")
def vault_list(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """The names in the vault; never the values.

    Say, for example: "what is in the vault".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The names.
    """
    v = _p(core).vault
    rows = v.names()
    return ("\n".join(f"- {r['name']}{': ' + r['note'] if r['note'] else ''} (changed {_when(r['changed'])})" for r in rows) if rows else "The vault is empty.") + f"\nI never say the values. To add or see one, run python scripts/vault.py on this computer. The key is in {v.where}.", {"names": [r["name"] for r in rows]}


# -- looking after itself -----------------------------------------------------------------------------------------------------------------
@SKILLS.add("backup_encrypted", r"(?:make|create|do|run) an? encrypted backup(?: now)?", r"encrypt(?:ed)? (?:and )?back ?up (?:everything|my data)")
def backup_encrypted(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Make an encrypted copy of everything.

    Say, for example: "make an encrypted backup".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The job.
    """
    p = _p(core)
    new = p.vault.get("backup phrase") is None
    p.phrase()
    n = p.jobs.add("backup", "encrypted backup", tries=3, once="backup")
    return f"I'm making it now (job {n}) and will open it again to check that it works." + (" Write down the recovery phrase: python scripts/backup.py phrase. Without it nobody can open the copy." if new else ""), {"job": n}


@SKILLS.add("resource_status", r"(?:how busy|how loaded) is (?:this|the|my) (?:computer|laptop|pc)", r"(?:can|could) you do (?:some )?heavy work (?:now|right now)", r"why (?:are|is) (?:your|the|my) (?:background )?jobs? waiting")
def resource_status(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """How busy the computer is and whether background work may run.

    Say, for example: "how busy is the computer".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The state.
    """
    r = _p(core).resources
    n, why = r.now(), r.busy()
    g = n.get("gpu")
    parts = [f"processor {n['cpu']:.0f}%", f"{n['free_ram_gb']} GB memory free", f"{n['free_disk_gb']} GB disk free"] + ([f"battery {n['battery']}%{'' if n.get('plugged') else ', not plugged in'}"] if n.get("battery") is not None else []) + ([f"{n['celsius']}°C"] if n.get("celsius") else []) + ([f"{g['name']} {g['used']:.0f}%, {g['free_gb']} of {g['total_gb']} GB free, {g['celsius']:.0f}°C"] if g else [])
    return ", ".join(parts).capitalize() + ". " + (f"Background work waits because {why}." if why else "There is room for background work."), n


@SKILLS.add("prompt_versions", r"(?:show|list) (?:the |your )?prompt (?:versions|history)", r"what changed in (?:the |your )?prompts?(?: since version (?P<n>\d+))?")
def prompt_versions(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """The versions of Hestia's prompts, or what changed.

    Say, for example: "show the prompt versions".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``n``.

    Returns:
        tuple[str, dict]: The versions of Hestia's prompts, or what changed.
    """
    p = _p(core).prompts
    rows = p.versions()
    if m.get("n"):
        d = p.difference(int(m["n"]))
        return (d[:3000] or f"Nothing changed since version {m['n']}."), {}
    return ("\n".join(f"- {r['n']}: {_when(r['at'])} {r['note']}" + (f", {r['score']['routing']:.1%} right" if (r.get("score") or {}).get("routing") else "") for r in rows[-12:]) or "No versions yet."), {"versions": rows}


@SKILLS.add("prompt_back", r"(?:go|roll) (?:the |your )?prompts? back to version (?P<n>\d+)", r"(?:restore|use) prompt version (?P<n2>\d+)")
def prompt_back(core: Any, text: str, m: dict) -> Any:
    """Put an old version of the prompts back.

    Say, for example: "roll the prompts back to version 2".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``n``.

    Returns:
        Any: A question first.
    """
    p, n = _p(core).prompts, int(m.get("n") or m.get("n2") or 0)
    if not m.get("sure"):
        p.difference(n)
        return confirm("prompt_back", {"n": str(n)}, f"This puts version {n} of my prompts back. The current one is saved first.", f"go back to prompt version {n}")
    files = p.back(n)
    return (f"Version {n} is back ({listed(files)}). Restart me to use all of it." if files else f"The prompts are already as in version {n}."), {"files": files}


@SKILLS.add("repair_propose", r"(?:look for|find|show me) (?:bugs|errors|faults) in your(?:self| (?:own )?code)", r"(?:repair|fix) (?:yourself|your (?:own )?(?:code|bugs|errors))")
def repair_propose(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Show faults from the log and try to repair the most common one in a copy.

    Say, for example: "find bugs in your code".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The faults and the job.
    """
    from core import self_patch
    p = _p(core)
    logs = sorted((p.root / "logs").glob("*.log"), key=lambda f: f.stat().st_mtime) if (p.root / "logs").is_dir() else []
    rows = self_patch.faults(logs[-1]) if logs else []
    if not rows:
        return "My log holds no faults in my own code.", {"faults": []}
    said = "\n".join(f"- {r['error'][:120]} in {r['file']} line {r['line']} ({plural(r['count'], 'time')})" for r in rows)
    if not re.search(r"\b(?:repair|fix)\b", text, re.I):
        return said + "\nSay \"repair yourself\" and I'll try the first one in a copy and run the tests there.", {"faults": rows}

    def work(step: Any) -> dict:
        """Ask for a repair and test it.

        Args:
            step (Any): The job.

        Returns:
            dict: What came of it.
        """
        r = self_patch.propose(p.root.resolve(), step.data["fault"], lambda q: p.models.ask(q, fmt="json", hard=True, timeout=240))
        return {**r, "say": f"I have a repair for {r['file']} that passes all tests: {r['why']} Say \"apply repair {r['id']}\"." if r["ok"] else f"I couldn't repair {step.data['fault']['file']}: {r['why']}."}
    p.jobs.kind("repair", work)
    n = p.jobs.add("repair", f"repair {rows[0]['file']}", tries=1, once="repair", fault=rows[0])
    return f"{said}\nI'm working on the first one in a copy (job {n}). Nothing changes until the tests pass and you say so.", {"faults": rows, "job": n}


@SKILLS.add("repair_apply", r"apply (?:the )?repair (?P<n>[\d-]+)")
def repair_apply(core: Any, text: str, m: dict) -> Any:
    """Put a tested repair in place.

    Say, for example: "apply the repair 3".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``n``.

    Returns:
        Any: The change with a question first.
    """
    import json

    from core import self_patch
    if remote_origin():
        raise ValueError("I only change my own code when you ask on this computer")
    p, n = _p(core), Path(m.get("n") or "").name
    if m.get("sure"):
        f = self_patch.apply(p.root, n)
        p.ledger.write("repair_apply", who="owner", allowed="yes", outcome=f"changed {f}")
        return f"{f} is repaired; the old file is kept in data/hecate/repairs. Restart me to use it.", {"file": f}
    f = p.root / "data/hecate/repairs" / f"{n}.json"
    if not f.exists():
        raise ValueError("There is no such repair")
    r = json.loads(f.read_text(encoding="utf-8"))
    return confirm("repair_apply", {"n": n}, f"{r['why']}\nIn {r['file']}, instead of\n{r['old'][:900]}\nthere will be\n{r['new'][:900]}\n", f"repair {r['file']}")
