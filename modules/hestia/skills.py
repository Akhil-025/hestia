"""
modules/hestia/skills.py

Hestia's own deeper abilities: the agent that works towards a goal with every module (``core/agent.py``).
"""
from __future__ import annotations

import re
from typing import Any

from core.skills import Skills
from modules.hestia import device_skills, platform_skills

SKILLS = Skills("hestia")
_GOAL = r"(?P<goal>\S+(?:\s+\S+){2,})"


#: One request that shows what each module is for.
_FIRST = {"core": "what needs my attention", "mnemosyne": "take a note: the pump sample is in drawer 3", "athena": "what do my papers say about membrane humidity", "iris": "find my photos of the beach",
          "hermes": "check my mail", "chronos": "remind me to call the bank tomorrow at 11", "hephaestus": "cantilever beam 2 m long with 5 kN at the tip, 50x100 mm steel", "prometheus": "what did wikipedia.org look like in 2010", "pluto": "how much did I spend this month",
          "apollo": "log my workout: 30 min run", "artemis": "what are the next steps on my goals", "dionysus": "recommend a movie for tonight", "ares": "red team my plan to switch jobs",
          "metis": "fix the grammar in this: ...", "orpheus": "write me a short poem about the monsoon", "oracle": "will I finish my thesis on time", "tethys": "why is my laptop so slow", "aeolus": "turn off the bedroom lights",
          "charon": "plan a trip to Goa from 3 to 8 January", "soteria": "check the security of my laptop", "demeter": "what can I cook for dinner"}


def _agent(core: Any) -> Any:
    """Find the agent, or say that it isn't running.

    Args:
        core (Any): Hestia's core module.

    Returns:
        Any: The agent.

    Raises:
        ValueError: If it isn't running.
    """
    a = getattr(core, "agent", None)
    if a is None:
        raise ValueError("The agent isn't running. It starts with Hestia itself")
    return a


@SKILLS.add("agent_run", rf"(?:agent|mission)\s*[:,]\s*{_GOAL}", rf"(?:figure out|work out for me|find out for me|get to the bottom of) (?!the (?:area|volume|stress)){_GOAL}",
            rf"(?:handle|sort out|take care of) this(?: for me)?\s*[:,]\s*{_GOAL}")
def run(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Work towards a goal.

    Say, for example: "figure out whether I can afford a Goa trip in January and still finish my
    thesis".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``goal``.

    Returns:
        tuple[str, dict]: The answer and what was done.
    """
    agent, goal = _agent(core), m.get("goal") or text
    if len(goal.split()) < 3:
        raise ValueError("Tell me the goal in a sentence, such as \"figure out whether I can afford a trip to Goa in January\"")
    w = agent.start(goal, wait=float(getattr(core, "agent_wait", 45.0)))
    if w.state == "working":
        return f"I'm working on it ({len(w.steps)} looked at so far) and will tell you when I'm done. \"How is the agent doing\" shows the steps.", {"state": "working"}
    return w.answer, {"state": w.state, "steps": [s.intent for s in w.steps], "plan_id": w.plan}


@SKILLS.add("agent_report", r"(?:show|tell) me how you (?:worked|figured) (?:that|it) out", r"how did you (?:work|figure) (?:that|it) out", r"how is the agent (?:doing|getting on)|(?:show )?(?:the )?agent (?:steps|status|report)")
def report(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """The steps of the latest goal.

    Say, for example: "show me how you worked that out".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The steps.
    """
    w = _agent(core).last
    if w is None:
        raise ValueError("The agent hasn't worked on anything since I started. Give it a goal: \"figure out whether I can afford a trip to Goa in January\"")
    return w.report() + ("\nStill working." if w.state == "working" else ""), {"state": w.state}


@SKILLS.add("agent_abilities", r"(?:which|what) (?:of your )?abilities (?:would|could|can) (?:you use|help)(?: me)? (?:to|for|with) (?P<goal>.+)", r"what could you use to (?P<goal>.+)")
def abilities(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """The abilities Hecate would pick for a goal.

    Say, for example: "which abilities would you use to plan a wedding" or "what can you do".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``goal``.

    Returns:
        tuple[str, dict]: The list.
    """
    if not m.get("goal") and not re.search(r"\b(?:for|to|with|about) (?!me\b|you\b|do\b)\w+", text, re.I):
        from core.abilities import catalogue
        groups = [g for g in catalogue() if g["abilities"]]
        return (f"{sum(len(g['abilities']) for g in groups)} things, for example:\n"
                + "\n".join(f"- {g['name']}: \"{_FIRST.get(g['key']) or g['abilities'][0]['say']}\"" for g in groups)
                + "\nThe Abilities page lists them all. Ask me in your own words; I ask before I change, send or delete anything."), {"groups": len(groups)}
    rows = _agent(core).toolbox.rank(m.get("goal") or text, 10)
    if not rows:
        raise ValueError("I have nothing that fits that")
    return "I would look at:\n" + "\n".join(f"- {r['module'].capitalize()}: \"{r['example']}\"" + ("" if r["risk"] == "READ" else " (asks you first)") for r in rows), {"abilities": rows}


SKILLS.items.update(device_skills.SKILLS.items)
SKILLS.items.update(platform_skills.SKILLS.items)
from modules.hestia import phone_data_skills  # noqa: E402

SKILLS.items.update(phone_data_skills.SKILLS.items)

from modules.hestia import api_skills, hearing_skills, mcp_skills, message_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(api_skills.SKILLS.items)
SKILLS.items.update(hearing_skills.SKILLS.items)
SKILLS.items.update(mcp_skills.SKILLS.items)
SKILLS.items.update(message_skills.SKILLS.items)

from modules.hestia import confirm_skills, desk_skills, joint_skills, project_skills  # noqa: E402  (before the team, whose phrases are wider)

SKILLS.items.update(confirm_skills.SKILLS.items)
SKILLS.items.update(desk_skills.SKILLS.items)
SKILLS.items.update(joint_skills.SKILLS.items)
SKILLS.items.update(project_skills.SKILLS.items)

from modules.hestia import team_skills  # noqa: E402  (last, because its phrases are the widest)

SKILLS.items.update(team_skills.SKILLS.items)
