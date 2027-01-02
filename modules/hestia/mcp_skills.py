"""
modules/hestia/mcp_skills.py

Your side of ``core/mcp``: which AI apps are connected, what they may read, and your yes or no to what they ask for.
"""
from __future__ import annotations

from typing import Any

from core.skills import Skills, confirm, plural

SKILLS = Skills("hestia")
_APPS = r"(?:the |my |other )?(?:ai |outside |connected )?(?:apps?|ais?|assistants?|clients?)"


def _service() -> Any:
    """The running service, for the owner only.

    Returns:
        Any: The service.

    Raises:
        ValueError: When a guest asks, or it is switched off.
    """
    from core.mcp import service as services
    from modules.hestia.joint_skills import _mine
    _mine()
    if services.service is None:
        raise ValueError("The door for other AI apps is closed. Set mcp_server.enabled to true in the config")
    return services.service


def _module(said: str) -> str:
    """The module that somebody means.

    Args:
        said (str): Such as "my calendar" or "chronos".

    Returns:
        str: The module.

    Raises:
        ValueError: When there is none.
    """
    from core.mcp.access import WORDS
    from modules.hecate.intent_registry import INTENT_MODULE_MAP
    w = said.strip(" .!?\"'").lower().removeprefix("my ").removeprefix("the ").strip()
    if w in set(INTENT_MODULE_MAP.values()):
        return w
    if w in WORDS:
        return WORDS[w]
    raise ValueError(f"I don't know which part \"{w}\" is. Say, for example: my calendar, my email, my money, my tasks, my notes, my health, or a module's name")


@SKILLS.add("mcp_access", rf"(?P<do>let|allow) {_APPS}(?: to)? (?P<how>read|see|calculate with|count with|change|write to|use) (?P<w>.+?)(?: please)?", rf"(?P<stop>stop|don't let|do not let|forbid) {_APPS}(?: from| to)? (?P<how2>reading|read|seeing|see|using|use|changing|change|calculating with) (?P<w2>.+?)", rf"close (?P<w3>.+?) (?:for|to) {_APPS}")
def mcp_access(core: Any, text: str, m: dict) -> Any:
    """Open or close a part of Hestia for the AI apps on this computer.

    Say, for example: "let AI apps read my calendar".

    Args:
        core (Any): Hestia.
        text (str): The request.
        m (dict): ``how`` is read, calculate with or change; ``w`` the part.

    Returns:
        Any: How it is now, or a question first when it is being opened.

    Raises:
        ValueError: When the part can't be opened.
    """
    from core.mcp.access import NEVER
    s = _service()
    part = _module(m.get("w") or m.get("w2") or m.get("w3") or "")
    how = (m.get("how") or m.get("how2") or "").lower()
    name = part.capitalize()
    if m.get("stop") or m.get("w3"):
        if "chang" in how:
            s.access.set(part, change=False)
            return f"AI apps may no longer ask for changes in {name}.", {"module": part, "change": False}
        s.access.set(part, level="closed", change=False)
        return f"{name} is closed for AI apps.", {"module": part, "level": "closed"}
    if part in NEVER:
        s.access.set(part)                                                                        # raises, with the reason
    if how in ("change", "write to"):
        if not m.get("sure"):
            return confirm("mcp_access", {"do": "let", "how": how, "w": part}, f"AI apps could then ask for changes in {name}. I would still ask you each time. Open it?", f"let AI apps ask for changes in {part}")
        s.access.set(part, change=True)
        return f"AI apps may now ask for changes in {name}. Each one waits for your \"approve request\" and its number.", {"module": part, "change": True}
    if how in ("calculate with", "count with"):
        s.access.set(part, level="sealed")
        return f"AI apps can now calculate with {name}. They get only yes or no, or how large a number is, at most 40 times a day.", {"module": part, "level": "sealed"}
    if not m.get("sure"):
        return confirm("mcp_access", {"do": "let", "how": "read", "w": part}, f"What {name} says would then go to the company behind each connected app. I hide names, contacts, places and numbers that I know, but not what it is about, such as amounts, "
                       f"titles or a name I never heard. \"Let AI apps calculate with {part}\" gives away less. Open it for reading?", f"let AI apps read {part}")
    s.access.set(part, level="masked")
    return f"AI apps can now read {name}, with private names and numbers hidden. To undo it, say \"close {part} for AI apps\".", {"module": part, "level": "masked"}


@SKILLS.add("mcp_apps", rf"(?:which|what) {_APPS} (?:are|is) connected(?: to you)?", rf"(?:show|list)(?: me)? {_APPS} (?:access|permissions?)", rf"what (?:can|may) {_APPS} (?:read|see|do|use)(?: of mine)?")
def mcp_apps(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Which AI apps are connected, and what is open for them.

    Say, for example: "which AI apps are connected".

    Args:
        core (Any): Hestia.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The apps and the open parts.
    """
    from core.mcp import clients
    from core.mcp.access import NEVER
    from modules.hecate.intent_registry import INTENT_MODULE_MAP
    s = _service()
    apps = clients.every()
    parts = [x for x in sorted(set(INTENT_MODULE_MAP.values())) if x not in NEVER]
    opened = {x: s.access.level(x) for x in parts if s.access.level(x) != "closed"}
    change = [x for x in parts if s.access.changes(x)]
    lines = [f"Connected: {', '.join(apps)}." if apps else "No app is connected. Run: python scripts/hestia_mcp.py --setup claude", "Open for all: calculators, prices, papers and web search."]
    lines += [f"{x.capitalize()}: {'they can read it, names hidden' if h == 'masked' else 'they can only calculate with it'}." for x, h in opened.items()]
    lines += [f"They may ask for changes in {', '.join(x.capitalize() for x in change)}."] if change else []
    return "\n".join(lines if opened or change else [*lines, "Everything of yours is closed."]), {"apps": list(apps), "open": opened, "change": change}


@SKILLS.add("mcp_waiting", rf"what (?:do|are) {_APPS} (?:want|waiting for|asking(?: for)?)", r"(?:show|list)(?: me)? (?:the )?(?:waiting |open )?requests(?: of (?:the )?(?:ai )?apps)?")
def mcp_waiting(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """What AI apps asked for and you didn't answer yet.

    Say, for example: "what are the AI apps waiting for".

    Args:
        core (Any): Hestia.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The requests with their numbers.
    """
    s = _service()
    s._tidy()
    rows = [w for w in s.waiting.values() if w.state == "waiting"]
    if not rows:
        return "No AI app is waiting for you.", {"waiting": []}
    return f"{plural(len(rows), 'request')}:\n" + "\n".join(f"{w.number}. {w.app.name} {'asks' if w.kind == 'question' else 'wants to do'}: {w.text[:300]}" for w in rows), {"waiting": [w.number for w in rows]}


@SKILLS.add("mcp_decide", r"(?P<do>approve|allow|accept|refuse|reject|deny|decline) (?:the )?(?:ai |app )?request (?:number )?(?P<n>\d+)")
def mcp_decide(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Say yes or no to what an AI app wants to do.

    Say, for example: "approve request 3".

    Args:
        core (Any): Hestia.
        text (str): The request.
        m (dict): ``do`` and ``n``, the number.

    Returns:
        tuple[str, dict]: What happened.
    """
    yes = m["do"].lower() in ("approve", "allow", "accept")
    return _service().decide(int(m["n"]), yes), {"request": int(m["n"]), "approved": yes}


@SKILLS.add("mcp_answer", r"answer (?:the )?(?:ai |app )?request (?:number )?(?P<n>\d+)(?: with)?\s*[:,]? (?P<a>.+)")
def mcp_answer(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Answer a question of an AI app.

    Say, for example: "answer request 4: the blue one".

    Args:
        core (Any): Hestia.
        text (str): The request.
        m (dict): ``n`` is the number, ``a`` your answer.

    Returns:
        tuple[str, dict]: That it was passed on.
    """
    return _service().decide(int(m["n"]), True, m["a"]), {"request": int(m["n"])}


@SKILLS.add("mcp_given", rf"what (?:did|have) (?:you (?:tell|told|give|given|send|sent)(?: to)? )?{_APPS}(?: (?:get|got|receive|received|see|seen|ask|asked))?(?: (?:from|of) (?:you|me))?(?: (?:today|lately))?", rf"(?:show|list)(?: me)? what {_APPS} (?:got|asked|saw)")
def mcp_given(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """What AI apps asked lately, and what they got, word for word.

    Say, for example: "show me what AI apps got".

    Args:
        core (Any): Hestia.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The latest ten.
    """
    from core.mcp.service import given
    _service()
    rows = given(10)
    if not rows:
        return "No AI app got anything yet.", {"given": []}
    return "The latest:\n" + "\n".join(f"- {r['at'][5:16]} {r['app']}, {r['tool']}: \"{r['asked'][:120]}\" got \"{' '.join(r['got'].split())[:160]}\"" for r in rows) + "\nAll of it is in data/mcp/given.jsonl.", {"given": rows}
