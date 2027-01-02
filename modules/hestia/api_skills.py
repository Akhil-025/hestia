"""
modules/hestia/api_skills.py

Which services Hestia is connected to, how to get a key, a test of the keys, and questions to the free models on the internet.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from core import api_hub as hub
from core.api_catalogue import GROUPS, SERVICES, owners
from core.skills import Skills, confirm, listed, plural

SKILLS = Skills("hestia")


@SKILLS.add("api_status", r"(?:which|what) (?:api|apis|api keys|services|integrations|web services) (?:do (?:you|i) (?:have|use)|are (?:you )?(?:connected|there|set up|working))(?: to)?", r"(?:show |list )?(?:my |all |your )?(?:api keys|apis|integrations|connected services|api status)", r"(?:which|what) (?:api )?keys (?:are|am i) missing",
            r"(?:which|what) (?:apis?|services|integrations|web services) (?:does|do|has|belong to) (?P<g>hestia|mnemosyne|athena|iris|hermes|chronos|hephaestus|prometheus|pluto|apollo|artemis|dionysus|ares|metis|orpheus|oracle|tethys|aeolus|charon|soteria|demeter)(?: (?:use|have|got))?")
def api_status(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """What works, what is connected and what still waits for a key.

    Say, for example: "show my api keys".

    Args:
        core (Any): Hestia.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The overview, without any key.
    """
    rows = hub.overview()
    if m.get("g"):
        god = m["g"].lower()
        mine = [r for r in rows if god in owners(hub.service(r["id"]))]
        if not mine:
            return f"{god.capitalize()} needs no service on the internet; everything is done on this laptop.", {"services": []}
        return f"{god.capitalize()} uses {plural(len(mine), 'service')}:\n" + "\n".join(f"- {r['name']}: {r['does'][0].lower() + r['does'][1:]} ({r['state']})" for r in mine), {"services": mine}
    by = lambda state: [r for r in rows if r["state"] == state]                       # noqa: E731
    lines = [f"{plural(len(by('works without a key')), 'service')} work without a key, {len(by('connected'))} are connected with yours, {len(by('no key'))} wait for a free key."]
    if by("connected"):
        lines.append("Connected: " + listed([r["name"] for r in by("connected")]) + ".")
    for g in GROUPS:
        names = [r["name"] for r in by("no key") if r["group"] == g]
        if names:
            lines.append(f"- {g}, waiting: {', '.join(names)}")
    if by("off"):
        lines.append("Switched off: " + listed([r["name"] for r in by("off")]) + ".")
    near = [r for r in rows if r["per_day"] and r["used"] >= 0.8 * r["per_day"]]
    if near:
        lines.append("Almost used up today: " + listed([f"{r['name']} ({r['used']} of {r['per_day']})" for r in near]) + ".")
    lines.append("The most useful to start with: Groq, TinyFish, TMDB, Finnhub, CricketData and VirusTotal. \"How do I get a key for TMDB\" gives the steps; docs/API_KEYS.md has all of them.")
    return "\n".join(lines), {"services": rows}


@SKILLS.add("api_key_help", r"how (?:do|can) (?:i|we) (?:get|make|find|set up|add) (?:a |an |the |my )?(?:free )?(?:api )?key (?:for|from|of) (?P<s>.+)", r"(?:help me )?(?:set up|connect|add) (?:the )?(?P<s2>.+?) (?:api|api key|key)", r"what (?:do|can) (?:i|you) (?:use|need) (?:the )?(?P<s3>.+?) (?:api|key|api key) for")
def api_key_help(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """The steps to a key, what it is for and what it costs.

    Say, for example: "how do I get a key for TMDB".

    Args:
        core (Any): Hestia.
        text (str): The request.
        m (dict): ``s`` is the service.

    Returns:
        tuple[str, dict]: The steps.

    Raises:
        ValueError: When the service isn't known.
    """
    want = next((m[k] for k in ("s", "s2", "s3") if m.get(k)), "")
    s = hub.find(want)
    if not s:
        raise ValueError(f"I don't use a service called {want}" if want else "For which service? \"Show my api keys\" lists them")
    if s.auth in ("none", "local") and not s.env:
        return f"{s.name} needs no key. It is for: {s.does[0].lower() + s.does[1:]}." + (" " + " ".join(s.steps) if s.steps else "") + (f" Try \"{s.say}\"." if s.say else ""), {"service": s.id}
    lines = [f"{s.name}: {s.does}.", f"1. Open {s.site}"]
    lines += [f"{i}. {t}" for i, t in enumerate(s.steps, 2)]
    n = len(s.steps) + 2
    lines.append(f"{n}. In Hestia's folder run: python scripts/api_keys.py set {' '.join(s.env)}")
    lines.append(f"{n + 1}. Restart me, then say \"test my api keys\".")
    lines.append((f"Free: {s.limit}. " if s.limit else "") + f"It gets to see {s.gets}." + (f" {s.note}" if s.note else ""))
    lines.append("Never type a key here in the chat; it would stay in the history.")
    return "\n".join(lines), {"service": s.id, "env": list(s.env), "site": s.site}


@SKILLS.add("api_test", r"(?:test|check|try) (?:all )?(?:my |the )?(?:api keys?|apis|integrations|connected services)", r"(?:do|are) (?:my |all )?(?:api keys|apis) (?:work|working|valid)", r"(?:test|check) (?:the )?(?P<s>.+?) (?:api|key|api key)")
def api_test(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Ask every connected service one small thing.

    Say, for example: "test my api keys".

    Args:
        core (Any): Hestia.
        text (str): The request.
        m (dict): ``s`` is one service.

    Returns:
        tuple[str, dict]: What works and what doesn't.

    Raises:
        ValueError: When the service isn't known or no key is there.
    """
    if m.get("s") and not re.fullmatch(r"(?:my|the|all)?\s*", m["s"]):
        s = hub.find(m["s"])
        if not s:
            raise ValueError(f"I don't use a service called {m['s']}")
        todo = [s]
    else:
        todo = [s for s in SERVICES if s.env and any(hub.key(e) for e in s.env) and (s.probe or s.auth != "key")]
    if not todo:
        raise ValueError("There is no key to test yet. \"Show my api keys\" says which ones are worth having")
    with ThreadPoolExecutor(max_workers=8) as pool:
        got = list(zip(todo, pool.map(lambda s: hub.test(s.id), todo)))
    fine, bad = [s.name for s, (ok, _) in got if ok], [(s, why) for s, (ok, why) in got if not ok]
    lines = [f"Working: {listed(fine)}."] if fine else []
    lines += [f"- {s.name}: {why}" for s, why in bad]
    return "\n".join(lines), {"working": fine, "failing": {s.id: why for s, why in bad}}


@SKILLS.add("ask_free_model", r"ask (?:the )?(?P<w>cloud|internet model|big model|groq|gemini|openrouter|mistral|nvidia|cloudflare|sambanova|cohere|hugging ?face)(?: model| ai)?(?: (?:to|about|for|if|whether))?\s*[:,]? (?P<q>.+)")
def ask_free_model(core: Any, text: str, m: dict) -> Any:
    """Put one question to a large free model on the internet. Hestia adds what she can calculate or look up, and checks the answer.

    Say, for example: "ask the cloud why bearings fail".

    Args:
        core (Any): Hestia.
        text (str): The request.
        m (dict): ``w`` is which, ``q`` the question.

    Returns:
        Any: The answer and who gave it; first a question when it holds something of yours.

    Raises:
        ValueError: When there is no question.
    """
    from core import aide, cloud_gate, free_models
    from core.redact import redact
    from core.request_origin import request_user, turn
    from modules.hestia.desk_skills import rules_for_chat
    said = m["q"] if m.get("sure") else re.sub(r"^ask (?:the )?(?:cloud|internet model|big model|groq|gemini|openrouter|mistral|nvidia|cloudflare|sambanova|cohere|hugging ?face)(?: model| ai)?\s*[:,]?\s*", "", text.strip(), flags=re.I)
    if not (m.get("q") or said):
        raise ValueError("What should I ask it?")
    said = re.sub(r"^(?:to|about) ", lambda x: "" if x[0].lower().startswith("to") else "Tell me about ", said, flags=re.I)
    if not m.get("sure") and (why := cloud_gate.stays(said)) and re.search(r"holds|about you|close to you|private", why):
        return confirm("ask_free_model", {"w": m.get("w", ""), "q": said}, f"That goes to a company on the internet, and {why}. I would send exactly this: \"{redact(said)}\".", "send that question to the cloud")
    got = aide.answer(said, only=free_models.named(m.get("w", "")), agreed=bool(m.get("sure")), rules=rules_for_chat(), most=1500, timeout=45.0, turn=turn(), asker=str(request_user() or ""))
    added = f" I added: {', '.join(got.helped)}." if got.helped else ""
    return f"{got.text}\n(From {got.who}.{added} {'Only your question was sent.' if not got.facts else 'Your question and these public facts were sent, nothing about you.'})", {"model": got.who, "helped": got.helped}


@SKILLS.add("cloud_switch", r"(?:switch|turn) (?:the )?cloud(?: (?:models?|ai))? (?P<s>on|off)", r"(?:switch|turn) (?P<s2>on|off) (?:the )?cloud(?: (?:models?|ai))?", r"(?P<stay>keep everything on (?:this|my) (?:laptop|computer))")
def cloud_switch(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Stop every use of language models on the internet at once, or allow it again.

    Say, for example: "switch the cloud off".

    Args:
        core (Any): Hestia.
        text (str): The request.
        m (dict): ``s`` is on or off.

    Returns:
        tuple[str, dict]: How it is now.
    """
    from core import free_models
    from core.book import book
    stop = bool(m.get("stay")) or (m.get("s") or m.get("s2") or "").lower() == "off"
    book("hestia").put("switch", "cloud", off=stop)
    if stop:
        return "The cloud is off. Every question and text is worked out on this computer now, which can be slower and simpler.", {"on": False}
    have = [hub.service(n).name for n in free_models.available()][:3]
    if not have:
        return "The cloud is allowed, but no service has a key yet, so everything stays here. Say \"how do I get a key for Groq\".", {"on": True, "services": []}
    own = "Questions about the world go there by themselves; what is about you stays here." if free_models.on() else "They are asked only when you say \"ask the cloud ...\", because models.free.enabled isn't on in the config."
    return f"The cloud is on: {', then '.join(have)}. {own}", {"on": True, "services": have}


@SKILLS.add("cloud_sent", r"what (?:did you|have you|has been|was) (?:send|sent) to the (?:cloud|internet models?)(?: (?:today|lately|so far))?", r"(?:show|list)(?: me)? what (?:went|goes) to the (?:cloud|internet models?)")
def cloud_sent(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """The latest texts that went to language models on the internet, word for word.

    Say, for example: "what did you send to the cloud".

    Args:
        core (Any): Hestia.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: Time, service and text of each.

    Raises:
        ValueError: When a guest asks, or a room full of people could hear it.
    """
    from core import cloud_gate
    from modules.hestia.joint_skills import _mine
    _mine()
    rows = cloud_gate.sent(10)
    if not rows:
        return "Nothing has gone to a language model on the internet.", {"sent": []}
    return "The latest, word for word:\n" + "\n".join(f"- {r['at']}, {r['to']}: \"{r['text'].partition(chr(10) + chr(10) + 'Answer in plain text')[0][:400]}\"" for r in rows) + "\nThe full list is in data/hecate/cloud_sent.jsonl.", {"sent": rows}
