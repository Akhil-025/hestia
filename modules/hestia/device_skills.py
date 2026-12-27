"""
modules/hestia/device_skills.py

Your other devices in words: what they report, sending things between them, and errands for a computer that runs the
companion. The hub itself is ``core/devices.py``.

"My desktop" only means an errand when such a device is connected; otherwise the phrase is left to Tethys, Aeolus or
whoever else understands it (``core/device_words.py``).
"""
from __future__ import annotations

import re
import secrets
import time
from typing import Any, Optional

from core import device_words
from core.devices import Device, shown_code
from core import phone_actions
from core.request_origin import asker, remote_origin, request_user
from core.skills import Skills, listed, number, plural

SKILLS = Skills("hestia")

_KIND = "|".join(sorted(device_words.KINDS, key=len, reverse=True))
#: A device in words. Free names are checked against the connected devices.
_DEV = r"(?:my |the |our )?(?P<dev>[\w .()-]{1,40}?)"
_POWER = {"shut down": "shutdown", "shutdown": "shutdown", "switch off": "shutdown", "turn off": "shutdown", "power off": "shutdown", "restart": "restart", "reboot": "restart"}


def _is(m: dict) -> bool:
    """Whether the phrase names any device, connected or not.

    Args:
        m (dict): ``dev``.

    Returns:
        bool: True if so.
    """
    return device_words.is_device(m.get("dev", ""))


def _errand(m: dict) -> bool:
    """Whether the phrase names a connected device that carries out errands.

    Args:
        m (dict): ``dev``.

    Returns:
        bool: True if so.
    """
    return device_words.means(m.get("dev", ""), errand=True)


def _hub(core: Any) -> Any:
    """The device hub.

    Args:
        core (Any): Hestia's core module.

    Returns:
        Any: The device hub.

    Raises:
        ValueError: When it is off, or the asker may not use it.
    """
    hub = getattr(core, "devices", None)
    if hub is None:
        raise ValueError("The device hub isn't running. It needs the web page (webui.enabled) and devices.enabled in the config")
    if hub.limited(request_user()):
        raise ValueError("You have access to part of the house, not to these devices")
    return hub


def _one(hub: Any, words: str, companion: bool = False) -> Device:
    """The device some words mean.

    Args:
        hub (Any): The part that keeps the paired devices.
        words (str): The words.
        companion (bool): Whether it must run the companion. Defaults to ``False``.

    Returns:
        Device: The device.

    Raises:
        ValueError: When none fits or two do.
    """
    if len(words.split()) > 3 and not hub.match(words, companion):          # the whole request was passed, not a name
        words = device_words.named_in(words) or words
    hit = hub.match(words, companion)
    if not hit:
        have = [d.name for d in hub.devices() if d.companion or not companion]
        other = hub.match(words) if companion else []
        if other:
            raise ValueError(f"{other[0].name} doesn't run the companion, so I can't do that there. The Devices page shows how to add it")
        raise ValueError(f"No device called \"{device_words.plain(words)}\" is connected." + (f" I know {listed(have)}" if have else " Open Devices in the web page and choose \"Add a device\""))
    if len(hit) > 1 and any(d.companion for d in hit) and device_words.plain(words) in device_words.KINDS:
        hit = [d for d in hit if d.companion]            # the same phone's browser and app: the app can do more
    if len(hit) > 1:
        on = [d for d in hit if d.online(time.time())]
        if len(on) != 1:
            raise ValueError(f"Which one: {listed([d.name for d in hit])}?")
        hit = on
    return hit[0]


def _ago(t: float) -> str:
    """How long ago something was.

    Args:
        t (float): When.

    Returns:
        str: Such as "3 hours ago".
    """
    s = max(0, time.time() - t)
    return "just now" if s < 120 else f"{plural(round(s / 60), 'minute')} ago" if s < 5400 else f"{plural(round(s / 3600), 'hour')} ago" if s < 129600 else f"{plural(round(s / 86400), 'day')} ago"


def _done(d: Device, r: dict, words: str) -> tuple[str, dict]:
    """Say how an errand went.

    Args:
        d (Device): The device.
        r (dict): The hub's answer.
        words (str): What to say when it worked.

    Returns:
        tuple[str, dict]: The reply.

    Raises:
        ValueError: When it didn't.
    """
    if r["state"] == "done":
        return words, {"device": d.id}
    if r["state"] == "waiting":
        raise ValueError(f"{d.name} isn't answering (last seen {_ago(d.seen)}). It will still do it if it comes back within two minutes" if d.online(time.time()) else f"{d.name} is off or offline (last seen {_ago(d.seen)})")
    raise ValueError(f"{d.name} couldn't do that: {r['result'].get('text') or 'no reason given'}")


def _that(core: Any, what: str) -> str:
    """Turn "that" into my last answer, and leave everything else.

    Args:
        core (Any): Hestia's core module.
        what (str): The words.

    Returns:
        str: The text to send.

    Raises:
        ValueError: When there is no last answer.
    """
    if not re.fullmatch(r"(?:that|this|it|the (?:last )?(?:answer|reply|response)|your (?:last )?(?:answer|reply))", what.strip(), re.I):
        return re.sub(r"^(?:the )?(?:text|note|message|link|words?)(?: saying| that says| :|:)?\s+", "", what.strip(), flags=re.I).strip("\"“”")
    rows = core._memory.db.get_recent_interactions(1) if core._memory is not None else []
    if not rows or not rows[0].get("response"):
        raise ValueError("I have no last answer to send")
    return str(rows[0]["response"])


# -- the phone that asks ------
def _here(m: dict) -> bool:
    """Whether a phone asks that can do this itself.

    Args:
        m (dict): ``all``: the whole request.

    Returns:
        bool: True if so.
    """
    a = asker()
    return a is not None and bool(phone_actions.read_all(m.get("all", ""), a.can))


@SKILLS.add("phone_do", r"(?P<all>.{4,400})", check=_here)
def phone(core: Any, text: str, m: dict) -> Any:
    """Have the phone you speak to call, text, open, play, navigate or set something.

    Say, for example: "call mom".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``all``, or ``phone_ok`` after you said yes to a text; ``act`` for one of several.

    Returns:
        Any: What it is doing, or a question before a text goes out.
    """
    a = asker()
    if a is None:
        raise ValueError("I can only do that when you ask me on your phone")
    if m.get("phone_ok"):
        plan = getattr(core, "_phone_plan", None)
        core._phone_plan = None
        if not plan or plan["token"] != m["phone_ok"] or time.time() > plan["until"]:
            raise ValueError("That was too long ago. Ask me again")
        a.todo.append(plan["action"])
        return ("Sending it." if a.contacts and plan["action"]["do"] == "text" else "Tap send to send it."), {"phone": plan["action"]["do"]}
    acts = [] if m.get("act") else phone_actions.read_all(m.get("all") or text, a.can)
    if len(acts) > 1:
        done = [phone(core, text, {"act": x}) for x in acts]
        return " ".join(d[0] for d in done), {"phone": [x["do"] for x in acts]}
    act = m.get("act") or (acts[0] if acts else None)
    if act is None:
        raise ValueError("I can call, text, open an app, navigate, play something, or set an alarm or a timer on this phone. Tell me with the details, such as \"call Priya\"")
    if act["do"] in ("call", "text", "whatsapp"):
        name = act["who"]
        try:
            name, number = _hub(core).number_of(act["who"])
            act = {**phone_actions.with_number(act, number), "who": name}
        except ValueError:
            if not a.contacts:                           # the Android app looks the name up in the phone's own contacts
                raise
        if act["do"] != "call":
            core._phone_plan = {"token": secrets.token_hex(8), "action": act, "until": time.time() + 120}
            return {"response": f"{'WhatsApp' if act['do'] == 'whatsapp' else 'Text'} to {name}: \"{act['text']}\". Say yes to go ahead.", "data": {"status": "confirm"}, "confidence": 0.95,
                    "needs_confirmation": True, "confirm_intent": "phone_do", "confirm_entities": {"phone_ok": core._phone_plan["token"]}, "confirm_label": f"send that to {name}"}
        a.todo.append(act)
        return f"Calling {name}.", {"phone": "call"}
    a.todo.append(act)
    clock = f"{act.get('hour', 0) % 12 or 12}:{act.get('minute', 0):02d} {'am' if act.get('hour', 0) < 12 else 'pm'}"
    said = {"navigate": f"Showing the way to {act.get('to')}.", "torch": f"Torch {'on' if act.get('on') else 'off'}.", "camera": "Here's the camera.", "alarm": f"Alarm set for {clock}.",
            "timer": f"Timer set for {_span(act.get('seconds', 0))}.", "volume": f"Volume at {act['level']}%." if "level" in act else "Louder." if act.get("step") == 1 else "Quieter.",
            "play": f"Playing {act.get('what')}.", "open": f"Opening {act.get('app')}."}[act["do"]]
    return said, {"phone": act["do"]}


def _span(seconds: int) -> str:
    """A length of time in words.

    Args:
        seconds (int): How many seconds.

    Returns:
        str: Such as "1 hour and 5 minutes".
    """
    return listed([plural(n, w) for n, w in ((seconds // 3600, "hour"), (seconds % 3600 // 60, "minute"), (seconds % 60, "second")) if n])


@SKILLS.add("phone_number", r"(?:save |remember |add )?(?P<name>[^\W\d][\w .-]{0,40}?)(?:'s|’s) (?:phone |mobile )?number is (?P<number>\+?[\d ()-]{5,20})", r"save (?P<number2>\+?[\d ()-]{5,20}) as (?P<name2>[\w .-]{1,40})", r"what(?:'s| is) (?P<who>[^\W\d][\w .-]{0,40}?)(?:'s|’s) (?:phone |mobile )number")
def number_of(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Keep or look up someone's phone number.

    Say, for example: "priya's number is 9876543210".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``name`` and ``number``, or ``who``.

    Returns:
        tuple[str, dict]: What is kept.
    """
    hub = _hub(core)
    name, num = m.get("name") or m.get("name2"), m.get("number") or m.get("number2")
    if name and num:
        if not hub.save_contact(name, num):
            raise ValueError("That doesn't look like a phone number")
        return f"Saved {name}'s number. On your phone, say \"call {name}\".", {}
    full, num = hub.number_of(m.get("who") or name or "")
    return f"{full}: {num}", {}


# -- looking --------------------------------------------------------------------------------------------------------
@SKILLS.add("device_list", r"(?:list|show|show me|what are|which are)(?: all)?(?: of)? my (?:connected |other |linked )?(?:devices|gadgets)", r"(?:which|what) (?:of my )?devices (?:are|do you have) connected(?: to you)?",
            r"(?:which|what) devices (?:do I have|are you connected to|can you (?:see|reach))", r"my (?:connected )?devices")
def devices(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Every device and how it is.

    Say, for example: "list my devices".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The list.
    """
    hub, now = _hub(core), time.time()
    rows = hub.devices()
    if not rows:
        return "No other device is connected yet. Open Devices in the web page and choose \"Add a device\"; your phone is a good start.", {"devices": []}
    out = []
    for d in rows:
        i = d.info
        bits = ["online" if d.online(now) else f"last seen {_ago(d.seen)}"]
        if i.get("battery") is not None:
            bits.append(f"{i['battery']:.0f}%{' and charging' if i.get('charging') else ''}")
        if i.get("disk_free_gb") is not None:
            bits.append(f"{i['disk_free_gb']:.0f} GB free")
        out.append(f"- {d.name} ({'TV' if d.kind == 'tv' else d.kind if d.kind != 'other' else 'device'}{', companion' if d.companion else ''}): {', '.join(bits)}")
    return "\n".join(out), {"devices": [d.public(now) for d in rows]}


@SKILLS.add("device_status", rf"(?:how much|what(?:'s| is)(?: the)?) (?P<what>battery|charge|power)(?: level| percentage)?(?: left)?(?: (?:does|has|do) {_DEV} (?:have|got)(?: left)?| (?:is left )?(?:on|of|in) {_DEV.replace('dev', 'dev2')})",
            rf"(?:what(?:'s| is) )?{_DEV}(?:'s|’s)? (?P<what2>battery|charge)(?: level| status| percentage)?", rf"(?P<what5>battery|charge)(?: level)? (?:on|of) {_DEV}", rf"how much (?P<what3>space|storage|disk)(?: is| do I have)?(?: left| free)? (?:on|in) {_DEV}",
            rf"is {_DEV} (?P<what4>online|on|awake|connected|charging|reachable)", rf"(?:what(?:'s| is) the )?status of {_DEV}", rf"how is {_DEV} doing", rf"when (?:was|did) {_DEV} (?:last )?(?:seen|online|connected|report)(?: last)?",
            check=lambda m: device_words.means(m.get("dev") or m.get("dev2") or ""))
def status(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """What one device last reported.

    Say, for example: "how much battery does my phone have".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``dev`` and what you asked about.

    Returns:
        tuple[str, dict]: The answer.
    """
    d = _one(_hub(core), m.get("dev") or m.get("dev2") or m.get("device") or text)
    i, what = d.info, (m.get("what") or m.get("what2") or m.get("what3") or m.get("what4") or m.get("what5") or "").lower()
    seen = "online now" if d.online(time.time()) else f"last seen {_ago(d.seen)}"
    when = "" if time.time() - float(i.get("reported") or 0) < 900 else f", as of {_ago(float(i.get('reported') or d.seen))}"
    charge = f"{i['battery']:.0f}%{', charging' if i.get('charging') else ''}" if i.get("battery") is not None else ""
    if what in ("battery", "charge", "power", "charging"):
        if not charge:
            raise ValueError(f"{d.name} doesn't report its battery" + (". A browser on iPhone or iPad can't; a Shortcuts automation can (Devices page)" if d.kind in ("phone", "tablet") else ""))
        return f"{d.name} is at {charge}{when}.", {"battery": i["battery"]}
    if what in ("space", "storage", "disk"):
        if i.get("disk_free_gb") is None:
            raise ValueError(f"{d.name} doesn't report its storage. The companion program does")
        return f"{d.name} has {i['disk_free_gb']:.0f} of {i.get('disk_total_gb', 0):.0f} GB free{when}.", {"free_gb": i["disk_free_gb"]}
    if what:
        return f"{d.name} is {seen}.", {"online": d.online(time.time())}
    more = [x for x in (charge and f"battery {charge}", i.get("disk_free_gb") is not None and f"{i['disk_free_gb']:.0f} GB free", i.get("files") and f"{i['files']:.0f} files I can search", i.get("os")) if x]
    return f"{d.name} is {seen}" + (f": {', '.join(more)}" if more else "") + ".", {"device": d.public(time.time())}


@SKILLS.add("device_where", rf"where(?:'s| is| did I (?:leave|put)| have I (?:left|put)) {_DEV}", rf"(?:locate|track) {_DEV}", rf"(?:what(?:'s| is) the )?location of {_DEV}", check=_is)
def where(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Where a device was last.

    Say, for example: "where is my phone".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``dev``.

    Returns:
        tuple[str, dict]: The place and a map link.
    """
    hub = _hub(core)
    d = _one(hub, m.get("dev") or m.get("device") or text)
    at = d.info.get("location")
    can = "Say \"ring my " + d.kind + "\" to hear it." if d.push or d.companion else ""
    if not at:
        raise ValueError(f"{d.name} hasn't sent me its place. It was {'online just now' if d.online(time.time()) else 'last seen ' + _ago(d.seen)}. {can}".strip())
    link = f"https://www.openstreetmap.org/?mlat={at['lat']}&mlon={at['lon']}#map=17/{at['lat']}/{at['lon']}"
    near = f", within {at['accuracy']:.0f} m" if at.get("accuracy") else ""
    return f"{d.name} was here {_ago(at['at'])}{near}: {link}" + (f"\n{can}" if can else ""), {"location": at}


@SKILLS.add("device_find_file", rf"(?:find|search for|look for|do I have) (?:the |my |a )?(?P<file>.+?) on (?:(?P<all>any|all|one) of my (?:computers|devices|machines|laptops)|{_DEV})", rf"where is (?:the |my )?(?P<file2>.+?) (?:file|document) saved",
            rf"(?:which|what) (?:of my )?(?:computers?|devices?|machines?) (?:has|have|is) (?:the |my )?(?P<file3>.+?)(?: on it)?",
            check=lambda m: bool(m.get("all") or m.get("file2") or m.get("file3")) or device_words.means(m.get("dev", ""), errand=True))
def find_file(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Search the file names of your computers, also of those that are off.

    Say, for example: "find the thesis pdf on any of my computers".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``file`` and ``dev``.

    Returns:
        tuple[str, dict]: The best matches.
    """
    hub = _hub(core)
    words = m.get("file") or m.get("file2") or m.get("file3") or m.get("name") or ""
    only = _one(hub, m["dev"], True) if m.get("dev") else None
    if not any(d.companion for d in hub.devices()):
        raise ValueError("No computer shares its files with me yet. The Devices page shows how to add the companion program")
    rows, names = hub.find_files(words, only.id if only else "", 6), {d.id: d for d in hub.devices()}
    if not rows:
        raise ValueError(f"I found no file called \"{words}\"" + (f" on {only.name}" if only else " on any of your computers"))
    lines = [f"- {f['name']} on {names[f['device']].name}: {f['path']} ({f['size'] / 1e6:.1f} MB, changed {_ago(f['changed'])})" for f in rows if f["device"] in names]
    return "\n".join(lines) + f"\nSay \"get {rows[0]['name']} from {names[rows[0]['device']].name}\" and I'll fetch it.", {"files": rows}


# -- passing things on ------------------------------------------------------------------------------------------------
@SKILLS.add("device_get_file", rf"(?:get|fetch|bring|grab|copy|download|send)(?: me)? (?:the |my )?(?P<file>.+?) from {_DEV}(?: to (?:my |the )?(?P<to>[\w .()-]{{1,40}}?))?",
            check=lambda m: device_words.means(m.get("dev", ""), errand=True) and (not m.get("to") or device_words.means(m["to"])) and "clipboard" not in m.get("file", "").lower())
def get_file(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Fetch a file from a computer, and pass it on if you say where to.

    Say, for example: "get thesis.pdf from my desktop".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``file``, ``dev`` and ``to``.

    Returns:
        tuple[str, dict]: Where it is now.
    """
    from core.device_web import deliver
    hub = _hub(core)
    d = _one(hub, m.get("dev") or m.get("device") or "", True)
    rows = hub.find_files(m.get("file") or m.get("name") or "", d.id, 4)
    if not rows:
        raise ValueError(f"I found no file called \"{m.get('file') or m.get('name')}\" on {d.name}")
    same = [f for f in rows if f["name"].lower() == rows[0]["name"].lower()]
    if len(rows) > 1 and len(same) == 1 and rows[0]["name"].lower() != (m.get("file") or "").lower() and not re.search(r"\b(?:latest|newest|last)\b", text, re.I) and rows[1]["name"].rsplit(".", 1)[-1] == rows[0]["name"].rsplit(".", 1)[-1]:
        raise ValueError(f"{d.name} has {listed([f['name'] for f in rows])}. Which one? Say its full name")
    r = hub.ask(d, "fetch", {"path": rows[0]["path"], "anyway": bool(re.search(r"\banyway\b", text, re.I))}, wait=300 if rows[0]["size"] > 5e7 else 60)
    _done(d, r, "")
    num, name = int(r["result"]["id"]), r["result"]["name"]
    if m.get("to"):
        to = _one(hub, m["to"])
        item = next((x for x in hub.drops() if x["id"] == num), None)
        how = deliver(hub, to, item) if item else "shelf"
        return f"{name} is {'on ' + to.name if how == 'there' else 'on the shelf, and ' + to.name + ' has a notification' if how == 'told' else 'on the shelf on the Devices page'}.", {"file": num}
    return f"I have {name} from {d.name}: it's on the shelf on the Devices page, at /api/drops/{num}/file.", {"file": num}


@SKILLS.add("device_screen", rf"(?:show me|let me see|get a (?:picture|screenshot) of|what(?:'s| is) on) (?:the screen (?:of|on) {_DEV}|{_DEV.replace('dev', 'dev2')}(?:'s)? screen)", check=lambda m: device_words.means(m.get("dev") or m.get("dev2") or "", errand=True))
def device_screen(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """A picture of a computer's screen, if the person there agrees.

    Say, for example: "show me my desktop's screen".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``dev``.

    Returns:
        tuple[str, dict]: Where the picture is.
    """
    hub = _hub(core)
    d = _one(hub, m.get("dev") or m.get("dev2") or m.get("device") or "", True)
    r = hub.ask(d, "screen", {}, wait=50)
    _done(d, r, "")
    num = int(r["result"]["id"])
    return f"The picture of {d.name}'s screen is on the shelf on the Devices page, at /api/drops/{num}/file.", {"file": num}


@SKILLS.add("device_abilities", r"what can (?:my|all my) (?:computers|devices|machines) do", r"which (?:of my )?(?:computers?|devices?|machines?) (?:has|have|can run|is best for|is the (?:fastest|strongest)) ?(?P<w>.*)", r"(?:how (?:warm|hot|healthy) are|check the health of) (?:my |all my )?(?:computers|devices|machines)")
def device_abilities(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Processor, memory, graphics card, models, temperature and connection of each of your computers.

    Say, for example: "what can my computers do".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``w``, what you look for.

    Returns:
        tuple[str, dict]: One line for each.

    Raises:
        ValueError: When none has what you look for.
    """
    from core.platform_web import registry
    here = core.platform.resources.now() if getattr(core, "platform", None) is not None else {}
    card = here.get("gpu") or {}
    import os
    rows = registry(getattr(core, "devices", None), {"cores": os.cpu_count(), "free_ram_gb": here.get("free_ram_gb"), "cpu_load": here.get("cpu"), "gpu": card.get("name"), "gpu_gb": card.get("total_gb"), "temperature": here.get("celsius"), "disk_free_gb": here.get("free_disk_gb")})
    w = (m.get("w") or "").lower()
    if re.search(r"gpu|graphics|cuda", w):
        rows = [r for r in rows if r.get("gpu")]
    elif re.search(r"model|ollama|llm", w):
        rows = [r for r in rows if r.get("models")]
    elif re.search(r"space|disk|storage", w):
        rows = sorted((r for r in rows if r.get("disk_free_gb")), key=lambda r: -r["disk_free_gb"])
    elif re.search(r"best|fast|strong|heavy|simulat|train", w + text.lower()):
        rows = sorted(rows, key=lambda r: (-bool(r["online"]), -(r.get("gpu_gb") or 0), -(r.get("cores") or 0)))
    if not rows:
        raise ValueError("None of your computers reports that. A computer tells me about itself once the companion program runs there")
    out = []
    for r in rows:
        f = [f"{r['cores']} cores" if r.get("cores") else "", f"{r['ram_gb']:g} GB memory" if r.get("ram_gb") else f"{r['free_ram_gb']:g} GB memory free" if r.get("free_ram_gb") else "", r["gpu"] + (f" with {r['gpu_gb']:g} GB" if r.get("gpu_gb") else "") if r.get("gpu") else "", f"models {listed(r['models'][:4])}" if r.get("models") else "",
             f"{r['disk_free_gb']:g} GB disk free" if r.get("disk_free_gb") else "", f"{r['temperature']:.0f} °C{', hot' if r['temperature'] > 85 else ''}" if r.get("temperature") else "", f"processor {r['cpu_load']:.0f}% busy" if r.get("cpu_load") is not None else "", f"answers in {r['latency_ms']:.0f} ms" if r.get("latency_ms") else "", "metered connection" if r.get("network") == "metered" else "", f"battery {r['battery']:.0f}%" if r.get("battery") is not None else ""]
        out.append(f"- {r['name']}{'' if r['online'] else ' (off)'}: {', '.join(x for x in f if x) or 'no details'}")
    return "\n".join(out), {"devices": rows}


@SKILLS.add("device_send", rf"(?:send|push|beam|pass|share) (?P<what>.+?) (?:to|with|on) {_DEV}", rf"(?:notify|tell|message) {_DEV.replace('dev', 'dev3')} (?:that |to |saying |:\s*)?(?P<what2>.+)",
            r"(?:send|tell|notify|broadcast)(?: to)? (?P<all>all my devices|every device|everything|all devices)(?: that|:)? (?P<what3>.+)", r"(?:send|broadcast) (?P<what4>.+?) to (?P<all2>all my devices|every device|all devices)",
            check=lambda m: bool(m.get("all") or m.get("all2")) or (bool(m.get("dev")) and _is(m)) or bool(m.get("dev3") and device_words.is_device(m["dev3"])))
def send(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Send a text, a link, my last answer or what is on another clipboard to a device.

    Say, for example: "send that to my phone".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``what`` and ``dev``.

    Returns:
        tuple[str, dict]: How it got there.
    """
    from core.device_web import deliver
    hub = _hub(core)
    what = m.get("what") or m.get("what2") or m.get("what3") or m.get("what4") or m.get("message") or ""
    if m.get("all") or m.get("all2"):
        item = hub.drop("hestia", text=_that(core, what))
        got = hub.notify(item["text"], urgent=True)
        hub.show(item["text"], kind="alert", seconds=90)
        return (f"Sent to {listed(got)}." if got else "It's on the shelf on the Devices page. No device has notifications turned on yet."), {"devices": got}
    d = _one(hub, m.get("dev") or m.get("dev3") or m.get("device") or "")
    f = re.fullmatch(r"(?:the |my )?(.+?) from (?:my |the )?(.+)", what)
    if f and device_words.means(f[2], errand=True) and "clipboard" not in f[1]:
        return get_file(core, text, {"file": f[1], "dev": f[2], "to": m.get("dev") or ""})
    c = re.fullmatch(r"(?:the |my )?(?:(.+?)(?:'s|’s) clipboard|clipboard (?:of|from|on) (?:my |the )?(.+))", what, re.I)
    if c:
        src = _one(hub, c[1] or c[2], True)
        r = hub.ask(src, "clipboard_get")
        _done(src, r, "")
        what = str(r["result"].get("clipboard") or "")
        if not what.strip():
            raise ValueError(f"The clipboard of {src.name} is empty")
        if d.companion:
            return _done(d, hub.ask(d, "clipboard_set", {"text": what}), f"Copied from {src.name}; you can paste it on {d.name}.")
    else:
        what = _that(core, what)
    item = hub.drop("hestia", target=d.id, text=what)
    how = deliver(hub, d, item)
    return {"there": f"It's on {d.name}.", "told": f"Sent to {d.name}."}.get(how, f"I put it on the shelf for {d.name}. It doesn't have notifications turned on, or it's off, so open Devices there to see it."), {"item": item["id"], "how": how}


@SKILLS.add("device_show", rf"(?:show|put|display|cast)(?: me)? (?P<what>.+?) (?:on|to) (?:my |the )?(?P<dev>[\w .()-]{{1,40}}?)", rf"(?:clear|empty|clean) {_DEV}(?: screen)?",
            check=lambda m: any(k == "tv" and (n == device_words.plain(m.get("dev", "")) or device_words.KINDS.get(device_words.plain(m.get("dev", ""))) == "tv") for n, k, _ in device_words.connected()))
def show(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Put an answer, a text or a link on the TV page.

    Say, for example: "show my agenda on the tv".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``what`` and ``dev``.

    Returns:
        tuple[str, dict]: Whether it is on.
    """
    hub = _hub(core)
    d = _one(hub, m.get("dev") or "tv")
    what = m.get("what") or m.get("message") or ""
    if not what:
        hub.show("", screen=d.id, seconds=0)
        return f"{d.name} is clear.", {}
    title, said = "", ""
    agent = getattr(core, "agent", None)
    if re.fullmatch(r"https?://\S+", what):
        said = what
    elif re.match(r"(?:that|this|it|the (?:last )?answer|your (?:last )?answer)$", what, re.I):
        said = _that(core, what)
    elif agent is not None and not re.match(r"[\"“]|(?:the )?(?:text|words|message)\b", what, re.I):
        said, title = agent.look(f"show {what}"), what[:1].upper() + what[1:]
    if not said:
        said, title = _that(core, what), ""
    on = hub.show(said, screen=d.id, title=re.sub(r"^My\b", "Your", title), kind="link" if said.startswith("http") else "card", seconds=900)
    return (f"It's on {d.name}." if on else f"{d.name} isn't showing Hestia's TV page right now. It will be there if you open it in the next 15 minutes."), {"shown": bool(on)}


@SKILLS.add("device_ring", rf"(?:ring|call out on|buzz|beep|ping) {_DEV}", rf"make {_DEV} (?:ring|beep|buzz|make (?:a )?(?:noise|sound))", rf"(?:help me )?find {_DEV}", rf"I (?:can't|cannot|can’t) find {_DEV}", rf"I(?:'ve|’ve| have)? lost {_DEV}", check=_is)
def ring(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Make a device heard.

    Say, for example: "ring my phone".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``dev``.

    Returns:
        tuple[str, dict]: What it does now.
    """
    hub = _hub(core)
    d = _one(hub, m.get("dev") or m.get("device") or text)
    if d.companion:
        return _done(d, hub.ask(d, "ring", {"text": "Hestia is looking for this device"}), f"{d.name} is ringing for ten seconds.")
    if hub.notify("Here I am. Tap to stop.", title="Hestia is looking for this device", only=d, ring=True):
        return f"I sent {d.name} an alert. It makes the sound of a notification, so in silent mode it only shows.", {"device": d.id}
    at = d.info.get("location")
    raise ValueError(f"I can't make {d.name} heard: it has no notifications turned on." + (f" It was last at {at['lat']}, {at['lon']}, {_ago(at['at'])}" if at else ""))


# -- errands ------------------------------------------------------------------------------------------------------------
@SKILLS.add("device_open", rf"open (?P<url>(?:https?://)?[\w-]+(?:\.[\w-]+)+(?:[/?#]\S*)?|that link|the link) (?:on|in) {_DEV}", check=_is)
def open_link(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Open a web page on another device.

    Say, for example: "open youtube.com on my desktop".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``url`` and ``dev``.

    Returns:
        tuple[str, dict]: Whether it opened.
    """
    from core.device_web import deliver
    hub, url = _hub(core), m.get("url") or ""
    if url.lower() in ("that link", "the link"):
        found = re.search(r"https?://[^\s)>\]]+", _that(core, "that"))
        if not found:
            raise ValueError("My last answer has no link in it")
        url = found[0]
    url = url if re.match(r"https?://", url, re.I) else "https://" + url
    d = _one(hub, m.get("dev") or m.get("device") or "")
    if d.companion:
        return _done(d, hub.ask(d, "open", {"url": url}), f"Opened on {d.name}.")
    how = deliver(hub, d, hub.drop("hestia", target=d.id, text=url))
    return {"there": f"The link is on {d.name}; press OK on the remote to open it.", "told": f"Sent to {d.name}; tap the notification to open it."}.get(how, f"It's on the shelf for {d.name}. Turn on notifications there and next time a tap opens it."), {"how": how}


@SKILLS.add("device_control", rf"(?P<do>lock|shut ?down|switch off|turn off|power off|restart|reboot|sleep|mute|unmute) {_DEV}", rf"put {_DEV} to (?P<do2>sleep)", rf"(?P<do3>play|resume|pause|stop|skip|next|previous)(?: the)?(?: music| song| track| video| playback)? on {_DEV}",
            rf"(?:set|turn|change)(?: the)? volume (?:to |at )?(?P<level>\d{{1,3}})\s*(?:%|percent)? on {_DEV}", rf"(?:set|turn) {_DEV}(?:'s|’s)? volume to (?P<level2>\d{{1,3}})\s*(?:%|percent)?", rf"say (?P<say>.+?) (?:on|through|from) {_DEV}", check=_errand)
def control(core: Any, text: str, m: dict) -> Any:
    """Lock, sleep, switch off, or control sound and playback of another computer.

    Say, for example: "lock my desktop".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): What to do and ``dev``.

    Returns:
        Any: The result, or a question first when unsaved work could be lost.
    """
    hub = _hub(core)
    if m.get("device_ok"):
        plan = getattr(core, "_device_plan", None)
        core._device_plan = None
        if not plan or plan["token"] != m["device_ok"] or time.time() > plan["until"]:
            raise ValueError("That was too long ago. Ask me again")
        d = hub.get(plan["device"])
        if d is None:
            raise ValueError("That device is no longer connected")
        return _done(d, hub.ask(d, plan["action"]), {"shutdown": f"{d.name} is shutting down.", "restart": f"{d.name} is restarting.", "sleep": f"{d.name} is going to sleep."}[plan["action"]])
    d = _one(hub, m.get("dev") or m.get("device") or "", True)
    verb = " ".join((m.get("do") or m.get("do2") or m.get("do3") or m.get("action") or "").lower().split())
    if m.get("say"):
        return _done(d, hub.ask(d, "say", {"text": m["say"]}), f"Said on {d.name}.")
    if m.get("level") or m.get("level2"):
        level = int(min(100, number(m.get("level") or m.get("level2"), 0) or 0))
        return _done(d, hub.ask(d, "volume", {"level": level}), f"The volume of {d.name} is at {level}%.")
    action = _POWER.get(verb) or {"resume": "play", "stop": "pause", "skip": "next"}.get(verb, verb)
    if action in ("shutdown", "restart", "sleep"):
        if action not in (d.info.get("actions") or []):
            raise ValueError(f"{d.name} doesn't allow that yet. Run there: python hestia_companion.py allow {action}")
        core._device_plan = {"token": secrets.token_hex(8), "device": d.id, "action": action, "until": time.time() + 120}
        doing = {"shutdown": f"shut down {d.name}", "restart": f"restart {d.name}", "sleep": f"put {d.name} to sleep"}[action]
        return {"response": f"This will {doing}" + ("; unsaved work there would be lost" if action != "sleep" else "") + ". Say yes to go ahead.", "data": {"status": "confirm"}, "confidence": 0.95,
                "needs_confirmation": True, "confirm_intent": "device_control", "confirm_entities": {"device_ok": core._device_plan["token"]}, "confirm_label": doing}
    if action not in ("lock", "mute", "unmute", "play", "pause", "next", "previous"):
        raise ValueError(f"I can lock, mute, unmute, play, pause, skip, sleep, restart or shut down {d.name}")
    said = {"lock": "is locked", "mute": "is muted", "unmute": "has its sound back", "play": "is playing", "pause": "is paused", "next": "skipped to the next one", "previous": "went back one"}[action]
    return _done(d, hub.ask(d, action), f"{d.name} {said}.")


@SKILLS.add("device_wake", rf"wake(?: up)? {_DEV}", rf"(?:turn|switch|power) on {_DEV}", rf"start(?: up)? {_DEV}", check=_errand)
def wake(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Switch on a sleeping computer over the network.

    Say, for example: "wake up my desktop".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``dev``.

    Returns:
        tuple[str, dict]: What was sent.
    """
    hub = _hub(core)
    d = _one(hub, m.get("dev") or m.get("device") or "", True)
    if d.online(time.time()):
        return f"{d.name} is already on.", {}
    if not d.info.get("mac") or not hub.wake_up(d.info["mac"]):
        raise ValueError(f"{d.name} didn't tell me its network address, so I can't wake it")
    return f"I sent {d.name} the wake-up signal. It works if both are on the same network and Wake-on-LAN is on in its settings; most laptops only wake on a cable.", {"device": d.id}


@SKILLS.add("device_clipboard", rf"what(?:'s| is) (?:on|in) {_DEV}(?:'s|’s) clipboard", rf"(?:read|show|get)(?: me)? {_DEV}(?:'s|’s) clipboard", rf"what(?:'s| is) (?:on|in) the clipboard (?:of|on) {_DEV}", rf"(?:copy|put) (?P<text>.+?) (?:to|on|in|into) {_DEV}(?:'s|’s) clipboard", check=_errand)
def clipboard(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Read or fill the clipboard of another computer.

    Say, for example: "what's on my desktop's clipboard".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``dev`` and, to fill it, ``text``.

    Returns:
        tuple[str, dict]: What is in it.
    """
    hub = _hub(core)
    d = _one(hub, m.get("dev") or m.get("device") or text, True)
    if m.get("text"):
        return _done(d, hub.ask(d, "clipboard_set", {"text": _that(core, m["text"])}), f"You can paste it on {d.name} now.")
    r = hub.ask(d, "clipboard_get")
    _done(d, r, "")
    return (str(r["result"].get("clipboard") or "").strip() or f"The clipboard of {d.name} is empty."), {}


# -- joining and leaving ----------------------------------------------------------------------------------------------------
@SKILLS.add("device_add", rf"(?:connect|add|pair|link|set up|register) (?:a |an |my |the )?(?:new |another )?(?P<dev>device|{_KIND}|tv)(?: to (?:you|hestia))?", rf"(?:connect|add|pair|link) (?:the |my )?(?:tv|television|screen)(?: with)?(?: the)?(?: code)? (?P<code>[a-z0-9]{{4}}[- ]?[a-z0-9]{{4}})",
            r"(?:the )?(?:tv(?:'s)? )?code (?:on|for) the (?:tv|television|screen) is (?P<code2>[a-z0-9]{4}[- ]?[a-z0-9]{4})")
def add(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Make a code for a new device, or let the TV that shows one join.

    Say, for example: "connect my ipad".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``dev`` or ``code``.

    Returns:
        tuple[str, dict]: What to do on the other device.
    """
    hub = _hub(core)
    if remote_origin() == "telegram":
        raise ValueError("For safety I only connect devices from the web page or this computer, not from Telegram")
    code = m.get("code") or m.get("code2")
    if code:
        if not hub.approve_screen(code):
            raise ValueError("No TV is showing that code. Open the TV page there and read me the new code")
        return "The TV is connected.", {}
    base = getattr(hub, "address", "")
    if not base:
        raise ValueError("Other devices can't reach me yet: my web page only listens on this computer. Set webui.host to \"0.0.0.0\" for your home Wi-Fi, or run \"tailscale serve --bg 5000\" and put its https address under devices.address, then restart me")
    if device_words.KINDS.get(m.get("dev", "").lower()) == "tv":
        return f"Open {base}/tv in the TV's web browser. It shows a code; tell me \"connect the TV K7QP-3MXA\" with that code, or type it on the Devices page.", {}
    code = shown_code(hub.new_code("owner"))
    return f"Open {base}/join on the new device and type {code}. It works once, for ten minutes, and gives full use of Hestia. For a computer I should control and search, use \"Add a device\" on the Devices page instead.", {"code": code}


@SKILLS.add("device_remove", rf"(?:remove|disconnect|unpair|unlink|forget|log out|sign out) {_DEV}(?: from (?:you|hestia))?(?: device)?", check=lambda m: device_words.means(m.get("dev", "")))
def remove(core: Any, text: str, m: dict) -> Any:
    """Take a device's key away.

    Say, for example: "disconnect my old phone from hestia".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``dev``.

    Returns:
        Any: A question first, then the result.
    """
    hub = _hub(core)
    if m.get("device_id"):
        d: Optional[Device] = hub.get(m["device_id"])
        if d is None or not hub.remove(d.id):
            raise ValueError("That device is already gone")
        return f"{d.name} is disconnected and its key no longer works.", {}
    d = _one(hub, m.get("dev") or m.get("device") or "")
    return {"response": f"{d.name} will lose access at once, and I'll forget what it reported. Files it sent stay. Say yes to go ahead.", "data": {"status": "confirm"}, "confidence": 0.95,
            "needs_confirmation": True, "confirm_intent": "device_remove", "confirm_entities": {"device_id": d.id}, "confirm_label": f"disconnect {d.name}"}


@SKILLS.add("alexa_status", r"(?:is|are) (?:my |the )?(?:alexa|echo|echo dot|amazon echo) (?:connected|working|set up|on)(?: to (?:you|hestia))?", r"(?:how (?:do|can) i |can you |help me )?(?:connect|set up|link|pair|add) (?:(?:you|hestia) (?:to|with) )?(?:my |the |an )?(?:alexa|echo|echo dot|amazon echo)(?: (?:to|with) (?:you|hestia))?", r"(?:my )?(?:alexa|echo) status", r"what can i (?:say to|ask|do with) (?:my )?(?:alexa|echo)")
def alexa_status(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Say whether your Amazon Echo can reach Hestia, and what to do when it can't.

    Say, for example: "is alexa connected" or "connect my alexa".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The state, and what you can say or what is missing.
    """
    skill = getattr(core, "alexa", None)
    if skill is None:
        return "Alexa isn't connected. Part 10 of docs/DEVICES.md shows how to do it for free.", {"connected": False}
    out = skill.status()
    if skill.running:
        out += f' On the Echo, say "Alexa, ask {skill.invocation} what is on today", or "Alexa, open {skill.invocation}" to talk for longer. Money, mail, health and your memory stay off it, because anyone in the room can ask.'
    return out, {"connected": skill.running, "last": skill.last}
