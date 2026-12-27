"""
modules/aeolus/route.py

Decides, without a language model, whether a request is about the house and what it asks.

Commands ("turn off the fan") and automations ("at sunset, turn on the porch light") have their own readers. The phrases
below cover the rest. Each names the house, a kind of device or a home measurement, so nothing is taken from another
module: "what's the temperature" alone is the weather, "what's the temperature in the bedroom" is the house.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from modules.aeolus import commands
from modules.aeolus.automation import MEASURES, parse_automation
from modules.aeolus.commands import _LEAD, _ROOMISH, is_home_thing, split_commands, strip_the

_HOME = r"(?:my |the |our )?(?:smart )?(?:home|house)"
_DEV = r"(?:smart |home |smart home |connected )?devices?"
_M = "|".join(sorted((re.escape(m) for m in MEASURES if m not in ("power", "brightness", "battery", "tank", "light level", "noise")), key=len, reverse=True))
_SPAN = r"(?P<span>today|yesterday|this week|last week|this month|last month|this year|(?:in |over )?the (?:last|past) \d+ days)"
_KIND = r"(?P<kind>lights?|lamps?|fans?|acs?|switches|plugs?|doors?|windows?|locks?|curtains?|blinds?|cameras?|appliances?|sensors?|devices?)"
_WHAT = r"(?P<x>.+?)"
_FORMS: tuple[tuple[str, str, "re.Pattern[str]"], ...] = tuple((i, a, re.compile(rf"^(?:{p})\s*[?.!]*\s*$", re.I)) for i, a, p in (
    # the whole house
    ("dashboard", "show", rf"(?:show |open |give me )?{_HOME} (?:dashboard|overview|summary|status)|show (?:me )?{_HOME}|(?:show me|how is|how's|what(?:'s| is) (?:happening|going on) (?:at|in)) {_HOME}|what(?:'s| is) the status of {_HOME}"),
    ("dashboard", "trend", rf"(?:show )?(?:the |me the )?(?:history|trend|graph) (?:of|for) (?:the )?{_WHAT}(?: (?:for|over)? ?{_SPAN})?"),
    # state
    ("status", "on", rf"(?:which|what) {_KIND} (?:are|is) (?P<s>on|off|open|closed|locked|unlocked|running)(?: (?:in|on|at) (?:the )?(?P<x>.+))?|(?:did i leave|is) any(?:thing)? ?(?P<k2>lights?|fans?|doors?|windows?|devices?)? (?P<s2>on|open|unlocked)(?: (?:in|at) (?:the )?(?P<x2>.+))?"),
    ("status", "one", rf"(?:is|are) (?:the |my )?{_WHAT} (?P<s>on|off|open|closed|shut|locked|unlocked|running)"),
    ("status", "one", rf"(?:what(?:'s| is) the |show (?:me )?the |check the )?(?:status|state) of (?:the |my )?{_WHAT}"),
    # registry
    ("devices", "discover", rf"(?:find|discover|search for|look for|scan for) (?:any )?(?:new )?{_DEV}|are there (?:any )?new {_DEV}"),
    ("devices", "pair", rf"(?:pair|connect|set up|add) (?:a )?new (?P<x>zigbee|z-?wave|matter|thread|wi-?fi|bluetooth|mqtt)? ?{_DEV}"),
    ("devices", "list", r"(?:show|list) (?:me )?(?:all )?(?:my |the )?(?:smart |home |smart home |connected )devices(?: (?:in|on) (?:the )?(?P<x>.+))?|what devices are (?:in|on) (?:the )?(?P<x2>.+)"),
    ("devices", "add", r"(?:add|register) (?:a |the )?device (?:called |named )?(?P<x>[^,]+?)(?: (?:in|to) (?:the )?(?P<room>[^,]+?))?(?:,? (?:using |of |at )?(?P<w>\d+(?:\.\d+)?) ?(?P<wu>w|watts?|kw))?"),
    ("devices", "rename", rf"(?:rename|call) (?:the )?(?:device )?{_WHAT} (?:to|as) (?P<to>.+)"),
    ("devices", "place", rf"(?:put|assign|move) (?:the )?(?:device )?{_WHAT} (?:in|to|into) (?:the )?(?:room )?(?P<to>.+?)(?: room)?"),
    ("devices", "remove", rf"(?:remove|delete|forget|unregister) (?:the )?device {_WHAT}"),
    ("devices", "replace", rf"replace (?:the )?device {_WHAT} (?:with|by) (?:the )?(?:device )?(?P<to>.+)"),
    ("devices", "mark", rf"mark (?:the )?{_WHAT} as (?P<to>on|off)"),
    ("devices", "group", rf"(?:create|make|add) (?:a |the )?(?:device |room |light )?group (?:called |named )?(?P<to>.+?) (?:with|of|from|for|:) ?{_WHAT}"),
    ("devices", "ungroup", rf"(?:delete|remove) (?:the )?(?:device |room |light )?group {_WHAT}"),
    ("devices", "groups", r"(?:show|list) (?:my |the )?(?:device |room |light )groups"),
    ("devices", "room", r"(?:add|create|register) (?:a |the )?room (?:called |named )?(?P<x>.+?)(?: (?:on|to) (?:the )?(?P<to>.+? floor|upstairs|downstairs|basement|terrace))?"),
    ("devices", "rooms", rf"(?:show|list) (?:my |the |all )?rooms(?: (?:in|of) {_HOME})?|what rooms (?:do i have|are there)"),
    ("devices", "unroom", rf"(?:remove|delete) (?:the )?room {_WHAT}"),
    # firmware
    ("firmware", "check", rf"(?:check for|show|list|are there)(?: any)? (?:firmware|{_DEV}) updates|(?:is|are) (?:my )?{_DEV} up to date"),
    ("firmware", "install", rf"(?:update|upgrade) (?:the )?firmware (?:of|for|on) (?:the )?{_WHAT}|install (?:the )?(?:firmware )?update (?:for|on) (?:the )?(?P<x2>.+)"),
    # automations
    ("automation_list", "list", r"(?:show|list) (?:my |the |all )?(?:home |house )?automations|what automations (?:do i have|are there)"),
    ("automation_list", "history", r"(?:show )?(?:my |the )?(?:home |house )?automation (?:history|log)|what (?:have|did) (?:my |the )?automations (?:done|do)(?: today)?|did (?:any|my) automations fail"),
    ("automation_list", "conflicts", r"(?:check|do) (?:my |the |any )?automations (?:for )?(?:conflicts?|clash|conflict)|(?:show|find) (?:automation )conflicts"),
    ("automation", "pause", r"(?:pause|disable|turn off|stop) automation (?:number |#)?(?P<x>\d+)"),
    ("automation", "resume", r"(?:resume|enable|turn on|unpause) automation (?:number |#)?(?P<x>\d+)"),
    ("automation", "delete", r"(?:delete|remove|cancel) automation (?:number |#)?(?P<x>\d+)"),
    ("automation", "run", r"(?:run|test|trigger) automation (?:number |#)?(?P<x>\d+)(?: now)?"),
    # energy
    ("energy", "price", r"(?:set (?:the |my )?(?:electricity|power|energy) (?:price|cost|rate|tariff) (?:to|at|as)|(?:my )?electricity costs) ?(?:rs\.?|inr|₹|\$|€|£)? ?(?P<n>\d+(?:\.\d+)?)(?: ?(?:rs\.?|rupees?|inr))?(?: (?:per|a|an) (?:unit|kwh))?"),
    ("energy", "meter", rf"use (?:the )?{_WHAT} as (?:the |my )?(?P<to>electricity|power|solar|battery|water|tank) (?:meter|sensor|level sensor)"),
    ("energy", "cost", rf"(?:what(?:'s| is| was)|how much (?:is|was)|show|estimate) (?:my |the )?(?:electricity|power|energy) (?:bill|cost)(?: (?:for )?{_SPAN})?(?: so far)?"),
    ("energy", "top", rf"(?:which|what) (?:devices?|appliances?) (?:use|uses|used|consume|consumes) (?:the )?most (?:electricity|power|energy)(?: {_SPAN})?|(?:show )?(?:electricity|power|energy) (?:usage|use|consumption) by (?P<by>device|appliance|room)(?: {_SPAN.replace('span', 'span2')})?"),
    ("energy", "peak", r"when (?:do i|do we|is my|is the) (?:use the most electricity|use most (?:electricity|power)|(?:peak|highest) (?:electricity |power |energy )?(?:usage|use|consumption|demand))|(?:show )?(?:my )?peak (?:electricity|power|energy) (?:usage|hours|consumption|demand)"),
    ("energy", "solar", rf"(?:how much )?(?:solar )(?:power |energy |electricity )?(?:did i |have i |was )?(?:generate|generated|generation|production|produced)?(?: {_SPAN})?|how much solar .*|what(?:'s| is) (?:my |the )?solar (?:generation|output)(?: now)?"),
    ("energy", "battery", r"(?:what(?:'s| is) |show )?(?:my |the )?(?:home|house|inverter|storage) battery (?:level|status|charge)|how full is (?:my |the )?(?:home|house|inverter) battery"),
    ("energy", "used", rf"how much (?:electricity|power|energy) (?:did (?:i|we)|have (?:i|we)|has (?P<x>.+?)|did (?P<x2>.+?)|is (?:my |the )?(?:home|house)|am i|are we) (?:use|used|using|consume|consumed)(?: right now| now)?(?: {_SPAN})?|(?:show )?(?:my |the )?(?:household |home |house )?(?:electricity|energy|power) (?:usage|use|consumption|report)(?: (?:for )?{_SPAN.replace('span', 'span2')})?"),
    # air, water, people, protection
    ("environment", "report", rf"(?:how is|how's|what(?:'s| is)|check|show) (?:the )?(?:indoor )?(?:air quality|air|environment|conditions|climate) (?:at|in) (?:the )?(?P<x>.+)|(?:show )?(?:the )?indoor (?:air quality|environment|conditions)|(?:show )?(?:the )?(?:environment|climate) (?:report|readings) (?:at|for|in) {_HOME}"),
    ("environment", "one", rf"(?:what(?:'s| is)|how (?:high|low|bad) is|show|check|tell me) (?:the )?(?:indoor )?(?P<what>{_M}|noise|light level) (?:in|at|inside|of) (?:the |my )?(?P<x>.+)|(?:what(?:'s| is)|show|check) (?:the )?indoor (?P<what2>{_M}|noise|light level)|(?:what(?:'s| is)|show|check) (?:the )?(?P<x2>.+?) (?P<what3>{_M})"),
    ("water", "tank", r"(?:what(?:'s| is) |check |show )?(?:the |my )?(?:water )?tank (?:level|status)|how (?:full|much water) is (?:in )?(?:the |my )?(?:water )?tank|is (?:the |my )?(?:water )?tank (?:full|empty|low)"),
    ("water", "leak", r"(?:is|are) there (?:any |a )?(?:water )?leaks?(?: .*)?|check for (?:water )?leaks"),
    ("water", "used", rf"how much water (?:did (?:i|we)|have (?:i|we)) (?:use|used|consume|consumed)(?: {_SPAN})?|(?:show )?(?:my |the )?(?:home |house )?water (?:usage|consumption|meter)(?: (?:for )?{_SPAN.replace('span', 'span2')})?"),
    ("presence", "who", r"who(?:'s| is) (?:at )?home|is (?:anyone|anybody|someone|everyone|everybody) (?:at )?home"),
    ("presence", "one", r"is (?P<x>(?!it\b|this\b|that\b|there\b)[a-z]+) (?:at )?home"),
    ("presence", "room", r"is (?:the )?(?P<x>.+?) (?:occupied|empty|vacant)|is (?:there )?(?:anyone|somebody|someone|anybody) in (?:the )?(?P<x2>.+)|which rooms are (?P<x3>occupied|empty)"),
    ("security", "camera", rf"(?:show|take|get)(?: me)? (?:a |the )?(?:picture|snapshot|photo|image) (?:from|of) (?:the )?{_WHAT.replace('x', 'x1')} camera|(?:show|check)(?: me)? (?:the )?(?P<x>.+?) camera|who(?:'s| is) at the (?P<x3>door)"),
    ("security", "report", rf"(?:show |check )?(?:the |my )?(?:home|house) security(?: status| report)?|is {_HOME} (?:secure|safe|locked(?: up)?)|are all (?:the )?doors locked"),
    # advice and health
    ("insights", "save", r"how can i (?:save|cut|reduce|lower) (?:my |on )?(?:electricity|power|energy)(?: .*)?|(?:energy|electricity)[- ]saving (?:tips|ideas|suggestions)(?: .*)?"),
    ("insights", "suggest", r"(?:suggest|recommend) (?:some |any )?(?:home |house )?automations(?: .*)?|what (?:could|should) i automate(?: at home)?"),
    ("insights", "unusual", rf"(?:is there |is )?any(?:thing|thing) (?:unusual|strange|odd|wrong) (?:at|in|with) {_HOME}(?: devices)?|(?:show )?(?:home|house) anomalies"),
    ("insights", "care", rf"(?:which|do any|what) (?:of my )?{_DEV} need (?:attention|maintenance|new batteries|charging)|(?:home |device |predictive )maintenance (?:report|alerts|check)|check (?:my )?device batteries"),
    ("insights", "all", rf"(?:show |give me )?(?:home|house) (?:insights|recommendations)|how do i use {_HOME}|(?:show )?(?:home|house|device) usage patterns?"),
    ("connection", "offline", rf"(?:which|what|are any)(?: of my)? {_DEV} (?:are )?(?:offline|unreachable|not responding|disconnected)|(?:are|is) all (?:of )?(?:my )?{_DEV} (?:online|connected|working)|(?:check )?(?:my )?device (?:health|connectivity)(?: check)?"),
    ("connection", "hub", r"is (?:the |my )?(?:home assistant|smart home hub|home hub|hub|gateway) (?:connected|online|working|running|up|reachable)|(?:check )?(?:the )?(?:home assistant|smart home|hub|gateway) (?:connection|status)"),
    ("connection", "reconnect", rf"(?:reconnect|reload) (?:the )?(?:device )?{_WHAT}"),
    # properties and people
    ("properties", "list", r"(?:show|list) (?:my |all (?:my )?)?(?:homes|houses|properties)|which (?:home|house|property) (?:am i|are you) (?:using|on|controlling)"),
    ("properties", "switch", r"(?:switch|change) (?:to )?(?:the |my )?(?:home|house|property) (?:to )?(?P<x>.+)|(?:control|use) (?:the |my )?(?:home|house|property) (?P<x2>.+)"),
    ("properties", "allow", r"(?:let|allow) (?P<x>[a-z]+) (?:to )?(?:control|use) (?:only )?(?:the |my )?(?P<to>.+?)(?: (?:in|at) (?:the )?(?:home|house|property) (?P<home>.+?))?(?: (?:from|with|using) telegram (?P<chat>-?\d+))?"),
    ("properties", "members", rf"who can control {_HOME}|(?:show|list) (?:home|house) (?:members|permissions|access)"),
    ("properties", "disallow", rf"(?:remove|stop|block) (?P<x>[a-z]+) (?:from|controlling|access to) (?:controlling )?{_HOME}|(?:remove|revoke) (?P<x2>[a-z]+)'s (?:access to {_HOME}|home access|house access)"),
))
_CHECKED = {("status", "one"), ("devices", "rename"), ("devices", "place"), ("connection", "reconnect"), ("dashboard", "trend"), ("properties", "allow"), ("properties", "switch"),
            ("security", "camera"), ("devices", "group"), ("devices", "mark"), ("environment", "one"), ("environment", "report"), ("presence", "room"), ("energy", "meter"), ("status", "on"),
            ("firmware", "install"), ("presence", "one")}


@dataclass
class Request:
    """What a request asks of the house."""

    intent: str                                             # without the "aeolus_" prefix
    action: str = ""
    args: dict = field(default_factory=dict)
    commands: list[dict] = field(default_factory=list)
    automation: Optional[dict] = None


def _about_home(intent: str, action: str, a: dict) -> bool:
    """Whether a loosely worded phrase really names something in the house.

    Args:
        intent (str): The intent it would be.
        action (str): What should be done, such as ``turn_on``.
        a (dict): The captured words.

    Returns:
        bool: True if it does.
    """
    x = strip_the(a.get("x") or a.get("x1") or a.get("x2") or a.get("x3") or "")
    known = commands.KNOWN
    if (intent, action) == ("environment", "one") and not x or (intent, action) in (("environment", "report"),) and not x:
        return True
    if intent == "status" and action == "on":
        return not x or bool(_ROOMISH.search(x)) or x.lower() in known
    if intent == "environment":
        return x.lower() in known or bool(_ROOMISH.search(x)) or x.lower() in ("home", "house")
    if intent == "presence":
        return action == "room" and (bool(_ROOMISH.search(x)) or x.lower() in known or x.lower() in ("occupied", "empty")) or action == "one" and x.lower() in known
    if intent == "properties" and action == "allow":
        return is_home_thing(a.get("to", "")) or bool(re.search(r"\b(?:home|house|devices)\b", a.get("to", ""), re.I))
    if intent == "properties":
        return x.lower() in known
    if intent == "security":
        return "camera" in known or x.lower() in known or any(x.lower() in k for k in known) or bool(_ROOMISH.search(x)) or bool(re.search(r"\b(?:door|gate|yard|porch)\b", x, re.I))
    if intent == "devices" and action == "group":
        return all(is_home_thing(p) or bool(_ROOMISH.search(p)) for p in re.split(r"\s*,\s*(?:and )?| and ", x))
    if intent == "energy":
        return bool(re.search(r"\b(?:meter|sensor|energy|power|plug|total|tank|battery|water|consumption)\b", x, re.I)) or x.lower() in known
    if intent == "dashboard":
        return is_home_thing(x) or bool(re.search(rf"\b(?:{_M}|power|tank)\b", x, re.I)) and bool(_ROOMISH.search(x) or x.lower() in known)
    return is_home_thing(x)


def understand(text: str) -> Optional[Request]:
    """Work out what a request asks of the house.

    Args:
        text (str): The request.

    Returns:
        Optional[Request]: The request, or None if it isn't about the house.
    """
    body = _LEAD.sub("", text or "", count=1).strip()
    if not body or len(body) > 1000:
        return None
    for intent, action, rx in _FORMS:
        m = rx.match(body)
        if not m:
            continue
        a: dict[str, Any] = {k: v.strip() for k, v in m.groupdict().items() if v}
        if (intent, action) in _CHECKED and not _about_home(intent, action, a):
            continue
        for k in ("x", "span", "what", "s"):
            a.setdefault(k, next((a[f"{k}{n}"] for n in ("1", "2", "3") if f"{k}{n}" in a), ""))
        return Request(intent, action, a)
    auto = parse_automation(body)
    if auto:
        return Request("automation", "create", {"said": body}, automation=auto)
    cmds = split_commands(body)
    if cmds:
        return Request("control", "", {"said": body}, commands=cmds)
    return None


def classify(text: str) -> Optional[str]:
    """The Aeolus intent for a request, for the router.

    Args:
        text (str): The request.

    Returns:
        Optional[str]: Such as ``"aeolus_control"``, or None if the request isn't about the house.
    """
    r = understand(text)
    return f"aeolus_{r.intent}" if r else None
