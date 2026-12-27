"""
modules/tethys/route.py

Decides, without a language model, whether a request is for Tethys and what it asks.

Two kinds of request count: an operation from the catalogue (``catalog.parse``), and the phrases below for Tethys's
own work (history, undo, snapshots, reports, scripts and routines). Those always name the laptop, so they never take
"show my notes" or "undo that" away from another module.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

import modules.tethys.ops                                   # noqa: F401  (fills the catalogue)
from modules.tethys.catalog import READ, BadValue, Step, _LEAD, _clean, parse

_W = r"(?:laptop|pc|computer|system|windows|admin(?:istration|istrative)?|tethys)"
_THIS = r"(?:my |the |this )?"
_NAME = r"(?P<name>[\w][\w .-]{0,60}?)"
_FORMS: tuple[tuple[str, str, "re.Pattern[str]"], ...] = tuple((i, a, re.compile(p + r"\s*[?.!]*\s*$", re.I | re.S)) for i, a, p in (
    ("run_script", "code", r"run (?:this |the )?powershell(?: (?:command|script))?(?P<admin> as (?:an )?admin(?:istrator)?)?\s*:\s*(?P<code>.+)"),
    ("scripts", "save", rf"(?:save|create|make) (?:a |an |the )?{_W} script (?:called |named )?{_NAME}\s*:\s*(?P<code>.+)"),
    ("scripts", "list", rf"(?:show|list) {_THIS}{_W} scripts"),
    ("scripts", "show", rf"show {_THIS}{_W} script {_NAME}"),
    ("scripts", "delete", rf"(?:delete|remove) {_THIS}{_W} script {_NAME}"),
    ("run_script", "schedule", rf"(?:schedule|run) {_THIS}{_W} script {_NAME} (?:every day|daily) at (?P<time>\d{{1,2}}(?::\d{{2}})?\s*(?:am|pm)?)"),
    ("run_script", "unschedule", rf"(?:unschedule|stop scheduling) {_THIS}{_W} script {_NAME}"),
    ("run_script", "saved", rf"run {_THIS}{_W} script {_NAME}(?P<admin> as (?:an )?admin(?:istrator)?)?"),
    ("scripts", "save_routine", rf"(?:save|create|make) (?:a |an |the )?{_W} routine (?:called |named )?{_NAME}\s*:\s*(?P<code>.+)"),
    ("scripts", "list_routines", rf"(?:show|list) {_THIS}{_W} routines"),
    ("scripts", "show_routine", rf"show {_THIS}{_W} routine {_NAME}"),
    ("scripts", "delete_routine", rf"(?:delete|remove) {_THIS}{_W} routine {_NAME}"),
    ("change", "routine", rf"run {_THIS}{_W} routine {_NAME}"),
    ("history", "one", rf"show {_THIS}{_W} change (?:number |#)?(?P<id>\d+)"),
    ("history", "list", rf"(?:show|list) {_THIS}(?:recent |last )?{_W} (?:changes|change history|change log)|what (?:did you change|have you changed) on (?:my|this|the) (?:laptop|pc|computer)"),
    ("undo", "one", rf"undo {_THIS}(?:{_W} )?change (?:number |#)?(?P<id>\d+)"),
    ("undo", "last", rf"undo {_THIS}(?:last |latest )?{_W} change"),
    ("snapshot", "take", rf"(?:take|make|create|save) (?:a |an )?(?:new )?{_W} snapshot(?: (?:called|named) {_NAME})?"),
    ("compare", "list", rf"(?:show|list) {_THIS}{_W} snapshots"),
    ("snapshot", "delete", rf"(?:delete|remove) {_THIS}{_W} snapshot {_NAME}"),
    ("compare", "two", rf"compare {_THIS}{_W} snapshots? {_NAME} (?:and|with|to) (?P<other>[\w][\w .-]{{0,60}}?)"),
    ("compare", "now", rf"compare {_THIS}{_W} snapshots?|compare (?:my|this|the) (?:laptop|pc|computer) (?:with|to) (?:the )?(?:(?:last |latest )?snapshot|snapshot {_NAME})|what(?:'s| has| have|) changed on (?:my|this|the) (?:laptop|pc|computer)"),
    ("compare", "unknown", rf"(?:check for|detect|find|show) (?:any )?(?:unauthori[sz]ed|unexpected) (?:{_W} |configuration )?changes(?: (?:on|to) (?:my|this|the) (?:laptop|pc|computer))?"),
    ("restore", "to", rf"(?:restore|go back to|roll back to) {_THIS}{_W} snapshot {_NAME}"),
    ("report", "full", rf"(?:make|create|generate|give me|write) (?:a |an |the )?{_W} (?:administration |governance )?report"),
    ("report", "inventory", rf"(?:show|list) {_THIS}{_W} inventory(?: of (?P<name>[\w ]+?))?"),
    ("capabilities", "list", rf"what can (?:you|tethys|hestia) (?:change|do|control|manage) (?:on|with|to|for) (?:my|this|the) (?:laptop|pc|computer)|what can tethys do(?: (?:about|with|for) (?P<name>[\w ]+?))?|tethys help(?: (?:with |about )?(?P<other>[\w ]+?))?"),
))

_COND = re.compile(r"^if (?P<cond>.+?)(?:,\s*(?:then\s+)?|\s+then\s+)(?P<rest>.+)$", re.I | re.S)
# Each check is read-only PowerShell that returns true or false.
_CHECKS: tuple[tuple["re.Pattern[str]", dict, str, str], ...] = tuple((re.compile("^" + p + "$", re.I), k, t, s) for p, k, t, s in (
    (r"(?:drive )?(?P<letter>[a-z]):?(?: drive)? has less than (?P<size>\d+(?:\.\d+)?\s*(?:mb|gb|tb)) free", {"letter": "letter", "size": "size"},
     "{letter}: has less than that much free", "(Get-Volume -DriveLetter $P.letter).SizeRemaining -lt $P.size"),
    (r"(?:drive )?(?P<letter>[a-z]):?(?: drive)? has more than (?P<size>\d+(?:\.\d+)?\s*(?:mb|gb|tb)) free", {"letter": "letter", "size": "size"},
     "{letter}: has more than that much free", "(Get-Volume -DriveLetter $P.letter).SizeRemaining -gt $P.size"),
    (r"(?:the |my )?battery is (?P<way>below|above) (?P<n>\d{1,3})(?:%| percent)", {"way": "below|above", "n": "int"},
     "the battery is {way} {n}%", "$c = (Get-CimInstance Win32_Battery | Select-Object -First 1).EstimatedChargeRemaining; if ($null -eq $c) { throw 'I see no battery.' }; if ($P.way -eq 'below') { $c -lt $P.n } else { $c -gt $P.n }"),
    (r"(?:the )?(?P<name>.+?) service is (?P<way>running|stopped)", {"name": "text", "way": "running|stopped"},
     "the {name} service is {way}", "$s = @(Get-Service | Where-Object { $_.Name -eq $P.name -or $_.DisplayName -eq $P.name }); if ($s.Count -ne 1) { throw \"There isn't exactly one service called $($P.name).\" }; \"$($s[0].Status)\" -eq $P.way"),
    (r"(?P<name>[\w .-]+?) is (?P<way>running|not running)", {"name": "text", "way": "running|not running"},
     "{name} is {way}", "[bool](Get-Process -Name ($P.name -replace '\\.exe$', '') -ErrorAction SilentlyContinue) -eq ($P.way -eq 'running')"),
))


@dataclass
class Request:
    """What a request asks Tethys to do."""

    intent: str                                             # without the "tethys_" prefix
    action: str = ""
    args: dict = field(default_factory=dict)
    steps: list[Step] = field(default_factory=list)
    check: Optional[dict] = None                            # {"title", "script", "params"} for "if ..., ..."


def _check(text: str) -> Optional[dict]:
    """Read the condition of an "if" request.

    Args:
        text (str): The condition.

    Returns:
        Optional[dict]: Its title, script and values, or None if it isn't one Tethys can check.
    """
    for rx, kinds, title, script in _CHECKS:
        m = rx.match(text.strip())
        if m:
            params = {k: _clean(kind, m.group(k)) for k, kind in kinds.items()}
            return {"title": re.sub(r"\{(\w+)\}", lambda x: str(params[x.group(1)]), title), "script": script, "params": params, "said": text.strip()}
    return None


def understand(text: str) -> Optional[Request]:
    """Work out what a request asks of Tethys.

    Args:
        text (str): The request.

    Returns:
        Optional[Request]: The request, or None if it isn't for Tethys.

    Raises:
        BadValue: If it is for Tethys but a value in it can't be used.
    """
    body = _LEAD.sub("", text or "", count=1).strip()
    if not body:
        return None
    for intent, action, rx in _FORMS:
        m = rx.match(body)
        if m:
            args: dict[str, Any] = {k: v.strip() for k, v in m.groupdict().items() if v}
            if "time" in args:
                args["time"] = _clean("time", args["time"])
            return Request(intent, action, args)
    m = _COND.match(body)
    if m:
        check = _check(m.group("cond"))
        steps = parse(m.group("rest")) if check else []
        return Request("change", "steps", steps=steps, check=check) if steps else None
    steps = parse(body)
    if not steps:
        return None
    return Request("inspect" if all(s.op.risk == READ for s in steps) else "change", "steps", steps=steps)


def classify(text: str) -> Optional[str]:
    """The Tethys intent for a request, for the router.

    Args:
        text (str): The request.

    Returns:
        Optional[str]: Such as ``"tethys_change"``, or None if the request isn't for Tethys.
    """
    if not text or len(text) > 8000:
        return None
    try:
        r = understand(text)
    except BadValue:
        return "tethys_change"                              # Tethys explains what's wrong with it
    return f"tethys_{r.intent}" if r else None


def is_one_request(text: str) -> bool:
    """Whether a sentence with "and" in it is a single request for Tethys and must not be split in two.

    Args:
        text (str): The request.

    Returns:
        bool: True if so.
    """
    return classify(text) is not None
