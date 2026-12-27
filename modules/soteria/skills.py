"""
modules/soteria/skills.py

Soteria in words: check and secure a device, undo it, block ads on the Wi-Fi, see who is on it, the private network and a
look for malware. Whatever changes something shows the change and waits for a yes.
"""
from __future__ import annotations

import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from core import device_words
from core.skills import Skills, confirm, listed, plural
from modules.soteria import guide, malware, net
from modules.soteria.engine import HERE, HOME

SKILLS = Skills("soteria")
_AREA = {"malware": "malware", "software": "system and accounts", "hardware": "hardware", "network": "network", "privacy": "privacy"}
_NET = r"(?:my |the |our )?(?:home |house )?(?:wi-?fi|network|internet|router)"
_ALL = r"(?:everything|all (?:of )?my devices|all devices|the whole house|my whole house)"
_SITE = r"(?P<site>(?:https?://)?(?:[\w-]+\.)+[a-z]{2,}(?:/\S*)?)"
_HARDEN = r"(?:secure|harden|protect|lock down|shield)"


def _which(engine: Any, words: str) -> str:
    """The device some words mean.

    Args:
        engine (Any): Soteria.
        words (str): Such as "my phone"; empty for this computer.

    Returns:
        str: Its id.

    Raises:
        ValueError: When none fits or two do.
    """
    w = re.sub(r"^(?:my|the|our|this)\s+", "", words.strip().lower())
    if re.fullmatch(r"|computer|pc|machine|device|hestia|you|yourself|windows|system", w):
        return HERE
    if re.fullmatch(_NET.replace(r"(?:my |the |our )?", ""), w):
        return HOME
    hub = engine.devices
    hit = hub.match(w) if hub is not None else []
    if len(hit) > 1:
        can = [d for d in hit if "security" in (d.info.get("actions") or [])] or [d for d in hit if d.companion]
        hit = can if len(can) == 1 else hit
    if len(hit) == 1:
        return str(hit[0].id)
    if len(hit) > 1:
        raise ValueError(f"Which one: {listed([d.name for d in hit])}?")
    if w in ("laptop", "desktop", "notebook"):
        return HERE
    raise ValueError(f"No device called \"{words.strip()}\" is connected. Add it on the Devices page")


def _known(m: dict) -> bool:
    """Whether a phrase names something Soteria can look after, so that "check the security of my essay" goes elsewhere.

    Args:
        m (dict): ``dev``.

    Returns:
        bool: True if so.
    """
    w = re.sub(r"^(?:my|the|our|this)\s+", "", str(m.get("dev") or "").strip().lower())
    return w in ("", "computer", "pc", "machine", "device", "laptop", "desktop", "notebook", "hestia", "windows", "system") or re.fullmatch(_NET, w) is not None or device_words.is_device(w)


def _when(t: float) -> str:
    """A time in words.

    Args:
        t (float): Seconds since 1970.

    Returns:
        str: Such as ``26 Dec, 14:05``.
    """
    return datetime.fromtimestamp(t).strftime("%d %b, %H:%M").lstrip("0")


def _line(r: dict) -> str:
    """One finding.

    Args:
        r (dict): A row of a report.

    Returns:
        str: What is not so yet.
    """
    v = r["value"]
    return r["title"] + (f" ({v})" if isinstance(v, str) and v and len(v) < 120 and "{" not in v and r["area"] in ("network", "malware", "software") and not r["auto"] else "")


def _tell(rep: dict) -> tuple[str, dict]:
    """A report in words.

    Args:
        rep (dict): From the engine.

    Returns:
        tuple[str, dict]: The words and the data.
    """
    rows = rep["rows"]
    name = {HERE: "This computer", HOME: "Your home network"}.get(rep["id"], rep["name"])
    fix = [r for r in rows if r["state"] == "open" and r["auto"] and not r["strict"]]
    strict = [r for r in rows if r["state"] == "open" and r["auto"] and r["strict"]]
    hand = [r for r in rows if r["state"] == "open" and not r["auto"] and not r["strict"]]
    ask = [r for r in rows if r["state"] == "ask" and not r["strict"]]
    data = {"device": rep["id"], "score": rep["score"], "open": [r["id"] for r in fix + strict + hand], "ask": [r["id"] for r in ask]}
    out = [f"{name}: {rep['score']} of 100." if rep["score"] is not None else f"{name}: I can't measure everything here myself." if ask else f"{name}: nothing is known yet."]
    if fix:
        out.append(f"I can put {plural(len(fix), 'thing')} right:\n" + "\n".join(f"- {r['title']}" for r in fix[:12]) + (f"\n- and {len(fix) - 12} more" if len(fix) > 12 else ""))
    if strict:
        out.append(f"Stricter, with side effects: {listed([r['title'][0].lower() + r['title'][1:] for r in strict[:6]])}.")
    if hand:
        out.append("Only you can do this:\n" + "\n".join(f"- {_line(r)}. {r['how']}" for r in sorted(hand, key=lambda r: -r["weight"])[:6]))
    if ask:
        out.append("Check these yourself and tick them off on the Soteria page:\n" + "\n".join(f"- {r['title']}. {r['how']}" for r in sorted(ask, key=lambda r: -r["weight"])[:5]) + (f"\n- and {len(ask) - 5} more on the page" if len(ask) > 5 else ""))
    if not (fix or strict or hand or ask):
        out.append("I found nothing to improve.")
    unseen = sum(r["state"] == "unknown" for r in rows)
    if unseen and rep["id"] == HERE:
        out.append(f"{plural(unseen, 'point')} can only be read with administrator rights: say \"full security check\".")
    if fix:
        out.append(f"Say \"secure {'my laptop' if rep['id'] == HERE else rep['name']}\" and I'll show the changes first.")
    return "\n\n".join(out), data


# -- devices -------------------------------------------------------------------------------------------------------------
@SKILLS.add("soteria_check", r"(?:run |do )?(?:a |the )?(?P<full>full |complete |deep )?(?:security|safety) (?:check|audit|scan)(?: (?:of|on|for) (?P<dev>.+))?", r"(?:check|audit|test|scan) (?:the )?security (?:of|on) (?P<dev>.+)", r"check how (?:secure|safe) (?P<dev>my .+|this .+|the .+) is", r"how (?:secure|safe|protected|well protected) (?:is|are) (?P<dev>my (?:phone|laptop|computer|pc|tablet|ipad|tv|desktop|wi-?fi|network|home network|router)|this (?:laptop|computer|pc)|.+? from hackers)",
            r"(?:is|are) (?P<dev>my .+?) (?:secure|safe from hackers|protected|hacked|hackable)", r"soteria,? (?:check|look at) (?P<dev>.+)", check=lambda m: _known({"dev": str(m.get("dev") or "").removesuffix(" from hackers")}))
def check_device(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """How well a device is protected.

    Say, for example: "check the security of my laptop".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): ``dev`` and ``full``.

    Returns:
        tuple[str, dict]: The findings.
    """
    from core.request_origin import remote_origin
    dev = _which(engine, str(m.get("dev") or "").removesuffix(" from hackers"))
    rep = engine.look(dev, admin=bool(m.get("full")) and dev == HERE and not remote_origin())
    return _tell(rep)


@SKILLS.add("soteria_secure", rf"{_HARDEN} (?P<dev>.+?)(?: (?P<max>to the max(?:imum)?|as much as (?:you can|possible)|fully|completely|maximum))?(?:,? (?:except|without|but not) (?P<not>.+))?", r"make (?P<dev>.+?) (?:(?P<max2>unhackable|virtually unhackable|as secure as possible)|secure|safer|safe)", r"(?:fix|improve) (?:the )?security (?:of|on) (?P<dev>.+?)(?: (?P<max3>fully|completely|to the maximum))?",
            r"stop (?P<win>windows|my laptop|my computer) (?:from )?(?:spying(?: on me)?|sending telemetry|tracking me)", r"(?:turn|switch) off (?:the )?windows (?P<tel>telemetry|ads|tracking)", check=lambda m: bool(m.get("win") or m.get("tel")) or _known(m) or bool(re.fullmatch(_ALL, str(m.get("dev") or "").lower())))
def secure(engine: Any, text: str, m: dict) -> Any:
    """Show the changes that would make a device safer, and make them after a yes.

    Say, for example: "secure my laptop".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): The device, how far to go, and what to leave out.

    Returns:
        Any: The plan with a question, or what was done.

    Raises:
        ValueError: When nothing can be changed there.
    """
    engine.may_change()
    if re.fullmatch(_ALL, str(m.get("dev") or "").lower()):
        can = [d["name"] for d in engine.everyone() if d["id"] == HERE or d["remote"]]
        rest = [d["name"] for d in engine.everyone() if d["id"] != HERE and not d["remote"]]
        return f"I do that one device at a time, so that you see every change. I can change settings on {listed(can)}. " + (f"For {listed(rest)} I can only check and guide you. " if rest else "") + "Start with \"secure my laptop\", then \"block ads on my wifi\".", {"can": can}
    privacy = bool(m.get("win") or m.get("tel"))
    dev = m["id"] if m.get("sure") and m.get("id") else HERE if privacy else _which(engine, str(m.get("dev") or ""))
    d = engine.one(dev)
    if m.get("sure"):
        ids = m["ids"].split(",")
        out = engine.in_time(lambda: engine.change(dev, ids), lambda rows: _made(d["name"], rows))
        where = "this computer's screen" if dev == HERE else f"the screen of {d['name']}"
        return (_made(d["name"], out), {"changes": out}) if out is not None else f"I'm on it. If a question appears on {where}, answer it there. I'll tell you when it's done."
    if dev == HOME:
        return _tell(engine.look(HOME))
    rep = engine.look(dev)
    if not rep["can"]:
        words, data = _tell(rep)
        how = " To let me change settings there, run on that computer: python hestia_companion.py allow security" if rep["kind"] in ("laptop", "desktop", "computer") else ""
        return f"No program may change these settings on {d['name']}, so this part is yours.{how}\n\n{words}", data
    most = bool(m.get("max") or m.get("max2") or m.get("max3"))
    rows = engine.plan(dev, "maximum" if most else "standard")
    if privacy:
        rows = [r for r in rows if r["area"] == "privacy" and (m.get("tel") != "ads" or r["id"] in ("privacy.ads", "privacy.adid", "privacy.tailored"))]
    left = _named(rows, str(m.get("not") or ""))
    rows = [r for r in rows if r["id"] not in left]
    if not rows:
        hand = [r for r in rep["rows"] if r["state"] == "open" and not privacy]
        return (f"There is nothing left for me to change on {d['name'][0].lower() + d['name'][1:] if dev == HERE else d['name']}." + (" What is still open:\n" + "\n".join(f"- {r['title']}" + (f". {r['how']}" if r["how"] else " (strict: say \"to the maximum\")") for r in hand[:8]) if hand else "")), {"device": dev}
    parts = [f"I would change {plural(len(rows), 'setting')} on {'this computer' if dev == HERE else d['name']}:"]
    for area, title in _AREA.items():
        mine = [r for r in rows if r["area"] == area]
        if mine:
            parts.append(f"{title[0].upper() + title[1:]}\n" + "\n".join(f"- {r['title']}" + (f" ({r['note'].rstrip('.')})" if r["note"] else "") for r in mine))
    end = ["Leave something out with \"except\" and its name."] if len(rows) > 1 and not left else []
    end.append("Each change can be undone.")
    if any(r["restart"] for r in rows):
        end.append("Some work only after a restart.")
    if any(r["admin"] for r in rows):
        end.append("Windows will ask for permission once." if rep["system"] == "windows" else "The system will ask for your password.")
    if dev != HERE:
        end.append(f"The person at {d['name']} is asked too.")
    return confirm("soteria_secure", {"dev": str(m.get("dev") or ""), "id": dev, "ids": ",".join(r["id"] for r in rows)}, "\n\n".join(parts) + "\n\n" + " ".join(end), f"make {plural(len(rows), 'security change')}")


def _named(rows: list[dict], words: str) -> list[str]:
    """The checks that some words name.

    Args:
        rows (list[dict]): Rows of a report.
        words (str): Such as "remote desktop and the lock screen".

    Returns:
        list[str]: Their ids.

    Raises:
        ValueError: When a part names none, so that nothing is changed by mistake.
    """
    out: list[str] = []
    for part in re.split(r",| and | or ", words.lower()):
        w = [x for x in re.findall(r"[a-z0-9]+", part) if x not in ("the", "my", "a", "of", "is", "on", "off", "to", "turning", "turn", "changing", "change", "setting", "settings")]
        if not w:
            continue
        hit = [r["id"] for r in rows if all(x.rstrip("s") in f"{r['title']} {r['id']} {r['why']} {r['note']} {r['area']}".lower() for x in w)]
        if not hit:
            raise ValueError(f"None of the changes is called \"{part.strip()}\", so I haven't changed anything. The changes are: {'; '.join(r['title'] for r in rows)}")
        out += hit
    return out


def _made(name: str, rows: list[dict]) -> str:
    """What came of some changes.

    Args:
        name (str): The device.
        rows (list[dict]): From ``engine.change``.

    Returns:
        str: The words.
    """
    good, wait, bad = [r for r in rows if r.get("ok")], [r for r in rows if r.get("done") and not r.get("ok")], [r for r in rows if not r.get("done")]
    out = []
    if good:
        out.append(f"{plural(len(good), 'setting')} on {name[0].lower() + name[1:] if name == 'This computer' else name} {'is' if len(good) == 1 else 'are'} safer now.")
    if wait:
        out.append(f"Set, but not in force yet: {listed([r['title'] for r in wait])}. A restart may be needed, or Tamper Protection holds it back.")
    if bad:
        why = sorted({str(r.get("error") or "").rstrip(".") for r in bad} - {""})
        out.append((f"Nothing was changed: {why[0]}." if not good and not wait and len(why) == 1 else f"Not changed: {listed([r['title'] for r in bad])}" + (f" ({'; '.join(why)[:300]})." if why else ".")))
    if good or wait:
        out.append("Say \"undo soteria's changes\" to put it all back.")
    return " ".join(out) or "There was nothing to change."


@SKILLS.add("soteria_changes", r"(?:what|which settings) (?:has soteria|have you|did soteria) change[d]? (?:for (?:my )?security|to secure (?:my )?.+|on my devices)", r"(?:show|list) (?:me )?(?:soteria'?s?|(?:the |my )?security) changes")
def changes(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """What Soteria changed.

    Say, for example: "show security changes".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): Nothing.

    Returns:
        tuple[str, dict]: The list.
    """
    rows, names = engine.changes(), {d["id"]: d["name"] for d in engine.everyone()}
    if not rows:
        return "I haven't changed anything that is still in force.", {"changes": []}
    return "Changes in force:\n" + "\n".join(f"{c['id']}. {c['title']} ({names.get(c['name'], 'a removed device')}, {_when(c['at'])})" for c in rows[:40]) + "\nSay \"undo security change\" and its number to put one back.", {"changes": rows}


@SKILLS.add("soteria_undo", r"undo (?:all )?(?:of )?(?:soteria'?s?|(?:the |my )?security) changes?(?: (?:on|to) (?P<dev>.+))?", r"undo (?:soteria|security) change (?:number )?(?P<n>\d+)", r"(?:put back|undo) (?:the )?security setting (?P<what>.+)")
def undo(engine: Any, text: str, m: dict) -> Any:
    """Put Soteria's changes back.

    Say, for example: "undo security change 4".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): ``n``, ``what`` or ``dev``.

    Returns:
        Any: A question, or what was put back.

    Raises:
        ValueError: When there is nothing to undo.
    """
    engine.may_change()
    if m.get("sure"):
        nums = [int(x) for x in m["nums"].split(",")]

        def say(rows: list[dict]) -> str:
            """What came of it.

            Args:
                rows (list[dict]): From ``engine.undo``.

            Returns:
                str: The words.
            """
            bad = [r for r in rows if not r["done"]]
            return f"{plural(len(rows) - len(bad), 'change')} put back." + (f" Not put back: {listed([r['title'] for r in bad])} ({bad[0]['error'].rstrip('.')})." if bad else "")
        out = engine.in_time(lambda: engine.undo(nums), say)
        return (say(out), {"undone": out}) if out is not None else "I'm on it. If the system asks for permission on the screen, answer it there. I'll tell you when it's done."
    rows = engine.changes(_which(engine, m["dev"]) if m.get("dev") else "")
    if m.get("n"):
        rows = [c for c in rows if c["id"] == int(m["n"])]
    elif m.get("what"):
        w = m["what"].lower()
        rows = [c for c in rows if w in c["title"].lower() or w in c["check"]]
    if not rows:
        raise ValueError("There is no such change in force. Say \"show security changes\" for the list")
    return confirm("soteria_undo", {"nums": ",".join(str(c["id"]) for c in rows)}, f"I would put back {plural(len(rows), 'change')}: {'; '.join(c['title'] for c in rows[:12])}{' and more' if len(rows) > 12 else ''}. That makes the device easier to attack.", f"undo {plural(len(rows), 'security change')}")


# -- the filter ----------------------------------------------------------------------------------------------------------
_ADS = r"(?:ads?|adverts?|advertisements?|ads and trackers|trackers?|telemetry|ads and telemetry|ads,? (?:trackers,? and telemetry|telemetry,? and trackers)|tracking|malware sites)"


@SKILLS.add("soteria_filter", rf"(?:block|stop|remove|get rid of) (?:all )?(?:the )?{_ADS}(?: (?:on|in|from|for|across) (?:{_NET}|{_ALL}|my phone|my tv|my laptop|every device))?", rf"(?:turn|switch) (?P<sw>on|off) (?:the |my )?(?:{_ADS} ?(?:blocker|blocking|filter)|adblock(?:er)?|dns filter|soteria'?s? filter)", rf"(?:start|enable) (?:the |my )?(?:{_ADS} ?(?:blocker|blocking|filter)|adblock(?:er)?|dns filter)",
            rf"pause (?:the |my )?(?:{_ADS} ?(?:blocker|blocking|filter)|adblock(?:er)?|dns filter)(?: for (?P<n>\d+) (?P<u>minutes?|hours?))?", rf"(?:resume|unpause) (?:the |my )?(?:{_ADS} ?(?:blocker|blocking|filter)|adblock(?:er)?|dns filter)")
def ad_filter(engine: Any, text: str, m: dict) -> Any:
    """Block ads, trackers, telemetry and malware sites for the whole home, or stop doing so.

    Say, for example: "block ads on my wifi".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): ``sw``, ``n`` and ``u``.

    Returns:
        Any: A question, or how it went.
    """
    f = engine.filter
    if re.search(r"\b(?:pause|resume|unpause)\b", text, re.I) and not m.get("sure"):
        if not f.where:
            raise ValueError("The filter is off")
        if re.search(r"\b(?:resume|unpause)\b", text, re.I):
            f.paused = 0.0
            f._forget()
            return "The filter blocks again."
        n = min(120, int(m.get("n") or 10) * (60 if str(m.get("u") or "").startswith("hour") else 1))
        f.paused = time.time() + n * 60
        f._forget()
        return f"Nothing is blocked for {plural(n, 'minute')}. Then the filter goes on by itself."
    engine.may_change()
    off = (m.get("sw") or m.get("was")) == "off"
    if m.get("sure"):
        if off:
            engine.filter_off()
            return "The filter is off. If your router still points here, set its DNS back to automatic now, or your devices have no internet."

        def say(r: dict) -> str:
            """What came of it.

            Args:
                r (dict): The result.

            Returns:
                str: The words.
            """
            return f"The filter runs and blocks {r['size']:,} sites." + (f" {plural(len(r['bad']), 'list')} couldn't be fetched; I'll try again tomorrow." if r["bad"] else "") + "\n\n" + engine.router_steps()
        out = engine.in_time(engine.begin_filter, say)
        return (say(out), out) if out is not None else "I'm fetching the lists. If Windows asks for permission, that is for the firewall, so that your devices can reach the filter. I'll tell you when it runs."
    if off:
        if not f.where and not engine.setting("filter"):
            return "The filter is off already."
        return confirm("soteria_filter", {"was": "off"}, "I would switch the filter off. Ads, telemetry and malware sites then come through on every device, and devices whose DNS points here have no internet until you set the router's DNS back to automatic.", "switch the filter off")
    if f.where:
        n = engine.numbers(1)
        return f"The filter is on: {n['blocked']:,} of {n['asked']:,} requests blocked today.\n\n" + engine.router_steps(), n
    from modules.soteria.dns import LISTS
    return confirm("soteria_filter", {"was": "on"}, f"I would start a filter on this computer that keeps your devices away from {listed(list(dict.fromkeys(LISTS[x][0] for x in engine.lists())))}. For that I download {plural(len(engine.lists()), 'list')} from the HaGeZi project on GitHub, now and once a day, and open port 53 in this computer's firewall for your home network only; Windows asks for permission. "
                   "It counts requests and keeps the names it blocked, not the sites you visit. It can't remove ads inside YouTube, Instagram or other apps that show them from their own servers.", "start the filter")


@SKILLS.add("soteria_site", rf"(?P<do>unblock|allow|whitelist|don'?t block|block|blacklist) (?:the (?:site|website|domain) )?{_SITE}(?: (?:on|in|for) (?:{_NET}|{_ALL}))?", rf"(?:is|why is) {_SITE} (?:being )?(?P<ask>blocked)(?: by soteria)?", rf"forget (?:the )?rule for {_SITE}")
def site(engine: Any, text: str, m: dict) -> str:
    """Allow or block one site.

    Say, for example: "unblock example.com".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): ``site``, ``do`` or ``ask``.

    Returns:
        str: What applies now.
    """
    engine._rules()
    if m.get("ask"):
        s = re.sub(r"^\w+://", "", m["site"].lower()).split("/")[0]
        group, entry = engine.filter.verdict(s)
        return (f"Yes. {entry} is on the list for {group}. Say \"unblock {s}\" to let it through." if group else f"No, the filter lets {s} through.") + ("" if engine.filter.where else " The filter is off at the moment.")
    if not m.get("do"):
        return f"There is no rule of yours for {engine.rule('forget', m['site'])} any more."
    block = m["do"].lower() in ("block", "blacklist")
    s = engine.rule("block" if block else "allow", m["site"])
    return (f"{s} is blocked on every device that uses the filter." if block else f"{s} is let through.") + ("" if engine.filter.where else " This applies once the filter is on: say \"block ads on my wifi\".")


@SKILLS.add("soteria_blocked", r"(?:what|how (?:much|many ads|many trackers|many)) (?:have you|has soteria|has the filter|did you|did the filter) block(?:ed)?(?: (?P<when>today|this week|this month))?", r"who (?:is|was) (?:tracking|spying on) me(?: (?P<when>today|this week|this month))?", r"(?:show )?(?:ad ?block(?:er|ing)?|filter|tracker) (?:stats|statistics|report)(?: (?:for )?(?P<when>today|this week|this month))?")
def blocked(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """What the filter blocked.

    Say, for example: "what have you blocked today".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): ``when``.

    Returns:
        tuple[str, dict]: The numbers.

    Raises:
        ValueError: When there are none.
    """
    when = str(m.get("when") or "today")
    n = engine.numbers({"today": 1, "this week": 7, "this month": 30}[when.lower()])
    if not n["asked"]:
        raise ValueError(f"The filter answered nothing {when}." + (" Your router doesn't send the devices here yet: say \"how do I set up my router\"" if engine.filter.where else " It is off: say \"block ads on my wifi\""))
    out = f"{when[0].upper() + when[1:]} the filter blocked {n['blocked']:,} of {n['asked']:,} requests ({round(100 * n['blocked'] / n['asked'])}%): " + listed([f"{v:,} {k}" for k, v in n["groups"].items()] or ["nothing"]) + "."
    if n["names"]:
        out += " Most often: " + listed([f"{a} ({b:,})" for a, b in n["names"][:5]]) + "."
    by = [f"{k} {v.get('blocked', 0):,}" for k, v in list(n["by"].items())[:5]]
    if len(by) > 1:
        out += f" By device: {', '.join(by)}."
    around = engine.around_filter()
    return out + (f" These devices go around the filter: {listed(around)}." if around else ""), n


@SKILLS.add("soteria_router", r"how (?:do|can|should) i (?:set up|secure|protect|configure) (?:my|the) router(?: for (?:soteria|the filter|ad ?blocking))?", r"(?:show me )?(?:the )?router (?:setup|steps|settings)(?: for (?:soteria|the filter))?")
def router(engine: Any, text: str, m: dict) -> str:
    """How to set up the router.

    Say, for example: "how do i set up my router".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): Nothing.

    Returns:
        str: The steps.
    """
    return engine.router_steps() + "\n\nWhile you are signed in there:\n" + "\n".join(f"- {p['title']}. {p['how']}" for p in guide.ROUTER if p["id"] not in ("filter", "doors"))


# -- the home network ----------------------------------------------------------------------------------------------------
@SKILLS.add("soteria_network", rf"(?:who|what)(?: is|'s| all is| devices are) (?:on|using|connected to) {_NET}", rf"(?P<scan>scan) {_NET}(?: for (?:devices|intruders|open ports))?", rf"is (?:anyone|someone|anybody|somebody) (?:else )?(?:on|using|stealing) {_NET}")
def network(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Who is on the home network, and with "scan" what is open there.

    Say, for example: "who is on my wifi".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): ``scan``.

    Returns:
        tuple[str, dict]: The devices.

    Raises:
        ValueError: Without a home network.
    """
    if net.network() is None:
        raise ValueError("This computer isn't in a home network at the moment")
    rows, fresh = engine.see_network()
    new = {r["mac"] for r in fresh}
    out = f"{plural(len(rows), 'device')} on your network:\n" + "\n".join(f"- {r['name']}" + (f" ({r['ip']})" if r["name"] != r["ip"] else "") + (", new" if r["mac"] in new else "") + (", hides its real address" if r["hides"] and not r["named"] and r["name"] == r["ip"] else "") for r in rows)
    nameless = [r["ip"] for r in rows if r["name"] == r["ip"]]
    if nameless:
        out += f"\nTell me who is who with \"{nameless[0]} is the TV\"."
    data: dict = {"devices": rows}
    if m.get("scan"):
        from modules.soteria.net import DOORS
        found = net.doors([r["ip"] for r in rows])
        data["open"] = found
        by = {r["ip"]: r["name"] for r in rows}
        out += "\n\n" + ("Open doors:\n" + "\n".join(f"- {by.get(a, a)}: " + "; ".join(f"port {p}, {DOORS[p]}" for p in ps) for a, ps in found.items()) if found else "No device has one of the well-known dangerous doors open.")
        if net.upnp():
            out += "\nThe router lets any program open it to the internet (UPnP). Switch that off."
        w = net.wifi()
        if w.get("good") is False:
            out += f"\nThe Wi-Fi is protected with {w['lock']}, which isn't enough. Use WPA2 or WPA3."
    return out + ("" if engine.setting("watch") else "\nSay \"watch my network\" and I'll tell you when a new device joins."), data


@SKILLS.add("soteria_watch", rf"(?P<off>stop )?(?:watch(?:ing)?|guard(?:ing)?|monitor(?:ing)?) {_NET}(?: (?:for|against) (?:intruders|new devices|hackers))?", rf"(?:tell|warn|alert|notify) me (?:when|if) (?:a new device|someone|a stranger|an unknown device) (?:joins|connects to|gets on|is on) {_NET}")
def watch(engine: Any, text: str, m: dict) -> Any:
    """Watch the network and this computer in the background, or stop.

    Say, for example: "watch my network".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): ``off``.

    Returns:
        Any: A question, or how it is now.
    """
    engine.may_change()
    if m.get("off") or m.get("was") == "off":
        if not engine.setting("watch"):
            return "I'm not watching it."
        if not m.get("sure"):
            return confirm("soteria_watch", {"was": "off"}, "I would stop watching. New devices, a swapped router and weakened protection would go unnoticed.", "stop watching")
        engine.set("watch", False)
        return "I've stopped watching."
    if engine.setting("watch"):
        return "I'm watching already."
    if not m.get("sure"):
        return confirm("soteria_watch", {"was": "on"}, "Every ten minutes I would look who is on your network, every six hours whether this computer's protection still stands, and once a day whether something new starts by itself. You hear from me only when something is new or worse. The list of devices stays on this computer.", "watch your network and this computer")
    engine.set("watch", True)
    return "I'm watching."


@SKILLS.add("soteria_name_device", r"(?P<ip>\d{1,3}(?:\.\d{1,3}){3}|[0-9a-f]{2}(?::[0-9a-f]{2}){5}) is (?:called |my |the |our )?(?P<name>[\w][\w '.-]{0,39})")
def name_device(engine: Any, text: str, m: dict) -> str:
    """Give a device in the network a name.

    Say, for example: "192.168.1.7 is the TV".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): ``ip`` and ``name``.

    Returns:
        str: What it is called now.
    """
    d = engine.find_member(m["ip"])
    old = engine.store.one("member", d["mac"]) or {}
    engine.store.put("member", d["mac"], **{**{k: v for k, v in old.items() if k not in ("id", "name", "made", "changed")}, "label": m["name"].strip()})
    return f"{m['ip']} is called {m['name'].strip()} from now on."


@SKILLS.add("soteria_device_rule", rf"(?P<cut>cut off|disconnect|block) (?:the |my )?(?P<who>[\w .:'-]+?) from (?:the internet|{_NET})", rf"(?P<back>let) (?:the |my )?(?P<who>[\w .:'-]+?) (?:back )?(?:on|onto|into|use) (?:the internet|{_NET})(?: again)?", r"(?P<free>stop filtering|don'?t filter) (?:the |my )?(?P<who>[\w .:'-]+)", r"(?P<filter>filter) (?:the |my )?(?P<who>[\w .:'-]+?) again")
def device_rule(engine: Any, text: str, m: dict) -> Any:
    """Cut a device off from the internet, or leave it out of the filter.

    Say, for example: "cut off the TV from the internet".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): ``who`` and what to do.

    Returns:
        Any: A question, or what applies now.

    Raises:
        ValueError: When the filter is off or it is this computer.
    """
    engine.may_change()
    d = engine.find_member(m["who"])
    if d["ip"] in (net.gateway(), net.address()):
        raise ValueError("That would cut off your whole home")
    if m.get("back") or m.get("filter"):
        engine.device_rule("cut" if m.get("back") else "free", d["mac"], False)
        return f"{d['name']} {'reaches the internet again' if m.get('back') else 'is filtered again'}."
    if not engine.filter.where:
        raise ValueError("That works through the filter, and it is off. Say \"block ads on my wifi\" first")
    cut = bool(m.get("cut"))
    if not m.get("sure"):
        say = (f"I would give {d['name']} no addresses any more, so that its apps and websites stop working. This only holds while it uses the filter. To really throw a stranger out, change the Wi-Fi password." if cut else f"I would leave {d['name']} out of the filter. Ads, trackers and malware sites come through there.")
        return confirm("soteria_device_rule", {"who": d["mac"], "cut" if cut else "free": "yes"}, say, f"{'cut off' if cut else 'stop filtering'} {d['name']}")
    engine.device_rule("cut" if cut else "free", d["mac"], True)
    return f"{d['name']} is cut off. Say \"let {d['name']} back on the internet\" to undo it." if cut else f"{d['name']} isn't filtered any more. Say \"filter {d['name']} again\" to undo it."


# -- the private network -------------------------------------------------------------------------------------------------
_VPN = r"(?:my |the |a |our |soteria'?s? )?(?:own )?(?:vpn|private network)"


@SKILLS.add("soteria_vpn", rf"(?:set ?up|create|make|build|start|turn on|switch on|enable) {_VPN}(?: (?:at|with(?: the)? address|on) (?P<at>[\w.:-]+))?", rf"(?P<off>turn off|switch off|stop|disable) {_VPN}", rf"(?:is {_VPN} (?:on|running|working)|{_VPN} (?P<st>status)|who is (?:on|in) {_VPN})")
def private_network(engine: Any, text: str, m: dict) -> Any:
    """Set up your own private network, switch it, or say how it is.

    Say, for example: "set up my vpn".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): ``at`` or ``off``.

    Returns:
        Any: A question, or how it went.

    Raises:
        ValueError: When it can't be done.
    """
    v, s = engine.vpn, engine.vpn.state()
    if m.get("st") or (re.match(r"(?:is|who)\b", text, re.I) and not m.get("sure")):
        if not s:
            return "You have no private network yet. Say \"set up my vpn\"."
        now = time.time()
        return f"It is {'on' if s.get('on') else 'off'}. Devices reach it at {s['address']}, port {v.port}. In it: " + (listed([p["name"] + (" (all traffic)" if p["way"] == "all" else "") + (", seen lately" if now - engine.filter.last.get(p["ip"], 0) < 900 else "") for p in s["peers"]]) or "nobody") + ".", {"on": bool(s.get("on"))}
    engine.may_change()
    if m.get("off") or m.get("was") == "off":
        if not m.get("sure"):
            return confirm("soteria_vpn", {"was": "off"}, "I would switch your private network off. Your devices keep their keys but can't connect. Windows asks for permission.", "switch the private network off")
        out = engine.in_time(lambda: v.switch(False) or True, lambda _: "Your private network is off.")
        return "Your private network is off." if out else "Windows is asking for permission. I'll tell you when it's off."
    cfg = engine.config.get("vpn") or {}
    if m.get("sure"):
        def say(at: str) -> str:
            """What to do next.

            Args:
                at (str): The address.

            Returns:
                str: The words.
            """
            return (f"Your private network runs. Devices look for it at {at}, port {v.port}.\nTwo things are left:\n1. In the router, forward UDP port {v.port} to {net.address()}. It is the only port you need, and WireGuard doesn't answer strangers, so nobody can see that it is open.\n"
                    f"2. Compare {at} with the internet address on the router's status page. If they differ, or that one starts with 100.64 to 100.127, your provider shares one address among customers (CGNAT) and nobody can call in. Ask for a public address, or use Tailscale, which docs/OPERATIONS.md describes: it works everywhere, and this filter works through it too.\n"
                    "Then say \"add my phone to the vpn\".")
        out = engine.in_time(lambda: engine.begin_vpn(str(m.get("at") or "")), say)
        return say(out) if out else "Windows is asking for permission. I'll tell you when it runs."
    if not v.program(v.windows):
        raise ValueError("Your private network uses WireGuard, a free program that isn't installed here yet. Get it from wireguard.com/install" + (" or say \"install the program WireGuard.WireGuard\" to Tethys" if v.windows else "") + ", then ask me again")
    if s.get("on") and not m.get("at"):
        return "It runs already. Say \"add my phone to the vpn\" to let a device in."
    find = "" if m.get("at") or cfg.get("address") or s else " To find your internet address I ask api.ipify.org once."
    return confirm("soteria_vpn", {"at": m.get("at") or "", "was": "on"}, f"I would make keys for this computer and start WireGuard on UDP port {v.port}, also after a restart. It adds a firewall rule for that port. Windows asks for permission.{find} You then forward that port in the router yourself.", "start your private network")


@SKILLS.add("soteria_vpn_device", rf"(?:add|connect|invite) (?:my |the )?(?P<name>[\w .'-]+?) to {_VPN}(?: (?P<all>for (?:all|everything)|with all (?:its )?traffic|for public wi-?fi))?", rf"(?P<out>remove|kick|throw) (?:my |the )?(?P<name>[\w .'-]+?) (?:from|out of|off) {_VPN}")
def vpn_device(engine: Any, text: str, m: dict) -> Any:
    """Let a device into the private network, or take its key away.

    Say, for example: "add my phone to the vpn".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): ``name`` and what to do.

    Returns:
        Any: A question, or how it went.

    Raises:
        ValueError: When the network isn't set up.
    """
    engine.may_change()
    v, name = engine.vpn, m["name"].strip()
    if not v.state():
        raise ValueError("The private network isn't set up yet. Say \"set up my vpn\"")
    if not m.get("sure"):
        if m.get("out"):
            return confirm("soteria_vpn_device", {"name": name, "out": "yes"}, f"I would take the key of {name} away. It can't connect any more; to let it back in, it needs a new code. Windows asks for permission.", f"remove {name} from the private network")
        full = bool(m.get("all"))
        return confirm("soteria_vpn_device", {"name": name, **({"all": "yes"} if full else {})}, f"I would make a key for {name}. " + ("All its traffic goes through your home while it is connected: good on foreign Wi-Fi, but only as fast as your upload at home." if full else "Only Hestia and the filter go through it, so ads and telemetry are blocked on mobile data too and nothing gets slower.") + " Windows asks for permission.", f"add {name} to the private network")

    done = f"{name} is out." if m.get("out") else f"Install the WireGuard app on {name}, then open the Soteria page on this computer and scan the code there. It is shown for ten minutes and then gone, because it holds the device's private key." + ("" if engine.filter.where else " Also switch on the filter (\"block ads on my wifi\"): the device asks it for addresses and finds nothing without it.")
    return done if engine.in_time(lambda: engine.vpn_device(name, bool(m.get("all")), bool(m.get("out"))), lambda _: done) else "Windows is asking for permission. I'll tell you when it's done."


# -- malware -------------------------------------------------------------------------------------------------------------
@SKILLS.add("soteria_malware", r"(?:check|look|search|scan) (?:my (?:laptop|computer|pc) |this (?:laptop|computer|pc) )?for (?:malware|viruses|spyware|trojans|keyloggers|rootkits|hidden programs)(?: on (?:my|this) (?:laptop|computer|pc))?", r"(?:do i have|is there) (?:any |a )?(?:malware|virus(?:es)?|spyware|trojans?|keyloggers?)(?: on (?:my|this) (?:laptop|computer|pc))?", r"what suspicious programs start (?:by themselves|with (?:my laptop|windows))")
def malware_look(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Look for programs that shouldn't be there.

    Say, for example: "check for malware".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): Nothing.

    Returns:
        tuple[str, dict]: What was found.
    """
    try:
        rows = malware.autostarts()
        threats = malware.found() if engine.shield.system == "windows" else []
    except OSError as exc:
        raise ValueError(str(exc)) from exc
    for r in rows:
        if not r["odd"]:
            engine.store.put("start", malware.mark(r), what=r["name"])
    odd, live = [r for r in rows if r["odd"]], [t for t in threats if t["active"]]
    out = [f"{plural(len(rows), 'program')} start{'s' if len(rows) == 1 else ''} by {'itself' if len(rows) == 1 else 'themselves'}; " + (f"{len(odd)} look{'s' if len(odd) == 1 else ''} suspicious:\n" + "\n".join(f"- {r['name']} ({r['where']}): {', '.join(r['odd'])}. {r['path']}" for r in odd[:10]) if odd else "none looks suspicious.")]
    if live:
        out.append("Defender reports malware that is still active:\n" + "\n".join(f"- {t['name']}: {t['where']}" for t in live[:10]) + "\nOpen Windows Security and choose Start actions.")
    elif threats:
        out.append(f"Defender last stopped {threats[0]['name']} on {threats[0]['at']}. It is no longer active.")
    if odd:
        out.append("If you don't know one of them, ask \"is setup.exe safe\" with its full path in quotes, or say \"quarantine\" and the path. An odd place doesn't prove malware.")
    out.append("This looks at what starts by itself, not at every file." + (" For that say \"run a full Defender scan\" to Tethys. For what hides from Windows, use Windows Security, Scan options, Microsoft Defender Antivirus (offline scan)." if engine.shield.system == "windows" else ""))
    return "\n\n".join(out), {"odd": odd, "threats": threats}


def _path(words: str) -> Path:
    """The file some words name.

    Args:
        words (str): A path in quotes, or a file's name in Downloads or on the desktop.

    Returns:
        Path: The file.

    Raises:
        ValueError: When there is none.
    """
    w = words.strip().strip("\"'“”")
    p = Path(w).expanduser()
    for f in (p, *(Path.home() / d / w for d in ("Downloads", "Desktop", "Documents"))):
        try:
            if (f.is_absolute() or f != p) and f.is_file():
                return f
        except OSError:
            continue
    raise ValueError(f"I can't find \"{w}\". Give the full path in quotes, or a file's name in Downloads, Desktop or Documents")


@SKILLS.add("soteria_file", r"is (?!.*https?://)(?:the file )?(?P<file>\"[^\"]+\"|[^\"]+\.\w{1,5}) (?:safe|malware|a virus|dangerous|infected|safe to open)", r"(?:check|scan) (?:the file )?(?P<file>\"[^\"]+\"|[^\"]+\.\w{1,5}) for (?:malware|viruses|a virus)")
def file_look(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Judge one file without opening it.

    Say, for example: "is setup.exe safe".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): ``file``.

    Returns:
        tuple[str, dict]: The verdict.
    """
    p = _path(m["file"])
    try:
        r = malware.look_at(p)
    except OSError as exc:
        raise ValueError(f"I can't read {p.name}: {exc.strerror or exc}") from exc
    if r["bad"]:
        return f"Defender says {p.name} is malware. Don't open it. Say \"quarantine \"{p}\"\" and I'll take it away.", r
    seen = "Defender finds nothing in it" if r["scan"] == 0 else "No antivirus here could check it"
    out = f"{seen}." + (f" It is signed by {r['by']}." if r["signed"] == "Valid" else "") + (f" Be careful: {listed(r['odd'])}." if r["odd"] else "") + (f" It came from {r['from'][:150]}." if r["from"] else "")
    return out + f" That is no proof. For a second opinion, search for its fingerprint on virustotal.com; that way the file itself stays here: {r['sha256']}", r


@SKILLS.add("soteria_quarantine", r"quarantine (?P<file>\"[^\"]+\"|[^\"]+\.\w{1,5})", r"(?P<list>show|list|what is in) (?:the |my )?quarantine", r"(?P<back>release|restore|put back) (?:number |file )?(?P<n>\d+) from (?:the )?quarantine")
def quarantine(engine: Any, text: str, m: dict) -> Any:
    """Put a file where it can't run, or give it back.

    Say, for example: "quarantine setup.exe".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): ``file``, ``list`` or ``n``.

    Returns:
        Any: A question, the list, or what was done.
    """
    q = engine.quarantine
    if m.get("list"):
        rows = q.files()
        return ("In quarantine:\n" + "\n".join(f"{r['id']}. {r['path']} ({_when(r['at'])})" for r in rows) + "\nSay \"release 1 from quarantine\" to put one back.") if rows else "The quarantine is empty.", {"files": rows}
    engine.may_change()
    if m.get("n"):
        note = next((r for r in q.files() if r["id"] == int(m["n"])), None)
        if note is None:
            raise ValueError(f"Nothing in quarantine has the number {m['n']}")
        if not m.get("sure"):
            return confirm("soteria_quarantine", {"n": m["n"], "back": "yes"}, f"I would put {note['path']} back, where it can run again.", "release a file from quarantine")
        return f"{q.back(int(m['n']))['path']} is back."
    p = _path(m["file"])
    if not m.get("sure"):
        return confirm("soteria_quarantine", {"file": f"\"{p}\""}, f"I would move {p} into quarantine, where it can't run. You can take it back later.", f"quarantine {p.name}")
    return f"{p.name} is in quarantine as number {q.put(p)['id']}."


# -- the whole picture ---------------------------------------------------------------------------------------------------
@SKILLS.add("soteria_status", r"(?:what is |show )?(?:my |soteria'?s? )(?:security|protection) (?:status|score|overview)", r"soteria status", r"am i (?:safe|protected|secure)(?: from hackers)?", r"(?:open|show)(?: me)? soteria", r"how (?:is|are) (?:my (?:security|protection)|all my devices protected)")
def status(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Everything at a glance.

    Say, for example: "am i safe".

    Args:
        engine (Any): Soteria.
        text (str): The request.
        m (dict): Nothing.

    Returns:
        tuple[str, dict]: The state of each device, the filter, the watch and the private network.
    """
    reps = [engine.report(d["id"]) for d in engine.everyone()]
    done = [r for r in reps if r["score"] is not None]
    out = ["\n".join(f"- {r['name']}: {r['score']} of 100" + (f", {plural(n, 'thing')} open" if (n := sum(x["state"] == "open" and not x["strict"] for x in r["rows"])) else "") for r in done)] if done else []
    rest = [r["name"] for r in reps if r["score"] is None]
    if rest:
        out.append(f"Not checked yet: {listed(rest)}. Say \"check the security of\" and the name.")
    n, v = engine.numbers(1), engine.vpn.state()
    out.append((f"The filter is on and blocked {n['blocked']:,} requests today." if engine.filter.where else "The filter for ads and telemetry is off.") + (" I'm watching your network." if engine.setting("watch") else " I'm not watching your network.") + (f" Your private network is {'on' if v.get('on') else 'off'}." if v else ""))
    out.append("The Soteria page shows everything and lets you choose. No device is unhackable: keep backups, and never give a code or a password to someone who asks for it.")
    return "\n\n".join(out), {"scores": {r["name"]: r["score"] for r in reps}}

from modules.soteria import api_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(api_skills.SKILLS.items)

from modules.soteria import fortress_skills  # noqa: E402

SKILLS.items.update(fortress_skills.SKILLS.items)
