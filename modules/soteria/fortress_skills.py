"""
modules/soteria/fortress_skills.py

The fortress in words: raise the bubble, lock everything down, post the guards, and the small tools of a security suite. Whatever
changes something is shown first and waits for your yes.
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from core.request_origin import remote_origin
from core.skills import Skills, confirm, listed, plural
from modules.soteria import care, dns, identity, net, safebox, sentry
from modules.soteria.api_skills import _tricks
from modules.soteria.bubble import BY_HAND, LEVELS
from modules.soteria.engine import HERE
from modules.soteria.fortress import GUARDS, MISSING

SKILLS = Skills("soteria")
_ME = r"(?:my (?:laptop|computer|pc)|this (?:laptop|computer|pc)|everything|yourself|hestia)"
_TIME = r"(?: for (?P<n>\d+|an?|half an) (?P<u>minutes?|hours?|hour))?"
_WAIT = "Windows is asking for permission. I'll tell you when it's done."


def _minutes(m: dict, usual: float) -> float:
    """How long something shall last.

    Args:
        m (dict): ``n`` and ``u``.
        usual (float): When nothing is said.

    Returns:
        float: Minutes, at most a day.
    """
    if not m.get("n"):
        return usual
    n = {"a": 1, "an": 1, "half an": 0.5}.get(m["n"].lower()) or float(m["n"])
    return max(1.0, min(1440.0, n * (60 if m["u"].lower().startswith("hour") else 1)))


def _file(words: str, endings: str = "") -> Path:
    """The file that some words name.

    Args:
        words (str): Its path, or its name in one of your folders.
        endings (str): What it must end in. Defaults to ``''``.

    Returns:
        Path: It.
    """
    from modules.soteria.skills import _path
    p = _path(words)
    if endings and not p.name.lower().endswith(endings):
        raise ValueError(f"{p.name} isn't a {endings} file")
    return p


@SKILLS.add("soteria_fortress", r"(?:full power|maximum (?:protection|security|defen[cs]e)|raise (?:the |all )?(?:shields|defen[cs]es)|(?:build|raise|be|become|activate|start) (?:my |the |a |an )?(?:impregnable )?(?:fortress|impregnable)|protect me (?:completely|with everything(?: you have)?)|activate (?:all|every)(?: security)? (?:layers?|protection))",
            r"(?:which|what) (?:layers of )?(?P<list>protection|defen[cs]es?|security layers?|layers)(?: of protection)? (?:do i have|are (?:on|up|active)|is (?:on|up|active))", r"(?:compare|how do you compare|are you (?:better|as good)) (?P<vs>.*(?:norton|mcafee|bitdefender|kaspersky|antivirus|security suites?).*)", r"can you replace (?P<vs2>norton|mcafee|bitdefender|kaspersky|my antivirus)")
def fortress(so: Any, text: str, m: dict) -> Any:
    """Everything at once: the safe settings, the bubble and all guards. Or what is up, and what the paid suites have beyond it.

    Say, for example: "raise the shields".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): ``list`` or ``vs`` only look.

    Returns:
        Any: A question, the layers, or what was done.
    """
    rows = so.layers()
    if m.get("list") or m.get("vs") or m.get("vs2"):
        up, down = [r for r in rows if r["up"]], [r for r in rows if r["up"] is False]
        out = [f"{len(up)} of {len(up) + len(down)} layers are up" + (": " + listed([r["name"].lower() if r["name"] != r["name"].upper() else r["name"] for r in up]) if up else "") + "."]
        if down:
            out.append("Not up:\n" + "\n".join(f"- {r['name']}: say \"{r['say']}\"" for r in down))
        if m.get("list"):
            return "\n\n".join(out), {"up": [r["id"] for r in up], "down": [r["id"] for r in down]}
        out.append("Tools for when you need them: " + listed([r["name"].lower() for r in rows if r["up"] is None]) + ".")
        out.append("What McAfee, Bitdefender Total Security, Norton 360 Deluxe and Kaspersky Plus have and I don't:\n" + "\n".join(f"- {x}" for x in MISSING))
        out.append("Don't run two antivirus programs at once: with one of theirs installed, Defender steps back and I leave its settings alone.")
        out = ["Their everyday protection, yes. " + out[-2], *out[:-2], out[-1]]
        return "\n\n".join(out), {"up": [r["id"] for r in up], "missing": list(MISSING)}
    so.may_change()
    if so.shield.system == "mac":
        raise ValueError("On a Mac I can check, guide and watch, but not raise the bubble. Say \"secure my laptop\" and \"post the guards\"")
    if not m.get("sure"):
        so.look(HERE)
        plan = so.plan(HERE)
        guards = [g for g in GUARDS if g not in so.guards()]
        parts = [f"- Put {plural(len(plan), 'setting')} right: {listed([r['title'][0].lower() + r['title'][1:] for r in plan[:5]])}" + (f" and {len(plan) - 5} more" if len(plan) > 5 else "")] if plan else []
        parts += [f"- Raise the bubble: {LEVELS['guard'][1]}"] if not so.bubble.state()["level"] else []
        parts += [f"- Post {plural(len(guards), 'guard')}: {listed([GUARDS[g] for g in guards])}. If something starts to encrypt your files, I freeze that program and tell you; I never end or delete anything by myself."] if guards else []
        parts += ["- Watch your network for new devices and a swapped router"] if not so.setting("watch") else []
        if not parts:
            left = [r for r in rows if r["up"] is False]
            return "Everything that I can raise by myself is up." + ((" What is left needs you:\n" + "\n".join(f"- {r['name']}: say \"{r['say']}\"" for r in left)) if left else ""), {"left": [r["id"] for r in left]}
        return confirm("soteria_fortress", {"ids": ",".join(r["id"] for r in plan)}, "I would build the fortress round this computer:\n" + "\n".join(parts) + "\n\nEverything can be undone (\"undo security changes\", \"open the bubble\", \"stand down the guards\"). The computer asks for administrator rights twice.", "build the fortress")

    def work() -> list[str]:
        """Do all of it; one part that fails doesn't stop the others.

        Returns:
            list[str]: What came of it.
        """
        out = []
        ids = [i for i in (m.get("ids") or "").split(",") if i]
        for name, do in ((f"{plural(len(ids), 'setting')}", lambda: f"{sum(bool(r.get('ok')) for r in so.change(HERE, ids))} of {plural(len(ids), 'setting')} put right" if ids else ""),
                         ("the bubble", lambda: "" if so.bubble.state()["level"] else (raise_level(so, "guard"), "the bubble is up")[1]),
                         ("the guards", lambda: "; ".join(["the guards stand", *so.post(list(GUARDS))])), ("the watch", lambda: (so.set("watch", True), "I watch your network")[1])):
            try:
                out += [x] if (x := do()) else []
            except (ValueError, OSError) as exc:
                out.append(f"{name} didn't work: {str(exc).rstrip('.')}")
        return out
    say = lambda rows_: "\n".join(f"- {x[0].upper() + x[1:]}." for x in rows_) + "\nNext: \"block ads on my wifi\", \"set up a safe box\" and \"watch my email address for leaks\". No wall is unbreakable; most break-ins today begin with a person who is talked into something. If a message or call wants something from you, ask me first."                    # noqa: E731
    got = so.in_time(work, say, 60.0)
    return (say(got), {"done": got}) if got is not None else _WAIT


def raise_level(so: Any, level: str, minutes: float = 0, trial: bool = False) -> dict:
    """Raise a level and remember it.

    Args:
        so (Any): Soteria.
        level (str): Of ``LEVELS``.
        minutes (float): How long; 0 for always. Defaults to ``0``.
        trial (bool): Whether it goes unless you keep it. Defaults to ``False``.

    Returns:
        dict: The state.
    """
    s = so.bubble.raise_to(level, minutes, trial, dns=level != "isolation" and bool(so.filter.where) and so.local_dns())
    so.set("bubble", level)
    return s


@SKILLS.add("soteria_bubble", r"(?:raise|create|make|build|start|turn on|switch on|activate|put up) (?:the |a |my |your )?(?:own )?(?:security |protective |protection )?(?P<g>bubble|force ?field)(?: around (?:me|" + _ME + r"))?" + _TIME,
            r"(?:(?:go into|activate|start|enable|begin|enter|switch to) )?(?:the )?(?:full |total )?(?P<l>lock ?down|adx(?: florence)?|supermax|(?:the )?kyln)(?: mode| level)?" + _TIME, r"(?:put|send|lock|throw) " + _ME + r" (?:in|into|to) (?:the )?(?P<l2>lock ?down|adx(?: florence)?|kyln)" + _TIME,
            r"(?:(?:go into|activate|start|enter|open|switch to) )?(?:the )?(?P<i>phantom zone|isolation(?: mode)?)" + _TIME, r"(?:put|send|throw) " + _ME + r" (?:in|into|to) (?:the )?(?P<i2>phantom zone|isolation)" + _TIME, r"(?P<i3>cut (?:off )?(?:the |my |all )?(?:internet|connections?|network)(?: (?:now|completely|immediately))?|isolate " + _ME + r")" + _TIME,
            r"(?P<t>(?:turn on |switch on |activate )?(?:the |my )?(?:vpn )?kill ?switch|only through the (?:tunnel|vpn))", r"(?P<o>(?:open|lower|remove|drop|end|leave|stop|switch off|turn off|exit) (?:the |my )?(?:bubble|force ?field|lock ?down|phantom zone|isolation|adx|kyln|(?:vpn )?kill ?switch)(?: mode)?|let me out(?: of the (?:phantom zone|kyln|bubble|lockdown))?)", r"(?P<k>keep (?:the |it |this )?(?:lock ?down|kill ?switch|locked(?: down)?|tunnel only))",
            r"(?:let|allow) (?P<a>[\"“'].+?[\"”']|[A-Za-z]:\\.+?\.exe|/\S+) (?:through|out)(?: (?:in|during) (?:the )?lock ?down)?", r"(?P<st>(?:is|what is|how is) the (?:bubble|lock ?down)(?: (?:up|on|status|level))?|bubble status)")
def bubble(so: Any, text: str, m: dict) -> Any:
    """A wall round this computer in four strengths: the bubble, tunnel only, lockdown and isolation. Or open it again.

    Say, for example: "raise the bubble".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): Which level, how long, or ``o`` to open, ``k`` to keep, ``a`` a program to let through.

    Returns:
        Any: A question, or how it stands.
    """
    s, low = so.bubble.state(), text.lower()
    if m.get("st"):
        left = f" for another {plural(max(1, round((s['until'] - time.time()) / 60)), 'minute')}" if s["until"] else ""
        return (f"Up: {LEVELS[s['level']][0]}{left}. {LEVELS[s['level']][1]}" if s["level"] else "The bubble is open: the firewall works as Windows set it. Say \"raise the bubble\", \"lockdown\" or \"phantom zone\"."), {"level": s["level"]}
    so.may_change()
    if m.get("a"):
        p = so.bubble.let(m["a"])
        return f"{Path(p).name} may go out in a lockdown." + (" Say \"lockdown\" again, so that it counts now." if s["level"] == "lockdown" else ""), {"program": p}
    if m.get("o") or m.get("do") == "open":
        if not s["level"]:
            return "It is open already."
        if not m.get("sure"):
            return confirm("soteria_bubble", {"do": "open"}, f"I would take {LEVELS[s['level']][0]} away and put the firewall back exactly as it was before. The computer asks for administrator rights.", "open the bubble")
        ok = so.in_time(lambda: (so.bubble.open(), so.set("bubble", ""), True)[-1], lambda _: "The firewall is as it was before.")
        return "The firewall is as it was before." if ok else _WAIT
    if m.get("k") or m.get("do") == "keep":
        if not s["trial"]:
            raise ValueError("Nothing is on trial right now")
        ok = so.in_time(lambda: (so.bubble.keep(), True)[-1], lambda _: "Kept until you open it.")
        return f"{LEVELS[s['level']][0].capitalize()} stays until you say \"open the bubble\"." if ok else _WAIT
    level = m.get("level") or ("tunnel" if m.get("t") else "isolation" if m.get("i") or m.get("i2") or m.get("i3") else "lockdown" if m.get("l") or m.get("l2") else "guard")
    if level not in LEVELS:
        raise ValueError("I know the bubble, tunnel only, lockdown and isolation")
    trial = level in ("tunnel", "lockdown") and not m.get("n") and not m.get("mins")
    mins = float(m["mins"]) if m.get("mins") else _minutes(m, {"isolation": 30, "lockdown": 5, "tunnel": 5}.get(level, 0))
    if not m.get("sure"):
        how = f"I would raise {LEVELS[level][0]} round this computer. {LEVELS[level][1]}"
        if level == "lockdown":
            how += f" On the list now: {listed(list(dict.fromkeys(Path(p.replace(chr(92), '/')).name for p in so.bubble.programs())))}, and Windows' own updates. Let another one through with its path: allow \"C:\\...\\program.exe\" through."
        if level == "tunnel":
            name = so.bubble.tunnel()[0]
            if not name:
                raise ValueError("There is no tunnel on this computer yet. Cloudflare WARP is free and without a limit: say \"set up a tunnel\"")
            how += f" The tunnel is {name}; it must be connected."
        words = "kill switch" if level == "tunnel" else "lockdown"
        how += f" It is on trial for {plural(round(mins), 'minute')}: if you don't say \"keep the {words}\" by then, the computer takes it back by itself, even if I don't run." if trial else f" It ends by itself after {plural(round(mins), 'minute')}, even if I don't run." if mins else " It stays until you open it."
        how += f" Should anything go wrong: {BY_HAND.get(so.bubble.system, '')}. The computer asks for administrator rights."
        return confirm("soteria_bubble", {"level": level, **({"mins": str(mins)} if mins and not trial else {})}, how, f"raise {LEVELS[level][0]}")
    trial = trial or (level in ("tunnel", "lockdown") and not m.get("mins"))
    done = f"Up: {LEVELS[level][0]}." + (f" Say \"keep the {'kill switch' if level == 'tunnel' else 'lockdown'}\" within {plural(round(mins), 'minute')} if everything works." if trial else f" It ends in {plural(round(mins), 'minute')}." if mins else "") + (" Say \"open the bubble\" to end it at once." if level != "guard" else "")
    del low
    return (done, {"level": level}) if so.in_time(lambda: (raise_level(so, level, mins, trial), True)[-1], lambda _: done) else _WAIT


@SKILLS.add("soteria_guards", r"(?:post|set up|raise|call|activate|turn on|switch on) (?:the |my |all )?(?:guards|sentries|trip ?wires|decoys|honeypots?)", r"(?P<off>(?:stand down|dismiss|remove|turn off|switch off|stop) (?:the |my |all )?(?:guards|sentries|trip ?wires|decoys|honeypots?))", r"(?P<one>protect (?:me|my files) (?:from|against) ransomware|(?:watch|guard) my (?:camera|webcam|microphone)|(?:scan|check) (?:every )?usb (?:sticks?|drives?)(?: (?:automatically|when i plug (?:them|it) in))?)",
            r"(?P<go>let (?:the )?frozen programs? (?:go on|run|continue)|unfreeze (?:the )?programs?)", r"(?P<end>(?:end|kill|stop) (?:the )?frozen programs?)", r"(?P<st>(?:show|what are) (?:the |my )?(?:security )?alarms|what did the guards (?:see|find|report)|are the guards (?:up|on|posted))")
def guards(so: Any, text: str, m: dict) -> Any:
    """Guards that stand day and night: false doors, false papers, the seal, camera and microphone, USB sticks. And their alarms.

    Say, for example: "post the guards".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): ``off``, ``one``, ``go``, ``end`` or ``st``.

    Returns:
        Any: A question, the alarms, or what was done.
    """
    if m.get("st"):
        rows = sorted(so.store.all("alarm"), key=lambda r: -r["id"])[:8]
        have = so.guards()
        return (f"On guard: {listed([GUARDS[g] for g in have])}." if have else "No guards are posted. Say \"post the guards\".") + ("\nLately:\n" + "\n".join(f"- {time.strftime('%d %b %H:%M', time.localtime(r['at']))}: {r['text']}" for r in rows) if rows else " Nothing was reported."), {"guards": have, "alarms": len(rows)}
    so.may_change()
    if m.get("go") or m.get("end"):
        names = so.frozen()
        if not names:
            return "No program is frozen."
        if m.get("end") and not m.get("sure"):
            return confirm("soteria_guards", {"end": "yes"}, f"I would end {listed(names)}. What it hasn't saved is lost.", "end the frozen program")
        names = so.frozen(bool(m.get("end")))
        if m.get("end"):
            return f"{listed(names)}: ended. Now say \"run a full virus scan\"."
        return f"{listed(names)}: going on again."
    if m.get("off"):
        so.dismiss(list(GUARDS))
        return "The guards are gone, and so are their false papers and doors."
    one = str(m.get("one") or "").lower()
    which = m["which"].split(",") if m.get("which") else ["papers"] if "ransom" in one else ["eyes"] if re.search(r"camera|webcam|microphone", one) else ["usb"] if "usb" in one else list(GUARDS)
    if not m.get("sure"):
        words = {"doors": "False doors: ten ports on this computer that only an attacker would try. Whoever knocks is reported. Windows may ask whether Python may be reached in private networks; say yes, or nobody can knock.", "papers": "False papers: four hidden files each in Documents, Desktop and Pictures. Ransomware changes them; then I freeze the program that is writing and tell you. I never end or delete anything by myself.",
                 "seal": "The seal: I compare administrators, root certificates, proxy, hosts file and name servers every 15 minutes, and tell you when a remote control program such as AnyDesk runs.", "eyes": "Camera and microphone: I tell you about each program that uses them for the first time.", "usb": "USB sticks: Defender scans each one when it is plugged in."}
        return confirm("soteria_guards", {"which": ",".join(which)}, "I would post:\n" + "\n".join(f"- {words[g]}" for g in which) + "\n\nThey need no administrator rights and send nothing anywhere. \"Stand down the guards\" removes them.", f"post {plural(len(which), 'guard')}")
    notes = so.post(which)
    return f"{'The guards stand' if len(which) > 1 else GUARDS[which[0]][0].upper() + GUARDS[which[0]][1:] + ': on guard'}." + ("\n" + "\n".join(notes) if notes else ""), {"guards": so.guards()}


@SKILLS.add("soteria_camera", r"(?:who|what|which (?:apps?|programs?)) (?:is|are|has|have|was|were)? ?(?:using|used|uses|use|accessing|accessed|watching me through|listening (?:to me )?through|on) my (?:camera|webcam|microphone|mic)(?: (?:and|or) (?:my )?(?:microphone|mic|camera|webcam))?", r"(?:is|are) (?:my (?:camera|webcam|microphone|mic) (?:on|in use|being used)|(?:someone|somebody|anyone|anybody|something) (?:watching|listening to|spying on) me)")
def camera(so: Any, text: str, m: dict) -> tuple[str, dict]:
    """Which programs use the camera or microphone, now and lately.

    Say, for example: "who is using my camera".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): Nothing.

    Returns:
        tuple[str, dict]: The list.
    """
    rows = sentry.eyes(system=so.shield.system)
    now, past = [r for r in rows if r["now"]], [r for r in rows if not r["now"]][:8]
    name = lambda r: "camera" if r["what"] == "webcam" else "microphone"                       # noqa: E731
    out = ("Right now: " + listed([f"{r['app']} ({name(r)})" for r in now]) + ".") if now else "Nobody uses your camera or microphone right now."
    out += ("\nLately:\n" + "\n".join(f"- {r['app']}: {name(r)}, {time.strftime('%d %b %H:%M', time.localtime(r['at']))}" for r in past)) if past else ""
    remote = sentry.remote_control()
    out += f"\nCareful: {listed(remote)} is running, a program with which others can use this computer." if remote else ""
    return out + ("" if "eyes" in so.guards() else "\nSay \"guard my camera\" and I'll tell you about every new program that uses them.") + (" This is what Windows writes down; a program that breaks into Windows itself could hide." if so.shield.system == "windows" else ""), {"now": now, "remote": remote}


@SKILLS.add("soteria_talking", r"(?:which|what) (?:programs?|apps?) (?:are |is )?(?:talk(?:ing|s)?|send(?:ing|s)? (?:data )?|connect(?:ed|ing|s)?|phon(?:ing|es) home)(?: (?:to|on|over|with))?(?: the)? ?(?:internet|home|outside|online|data)?(?: right now| now)?", r"(?:who|what) is my (?:laptop|computer|pc) talking to")
def talking(so: Any, text: str, m: dict) -> tuple[str, dict]:
    """Which programs hold connections to the internet right now.

    Say, for example: "which programs are talking to the internet".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): Nothing.

    Returns:
        tuple[str, dict]: The list.
    """
    rows, usual = sentry.talking(), re.compile(r"\\(?:Windows|Program Files)|^/usr")
    if not rows:
        return "No program holds a connection to the internet that I can see.", {"rows": []}
    return "Connected right now:\n" + "\n".join(f"- {r['program']}: {plural(len(r['to']), 'address', 'addresses')}" + (f", {r['path']}" if r["path"] and not usual.search(r["path"]) else "") for r in rows[:15]) + "\nA path is shown where a program lies in an unusual place. \"Lockdown\" stops all but the ones you allow; \"check the address\" and a number says whose it is.", {"rows": rows}


@SKILLS.add("soteria_leaks", r"(?:has|have|was|is|did) (?:my |the )?(?:e-?mail(?: address)?|account)? ?(?P<m>\S+@\S+?) (?:been |get )?(?:leaked|hacked|breached|pwned|in (?:a|any) (?:leak|breach|data breach))", r"(?:check|search|scan)(?: the dark web)?(?: for)? (?P<m2>\S+@\S+?)(?: (?:for|in) (?:leaks|breaches|data breaches|the dark web))?", r"(?P<w>watch|monitor) (?:my )?(?:e-?mail(?: address)? )?(?P<m3>\S+@\S+?)?(?:my e-?mail(?: address(?:es)?)?)? ?(?:for (?:leaks|breaches)|on the dark web)",
            r"(?P<off>stop (?:watching|monitoring)) (?P<m4>\S+@\S+?)(?: for leaks)?", r"(?:am i|is my e-?mail) (?:in (?:a|any) (?:leak|data breach)|on the dark web)")
def leaks(so: Any, text: str, m: dict) -> Any:
    """Whether an e-mail address stands in a known leak, and a daily look from now on.

    Say, for example: "watch me@example.com for leaks".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): An address, ``w`` to watch it, ``off`` to stop.

    Returns:
        Any: A question before an address goes out, or the leaks.
    """
    mail = next((m[k] for k in ("m", "m2", "m3", "m4") if m.get(k)), "").strip("<>.,?\"'").lower()
    if not mail:
        have = [r["name"] for r in so.store.all("mail")]
        if not have:
            raise ValueError("Which address? Such as \"watch me@example.com for leaks\"")
        mail = have[0]
    old = so.store.one("mail", mail)
    if m.get("off"):
        if old:
            so.store.drop(old["id"])
        return f"I no longer look for {mail}."
    if not old and not m.get("sure"):
        return confirm("soteria_leaks", {"m": mail, **({"w": "yes"} if m.get("w") else {})}, f"I would ask XposedOrNot whether {mail} stands in a known leak" + (", once a day from now on, and tell you about new ones" if m.get("w") else "") + ". The address goes to that service; nothing else does.", f"look for {mail} in leaks")
    rows = identity.leaks(mail)
    if m.get("w") or old:
        so.store.put("mail", mail, known=sorted({r["name"] for r in rows}))
    if not rows:
        return f"{mail} stands in no leak that XposedOrNot knows." + (" I'll look every day." if m.get("w") else ""), {"leaks": []}
    pw = [r for r in rows if any("password" in w.lower() for w in r["what"])]
    return (f"{mail} stands in {plural(len(rows), 'leak')}, {len(pw)} of them with passwords:\n" + "\n".join(f"- {r['name']} ({r['year'] or 'year unknown'}): {', '.join(r['what'][:5])}" for r in rows[:10]) + (f"\n- and {len(rows) - 10} older ones" if len(rows) > 10 else "")
            + "\nChange the password at each of them, and wherever you used the same one; switch on sign-in in two steps." + (" I'll look every day." if m.get("w") else "")), {"leaks": rows}


@SKILLS.add("soteria_passwords", r"(?:check|audit|test) (?:my |the )?passwords (?:in|from) (?:the file )?(?P<f>[\"“']?.+?\.csv[\"”']?)", r"(?:check|test|is) my password.*", r"are my passwords (?:safe|leaked|strong|weak)", r"(?:make|create|generate|invent|give me|suggest) (?:me )?(?:a |an )?(?P<new>(?:new |strong |safe |secure |random |good |long )*(?:password|passphrase|pass phrase))(?: (?:with|of) (?P<n>\d+) (?:characters|signs|letters))?(?: (?P<w>(?:from|of|with|using) words|i can remember|that i can remember))?")
def passwords(so: Any, text: str, m: dict) -> Any:
    """Which of your logins need a new password, from an exported file; or a new password.

    Say, for example: "check the passwords in passwords.csv".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): ``f`` a file, or ``new``.

    Returns:
        Any: The findings, without any password in them, or a new password.
    """
    if m.get("new"):
        words = bool(m.get("w") or "phrase" in m["new"])
        p = identity.invent(words, int(m.get("n") or 20))
        if remote_origin():
            return "I don't send passwords to another device. The Soteria page makes one on the device that shows it."
        return f"{p}\nMade by chance, on this computer. Put it into your password manager now; I don't keep it, but this chat's history may. The Soteria page makes one that is kept nowhere.", {}
    if not m.get("f"):
        return ("Don't tell me a password here: what you say is kept in the chat's history. On the Soteria page there is a field for one password; it is kept nowhere. For all of them: export them from the browser (Settings, Passwords, Export) and say \"check the passwords in passwords.csv\"."), {}
    p = _file(m["f"], ".csv")
    d = identity.judge_export(identity.read_export(p))
    out = [f"{plural(d['count'], 'login')} in {p.name}."]
    if d["leaked"]:
        out.append(f"In leaked lists, so change these first ({len(d['leaked'])}):\n" + "\n".join(f"- {s}: seen {n:,} times" for s, n in d["leaked"][:12]))
    if d["same"]:
        out.append("One password for several sites:\n" + "\n".join(f"- {listed(g[:8])}" for g in d["same"][:8]))
    if d["weak"]:
        out.append(f"Weak ({len(d['weak'])}):\n" + "\n".join(f"- {s}: {w}" for s, w in d["weak"][:10]))
    if len(out) == 1:
        out.append("None is leaked, weak or used twice.")
    if d["unasked"]:
        out.append(f"{plural(d['unasked'], 'password')} couldn't be compared with the leaked lists, because the service didn't answer.")
    return "\n\n".join(out) + f"\n\nThat file holds every password in plain text. Say \"shred {p.name}\" now, with the whole path if I can't find it.", {k: d[k] for k in ("count", "leaked", "weak", "unasked")}


@SKILLS.add("soteria_scam", r"(?:is|could|might) (?:this|it)(?: message| sms| text| e-?mail| call)? (?:be )?(?:a |an )?(?:scam|fraud|phishing|fake|genuine|real|legit)(?: message| sms)?\s*[:?\n-]+\s*(?P<t>.+)", r"(?:check|judge|look at) (?:this|the following) (?:message|sms|text|e-?mail|whatsapp(?: message)?)(?: for (?:scams?|fraud|phishing))?\s*[:\n-]+\s*(?P<t2>.+)", r"(?:i got|i received) (?:this|a) (?:message|sms|e-?mail|call|whatsapp)(?: that says| saying)?\s*[:\n]+\s*(?P<t3>.+)")
def scam(so: Any, text: str, m: dict) -> tuple[str, dict]:
    """Whether a message wants to trick you. It is judged on this computer.

    Say, for example: "is this a scam: your electricity will be cut tonight, call this number".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): The message.

    Returns:
        tuple[str, dict]: The verdict and what speaks for it.
    """
    t = m.get("t") or m.get("t2") or m.get("t3") or ""
    d = identity.scam(t, _tricks)
    if d["level"] == "none":
        return "I see none of the usual tricks" + (f", but {plural(len(d['links']), 'link')} in it; say \"check the link {d['links'][0]}\" before you open it" if d["links"] else "") + ". That is no proof: if it wants money, a code or your data, call the sender on a number that you already know.", d
    head = "That is almost certainly a scam." if d["level"] == "scam" else "Be careful, this has signs of a scam."
    return head + "\n" + "\n".join(f"- {w}" for w in d["why"]) + "\nDon't answer, don't open the link, don't pay. Ask the bank or company on the number from its own site." + (" If money is gone already, call 1930 at once (India's cybercrime helpline) and report it on cybercrime.gov.in; in the first hours a transfer can often be stopped." if d["level"] == "scam" else ""), d


@SKILLS.add("soteria_scan", r"(?:run|do|start|make) (?:a |an )?(?P<k>quick|full|complete|deep)?(?: )?(?:virus|malware|antivirus|defender) scan(?: (?:of|on|in) (?P<p>.+))?", r"scan (?:the (?:folder|drive|disk|stick) |my )(?P<p2>.+?) for (?:viruses|malware)")
def scan(so: Any, text: str, m: dict) -> Any:
    """Let Defender (or ClamAV) look for malware: quickly, everywhere, or in one folder.

    Say, for example: "run a full virus scan".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): ``k`` how much, ``p`` where.

    Returns:
        Any: That it has begun, or what was found.
    """
    where = (m.get("p") or m.get("p2") or "").strip(" \"'“”")
    kind = "full" if re.search(r"full|complete|deep", m.get("k") or "") else "quick"
    if where and not re.fullmatch(_ME, where, re.I):
        from core.local_files import pick
        p = Path(where).expanduser()
        p = p if p.exists() else pick(f'"{where}" {where}', (), folders=True)
        if p is None:
            raise ValueError(f"I can't find the folder {where}. Give its full path in quotes")
        kind, where = "path", str(p)
    else:
        where = ""
    if not where and so.shield.system != "windows":
        where = str(Path.home())

    def say(d: dict) -> str:
        """Say what the scan found.

        Args:
            d (dict): It.

        Returns:
            str: In words.
        """
        return f"The scan found {plural(len(d['found']), 'thing')}:\n" + "\n".join(f"- {x}" for x in d["found"][:10]) + ("\nDefender has dealt with what it could; Windows Security, Protection history shows it." if so.shield.system == "windows" else "\nSay \"quarantine\" and the path.") if d["found"] else "The scan is done and found nothing."
    got = so.in_time(lambda: care.scan(kind, where, system=so.shield.system), say, 12.0)
    return (say(got), got) if got is not None else f"The {'full ' if kind == 'full' else ''}scan runs{' and can take an hour or more; you can go on working' if kind == 'full' else ''}. I'll tell you what it finds."


@SKILLS.add("soteria_safe_browser", r"(?:open|start|give me) (?:a |the |my )?(?:safe|secure|clean|banking|private) browser(?: (?:for|with|on) (?P<u>.+))?", r"(?:i want to )?(?:bank|do (?:my )?(?:online )?banking|pay) (?:safely|securely)(?: (?:on|at) (?P<u2>.+))?")
def safe_browser(so: Any, text: str, m: dict) -> tuple[str, dict]:
    """A browser without add-ons, history or other sign-ins, for banking. What it learns is deleted when you close it.

    Say, for example: "open a safe browser".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): ``u`` an address.

    Returns:
        tuple[str, dict]: That it is open.
    """
    so.may_change()
    u = (m.get("u") or m.get("u2") or "").strip().rstrip("./")
    to = "about:blank"
    if re.fullmatch(r"(?:https?://)?(?:[\w-]+\.)+[a-z]{2,}(?:/\S*)?", u, re.I):
        to = "https://" + re.sub(r"^https?://", "", u)
        odd = [x for x in _tricks(to) if x]
        if odd:
            raise ValueError(f"I don't open {u} there: {listed(odd)}")
    remote = sentry.remote_control()
    if remote:
        raise ValueError(f"{listed(remote)} is running, so somebody else may see this screen. Close it first; then I'll open the browser")
    name = care.safe_browser(to)
    return f"{name} is open with an empty profile: no add-ons, nobody signed in. Type the bank's address yourself; when you close it, everything it learned is deleted.", {"browser": name}


@SKILLS.add("soteria_room", r"(?:open|run|start|test|try) (?P<f>[\"“']?.+?\.\w{1,5}[\"”']?) (?:in|inside) (?:the |a )?(?:phantom zone|sealed room|sandbox|quarantine room)", r"(?:put|send|throw) (?P<f2>[\"“']?.+?\.\w{1,5}[\"”']?) (?:in|into|to) (?:the )?(?:phantom zone|sealed room)")
def room(so: Any, text: str, m: dict) -> Any:
    """Open a file you don't trust in Windows Sandbox: without network, and gone when you close it.

    Say, for example: "open setup.exe in the phantom zone".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): ``f`` the file.

    Returns:
        Any: That the room is open.
    """
    so.may_change()
    p = _file(m.get("f") or m.get("f2") or "")
    care.sealed_room(p)
    return f"The sealed room opens with a copy of {p.name} in it. It has no network, sees none of your files, and everything in it is gone when you close the window. Some malware notices that it is in such a room and keeps still, so a calm look is no proof.", {"file": str(p)}


@SKILLS.add("soteria_shred", r"(?:shred|destroy|securely delete|wipe) (?:the file |my )?(?P<f>[\"“']?.+?\.\w{1,8}[\"”']?)(?: (?:for good|forever|completely|securely))?")
def shred(so: Any, text: str, m: dict) -> Any:
    """Overwrite a file and delete it, after a yes.

    Say, for example: "shred old.pdf".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): ``f`` the file.

    Returns:
        Any: A question, or that it is gone.
    """
    so.may_change()
    p = _file(m["f"])
    if not m.get("sure"):
        return confirm("soteria_shred", {"f": f"\"{p}\""}, f"I would overwrite {p} ({p.stat().st_size / 1e6:.2f} MB) and delete it. Nobody can bring it back, not even you.", f"shred {p.name}")
    care.shred(p)
    return f"{p.name} is gone. On an SSD, traces can stay in worn cells until the drive clears them; an encrypted disk makes those unreadable. Copies in a cloud, in the safe box or in e-mails are still there."


@SKILLS.add("soteria_behind", r"(?:which|what) (?:of my )?(?:programs?|apps?|software) (?:are|is|needs?|have|has) (?:out of date|outdated|old|(?:an? )?updates?(?: waiting| available)?|vulnerable|security holes)", r"(?:do a |run a )?vulnerability (?:scan|check|assessment)(?: (?:of|on) " + _ME + r")?", r"what(?: is|'s) out ?(?:of |-of-)?date(?: here| on " + _ME + r")?")
def behind(so: Any, text: str, m: dict) -> tuple[str, dict]:
    """Programs with an update waiting, those that criminals attack right now first.

    Say, for example: "which programs are out of date".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): Nothing.

    Returns:
        tuple[str, dict]: The list.
    """
    rows = care.behind()
    if not rows:
        import shutil
        import sys
        tool = "winget" if sys.platform == "win32" else next((t for t in ("apt", "dnf", "pacman", "zypper") if shutil.which(t)), "")
        if not tool or not shutil.which(tool):
            raise ValueError("I couldn't check: " + ("Windows' package manager winget isn't here. Install \"App Installer\" from the Microsoft Store" if sys.platform == "win32" else "this computer has no package manager that I know"))
        from core.online import offline
        return ("As far as this computer knows without the internet, every program is up to date. Ask again when you're online." if offline() else "Every program that I can check is up to date."), {"rows": []}
    from core import api_hub as hub
    hot: set[str] = set()
    try:
        d = hub.get("cisakev", "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json", ttl=43200, timeout=30)
        since = time.strftime("%Y-%m-%d", time.gmtime(time.time() - 400 * 86400))
        for v in (d or {}).get("vulnerabilities") or []:
            if v.get("dateAdded", "") >= since:
                hot |= {str(v.get("product", "")).lower(), f"{v.get('vendorProject', '')} {v.get('product', '')}".lower()}
    except ValueError:
        pass                                                     # the list is a bonus; without it the updates still count
    hot = {h for h in hot if len(h) > 4 and h not in ("multiple products", "windows", "server", "office")}
    first = [r for r in rows if any(re.search(rf"\b{re.escape(h)}\b", r["name"].lower()) for h in hot)]
    rest = [r for r in rows if r not in first]
    line = lambda r: f"- {r['name']}: {r['have'] or '?'} to {r['new']}"                         # noqa: E731
    return f"{plural(len(rows), 'program')} {'has' if len(rows) == 1 else 'have'} an update waiting.\n" + ("Attacked by criminals lately, so update these first:\n" + "\n".join(map(line, first[:10])) + "\nThe others:\n" if first else "") + "\n".join(map(line, rest[:15])) + (f"\n- and {len(rest) - 15} more" if len(rest) > 15 else "") + ("\nSay \"update all programs\" to Tethys." if so.shield.system == "windows" else "\nIn a terminal: sudo apt upgrade"), {"rows": rows, "first": [r["name"] for r in first]}


@SKILLS.add("soteria_safebox", r"(?:set up|make|create) (?:a |the |my )?safe ?box(?: (?:on|in|at) (?P<at>.+))?", r"(?P<copy>(?:copy|back ?up|save) (?:my (?:documents|files)|everything) (?:to|in|into) (?:the |my )?safe ?box|fill the safe ?box)", r"(?:restore|get|bring back|recover) (?P<what>.+?) from (?:the |my )?safe ?box(?: (?:of|from) (?P<day>\d{4}-\d\d-\d\d))?", r"restore (?P<all>from (?:the |my )?safe ?box)(?: (?:of|from) (?P<day2>\d{4}-\d\d-\d\d))?", r"(?P<st>(?:what is in|show|how is|check) (?:the |my )?safe ?box)", r"(?P<off>(?:close|stop|remove) (?:the |my )?safe ?box)")
def safe_box(so: Any, text: str, m: dict) -> Any:
    """Encrypted copies of your documents in versions, on another disk or in a cloud folder, that ransomware can't use against you.

    Say, for example: "set up a safe box".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): ``at`` where, ``copy``, ``what`` to restore, ``st`` or ``off``.

    Returns:
        Any: A question, how it stands, or what was done.
    """
    if m.get("st"):
        b, last = so.box(), so.setting("safebox_last") or {}
        days = b.days()
        return f"The safe box in {b.home.parent} holds {plural(len(days), 'copy', 'copies')}" + (f", from {days[0][:10]} to {days[-1][:10]}, with {plural(int(last.get('files') or 0), 'file')} in the newest" if days else "") + f". In it: {listed(so.box_folders())}. A copy is made every day while the disk is there.", {"days": days}
    so.may_change()
    if m.get("off"):
        so.set("safebox", {})
        return "I make no more copies. What is in the box stays there; the recovery phrase still opens it."
    if m.get("copy"):
        so.box()
        say = lambda r: f"{plural(r['new'], 'file')} copied ({r['mb']} MB), {r['files']} in all." + (f" {r['skipped']} were locked by a program." if r["skipped"] else "") + (" I opened some of them again to prove it: they are whole." if not r["alarm"] else " But many files changed in a suspicious way; I kept every old copy.")        # noqa: E731
        got = so.in_time(so.box_copy, say, 20.0)
        return (say(got), got) if got is not None else "I'm copying. I'll tell you when it is done."
    if m.get("what") or m.get("all"):
        b, day = so.box(), m.get("day") or m.get("day2") or ""
        words = "" if m.get("all") or re.fullmatch(r"(?:all |everything|my files|my documents|all my files).*", m.get("what") or "", re.I) else m["what"].strip(" \"'“”")
        d, rows = b.find(re.sub(r"^(?:the file|my) ", "", words), day)
        if not rows:
            raise ValueError(f"The newest copy has no file called {words}")
        to = Path.home() / "Restored by Hestia"
        if not m.get("sure"):
            return confirm("soteria_safebox", {**({"what": words} if words else {"all": "yes"}), "day": day}, f"I would take {plural(len(rows), 'file')} out of the copy of {d[:10]} into {to}" + (f": {listed([Path(r.replace(chr(92), '/')).name for r in rows[:5]])}" if words else "") + ". Nothing is overwritten.", "restore from the safe box")
        say2 = lambda r: f"{plural(r[0], 'file')} came back into {to}." + (f" {len(r[1])} couldn't be read." if r[1] else "")                                             # noqa: E731
        got = so.in_time(lambda: b.back(d, rows, to), say2, 25.0)
        return (say2(got), {"folder": str(to)}) if got is not None else "I'm bringing them back. I'll tell you when it is done."
    at = (m.get("at") or "").strip(" \"'“”")
    if not at:
        rows = safebox.places()
        return "Where to? A disk that isn't always plugged in is the best, a cloud folder the easiest." + ("\nI see:\n" + "\n".join(f"- {n}: say \"set up a safe box on {p}\"" for n, p in rows) if rows else " Plug one in, or name a folder: \"set up a safe box on E:\\\"."), {"places": rows}
    p = next((Path(q) for n, q in safebox.places() if re.fullmatch(rf"(?:my |the )?{n}(?: folder)?", at, re.I)), None) or Path(at if not re.fullmatch(r"[A-Za-z]:?", at) else f"{at[0]}:\\").expanduser()
    if not p.is_dir():
        raise ValueError(f"I can't find {at}. Is the disk plugged in? Give the folder's full path in quotes")
    if any(p.resolve() == d or p.resolve().is_relative_to(d) for d in (x.resolve() for x in so._desks())):
        raise ValueError("That folder is one of those that I copy. Choose another disk, or a cloud folder")
    if not m.get("sure"):
        return confirm("soteria_safebox", {"at": f"\"{p}\""}, f"I would keep encrypted copies of {listed(so.box_folders())} in {p / 'hestia-safebox'}, once a day, the last 30 of them. Only what changed is copied. They open only with Hestia's recovery phrase. In Hestia's folder, run python scripts/backup.py phrase and write it on paper (I never say it in a chat), or nobody can open them after this computer is lost.", "set up a safe box")
    so.set("safebox", {"folder": str(p)})
    try:
        so.box()
    except ValueError:
        so.set("safebox", {})
        raise
    say3 = lambda r: f"The safe box is ready, with {plural(r['files'], 'file')} in it ({r['mb']} MB). Write the recovery phrase on paper."                                       # noqa: E731
    got = so.in_time(so.box_copy, say3, 20.0)
    return (say3(got), got) if got is not None else "The safe box is ready and I'm filling it. I'll tell you when the first copy is done. Write the recovery phrase on paper meanwhile."


@SKILLS.add("soteria_family", r"(?:protect|make safe) (?P<d>.+?) for (?:my |the )?(?:children|kids?|child|son|daughter)(?:,? (?P<x>.+))?", r"(?P<bl>block) (?P<what>(?:adult sites|porn|gambling|social (?:media|networks)|vpns)(?:(?:,| and|, and) (?:adult sites|porn|gambling|social (?:media|networks)|vpns))*) (?:on|for) (?P<d2>.+)", r"(?:turn on |switch on )?safe ?search (?:on|for) (?P<d3>.+)", r"(?:set )?(?:a )?bedtime (?:for|on) (?P<d4>.+?) (?:from |at )?(?P<a>\d{1,2}(?::\d\d)? ?(?:am|pm)?) (?:to|until|till|-) (?P<b>\d{1,2}(?::\d\d)? ?(?:am|pm)?)", r"(?P<off>remove|end|lift) (?:the )?(?:family|children'?s?|kids'?|parental) (?:rules|controls?) (?:from|on|for) (?P<d5>.+)")
def family(so: Any, text: str, m: dict) -> Any:
    """Rules for a child's device, through the filter: no adult sites, safe search, no social networks, a bedtime.

    Say, for example: "protect the tablet for my children".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): The device and the rules.

    Returns:
        Any: A question, or how it stands now.
    """
    so.may_change()
    who = (m.get("d") or m.get("d2") or m.get("d3") or m.get("d4") or m.get("d5") or "").strip()
    whole = bool(re.fullmatch(r"(?:every|all|everyone|everybody|my wi-?fi|the wi-?fi|the whole house).*", who, re.I))
    dev = {"mac": "*", "name": "every device"} if whole else so.find_member(who)
    old = so.store.one("family", dev["mac"]) or {}
    r = {k: old.get(k) for k in (*dns.FAMILY, "safe", "from", "to")}
    if m.get("off"):
        so.family_set(dev["mac"], {})
        return f"The rules for {dev['name']} are gone."
    if m.get("a"):
        r["from"], r["to"] = _clock(m["a"], True), _clock(m["b"], False)
    elif m.get("d3"):
        r["safe"] = True
    else:
        words = f"{m.get('what') or ''} {m.get('x') or ''}".lower()
        r["adult"] = r["adult"] or bool(m.get("d")) or bool(re.search("adult|porn", words))
        r["safe"] = r["safe"] or bool(m.get("d")) or bool(r["adult"])
        r["bypass"] = r["bypass"] or bool(m.get("d")) or "vpn" in words
        r["gambling"] = r["gambling"] or bool(m.get("d")) or "gambling" in words
        r["social"] = r["social"] or "social" in words
    say = listed([w for k, w in (("adult", "no adult sites"), ("safe", "strict search on Google, Bing, DuckDuckGo and YouTube"), ("gambling", "no gambling"), ("social", "no social networks"), ("bypass", "no VPNs that lead around the filter")) if r[k]] + ([f"no internet from {r['from']} to {r['to']}"] if r["from"] else []))
    if not m.get("sure"):
        keep = {k: str(m[k]) for k in ("d", "x", "bl", "what", "d2", "d3", "d4", "a", "b") if m.get(k)}
        return confirm("soteria_family", keep, f"For {dev['name']}: {say}. " + ("" if so.filter.where else "The filter is off, so this only counts once you say \"block ads on my wifi\" and set the router. ") + "It works on your Wi-Fi, not on mobile data unless the device is in your private network. It doesn't show you which sites were tried; talking about it works better than spying.", f"set the rules for {dev['name']}")
    bad = so.family_set(dev["mac"], r)
    return f"Done. {dev['name'][0].upper() + dev['name'][1:]}: {say}." + (f" I couldn't fetch {plural(len(bad), 'list')}; I'll try again tomorrow." if bad else ""), {"device": dev["mac"], "rules": r}


def _clock(words: str, late: bool) -> str:
    """A time of day.

    Args:
        words (str): "9:30 pm", "21:30" or "9".
        late (bool): Whether a bare number under 12 means the evening.

    Returns:
        str: "21:30".

    Raises:
        ValueError: When it isn't one.
    """
    m = re.fullmatch(r"(\d{1,2})(?::(\d\d))? ?(am|pm)?", words.strip(), re.I)
    h, n = (int(m[1]), int(m[2] or 0)) if m else (99, 0)
    if m and (m[3] or "").lower() == "pm" and h < 12 or m and not m[3] and late and 5 <= h < 12:
        h += 12
    if m and (m[3] or "").lower() == "am" and h == 12:
        h = 0
    if h > 23 or n > 59:
        raise ValueError(f"\"{words}\" isn't a time of day")
    return f"{h:02d}:{n:02d}"


@SKILLS.add("soteria_tunnel", r"(?:set up|install|get|make) (?:a |an |the |my )?(?:encrypted )?tunnel(?: for (?:public|foreign|open) wi-?fi)?", r"(?P<on>connect|open|start|turn on|switch on) (?:the |my )?tunnel", r"(?P<off>disconnect|close|stop|turn off|switch off) (?:the |my )?tunnel", r"(?:is|am) (?:this|my|the|i on a) (?:public |safe )?wi-?fi (?P<w>safe|secure|protected)(?: here| to use)?")
def tunnel(so: Any, text: str, m: dict) -> Any:
    """An encrypted tunnel for foreign Wi-Fi with Cloudflare WARP, which is free; or whether this Wi-Fi is safe.

    Say, for example: "open the tunnel".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): ``on``, ``off`` or ``w``.

    Returns:
        Any: How it stands, or a question.
    """
    import shutil
    import subprocess
    if m.get("w"):
        w = net.wifi()
        if not w:
            return "I see no Wi-Fi here, or this system doesn't tell me about it."
        return (f"{w['name']} is encrypted ({w['lock']}), so strangers nearby can't read along. Whoever runs it, or knows its password, can still see which sites you visit" if w.get("good") else f"{w['name']} isn't safe ({w['lock'] or 'no encryption'}): others nearby can read what isn't encrypted") + ". In a café or hotel say \"open the tunnel\" and \"kill switch\".", {"wifi": w}
    exe = shutil.which("warp-cli") or next((str(p) for p in (Path(r"C:/Program Files/Cloudflare/Cloudflare WARP/warp-cli.exe"),) if p.is_file()), "")
    if not exe:
        return ("For foreign Wi-Fi I use Cloudflare WARP: free, without an account and without a limit. It encrypts everything up to Cloudflare, but it doesn't hide the country you are in, and Cloudflare instead of the Wi-Fi's owner sees which servers you reach.\n"
                + ("Say \"install the program Cloudflare.Warp\" to Tethys, open it once and accept its terms" if so.shield.system == "windows" else "Get it from one.one.one.one, open it once and accept its terms") + ". Then \"open the tunnel\", and \"kill switch\" lets nothing out beside it.\n"
                "Your phone can use your own private network instead (\"set up my vpn\"), which leads home and trusts nobody."), {"installed": False}
    so.may_change()
    off = bool(m.get("off"))
    if off and so.bubble.state()["level"] == "tunnel":
        raise ValueError("The kill switch is on, so without the tunnel nothing would go out. Say \"open the bubble\" first")
    r = subprocess.run([exe, "disconnect" if off else "connect"], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace")
    if r.returncode:
        raise ValueError(f"WARP said: {(r.stderr or r.stdout).strip()[:200] or 'no reason'}. Open it once and accept its terms")
    return "The tunnel is closed." if off else "The tunnel is open: everything is encrypted up to Cloudflare. Say \"kill switch\" and nothing leaves beside it.", {"on": not off}
