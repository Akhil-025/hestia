"""
modules/tethys/hands_skills.py

What Hestia does on the screen, in your words: "open notepad and type hello", "put my agenda for tomorrow in Word". There is no name to say
first: a request counts as work on the screen when it names steps there, or a program and something to do in it. The work itself is in
``modules/tethys/hands``; what she has to know for it she asks the other modules.
"""
from __future__ import annotations

import logging
import re
import sys
import threading
import time
from typing import Any, Callable, Iterator, Optional

from core import device_words
from core import skills as frame
from core.book import book
from core.request_origin import asker, remote_origin, request_user
from core.skills import Skills, confirm, listed, plural
from modules.tethys.file_skills import here
from modules.tethys.hands import words
from modules.tethys.hands.drive import Report, Run
from modules.tethys.hands.far import Hands as Far
from modules.tethys.hands.far import able

logger = logging.getLogger(__name__)
SKILLS = Skills("tethys")
QUIET = 300.0                           # after "take over my screen": five minutes without a request, and it ends
_mode = {"until": 0.0}
_now: dict[str, Any] = {"run": None, "hands": None}
_one = threading.Lock()


def hands() -> Any:
    """This computer's desktop, connected once.

    Returns:
        Any: Reads windows, moves the mouse and types.

    Raises:
        ValueError: When that isn't possible here.
    """
    if _now["hands"] is None:
        if sys.platform == "win32":
            from modules.tethys.hands.windows import Hands
        elif sys.platform.startswith("linux"):
            from modules.tethys.hands.linux import Hands                                 # type: ignore[assignment]
        else:
            raise ValueError("I can use the screen on Windows and on Linux with X11, not on a Mac yet")
        _now["hands"] = Hands()
    return _now["hands"]


_DEVICE = r"(?:my |the |our )?(?P<d>[\w][\w .'-]{1,30}?)"
_ON = (re.compile(rf"(?:on|with) {_DEVICE},? (?P<r>(?:please )?(?:open|launch|start|go to|switch|click|double|right|press|tap|type|write|put|scroll|get|do|run|use|search|find|play|add|turn|show|send|post|reply|take|make)\b.+)", re.I | re.S), re.compile(rf"(?P<r>.+?) (?:on|using) {_DEVICE}", re.I | re.S))


def place(text: str) -> tuple[str, str]:
    """Which device a request is about, and the request without it.

    Args:
        text (str): Such as "open notepad and type hello on my desktop".

    Returns:
        tuple[str, str]: Such as ("open notepad and type hello", "desktop"); the second is "" when no device is named.
    """
    t = re.sub(r"[.!?]+$", "", text.strip())
    for p in _ON:
        m = p.fullmatch(t)
        if m and device_words.is_device(m["d"]):
            return m["r"].strip(" ,"), device_words.plain(m["d"])
    return text, ""


def reach(te: Any, words_: str = "", id: str = "") -> Any:
    """The screen a request is meant for: this computer's, another device's, or the phone's that asks.

    Args:
        te (Any): Tethys.
        words_ (str): The device as you named it. Defaults to ``''``.
        id (str): Its number, for a routine that was learned there. Defaults to ``''``.

    Returns:
        Any: This computer's hands or ``far.Hands``.

    Raises:
        ValueError: When the device isn't connected, doesn't allow it, or may not be used from where you ask.
    """
    hub, who = getattr(te, "devices", None), asker()
    mine = who.device if who is not None else ""
    device = None
    if id:
        device = hub.get(id) if hub is not None else None
        if device is None:
            raise ValueError("The device where I learned that is no longer connected")
    elif words_ and not (device_words.KINDS.get(words_) in ("computer", device_words.hub_kind()) and not device_words.means(words_, errand=True)):
        if hub is None:
            raise ValueError("The device hub isn't running, so I can only work on this computer")
        hit = [d for d in hub.match(words_) if d.id == mine] or [d for d in hub.match(words_) if able(d) is None] or hub.match(words_)
        if not hit:
            raise ValueError(f"No device called \"{words_}\" is connected. Open Devices in the web page and choose \"Add a device\"")
        if len(hit) > 1 and able(hit[0]) is None:
            on = [d for d in hit if d.online(time.time())]
            hit = on if len(on) == 1 else hit
            if len(hit) > 1:
                raise ValueError(f"Which one: {listed([d.name for d in hit])}?")
        device = hit[0]
    elif mine and not words_ and hub is not None:                                # said on the phone: it is about the phone
        device = hub.get(mine)
    if device is None:
        here(te)
        return hands()
    if hub.limited(request_user()):
        raise ValueError("You have access to part of the house, not to these devices")
    if remote_origin() and device.id != mine:
        here(te)
    if why := able(device):
        raise ValueError(why)
    return Far(hub, device)


def _cloud(te: Any) -> bool:
    """Whether the steps may be worked out by the free models on the internet.

    Args:
        te (Any): Tethys.

    Returns:
        bool: True if you allowed it.
    """
    said = book("tethys").all("setting", "screen_cloud")
    return bool(said[-1].get("on")) if said else bool(((te.config.get("hands") or {}) if getattr(te, "config", None) else {}).get("cloud", False))


def brain(te: Any) -> Optional[Callable[[str], Iterator[str]]]:
    """What works out the steps: the model on this computer, or first a free one on the internet if you allowed that.

    Args:
        te (Any): Tethys.

    Returns:
        Optional[Callable[[str], Iterator[str]]]: Takes a prompt and gives the answer in pieces; None without any model.
    """
    llm, cloud = getattr(te, "llm", None), _cloud(te)
    if llm is None and not cloud:
        return None

    def think(prompt: str) -> Iterator[str]:
        """Ask.

        Args:
            prompt (str): The job and the screen.

        Yields:
            str: Parts of the answer.

        Raises:
            ValueError: When nothing answers.
        """
        if cloud:
            from core import free_models
            try:
                yield free_models.ask(prompt, most=400, timeout=25)[0] + "\n"
                return
            except ValueError as exc:
                logger.info("No free model worked out the steps (%s); the one here does.", exc)
        some = False
        if llm is not None:
            for piece in llm.generate_stream(prompt, options={"temperature": 0.1, "num_predict": 300, "stop": ["\nJob:", "\nWindow:", "\nExample"]}):
                some = True
                yield piece
        for model, more in _others(llm) if llm is not None and not some else []:
            from core.ollama_client import generate_stream
            logger.info("%s doesn't answer; trying %s%s.", llm.model, model, " without the graphics card" if more else "")
            for piece in generate_stream(prompt, model=model, host=llm.host, port=llm.port, timeout=120, options={"temperature": 0.1, "num_predict": 300, "stop": ["\nJob:", "\nWindow:", "\nExample"], **more}):
                some = True
                yield piece
            if some:
                break
        if not some:
            raise ValueError("No language model answers")
    return think


def _others(llm: Any) -> list[tuple[str, dict]]:
    """What to try when the usual model fails: smaller ones that are installed, then the usual one without the graphics card.

    Args:
        llm (Any): The usual model.

    Returns:
        list[tuple[str, dict]]: Name and extra options of each.
    """
    if not getattr(llm, "host", None):
        return []
    try:
        import requests
        rows = requests.get(f"http://{llm.host}:{llm.port}/api/tags", timeout=4).json().get("models") or []
    except Exception:
        return []
    size = {str(r["name"]): int(r.get("size") or 0) for r in rows if not re.search(r"embed|bge|minilm|llava|vision|moondream|-vl|clip", str(r["name"]), re.I)}
    mine = next((s for n, s in size.items() if n.split(":")[0] == llm.model or n == llm.model), 0)
    small = sorted((n for n, s in size.items() if mine and s < mine or not mine), key=lambda n: -size[n])
    return [*((n, {}) for n in small[:2]), *([(llm.model, {"num_gpu": 0})] if mine else [])]


def others(te: Any) -> Callable[[str], str]:
    """How Hestia finds out something during a job: she asks whichever module knows, and has a text written when you want one.

    Args:
        te (Any): Tethys.

    Returns:
        Callable[[str], str]: Takes a question and gives the answer, or "".
    """
    def ask(question: str) -> str:
        """Ask.

        Args:
            question (str): In plain words.

        Returns:
            str: The answer, or "".
        """
        if re.match(r"(?:write|compose|draft) ", question, re.I):
            llm = getattr(te, "llm", None)
            out = llm.generate(question.strip() + ". Give only the text itself, without a remark before or after it.", options={"temperature": 0.7}) if llm is not None else ""
            return re.sub(r"\*\*|^#+ ", "", str(out or ""), flags=re.M).strip()
        team = getattr(te, "team", None)
        out = str(team.look(question) if team is not None else "")
        return re.sub(r"\*\*|^#+ ", "", out, flags=re.M).strip()
    return ask


def _job(te: Any, request: str, screen: Any = None, **more: Any) -> Run:
    """A job with everything it can call on.

    Args:
        te (Any): Tethys.
        request (str): What you asked for.
        screen (Any): Where; this computer when omitted. Optional.
        **more (Any): Passed on to ``Run``.

    Returns:
        Run: Ready to start.
    """
    return Run(screen or hands(), request, brain(te), ask=others(te), share=not _cloud(te), seconds=float((te.config.get("hands") or {}).get("max_seconds", 150)), **more)


def _reply(te: Any, run: Run, r: Report) -> Any:
    """Say how a run went, and note it.

    Args:
        te (Any): Tethys.
        run (Run): The run.
        r (Report): Its end.

    Returns:
        Any: The reply, or the question it waits with.
    """
    _mode["until"] = time.time() + QUIET if _mode["until"] else 0.0
    if r.state != "ask":
        from core.redact import redact
        b = book("tethys")
        b.add("screen_job", run.request[:200], state=r.state, say=r.say[:300], steps=[redact(str(s)) for s in r.steps])
        for old in b.all("screen_job")[:-100]:
            b.drop(old["id"])
        end = "" if r.say.endswith((".", "!", "?")) else "."
        return r.say + end, {"state": r.state, "steps": [str(s) for s in r.steps]}
    run.waits = time.time()                                                              # type: ignore[attr-defined]
    q = r.say if "?" in r.say else r.say + "?"
    return confirm("tethys_screen_do", {"go": "1"}, q + ("" if q[-1] in ".?!" else "."), "go on with the job")


def _drive(te: Any, run: Run, yes: bool = False) -> Any:
    """Start a job, or go on with one, with the notice on the screen.

    Args:
        te (Any): Tethys.
        run (Run): The run.
        yes (bool): Whether you agreed to what it asked. Defaults to ``False``.

    Returns:
        Any: The reply.

    Raises:
        ValueError: When another run is still going.
    """
    if not _one.acquire(blocking=False):
        raise ValueError("I'm still busy with the last job. Say \"hands off\" to end it")
    from modules.tethys.hands.banner import Banner
    far = run.hands if isinstance(run.hands, Far) else None
    note = Banner() if far is None and (te.config.get("hands") or {}).get("banner", True) else None
    run.tell = far.tell if far is not None else note.say if note else (lambda s: None)
    _now["run"] = run
    try:
        return _reply(te, run, run.go(yes))
    finally:
        if note:
            note.close()
        if far is not None and run.asked is None:
            far.end()
        _one.release()


def _saved(name: str) -> Optional[dict]:
    """A routine by its exact name.

    Args:
        name (str): The name.

    Returns:
        Optional[dict]: The record.
    """
    rows = book("tethys").all("screen_routine", re.sub(r"[.!?]+$", "", name).strip())
    return rows[-1] if rows else None


def _play(te: Any, r: dict, named: str = "") -> Any:
    """Do a saved routine again, without a language model.

    Args:
        te (Any): Tethys.
        r (dict): The record.
        named (str): Another device to do it on. Defaults to ``''``.

    Returns:
        Any: The reply.
    """
    steps = [s for s in (words.read(x) for x in r["steps"]) if s is not None]
    return _drive(te, Run(reach(te, named, "" if named else str(r.get("device") or "")), r["name"] + " " + r.get("request", ""), None, steps=steps, ask=others(te)))


@SKILLS.add("tethys_screen_stop", r"hands off(?: (?:my|the) (?:screen|computer|laptop|mouse|keyboard))?|let go(?: of (?:my |the )?(?:mouse|screen|keyboard|computer))?|(?:give me back|i take over) my (?:screen|mouse|computer)|stop (?:working|what you(?:'re| are) doing) on (?:my|the) (?:screen|computer|laptop)")
def stop(te: Any, text: str, m: dict) -> str:
    """Stop the work on the screen at once; that works from any device.

    Say, for example: "hands off".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): Unused.

    Returns:
        str: What was stopped.
    """
    was, _mode["until"] = _mode["until"] > time.time(), 0.0
    if _one.locked() and _now["run"] is not None:
        _now["run"].halt("You told me to stop, so I stopped.")
        return "Stopped."
    if _now["run"] is not None:
        _now["run"].asked = None
    return "It's yours again." if was else "I'm not doing anything on the screen."


@SKILLS.add("tethys_screen_mode", r"(?P<on>take over (?:my |the )?(?:screen|computer|laptop|mouse)|(?:start )?work(?:ing)? on my screen)", r"(?P<cloud>(?:you (?:can|may) )?use the cloud (?:for|when you) (?:work(?:ing)? )?on my screen|use the cloud for (?:screen work|the steps on my screen))",
            r"(?P<local>(?:don't|do not) use the cloud (?:for|when you) (?:work(?:ing)? )?on my screen|keep (?:screen work|the work on my screen) (?:on this computer|local|offline))")
def mode(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """From now on every request is something to do on the screen, until "hands off" or five quiet minutes.

    Say, for example: "take over my screen".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``on``, ``cloud`` or ``local``.

    Returns:
        tuple[str, dict]: The new state.
    """
    here(te)
    if m.get("cloud") or m.get("local"):
        book("tethys").put("setting", "screen_cloud", on=bool(m.get("cloud")))
        return ("I now ask a free model on the internet to work out the steps first. It gets your request and the names of what is in the window, with passwords, codes and card numbers taken out. It gets no picture, and not what your other modules answer." if m.get("cloud")
                else "I work the steps out on this computer only."), {"cloud": bool(m.get("cloud"))}
    hands()
    _mode["until"] = time.time() + QUIET
    return "I have the screen. Tell me what to do, one thing after another. Esc twice or moving the mouse stops me, and \"hands off\" gives it back.", {"on": True}


def _steps_follow(m: dict) -> bool:
    """Whether what comes after "learn ...:" really are steps on the screen.

    Args:
        m (dict): ``steps``, when the phrase has them; ``gone`` when something is to be forgotten.

    Returns:
        bool: True if so.
    """
    if m.get("gone"):
        return _saved(m["gone"]) is not None
    return "steps" not in m or bool(words.plain(m["steps"])[0])


@SKILLS.add("tethys_screen_learn", r"(?:remember|save|learn|keep) (?:how you did (?:that|this|it)|what you (?:just )?did|(?:the|those|these) (?:last )?steps|(?:that|this) routine) as (?:a |the |my )?(?:routine )?(?:called |named )?(?P<name>.{2,40})",
            r"learn (?:how to (?:do )?|to (?:do )?)?(?:my |the |a )?(?:routine )?(?P<name3>[^:]{2,40}): ?(?P<steps>.+)", r"(?:forget|delete|remove) (?:how to (?:do )?)?(?:my |the )?(?:routine )?(?P<gone>.+?)(?: routine)?", check=_steps_follow)
def save(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """Keep what she just did on the screen, or steps you name, to do them again in a moment without a language model.

    Say, for example: "remember those steps as morning setup", then "morning setup".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``name`` and maybe ``steps``, or ``gone``.

    Returns:
        tuple[str, dict]: The routine.

    Raises:
        ValueError: When there is nothing to keep, or a step isn't plain.
    """
    here(te)
    b = book("tethys")
    if m.get("gone"):
        r = _saved(m["gone"])
        if r is None:
            raise ValueError(f"I know no routine called {m['gone']}")
        b.drop(r["id"])
        return f"I forgot the routine {r['name']}.", {"routine": r["name"]}
    name = re.sub(r"^[\"“']|[\"”'.!]+$", "", (m.get("name") or m.get("name3") or "")).strip()
    device = ""
    if m.get("steps"):
        steps, rest = words.plain(m["steps"])
        if rest:
            raise ValueError(f"I don't understand \"{rest[:60]}\" as a step. A routine takes steps such as: open notepad, click File, type \"hello\", press ctrl s, scroll down, wait 2")
        said = m["steps"]
    else:
        run = _now["run"]
        if run is None or not run.done:
            raise ValueError("I did nothing on the screen yet that I could keep")
        steps, said = list(run.done), run.request
        if isinstance(run.hands, Far):
            device = run.hands.device.id
    if taken := _elsewhere(name):
        raise ValueError(f"\"{name}\" already means something else to me ({taken.replace('_', ' ')}). Choose another name")
    b.put("screen_routine", name, steps=[str(s) for s in steps], request=said, device=device)
    return f"Saved. Say \"{name}\" and I do these {plural(len(steps), 'step')} again: " + "; ".join(str(s) for s in steps[:8]) + (" ..." if len(steps) > 8 else "") + ".", {"routine": name, "steps": [str(s) for s in steps]}


def _elsewhere(name: str) -> str:
    """Which other ability a routine's name would take over.

    Args:
        name (str): The name.

    Returns:
        str: The ability, or "".
    """
    hit = frame.classify(name)
    return hit if hit and not hit.startswith("tethys_screen_") else ""


@SKILLS.add("tethys_screen_log", r"(?:what|which) (?P<r>routines) (?:have you learned|have you learnt|did you learn|do you know)|(?:list|show)(?: me)? (?:my |the |all |your )?(?P<r2>(?:learned |learnt |screen )routines)", r"what (?:did|have) you (?:do|done|been doing) on (?:my|the) (?:screen|computer|laptop)(?: (?:today|lately|last|so far))?")
def log(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """What she did on the screen lately, or the routines she has learned.

    Say, for example: "what did you do on my screen".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``r`` for the routines.

    Returns:
        tuple[str, dict]: The list.
    """
    if m.get("r") or m.get("r2"):
        rows = book("tethys").all("screen_routine")
        return ("\n".join(f"- {r['name']}: " + "; ".join(r["steps"][:6]) + (" ..." if len(r["steps"]) > 6 else "") for r in rows) if rows else "None yet. After a job on the screen, say \"remember those steps as morning setup\"."), {"routines": [r["name"] for r in rows]}
    rows = book("tethys").all("screen_job")[-8:][::-1]
    return ("\n".join(f"- {time.strftime('%d %b %H:%M', time.localtime(r['made']))}, \"{r['name'][:60]}\": {r['state']}, {plural(len(r['steps']), 'step')}. {r['say'][:120]}" for r in rows) if rows else "Nothing yet."), {"runs": len(rows)}


_AFTER = re.compile(r"(?:then |and )?(?:please )?(?:type|write|click|press|add|play|search|find|look for|make|create|draw|calculate|work out|save|set|turn|change|post|reply|send|open|scroll|select|copy|paste|insert|delete|start|go to|sort|format|print|export|zoom|fill|put|subtract|multiply|divide|show|close|sign|join|like|upload|download|rename|move)\b", re.I)


def _on_screen(text: str) -> bool:
    """Whether a request is work on the screen. Everything that could as well belong to another module is left to it.

    Args:
        text (str): The request.

    Returns:
        bool: True for named steps, for a program with something to do in it, and for routines she has learned.
    """
    t = re.sub(r"^(?:hey |ok )?(?:hestia[, ]+)?(?:please )?", "", text.strip(), flags=re.I)
    if not t or len(t) > 1500 or re.search(r"\b(?:on|of|at) (?:the |my )?(?:\w+ )?(?:tv|television|bravia)$", t.rstrip(" .!?"), re.I):   # Aeolus has the television
        return False
    t, named = place(t)
    named = named if device_words.KINDS.get(named) not in ("computer", device_words.hub_kind()) else ""
    known = lambda n: bool(named) and len(n.split()) <= 3 or words.program(n)                                       # noqa: E731
    if len(t.split()) <= 8 and _routine(t):
        return True
    steps, rest = words.plain(t)
    if not steps:
        return False
    does = [s.do for s in steps]
    if re.match(r"type up\b", t, re.I):                                          # handwriting in a picture: that is Iris
        return False
    opens = [s for s in steps if s.do in ("open", "use")]
    if rest:                                                                     # "open calculator and add 12 and 30"
        return bool(opens) and steps[0] is opens[0] and known(opens[0].text) and _AFTER.match(rest) is not None
    if "ask" in does:                                                            # "put my agenda for tomorrow in notepad"
        return "type" in does and bool(opens) and all(known(s.text) for s in opens)
    if any(s.how == "answer" for s in steps) and not all(known(s.text) for s in opens):      # "put it on my watchlist"
        return False
    acts = [s for s in steps if s.do in ("click", "type", "press", "scroll")]
    if len(steps) >= 2:
        return bool(acts) and (steps[0].do in ("open", "use", "click", "press") or t.lower().startswith(("type", "scroll"))) and not re.match(r"(?:choose|select|tap)\b", t, re.I)
    if opens:                                                                    # one program: only what this computer really has
        name = opens[0].text.lower()
        if named:                                                                 # a phone also when it isn't connected, to say so; "my desktop" may be this computer
            return words.SITE.fullmatch(name) is None and (device_words.means(named, errand=True) or device_words.KINDS.get(named) == "phone")
        return not remote_origin() and bool(_installed) and (name in _installed or name in words.PROGRAMS)
    s = steps[0]
    if s.do == "type":
        return s.how != "answer" and (re.search(r"[\"“]", t) is not None or len(t.split()) <= 13 and re.match(r"type (?:\d|i{1,3}\b|[ab]\b|of\b|one\b|two\b)", t, re.I) is None)
    return bool(re.match(r"(?:click|double|right|scroll|tap )", t, re.I)) and s.how != "answer" or s.do == "press" or s.do == "click" and re.match(r"press .*(?:button|[\"”])$", t, re.I) is not None


def _routine(text: str) -> Optional[dict]:
    """The learned routine a request names.

    Args:
        text (str): Such as "do my morning setup".

    Returns:
        Optional[dict]: The record.
    """
    t = re.sub(r"[.!?]+$", "", text.strip())
    return _saved(t) or _saved(re.sub(r"^(?:(?:do|run|start) )?(?:my |the )?", "", t, flags=re.I)) or _saved(re.sub(r"^(?:do|run|start) (?:my |the )?| routine$", "", t, flags=re.I))


#: The programs of this computer's Start menu, in lower case, read once in the background.
_installed: set[str] = set()


def learn_programs() -> None:
    """Read which programs this computer has, so that "open SolidWorks and ..." is understood whatever you have installed."""
    def go() -> None:
        """Read them."""
        try:
            names = {re.sub(r"\s+", " ", n).strip().lower() for n in hands().programs()}
            _installed.update(n for n in names if 1 < len(n) < 40)
            words.PROGRAMS.update(_installed)
            from core import start_menu
            start_menu.entries()                                   # so that "open" and a program's name is understood without the language model
        except Exception as exc:
            logger.info("The screen can't be used here: %s", exc)
    threading.Thread(target=go, daemon=True, name="hestia-programs").start()


@SKILLS.add("tethys_screen_do", r"(?:use|operate|drive|take) (?:my |the |this )?(?:computer|laptop|pc|mouse|screen) (?:to|and) (?P<job>.+)", r"on (?:my|the) screen,? (?P<job2>.+)", r"(?P<job3>(?:go on|carry on|continue) with (?:it|that job|the job)(?: on (?:my|the) screen)?)", r"(?P<all>.+)",
            check=lambda m: _on_screen(m["all"]) if "all" in m else "job3" not in m or _now["run"] is not None)
def work(te: Any, text: str, m: dict) -> Any:
    """Do something on this computer with its mouse and keyboard, in any program, and fetch what is needed for it from the other modules.

    Steps you name ("open notepad, type hello and press ctrl s") are done at once. "Put my agenda for tomorrow in Word" asks Chronos first
    and types the answer. For anything else a language model looks at the names of what is in the window and works out the steps.
    Sending, buying, deleting and the like wait for your yes.

    Say, for example: "open notepad and type hello".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``job``, or ``sure`` after your yes.

    Returns:
        Any: What was done, or a question.

    Raises:
        ValueError: When it can't.
    """
    run = _now["run"]
    if m.get("sure"):
        if run is None or not isinstance(run.hands, Far):
            here(te)
        if run is None or run.asked is None or time.time() - getattr(run, "waits", 0) > 600:
            raise ValueError("That was too long ago. Ask me again")
        return _drive(te, run, yes=True)
    job = (m.get("job") or m.get("job2") or re.sub(r"^(?:hey |ok )?(?:hestia[, ]+)?", "", text, flags=re.I)).strip()
    job, named = place(job)
    if m.get("job3") and run is not None:
        again = _job(te, run.request, run.hands if isinstance(run.hands, Far) else reach(te), steps=[])
        again.rest, again.notes, again.window, again.answer = run.request, run.notes, run.window, run.answer
        return _drive(te, again)
    if (r := _routine(job)) is not None:
        return _play(te, r, named)
    run = _job(te, job, reach(te, named))
    if any(s.how == "answer" for s in run.todo) and not any(s.do == "ask" for s in run.todo):        # "put that in Word": what she said last
        run.answer = re.sub(r"\*\*|^#+ ", "", str(te.queries.ask("mnemosyne", "last_answer", default="") or ""), flags=re.M).strip()
    return _drive(te, run)


_QUESTION = re.compile(r"^(?:hey |ok )?(?:hestia[, ]+)?(?:what|what's|who|whose|where|when|why|how|which|is|are|was|were|do you|does|did|am i|have you|remind|remember|note|yes|yeah|yep|no|nope|ok|okay|sure|thanks?|thank you|never ?mind)\b", re.I)


def _taken(text: str) -> Optional[str]:
    """While she has the screen, take every request that isn't a question. "Can you click Save" is a request. "Stop" ends a job that runs.

    Args:
        text (str): The request.

    Returns:
        Optional[str]: The intent, or None.
    """
    if _one.locked() and re.fullmatch(r"\s*(?:hey |ok )?(?:hestia[, ]*)?(?:stop|halt|cancel|enough|wait|stop (?:it|that))[.! ]*", text, re.I):
        return "tethys_screen_stop"
    if _mode["until"] < time.time() or remote_origin() or not text.strip() or _QUESTION.match(text.strip()):
        return None
    hit = SKILLS.match(text)
    return hit[0].intent if hit else "tethys_screen_do"


frame.MODES.append(_taken)
