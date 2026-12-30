"""
modules/tethys/hands/words.py

The steps Hestia can take on the screen, and how they are read: from a language model's answer, one step a line, or straight from what you said when
you already named every step ("open notepad, type hello and press ctrl+s"). The second way needs no model at all.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Iterable, Iterator, Optional

#: Other names of keys, and the names that are used here.
ALIASES = {"control": "ctrl", "ctl": "ctrl", "windows": "win", "super": "win", "cmd": "win", "option": "alt", "return": "enter", "escape": "esc", "del": "delete", "ins": "insert",
           "spacebar": "space", "page up": "pageup", "page down": "pagedown", "pgup": "pageup", "pgdn": "pagedown", "arrow up": "up", "arrow down": "down", "arrow left": "left", "arrow right": "right",
           "up arrow": "up", "down arrow": "down", "left arrow": "left", "right arrow": "right"}
MODIFIERS = ("ctrl", "shift", "alt", "win")
KEYS = frozenset([*MODIFIERS, "back", "enter", "esc", "tab", "space", "backspace", "delete", "insert", "home", "end", "pageup", "pagedown", "up", "down", "left", "right", *(f"f{i}" for i in range(1, 13)),
                  *"abcdefghijklmnopqrstuvwxyz0123456789"])
SITE = re.compile(r"(?:https?://|www\.)\S+|(?:[a-z0-9-]+\.)+(?:com|org|net|in|io|dev|ai|edu|gov|co|uk|de|app|me|tv|info|ac)(?:/\S*)?", re.I)


@dataclass(frozen=True)
class Step:
    """One thing to do."""

    do: str                     # open, use, click, type, press, scroll, wait, ask, say or done
    text: str = ""              # the name, the text or the keys
    nth: int = 1                # which one of several with the same name
    how: str = ""               # double or right, for a click; up or down, for scrolling; "answer", to type what a module answered; "maybe", for a question that may be plain text
    into: str = ""              # the field to type into

    def __str__(self) -> str:
        """The step as a line that ``read`` understands again.

        Returns:
            str: Such as ``click "Save"``.
        """
        quoted = '"' + self.text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'
        if self.do == "type" and self.how == "answer":
            return "type answer" + (f' into "{self.into}"' if self.into else "")
        if self.do == "press":
            return f"press {self.text}"
        if self.do in ("scroll", "wait"):
            return f"{self.do} {self.how or self.text}"
        return f"{self.do} {quoted}" + (f" {self.nth}" if self.nth > 1 else "") + (f" {self.how}" if self.how else "") + (f' into "{self.into}"' if self.into else "")


def keys(text: str) -> str:
    """A key or combination in one spelling.

    Args:
        text (str): Such as "Control + Shift + del".

    Returns:
        str: Such as ``ctrl+shift+delete``; empty when it holds a word that is no key.
    """
    t = text.strip().strip("\"'").lower()
    t = re.sub(r"\s+(?:key|keys|button)$", "", t)
    parts = [ALIASES.get(p.strip(), p.strip()) for p in re.split(r"\s*\+\s*|(?<=ctrl|hift)\s*-\s*|(?<=alt|win)\s*-\s*", t) if p.strip()]
    if len(parts) == 1 and " " in parts[0]:                          # "ctrl s", "page down"
        parts = [ALIASES.get(p, p) for p in parts[0].split()]
    if not parts or any(p not in KEYS for p in parts):
        return ""
    held = [m for m in MODIFIERS if m in parts]
    rest = [p for p in parts if p not in MODIFIERS]
    return "+".join(held + rest) if len(rest) <= 1 else ""


_LINE = re.compile(r"^(?P<do>ask|open|click|type|press|scroll|wait|use|say|done)\b[:\s]*(?P<rest>.*)$", re.I | re.S)
_QUOTED = re.compile(r'"((?:[^"\\]|\\.)*)"')


def read(line: str) -> Optional[Step]:
    """One line of a model's answer as a step.

    Args:
        line (str): Such as ``click "Save"``.

    Returns:
        Optional[Step]: The step, or None for anything that isn't exactly one.
    """
    line = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", line.strip().strip("`").strip()).replace("“", '"').replace("”", '"')
    line = re.sub(r"^(?:step \d+|then|and then|next|first|now|finally)[:,.]?\s+", "", line.replace("**", "").replace("`", ""), flags=re.I)
    line = re.sub(r"^(?:enter|input|write)\s+(?=[\"\d])", "type ", line, flags=re.I)                    # small models have words of their own
    line = re.sub(r"^(?:tap|select|choose|press|push)\s+(?:on\s+)?(?:the\s+)?(?:button\s+|(?=\"[^\"]+\"\s+button))", "click ", line, flags=re.I)
    if keys(line) and len(line) > 1:
        return Step("press", keys(line))
    m = _LINE.match(line)
    if not m:
        return None
    do, rest = m["do"].lower(), m["rest"].strip()
    found = [re.sub(r"\\(.)", lambda c: "\n" if c[1] == "n" else c[1], q) for q in _QUOTED.findall(rest)]
    after = _QUOTED.sub(" ", rest).lower()
    if do == "press":
        k = keys(found[0] if found else rest)
        return Step(do, k) if k else Step("click", found[0].strip()) if found and found[0].strip() else None      # press "Equals"
    if do == "scroll":
        return Step(do, how="up" if "up" in rest.lower() else "down")
    if do == "wait":
        n = re.search(r"\d+(?:\.\d+)?", rest)
        s = float(n[0]) if n else 1.0
        return Step(do, f"{min(5.0, s / 1000 if s >= 50 else s):g}")
    if do == "type" and (t := re.match(r"(?:the )?answer\b(?!\s*[\"\w]*\s*:)", after.strip())) and not rest.startswith('"'):
        return Step(do, how="answer", into=found[0].strip() if found else "") if t else None
    text = found[0] if found else rest if do in ("say", "ask", "done", "open", "use") else ""
    if not text.strip() and do in ("type", "click"):                                                   # without the quotation marks
        text = re.sub(r"^(?:on |the |text |button )+", "", re.split(r"\s+(?:into|in) the\b", rest)[0].strip("'. "), flags=re.I)
        text = "" if len(text.split()) > 6 else text
    if not text.strip():
        return Step(do) if do == "done" else None
    if do == "click":
        n = re.search(r"\b([1-9]\d?)\b", after)
        return Step(do, text.strip(), nth=int(n[1]) if n else 1, how="double" if "double" in after else "right" if "right" in after else "")
    if do == "ask":
        return Step(do, text.strip(), how="maybe" if "maybe" in after else "")
    return Step(do, text if do == "type" else text.strip(), into=found[1].strip() if do == "type" and len(found) > 1 else "")


def lines(pieces: Iterable[str]) -> Iterator[str]:
    """Whole lines from a text that arrives in pieces, each as soon as it is complete, so the first step runs while the rest is written.

    Args:
        pieces (Iterable[str]): Parts of a model's answer.

    Yields:
        str: One line.
    """
    held = ""
    for p in pieces:
        held += p
        while "\n" in held:
            line, held = held.split("\n", 1)
            if len(re.findall(r'(?<!\\)"', line)) % 2 and line.lstrip().lower().startswith("type"):      # a text that goes on in the next line
                held = line + "\\n" + held
                if "\n" not in held[len(line) + 2:]:
                    break
                continue
            if line.strip():
                yield line
    if held.strip():
        yield held


def steps_of(line: str) -> list[Step]:
    """Every step of a line, because small models put several in one: ``type "45+55", press enter``.

    Args:
        line (str): The line.

    Returns:
        list[Step]: The steps; empty for anything else.
    """
    parts = re.split(r"(?<=\")\s*[,;.]?\s*(?:then\s+|and\s+)*(?=(?:open|click|type|press|scroll|wait|use|ask|done)\b)", line) if line.count('"') % 2 == 0 else [line]
    return [s for s in map(read, parts) if s is not None]


_NUM = r"(-?\d[\d,]*(?:\.\d+)?)"
_SUMS = ((rf"(?:add|sum(?: up)?) {_NUM} (?:and|to|with|plus) {_NUM}", "{0}+{1}"), (rf"(?:multiply|times) {_NUM} (?:by|and|with|times) {_NUM}", "{0}*{1}"), (rf"divide {_NUM} by {_NUM}", "{0}/{1}"), (rf"(?:subtract|take) {_NUM} from {_NUM}", "{1}-{0}"))


def _sum(text: str) -> str:
    """A sum in words as keys for the calculator.

    Args:
        text (str): Such as "add 12 and 30" or "calculate 5 * 6".

    Returns:
        str: Such as ``12+30``; "" when it isn't one.
    """
    t = re.sub(r"^(?:then |and )+", "", text.strip().rstrip(".!"), flags=re.I)
    for p, shape in _SUMS:
        if m := re.fullmatch(p, t, re.I):
            return shape.format(*(g.replace(",", "") for g in m.groups()))
    m = re.fullmatch(r"(?:calculate|work out|compute) ([\d\s.+*/()-]*\d[\d\s.+*/()-]*)", t, re.I)
    return re.sub(r"\s", "", m[1]) if m and re.search(r"\d\s*[-+*/]", m[1]) else ""


# -- straight from your words ---------------------------------------------------------------------------------------------
_ORDINAL = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, **{f"{i}{'st' if i == 1 else 'nd' if i == 2 else 'rd' if i == 3 else 'th'}": i for i in range(1, 21)}}
_Q = "\"“”'‘’"
_CUT = re.compile(r"(\s*(?:;|,(?!\d)(?:\s*(?:and\s+)?then\b|\s*and\b)?|\band then\b|\bthen\b|\band\b)\s*)", re.I)


#: What begins like this is something to find out first, not the text itself.
_THING = r"(?:my|our|today'?s|tomorrow'?s|yesterday'?s|this week'?s|what|when|how|who|where|the (?:weather|news|time|date|agenda|list|results?|summary|answer to|price)\b)"
_MAKE = r"an? (?:short |long |formal |friendly |polite )*(?:poem|letter|email|e-mail|message|paragraph|summary|story|essay|note|caption|post|reply|list|speech|description|introduction|abstract|title)\b"


def _known_thing(p: str) -> Optional[list[Step]]:
    """A part that needs another module first: "put my agenda for tomorrow in notepad", "get the weather", "type it".

    Args:
        p (str): The part.

    Returns:
        Optional[list[Step]]: Its steps, or None when it is something else.
    """
    if re.fullmatch(r"(?:type|write|put|paste|enter|add) (?:it|that|them|the (?:answer|result))(?: (?:in|down|there|in there|in it))?", p, re.I):
        return [Step("type", how="answer")]
    if m := re.fullmatch(r"(?:type|write|put|paste|enter|add) (?:it|that|them|the (?:answer|result)) (?:in|into|to|on) (?:the |a |an |new )*(?P<a>[\w .+-]{2,30})", p, re.I):
        return [Step("open", m["a"].strip()), Step("type", how="answer")]
    if m := re.fullmatch(r"(?:get|find out|look up|check|fetch|work out|ask) (?!(?:it|that|this)\b)(?P<t>.{4,200})", p, re.I):
        return [Step("ask", m["t"].strip())]
    m = re.fullmatch(rf"(?P<v>type(?! up\b)|write|put|paste|enter|add|copy)(?: down)? (?P<t>{_THING}.{{0,200}}?|{_MAKE}.{{0,200}}?)(?: (?:in|into|to|on) (?:the |a |an |new )*(?P<a>[\w.+-]+(?: [\w.+-]+){{0,2}}))?", p, re.I)
    if m and (len(m["t"].split()) > 1):
        t, app = m["t"].strip(), (m["a"] or "").strip()
        if app and not program(app):                                      # "write a poem in Hindi", "my plans for tomorrow in Pune"
            t, app = p[m.start("t"):].strip(), ""
        makes = re.match(_MAKE, t, re.I)
        return [Step("ask", ("write " if makes else "") + t, how="maybe" if m["v"].lower() == "type" and not makes else ""), *([Step("open", app)] if app else []), Step("type", how="answer")]
    return None


#: Programs and sites people name. What the Start menu lists comes to it while Hestia runs.
PROGRAMS = {p.strip() for p in """notepad, calculator, calc, paint, word, excel, powerpoint, outlook, onenote, chrome, edge, firefox, brave, opera, explorer, file explorer, vs code, vscode, visual studio code, visual studio, pycharm,
    terminal, spotify, vlc, whatsapp, telegram, teams, discord, slack, zoom, obs, notion, obsidian, solidworks, autocad, ansys, ansys workbench, matlab, fusion, fusion 360, freecad, catia, abaqus, comsol, inventor, blender, photoshop, gimp,
    inkscape, libreoffice, writer, google chrome, microsoft edge, microsoft word, snipping tool, sticky notes, task manager, notepad++, overleaf, youtube, gmail, google, github, chatgpt, linkedin, reddit, wikipedia, instagram, facebook,
    twitter, google docs, google drive, google maps, google calendar, netflix""".split(",")}
SITES = {"youtube": "youtube.com", "gmail": "mail.google.com", "google": "google.com", "github": "github.com", "chatgpt": "chatgpt.com", "linkedin": "linkedin.com", "reddit": "reddit.com", "wikipedia": "wikipedia.org", "instagram": "instagram.com", "facebook": "facebook.com",
         "twitter": "x.com", "google docs": "docs.google.com", "google drive": "drive.google.com", "google maps": "maps.google.com", "google calendar": "calendar.google.com", "netflix": "netflix.com", "overleaf": "overleaf.com", "whatsapp": "web.whatsapp.com"}


def program(name: str) -> bool:
    """Whether a name is a program or a website.

    Args:
        name (str): Such as "vs code".

    Returns:
        bool: True if so.
    """
    n = re.sub(r"\s+(?:app|application|program|website|site|window|document|file)$", "", name.strip().strip("\"'“”").lower())
    return n in PROGRAMS or SITE.fullmatch(n) is not None


def _one(part: str) -> Optional[Step]:
    """One spoken step.

    Args:
        part (str): Such as "press ctrl s".

    Returns:
        Optional[Step]: The step, or None when it isn't plain.
    """
    p = _bare(part)
    if m := re.fullmatch(r"(?:open|launch|start|go to)\s+(?:the\s+|my\s+)?(.+?)(?:\s+(?:app|application|program|website|site))?", p, re.I):
        name = m[1].strip(_Q + " ")
        # "open the second email" is something on the screen, and a long name is a job for the model
        return Step("open", name) if len(name.split()) <= 4 and not re.search(r"\b(?:first|second|third|last|next|latest|newest|that|this|it)\b|\d(?:st|nd|rd|th)\b", name, re.I) else None
    if m := re.fullmatch(r"(?:switch|change|go back) to\s+(?:the\s+|my\s+)?(.+?)(?:\s+window)?", p, re.I):
        return Step("use", m[1].strip(_Q + " ")) if len(m[1].split()) <= 4 else None
    if m := re.fullmatch(r"(?:type|write|enter)\s+(?:in\s+|the text\s+|:\s*)?(?P<q>[\"“])(?P<t>.+)[\"”](?:\s+(?:in|into|in to)\s+(?:the\s+)?(?P<f>.+?)(?:\s+(?:field|box))?)?", p, re.I | re.S):
        return Step("type", m["t"], into=(m["f"] or "").strip(_Q + " "))
    if m := re.fullmatch(r"type\s+(?:in\s+)?(.+)", p, re.I | re.S):
        return Step("type", m[1])
    if re.fullmatch(r"go back(?: (?:a|one) (?:page|step|screen))?", p, re.I):
        return Step("press", "back")
    if re.fullmatch(r"go (?:to the )?home(?: screen)?", p, re.I):
        return Step("press", "home")
    if m := re.fullmatch(r"(?:press|hit|tap)\s+(?:the\s+)?(.+)", p, re.I):
        k = keys(m[1])
        if k:
            return Step("press", k)
    if m := re.fullmatch(r"(?P<h>double[- ]?click|right[- ]?click|click|press|tap|choose|select)\s+(?:on\s+)?(?:the\s+)?(?:(?P<o>\w+)\s+(?=\S))?(?P<n>.+?)(?:\s+(?:button|link|tab|menu|icon|box|checkbox))?", p, re.I):
        o, n = (m["o"] or "").lower(), m["n"].strip(_Q + " ")
        if o and o not in _ORDINAL:
            n = (m["o"] + " " + m["n"]).strip(_Q + " ")
        n = re.sub(r"\s+(?:button|link|tab|menu|icon|checkbox)$", "", n.strip(_Q + " ")).strip(_Q + " ")
        if len(n.split()) <= 6 and not re.fullmatch(r"(?:it|that|this|there|here)", n, re.I):
            return Step("click", n, nth=_ORDINAL.get(o, 1), how="double" if "double" in m["h"].lower() else "right" if "right" in m["h"].lower() else "")
        return None
    if m := re.fullmatch(r"scroll\s+(?:a (?:bit|little)\s+)?(up|down)(?:\s+(?:a (?:bit|little)|the page|once))?", p, re.I):
        return Step("scroll", how=m[1].lower())
    if m := re.fullmatch(r"wait\s+(?:for\s+)?(\d+|a|one|two|three)\s*(?:s|secs?|seconds?|moment)?", p, re.I):
        return Step("wait", str(min(5, {"a": 1, "one": 1, "two": 2, "three": 3}.get(m[1].lower()) or int(m[1]))))
    return None


def _bare(part: str) -> str:
    """A part without its polite words.

    Args:
        part (str): Such as "please press enter".

    Returns:
        str: Such as "press enter".
    """
    return re.sub(r"^(?:(?:please|now|finally|just|also|hestia,?|can you|could you|will you|for me)\s+)+", "", part.strip(), flags=re.I).strip()


def plain(request: str) -> tuple[list[Step], str]:
    """The steps you named yourself, in order, up to the first part that needs thinking about.

    Args:
        request (str): Such as "open calculator, type 12*30 and press enter".

    Returns:
        tuple[list[Step], str]: The steps, and the rest of the request that a model has to work out; "" when nothing is left.
    """
    kept: list[str] = []
    hidden = re.sub(r"[\"“][^\"“”]*[\"”]", lambda m: (kept.append(m[0]), f"\x00{len(kept) - 1}\x00")[1], request.strip().rstrip(".!"))      # quoted text is never cut
    show = lambda s: re.sub(r"\x00(\d+)\x00", lambda m: kept[int(m[1])] if int(m[1]) < len(kept) else "", s)                                                              # noqa: E731
    bits = _CUT.split(hidden)
    steps: list[Step] = []
    i = 0
    while i < len(bits):
        more = _known_thing(_bare(show(bits[i]))) if "\x00" not in bits[i] else None
        if more:
            steps += more
            i += 2
            continue
        s = _one(show(bits[i])) if bits[i].strip() else None
        if s is None and bits[i].strip():
            if steps and steps[-1].do == "type" and "\x00" not in bits[i - 2] and not re.match(r"(?:save|send|open|close|find|search|make|put|copy|delete|add|play|post|submit|print|calculate|set|turn|change)\b", bits[i].strip(), re.I):
                steps[-1] = replace(steps[-1], text=steps[-1].text + show(bits[i - 1]) + show(bits[i]))      # "type hello, my friend"
            else:
                left = show("".join(bits[i:])).strip()
                if steps and steps[-1].do in ("open", "use") and re.fullmatch(r"calc(?:ulator)?", steps[-1].text, re.I) and (keys_ := _sum(left)):
                    return [*steps, Step("press", "esc"), Step("type", keys_), Step("press", "enter")], ""
                return steps, left
        elif s is not None:
            steps.append(s)
        i += 2
    return steps, ""
