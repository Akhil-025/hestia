"""
modules/tethys/catalog.py

The commands Tethys may run, and how a sentence is matched to one.

Every operation is written down in ``modules/tethys/ops/`` with a PowerShell
template. The language model never writes or edits a command: a request either
matches a phrase here or nothing runs.

Phrases use a small notation::

    start [the] {name} service          [..] is optional, {name} is captured
    {do:enable|disable} (wifi|wi-fi)    {x:a|b} captures one of the choices
    copy {src:path} to {dst:path}       {x:type} checks the value

What you typed never becomes part of the command text. Values reach PowerShell
as data (``$P.name``), so a file called ``a'; rm b`` is only ever a file name.
"""
from __future__ import annotations

import ipaddress
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Optional

READ, CHANGE, RISKY = "read", "change", "risky"


class BadValue(ValueError):
    """A captured value isn't usable. The message is shown to the user."""


@dataclass(frozen=True)
class Op:
    """One thing Tethys can do.

    ``before`` returns the state that ``undo`` needs (as ``$B``). ``verify`` reads the result back.
    ``window`` opens a visible console, for commands that ask you something themselves, such as a password.
    ``typed`` is the phrase to type before a risky operation; it may use the captured values.
    """

    id: str
    title: str
    phrases: tuple[str, ...]
    script: str
    risk: str = CHANGE
    admin: bool = False
    before: str = ""
    undo: str = ""
    verify: str = ""
    covers: tuple[str, ...] = ()
    note: str = ""
    typed: str = ""
    window: bool = False
    timeout: int = 120
    fixed: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Step:
    """An operation with its values filled in."""

    op: Op
    params: dict

    @property
    def title(self) -> str:
        """What this step does, in words.

        Returns:
            str: The operation's title with the values in it.
        """
        return re.sub(r"\{(\w+)\}", lambda m: str(self.params.get(m.group(1), "")), self.op.title)


CATALOG: dict[str, Op] = {}


def op(id: str, title: str, phrases: "str | list[str]", script: str, **kw: Any) -> Op:
    """Add an operation to the catalogue.

    Args:
        id (str): Dotted name, unique.
        title (str): What it does; may use ``{param}``.
        phrases ('str | list[str]'): What you can say.
        script (str): PowerShell, reading its values from ``$P``.
        **kw (Any): Other ``Op`` fields. ``covers`` may be one string of feature numbers separated by spaces.

    Returns:
        Op: The operation.

    Raises:
        ValueError: If the id is taken, or a risky operation has no typed phrase.
    """
    covers = kw.pop("covers", "")
    o = Op(id=id, title=title, phrases=(phrases,) if isinstance(phrases, str) else tuple(phrases), script=script.strip(),
           covers=tuple(covers.split()) if isinstance(covers, str) else tuple(covers), **kw)
    if id in CATALOG:
        raise ValueError(f"duplicate operation {id}")
    if o.risk == RISKY and not o.typed:
        raise ValueError(f"{id} is risky and needs a typed phrase")
    CATALOG[id] = o
    return o


def read(id: str, title: str, phrases: "str | list[str]", script: str, **kw: Any) -> Op:
    """Add an operation that only looks.

    Args:
        id (str): Dotted name, unique.
        title (str): What it shows.
        phrases ('str | list[str]'): What you can say.
        script (str): PowerShell that returns objects or text.
        **kw (Any): Other ``Op`` fields.

    Returns:
        Op: The operation.
    """
    return op(id, title, phrases, script, risk=READ, **kw)


def toggle(id: str, what: str, subject: "str | list[str]", path: str, name: str, on: int = 1, off: int = 0, **kw: Any) -> Op:
    """Add an on/off setting that Windows keeps in one registry value. Undo puts the old value back.

    Args:
        id (str): Dotted name, unique.
        what (str): The setting, for the title.
        subject ('str | list[str]'): How you refer to it.
        path (str): Registry key.
        name (str): The name.
        on (int): Data that means on. Defaults to ``1``.
        off (int): Data that means off. Defaults to ``0``.
        **kw (Any): Other ``Op`` fields.

    Returns:
        Op: The operation.
    """
    subjects = [subject] if isinstance(subject, str) else subject
    phrases = [f"{{do:enable|disable|turn on|turn off|show|hide}} {s}" for s in subjects] + [f"turn {s} {{do:on|off}}" for s in subjects]
    kw.setdefault("admin", path.startswith("HKLM"))
    return op(id, "{do} " + what, phrases, f"RegSet '{path}' '{name}' $(if ($On) {{ {on} }} else {{ {off} }}) 'DWord'",
              before=f"RegGet '{path}' '{name}'", undo="RegRestore $B", verify=f"RegGet '{path}' '{name}'", **kw)


# ------------------------------------------------------------------ values
_CAPTURE = {
    "text": r"[^\"\r\n]+?", "path": r"(?:\"[^\"]+\"|(?:[A-Za-z]:|~|%\w+%|\\\\)[^\"\r\n]*?)", "int": r"\d{1,9}", "letter": r"[A-Za-z](?=:|\b):?\\?",
    "ip": r"\d{1,3}(?:\.\d{1,3}){3}", "ips": r"\d{1,3}(?:\.\d{1,3}){3}(?:\s*(?:,|and|\s)\s*\d{1,3}(?:\.\d{1,3}){3})*",
    "cidr": r"\d{1,3}(?:\.\d{1,3}){3}/\d{1,2}", "size": r"\d+(?:\.\d+)?\s*(?:mb|gb|tb)", "time": r"\d{1,2}(?::\d{2})?\s*(?:am|pm)?",
    "reg": r"(?:HKLM|HKCU|HKCR|HKU|HKEY_\w+):?\\[^\"\r\n]+?", "word": r"[\w.+@-]+", "ports": r"\d{1,5}(?:\s*[-,]\s*\d{1,5})*",
    "rest": r"[^\r\n]+", "host": r"[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?", "ext": r"\.\w{1,12}",
}
SAMPLES = {
    "text": "Demo", "path": r"C:\Temp\demo", "int": "4", "letter": "E", "ip": "192.168.1.50", "ips": "1.1.1.1, 8.8.8.8", "cidr": "10.1.0.0/16",
    "size": "50 GB", "time": "2:30 am", "reg": r"HKCU\Software\Demo", "word": "demo", "ports": "8080", "rest": "Get-Date", "host": "example.com",
    "ext": ".abc",
}
_HIVES = {"HKLM": "HKEY_LOCAL_MACHINE", "HKCU": "HKEY_CURRENT_USER", "HKCR": "HKEY_CLASSES_ROOT", "HKU": "HKEY_USERS"}


def _clean(kind: str, raw: str) -> Any:
    """Check a captured value and put it in the form the scripts expect.

    Args:
        kind (str): The value's type in the phrase.
        raw (str): What you typed.

    Returns:
        Any: What was found.

    Raises:
        BadValue: If it can't be used.
    """
    v = raw.strip()
    if "|" in kind:
        return re.sub(r"\s+", " ", v.lower())
    if any(ord(c) < 32 for c in v):
        raise BadValue("That contains characters I can't use.")
    if kind == "int":
        return int(v)
    if kind == "letter":
        return v[0].upper()
    if kind in ("ip", "ips"):
        parts = re.findall(r"[\d.]+", v)
        for p in parts:
            try:
                ipaddress.IPv4Address(p)
            except ValueError:
                raise BadValue(f"{p} isn't a valid IP address.")
        return parts if kind == "ips" else parts[0]
    if kind == "cidr":
        try:
            return str(ipaddress.IPv4Network(v, strict=False))
        except ValueError:
            raise BadValue(f"{v} isn't a valid network.")
    if kind == "size":
        n, unit = re.match(r"([\d.]+)\s*(\w+)", v).groups()               # type: ignore[union-attr]
        return int(float(n) * {"mb": 1 << 20, "gb": 1 << 30, "tb": 1 << 40}[unit.lower()])
    if kind == "time":
        m = re.match(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$", v, re.I)
        h, mi, half = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").lower()    # type: ignore[union-attr]
        if half:
            h = h % 12 + (12 if half == "pm" else 0)
        if h > 23 or mi > 59:
            raise BadValue(f"{v} isn't a time.")
        return f"{h:02d}:{mi:02d}"
    if kind == "ports":
        if any(not 1 <= int(p) <= 65535 for p in re.findall(r"\d+", v)):
            raise BadValue("Ports go from 1 to 65535.")
        return re.sub(r"\s", "", v)
    if kind == "path":
        v = v.strip('"').strip()
        if v.startswith("~"):
            v = "%USERPROFILE%" + v[1:]
        v = re.sub(r"%(\w+)%", lambda m: os.environ.get(m.group(1).upper(), os.environ.get(m.group(1), m.group(0))), v)
        if re.search(r"[<>|*?]", v) or re.search(r"(?:^|[\\/])\.\.(?:[\\/]|$)", v):
            raise BadValue("Give one full path, without wildcards or \"..\".")
        return v.replace("/", "\\") + ("\\" if re.fullmatch(r"[A-Za-z]:", v) else "")
    if kind == "reg":
        hive, _, rest = v.replace("/", "\\").partition("\\")
        hive = _HIVES.get(hive.rstrip(":").upper(), hive.rstrip(":").upper())
        if hive not in _HIVES.values() or not rest.strip("\\"):
            raise BadValue("Give a full registry key, such as HKCU\\Software\\Example.")
        return f"{hive}\\{rest.strip(chr(92))}"
    v = v.strip().strip("'").strip()
    if not v or v.startswith(("-", "/")) and kind != "rest":
        raise BadValue(f"\"{raw}\" isn't a name I can use.")
    return v


# ------------------------------------------------------------------ matching
@dataclass(frozen=True)
class _Pattern:
    """A compiled phrase."""

    regex: "re.Pattern[str]"
    kinds: dict


_LEAD = re.compile(r"^\s*(?:hey\s+)?(?:hestia[,\s]+|tethys[,:\s]+)?(?:please\s+|can you\s+|could you\s+|would you\s+|i want (?:you )?to\s+|now\s+)*", re.I)


@lru_cache(maxsize=None)
def compile_phrase(phrase: str) -> _Pattern:
    """Turn a phrase into a pattern that must match the whole request.

    Args:
        phrase (str): The phrase, in the notation at the top of this file.

    Returns:
        _Pattern: The pattern.
    """
    # The space next to an optional word belongs to it: "[the] x" is "(the )?x".
    phrase = re.sub(r"\[([^\]]*)\] ", r"[(\1) ]", phrase)
    phrase = re.sub(r" \[([^\](][^\]]*)\]", r"[ (\1)]", phrase)
    kinds: dict[str, str] = {}
    out, i = [], 0
    while i < len(phrase):
        c = phrase[i]
        if c == "{":
            j = phrase.index("}", i)
            name, _, kind = phrase[i + 1:j].partition(":")
            kind = kind or "text"
            kinds[name] = kind
            body = "|".join(re.escape(k).replace(r"\ ", r"\s+") for k in kind.split("|")) if "|" in kind else _CAPTURE[kind]
            out.append(f"(?P<{name}>{body})")
            i = j + 1
        elif c in "[]":
            out.append("(?:" if c == "[" else ")?")
            i += 1
        elif c in "(|)":
            out.append("(?:" if c == "(" else c)
            i += 1
        elif c == " ":
            out.append(r"\s+")
            i += 1
        else:
            out.append(re.escape(c))
            i += 1
    return _Pattern(re.compile("".join(out) + r"\s*[?.!]*\s*$", re.I), kinds)


def match(text: str) -> Optional[Step]:
    """The operation a request describes, or None.

    When several phrases fit, the one with the most fixed words wins, so "start the print spooler service" is a
    service and not a program called "the print spooler service".

    Args:
        text (str): One request.

    Returns:
        Optional[Step]: The operation and its values.

    Raises:
        BadValue: If the best match has a value that can't be used.
    """
    body = _LEAD.sub("", text or "", count=1).strip()
    if not body or len(body) > 2000:
        return None
    best: Optional[tuple[int, Op, dict, dict]] = None
    for o in CATALOG.values():
        for phrase in o.phrases:
            p = compile_phrase(phrase)
            m = p.regex.match(body)
            if not m:
                continue
            got = {k: v for k, v in m.groupdict().items() if v is not None}
            # Fixed words count, and so does a value with a strict type; free text doesn't.
            fixed = len(body) - sum(len(v) for k, v in got.items() if p.kinds[k] in ("text", "rest", "path"))
            fixed += 0.5 * sum(p.kinds[k] == "path" for k in got)
            if best is None or fixed > best[0]:
                best = (fixed, o, got, p.kinds)
    if best is None:
        return None
    _, o, raw, kinds = best
    return Step(o, {**o.fixed, **{k: _clean(kinds[k], v) for k, v in raw.items()}})


_CHAIN = re.compile(r"\s*(?:;|,?\s+(?:and\s+)?then\s+|,?\s+and\s+(?:also\s+)?)\s*", re.I)


def parse(text: str) -> list[Step]:
    """The operations in a request: one, or several joined by "and", "then" or ";".

    A joined request counts only when every part is an operation, so nothing is ever half understood.

    Args:
        text (str): The request.

    Returns:
        list[Step]: The operations in order; empty when it isn't a request for Tethys.

    Raises:
        BadValue: If a value can't be used.
    """
    if _CHAIN.search(text or ""):
        steps = [match(p) for p in _CHAIN.split(text) if p.strip()]
        if len(steps) > 1 and all(steps):
            return [s for s in steps if s]
    one = match(text)
    return [one] if one else []


def suggestions(text: str, limit: int = 4) -> list[str]:
    """Phrases that share words with a request nothing matched.

    Args:
        text (str): The request.
        limit (int): How many. Defaults to ``4``.

    Returns:
        list[str]: Example phrases, closest first.
    """
    stop = {"the", "my", "a", "an", "to", "of", "on", "in", "for", "and", "is", "me", "please", "can", "you", "all"}
    want = {w for w in re.findall(r"[a-z]{2,}", (text or "").lower())} - stop
    scored = []
    for o in CATALOG.values():
        have = set(re.findall(r"[a-z]{2,}", (o.title + " " + o.phrases[0]).lower())) - stop
        hit = len(want & have)
        if hit:
            scored.append((hit / (len(have) + 2), example(o.phrases[0])))
    return [p for _, p in sorted(scored, key=lambda x: -x[0])[:limit]]


def example(phrase: str, sample: Optional[Callable[[str, str], str]] = None) -> str:
    """A sentence that fits a phrase, with sample values.

    Args:
        phrase (str): What you said.
        sample (Optional[Callable[[str, str], str]]): Gives a value for a name and type. Optional.

    Returns:
        str: The sentence.
    """
    def value(m: "re.Match[str]") -> str:
        """Fill one placeholder.

        Args:
            m ('re.Match[str]'): The placeholder.

        Returns:
            str: The finished text.
        """
        name, _, kind = m.group(1).partition(":")
        kind = kind or "text"
        return sample(name, kind) if sample else kind.split("|")[0] if "|" in kind else SAMPLES[kind]
    s = re.sub(r"\{([^}]+)\}", value, phrase)
    while re.search(r"[\[(]", s):                             # innermost first
        t = re.sub(r"\(([^()\[\]]*)\)|\[([^()\[\]]*)\]", lambda m: (m.group(1) or m.group(2) or "").split("|")[0], s)
        if t == s:
            break
        s = t
    return re.sub(r"\s+", " ", s).strip()
