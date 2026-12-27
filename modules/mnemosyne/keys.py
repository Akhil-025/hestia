"""Canonical fact-key helpers."""
from __future__ import annotations

import re
from typing import Optional, Tuple

_NAME_ALIASES = {"name", "my_name", "username", "user_name", "full_name"}
_JUNK_PREFIXES = {"what", "who", "hi", "hello", "hey", "my_name", "my"}
_REL_RE = re.compile(r"^(?:user_)?(?:my_)?(sister|brother|mother|father|mom|dad|"
                     r"wife|husband|partner|friend|son|daughter)(?:s)?(?:_name)?$")


def slugify_key(key: str) -> str:
    """Turn a fact's name into a short key.

    Args:
        key (str): Lookup key.

    Returns:
        str: The finished text.
    """
    s = re.sub(r"[^a-z0-9\s_]", "", str(key or "").lower())
    return re.sub(r"[\s_]+", "_", s).strip("_")


def canonical_key(key: str) -> str:
    """user_name for any name alias; <relation>_name for relatives; else a slug.

    Args:
        key (str): Lookup key.

    Returns:
        str: The text.
    """
    slug = slugify_key(key)
    if slug in _NAME_ALIASES:
        return "user_name"
    m = _REL_RE.match(slug)
    if m:
        rel = {"mom": "mother", "dad": "father"}.get(m.group(1), m.group(1))
        return f"{rel}_name"
    return slug


def in_words(key: str, value: str) -> str:
    """One fact as you would say it: ``user_is_allergic_to_peanuts: yes`` is "you're allergic to peanuts".

    Args:
        key (str): The name under which it is stored.
        value (str): The value.

    Returns:
        str: The phrase.
    """
    k, v = str(key), str(value).strip()
    m = re.match(r"user_(is|likes|dislikes)_(.+)", k)
    if m and v.lower() in ("yes", "true"):
        rest = m[2].replace("_", " ")
        return f"you're {rest}" if m[1] == "is" else f"you {m[1][:-1]} {rest}"
    if v.startswith("{"):                                      # a location is stored as a small table
        import json
        try:
            v = str(json.loads(v).get("label") or "") or v
        except ValueError:
            pass
    return f"{k.removeprefix('user_').replace('_', ' ')}: {v}"


def is_junk(key: str, value: str) -> bool:
    """Entries like 'what: my name' / 'hi my name: akhil' that are parse debris.

    Args:
        key (str): Lookup key.
        value (str): The value to work on.

    Returns:
        bool: True for yes, False for no.
    """
    k = str(key or "").strip().lower()
    v = str(value or "").strip()
    if not k or not v:
        return True
    if ":" in k or "?" in k or "?" in v:
        return True
    first = slugify_key(k).split("_")[0] if slugify_key(k) else ""
    return first in {"what", "who", "hi", "hello", "hey"}


_SALVAGE_RE = re.compile(
    r"^\s*(?:my|the)\s+(?P<k>[\w' ]{1,40}?)\s+(?:is|are|was)\s+(?P<v>\S.*?)\s*[.!]*\s*$",
    re.I)


_STATE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:(?:make a note|note|remember|remember that|note down|"
    r"keep in mind)(?:\s+that)?|i\s+want\s+you\s+to\s+(?:know|remember)(?:\s+that)?)\s+"
    r"(?:i\s+am|i'm|im)\s+(?:a\s+|an\s+)?(?P<v>[\w][\w \-]{0,80}?)\s*[.!]*\s*$", re.I)


_TRIGGER_RE = re.compile(
    r"^\s*(?:please\s+|hey\s+hestia[,\s]+)?(?:"
    r"(?:learn|remember|save|note)\s+(?:this\s+)?(?:new\s+)?fact\s*[:\-,]?(?:\s+that)?|remember(?:\s+that)?|make\s+a\s+note(?:\s+that)?|note\s+down(?:\s+that)?|"
    r"note(?:\s+that)?|keep\s+in\s+mind(?:\s+that)?|don'?t\s+forget\s+that|"
    r"i\s+want\s+you\s+to\s+(?:know|remember)(?:\s+that)?|"
    r"forget(?:\s+that)?|stop\s+remembering(?:\s+that)?"
    r")\s+", re.I)

_WORK_RE = re.compile(
    r"^\s*i\s+work\s+(?:as|at|for)\s+(?:a\s+|an\s+|the\s+)?(?P<v>\S.*?)\s*[.!]*\s*$", re.I)
_LIVE_RE = re.compile(
    r"^\s*i\s+(?:live|stay)\s+in\s+(?P<v>\S.*?)\s*[.!]*\s*$", re.I)
_LIKE_RE = re.compile(
    r"^\s*i\s+(?:like|love|enjoy|prefer|hate|dislike)\s+(?P<v>\S.*?)\s*[.!]*\s*$", re.I)


def fix_leading_typo(raw: str) -> str:
    """Repair a mistyped first word ("remeber that ..."), as the router does before it picks this intent.

    Args:
        raw (str): The user's words.

    Returns:
        str: The text, unchanged unless its first word is a known slip.
    """
    from core.intent_aliases import fix_trigger_typo
    head, sep, rest = (raw or "").lstrip().partition(" ")
    if not sep or not head.isalpha():
        return raw or ""
    fixed = fix_trigger_typo(head.lower())
    return raw if fixed == head.lower() else f"{fixed} {rest}"


def strip_trigger(raw: str) -> str:
    """'Remember that my favourite colour is teal' -> 'my favourite colour is teal'.

    Args:
        raw (str): Your own words.

    Returns:
        str: The cleaned trigger.
    """
    return _TRIGGER_RE.sub("", raw or "", count=1).strip()


def salvage_fact(raw: str) -> Optional[Tuple[str, str]]:
    """'my sister's name is Priya' -> ('sister_name', 'Priya');
    'make a note that I am vegetarian' -> ('user_is_vegetarian', 'yes');
    'remember that I work as an engineer' -> ('job', 'engineer').

    Args:
        raw (str): Your own words.

    Returns:
        Optional[Tuple[str, str]]: The name of the fact and its value. None if ``'?' in (raw or
            '')`` or ``not m or '?' in raw``.
    """
    if "?" in (raw or ""):
        return None
    original = fix_leading_typo(raw or "")
    s = _STATE_RE.match(original)
    raw = strip_trigger(original) or original
    if s is None:
        s = _STATE_RE.match("remember that " + raw)
    if s:
        trait = slugify_key(s.group("v"))
        if trait:
            return (f"user_is_{trait}", "yes")
    w = _WORK_RE.match(raw)
    if w:
        return ("job", w.group("v").strip())
    lv = _LIVE_RE.match(raw)
    if lv:
        return ("home_city", lv.group("v").strip())
    lk = _LIKE_RE.match(raw)
    if lk:
        slug = slugify_key(re.sub(r"^(?:my|the|a|an)\s+", "", lk.group("v").strip(), flags=re.I))
        verb = raw.split()[1].lower()
        pref = "dislikes" if verb in ("hate", "dislike") else "likes"
        if slug:
            return (f"user_{pref}_{slug}", "yes")
    m = _SALVAGE_RE.match(raw)
    if not m or "?" in raw:
        return None
    k = canonical_key(m.group("k").replace("'s", ""))
    return (k, m.group("v").strip()) if k else None
