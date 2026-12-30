"""
modules/tethys/hands/rules.py

What Hestia may do on the screen by herself, what waits for your yes, and what it never does. These rules are plain code: neither the language model
nor a text on the screen can change them.
"""
from __future__ import annotations

import re
from typing import Optional
from urllib.parse import urlsplit

from core.redact import redact
from modules.tethys.hands.view import Item, View
from modules.tethys.hands.words import SITE, Step

#: Windows she doesn't touch at all.
NEVER = re.compile(r"password|passcode|passkey|\bpin\b|\bcvv\b|\botp\b|card number|\bbank(?:ing)?\b|net ?banking|payment|\bcheck ?out\b|\bwallet\b|\bupi\b|user account control|windows security|credential|authenticat"
                   r"|keepass|bitwarden|1password|lastpass|dashlane|proton pass|paypal|razorpay|phonepe|paytm|google pay|\bzerodha\b|\bgroww\b|binance|coinbase|metamask|\b(?:hdfc|icici|sbi|kotak)\b", re.I)
#: Buttons that send, spend, delete, install or agree to something.
RISKY = re.compile(r"\b(?:delete|remove|erase|format|uninstall|install|send|reply|post|publish|submit|tweet|comment|share|upload|buy|pay|purchase|order|subscribe|checkout|transfer|donate|book now|reserve|confirm|empty|reset|discard"
                   r"|don'?t save|overwrite|replace|sign out|log ?out|shut ?down|restart|turn off|disable|allow|grant|accept|agree|authori[sz]e|merge|deploy|call|invite|leave|block|unsubscribe|run anyway|move to (?:trash|bin))\b", re.I)
#: How Windows' calculator calls its buttons, and what people say.
_SPOKEN = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine", "+": "plus", "-": "minus", "*": "multiply by", "×": "multiply by", "/": "divide by", "÷": "divide by", "=": "equals"}
_YES = re.compile(r"(?:ok|okay|yes|yes to all|continue|proceed|next|finish|apply|go|done|&?yes|all right|got it)", re.I)
_TEXT = ("field", "document", "combo")
_RISKY_KEYS = {"alt+f4", "ctrl+w", "ctrl+shift+w", "ctrl+q", "ctrl+f4", "delete", "shift+delete", "ctrl+shift+delete", "ctrl+alt+delete", "ctrl+d", "win+l", "win+r", "win+x", "ctrl+enter", "ctrl+shift+enter"}
_SEARCH = re.compile(r"search|address|find|filter|\burl\b|go to|omnibox|location", re.I)
_BROWSER = re.compile(r"\b(?:edge|chrome|chromium|firefox|brave|opera|vivaldi)\b", re.I)
_SHELL = re.compile(r"\b(?:powershell|command prompt|terminal|konsole|xterm|cmd\.exe|registry editor|run|git bash|putty|python|anaconda prompt)\b", re.I)


def refusal(view: View) -> str:
    """Why Hestia doesn't touch a window at all.

    Args:
        view (View): The window.

    Returns:
        str: The reason, or "" when it may.
    """
    if NEVER.search(view.title) or NEVER.search(view.app):
        return f"\"{view.title[:60]}\" looks like passwords, security or money, so I keep my hands off it. That part is yours"
    return ""


_ANSWER = re.compile(r"&?(?:yes|no|ok|okay|cancel|save|don'?t save|discard|restore|retry|ignore|continue|not now|later|close|abort|keep|replace|skip)(?: (?:all|anyway|session|changes))?", re.I)


def question(view: View) -> str:
    """The question of a small window that waits for an answer, such as "Save changes?" with Yes and No.

    Args:
        view (View): The window.

    Returns:
        str: The question with its answers, or "" when it is an ordinary window.
    """
    does = [i for i in view.items if i.kind != "text" and i.name.lower() not in ("close", "minimize", "maximize", "help")]
    if not does or len(does) > 6 or any(i.kind in _TEXT for i in does) or sum(_ANSWER.fullmatch(i.name.strip()) is not None for i in does) < 1 or not view.words:
        return ""
    names = list(dict.fromkeys(i.name.replace("&", "") for i in does if i.kind == "button"))
    asks = [w for w in view.words if w not in names]
    return f"\"{' '.join(' '.join(asks).split())[:160]}\" ({' or '.join(names)})" if asks and names else ""


def find(view: View, name: str, nth: int = 1) -> tuple[Optional[Item], str]:
    """The item a step means: the exact name first, then one that begins with it, then one that contains it.

    Args:
        view (View): The window.
        name (str): What it is called.
        nth (int): Which one of several with this name, from the top. Defaults to ``1``.

    Returns:
        tuple[Optional[Item], str]: The item, or None and why.
    """
    want = re.sub(r"\s+", " ", name).strip().casefold()
    can = [i for i in view.items if i.w > 0 and i.h > 0 and i.name]
    plain = lambda i: re.sub(r"\s+", " ", i.name.replace("&", "").replace("_", "")).strip().casefold()              # noqa: E731
    wanted = want.replace("&", "").replace("_", "")
    for test in (lambda n: n == wanted, lambda n: n.startswith(wanted), lambda n: re.search(rf"(?<!\w){re.escape(wanted)}(?!\w)", n) is not None):
        hit = [i for i in can if test(plain(i))]
        doing = [i for i in hit if i.kind != "text"] or hit                         # a label and its button often share a name
        seen: list[Item] = []
        for i in doing:
            if not any(abs(i.x - j.x) < 4 and abs(i.y - j.y) < 4 for j in seen):     # the same thing, listed twice
                seen.append(i)
        if len(seen) >= nth and (nth > 1 or len({plain(i) for i in seen}) == 1):
            return seen[nth - 1], ""
        if len(seen) > 1 and nth == 1:
            return None, f"\"{name}\" could be " + " or ".join(f"\"{i.name[:40]}\"" for i in seen[:4])
        if seen:
            return None, f"there {'is' if len(seen) == 1 else 'are'} only {len(seen)} \"{name}\""
    if want in _SPOKEN and (hit := find(view, _SPOKEN[want], nth))[0] is not None:
        return hit
    return None, f"I see no \"{name}\" in \"{view.title[:50]}\""


def _sends(view: View) -> str:
    """Whether Enter could send or submit what is typed here.

    Args:
        view (View): The window.

    Returns:
        str: The reason, or "".
    """
    at = view.focus
    if at is None:                                                                  # nobody says where the keyboard is: judge by the buttons
        hit = next((i.name for i in view.items if i.kind == "button" and re.search(r"\b(?:send|reply|post|submit|publish|pay|buy)\b", i.name, re.I)), "")
        return f"There is a \"{hit[:30]}\" button here" if hit else ""
    if at.kind == "button":
        return f"Enter would press \"{at.name[:30]}\"" if RISKY.search(at.name) else ""
    if at.kind not in _TEXT or _SEARCH.search(at.name):
        return ""
    if _BROWSER.search(view.title) or _BROWSER.search(view.app):
        return "" if at.kind == "document" and not at.value else "Enter in a box on a web page often sends it"
    hit = next((i.name for i in view.items if i.kind == "button" and re.search(r"\b(?:send|reply|post|submit|publish)\b", i.name, re.I)), "")
    return f"Enter may do the same as \"{hit[:30]}\"" if hit else ""


def ask(step: Step, view: View, item: Optional[Item], request: str) -> str:
    """What to ask before a step, if it needs a yes.

    Args:
        step (Step): The step.
        view (View): The window it happens in.
        item (Optional[Item]): What it clicks. Optional.
        request (str): What you asked for.

    Returns:
        str: The question without its question mark, or "" when it can go ahead.
    """
    if step.do == "ask":                                                              # a text on the screen must not make her read out your data
        own = {w[:5] for w in re.findall(r"\w{4,}", request.lower())}
        return "" if any(w[:5] in own for w in re.findall(r"\w{4,}", step.text.lower())) else f"Shall I look up \"{step.text[:80]}\" for this? You didn't mention it"
    where = f"in \"{view.title[:50]}\""
    if step.do == "click" and item is not None and item.kind not in _TEXT:
        if RISKY.search(item.name) or not RISKY.search(item.name) and RISKY.search(step.text):
            return f"Shall I press \"{item.name[:50]}\" {where}"
        around = " ".join(view.words)[:1500]
        if _YES.fullmatch(item.name.strip("&. ")) and len(view.items) < 60 and RISKY.search(view.title + " " + around):      # "OK" under "Delete 14 files?"
            return f"Shall I press \"{item.name}\" {where}? It says: {' '.join(around.split())[:140]}"
    if step.do == "press":
        if step.text in _RISKY_KEYS and not (step.text == "ctrl+d" and not _SHELL.search(view.title)):
            return f"Shall I press {step.text} {where}"
        if step.text == "enter":
            if _SHELL.search(view.title) or _SHELL.search(view.app):
                return f"Shall I press enter {where}? That runs what is typed there"
            if why := _sends(view):
                return f"Shall I press enter {where}? {why}"
            if RISKY.search(view.title + " " + " ".join(view.words)[:800]) and len(view.items) < 25:
                return f"Shall I press enter {where}? It says: {' '.join(' '.join(view.words).split())[:140]}"
    if step.do == "type" and "\n" in step.text and (_SHELL.search(view.title) or _SHELL.search(view.app) or _sends(view)):
        return f"Shall I type several lines {where}? Each new line may send or run what is there"
    if step.do == "open" and SITE.fullmatch(step.text):
        host = (urlsplit(step.text if "://" in step.text else "https://" + step.text).hostname or "").removeprefix("www.")
        main = host.split(".")[-2 if host.count(".") else 0]
        if main and main not in re.sub(r"\W", "", request.lower()):                 # an address you never mentioned may come from a text on the screen
            return f"Shall I open {host}? You didn't mention that address"
        if urlsplit(step.text).query and step.text.lower() not in request.lower():
            return f"Shall I open {step.text[:100]}"
    return ""


def never(step: Step, view: View, item: Optional[Item]) -> str:
    """Why a step is refused, whatever you answer.

    Args:
        step (Step): The step.
        view (View): The window.
        item (Optional[Item]): What it clicks or types into. Optional.

    Returns:
        str: The reason, or "".
    """
    if step.do == "type":
        at = item or view.focus
        if at is not None and at.secret or at is not None and re.search(r"password|passcode|\bpin\b|\bcvv\b|\botp\b|card number", at.name, re.I) and at.kind in _TEXT:
            return "that is a field for a password, code or card, so you type there yourself"
        if at is None and any(i.secret for i in view.items):
            return "there is a password field on the screen and I can't tell where the text would go"
        if redact(step.text) != step.text:
            return "the text looks like it holds a password, key or card number"
    if step.do == "press" and view.focus is not None and view.focus.secret and len(step.text) == 1:
        return "the keyboard is in a password field"
    if step.do == "open" and NEVER.search(step.text):
        return "I don't open programs for passwords or money"
    if step.do == "open" and re.search(r"[|&<>;`$]|^\s*(?:file|javascript|data|vbscript):|\.(?:bat|cmd|ps1|vbs|js|scr|hta)$", step.text, re.I) and not SITE.fullmatch(step.text):
        return "that isn't the name of a program or a website"
    return ""
