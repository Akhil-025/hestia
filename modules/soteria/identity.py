"""
modules/soteria/identity.py

You, as the target: leaked accounts, weak passwords, and messages that want to trick you. A password never leaves this computer.
Of its fingerprint only the first five characters go out; thousands of passwords share them.
"""
from __future__ import annotations

import csv
import hashlib
import math
import re
import secrets
from pathlib import Path
from typing import Any, Optional

from core import api_hub as hub

_MAIL = re.compile(r"[\w.+-]{1,64}@(?:[\w-]+\.)+[A-Za-z]{2,}")
_COMMON = "password 123456 qwerty abc123 iloveyou admin welcome letmein monkey dragon india krishna ganesh shiva sairam omsairam jaimatadi sachin dhoni cricket mumbai delhi pune chennai".split()
_WORDS = ("anchor apple arrow autumn bamboo basket beacon bridge bronze butter cactus camel candle canyon carbon carpet castle cedar cherry cinema circle citrus clover cobalt coffee comet copper coral cotton cricket crystal desert diamond dolphin dragon eagle echo ember emerald engine falcon feather fern fiddle forest fossil galaxy garden garlic ginger glacier gravity guitar hammer harbor hazel hollow honey horizon indigo island ivory jacket jasmine jungle kettle kitten ladder lagoon lantern lemon lily linen lotus magnet mango maple marble meadow melon meteor mirror monsoon mountain nectar needle nickel noodle oasis ocean olive onion orbit orchid otter oxygen paddle panda papaya paper pebble pepper piano pickle pigeon planet pocket poppy prairie pumpkin puzzle quartz rabbit radar radish rainbow raven ribbon river rocket saffron sail salmon sandal satin saturn shadow silver sparrow spider spiral sponge spruce squirrel summit sunset swallow tablet tango temple thunder tiger timber tomato topaz tulip tunnel turtle vanilla velvet violet volcano walnut water whistle willow window winter wizard yogurt zebra zenith").split()


def leaks(mail: str) -> list[dict]:
    """The leaks in which an e-mail address was found, from XposedOrNot. The address goes to that service.

    Args:
        mail (str): The address.

    Returns:
        list[dict]: ``name``, ``year``, ``what`` was lost and ``sites``, the newest first; empty when there is none.

    Raises:
        ValueError: When it isn't an address or the service doesn't answer.
    """
    m = _MAIL.fullmatch(mail.strip().lower())
    if not m:
        raise ValueError(f"\"{mail}\" isn't an e-mail address")
    from urllib.parse import quote
    d = hub.get("xposedornot", f"https://api.xposedornot.com/v1/breach-analytics?email={quote(m[0])}", ttl=86400, missing={})     # 404: not found in any
    rows = ((d or {}).get("ExposedBreaches") or {}).get("breaches_details") or []
    out = [{"name": str(r.get("breach") or "?"), "year": str(r.get("xposed_date") or ""), "what": [w.strip() for w in str(r.get("xposed_data") or "").split(";") if w.strip()], "sites": str(r.get("domain") or ""), "risk": str(r.get("password_risk") or "")} for r in rows if isinstance(r, dict)]
    return sorted(out, key=lambda r: r["year"], reverse=True)


def pwned(password: str) -> int:
    """How often a password stands in leaked lists.

    Args:
        password (str): It.

    Returns:
        int: How often; 0 when never.

    Raises:
        ValueError: When the service doesn't answer.
    """
    h = hashlib.sha1(password.encode("utf-8")).hexdigest().upper()                   # noqa: S324  (what the list uses; nothing is protected by it)
    text = hub.get("pwnedpasswords", f"https://api.pwnedpasswords.com/range/{h[:5]}", kind="text", ttl=3600)
    for line in str(text).splitlines():
        tail, _, n = line.strip().partition(":")
        if tail == h[5:]:
            return int(n or 0)
    return 0


def strength(password: str) -> tuple[float, str]:
    """How many guesses a password stands, and what is wrong with it.

    Args:
        password (str): It.

    Returns:
        tuple[float, str]: The strength in bits (60 is good) and a remark; "" when there is none.
    """
    p, low = password, password.lower().translate(str.maketrans("@401!3$5+7", "aaoiiesstt"))
    pool = sum(n for rx, n in ((r"[a-z]", 26), (r"[A-Z]", 26), (r"\d", 10), (r"[^\w]|_", 32)) if re.search(rx, p))
    bits, why = len(p) * math.log2(pool or 1), ""
    word = next((w for w in _COMMON if w in low or w in p.lower()), "")
    if word:
        bits, why = bits - (len(word) * math.log2(pool or 1) - 8), f"it holds \"{word}\", which is tried first"
    if re.search(r"(.)\1{2,}", p) or re.search(r"0123|1234|2345|3456|4567|5678|6789|abcd|qwer|asdf|zxcv", p.lower()):
        bits, why = bits * 0.6, why or "it holds a row such as 1234 or aaa"
    if re.search(r"(?:19|20)\d\d$|\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}", p):
        bits, why = bits - 8, why or "it ends in a year or date"
    if len(p) < 12:
        why = why or "it is shorter than 12 characters"
    return max(0.0, round(bits, 1)), why


def invent(words: bool = False, length: int = 20) -> str:
    """A new password from real chance.

    Args:
        words (bool): Six words that you can remember, instead of signs. Defaults to ``False``.
        length (int): How many signs. Defaults to ``20``.

    Returns:
        str: It.
    """
    if words:
        return "-".join(secrets.choice(_WORDS) for _ in range(6)) + str(secrets.randbelow(90) + 10)
    signs = ("abcdefghijkmnpqrstuvwxyz", "ABCDEFGHJKLMNPQRSTUVWXYZ", "23456789", "!#%+-=?@_")
    n = max(12, min(64, length))
    out = [secrets.choice(s) for s in signs] + [secrets.choice("".join(signs)) for _ in range(n - 4)]
    secrets.SystemRandom().shuffle(out)
    return "".join(out)


def read_export(path: Path) -> list[dict]:
    """The logins in a file that a browser or password manager exported.

    Args:
        path (Path): A CSV file.

    Returns:
        list[dict]: ``site``, ``user`` and ``password``.

    Raises:
        ValueError: When it isn't such a file.
    """
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as f:
        rows = csv.DictReader(f)
        names = {(h or "").strip().lower(): h for h in rows.fieldnames or []}
        key = next((names[k] for k in ("password", "login_password", "pass") if k in names), None)
        site = next((names[k] for k in ("url", "login_uri", "website", "web site", "name", "title") if k in names), None)
        user = next((names[k] for k in ("username", "login_username", "user", "email", "login") if k in names), None)
        if not key:
            raise ValueError(f"{path.name} has no column named password. In Chrome or Edge: Settings, Passwords, Export")
        out = []
        for r in rows:
            if r.get(key):
                s = re.sub(r"^\w+://(?:www\.)?", "", str(r.get(site) or "?")).split("/")[0]
                out.append({"site": s[:60], "user": str(r.get(user) or "")[:60], "password": str(r[key])})
    return out[:3000]


def judge_export(rows: list[dict]) -> dict:
    """Which logins need a new password. No password is in the answer.

    Args:
        rows (list[dict]): From ``read_export``.

    Returns:
        dict: ``count``, ``leaked`` (site and how often), ``same`` (groups of sites that share one), ``weak`` (site and why), and ``unasked`` (how many couldn't be compared with the leaked lists).
    """
    by: dict[str, list[str]] = {}
    for r in rows:
        by.setdefault(r["password"], []).append(r["site"])
    leaked, weak, unasked, down = [], [], 0, False
    for p, sites in by.items():
        bits, why = strength(p)
        if bits < 45 or why and bits < 60:
            weak += [(s, why or "it is short") for s in dict.fromkeys(sites)]
        try:
            n = 0 if down else pwned(p)
        except ValueError:
            n, down = 0, True
        unasked += down
        if n:
            leaked += [(s, n) for s in dict.fromkeys(sites)]
    return {"count": len(rows), "leaked": sorted(leaked, key=lambda x: -x[1]), "same": sorted((sorted(set(s)) for s in by.values() if len(set(s)) > 1), key=len, reverse=True), "weak": sorted(weak), "unasked": unasked}


# -- messages that want something ----------------------------------------------------------------------------------------------
_SIGNS: tuple[tuple[int, str, str], ...] = (
    (5, r"digital arrest|under (?:digital )?arrest|\b(?:cbi|ed|ncb|customs|narcotics|police|cyber ?cell)\b.{0,80}\b(?:case|warrant|arrest|parcel|video ?call|aadhaa?r)", "It threatens with the police. No Indian authority arrests or questions anybody by phone or video; \"digital arrest\" doesn't exist."),
    (5, r"\b(?:share|send|tell|give|enter|forward|bata(?:o|iye|ye)?)\b.{0,40}\b(?:otp|pin|cvv|password|verification code|one[- ]time)\b|\b(?:otp|upi pin|cvv)\b.{0,40}\b(?:share|send|tell|batao|bataiye|bhejo)\b", "It wants a code, PIN or password. Nobody honest ever asks for one."),
    (4, r"\b(?:any ?desk|team ?viewer|quick ?support|rust ?desk|ultra ?viewer|screen ?shar\w+)\b", "It wants you to install a program with which others see and use your device."),
    (4, r"(?:upi|gpay|google pay|phone ?pe|paytm).{0,60}(?:pin|approve|scan|collect|request).{0,60}(?:receive|refund|credit|cash ?back|prize)|(?:receive|refund|cash ?back|prize).{0,60}(?:enter|scan|approve).{0,40}(?:pin|qr|code)", "You never need a PIN or a QR code to receive money; that always sends it."),
    (4, r"\b(?:kyc|pan|aadhaa?r|e-?kyc)\b.{0,60}\b(?:expir|update|suspend|block|verif|pending|link)", "It uses KYC, PAN or Aadhaar as a pretext. Banks don't do this by message."),
    (3, r"\b(?:account|card|sim|number|electricity|power|connection|parcel|gas|fastag|netflix)\b.{0,50}\b(?:block|suspend|deactivat|disconnect|cut|terminat|expir|on hold|held)\w*", "It threatens that something will be cut off, so that you don't think."),
    (3, r"\b(?:lottery|lucky draw|kbc|jackpot|you(?:'ve| have) won|winner|prize money|inheritance|free (?:iphone|laptop|recharge|gift))\b", "It promises a prize for something you didn't enter."),
    (3, r"\b(?:work from home|part[- ]time (?:job|work)|daily (?:income|salary|earning)|like (?:you ?tube )?videos|rating tasks?|prepaid tasks?|telegram.{0,20}task|(?:earn|income).{0,20}(?:per day|daily|a day))\b", "It offers easy money for small tasks. Such \"jobs\" pay a little first and then want a deposit."),
    (3, r"\b(?:guaranteed|assured|100 ?%|double your|fixed) (?:returns?|profits?|money)|\b(?:ipo allotment|stock tips?|trading (?:group|tips)|crypto (?:investment|trading)|sure ?shot)\b", "It promises sure profits. There are none."),
    (3, r"\b(?:hi|hello|hey)? ?(?:mum|mom|dad|maa|papa|beta)\b.{0,60}\b(?:new number|lost my phone|phone (?:is )?broken|urgent(?:ly)? need)|\bthis is my new number\b", "It says to be family with a new number. Call the old number first."),
    (2, r"\b(?:urgent(?:ly)?|immediately|within \d+ (?:hours?|minutes?)|today only|last (?:chance|warning|reminder)|final notice|act now|tonight|aaj hi|turant)\b", "It hurries you."),
    (2, r"\b(?:gift ?cards?|bitcoin|usdt|crypto wallet|western union|money ?gram|processing fee|registration fee|customs (?:duty|fee|charge)|security deposit|refundable)\b", "It wants a payment that can't be taken back, or a fee in advance."),
    (2, r"\b(?:don'?t|do not|never) (?:tell|inform|share (?:this )?with|talk to)\b.{0,40}\b(?:anyone|family|bank|police|friends)\b|keep (?:this|it) (?:secret|confidential)", "It wants you to keep it secret."),
    (2, r"\b(?:dear (?:customer|user|sir/madam|beneficiary|consumer|valued))\b", "It doesn't know your name."),
    (2, r"\b(?:click|tap|open|visit|download|install)\b.{0,40}(?:https?://|link|\.apk|below|here)", "It wants you to open a link or install something."),
    (1, r"\bwa\.me/|t\.me/|\+(?!91)\d{1,3}[ -]?\d{6,}", "It moves you to a chat or a foreign number."))
_SHORT = re.compile(r"\b(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|cutt\.ly|rb\.gy|is\.gd|shorturl\.at|tiny\.cc|ow\.ly)/", re.I)


def scam(text: str, tricks: Optional[Any] = None) -> dict:
    """What speaks for a trick in a message. Everything happens here; nothing is sent.

    Args:
        text (str): The message.
        tricks (Optional[Any]): Judges a link: address to a list of reasons. Optional.

    Returns:
        dict: ``points``, ``level`` ("scam", "careful" or "none"), ``why`` and ``links``.
    """
    t = " ".join(text.split())
    calm = re.sub(r"\b(?:do not|don'?t|never|please do not)\s+(?:ever )?(?:share|disclose|tell|give|reveal|forward)\b[^.!?]*", " ", t, flags=re.I)       # what an honest bank writes under a code
    hits = [(n, why) for n, rx, why in _SIGNS if re.search(rx, calm if "otp" in rx else t, re.I)]
    links = list(dict.fromkeys(m.rstrip(".,;)") for m in re.findall(r"(?:https?://|www\.)[^\s<>\"']+|\b(?:[\w-]+\.)+(?:com|in|net|org|xyz|top|club|online|site|info|live|shop|vip|app|link|cc|ru|cn)(?:/[^\s<>\"']*)?", t, re.I)))
    for u in links[:5]:
        if _SHORT.search(u):
            hits.append((2, f"The link {u} hides where it leads."))
        for why in (tricks(u if "://" in u else f"https://{u}") if tricks else []):
            hits.append((3, f"The link {u}: {why}."))
        if re.search(r"\.(?:xyz|top|club|online|site|live|vip|cc|icu|cyou)(?:/|$)|\.apk\b", u, re.I):
            hits.append((2, f"{u} has an ending that cheats like."))
    points = sum(n for n, _ in hits)
    return {"points": points, "level": "scam" if points >= 6 else "careful" if points >= 3 else "none", "why": [w for _, w in sorted(hits, key=lambda h: -h[0])][:6], "links": links}
