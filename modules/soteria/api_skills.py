"""
modules/soteria/api_skills.py

Second opinions on links, sites, addresses, devices and security holes, from public services. Soteria only looks up what others have
reported: it never uploads a file and never submits a link for a public scan.
"""
from __future__ import annotations

import base64
import ipaddress
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

from core import api_hub as hub
from core.skills import Skills, listed, plural

SKILLS = Skills("soteria")
_URL = r"(?:https?://)?[\w-]+(?:\.[\w-]+)+(?::\d+)?(?:/\S*)?"
_HOST = r"[a-z0-9-]+(?:\.[a-z0-9-]+)+"
#: Ends of names that hold a public suffix of two parts, so "sbi.co.in" is one name.
_TWO = re.compile(r"\.(?:co|com|org|net|gov|nic|ac|edu|res|gen|firm|ind)\.[a-z]{2}$")


def _owner(host: str) -> str:
    """The registered name a host belongs to.

    Args:
        host (str): Such as ``login.example.co.in``.

    Returns:
        str: Such as ``example.co.in``.
    """
    parts = host.lower().rstrip(".").split(".")
    return ".".join(parts[-3 if _TWO.search("." + host.lower()) else -2:])


def _age(host: str) -> Optional[tuple[int, str]]:
    """How long a name has been registered.

    Args:
        host (str): The site.

    Returns:
        Optional[tuple[int, str]]: Days and the date; None when the registry doesn't say.
    """
    d = hub.get("rdap", f"https://rdap.org/domain/{_owner(host)}", ttl=86400, timeout=15)
    at = next((e["eventDate"] for e in (d or {}).get("events") or [] if e.get("eventAction") == "registration"), "")
    return ((date.today() - date.fromisoformat(at[:10])).days, at[:10]) if at else None


def _tricks(url: str) -> list[str]:
    """Signs of a trap in the address itself; needs no service.

    Args:
        url (str): The link.

    Returns:
        list[str]: What is odd.
    """
    u = urlsplit(url)
    host = (u.hostname or "").lower()
    odd = []
    if "@" in u.netloc:
        odd.append("it hides the real site behind an @")
    if "xn--" in host or not host.isascii():
        odd.append("it uses letters that only look like normal ones")
    if re.fullmatch(r"[\d.]+", host):
        odd.append("it leads to a bare number, not a name")
    if host.count(".") >= 4:
        odd.append("it has many parts, so the real owner is easy to miss: it is " + _owner(host))
    brands = r"(?:sbi|hdfc|icici|axis|paytm|phonepe|gpay|google|amazon|flipkart|netflix|microsoft|apple|paypal|irctc|incometax|uidai|whatsapp|instagram|facebook)"
    hit = re.search(brands, host)
    if hit and hit[0] not in _owner(host).split(".")[0].split("-")[:1] and not _owner(host).startswith(hit[0]):
        odd.append(f"it says {hit[0]}, but belongs to {_owner(host)}")
    elif hit and re.search(rf"{hit[0]}[-]\w|\w-{hit[0]}", _owner(host)):
        odd.append(f"{_owner(host)} only looks like {hit[0]}'s own name")
    if u.scheme == "http":
        odd.append("it isn't encrypted (http)")
    return odd


def _is_link(m: dict) -> bool:
    """Whether the words name a site and not a file, such as bracket.gcode.

    Args:
        m (dict): The parts of the request.

    Returns:
        bool: True for a link.
    """
    u = m.get("u") or m.get("u2") or ""
    end = u.split("://")[-1].split("/")[0].split(":")[0].rsplit(".", 1)[-1].lower()
    files = r"gcode|stl|step|stp|iges|obj|dxf|dwg|pdf|docx?|xlsx?|pptx?|csv|txt|md|py|js|json|ya?ml|exe|msi|apk|jar|bat|ps1|dll|7z|rar|tar|gz|png|jpe?g|heic|gif|svg|mp[34]|wav|mkv|html?|ipynb|log|ini|toml|f3d|sldprt"
    return "://" in u or "/" in u or (end.isalpha() and not re.fullmatch(files, end))


@SKILLS.add("soteria_check_link", rf"(?:is|check|scan) (?:this |the )?(?:link|site|website|url|page)?\s*:?\s*(?:safe\s*:?\s*)?(?P<u>{_URL})(?: (?:safe|a scam|dangerous|a virus|phishing|legit|real))?(?: to open)?", rf"(?:can|should) i (?:open|click|trust)(?: on)? (?:this |the )?(?:link |site )?:?\s*(?P<u2>{_URL})", check=_is_link)
def check_link(so: Any, text: str, m: dict) -> tuple[str, dict]:
    """What the address itself gives away and what the security services know about it.

    Say, for example: "is this link safe https://example.com".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): ``u`` is the link.

    Returns:
        tuple[str, dict]: The verdict with its reasons.

    Raises:
        ValueError: When there is no link.
    """
    url = (m.get("u") or m.get("u2") or (re.search(r"https?://\S+", text) or [""])[0]).rstrip(".,;)")
    if not url:
        raise ValueError("Which link?")
    url = url if "://" in url else "https://" + url
    host = (urlsplit(url).hostname or "").lower()
    bad, asked, silent = [], [], []

    def google() -> str:
        """Google's list.

        Returns:
            str: What is wrong, or "".
        """
        d = hub.get("safebrowsing", "https://safebrowsing.googleapis.com/v4/threatMatches:find", body={"client": {"clientId": "hestia", "clientVersion": "1.0"}, "threatInfo": {"threatTypes": ["MALWARE", "SOCIAL_ENGINEERING", "UNWANTED_SOFTWARE"], "platformTypes": ["ANY_PLATFORM"], "threatEntryTypes": ["URL"], "threatEntries": [{"url": url}]}}, ttl=300) or {}
        return "Google lists it as " + listed(sorted({x["threatType"].lower().replace("_", " ").replace("social engineering", "phishing") for x in d["matches"]})) if d.get("matches") else ""

    def total() -> str:
        """VirusTotal's scanners.

        Returns:
            str: What is wrong, or "".

        Raises:
            ValueError: When nobody has sent it in yet.
        """
        d = hub.get("virustotal", "https://www.virustotal.com/api/v3/urls/" + base64.urlsafe_b64encode(url.encode()).decode().rstrip("="), ttl=1800) or hub.get("virustotal", f"https://www.virustotal.com/api/v3/domains/{host}", ttl=1800)
        if not d:
            raise ValueError("VirusTotal has never seen it")
        s = d["data"]["attributes"]["last_analysis_stats"]
        n = s.get("malicious", 0) + s.get("suspicious", 0)
        return f"{n} of {sum(s.values())} scanners at VirusTotal warn about it" if n else ""

    def haus() -> str:
        """URLhaus.

        Returns:
            str: What is wrong, or "".
        """
        d = hub.get("urlhaus", "https://urlhaus-api.abuse.ch/v1/host/", form={"host": host}, ttl=1800) or {}
        return f"URLhaus knows {plural(int(d.get('url_count') or 1), 'address', 'addresses')} there that spread malware" if d.get("query_status") == "ok" else ""

    def scan() -> str:
        """Earlier public scans at urlscan.io.

        Returns:
            str: What is wrong, or "".
        """
        rows = (hub.get("urlscan", "https://urlscan.io/api/v1/search/", {"q": f"domain:{host} AND verdicts.malicious:true", "size": 5}, ttl=1800) or {}).get("results") or []
        return f"urlscan.io has marked it as malicious in {plural(len(rows), 'scan')}" if rows else ""

    def reports() -> str:
        """AlienVault OTX.

        Returns:
            str: What is wrong, or "".
        """
        n = ((hub.get("otx", f"https://otx.alienvault.com/api/v1/indicators/domain/{host}/general", ttl=1800) or {}).get("pulse_info") or {}).get("count") or 0
        return f"{n} threat reports at OTX name it" if n >= 3 else ""
    ways: list[tuple[str, Callable[[], str]]] = [("safebrowsing", google), ("virustotal", total), ("urlhaus", haus), ("urlscan", scan), ("otx", reports)]
    for name, ask in ways:
        if not hub.ready(name):
            silent.append(hub.service(name).name)
            continue
        try:
            said = ask()
            asked.append(hub.service(name).name)
            if said:
                bad.append(said)
        except (ValueError, KeyError, TypeError):
            continue
    odd = _tricks(url)
    try:
        age = _age(host) if not re.fullmatch(r"[\d.:]+", host) else None
    except ValueError:
        age = None
    if age and age[0] < 60:
        odd.append(f"the name was registered only {plural(age[0], 'day')} ago")
    data = {"url": url, "bad": bad, "odd": odd, "asked": asked, "registered": age and age[1]}
    if bad:
        return f"Don't open it. {'; '.join(bad)}." + (f" Also, {listed(odd)}." if odd else ""), data
    base = f"The name {_owner(host)} has existed since {age[1]}. " if age else ""
    if odd:
        return f"Careful: {listed(odd)}. {base}" + (f"{listed(asked)} {'has' if len(asked) == 1 else 'have'} no warning about it, but new traps aren't on their lists yet." if asked else "No scanner was asked, because none has a key."), data
    if not asked:
        return f"I see nothing odd in the address. {base}But no scanner was asked: that needs a free key, best from {silent[1]}. Say \"how do I get a key for {silent[1]}\".", data
    return f"No warning from {listed(asked)}, and nothing odd in the address. {base}That isn't a promise: don't type a password if somebody sent you the link.", data


@SKILLS.add("soteria_check_address", r"(?:check|look up|who is|what is|whose is) (?:the )?(?:ip )?(?:address )?(?P<i>\d{1,3}(?:\.\d{1,3}){3})(?: (?:safe|dangerous))?", r"is (?:the )?(?:ip )?(?:address )?(?P<i2>\d{1,3}(?:\.\d{1,3}){3}) (?:safe|dangerous|bad|an attacker)")
def check_address(so: Any, text: str, m: dict) -> tuple[str, dict]:
    """What is known about an address on the internet.

    Say, for example: "check the address 1.1.1.1".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): ``i`` is the address.

    Returns:
        tuple[str, dict]: Open doors, holes and reports.

    Raises:
        ValueError: When it isn't an address on the internet.
    """
    try:
        ip = ipaddress.ip_address(m.get("i") or m.get("i2") or "")
    except ValueError as exc:
        raise ValueError("Which address? For example \"check the address 1.1.1.1\"") from exc
    if not ip.is_global:
        return f"{ip} is an address inside a home or office network, not on the internet. \"Who is in my network\" shows what it is.", {"ip": str(ip), "private": True}
    lines, data = [], {"ip": str(ip)}
    d = hub.get("internetdb", f"https://internetdb.shodan.io/{ip}", ttl=3600)
    if d:
        data.update(ports=d.get("ports"), names=d.get("hostnames"), holes=d.get("vulns"))
        lines.append((f"It belongs to {listed(d['hostnames'][:3])}. " if d.get("hostnames") else "") + (f"Open doors: {', '.join(map(str, d['ports'][:12]))}." if d.get("ports") else "No open doors.") + (f" Known holes: {listed(d['vulns'][:5])}." if d.get("vulns") else ""))
    else:
        lines.append("Shodan has seen nothing open there.")
    if hub.ready("abuseipdb"):
        try:
            a = (hub.get("abuseipdb", "https://api.abuseipdb.com/api/v2/check", {"ipAddress": str(ip), "maxAgeInDays": 90}, ttl=3600) or {})["data"]
            data["reports"] = a["totalReports"]
            lines.append(f"{a.get('isp') or 'Unknown provider'}, {a.get('countryCode') or '?'}. " + (f"Reported {a['totalReports']} times for attacks in 90 days, {a['abuseConfidenceScore']}% sure that it is bad." if a["totalReports"] else "Nobody reported it for attacks in 90 days."))
        except (ValueError, KeyError) as exc:
            lines.append(f"{exc}." if isinstance(exc, ValueError) else "")
    return f"{ip}: " + " ".join(x for x in lines if x), data


@SKILLS.add("soteria_domain", rf"how old is (?:the )?(?:domain|site|website) (?P<h>{_HOST})", rf"(?:whois|who owns|who registered) (?:the )?(?:domain |site |website )?(?P<h2>{_HOST})", rf"(?:look up|check) the domain (?P<h3>{_HOST})")
def domain(so: Any, text: str, m: dict) -> tuple[str, dict]:
    """Who registered a site, since when and until when, and where it leads.

    Say, for example: "how old is the domain example.com".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): ``h`` is the site.

    Returns:
        tuple[str, dict]: The registration.

    Raises:
        ValueError: When the registry doesn't know it.
    """
    host = (m.get("h") or m.get("h2") or m.get("h3") or "").lower()
    if not host:
        raise ValueError("Which site?")
    name = _owner(host)
    d = hub.get("rdap", f"https://rdap.org/domain/{name}", ttl=86400, timeout=15)
    if not d:
        raise ValueError(f"The registry has no entry for {name}. Either nobody owns it, or its country keeps the list to itself")
    when = {e.get("eventAction"): str(e.get("eventDate"))[:10] for e in d.get("events") or []}
    who = ""
    for e in d.get("entities") or []:
        if "registrar" in (e.get("roles") or []):
            who = next((x[3] for x in (e.get("vcardArray") or [0, []])[1] if x[0] == "fn"), "")
    ips = [a["data"] for a in (hub.get("rdap", "https://dns.google/resolve", {"name": host, "type": "A"}, ttl=600) or {}).get("Answer") or [] if a.get("type") == 1]
    age = (date.today() - date.fromisoformat(when["registration"])).days if when.get("registration") else None
    return f"{name}" + (f" was registered on {when['registration']}, {plural(age // 365, 'year') if age >= 365 else plural(age, 'day')} ago" if age is not None else " is registered") + (f", through {who}" if who else "") + (f", until {when['expiration']}" if when.get("expiration") else "") + "." + (f" It leads to {listed(ips[:3])}." if ips else " It leads nowhere right now.") + (" A name this young that asks for money or a password is most likely a trap." if age is not None and age < 90 else ""), {"domain": name, **when, "registrar": who, "addresses": ips}


@SKILLS.add("soteria_breached_company", r"(?:was|were|has|have) (?P<c>[\w .&-]+?) (?:been )?(?:breached|hacked|leaked)", r"(?:show |what are |list )?(?:the )?(?:latest|recent|newest) (?:data )?(?:breaches|leaks)")
def breached(so: Any, text: str, m: dict) -> tuple[str, dict]:
    """Whether a company lost its customers' data, or the newest cases.

    Say, for example: "was Adobe breached".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): ``c`` is the company.

    Returns:
        tuple[str, dict]: What was lost and when.
    """
    rows = hub.get("hibp", "https://haveibeenpwned.com/api/v3/breaches", ttl=43200, timeout=20) or []
    want = re.sub(r"[^a-z0-9]", "", (m.get("c") or "").lower())
    show = lambda b: f"{b['Title']}, {b['BreachDate']}: {b['PwnCount']:,} accounts, with {listed([x.lower() for x in b['DataClasses'][:5]])}"          # noqa: E731
    if not want:
        new = sorted(rows, key=lambda b: b["AddedDate"], reverse=True)[:6]
        return "Added last to Have I Been Pwned:\n" + "\n".join(f"- {show(b)}" for b in new) + "\nWhether you are in one, look at https://haveibeenpwned.com by hand.", {"breaches": [b["Name"] for b in new]}
    hits = [b for b in rows if want in re.sub(r"[^a-z0-9]", "", (b["Title"] + " " + b["Domain"]).lower())]
    hits = sorted(hits, key=lambda b: b["BreachDate"], reverse=True)[:4]
    if not hits:
        return f"No known leak at {m['c']}. Not every leak becomes public.", {"breaches": []}
    return "Yes:\n" + "\n".join(f"- {show(b)}" for b in hits) + ("\nIf you had an account there, change that password everywhere you used it." if any("Passwords" in b["DataClasses"] for b in hits) else "\nPasswords weren't part of it."), {"breaches": [b["Name"] for b in hits]}


@SKILLS.add("soteria_cve", r"(?:what is |what's |look up |explain |tell me about |how bad is |check )?(?P<c>cve-\d{4}-\d{4,7})")
def cve(so: Any, text: str, m: dict) -> tuple[str, dict]:
    """What a security hole is, how bad, and how likely somebody uses it.

    Say, for example: "what is CVE-2024-3094".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): ``c`` is its number.

    Returns:
        tuple[str, dict]: The hole.

    Raises:
        ValueError: When there is no such number.
    """
    c = (m.get("c") or (re.search(r"cve-\d{4}-\d{4,7}", text, re.I) or [""])[0]).upper()
    if not c:
        raise ValueError("Which one? For example \"what is CVE-2024-3094\"")
    d = hub.get("cve", f"https://cveawg.mitre.org/api/cve/{c}", ttl=86400)
    if not d or "cna" not in (d.get("containers") or {}):
        raise ValueError(f"There is no {c}")
    a = d["containers"]["cna"]
    words = next((x["value"] for x in a.get("descriptions") or [] if x["lang"].startswith("en")), "")
    scores = [v for box in [a, *(d["containers"].get("adp") or [])] for x in box.get("metrics") or [] for k, v in x.items() if k.startswith("cvssV") and isinstance(v, dict)]
    score = max(scores, key=lambda v: v.get("baseScore") or 0, default={})
    try:
        e = float(((hub.get("cve", "https://api.first.org/data/v1/epss", {"cve": c}, ttl=86400) or {}).get("data") or [{}])[0].get("epss") or 0)
    except ValueError:
        e = 0.0
    names = list(dict.fromkeys(x.get("product") or x.get("packageName") or "" for x in a.get("affected") or []))
    return f"{c}" + (f", {a['title']}" if a.get("title") else "") + "." + (f" {score['baseSeverity'].capitalize()}, {score['baseScore']:g} of 10." if score.get("baseSeverity") else "") + (f" {100 * e:.0f}% likely to be used in an attack within 30 days." if e >= 0.005 else "") + f" {' '.join(words.split())[:500]}" + (f" In: {listed([n for n in names if n and n != 'n/a'][:4])}." if any(n and n != "n/a" for n in names) else "") + " If you have it, update it.", {"cve": c, "score": score.get("baseScore"), "likely": e}


@SKILLS.add("soteria_exploited", r"(?:which|what) (?:security )?(?:holes|vulnerabilities|flaws) are (?:being )?(?:exploited|used|attacked)(?: (?:right now|now|this week|at the moment))?", r"(?:show |list )?(?:the )?(?:actively |known )?exploited (?:vulnerabilities|holes)(?: (?:this week|right now))?")
def exploited(so: Any, text: str, m: dict) -> tuple[str, dict]:
    """Holes that criminals use right now, those in programs most people have first.

    Say, for example: "which security holes are being exploited".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The list.
    """
    d = hub.get("cisakev", "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json", ttl=43200, timeout=25) or {}
    since = (datetime.now(timezone.utc) - timedelta(days=30)).date().isoformat()
    rows = [v for v in d.get("vulnerabilities") or [] if v["dateAdded"] >= since]
    home = re.compile(r"microsoft|google|apple|mozilla|adobe|android|chrome|windows|winrar|7-zip|whatsapp|tp-link|d-link|netgear|asus|qualcomm|samsung|zoom|vlc", re.I)
    rows.sort(key=lambda v: (not home.search(v["vendorProject"] + v["product"]), -int(v["dateAdded"].replace("-", ""))))
    yours = [v for v in rows if home.search(v["vendorProject"] + v["product"])]
    if not rows:
        return "None was added in the last 30 days.", {"count": 0}
    return f"{plural(len(rows), 'hole')} in the last 30 days, {len(yours)} of them in things people have at home:\n" + "\n".join(f"- {v['vendorProject']} {v['product']}: {v['vulnerabilityName']} ({v['cveID']}, {v['dateAdded']})" for v in rows[:8]) + "\nWindows Update and your browser's own update close most of these.", {"count": len(rows), "home": [v["cveID"] for v in yours]}


@SKILLS.add("soteria_device_maker", r"who (?:makes|made) (?:the device )?(?P<a>(?:[0-9a-f]{2}[:-]){2,5}[0-9a-f]{2})", r"(?:which|what) (?:company|maker|device) (?:is|has) (?:the )?(?:mac )?(?:address )?(?P<a2>(?:[0-9a-f]{2}[:-]){2,5}[0-9a-f]{2})")
def device_maker(so: Any, text: str, m: dict) -> tuple[str, dict]:
    """Who made a device in your network. Only the maker's half of the address is sent.

    Say, for example: "who makes 44:38:39:ff:ef:57".

    Args:
        so (Any): Soteria.
        text (str): The request.
        m (dict): ``a`` is the device's address.

    Returns:
        tuple[str, dict]: Who made a device in your network.

    Raises:
        ValueError: When there is no address.
    """
    raw = re.sub(r"[^0-9a-f]", "", (m.get("a") or m.get("a2") or "").lower())
    if len(raw) < 6:
        raise ValueError("Which device? For example \"who makes 44:38:39:ff:ef:57\"")
    if int(raw[1], 16) & 2:
        return "That address is made up by the device itself. Phones do that to stay private, so nobody can say who made it. A phone in your house is likely.", {"random": True}
    maker = hub.get("macvendors", "https://api.macvendors.com/" + ":".join(raw[i:i + 2] for i in (0, 2, 4)), ttl=86400 * 30, kind="text")
    return (f"{maker.strip()}." if maker else "Nobody is registered for it."), {"maker": (maker or "").strip()}
