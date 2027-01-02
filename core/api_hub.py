"""
core/api_hub.py

One way to ask a free service on the internet. Which services there are, what their keys are called and what they may be asked
is in ``core/api_catalogue.py``; this file adds the key, keeps to the free limit, remembers answers for a while and turns
faults into sentences.

    from core import api_hub
    doc = api_hub.get("tmdb", "https://api.themoviedb.org/3/trending/all/week", {"language": "en-IN"}, ttl=3600)

* A key comes from ``.env`` (or the vault) and goes only to the hosts listed for its service. It is never in a log, an error or a reply.
* A service without its key raises ``ValueError`` with what to do, so an ability can say it or try the next service.
* The free amount per day and per minute is counted here, so a chatty afternoon can't use it up without a word.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict, deque
from datetime import date
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import unquote, urlsplit

import requests

from core.api_catalogue import BY_ID, SERVICES, Service, owners

logger = logging.getLogger(__name__)
AGENT = "Hestia/1.0 (personal assistant; private use)"
_TIMEOUT, _LARGEST, _KEEP = 12.0, 8_000_000, 400

_lock = threading.RLock()
_cache: "OrderedDict[str, tuple[float, Any]]" = OrderedDict()
_minute: dict[str, deque] = {}
_off: set[str] = set()
_vault: Any = None
_file = Path("data/apis/usage.json")
_used: Optional[dict] = None
#: Sends a request; replaced in tests.
sender: Callable[..., Any] = requests.request


def configure(config: Optional[dict] = None, vault: Any = None, usage_file: Optional[str] = None) -> None:
    """Take the ``apis:`` section of the config and the vault.

    Args:
        config (Optional[dict]): ``off`` lists services never to be asked. Optional.
        vault (Any): Hestia's vault, asked for keys that aren't in ``.env``. Optional.
        usage_file (Optional[str]): Where the counts are kept. Optional.
    """
    global _vault, _file, _used
    with _lock:
        _off.clear()
        _off.update(str(x).strip().lower() for x in (config or {}).get("off") or [])
        _vault = vault
        if usage_file:
            _file, _used = Path(usage_file), None


def key(name: str) -> str:
    """A key, from ``.env`` or the vault.

    Args:
        name (str): Its name in ``.env``.

    Returns:
        str: The key, or "".
    """
    value = os.environ.get(name, "").strip().strip("\"'")
    if not value and _vault is not None:
        try:
            value = str(_vault.get(name) or "").strip()
        except Exception:
            logger.warning("The vault couldn't be asked for %s.", name, exc_info=True)
    return "" if re.fullmatch(r"(?i)(?:your[_ -].*|<.*>|x{4,}|changeme|placeholder)", value) else value


def service(name: str) -> Service:
    """A service by its short name.

    Args:
        name (str): Such as ``tmdb``.

    Returns:
        Service: The entry of the catalogue.
    """
    return BY_ID[name]


def ready(name: str) -> bool:
    """Whether a service can be asked now: switched on, and its key is there.

    Args:
        name (str): The service.

    Returns:
        bool: True if so.
    """
    s = BY_ID[name]
    return name not in _off and (s.auth != "key" or all(key(e) for e in s.env))


def need(name: str) -> Service:
    """The service, or a sentence saying what is missing.

    Args:
        name (str): The service.

    Returns:
        Service: The entry of the catalogue.

    Raises:
        ValueError: When it is switched off or has no key.
    """
    s = BY_ID[name]
    if name in _off:
        raise ValueError(f"{s.name} is switched off (apis.off in the config)")
    if not ready(name):
        raise ValueError(f"That needs a free key from {s.name}. Say \"how do I get a key for {s.name}\" for the steps")
    return s


def _counts() -> dict:
    """Today's number of requests per service.

    Returns:
        dict: Service to count.
    """
    global _used
    today = date.today().isoformat()
    if _used is None:
        try:
            _used = json.loads(_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _used = {}
    if _used.get("day") != today:
        _used = {"day": today, "n": {}}
    return _used["n"]


def used(name: str) -> int:
    """How often a service was asked today.

    Args:
        name (str): The service.

    Returns:
        int: The number of requests.
    """
    with _lock:
        return int(_counts().get(name, 0))


def _count(s: Service) -> None:
    """Count one request, or refuse it when the free amount is used up.

    Args:
        s (Service): The service.

    Raises:
        ValueError: When today's or this minute's free requests are used up.
    """
    with _lock:
        n = _counts()
        if s.per_day and n.get(s.id, 0) >= s.per_day:
            raise ValueError(f"Today's {s.per_day} free requests to {s.name} are used up. They come back tomorrow")
        if s.per_minute:
            recent = _minute.setdefault(s.id, deque())
            now = time.monotonic()
            while recent and now - recent[0] > 60:
                recent.popleft()
            if len(recent) >= s.per_minute:
                raise ValueError(f"{s.name} allows {s.per_minute} requests a minute for free. Try again in a moment")
            recent.append(now)
        n[s.id] = int(n.get(s.id, 0)) + 1
        try:
            _file.parent.mkdir(parents=True, exist_ok=True)
            part = _file.with_suffix(".part")
            part.write_text(json.dumps(_used), encoding="utf-8")
            os.replace(part, _file)
        except OSError:
            logger.debug("The count of requests couldn't be saved.", exc_info=True)


def spend(name: str) -> None:
    """Count a request that other code sends itself, such as the older web search.

    Args:
        name (str): The service.

    Raises:
        ValueError: When it is switched off, has no key or its free amount is used up.
    """
    _count(need(name))


def _with_key(s: Service, params: dict, headers: dict) -> None:
    """Put the key where the service wants it.

    Args:
        s (Service): The service.
        params (dict): Query values, changed in place.
        headers (dict): Headers, changed in place.
    """
    if not s.send or not s.env:
        return
    value = key(s.env[0]) or s.default_key
    if not value:
        return
    where, name, *shape = s.send
    (params if where == "query" else headers)[name] = shape[0].format(value) if shape else value


def allowed(s: Service, url: str) -> bool:
    """Whether an address belongs to a service.

    Args:
        s (Service): The service.
        url (str): The address.

    Returns:
        bool: True for https and one of its hosts.
    """
    u = urlsplit(url)
    host = (u.hostname or "").lower()
    return u.scheme == "https" and any(host == h or (h.startswith(".") and host.endswith(h)) for h in s.hosts)


def get(name: str, url: str, params: Optional[dict] = None, *, ttl: float = 600, kind: str = "json", headers: Optional[dict] = None, body: Any = None, form: Optional[dict] = None, method: str = "", missing: Any = None, timeout: float = _TIMEOUT, files: Optional[dict] = None, largest: int = _LARGEST, bare: bool = False) -> Any:
    """Ask a service.

    Args:
        name (str): The service.
        url (str): An address on one of its hosts, without the key.
        params (Optional[dict]): Query values; those that are None are left out. Optional.
        ttl (float): Seconds an answer may be used again; 0 asks every time. Defaults to ``600``.
        kind (str): ``json``, ``text`` or ``bytes``. Defaults to ``'json'``.
        headers (Optional[dict]): More headers. Optional.
        body (Any): Sent as JSON, which makes it a POST. Optional.
        form (Optional[dict]): Sent as a form, which makes it a POST. Optional.
        method (str): Another method than GET or POST. Defaults to ``''``.
        missing (Any): What to return when the service doesn't know it (404 or an empty answer). Optional.
        timeout (float): Seconds. Defaults to 12.
        files (Optional[dict]): Files to hand in, which makes it a POST. Optional.
        largest (int): The most bytes of an answer. Defaults to 8 million.
        bare (bool): Leave the key out, for files on a host that doesn't need it. Defaults to ``False``.

    Returns:
        Any: The answer.

    Raises:
        ValueError: With a sentence, for everything that can go wrong.
    """
    s = need(name)
    if not allowed(s, url):
        raise ValueError(f"{urlsplit(url).hostname} isn't an address of {s.name}")
    params = {k: v for k, v in (params or {}).items() if v is not None}
    from core import cloud_gate
    cloud_gate.guard(name, body, form, params, unquote(urlsplit(url).path))
    mark = json.dumps([name, url, params, body, form, kind], sort_keys=True, default=str)
    with _lock:
        hit = _cache.get(mark)
        if hit and ttl and time.monotonic() < hit[0]:
            _cache.move_to_end(mark)
            return hit[1]
    _count(s)
    send = {"User-Agent": AGENT, "Accept": "application/json" if kind == "json" else "*/*", **(headers or {})}
    if not bare:
        _with_key(s, params, send)
    verb = method or ("POST" if body is not None or form is not None or files is not None else "GET")
    try:
        # A key must not travel to another host with a redirect, so a service with a key isn't followed anywhere.
        r = sender(verb, url, params=params, headers=send, json=body, data=form, timeout=timeout, **({"files": files} if files is not None else {}), allow_redirects=not (s.send and s.env and key(s.env[0])))
    except requests.Timeout as exc:
        logger.info("%s took longer than %g s.", s.name, timeout)
        raise ValueError(f"{s.name} takes too long to answer") from _plain(exc)
    except requests.RequestException as exc:
        logger.info("%s can't be reached (%s).", s.name, type(exc).__name__)
        raise ValueError(f"I can't reach {s.name}") from _plain(exc)
    code = int(r.status_code)
    if code == 404 or code == 204:
        return missing
    if code >= 300:
        logger.info("%s answered with %d.", s.name, code)
        raise ValueError(_refusal(s, code))
    if len(r.content) > largest:
        raise ValueError(f"The answer of {s.name} is too large")
    if kind == "bytes":
        return r.content                                        # never kept in memory for later
    if kind == "text":
        out: Any = r.text
    else:
        try:
            out = r.json()
        except ValueError as exc:
            raise ValueError(f"{s.name} answered with something I can't read") from _plain(exc)
    if ttl:
        with _lock:
            _cache[mark] = (time.monotonic() + ttl, out)
            while len(_cache) > _KEEP:
                _cache.popitem(last=False)
    return out


def _plain(exc: BaseException) -> Exception:
    """An exception without its text, because that can hold the address with the key in it.

    Args:
        exc (BaseException): What was raised.

    Returns:
        Exception: Only its kind.
    """
    return RuntimeError(type(exc).__name__)


def _refusal(s: Service, code: int) -> str:
    """What a status code means for you.

    Args:
        s (Service): The service.
        code (int): The status of the answer, such as 429.

    Returns:
        str: A sentence without its full stop.
    """
    if code in (401, 403):
        return f"{s.name} didn't accept the key in {' and '.join(s.env)}. Check it with \"test my api keys\"" if s.env and key(s.env[0]) else f"{s.name} refused the request"
    if code == 402:
        return f"{s.name} wants a paid plan for that"
    if code == 429:
        return f"{s.name}'s free limit is reached for now"
    if 300 <= code < 400:
        return f"{s.name} has moved to another address"
    return f"{s.name} has a problem right now (error {code})" if code >= 500 else f"{s.name} couldn't use that request (error {code})"


def first(*tries: tuple[str, Callable[[], Any]]) -> tuple[str, Any]:
    """The first service that gives an answer.

    Args:
        *tries (tuple[str, Callable[[], Any]]): Services with a function each, the best first. An empty answer counts as none.

    Returns:
        tuple[str, Any]: The name of the service and its answer.

    Raises:
        ValueError: When none can answer, with the most useful reason.
    """
    why, lacking = [], []
    for name, ask in tries:
        if not ready(name):
            lacking.append(BY_ID[name].name)
            continue
        try:
            out = ask()
        except ValueError as exc:
            why.append(str(exc).rstrip("."))
            continue
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            logger.warning("%s answered in a form I don't know (%s).", BY_ID[name].name, type(exc).__name__)
            why.append(f"{BY_ID[name].name} answered in a form I don't know")
            continue
        if out:
            return BY_ID[name].name, out
        why.append(f"{BY_ID[name].name} found nothing")
    if why:
        raise ValueError("; ".join(why))
    raise ValueError(f"That needs a free key from {' or '.join(lacking)}. Say \"how do I get a key for {lacking[0]}\" for the steps")


def locate(place: str) -> tuple[str, float, float]:
    """Where a town is, from Open-Meteo.

    Args:
        place (str): Its name.

    Returns:
        tuple[str, float, float]: Its name with the country, latitude and longitude.

    Raises:
        ValueError: When there is no such place.
    """
    got = (get("openmeteo", "https://geocoding-api.open-meteo.com/v1/search", {"name": place.strip(), "count": 1, "language": "en"}, ttl=86400 * 30) or {}).get("results")
    if not got:
        raise ValueError(f"I don't know a place called {place.strip()}")
    return ", ".join(dict.fromkeys(x for x in (got[0]["name"], got[0].get("country")) if x)), float(got[0]["latitude"]), float(got[0]["longitude"])


def test(name: str) -> tuple[bool, str]:
    """Ask a service one small thing to see that it works.

    Args:
        name (str): The service.

    Returns:
        tuple[bool, str]: Whether it works, and a few words.
    """
    s = BY_ID[name]
    if not s.probe:
        return ready(name), "the key is there; it is only used, not tested here" if ready(name) else "no key"
    try:
        need(name)
        url, params = s.probe[0], dict(s.probe[1]) if len(s.probe) > 1 else {}
        for e in s.env:
            url = url.replace("{" + e + "}", key(e))
        got = get(name, url, params, ttl=0, kind="text", body=s.probe[2] if len(s.probe) > 2 else None)
    except ValueError as exc:
        return False, str(exc)
    if got is None:
        return False, "it doesn't know its own test address any more"
    # Some services answer 200 and put the refusal in the text.
    if s.env and re.search(r"(?i)invalid (?:api[ _]?key|token|key)|\"?status\"?\s*:\s*\"?(?:error|failure)|api[ _]key (?:is )?(?:invalid|missing)|not authori[sz]ed", got[:600]):
        return False, "it didn't accept the key"
    return True, "works"


def overview() -> list[dict]:
    """Every service with its state, without any key.

    Returns:
        list[dict]: ``id``, ``name``, ``group``, ``does``, ``state`` (``works without a key``, ``connected``, ``no key``, ``not set up``, ``off``), ``used``, ``per_day``.
    """
    out = []
    for s in SERVICES:
        if not s.env and s.id in ("google", "searxng") and s.id not in _off:
            state = "connected" if s.id == "google" and Path("config/google_credentials.json").exists() else "not set up"
            out.append({"id": s.id, "name": s.name, "group": s.group, "does": s.does, "module": owners(s)[0], "say": s.say, "state": state, "used": 0, "per_day": 0, "env": [], "site": s.site})
            continue
        state = "off" if s.id in _off else "works without a key" if s.auth == "local" and not s.env else "works without a key" if s.auth in ("none", "optional") and not any(key(e) for e in s.env) else "connected" if all(key(e) for e in s.env) else "no key"
        out.append({"id": s.id, "name": s.name, "group": s.group, "does": s.does, "module": owners(s)[0], "say": s.say, "state": state, "used": used(s.id), "per_day": s.per_day, "env": list(s.env), "site": s.site})
    return out


def find(text: str) -> Optional[Service]:
    """The service a person means.

    Args:
        text (str): A name as spoken, such as "the movie database" or "NASA".

    Returns:
        Optional[Service]: The service, or None.
    """
    squash = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())       # noqa: E731
    want = squash(re.sub(r"\b(?:the|api|key|keys|service|free|account)\b", " ", text.lower()))
    if not want:
        return None
    names = [(s, [squash(s.id), squash(s.name), *map(squash, s.also)]) for s in SERVICES]
    for test_ in (lambda n: n == want, lambda n: len(want) >= 4 and n.startswith(want), lambda n: len(want) >= 4 and (want in n or (len(n) >= 4 and n in want))):
        for s, ns in names:
            if any(test_(n) for n in ns):
                return s
    return None
