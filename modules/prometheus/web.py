"""
modules/prometheus/web.py

One careful way to fetch an address that came from you or from a page: only public addresses, every redirect checked again,
a limit on size and time. With it, small readers for HTML.
"""
from __future__ import annotations

import ipaddress
import re
import socket
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from urllib.parse import urljoin, urlsplit

import requests

from modules.prometheus.monitor import validate_monitor_url

AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0 Safari/537.36 Hestia"
LARGEST = 6_000_000
#: Sends the requests; tests put a stand-in here.
sender: Callable[..., Any] = requests.request
#: Looks up the addresses of a name; tests put a stand-in here.
resolver: Callable[..., Any] = socket.getaddrinfo

URL = re.compile(r"https?://[^\s<>\"')\]]+|(?<![@\w.])(?:[a-z0-9-]+\.)+(?:com|org|net|in|io|co|dev|ai|edu|gov|app|me|info|uk|de|fr|eu|us|shop|store|online|site|tech|xyz|ly|gl|be|to|tv|news|blog|club|cloud|ac|jp|au|ca|nl|ch|page|link|live|biz)\b(?:/[^\s<>\"')\]]*)?", re.I)


@dataclass
class Got:
    """What came back."""

    url: str
    status: int
    headers: dict
    body: bytes
    ms: int = 0
    hops: list = field(default_factory=list)

    @property
    def text(self) -> str:
        """The body as text.

        Returns:
            str: Decoded with the stated character set, or UTF-8.
        """
        m = re.search(r"charset=[\"']?([\w-]+)", self.headers.get("content-type", "") or self.body[:2000].decode("ascii", "ignore"), re.I)
        try:
            return self.body.decode(m[1] if m else "utf-8", errors="replace")
        except LookupError:
            return self.body.decode("utf-8", errors="replace")

    @property
    def is_html(self) -> bool:
        """Whether it is a web page.

        Returns:
            bool: True if so.
        """
        return "html" in self.headers.get("content-type", "") or b"<html" in self.body[:2000].lower()


def address(text: str, what: str = "page") -> str:
    """The web address in a sentence.

    Args:
        text (str): The sentence.
        what (str): What is asked for when there is none. Defaults to ``'page'``.

    Returns:
        str: It, with ``https://``.

    Raises:
        ValueError: When there is none or it isn't public.
    """
    m = URL.search(text or "")
    if not m:
        raise ValueError(f"Which {what}? Give me its address")
    return public(m[0].rstrip(".,;:!?"))


def public(url: str) -> str:
    """The address if it is one on the public internet.

    Args:
        url (str): The address.

    Returns:
        str: It, cleaned.

    Raises:
        ValueError: When it is local, private or no address.
    """
    clean, why = validate_monitor_url(url)
    if not clean:
        raise ValueError(f"I can't open that address: {(why or '').replace('watched', 'opened this way')}")
    host = urlsplit(clean).hostname or ""
    try:
        found = {r[4][0] for r in resolver(host, None)}
    except (OSError, UnicodeError):
        return clean                                          # a proxy may still know the name; the request itself will tell
    for ip in found:
        if not ipaddress.ip_address(ip.split("%")[0]).is_global:
            raise ValueError("I can't open that address: it leads into a private network")
    return clean


def load(url: str, *, method: str = "GET", largest: int = LARGEST, timeout: float = 15, missing: bool = False, headers: Optional[dict] = None) -> Got:
    """Fetch an address and follow its redirects, checking each.

    Args:
        url (str): The address.
        method (str): GET or HEAD. Defaults to ``'GET'``.
        largest (int): Most bytes to take.
        timeout (float): Seconds for each step. Defaults to 15.
        missing (bool): Whether an error status is an answer too. Defaults to ``False``.
        headers (Optional[dict]): More headers. Optional.

    Returns:
        Got: What came.

    Raises:
        ValueError: With a sentence, when it can't be had.
    """
    at, hops, t0 = public(url), [], time.perf_counter()
    for _ in range(8):
        try:
            r = sender(method, at, timeout=timeout, stream=True, allow_redirects=False, headers={"User-Agent": AGENT, "Accept-Language": "en-IN,en;q=0.9", **(headers or {})})
        except requests.Timeout as exc:
            raise ValueError(f"{urlsplit(at).hostname} takes too long to answer") from exc
        except requests.RequestException as exc:
            raise ValueError(f"I can't reach {urlsplit(at).hostname}") from exc
        try:
            head = {str(k).lower(): str(v) for k, v in r.headers.items()}
            if r.status_code in (301, 302, 303, 307, 308) and head.get("location"):
                hops.append(at)
                at = public(urljoin(at, head["location"]))
                continue
            if r.status_code >= 400 and not missing:
                raise ValueError(f"{urlsplit(at).hostname} answered with an error ({r.status_code})" + (". The site doesn't let programs in" if r.status_code in (401, 403, 429) else ""))
            body = b""
            if method != "HEAD":
                for part in r.iter_content(65536):
                    body += part
                    if len(body) > largest:
                        break
                    if time.perf_counter() - t0 > timeout * 4:
                        raise ValueError(f"{urlsplit(at).hostname} sends too slowly")
            return Got(at, r.status_code, head, body[:largest], round((time.perf_counter() - t0) * 1000), hops)
        finally:
            r.close()
    raise ValueError("That address sends me round in circles")


def tree(got: Got) -> Any:
    """The page as a tree.

    Args:
        got (Got): A fetched page.

    Returns:
        Any: An lxml document with absolute links.

    Raises:
        ValueError: When it isn't a page.
    """
    from lxml import etree, html
    if not got.is_html:
        raise ValueError("That address isn't a web page")
    try:
        doc = html.fromstring(got.body, parser=html.HTMLParser(encoding=re.sub(r"[^\w-]", "", _charset(got)) or "utf-8"))
        doc.make_links_absolute(got.url, resolve_base_href=True)
    except (etree.ParserError, ValueError, LookupError) as exc:
        raise ValueError("That page is empty or broken") from exc
    return doc


def _charset(got: Got) -> str:
    """The character set of a page.

    Args:
        got (Got): The page.

    Returns:
        str: Such as ``utf-8``.
    """
    m = re.search(rb"charset=[\"']?([\w-]+)", got.headers.get("content-type", "").encode() + b" " + got.body[:3000], re.I)
    return m[1].decode() if m else "utf-8"


def host(url: str) -> str:
    """The name of a site without ``www.``.

    Args:
        url (str): The address.

    Returns:
        str: Such as ``example.com``.
    """
    return re.sub(r"^www\.", "", (urlsplit(url if "://" in url else "https://" + url).hostname or "").lower())


_TWO = re.compile(r"\.(?:co|com|org|net|gov|ac|edu|nic|res|gen|firm|ind)\.[a-z]{2}$")


def owner(name: str) -> str:
    """The part of a host name that somebody registered.

    Args:
        name (str): Such as ``shop.example.co.in``.

    Returns:
        str: Such as ``example.co.in``.
    """
    return ".".join(name.lower().strip(".").split(".")[-3 if _TWO.search(name.lower()) else -2:])


def words(el: Any, most: int = 0) -> str:
    """The text of an element on one line.

    Args:
        el (Any): The element.
        most (int): Most characters; 0 for all. Defaults to 0.

    Returns:
        str: The text.
    """
    t = " ".join("".join(el.itertext()).split())
    return t if not most or len(t) <= most else t[:most].rsplit(" ", 1)[0] + " …"
