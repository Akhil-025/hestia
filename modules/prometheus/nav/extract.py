"""
Readable content from web pages (lxml only): the main text without menus, ads and footers, plus title, description,
author, publish date, canonical URL, language, structured product/article data (JSON-LD, Open Graph, microdata
prices), spec tables, and links.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from urllib.parse import urljoin

from lxml import etree, html as lhtml

_DROP = ("script", "style", "noscript", "svg", "iframe", "template", "canvas", "button", "select", "option", "form",
         "input", "textarea", "picture", "video", "audio", "object", "embed")
_BOILER = ("nav", "footer", "header", "aside")
_BOILER_RX = re.compile(r"(?:^|[\s_-])(?:nav|navbar|menu|footer|header|sidebar|side-bar|breadcrumb|cookie|consent|banner|"
                        r"advert|ads?|promo|related|recommend|share|social|subscribe|newsletter|popup|modal|comment|"
                        r"widget|toolbar|masthead|skip)(?:$|[\s_-])", re.I)
_BLOCK = {"p", "div", "section", "article", "main", "li", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre",
          "td", "th", "tr", "dd", "dt", "figcaption", "table", "ul", "ol", "br"}


@dataclass
class Page:
    """Page record."""
    url: str
    title: str = ""
    text: str = ""
    description: str = ""
    author: str = ""
    published: str = ""
    site: str = ""
    lang: str = ""
    canonical: str = ""
    product: dict = field(default_factory=dict)
    specs: dict = field(default_factory=dict)
    links: list = field(default_factory=list)
    kind: str = "html"

    @property
    def domain(self) -> str:
        """The site of the page.

        Returns:
            str: The site of the page.
        """
        m = re.match(r"https?://(?:www\.)?([^/:]+)", self.url or "")
        return m.group(1) if m else ""


def _meta(doc, *names) -> str:
    """Read a page's own description of itself, by one of several names.

    Args:
        doc: The document to work on.
        *names: The names to try, in this order.

    Returns:
        str: A page's own description of itself.
    """
    for n in names:
        for attr in ("property", "name", "itemprop"):
            v = doc.xpath(f"//meta[@{attr}=$n]/@content", n=n)
            if v and v[0].strip():
                return v[0].strip()
    return ""


def _clean_ws(t: str) -> str:
    """Remove needless spaces and empty lines.

    Args:
        t (str): The text.

    Returns:
        str: The cleaned ws.
    """
    t = re.sub(r"[ \t\r\f\v\u00a0]+", " ", t)
    t = re.sub(r"\n\s*\n\s*\n+", "\n\n", t)
    return t.strip()


def _text_of(el) -> str:
    """Take the readable text out of a part of a page.

    Args:
        el: The element of the page.

    Returns:
        str: The readable text out of a part of a page.
    """
    parts = []

    def walk(node):
        """Go through the elements and collect their text.

        Args:
            node: Graph or syntax-tree node.
        """
        if not isinstance(node.tag, str):
            return
        tag = node.tag.lower()
        if tag in _BLOCK:
            parts.append("\n")
        if tag in ("h1", "h2", "h3", "h4"):
            parts.append("\n")
        if node.text:
            parts.append(node.text)
        for ch in node:
            walk(ch)
            if ch.tail:
                parts.append(ch.tail)
        if tag in _BLOCK:
            parts.append("\n")
    walk(el)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in "".join(parts).split("\n")]
    out, blank = [], False
    for ln in lines:
        if ln:
            out.append(ln)
            blank = False
        elif not blank:
            out.append("")
            blank = True
    return _clean_ws("\n".join(out))


def _link_density(el) -> float:
    """The share of links in the text of a part; menus are mostly links.

    Args:
        el: The element of the page.

    Returns:
        float: The share of links in the text of a part; menus are mostly links.
    """
    total = len(el.text_content() or "")
    if not total:
        return 1.0
    links = sum(len(a.text_content() or "") for a in el.iter("a"))
    return links / total


def _json_ld(doc) -> list[dict]:
    """Read the data that a page holds for search engines.

    Args:
        doc: The document to work on.

    Returns:
        list[dict]: The data that a page holds for search engines.
    """
    out = []
    for s in doc.xpath("//script[@type='application/ld+json']/text()"):
        try:
            data = json.loads(s.strip())
        except (ValueError, TypeError):
            continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            d = stack.pop()
            if isinstance(d, dict):
                if "@graph" in d and isinstance(d["@graph"], list):
                    stack.extend(d["@graph"])
                out.append(d)
            elif isinstance(d, list):
                stack.extend(d)
    return out


def _types(d: dict) -> set:
    """The kinds that such data name.

    Args:
        d (dict): The data of the page.

    Returns:
        set: The kinds that such data name.
    """
    t = d.get("@type")
    return {x.lower() for x in (t if isinstance(t, list) else [t]) if isinstance(x, str)}


def _product(doc, ld: list[dict]) -> dict:
    """Read name, price and rating of a product.

    Args:
        doc: The document to work on.
        ld (list[dict]): The data that the page holds for search engines.

    Returns:
        dict: A dictionary with the details.
    """
    prod: dict = {}
    for d in ld:
        if "product" in _types(d):
            prod["name"] = d.get("name") or ""
            b = d.get("brand")
            prod["brand"] = b.get("name") if isinstance(b, dict) else (b or "")
            offers = d.get("offers")
            if isinstance(offers, list) and offers:
                offers = offers[0]
            if isinstance(offers, dict):
                if "aggregateoffer" in _types(offers):
                    prod["price"] = offers.get("lowPrice") or offers.get("price")
                else:
                    prod["price"] = offers.get("price")
                prod["currency"] = offers.get("priceCurrency") or ""
                av = str(offers.get("availability") or "")
                if av:
                    prod["availability"] = av.rsplit("/", 1)[-1]
            r = d.get("aggregateRating")
            if isinstance(r, dict):
                prod["rating"] = r.get("ratingValue")
                prod["reviews"] = r.get("reviewCount") or r.get("ratingCount")
            if d.get("sku"):
                prod["sku"] = d.get("sku")
            break
    if "price" not in prod or prod.get("price") in (None, ""):
        amt = _meta(doc, "product:price:amount", "og:price:amount", "price")
        if amt:
            prod["price"] = amt
            prod["currency"] = _meta(doc, "product:price:currency", "og:price:currency", "priceCurrency")
        else:
            ip = doc.xpath("//*[@itemprop='price']")
            if ip:
                prod["price"] = ip[0].get("content") or (ip[0].text_content() or "").strip()
    if prod.get("price") not in (None, ""):
        try:
            prod["price"] = float(re.sub(r"[^\d.]", "", str(prod["price"]).replace(",", "")) or "nan")
        except ValueError:
            pass
    return {k: v for k, v in prod.items() if v not in (None, "")}


def _specs(doc) -> dict:
    """Read the tables with a product's data.

    Args:
        doc: The document to work on.

    Returns:
        dict: The tables with a product's data.
    """
    specs: dict = {}
    for tr in doc.xpath("//table//tr"):
        cells = [re.sub(r"\s+", " ", c.text_content()).strip() for c in tr.xpath("./th|./td")]
        if len(cells) == 2 and 0 < len(cells[0]) <= 40 and 0 < len(cells[1]) <= 120:
            specs.setdefault(cells[0].rstrip(":"), cells[1])
    for dl in doc.xpath("//dl"):
        dts, dds = dl.xpath("./dt"), dl.xpath("./dd")
        for dt, dd in zip(dts, dds):
            k = re.sub(r"\s+", " ", dt.text_content()).strip().rstrip(":")
            v = re.sub(r"\s+", " ", dd.text_content()).strip()
            if 0 < len(k) <= 40 and 0 < len(v) <= 120:
                specs.setdefault(k, v)
    return dict(list(specs.items())[:60])


def parse_html(raw: str, url: str = "") -> Page:
    """Turn a page into title, text, date and product.

    Args:
        raw (str): The page as it was sent.
        url (str): URL to fetch or open. Defaults to ``''``.

    Returns:
        Page: The parsed html.
    """
    try:
        doc = lhtml.fromstring(raw)
    except (etree.ParserError, ValueError):
        return Page(url=url, text=_clean_ws(re.sub(r"<[^>]+>", " ", raw or "")))
    ld = _json_ld(doc)
    title = _meta(doc, "og:title", "twitter:title") or (doc.findtext(".//title") or "").strip()
    h1 = doc.xpath("//h1")
    if not title and h1:
        title = h1[0].text_content().strip()
    page = Page(url=url, title=re.sub(r"\s+", " ", title)[:300])
    page.description = _meta(doc, "description", "og:description", "twitter:description")[:500]
    page.author = _meta(doc, "author", "article:author", "parsely-author")
    page.published = _meta(doc, "article:published_time", "datePublished", "pubdate", "publish-date", "date",
                           "og:updated_time", "dc.date")
    if not page.published:
        t = doc.xpath("//time/@datetime")
        page.published = t[0] if t else ""
    for d in ld:
        if _types(d) & {"article", "newsarticle", "blogposting", "report", "scholarlyarticle"}:
            page.published = page.published or str(d.get("datePublished") or "")
            a = d.get("author")
            if not page.author:
                if isinstance(a, list) and a:
                    a = a[0]
                page.author = a.get("name", "") if isinstance(a, dict) else (a or "")
    page.site = _meta(doc, "og:site_name", "application-name")
    page.lang = (doc.get("lang") or "").split("-")[0]
    can = doc.xpath("//link[@rel='canonical']/@href")
    page.canonical = urljoin(url, can[0]) if can else ""
    page.product = _product(doc, ld)
    page.specs = _specs(doc)
    links = []
    for a in doc.xpath("//a[@href]")[:400]:
        href = a.get("href", "")
        if href.startswith(("javascript:", "mailto:", "#")):
            continue
        txt = re.sub(r"\s+", " ", a.text_content()).strip()
        if txt:
            links.append((txt[:80], urljoin(url, href)))
    page.links = links[:200]
    # main text
    for bad in doc.xpath("//" + " | //".join(_DROP)):
        bad.drop_tree()
    for el in list(doc.iter()):
        if not isinstance(el.tag, str):
            continue
        tag = el.tag.lower()
        attrs = " ".join(filter(None, (el.get("class"), el.get("id"), el.get("role"))))
        if tag in _BOILER or (attrs and _BOILER_RX.search(attrs) and tag not in ("body", "html", "main", "article")):
            if el.getparent() is not None:
                el.drop_tree()
    cands = doc.xpath("//article | //main | //*[@role='main'] | //*[@itemprop='articleBody']")
    best = None
    if cands:
        best = max(cands, key=lambda e: len(e.text_content() or ""))
        if len(best.text_content() or "") < 200:
            best = None
    if best is None:
        scored = []
        for el in doc.xpath("//div | //section | //td | //body"):
            txt = el.text_content() or ""
            n = len(txt)
            if n < 150:
                continue
            ps = len(el.xpath("./p | ./*/p"))
            score = n * (1 - _link_density(el)) + 200 * ps
            scored.append((score, el))
        if scored:
            scored.sort(key=lambda s: s[0], reverse=True)
            best = scored[0][1]
    body = best if best is not None else (doc.find("body") if doc.find("body") is not None else doc)
    page.text = _text_of(body)
    if h1 and title and len(page.text) < 50:
        page.text = _text_of(doc)
    return page


def parse_pdf(data: bytes, url: str = "") -> Page:
    """Turn a PDF into title and text.

    Args:
        data (bytes): Input data.
        url (str): URL to fetch or open. Defaults to ``''``.

    Returns:
        Page: The parsed pdf.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return Page(url=url, kind="pdf", text="")
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception:
        return Page(url=url, kind="pdf")
    meta = doc.metadata or {}
    text = "\n\n".join(page.get_text() for page in doc)[:400_000]
    return Page(url=url, title=(meta.get("title") or "").strip(), author=meta.get("author") or "",
                published=meta.get("creationDate") or "", text=_clean_ws(text), kind="pdf")
