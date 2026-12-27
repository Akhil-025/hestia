"""
modules/prometheus/recipe.py

The recipe on a web page. Nearly every recipe site describes its recipe in a hidden block (schema.org/Recipe) for search
engines; that is read here, not the text around it. Demeter asks for it through the Query Port.
"""
from __future__ import annotations

import html
import json
import logging
import re
from typing import Any, Iterator

from modules.prometheus import web

logger = logging.getLogger(__name__)


def _nodes(x: Any, depth: int = 0) -> Iterator[dict]:
    """Every object inside some data.

    Args:
        x (Any): The data.
        depth (int): How deep it is already. Defaults to ``0``.

    Yields:
        dict: The objects.
    """
    if depth > 12:
        return
    if isinstance(x, dict):
        yield x
        for v in x.values():
            yield from _nodes(v, depth + 1)
    elif isinstance(x, list):
        for v in x:
            yield from _nodes(v, depth + 1)


def _text(x: Any) -> str:
    """Plain text of a value.

    Args:
        x (Any): A string, maybe with markup, or a list of them.

    Returns:
        str: One line.
    """
    x = x[0] if isinstance(x, list) and x else x
    return " ".join(re.sub(r"<[^>]+>", " ", html.unescape(html.unescape(str(x or "")))).split())


def _steps(x: Any) -> list[str]:
    """The method as steps.

    Args:
        x (Any): Text, a list of texts, ``HowToStep`` or ``HowToSection``.

    Returns:
        list[str]: The method as steps.
    """
    if isinstance(x, str):
        t = re.sub(r"</?(?:p|li|br|ol|ul|div)[^>]*>", "\n", html.unescape(x))
        return [s for s in (_text(p) for p in t.split("\n")) if s]
    if isinstance(x, dict):
        return _steps(x["itemListElement"]) if x.get("itemListElement") else [s] if (s := _text(x.get("text") or x.get("name"))) else []
    return [s for y in x or [] for s in _steps(y)] if isinstance(x, list) else []


def minutes(t: Any) -> int:
    """An ISO 8601 duration in minutes.

    Args:
        t (Any): Such as ``PT1H20M``.

    Returns:
        int: Minutes; 0 when there is none.
    """
    m = re.fullmatch(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:[\d.]+S)?)?", str(t or "").strip(), re.I)
    return int(m[1] or 0) * 1440 + int(m[2] or 0) * 60 + int(m[3] or 0) if m else 0


def read(url: str) -> dict:
    """The recipe on a page.

    Args:
        url (str): Its address.

    Returns:
        dict: ``title``, ``items``, ``steps``, ``serves``, ``minutes`` and ``url``.

    Raises:
        ValueError: When the page has none.
    """
    got = web.load(web.address(url))
    for block in re.findall(r"<script[^>]*application/ld\+json[^>]*>(.*?)</script>", got.text, re.S | re.I):
        try:
            data = json.loads(block.strip().removeprefix("<!--").removesuffix("-->"), strict=False)
        except ValueError:
            logger.debug("A data block of %s can't be read.", web.host(got.url), exc_info=True)
            continue
        for n in _nodes(data):
            kind = n.get("@type")
            if "Recipe" not in (kind if isinstance(kind, list) else [kind]):
                continue
            items = [t for t in (_text(i) for i in n.get("recipeIngredient") or n.get("ingredients") or []) if t][:80]
            steps = _steps(n.get("recipeInstructions"))[:60]
            if items and steps:
                many = re.search(r"\d+", _text(n.get("recipeYield")))
                return {"title": _text(n.get("name"))[:120] or web.host(got.url), "items": items, "steps": [s[:1200] for s in steps], "serves": min(60, max(1, int(many[0]))) if many else 4,
                        "minutes": minutes(n.get("totalTime")) or minutes(n.get("prepTime")) + minutes(n.get("cookTime")), "url": got.url}
    raise ValueError(f"{web.host(got.url)} has no recipe there that I can read. Paste it instead: \"save this recipe:\" and then the text")
