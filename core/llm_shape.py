"""
core/llm_shape.py

Brings the JSON a language model wrote into the shape its prompt asked for.

A small local model often fills the right names with the wrong kind of value: a list where a sentence belongs, a number
where a list belongs. That used to end as "the module hit an error". The prompt itself shows the shape
(``{"corrected": "...", "changes": [{"type": "..."}]}``), so it is read from there.
"""
from __future__ import annotations

import re
from typing import Any

_FIELD = re.compile(r"\"([A-Za-z_][A-Za-z0-9_]*)\"\s*:\s*(\[\s*[\"{]?|\{|\")")


def shape_of(prompt: str) -> dict[str, str]:
    """What kind of value each name of a prompt's template has.

    Args:
        prompt (str): The prompt with its JSON template.

    Returns:
        dict[str, str]: ``text``, ``list``, ``texts`` (a list of sentences) or ``object`` by name; a name used in two ways is left out.
    """
    out: dict[str, str] = {}
    for name, sign in _FIELD.findall(prompt or ""):
        kind = "text" if sign == '"' else "object" if sign == "{" else "texts" if sign.endswith('"') else "list"
        if out.setdefault(name, kind) != kind:
            out[name] = ""
    return {k: v for k, v in out.items() if v}


def as_text(value: Any) -> str:
    """A value as a sentence.

    Args:
        value (Any): Whatever the model wrote.

    Returns:
        str: The words; "" for nothing.
    """
    if value is None:
        return ""
    if isinstance(value, dict):
        return "; ".join(as_text(v) for v in value.values() if v not in (None, "", [], {}))
    if isinstance(value, (list, tuple)):
        return "; ".join(as_text(v) for v in value if v not in (None, "", [], {}))
    return value if isinstance(value, str) else str(value)


def fit(value: Any, shape: dict[str, str]) -> Any:
    """The same data with every named value of the kind the template shows.

    Args:
        value (Any): The parsed JSON.
        shape (dict[str, str]): From ``shape_of``.

    Returns:
        Any: The data. Missing values and null stay as they are, and names the template doesn't show are not touched.
    """
    if isinstance(value, list):
        return [fit(v, shape) for v in value]
    if not isinstance(value, dict):
        return value
    out = {}
    for k, v in value.items():
        kind = shape.get(k)
        if v is None or kind is None:
            out[k] = fit(v, shape)
        elif kind == "text":
            out[k] = as_text(v) if isinstance(v, (list, dict)) else v if isinstance(v, (str, bool)) else str(v)
        elif kind in ("list", "texts"):
            items = v if isinstance(v, list) else [ln.strip() for ln in v.splitlines() if ln.strip()] if isinstance(v, str) else [v] if isinstance(v, dict) and v else []
            out[k] = [as_text(i) for i in items if isinstance(i, (str, dict, list)) and i] if kind == "texts" else [fit(i, shape) for i in items]
        else:
            out[k] = fit(v, shape)
    return out
