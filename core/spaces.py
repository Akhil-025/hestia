"""
core/spaces.py

Programs of volunteers on Hugging Face ("Spaces") that make songs and clips on Hugging Face's graphics cards. Each one describes
what it takes, so its parts are filled in by name: a Space may gain a setting without breaking anything here.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

from core import api_hub as hub

logger = logging.getLogger(__name__)


def home(space: str) -> str:
    """The address of a Space.

    Args:
        space (str): Such as ``victor/ace-step-jam``.

    Returns:
        str: ``https://victor-ace-step-jam.hf.space``.

    Raises:
        ValueError: When it isn't the name of one.
    """
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", space):
        raise ValueError(f"\"{space}\" isn't the name of a Space")
    return f"https://{re.sub(r'[^a-z0-9]+', '-', space.lower()).strip('-')}.hf.space"


def upload(space: str, path: Path) -> dict:
    """Hand a file to a Space.

    Args:
        space (str): Its name.
        path (Path): The file.

    Returns:
        dict: How it is named in a request.
    """
    with path.open("rb") as f:
        got = hub.get("hfspaces", home(space) + "/gradio_api/upload", files={"files": (path.name, f)}, ttl=0, timeout=120)
    return {"path": got[0], "orig_name": path.name, "meta": {"_type": "gradio.FileData"}}


def _events(text: str) -> tuple[str, Any]:
    """The last word of a Space's answer.

    Args:
        text (str): The stream: lines ``event:`` and ``data:``.

    Returns:
        tuple[str, Any]: ``complete`` or ``error``, and its data.
    """
    event, last = "", ("", None)
    for line in text.splitlines():
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:") and event in ("complete", "error"):
            try:
                last = (event, json.loads(line[5:]))
            except ValueError:
                last = (event, line[5:].strip())
    return last


def call(space: str, endpoint: str, *, timeout: float = 600.0, **values: Any) -> list:
    """Let a Space do something and wait for it.

    Args:
        space (str): Its name.
        endpoint (str): What it should do, such as ``generate``.
        timeout (float): Seconds. Defaults to ``600.0``.
        **values (Any): Its parts by name; the others keep the Space's own values, and names it doesn't know are left out.

    Returns:
        list: What it gives.

    Raises:
        ValueError: When it can't, with the reason.
    """
    at, name = home(space), endpoint.strip("/")
    info = hub.get("hfspaces", at + "/gradio_api/info", ttl=3600, timeout=60) or {}
    spec = (info.get("named_endpoints") or {}).get("/" + name)
    if spec is None:
        raise ValueError(f"The Space {space} has changed and no longer offers \"{name}\"")
    data = []
    for p in spec["parameters"]:
        if p["parameter_name"] in values:
            data.append(values[p["parameter_name"]])
        elif p.get("parameter_has_default"):
            data.append(p.get("parameter_default"))
        else:
            raise ValueError(f"The Space {space} has changed and now wants \"{p['parameter_name']}\"")
    n = (hub.get("hfspaces", f"{at}/gradio_api/call/{name}", body={"data": data}, ttl=0, timeout=60) or {}).get("event_id")
    if not n:
        raise ValueError(f"The Space {space} didn't take the request")
    kind, got = _events(hub.get("hfspaces", f"{at}/gradio_api/call/{name}/{n}", ttl=0, kind="text", timeout=timeout, largest=120_000_000) or "")
    if kind != "complete" or not isinstance(got, list):
        said = json.dumps(got) if got else ""
        if re.search(r"quota|ZeroGPU|exceeded", said, re.I):
            raise ValueError("Hugging Face's free computing time for today is used up")
        logger.info("The Space %s failed: %s", space, said[:200])
        raise ValueError(f"The Space {space} couldn't do it right now")
    return got


def file_of(space: str, value: Any) -> Optional[bytes]:
    """The content of a file that a Space gives.

    Args:
        space (str): Its name.
        value (Any): Its answer: a file, or a picture or film that holds one.

    Returns:
        Optional[bytes]: The content, or None when there is no file.
    """
    v = value.get("video") if isinstance(value, dict) and isinstance(value.get("video"), dict) else value
    path = v.get("path") if isinstance(v, dict) else None
    if not path:
        return None
    return hub.get("hfspaces", f"{home(space)}/gradio_api/file={path}", kind="bytes", ttl=0, timeout=180, largest=200_000_000)
