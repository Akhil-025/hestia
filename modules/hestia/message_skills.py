"""
modules/hestia/message_skills.py

Short messages to your own phone or channels (ntfy, Discord, Slack) and your Notion pages. Whatever others can read asks first.
They are here and not in Hermes, because Hermes only runs with a Google account.
"""
from __future__ import annotations

import re
from typing import Any

from core import api_hub as hub
from core.skills import Skills, confirm

SKILLS = Skills("hestia")
_VERSION = {"Notion-Version": "2022-06-28"}


@SKILLS.add("push_phone", r"(?:push|send a push)(?: notification)?(?: to my phone)?\s*(?::| saying | that )\s*(?P<t>.+)")
def push(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Push a message to your own phone with ntfy.

    Say, for example: "push to my phone: the print is done".

    Args:
        core (Any): Hestia.
        text (str): The request.
        m (dict): ``t`` is the message.

    Returns:
        tuple[str, dict]: That it is sent.

    Raises:
        ValueError: When there is no message or the topic is easy to guess.
    """
    said = (m.get("t") or "").strip()
    if not said:
        raise ValueError("What should it say? For example \"push to my phone: the print is done\"")
    hub.need("ntfy")
    topic = hub.key("NTFY_TOPIC")
    if not re.fullmatch(r"[\w-]{10,64}", topic):
        raise ValueError("NTFY_TOPIC needs at least 10 letters, digits, - or _, so that nobody guesses it")
    hub.get("ntfy", "https://ntfy.sh/", body={"topic": topic, "title": "Hestia", "message": said[:2000]}, ttl=0)
    return "Pushed to your phone.", {"sent": True}


@SKILLS.add("post_channel", r"post (?:to|on|in) (?P<w>discord|slack)\s*(?::| saying | that )\s*(?P<t>.+)", r"(?:tell|message) (?:the |my )?(?P<w2>discord|slack)(?: channel)?\s*(?::| that )\s*(?P<t2>.+)")
def post_channel(core: Any, text: str, m: dict) -> Any:
    """Post to your Discord or Slack channel, after your yes.

    Say, for example: "post to discord: meeting moved to 5".

    Args:
        core (Any): Hestia.
        text (str): The request.
        m (dict): ``w`` is where, ``t`` the message.

    Returns:
        Any: The question, or that it is posted.

    Raises:
        ValueError: When something is missing or the address isn't one of theirs.
    """
    where, said = (m.get("w") or m.get("w2") or "").lower(), (m.get("t") or m.get("t2") or "").strip()
    if where not in ("discord", "slack") or not said:
        raise ValueError("Say for example \"post to discord: the meeting moved to 5\"")
    s = hub.need(where)
    if not m.get("sure"):
        return confirm("post_channel", {"w": where, "t": said}, f"Post to {s.name}, where the others in the channel see it: \"{said}\"?", f"post to {s.name}")
    url = hub.key(s.env[0])
    if not hub.allowed(s, url):
        raise ValueError(f"{s.env[0]} doesn't hold an address of {s.name}")
    # A channel must not be woken by a message that holds @everyone by accident.
    body = {"content": said[:1900], "allowed_mentions": {"parse": []}} if where == "discord" else {"text": said[:3000]}
    try:
        hub.get(where, url, body=body, ttl=0, kind="text")
    except Exception:
        return f"I couldn't confirm the post. Look at {s.name} before posting again.", {"status": "unknown"}
    return f"Posted to {s.name}.", {"sent": True, "status": "sent"}


def _title(page: dict) -> str:
    """The title of a Notion page or table.

    Args:
        page (dict): The record.

    Returns:
        str: Its title.
    """
    parts = page.get("title") or next((v.get("title") for v in (page.get("properties") or {}).values() if v.get("type") == "title"), None) or []
    return "".join(p.get("plain_text", "") for p in parts) or "Untitled"


@SKILLS.add("notion_pages", r"(?:search|look in|find in) (?:my )?notion for (?P<q>.+)", r"(?:save|add|write|note)(?: this)? (?:to|in) (?:my )?notion\s*:?\s*(?P<t>.+)")
def notion(core: Any, text: str, m: dict) -> Any:
    """Find pages in Notion, or add a line to the page you chose.

    Say, for example: "search notion for thesis".

    Args:
        core (Any): Hestia.
        text (str): The request.
        m (dict): ``q`` to find, ``t`` to add.

    Returns:
        Any: Pages, a question, or that it is saved.

    Raises:
        ValueError: When nothing is asked or found.
    """
    if m.get("t"):
        hub.need("notion")
        if not m.get("sure"):
            return confirm("notion_pages", {"t": m["t"]}, f"Add this to your Notion page: \"{m['t']}\"?", "add to Notion")
        page = re.sub(r"[^0-9a-f]", "", hub.key("NOTION_PAGE_ID").lower())[-32:]
        if len(page) != 32:
            raise ValueError("NOTION_PAGE_ID should be the 32 characters at the end of the page's address")
        ok = hub.get("notion", f"https://api.notion.com/v1/blocks/{page}/children", body={"children": [{"object": "block", "type": "bulleted_list_item", "bulleted_list_item": {"rich_text": [{"type": "text", "text": {"content": m["t"][:1900]}}]}}]}, method="PATCH", headers=_VERSION, ttl=0)
        if ok is None:
            raise ValueError("Notion can't find that page. Open its menu, Connections, and add your integration to it")
        return "Added to Notion.", {"sent": True}
    if not m.get("q"):
        raise ValueError("Say \"search notion for thesis\" or \"save to notion: ...\"")
    d = hub.get("notion", "https://api.notion.com/v1/search", body={"query": m["q"], "page_size": 8}, headers=_VERSION, ttl=60) or {}
    rows = [{"title": _title(p), "url": p.get("url"), "changed": str(p.get("last_edited_time"))[:10]} for p in d.get("results") or []]
    if not rows:
        raise ValueError(f"Notion shows me nothing for {m['q']}. I only see pages you connected to the integration")
    return f"In Notion for {m['q']}:\n" + "\n".join(f"- {r['title']}, changed {r['changed']} {r['url']}" for r in rows), {"pages": rows}
