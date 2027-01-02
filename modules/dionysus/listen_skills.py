"""
modules/dionysus/listen_skills.py

"Play ..." a song, an artist or a video: the best match starts on YouTube in your browser.
"""
from __future__ import annotations

import re
import webbrowser
from typing import Any
from urllib.parse import quote_plus

from core.request_origin import remote_origin
from core.skills import Skills

SKILLS = Skills("dionysus")
_NOT = re.compile(r"\b(?:game|chess|hangman|quiz|trivia|antakshari|charades|tic|sudoku|cards|dice|20 questions|twenty questions|riddle|dead|radio|station|podcast|episode|white noise|on (?:my|the) (?:phone|tv|speaker|desktop|ipad|tablet))\b|^(?:it|a|this|that|again|next|with me|me|something fun|dj)\b", re.I)


@SKILLS.add("dionysus_listen", r"play (?:me )?(?:the )?(?:song |songs |video |some )?(?P<q>.+?)(?: (?:on|in|from) (?:youtube|yt|you tube))?(?: please)?", check=lambda m: not _NOT.search(m["q"]))
def listen(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Start a song, an artist's songs or a video on YouTube.

    Say, for example: "play Kesariya on YouTube".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``q`` is what to play.

    Returns:
        tuple[str, dict]: What starts, or its link when you ask from another device.
    """
    import requests
    q = m["q"].strip(" .\"'")
    if re.fullmatch(r"(?:any |good |some )*(?:music|songs?)", q, re.I):
        q = "latest hit songs playlist"
    page = f"https://www.youtube.com/results?search_query={quote_plus(q)}"
    url = page
    try:
        body = requests.get(page, headers={"User-Agent": "Mozilla/5.0", "Accept-Language": "en"}, timeout=6).text
        if hit := re.search(r'"videoId":"([\w-]{11})"', body):
            url = f"https://www.youtube.com/watch?v={hit[1]}"
    except requests.RequestException:
        pass                                                                               # the search page still opens
    if remote_origin():
        return f"Here it is: {url}", {"url": url}
    webbrowser.open(url)
    return (f"Playing {q}." if url != page else f"I opened YouTube's results for {q}."), {"url": url}
