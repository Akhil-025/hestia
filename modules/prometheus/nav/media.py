"""
YouTube: transcript (youtube-transcript-api if installed, else the captions the watch page links to), then a summary
with timestamps you can jump to, or an answer to a question about the video.
"""
from __future__ import annotations

import html
import json
import logging
import re
from typing import Callable, Optional

logger = logging.getLogger(__name__)

YT = re.compile(r"(?:youtube\.com/(?:watch\?(?:.*&)?v=|shorts/|embed/|live/)|youtu\.be/)([\w-]{11})")


def video_id(text: str) -> Optional[str]:
    """The id in a YouTube address.

    Args:
        text (str): The text to work on.

    Returns:
        Optional[str]: The id in a YouTube address.
    """
    m = YT.search(text or "")
    return m.group(1) if m else None


def fmt_ts(sec: float) -> str:
    """Write a place in a video as a time.

    Args:
        sec (float): The time in seconds.

    Returns:
        str: The formatted ts.
    """
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def transcript(vid: str, http_get: Callable, langs=("en", "en-IN", "en-US", "hi")) -> tuple[list[tuple[float, str]], str]:
    """([(start_seconds, text)], title).

    Args:
        vid (str): The video's id.
        http_get (Callable): Fetches an address; for tests.
        langs: The language, as a short code. Defaults to ``('en', 'en-IN', 'en-US', 'hi')``.

    Returns:
        tuple[list[tuple[float, str]], str]: In this order: ``segs`` and ``title``.
    """
    try:
        from youtube_transcript_api import YouTubeTranscriptApi  # optional
        try:
            items = YouTubeTranscriptApi().fetch(vid, languages=list(langs))
            segs = [(float(getattr(i, "start", 0)), getattr(i, "text", "")) for i in items]
        except AttributeError:
            segs = [(float(i["start"]), i["text"]) for i in YouTubeTranscriptApi.get_transcript(vid, languages=list(langs))]
        if segs:
            return segs, ""
    except ImportError:
        pass
    except Exception:
        logger.info("youtube-transcript-api failed for %s", vid, exc_info=True)
    r = http_get(f"https://www.youtube.com/watch?v={vid}&hl=en", timeout=15,
                 headers={"Accept-Language": "en", "User-Agent": "Mozilla/5.0"})
    page = r.text
    tm = re.search(r'<meta name="title" content="([^"]*)"', page) or re.search(r"<title>(.*?)</title>", page)
    title = html.unescape(tm.group(1)).replace(" - YouTube", "") if tm else ""
    m = re.search(r'"captionTracks":(\[.*?\])', page)
    if not m:
        return [], title
    tracks = json.loads(m.group(1))
    tracks.sort(key=lambda t: (0 if t.get("languageCode", "").split("-")[0] == "en" and t.get("kind") != "asr" else
                               1 if t.get("languageCode", "").startswith("en") else 2))
    url = tracks[0].get("baseUrl", "").replace("\\u0026", "&")
    xml = http_get(url, timeout=15).text
    segs = [(float(s), html.unescape(re.sub(r"<[^>]+>", "", t)).replace("\n", " "))
            for s, t in re.findall(r'<text start="([\d.]+)"[^>]*>(.*?)</text>', xml, re.S)]
    return segs, title


def chapters(segs: list[tuple[float, str]], n: int = 6) -> list[tuple[float, str]]:
    """Split the transcript into n chunks of similar length: [(start, text)].

    Args:
        segs (list[tuple[float, str]]): The words with their times.
        n (int): How many items to return. Defaults to ``6``.

    Returns:
        list[tuple[float, str]]: The parts.
    """
    if not segs:
        return []
    total = sum(len(t) for _, t in segs)
    size = max(1, total // n)
    out, cur, start, acc = [], [], segs[0][0], 0
    for s, t in segs:
        if acc >= size and len(out) < n - 1:
            out.append((start, " ".join(cur)))
            cur, start, acc = [], s, 0
        cur.append(t)
        acc += len(t)
    out.append((start, " ".join(cur)))
    return out
