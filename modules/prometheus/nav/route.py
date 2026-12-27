"""
Deterministic routing for browsing requests (before any model call, so it also works with Ollama down). Like the
engineering router it only fires on unmistakable wording; everything else goes through the normal NLU.
"""
from __future__ import annotations

import re
from typing import Optional

from .media import YT

_R = lambda rx: re.compile(rx, re.I)
RULES = [
    ("shortcut_save", _R(r"^\s*(?:please\s+)?(?:save|create|make|add|set up|new)\s+(?:a\s+)?(?:shortcut|slash command)\b|^\s*/[a-z][\w-]*\s*(?:=|:=|means)\s")),
    ("shortcut_delete", _R(r"^\s*(?:delete|remove)\s+(?:the\s+|my\s+)?(?:/[\w-]+\s+shortcut|shortcut\s+/?[\w-]+|/[\w-]+)\s*$")),
    ("shortcut_list", _R(r"^\s*(?:show|list|what are)\s+(?:me\s+)?(?:all\s+)?(?:my\s+)?shortcuts\b|^\s*(?:my\s+)?shortcuts\s*\??$")),
    ("prometheus_task_cancel", _R(r"\b(?:cancel|stop|kill|abort)\s+(?:the\s+)?(?:background\s+|web\s+|recurring\s+)?task\s*#?\s*\d+|\b(?:cancel|stop)\s+(?:the\s+)?(?:web|background)\s+task\b")),
    ("prometheus_agent_continue", _R(r"\b(?:approve|allow|continue|resume|go ahead with)\s+(?:the\s+)?(?:web\s+|background\s+)?task\b|\bcontinue the web task\b")),
    ("prometheus_web_tasks", _R(r"\b(?:background|web)\s+tasks?\b|\b(?:how'?s|how is|status of|show|result of)\s+(?:the\s+)?task\s*#?\s*\d+|\bwhat did (?:the |my )?(?:web )?agent do\b|\bagent (?:log|activity)\b")),
    ("prometheus_connect_browser", _R(r"\bconnect\s+(?:to\s+)?(?:my\s+)?(?:browser|chrome|edge|brave)\b|\bbrowser connection\b|\b(?:always|never)\s+(?:allow|let|use)\s+(?:the\s+)?(?:web\s+)?agent\b|\b(?:block|trust)\s+the agent\b")),
    ("prometheus_deep_research", _R(r"\bdeep research\b|\bresearch report\b|\bin[- ]depth (?:research|report)\b|\bliterature review\b")),
    ("prometheus_fact_check", _R(r"^\s*(?:please\s+)?(?:fact[- ]?check|is it true that|verify (?:the claim|whether|that|if))\b|\bfact[- ]?check\b")),
    ("prometheus_history_search", _R(r"\b(?:browsing|browser|search)\s+history\b|"
                                     r"^\s*(?:please\s+)?(?:find|where(?:'s| is)?|what(?:'s| is| was)|which|show|open|get|search|look (?:for|up)|"
                                     r"remind me (?:of|about)|bring up|pull up)\b.{0,80}\b(?:page|article|site|website|video|post|link|blog)\b"
                                     r".{0,60}\bi\s+(?:saw|read|visited|opened|watched|found|was (?:reading|looking at)|looked at)\b")),
    ("prometheus_text_tool", _R(r"\b(?:what|text|words|paragraph|sentence|thing)\s+i\s+(?:just\s+)?(?:copied|selected|highlighted)\b|\b(?:my|the)\s+(?:clipboard|selection|selected text|highlighted text)\b")),
]
_TABS = re.compile(r"\b(?:my|open|all|these|the|other|duplicate)\s+tabs\b|\btabs?\s+\d|\b(?:close|switch to|go to|find)\b.*\btab\b|\borgani[sz]e\b.*\btabs\b|(?<![\w.])@[a-z][\w.-]+", re.I)
_PAGE = re.compile(r"\b(?:this|current|the open|my current)\s+(?:page|tab|article|site|website|doc|document|post|thread|pdf)\b|\bon (?:this|the) page\b", re.I)
_URL = re.compile(r"https?://\S+", re.I)
_ASKY = re.compile(r"\b(?:summari[sz]e|tl;?dr|gist|key points|what (?:does|is)|explain|tell me about|ask|read|according to|"
                   r"what are|how (?:much|many|does|do)|is there|find|list|extract|translate|pros and cons|review)\b", re.I)
_AGENT = re.compile(r"\b(?:go online and|use (?:the|my) browser to|on the web,? |web agent|browse (?:to|and)|log ?in to|"
                    r"add (?:it|.{1,40}) to (?:my\s+)?(?:cart|basket|bag)|fill (?:in|out)\s+(?:the|this|that)\s+(?:\w+\s+)?form|"
                    r"(?:cheapest|best (?:price|deal)|lowest fare)s?\b.{0,60}\b(?:across|on (?:a few|several|different|multiple))\s+(?:sites|websites)|"
                    r"\bcheck (?:prices|fares|availability) (?:on|across)\b)", re.I)
_CITED = re.compile(r"\bwith (?:sources|citations|references|links)\b|\bcite (?:your )?sources\b|\bask the web\b|\bpro search\b|"
                    r"\baccording to (?:the )?(?:web|internet)\b|\bperplexity\b|\bsearch and (?:tell|explain|summari[sz]e)\b", re.I)


def classify(text: str) -> Optional[str]:
    """Recognise a request that needs the web.

    Args:
        text (str): The text to work on.

    Returns:
        Optional[str]: A request that needs the web. None when there is nothing to give.
    """
    t = (text or "").strip()
    if len(t) < 4:
        return None
    for intent, rx in RULES:
        if rx.search(t):
            return intent
    if YT.search(t):
        return "prometheus_video_summary"
    if _AGENT.search(t):
        return "prometheus_web_agent"
    if re.search(r"\bcompare\b", t, re.I) and (_TABS.search(t) or len(_URL.findall(t)) >= 2):
        return "prometheus_compare_pages"
    if _PAGE.search(t) and (_ASKY.search(t) or len(t.split()) <= 6):
        return "prometheus_page_ask"
    if _URL.search(t) and _ASKY.search(t):
        return "prometheus_page_ask"
    if _TABS.search(t):
        manage = re.search(r"\b(?:close|switch|organi[sz]e|list|how many|open (?:a )?new|group|dedupe|duplicates?)\b", t, re.I)
        if re.search(r"(?<![\w.])@[a-z][\w.-]+", t, re.I) and not manage:
            return "prometheus_page_ask"
        if re.search(r"\b(?:summari[sz]e|what (?:do|does|are)|across|ask|compare)\b", t, re.I) and not re.search(r"\b(?:close|switch|organi[sz]e|list|how many)\b", t, re.I):
            return "prometheus_page_ask"
        return "prometheus_browser_tabs"
    if _CITED.search(t):
        return "prometheus_ask_web"
    return None
