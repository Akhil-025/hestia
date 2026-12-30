"""
core/politeness.py

Takes the courtesies off a request, so that "Hey Hestia, could you please check my email, thanks" is understood exactly
like "check my email".

Every module recognises requests by their first and last words. Without this, a greeting or a "please" sent a known
request to the language model, or made small talk of it. Words that belong to the request stay: what you dictate after a
colon or in quotes, "how do you say please", and "can you swim".
"""
from __future__ import annotations

import re

#: What you may ask for with "can you ...". Others stay questions, such as "can you hear me".
_VERBS = ("activate add alert analyse analyze approve archive arrange ask back block book brainstorm brief brighten bring build buy calculate call cancel capture change check choose cite clean clear "
          "click close compare complete compose compress continue convert copy count create cut debug decrease define delete describe design dim "
          "disable disconnect divide do download draft draw email empty enable end erase estimate evaluate explain export extract fetch figure file fill find finish fix flip "
          "forget format generate get give go grade hang help hide identify import improve increase index ingest install integrate invent keep launch let list lock log look lower "
          "make mark measure message monitor move multiply mute navigate note notify number open optimise optimize order organise organize paste pause pay pick "
          "plan play plot predict prepare print proofread pull push put quit quiz raise rate read rebuild recommend record remind remove rename "
          "repeat rephrase replace reply reschedule research reset restart restore resume review revise rewrite roll run save scan schedule scrape scroll search send set share "
          "shorten show shuffle shut silence simplify simulate skip sleep snooze solve sort spell split start stop stretch subtract suggest surprise sync sum summarise summarize switch take "
          "tell test text tick time track train transcribe transfer translate try turn type undo uninstall unlock unmark unmute unpause update upgrade use verify wake walk warn "
          "watch write zip").split()
_DO = r"(?=(?:" + "|".join(_VERBS) + r"|remember that|red team)\b)"
_LEADS = (
    re.compile(r"[,.;:!]+ *(?=\w)"),
    re.compile(r"(?:(?:hey|hi|hello|ok|okay|yo|dear|listen),? )hestia(?:[,.!:-]+ ?| )(?=\S)", re.I),
    re.compile(r"hestia[,.!:]+ ?(?=\S)", re.I),
    re.compile(r"hestia " + _DO, re.I),
    re.compile(r"(?:hey|hi|hello|ok|okay|so|well|alright|right|and|um+|uh+|erm+|hmm+|oh)(?:,|\.{2,}) ?(?=\S)", re.I),
    re.compile(r"(?:um+|uh+|erm+) (?=\S)", re.I),
    re.compile(r"(?:please|pls|plz|kindly),? (?=\S)", re.I),
    re.compile(r"(?:can|could|would|will) you(?: (?:please|kindly|just|also|quickly))*,? " + _DO, re.I),
    re.compile(r"i(?: (?:want|need)|(?:'d| would) like) you to " + _DO, re.I),
    re.compile(r"(?:(?:can|could|would) you )?(?:please )?(?:tell me|let me know|do you know) (?=(?:what(?!ever| you\b| i\b)|when|who|where|how|which)\b)", re.I),
)
_TAIL = re.compile(r"(?:,? (?:please|pls|plz)|[,.!]+ ?(?:please|thanks|thank you|thx|cheers|hestia)(?: (?:so|very) much| a lot)?|,? (?:please|thanks|thank you),? hestia)[.!?]*$", re.I)
#: Here a closing "please" may be part of what you dictate or ask about.
_WORDING = re.compile(r": |[\"\u201c\u201d]|\b(?:say(?:s|ing)?|said|spell|translate|translation|telling|type|word|words|mean|means|note|reply)\b", re.I)


def bare(text: str) -> str:
    """A request without greeting, name, "please", "can you" and thanks.

    Args:
        text (str): The request.

    Returns:
        str: What is left; the text itself when nothing would be.
    """
    t = (text or "").strip()
    for _ in range(5):
        for p in _LEADS:
            m = p.match(t)
            if m:
                t = t[m.end():].lstrip()
                break
        else:
            break
    if not _WORDING.search(t):
        for _ in range(2):
            m = _TAIL.search(t)
            if m and m.start() > 1:
                t = t[:m.start()].rstrip() + ("?" if m.group().endswith("?") else "")
    return t or (text or "").strip()


_LOOSE_LEAD = re.compile(r"^(?:[\s,.;:!-]+|(?:hey|hi|hello|ok|okay|hestia|yaar|yar|zara|arre|arey|um+|uh+|so|well|now|also|just|quickly|quick|please|pls|plz|kindly|bhai|actually|go ahead and|(?:can|could|would|will) you(?: please)?"
                         r"|i(?: (?:want|need)|(?:'d| would) like) (?:you )?to|i(?:'d| would) like you to|let'?s|time to)\b)", re.I)
_LOOSE_TAIL = re.compile(r"(?:[\s,.;:!?-]+|[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]+|\b(?:please|pls|plz|thanks|thank you|thx|yaar|yar|hestia|for me|right now|now|asap|quickly|right away|if you can|if possible|when you can|na|bhai|ok|okay)|(?<=\s):\)+)$", re.I)


def looser(text: str) -> list[str]:
    """Shorter readings of a request, for when it isn't known as it stands: without "yaar", "for me", "right now" and the like.

    These words can belong to a request ("what's playing now"), so a reading counts only when an ability knows it.

    Args:
        text (str): The request.

    Returns:
        list[str]: The readings, the longest first; none when there is nothing to take off.
    """
    whole = (text or "").strip()
    if len(whole) > 400:
        return []

    def steps(t: str, rule: re.Pattern) -> list[str]:
        """A text and what is left of it after each word taken off.

        Args:
            t (str): The text.
            rule (re.Pattern): What may be taken off.

        Returns:
            list[str]: The readings, the longest first.
        """
        out = [t]
        while len(out) < 9 and (less := rule.sub("", out[-1], count=1)) != out[-1]:
            out.append(less)
        return out

    readings = {r.strip() for f in steps(whole, _LOOSE_LEAD) for r in steps(f, _LOOSE_TAIL)}
    return sorted((r for r in readings if len(r) > 1 and r != whole), key=lambda r: (-len(r), r))
