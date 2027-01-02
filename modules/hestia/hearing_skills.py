"""
modules/hestia/hearing_skills.py

Teaches Hestia the words that she always hears wrongly, and shows what she was taught.
"""
from __future__ import annotations

from typing import Any

from core import hearing
from core.skills import Skills, plural

SKILLS = Skills("hestia")


@SKILLS.add("hear_teach", r"(?:when|if|whenever) you hear (?P<h>.+?),? (?:then )?i (?:mean|meant|said|am saying) (?P<w>.+?)", r"when i say (?P<w2>.+?),? you (?:always |often |keep )?(?:hear|hearing|understand) (?P<h2>.+?)",
            r"you (?:always |often |keep )?(?:hear|hearing) (?P<h3>.+?) when i say (?P<w3>.+?)", r"stop correcting (?:the word )?(?P<off>.+?)")
def hear_teach(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Remember what you mean by a word that she hears wrongly.

    Say, for example: "when you hear notion bad, I mean Notepad".

    Args:
        core (Any): Hestia.
        text (str): The request.
        m (dict): ``h`` is what she hears, ``w`` what you mean, ``off`` what to forget.

    Returns:
        tuple[str, dict]: What she does from now on.

    Raises:
        ValueError: When a guest asks, or the words can't be used.
    """
    from modules.hestia.joint_skills import _mine
    _mine()
    clean = lambda x: (x or "").strip(" .,!?\"'“”")                                                  # noqa: E731
    if m.get("off"):
        off = clean(m["off"])                                                                      # spoken, it arrives corrected already
        gone = [h for h, w in hearing.taught().items() if off.lower() in (h, w.lower())]
        for h in gone:
            hearing.teach(h, None)
        return (f"I no longer change {' or '.join(repr(h) for h in gone)}." if gone else f"I wasn't correcting \"{off}\"."), {"forgotten": gone}
    heard = clean(m.get("h") or m.get("h2") or m.get("h3"))
    meant = clean(m.get("w") or m.get("w2") or m.get("w3"))
    if heard.lower() == meant.lower():
        raise ValueError("Both sound the same to me. Type it once: \"when you hear ..., I mean ...\"")
    hearing.teach(heard, meant)
    return f"From now on, when I hear \"{heard}\" I take it as \"{meant}\". To undo it, say \"stop correcting {meant}\".", {"heard": heard, "meant": meant}


@SKILLS.add("hear_taught", r"(?:which|what) words (?:did i teach you|do you correct|are you correcting)(?: to hear)?", r"(?:show|list)(?: me)? (?:the |my )?(?:hearing|speech) corrections")
def hear_taught(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """The words you taught her to put right.

    Say, for example: "what words do you correct".

    Args:
        core (Any): Hestia.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: What she hears, with what you mean.

    Raises:
        ValueError: When a guest asks.
    """
    from modules.hestia.joint_skills import _mine
    _mine()
    have = hearing.taught()
    if not have:
        return "None yet. Say \"when you hear ..., I mean ...\".", {"taught": {}}
    return f"I correct {plural(len(have), 'word')}:\n" + "\n".join(f"- \"{h}\" becomes \"{w}\"" for h, w in have.items()), {"taught": have}
