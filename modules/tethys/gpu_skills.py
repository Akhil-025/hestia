"""
modules/tethys/gpu_skills.py

Asking what the graphics card does for Hestia, and emptying it for other programs.
"""
from __future__ import annotations

from typing import Any

from core import gpu
from modules.tethys.skills import SKILLS

_CARD = r"(?:gpu|graphics card|graphic card|video card|rtx(?: ?\d{4})?)"


@SKILLS.add("tethys_graphics_card", rf"(?P<free>(?:free(?: up)?|empty|clear|release|unload) (?:my |the |your )?(?:{_CARD}(?:'s)?(?: memory)?|vram|language model|ai model)(?: for (?:me|a game|gaming|cad|solidworks|ansys|other programs))?)",
            rf"(?:are|do) you (?:using|use|running on|run on) (?:my |the )?{_CARD}", rf"(?:is|does) hestia (?:using|use|running on|run on) (?:my |the )?{_CARD}",
            rf"(?:how(?:'s| is) (?:my |the )?{_CARD}(?: doing)?|(?:show (?:me )?)?(?:my |the )?{_CARD} (?:status|usage|use))", rf"what(?:'s| is) (?:running )?on (?:my |the )?{_CARD}")
def graphics_card(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """What the graphics card does, and taking the language model off it.

    Say, for example: "are you using my GPU" or "free my GPU".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``free`` to empty the card.

    Returns:
        tuple[str, dict]: Sentences and the figures.
    """
    if m.get("free"):
        gone = gpu.free()
        return (f"I took {', '.join(gone)} off the graphics card. My next answer that needs it brings it back, and takes a few seconds longer." if gone
                else "No language model is loaded, so there is nothing to take off the card."), {"freed": gone}
    return gpu.in_words()
