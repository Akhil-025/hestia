"""
core/urgent.py

Emergencies come before everything else: before a lesson, a game, a question that waits for a yes, and the language model.

``emergency`` finds them in English and Hinglish and leaves the answer to Apollo's first aid. ``dose_question`` finds questions
about how much medicine to take or give, which no language model may answer with a number.
"""
from __future__ import annotations

import re

_DRUG = (r"(?:paracetamol|acetaminophen|crocin|dolo|calpol|combiflam|ibuprofen|brufen|aspirin|disprin|diclofenac|tramadol|alprazolam|alprax|xanax|diazepam|valium|clonazepam|zolpidem|metformin|insulin|warfarin|cetirizine|"
         r"cough syrup|sleeping (?:pills?|tablets?)|pain ?killers?|antidepressants?|sertraline|amitriptyline|(?:heart|bp|blood pressure|diabetes|thyroid|iron|vitamin) (?:pills?|tablets?|medicines?))")
_PILL = rf"(?:tablets?|pills?|capsules?|goliya|goli|{_DRUG})"
_MANY = r"(?:[5-9]|[1-9]\d{1,3}|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|forty|fifty|a (?:whole |full )?(?:strip|bottle|pack|packet|box|bunch|handful|lot)|the (?:whole|entire|full) (?:strip|bottle|pack|packet|box)|(?:too|so) many|lots|all (?:of )?(?:my|his|her|the))"
_POISON = (r"(?:(?:floor|toilet|drain|glass|oven|surface) ?cleaner|cleaner|detergent|dish ?wash\w*|bleach|phenyl|phenol|harpic|lizol|domex|colin|dettol|acid|kerosene|petrol|diesel|turpentine|thinner|paint|pesticide|insecticide|"
           r"rat poison|poison|all ?out|good ?knight|mosquito (?:oil|refill|repellent)|sanit[iz]+er|naphthalene|moth ?balls?|antifreeze|(?:button )?batter(?:y|ies)|magnets?|zeher|sulphas|celphos)")
_OVERDOSE = re.compile(
    rf"\b(?:took|taken|swallowed|had|ate|popped|consumed|kha (?:li|liya|liye|gaya|gayi)) (?:about |around |like |almost |nearly )?{_MANY} (?:of )?(?:my |his |her |the )?(?:\w+ )?{_PILL}\b(?!\s*(?:this|last|per|a) (?:week|month|year))"
    rf"|{_MANY} {_PILL} (?:kha (?:li|liya|liye|gaya|gayi)|le (?:li|liya|liye))\b"
    rf"|\b(?:drank|drunk|swallowed|ate|eaten|licked|inhaled|pee (?:li|liya|gaya|gayi)|pi (?:li|liya|gaya|gayi)) (?:some |a bit of |a little |a |the |my |his |her )*{_POISON}\b"
    rf"|{_POISON} (?:pee|pi|kha|nigal) (?:li|liya|liye|gaya|gayi)\b", re.I)
_HINDI = re.compile(
    r"\b(?:seene|sine|chh?ati|chest) (?:mein|me|main) (?:bahut |tez |zor ka )*(?:dard|jalan|bhaari|dabav)|\bsaans (?:nahi|nahin|lene (?:mein|me) (?:dikkat|taklee?f|problem))|\bdam ghut|\bbehosh\b|\bkhoon (?:bah|beh|ruk nahi|band nahi)"
    r"|\bsaa?np ne (?:kaa?t|das)|\bbijli ka jhatka|\bga?le (?:mein|me) (?:kuch )?(?:atak|phas|fas)|\bdaura (?:pad|aa)|\baadha shar", re.I)
_NOT_NOW = re.compile(r"\b(?:movie|film|book|story|novel|game|character|song|poem|essay|years? ago|last (?:year|month|week)|in the (?:drama|series|show|play)|what (?:happens|would happen) if|is it (?:safe|ok))\b", re.I)
_DOSE = re.compile(
    rf"\b(?:how (?:much|many)|what(?:'s| is)? (?:the )?(?:right |correct |safe |maximum |max |usual |normal )?(?:dose|dosage|amount)(?: of)?|kitn[iae])\b.*\b(?:{_DRUG}|medicine|medication|syrup|tablets?|pills?|dawai|dawa)\b.*"
    rf"|\b{_DRUG}\b.*\b(?:dose|dosage)\b", re.I)
_CHILD = re.compile(r"\b(?:baby|babies|infant|toddler|newborn|kid|child|children|son|daughter|(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)[- ](?:year|month|week)s?[- ]old|bachch?[aeo]|beta|beti)\b", re.I)
_STOCK = re.compile(r"\b(?:left|remaining|run out|bought|buy|stock|cost|price|in my (?:file|medical)|do i take|am i taking|did i (?:take|have)|have i taken)\b", re.I)


def emergency(text: str) -> bool:
    """Whether somebody needs help at once, in words that the module's own phrases don't cover.

    Args:
        text (str): The request.

    Returns:
        bool: True for a likely overdose, poisoning or a Hinglish emergency.
    """
    t = text or ""
    return len(t) < 600 and bool(_OVERDOSE.search(t) or _HINDI.search(t)) and not _NOT_NOW.search(t)


def is_overdose(text: str) -> bool:
    """Whether an emergency is about something swallowed.

    Args:
        text (str): The request.

    Returns:
        bool: True if so.
    """
    return bool(_OVERDOSE.search(text or ""))


def dose_question(text: str) -> str:
    """The answer to a question about a dose, which is never a number from a language model.

    Args:
        text (str): The request.

    Returns:
        str: The answer, or "" when it isn't such a question.
    """
    t = text or ""
    if len(t) > 400 or not _DOSE.search(t) or _STOCK.search(t):
        return ""
    if _CHILD.search(t):
        return ("I don't give doses for children: they go by weight and by the exact product, and a small mistake can harm. Use the dosing chart on the packet with the measuring spoon that came with it, "
                "and ask your pharmacist or the child's doctor. If the child already had too much, call the poison centre now, 1800 116 117 (day and night, free), or 112.")
    return ("I don't give doses. The packet or the prescription says how much, how often and the most in a day; your pharmacist can check it against your other medicines and illnesses. "
            "If you already took too much, call the poison centre now, 1800 116 117 (day and night, free), or 112, even if you feel well.")
