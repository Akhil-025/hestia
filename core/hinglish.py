"""
core/hinglish.py

Everyday requests in Hinglish, put into the English that every ability understands: "mujhe kal 9 baje doctor ko call karna yaad
dilana", "500 rupaye petrol pe kharch kiye", "bedroom ki light band karo". Your own words (names, tasks) stay as they are, and
a sentence that fits no rule is left alone for the language model. Emergencies are not touched: ``core/urgent.py`` reads them.
"""
from __future__ import annotations

import re

_WHEN = r"(?:(?:kal|aaj|parson?|abhi|roz|har \w+|somvar|mangalvar|budhvar|guruvar|shukravar|shanivar|ravivar|subah|dopahar|shaam|sham|raat)(?: ko)?|(?:saadhe |sava |paune )?\w+ baje|\d+ (?:minute|ghant[ea])s? (?:mein|me|baad))"
_DO = r"(?:karo|kar do|kardo|kar dena|kariye|kijiye)"
_THINGS = {"batti": "light", "bijli": "light", "pankha": "fan", "darwaza": "door", "parda": "curtain", "gaana": "music", "gana": "music", "gaane": "music"}
_RULES: tuple[tuple[re.Pattern, str], ...] = tuple((re.compile(rf"^(?:(?:hey |ok )?hestia[, ]+)?(?:yaar |zara |please |bhai )*{p}[.!? ]*$", re.I), out) for p, out in (
    # reminders
    (r"(?:mujhe |mujhko )?(?P<a>.+?) (?:ko )?yaad (?:dila(?:na|o| do| dena)|kara(?:na|o| do| dena))", r"remind me to \g<a>"),
    (r"(?:mujhe |mujhko )?(?P<a>.+?) (?:ka|ke liye|ki) (?:reminder|yaad) (?:set |laga |lagao|daal )*(?:karo|kar do|do|dena|lagao)?", r"remind me to \g<a>"),
    (rf"(?:mujhe |mujhko )?(?P<a>(?:{_WHEN} ?)+)(?:utha|jaga)(?:na|o| do| dena)", r"remind me to wake up \g<a>"),
    (r"(?:mere |meri |saare )?(?:reminders?|yaad) (?:dikhao|batao|kya hain?)", "what reminders do I have"),
    # money
    (r"(?:maine |mene |aaj |kal |humne )*(?:rs\.? ?|₹ ?)?(?P<n>\d[\d,]*(?:\.\d+)?) ?(?:rupa?ye|rupees?|rupaiye|rs|₹)?(?: ka| ke| ki)? (?P<a>.+?) (?:pe|par|mein|me|ke liye|pr) (?:kharch|kharcha|lagaye|laga|diye|udaye)(?: kiye| kiya| ho gaye| hue| kar diye)?", r"log an expense of \g<n> rupees for \g<a>"),
    (r"(?:maine |mene |aaj )*(?P<a>[\w ]+?) (?:pe|par|mein|me|ke liye|pr) (?:rs\.? ?|₹ ?)?(?P<n>\d[\d,]*(?:\.\d+)?) ?(?:rupa?ye|rupees?|rs)? (?:kharch|kharcha|lagaye|laga|diye|lage)(?: kiye| kiya| ho gaye| hue)?", r"log an expense of \g<n> rupees for \g<a>"),
    (r"(?:is mahine |iss mahine |mera |maine |kitna )*(?:kharcha|kharch) (?:kitna )?(?:hua|kiya|dikhao|batao)(?: hai)?(?: is mahine)?", "show me my spending report"),
    # yourself
    (r"mer[aie] (?P<a>[\w ]+?) ka naam (?P<b>[\w ]+?) hai", r"remember that my \g<a>'s name is \g<b>"),
    (r"mera naam (?P<b>[\w ]+?) hai", r"my name is \g<b>"),
    (r"(?:main|mai|mein) (?P<n>\d+(?:\.\d+)?) ghant[ea] (?:soya|soyi|so gaya|sota)(?: tha| thi| hu| hoon)?", r"I slept \g<n> hours"),
    (r"(?:maine |mene )?(?P<n>\d+) glass? (?:paani|pani) (?:piya|pee liya|pi liya)", r"I drank \g<n> glasses of water"),
    (r"mera (?:vajan|wajan|weight) (?P<n>\d+(?:\.\d+)?) ?(?:kg|kilo)? hai", r"I weigh \g<n> kg"),
    (r"(?:note|likh) (?:kar lo|karo|kar do|lo)(?: ki)?[: ]+(?P<a>.+)", r"take a note: \g<a>"),
    # the house
    (rf"(?P<a>[\w ]+?) (?:band|off) {_DO}", r"turn off the \g<a>"),
    (rf"(?P<a>[\w ]+?) (?:chalu|on|shuru|jala|chala) ?(?:{_DO}|do|dena|o)", r"turn on the \g<a>"),
    # day and time
    (r"(?:abhi )?(?:kitne baje hain?|(?:kya )?(?:time|samay|waqt) (?:kya )?(?:hua|hai|ho raha)(?: hai)?)", "what time is it"),
    (r"aaj (?:kya )?(?:tareekh|tarikh|date|din)(?: kya)?(?: hai)?", "what's the date today"),
    (r"(?P<d>aaj|kal) (?:ka |ke |mera |mere )?(?:kya )?(?:plan|schedule|kaam)(?: kya)?(?: hai| hain)?", r"what is on my agenda \g<d>"),
    (r"(?P<n>\d+) minute ka timer (?:lagao|laga do|set karo|chalu karo)", r"set a timer for \g<n> minutes"),
    (r"(?:mere |meri )?(?:goals?|lakshya) (?:dikhao|batao|kya hain?)", "what are my goals"),
    (r"(?:mera |mere )?(?:email|mail)s? (?:check karo|dikhao|dekho)", "check my mail"),
))
_KIN = {"behen": "sister", "behan": "sister", "didi": "sister", "bhai": "brother", "maa": "mother", "mummy": "mother", "papa": "father", "pitaji": "father", "biwi": "wife", "patni": "wife", "pati": "husband", "dost": "friend", "beta": "son", "beti": "daughter", "kutte": "dog", "billi": "cat"}


def english(text: str) -> str:
    """A Hinglish request in English.

    Args:
        text (str): The request.

    Returns:
        str: The English request; the same text when no rule fits.
    """
    t = " ".join((text or "").split())
    if not t or len(t) > 300 or t.isascii() and not re.search(r"\b(?:hai|hain|karo|kardo|kar|do|dena|dilana|dilao|kiye|kiya|baje|mujhe|maine|mene|mera|mere|meri|aaj|kal|batao|dikhao|lagao|piya|soya|uthana|jagana|kharch|kharcha|hua|lo|band|chalu|yaad)\b", t, re.I):
        return text
    for rule, out in _RULES:
        m = rule.match(t)
        if not m:
            continue
        said = m.expand(out)
        if said.startswith("turn "):
            verb, what = said[:said.index("the ") + 4], said[said.index("the ") + 4:]
            what = re.sub(r"\b(?:ki|ka|ke|ko|mera|mere|meri|saari|saare)\b", " ", what, flags=re.I)
            words = [_THINGS.get(w.lower(), w) for w in what.split()]
            if not words or len(words) > 5:
                return text
            return verb + " ".join(words)
        if said.startswith("remember that my "):
            said = re.sub(r"(?<=my )\w+", lambda k: _KIN.get(k[0].lower(), k[0]), said, count=1)
        if said.startswith("what is on my agenda"):
            said = said.replace("aaj", "today").replace("kal", "tomorrow")
        if said.startswith("remind me to"):
            said = re.sub(r"\bko (call|phone|message|mail|email)\s+(?:karna|karne|kar)\b", r"ko \1", said)
            said = re.sub(r"(?P<w>[\w ]*?)\b(?P<who>\w+) ko (?P<v>call|phone|message|mail|email)\b", r"\g<w>\g<v> \g<who>", said)
            said = re.sub(r"\s(?:karna|karne|kar)\b", "", said)
        return " ".join(said.split())
    return text
