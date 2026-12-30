"""
core/devanagari.py

Hindi in its own script, written the way people type it: "कल सुबह सात बजे उठाना" becomes "kal subah saat baje uthana". The speech
model writes Hindi in Devanagari, while Hestia's rules for Hinglish (``core/hinglish.py``) read Latin letters.
"""
from __future__ import annotations

import re

_CONSONANTS = dict(zip("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहळ", "k kh g gh n ch chh j jh n t th d dh n t th d dh n p ph b bh m y r l v sh sh s h l".split()))
_NUKTA = {"क": "q", "ख": "kh", "ग": "g", "ज": "z", "ड": "d", "ढ": "dh", "फ": "f"}
_VOWELS = dict(zip("अआइईउऊऋएऐओऔऑऍ", "a aa i ee u oo ri e ai o au o e".split()))
_SIGNS = dict(zip("ािीुूृेैोौॉॅ", "a i i u u ri e ai o au o e".split()))
_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_HINDI = re.compile(r"[\u0900-\u097f]+")
#: Words that people spell in another way than the rules give, and English words that Whisper writes in Devanagari.
_SPELT = {"है": "hai", "हैं": "hain", "मैं": "main", "में": "mein", "मे": "mein", "नहीं": "nahi", "नही": "nahi", "यह": "ye", "ये": "ye", "वह": "wo", "वो": "wo", "और": "aur", "क्या": "kya", "दो": "do", "मुझे": "mujhe",
          "रुपये": "rupaye", "रुपए": "rupaye", "रुपया": "rupaye", "रुपे": "rupaye", "बजे": "baje", "आज": "aaj", "शाम": "shaam", "रात": "raat", "पानी": "paani", "नाम": "naam", "याद": "yaad", "गाना": "gaana", "बहन": "behen",
          "माँ": "maa", "मां": "maa", "पापा": "papa", "लाइट": "light", "फैन": "fan", "टाइमर": "timer", "रिमाइंडर": "reminder", "मीटिंग": "meeting", "डॉक्टर": "doctor", "कॉल": "call", "ईमेल": "email", "मेल": "mail", "पेट्रोल": "petrol",
          "नोट": "note", "टाइम": "time", "मिनट": "minute", "बेडरूम": "bedroom", "किचन": "kitchen", "ऑफिस": "office", "वेदर": "weather", "प्लान": "plan", "गोल": "goal", "ऑन": "on", "ऑफ": "off", "ऑफ़": "off", "ओपन": "open", "म्यूजिक": "music",
          "हेस्टिया": "Hestia", "हेसटिया": "Hestia", "लंच": "lunch", "डिनर": "dinner", "सेट": "set", "टीवी": "tv", "मम्मी": "mummy", "मॉम": "mom", "करो": "karo", "कर": "kar", "घंटे": "ghante", "घण्टे": "ghante", "सोया": "soya", "पिया": "piya",
          "एक": "1", "तीन": "3", "चार": "4", "पाँच": "5", "पांच": "5", "छह": "6", "छः": "6", "सात": "7", "आठ": "8", "नौ": "9", "दस": "10", "ग्यारह": "11", "बारह": "12", "पंद्रह": "15", "बीस": "20", "तीस": "30", "पचास": "50", "सौ": "100"}


def _word(w: str) -> str:
    """One word in Latin letters.

    Args:
        w (str): The word in Devanagari.

    Returns:
        str: The word as it is usually typed.
    """
    if w in _SPELT:
        return _SPELT[w]
    out: list[list] = []                                   # sound, and whether it ends in the "a" that isn't written
    i = 0
    while i < len(w):
        c = w[i]
        if c in _CONSONANTS:
            sound = _CONSONANTS[c]
            if w[i + 1:i + 2] == "़":
                sound, i = _NUKTA.get(c, sound), i + 1
            nxt = w[i + 1:i + 2]
            if nxt == "्":
                out.append([sound, False])
                i += 1
            elif nxt in _SIGNS:
                more = {"ी": "ee", "ू": "oo"}.get(nxt) if i + 2 < len(w) else None           # "seene", but "bijli"
                out.append([sound + (more or _SIGNS[nxt]), False])
                i += 1
            else:
                out.append([sound, True])
        elif c in _VOWELS:
            before = out[-1][0][-1:] if out and not out[-1][1] else ""
            out.append(["ye" if c == "ए" and before == "i" else "a" if c == "आ" and before == "u" else _VOWELS[c], False])
        elif c in "ंँ" and out:
            out[-1] = [out[-1][0] + ("a" if out[-1][1] else "") + "n", False]
        elif c == "ः" and out:
            out[-1] = [out[-1][0] + ("a" if out[-1][1] else "") + "h", False]
        elif c.isdigit() or c.isascii():
            out.append([c, False])
        i += 1
    vowel = re.compile(r"[aeiou]")
    for k in range(len(out)):                              # Hindi doesn't say the last "a", nor one between two sounds: "karna", not "karana"
        if out[k][1]:
            last = k == len(out) - 1 and k > 0
            middle = 0 < k < len(out) - 1 and (out[k - 1][1] or bool(vowel.search(out[k - 1][0][-1:]))) and bool(vowel.search(out[k + 1][0]))
            out[k] = [out[k][0] + ("" if last or middle else "a"), False]
    return "".join(s for s, _ in out)


def romanise(text: str) -> str:
    """A text whose Devanagari words are written in Latin letters.

    Args:
        text (str): What was heard.

    Returns:
        str: The same text; unchanged when it holds no Devanagari.
    """
    if not _HINDI.search(text or ""):
        return text
    t = text.translate(_DIGITS).replace("।", ".")
    t = re.sub(r"(?<![\u0900-\u097f])दो(?= (?:बजे|मिनट|घंटे|गिलास|दिन|हफ्ते))", "2", t)                # "do" is also "give"
    return _HINDI.sub(lambda m: _word(m[0]), t)
