"""
modules/metis/api_skills.py

Words and pictures from public services: what a word means, other words for it, a quick translation and photos that may be used.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Optional

from core import api_hub as hub
from core.skills import Skills, listed

SKILLS = Skills("metis")


@SKILLS.add("metis_define_word", r"(?:define|definition of|look up the word|dictionary) (?:the word )?(?P<w>[a-z][a-z'-]+)", r"what(?:'s| is) the (?:meaning|definition) of (?:the word )?(?P<w2>[a-z][a-z'-]+)", r"what does (?:the word )?(?P<w3>[a-z][a-z'-]+) mean", r"how (?:do you|is) (?:pronounce )?(?P<w4>[a-z][a-z'-]+)(?: pronounced)?")
def define(me: Any, text: str, m: dict) -> tuple[str, dict]:
    """What an English word means and how it is said.

    Say, for example: "define torque".

    Args:
        me (Any): Metis.
        text (str): The request.
        m (dict): ``w`` is the word.

    Returns:
        tuple[str, dict]: Its meanings.

    Raises:
        ValueError: When it isn't in the dictionary.
    """
    w = next((m[k] for k in ("w", "w2", "w3", "w4") if m.get(k)), "").lower()
    if not w:
        raise ValueError("Which word?")
    d = hub.get("dictionary", f"https://api.dictionaryapi.dev/api/v2/entries/en/{w}", ttl=86400 * 30)
    if not d:
        near = [x["word"] for x in hub.get("datamuse", "https://api.datamuse.com/words", {"sp": w + "*", "max": 3}, ttl=86400) or []]
        raise ValueError(f"{w} isn't in the dictionary" + (f". Did you mean {listed(near)}?" if near else ""))
    sound = next((p["text"] for e in d for p in e.get("phonetics") or [] if p.get("text")), "")
    rows, seen = [], set()
    for e in d:
        for g in e.get("meanings") or []:
            for x in g["definitions"][:2]:
                if x["definition"] not in seen and len(rows) < 6:
                    seen.add(x["definition"])
                    rows.append((g["partOfSpeech"], x["definition"], x.get("example")))
    return f"{w}{' ' + sound if sound else ''}\n" + "\n".join(f"- ({p}) {t}" + (f" \"{ex}\"" if ex else "") for p, t, ex in rows), {"word": w, "sound": sound, "meanings": [{"part": p, "text": t} for p, t, _ in rows]}


@SKILLS.add("metis_other_words", r"(?:give me |find |some )?(?P<k>synonyms?|antonyms?|opposites?|other words?|another word) (?:for|of|to|with) (?:the word )?(?P<w>[a-z][a-z' -]+)")
def other_words(me: Any, text: str, m: dict) -> tuple[str, dict]:
    """Words that mean the same or the opposite.

    Say, for example: "synonyms for robust".

    Args:
        me (Any): Metis.
        text (str): The request.
        m (dict): ``k`` is which, ``w`` the word.

    Returns:
        tuple[str, dict]: Words that mean the same or the opposite.

    Raises:
        ValueError: When there is none.
    """
    kind, w = (m.get("k") or "synonyms").lower(), (m.get("w") or "").lower().strip()
    if not w:
        raise ValueError("For which word?")
    how = "rel_ant" if re.match(r"ant|opp", kind) else "rel_syn"
    rows = [x["word"] for x in hub.get("datamuse", "https://api.datamuse.com/words", {how: w, "max": 15}, ttl=86400 * 7) or []]
    if not rows and how == "rel_syn":
        rows = [x["word"] for x in hub.get("datamuse", "https://api.datamuse.com/words", {"ml": w, "max": 15}, ttl=86400 * 7) or []]
    if not rows:
        raise ValueError(f"I find none for {w}")
    title = {"rel_ant": "The opposite of", "rel_syn": "Other words for"}[how]
    return f"{title} {w}: {', '.join(rows)}.", {"word": w, "words": rows}


_LANGUAGES = {"hindi": "hi", "marathi": "mr", "gujarati": "gu", "bengali": "bn", "tamil": "ta", "telugu": "te", "kannada": "kn", "malayalam": "ml", "punjabi": "pa", "urdu": "ur", "sanskrit": "sa", "english": "en", "french": "fr", "german": "de", "spanish": "es", "italian": "it", "portuguese": "pt", "russian": "ru", "japanese": "ja", "korean": "ko", "chinese": "zh-CN", "arabic": "ar", "dutch": "nl", "turkish": "tr", "thai": "th", "vietnamese": "vi", "indonesian": "id"}
_LANG = "|".join(_LANGUAGES)


@SKILLS.add("metis_quick_translation", rf"quick(?:ly)? (?:translation of|translate) (?P<t>.+?)(?: from (?P<a>{_LANG}))? (?:in|to|into) (?P<b>{_LANG})", rf"how do (?:you|i|they) say (?P<t2>.+?) in (?P<b2>{_LANG})")
def quick_translation(me: Any, text: str, m: dict) -> tuple[str, dict]:
    """A short sentence in another language, from an online translation memory.

    Say, for example: "quick translation of good morning into Hindi".

    Args:
        me (Any): Metis.
        text (str): The request.
        m (dict): ``t`` is the sentence, ``a`` and ``b`` the languages.

    Returns:
        tuple[str, dict]: A short sentence in another language, from an online translation memory.

    Raises:
        ValueError: When it is too long or fails.
    """
    said, to = (m.get("t") or m.get("t2") or "").strip("\"'“” "), (m.get("b") or m.get("b2") or "").lower()
    if not said or to not in _LANGUAGES:
        raise ValueError("Say for example \"quick translation of good morning into Hindi\"")
    if len(said) > 450:
        raise ValueError("That is too long for the quick one. Say \"translate ...\" and I do it on this computer")
    fr = (m.get("a") or ("hindi" if re.search(r"[\u0900-\u097f]", said) else "english")).lower()
    d = hub.get("mymemory", "https://api.mymemory.translated.net/get", {"q": said, "langpair": f"{_LANGUAGES[fr]}|{_LANGUAGES[to]}"}, ttl=86400 * 7) or {}
    out = (d.get("responseData") or {}).get("translatedText") or ""
    if str(d.get("responseStatus")) != "200" or not out or d.get("quotaFinished"):
        raise ValueError("The translation service has no answer. Say \"translate ...\" and I do it on this computer")
    match = float((d.get("responseData") or {}).get("match") or 0)
    return f"{out}" + ("" if match >= 0.95 else "\n(A machine's translation; let somebody look at it before it matters.)"), {"text": out, "to": to, "match": match}


@SKILLS.add("metis_free_photo", r"(?:find|get|search(?: for)?|look for)(?: me)? (?:a |an |some )?(?:free|stock|royalty[- ]free|copyright[- ]free|free to use) (?:photos?|pictures?|images?) (?:of|for|with|about) (?P<q>.+)")
def free_photo(me: Any, text: str, m: dict) -> tuple[str, dict]:
    """Photos you may use in a report or on a website, with who made them.

    Say, for example: "find a free photo of a wind turbine".

    Args:
        me (Any): Metis.
        text (str): The request.
        m (dict): ``q`` is what should be on it.

    Returns:
        tuple[str, dict]: Photos with their licence.

    Raises:
        ValueError: When there is none.
    """
    q = m.get("q") or ""
    if not q:
        raise ValueError("Of what? For example \"find a free photo of a wind turbine\"")
    q = re.sub(r"^(?:a|an|the) ", "", q, flags=re.I)

    def openverse() -> list:
        """Openverse, without a key.

        Returns:
            list: The photos.
        """
        return [{"title": r.get("title") or q, "by": r.get("creator"), "url": r.get("foreign_landing_url"), "licence": f"CC {r['license'].upper()} {r.get('license_version') or ''}".strip()} for r in (hub.get("openverse", "https://api.openverse.org/v1/images/", {"q": q, "page_size": 4, "license_type": "commercial,modification"}, ttl=86400) or {}).get("results") or []]
    ways: list[tuple[str, Callable[[], list]]] = [
        ("unsplash", lambda: [{"title": r.get("alt_description") or q, "by": r["user"]["name"], "url": r["links"]["html"], "licence": "Unsplash licence"} for r in (hub.get("unsplash", "https://api.unsplash.com/search/photos", {"query": q, "per_page": 4}, ttl=86400) or {}).get("results") or []]),
        ("pexels", lambda: [{"title": r.get("alt") or q, "by": r["photographer"], "url": r["url"], "licence": "Pexels licence"} for r in (hub.get("pexels", "https://api.pexels.com/v1/search", {"query": q, "per_page": 4}, ttl=86400) or {}).get("photos") or []]),
        ("pixabay", lambda: [{"title": r.get("tags") or q, "by": r["user"], "url": r["pageURL"], "licence": "Pixabay licence"} for r in (hub.get("pixabay", "https://pixabay.com/api/", {"q": q, "per_page": 4, "safesearch": "true"}, ttl=86400) or {}).get("hits") or []]),
        ("openverse", openverse)]
    rows: list[dict] = []
    last: Optional[ValueError] = None
    for name, ask in ways:
        if hub.ready(name):
            try:
                rows += ask()[:3]
            except ValueError as exc:
                last = exc
    if not rows:
        raise last or ValueError(f"I find no free photo of {q}")
    return f"Free to use, but name the maker:\n" + "\n".join(f"- {str(r['title'])[:70]} by {r['by'] or 'unknown'} ({r['licence']}) {r['url']}" for r in rows[:8]), {"photos": rows}
