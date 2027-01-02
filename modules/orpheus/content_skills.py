"""
modules/orpheus/content_skills.py

A week of posts out of one voice note: the strongest passages with their times, turned into pieces that sound like you and hold nothing
you didn't say. The recording is written down by Iris, how you write is known to Metis; nothing is published.
"""
from __future__ import annotations

import re
from typing import Any

from core import documents
from core.evidence import support
from core.local_files import need, new
from core.skills import Skills, listed, plural
from core.think import think
from core.untrusted import fence

SKILLS = Skills("orpheus")
_SOUND = (".mp3", ".wav", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".mp4", ".mkv", ".mov", ".webm")
_ENOUGH_STYLE = 15                                                 # texts of yours before the voice counts as known
_STORY = re.compile(r"\b(?:when i|one day|last (?:week|month|year)|yesterday|i remember|we (?:tried|built|lost|found|started)|i (?:tried|built|lost|found|started|learned|realised|realized|failed|quit|asked)|then i|turned out|in the end)\b", re.I)
_VIEW = re.compile(r"\b(?:i (?:think|believe|don't think|disagree|hate|love)|the (?:problem|truth|point|mistake|trick) is|most people|nobody|everyone|should(?:n't)?|never|always|wrong|better|overrated|underrated|matters?)\b", re.I)
#: The pieces, in the order in which they are worth making: name, instruction, words, passages they rest on.
PIECES = (("Short post 1", "a short post on the strongest passage, with a first line that makes people stop", 90, 1), ("Long post", "a long post that joins the passages into one thought", 350, 5), ("Short post 2", "a short post on another passage than the first", 90, 1),
          ("Newsletter section", "a newsletter section with a heading, a story and one thing to take away", 220, 3), ("Video script", "a script for a 45-second video: the first line catches, then one thought for each line, spoken language", 130, 2))


def moments(parts: list[dict]) -> list[dict]:
    """The strongest passages of a recording.

    Args:
        parts (list[dict]): ``start`` in seconds and ``text``.

    Returns:
        list[dict]: ``start``, ``text``, ``kind`` (story, opinion or number) and ``score``, the strongest first.
    """
    joined: list[dict] = []
    for p in parts:                                                # speech comes in scraps; a passage is about 15 to 70 words
        if joined and (len(joined[-1]["text"].split()) < 15 or not re.search(r"[.!?]$", joined[-1]["text"]) and len(joined[-1]["text"].split()) < 70):
            joined[-1]["text"] += " " + p["text"]
        else:
            joined.append(dict(p))
    out = []
    for j in joined:
        t = j["text"]
        nums, story, view = len(re.findall(r"\b\d[\d,.]*\s*(?:%|percent|lakhs?|crores?|years?|days?|hours?|times|x\b|rupees|people|kg|km)?", t)), len(_STORY.findall(t)), len(_VIEW.findall(t))
        score = 2 * story + 1.5 * view + min(3, nums) + min(1.0, len(t.split()) / 40)
        if story + view + nums and len(t.split()) >= 8:
            out.append({**j, "kind": "story" if story >= view and story else "opinion" if view else "number", "score": round(score, 2)})
    return sorted(out, key=lambda x: -x["score"])


def _clock(s: float) -> str:
    """Seconds as minutes and seconds.

    Args:
        s (float): Seconds.

    Returns:
        str: Such as "2:07".
    """
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def unsaid(piece: str, said: str) -> list[str]:
    """Sentences of a piece that the recording doesn't back.

    Args:
        piece (str): The text.
        said (str): Everything that was said.

    Returns:
        list[str]: They; questions and very short lines are not claims.
    """
    out = []
    for s in re.split(r"(?<=[.!?])\s+|\n+", piece):
        s = s.strip(" -*#")
        if len(s.split()) >= 7 and not s.endswith("?"):
            score, _ = support(s, said)
            new_numbers = set(re.findall(r"\d[\d,.]*\d|\d", s)) - set(re.findall(r"\d[\d,.]*\d|\d", said))
            if new_numbers or score < 0.34:
                out.append(s)
    return out


@SKILLS.add("orpheus_content_week", r"(?:make|turn|write)(?: me)? (?:a week of (?:posts|content) (?:from|out of) (?P<f>.+)|(?P<f2>.+?) into (?:a week of )?(?:posts|content))")
def content_week(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """One voice note as a long post, two short ones, a newsletter section and a video script, only from what you said and in your voice.

    Say, for example: "make a week of posts from idea.m4a".

    Args:
        orp (Any): Orpheus.
        text (str): The request with the recording or its transcript.
        m (dict): ``f``, the file.

    Returns:
        tuple[str, dict]: The strongest passages, which pieces came out, and the file.

    Raises:
        ValueError: When the recording can't be read or says too little.
    """
    p = need(m.get("f") or m.get("f2") or text, (*_SOUND, ".txt", ".md", ".docx", ".vtt", ".srt"), "recording")
    if p.suffix.lower() in _SOUND:
        got = orp.queries.ask("iris", "recording_text", {"path": str(p)}, default=None) or {}
        parts = got.get("parts") or []
        if not parts:
            raise ValueError(got.get("problem") or "I couldn't get the words out of that recording")
        timed = True
    else:
        parts, timed = [{"start": 0.0, "text": s.strip()} for s in re.split(r"(?<=[.!?])\s+|\n+", documents.read(p)) if s.strip()], False
    strong, said = moments(parts), " ".join(x["text"] for x in parts)
    if not strong:
        raise ValueError("I hear no story, opinion or number in it that would carry a post. Record what happened, what you think of it, and one figure")
    voice = orp.queries.ask("metis", "voice_profile", {}, default=None) or {"guide": "", "samples": 0}
    want = PIECES if len(strong) >= 4 else PIECES[:3] if len(strong) == 3 else PIECES[:2]
    made, dropped = [], []
    for i, (name, how, size, many) in enumerate(want):
        base = strong[1:2] if name == "Short post 2" else strong[:many]
        ask = (f"Write {how}, about {size} words, in the first person.\n{voice['guide'] or 'Plain words, short sentences, no hashtags, no emoji.'}\nUse only what is said here. No fact, number or feeling may be added.\n"
               + fence("\n".join(x["text"] for x in base), "what I said", 5000) + '\nForm: {"text": "..."}')
        d = think(ask, lambda x: len(str(x["text"]).split()) > 20)
        if d and (extra := unsaid(str(d["text"]), said)):
            d = think(ask + "\nThese sentences of your last draft were not said, so leave them out: " + " | ".join(extra[:5]) + f"\nYour last draft: {d['text']}", lambda x: len(str(x["text"]).split()) > 20)
            if d and (still := unsaid(str(d["text"]), said)):
                body = str(d["text"])
                for s in still:                                    # what still isn't yours goes out
                    body = body.replace(s, "")
                d = {"text": re.sub(r"[ \t]{2,}", " ", body).strip()} if len(body.split()) > 0.6 * len(str(d["text"]).split()) else None
        (made.append((name, str(d["text"]).strip())) if d else dropped.append(name))
    lines = ["The strongest passages" + (", with their times:" if timed else ":")] + [f"- {_clock(x['start']) + ' ' if timed else ''}({x['kind']}) \"{' '.join(x['text'].split())[:180]}\"" for x in strong[:6]]
    if not made:
        return "\n".join(lines + ["My language model gave nothing I could check against your words, so I wrote no posts. These passages are where I would begin."]), {"passages": strong[:6], "pieces": []}
    out = new("orpheus", f"{p.stem} posts.md")
    out.write_text(f"# Posts from {p.name}\n\n" + "\n\n".join(f"## {n}\n\n{t}" for n, t in made) + "\n\n## What they rest on\n\n" + "\n".join(f"- {_clock(x['start'])} {x['text']}" for x in strong[:8]) + "\n", encoding="utf-8")
    lines += [f"{made[0][0]}:", made[0][1], f"{plural(len(made), 'piece')} ({listed([n.lower() for n, _ in made])}) in {out}."]
    if len(want) < len(PIECES):
        lines.append(f"There was enough for {len(want)} good pieces, so I didn't stretch it to five.")
    if dropped:
        lines.append(f"Left out, because it came back with things you didn't say: {listed([d.lower() for d in dropped])}.")
    if voice["samples"] < _ENOUGH_STYLE:
        lines.append(f"I know your writing from {plural(int(voice['samples']), 'text')}; from {_ENOUGH_STYLE} on it sounds like you. Say \"learn my style\" with more of them.")
    lines.append("I checked every sentence against the recording by its words. Nothing is published; read them first.")
    return "\n".join(lines), {"file": str(out), "pieces": [{"name": n, "text": t} for n, t in made], "passages": strong[:6], "dropped": dropped}
