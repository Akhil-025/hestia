"""
modules/dionysus/play_skills.py

Games to play with Hestia in the chat or by voice, and the small deciders: dice, coins, teams, Secret Santa. While a game is
open its short answers ("a", "7", "rock") belong to it; twenty minutes later, or after "stop the game", they no longer do.
"""
from __future__ import annotations

import random
import re
import secrets
import time
from datetime import date
from typing import Any, Optional

from core.book import book
from core.local_files import new
from core.skills import Skills, listed, plural
from modules.dionysus import bank

SKILLS = Skills("dionysus")
_RND = random.SystemRandom()
_GAME: dict[str, Any] = {}                                       # the open game; "at" is when it was last touched
_TITLES = {"hangman": "Hangman", "words": "Five letters", "number": "Guess the number", "noughts": "Noughts and crosses", "rps": "Rock, paper, scissors", "riddle": "Riddles", "emoji": "Emoji films", "trivia": "Trivia"}
_KINDS = (("hangman", r"hangman"), ("words", r"five[- ]letters?|5[- ]letters?|guess (?:the|a) word|words?(?: (?:guess(?:ing)?|game|puzzle))?"), ("number", r"guess (?:the|a|my) number|numbers?(?: (?:guess(?:ing)?|game))?|higher or lower"), ("noughts", r"noughts and crosses|tic[- ]?tac[- ]?toe|xs? and os?"), ("rps", r"rock,? paper,?(?: and)? scissors|stone,? paper,?(?: and)? scissors"), ("riddle", r"riddles?|brain ?teasers?|paheli"), ("emoji", r"emojis?(?: (?:films?|movies?|quiz|game))?|guess the (?:film|movie)(?: from emojis?)?"), ("trivia", r"trivia|(?:fun |general knowledge |gk |pub )quiz|quiz show"))
_NOT_ANSWERS = re.compile(r"(?:hi|hello|hey|thanks?|thank you|yes|no|ok|okay|stop|help|undo|status|repeat|cancel|good (?:morning|night|evening)|lights?.*|next|back|pause|resume|continue|louder|quieter|mute)", re.I)


def _on() -> bool:
    """Whether a game is open.

    Returns:
        bool: True for twenty minutes after the last move.
    """
    return bool(_GAME.get("kind")) and time.time() - _GAME.get("at", 0) < 1200


def _mine(m: dict) -> bool:
    """Whether some words are a move of the open game.

    Args:
        m (dict): ``a`` holds them.

    Returns:
        bool: True if so.
    """
    if not _on():
        return False
    a, k = (m.get("a") or "").strip().lower(), _GAME["kind"]
    if not a:
        return True
    if k == "hangman":
        return bool(re.fullmatch(r"[a-z]", a)) or re.sub(r"[^a-z]", "", a) == re.sub(r"[^a-z]", "", _GAME["word"])
    if k == "words":
        return bool(re.fullmatch(r"[a-z]{5}", a)) and not _NOT_ANSWERS.fullmatch(a)
    if k in ("number", "noughts"):
        return bool(re.fullmatch(r"\d{1,3}", a))
    if k == "rps":
        return bool(re.fullmatch(r"rock|stone|paper|scissors?", a))
    if k == "trivia":
        return bool(re.fullmatch(r"[a-d]", a)) or a in [o.lower() for o in _GAME["row"]["options"]]
    return bool(re.search(_GAME["rx"], a, re.I) or re.match(r"(?:is it|it'?s|it is|my answer is|answer:?|a|an|the|your) ", a)) or " " not in a and len(a) > 2 and not _NOT_ANSWERS.fullmatch(a)


def _score(won: bool) -> str:
    """Keep the result of a finished game.

    Args:
        won (bool): Whether you won.

    Returns:
        str: How often you have won it so far.
    """
    b, k = book("dionysus"), _GAME["kind"]
    old = b.one("score", k) or {"won": 0, "played": 0, "row": 0, "best": 0}
    row = old["row"] + 1 if won else 0
    b.put("score", k, won=old["won"] + won, played=old["played"] + 1, row=row, best=max(old["best"], row))
    _GAME.clear()
    return f" That's {old['won'] + won} of {old['played'] + 1} won" + (f", {row} in a row." if row > 1 else ".")


def _gallows() -> str:
    """The word so far.

    Returns:
        str: Letters, gaps and what is left.
    """
    shown = " ".join(c if c in _GAME["got"] or not c.isalpha() else "_" for c in _GAME["word"]).replace("   ", "  /  ")
    bad = [c for c in _GAME["got"] if c not in _GAME["word"]]
    return f"{shown}\n{plural(7 - len(bad), 'miss', 'misses')} left" + (f"; not in it: {', '.join(bad)}" if bad else "")


def marks(guess: str, word: str) -> str:
    """How a guess fits: a letter in the right place, somewhere else, or not at all.

    Args:
        guess (str): Five letters.
        word (str): The secret word.

    Returns:
        str: Five squares.
    """
    out, rest = ["⬛"] * 5, []
    for i, (g, w) in enumerate(zip(guess, word)):
        if g == w:
            out[i] = "🟩"
        else:
            rest.append(w)
    for i, g in enumerate(guess):
        if out[i] == "⬛" and g in rest:
            out[i] = "🟨"
            rest.remove(g)
    return "".join(out)


_LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


def winner(b: str) -> str:
    """Who has three in a row.

    Args:
        b (str): Nine places: X, O or a space.

    Returns:
        str: ``X``, ``O``, ``-`` for a draw, or "".
    """
    for x, y, z in _LINES:
        if b[x] != " " and b[x] == b[y] == b[z]:
            return b[x]
    return "" if " " in b else "-"


def best(b: str, me: str = "O") -> tuple[int, int]:
    """The best move, found by looking at every game that can follow.

    Args:
        b (str): The board, with ``me`` to move.
        me (str): Whose turn it is. Defaults to ``'O'``.

    Returns:
        tuple[int, int]: 1, 0 or -1 for a win, a draw or a loss, and the place.
    """
    top, other = (-2, -1), "X" if me == "O" else "O"
    for i in (4, 0, 2, 6, 8, 1, 3, 5, 7):
        if b[i] == " ":
            n = b[:i] + me + b[i + 1:]
            w = winner(n)
            v = 1 if w == me else 0 if w == "-" else -best(n, other)[0]
            if v > top[0]:
                top = (v, i)
    return top


def _board(b: str) -> str:
    """The board with numbers in the free places.

    Args:
        b (str): Nine places.

    Returns:
        str: Three lines.
    """
    return "\n".join(" | ".join(b[i] if b[i] != " " else str(i + 1) for i in range(r, r + 3)) for r in (0, 3, 6))


def _ask() -> str:
    """The next riddle, emoji film or question.

    Returns:
        str: The words.
    """
    k = _GAME["kind"]
    if k == "trivia":
        row = _GAME["row"] = _GAME["rows"][_GAME["n"]]
        return f"{_GAME['n'] + 1} of {len(_GAME['rows'])}. {row['q']}\n" + "\n".join(f"{'ABCD'[i]}. {o}" for i, o in enumerate(row["options"]))
    q, a, rx = _GAME["rows"][_GAME["n"]]
    _GAME.update(answer=a, rx=rx, tries=0)
    return q if k == "riddle" else f"Which film is this? {q}"


@SKILLS.add("dionysus_game_move", r"(?P<stop>(?:stop|end|quit|leave|exit|finish)(?: (?:the |this |playing(?: the)? ?)?game)?|stop playing|i give up on (?:the|this) game)", r"(?P<up>(?:i )?give up|(?:tell me|what is|what's|reveal) the answer|no idea|i don'?t know|skip(?: it| this)?|next (?:one|question|riddle|film))", r"(?P<hint>(?:give me )?(?:a |another )?(?:hint|clue)(?: please)?)", r"(?P<show>show (?:me )?the (?:board|game|word))", r"(?P<a>[\w' .,!:&-]{1,40})", check=_mine)
def game_move(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """A move in the open game.

    Say, for example: "give me a hint".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``a`` is the move; or ``stop``, ``up`` (give up), ``hint``, ``show``.

    Returns:
        tuple[str, dict]: How it goes on.

    Raises:
        ValueError: When no game is open, or the move isn't possible.
    """
    if not _on():
        raise ValueError("No game is open. Say \"let's play hangman\", or \"what can we play\"")
    k, a = _GAME["kind"], (m.get("a") or "").strip().lower()
    _GAME["at"] = time.time()
    if m.get("stop"):
        points = _GAME.get("points")
        _GAME.clear()
        return "Game over" + (f", with {plural(points, 'point')}" if points else "") + ". That was fun.", {"game": k, "over": True}
    if k == "hangman":
        word = _GAME["word"]
        if m.get("up"):
            return f"It was \"{word}\"." + _score(False), {"game": k, "over": True}
        if m.get("hint"):
            a = _RND.choice(sorted({c for c in word if c.isalpha()} - set(_GAME["got"])))
        if m.get("show"):
            return _gallows(), {"game": k}
        if len(a) > 1:
            _GAME["got"] += [c for c in word if c.isalpha() and c not in _GAME["got"]]
        elif a in _GAME["got"]:
            return f"You had {a.upper()} already.\n{_gallows()}", {"game": k}
        else:
            _GAME["got"].append(a)
        if all(c in _GAME["got"] for c in word if c.isalpha()):
            return f"Yes, \"{word}\"!" + _score(True), {"game": k, "over": True, "won": True}
        if sum(c not in word for c in _GAME["got"]) >= 7:
            return f"That was the last one. It was \"{word}\"." + _score(False), {"game": k, "over": True}
        return (f"{a.upper()} is in it.\n" if a in word else f"No {a.upper()}.\n") + _gallows(), {"game": k}
    if k == "words":
        word, rows = _GAME["word"], _GAME["rows"]
        if m.get("up"):
            return f"It was \"{word}\"." + _score(False), {"game": k, "over": True}
        if m.get("hint"):
            return f"The word begins with {word[0].upper()} and has {plural(sum(c in 'aeiou' for c in word), 'vowel')}.", {"game": k}
        if a:
            rows.append((a, marks(a, word)))
        shown = "\n".join(f"{s} {' '.join(g.upper())}" for g, s in rows)
        if a == word:
            return f"{shown}\nFound in {len(rows)}!" + _score(True), {"game": k, "over": True, "won": True}
        if len(rows) >= 6:
            return f"{shown}\nIt was \"{word}\"." + _score(False), {"game": k, "over": True}
        return (shown + "\n" if shown else "") + f"{plural(6 - len(rows), 'try', 'tries')} left.", {"game": k}
    if k == "number":
        n = _GAME["word"]
        if m.get("up"):
            return f"It was {n}." + _score(False), {"game": k, "over": True}
        if m.get("hint") or m.get("show") or not a.isdigit():
            return f"It is {'even' if n % 2 == 0 else 'odd'}, from 1 to 100.", {"game": k}
        _GAME["tries"] += 1
        if int(a) == n:
            t = _GAME["tries"]
            return f"{n} it is, in {plural(t, 'try', 'tries')}" + (": well searched!" if t <= 7 else ". By halving you never need more than 7.") + _score(t <= 7), {"game": k, "over": True, "won": True}
        return "Higher." if int(a) < n else "Lower.", {"game": k}
    if k == "noughts":
        b = _GAME["board"]
        if m.get("up"):
            return "Good game." + _score(False), {"game": k, "over": True}
        if m.get("hint"):
            return f"I would take {best(b, 'X')[1] + 1}.", {"game": k}
        if m.get("show"):
            return _board(b), {"game": k}
        i = int(a) - 1 if a.isdigit() else -1
        if not 0 <= i < 9 or b[i] != " ":
            raise ValueError("Take a free place, 1 to 9")
        b = b[:i] + "X" + b[i + 1:]
        if not winner(b):
            j = best(b)[1]
            b = b[:j] + "O" + b[j + 1:]
        _GAME["board"] = b
        w = winner(b)
        if w:
            return f"{_board(b)}\n" + {"X": "You win! That shouldn't be possible.", "O": "Three in a row for me.", "-": "A draw. Against me that is as good as it gets."}[w] + _score(w == "X"), {"game": k, "over": True}
        return _board(b), {"game": k}
    if k == "rps":
        mine = _RND.choice(("rock", "paper", "scissors"))
        you = {"stone": "rock", "scissor": "scissors"}.get(a, a)
        if you not in ("rock", "paper", "scissors"):
            return "Say rock, paper or scissors.", {"game": k}
        d = (("rock", "paper", "scissors").index(you) - ("rock", "paper", "scissors").index(mine)) % 3
        if d:
            _GAME["you" if d == 1 else "me"] += 1
        words = f"I had {mine}. " + ("The same." if not d else "Your point." if d == 1 else "My point.") + f" {_GAME['you']} to {_GAME['me']}."
        if max(_GAME["you"], _GAME["me"]) >= 3:
            return words + (" You win the match!" if _GAME["you"] > _GAME["me"] else " I win the match.") + _score(_GAME["you"] > _GAME["me"]), {"game": k, "over": True}
        return words + " Again?", {"game": k}
    # riddles, emoji films and trivia go on until the rows are used up
    if m.get("show"):
        return _ask(), {"game": k}
    if k == "trivia":
        row = _GAME["row"]
        if m.get("hint"):
            wrong = _RND.choice([i for i in range(len(row["options"])) if i != row["right"]])
            return f"It isn't {'ABCD'[wrong]}.", {"game": k}
        pick = "abcd".find(a) if len(a) == 1 else next((i for i, o in enumerate(row["options"]) if o.lower() == a), -1)
        hit = pick == row["right"]
        said = "Right!" if hit else f"It is {'ABCD'[row['right']]}, {row['options'][row['right']]}."
    else:
        hit = bool(a and re.search(_GAME["rx"], a, re.I))
        if m.get("hint"):
            w = _GAME["answer"]
            return f"It begins with {re.sub(r'^(?:an?|your|the) ', '', w)[0].upper()} and has {plural(len(re.sub(r'^(?:an?|your|the) ', '', w).split()), 'word')}.", {"game": k}
        if not hit and not m.get("up"):
            _GAME["tries"] += 1
            if _GAME["tries"] < 3:
                return "No. Try again, or say \"hint\" or \"I give up\".", {"game": k}
        said = f"Yes, {_GAME['answer']}!" if hit else f"It is {_GAME['answer']}."
    _GAME["points"] += hit
    _GAME["n"] += 1
    if _GAME["n"] >= len(_GAME["rows"]):
        p, n = _GAME["points"], len(_GAME["rows"])
        return f"{said}\nThat was the last one: {p} of {n}." + _score(p * 2 >= n), {"game": k, "over": True, "points": p}
    return f"{said}\n\n{_ask()}", {"game": k, "right": hit}


def _kind(words: str) -> str:
    """The game some words name.

    Args:
        words (str): The words.

    Returns:
        str: Of ``_TITLES``, or "".
    """
    return next((k for k, rx in _KINDS if re.search(rx, words, re.I)), "")


@SKILLS.add("dionysus_play", r"(?:let'?s |i want to |can we |shall we |start |i'd like to )?(?:play |start )?(?:a (?:game|round) of |a |an |some |the )?(?P<g>[\w ,-]+?)(?: (?:game|with me|with you|now))*(?: (?:about|on) (?P<s>[\w ]+))?", r"(?:let'?s )?play a (?P<g3>quiz)(?: (?:about|on) (?P<s2>[\w ]+))?", r"(?:tell|give|ask) me (?:a |another |some )?(?P<g2>riddles?|brain ?teasers?|paheli)", r"(?:what (?:games )?can we play|which games (?:do you know|can we play)|(?:let'?s |can we )?play (?:a |some )?(?P<any>games?)(?: with me)?|i want to play(?: a game| something)?)",
            check=lambda m: "any" in m or "g3" in m or not (m.get("g") or m.get("g2")) or any(re.fullmatch(rx, m.get("g") or m.get("g2") or "", re.I) for _, rx in _KINDS))
def play(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Start a game in the chat.

    Say, for example: "let's play hangman".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``g`` is the game, ``s`` the subject of a quiz.

    Returns:
        tuple[str, dict]: The first question, or what can be played.
    """
    k = "trivia" if m.get("g3") else _kind(m.get("g") or m.get("g2") or text)
    subject = m.get("s") or m.get("s2") or ""
    if not k:
        return ("With me, right here: " + listed([t.lower() for t in _TITLES.values()]) + ".\nWith friends in one room: truth or dare, never have I ever, would you rather, charades.\n"
                "On everybody's phone with the big screen: say \"open the party room\" for a quiz, name that tune, draw and guess, impostor, bluff, mafia, tambola and more."), {"games": list(_TITLES)}
    _GAME.clear()
    _GAME.update(kind=k, at=time.time())
    if k == "hangman":
        _GAME.update(word=_RND.choice(bank.HANG), got=[])
        return f"Hangman. Say a letter, or the whole word.\n{_gallows()}", {"game": k}
    if k == "words":
        _GAME.update(word=_RND.choice(bank.WORDS), rows=[])
        return "I have a word of five letters. You have six tries. 🟩 is the right place, 🟨 another place.", {"game": k}
    if k == "number":
        _GAME.update(word=_RND.randint(1, 100), tries=0)
        return "I'm thinking of a number from 1 to 100. Your guess? Seven tries or fewer count as a win.", {"game": k}
    if k == "noughts":
        _GAME.update(board=" " * 9)
        return f"You are X and begin. Say a number.\n{_board(_GAME['board'])}", {"game": k}
    if k == "rps":
        _GAME.update(you=0, me=0)
        return "First to three. I have chosen: rock, paper or scissors?", {"game": k}
    s = bank.subject_of(subject)
    rows: Any = trivia(subject, 7) if k == "trivia" else _RND.sample(bank.RIDDLES if k == "riddle" else bank.EMOJI, 7)
    _GAME.update(rows=rows, n=0, points=0)
    if k == "riddle" and re.search(r"\b(?:a|one|another) (?:riddle|brain|paheli)", text, re.I):
        _GAME["rows"] = rows[:1]
    return _ask(), {"game": k, "subject": s}


#: Our subjects as Open Trivia numbers them.
_CATEGORY = {"science": 17, "nature": 27, "world": 22, "art": 25, "music": 12, "sport": 21, "games": 16, "history": 23, "tech": 18, "film": 11}


def trivia(words: str = "", n: int = 10) -> list[dict]:
    """Quiz questions: from Open Trivia when it answers, else from the built-in ones.

    Args:
        words (str): The subject as you said it. Defaults to ``''``.
        n (int): How many. Defaults to ``10``.

    Returns:
        list[dict]: As ``bank.quiz``.
    """
    from urllib.parse import unquote

    from core import api_hub as hub
    from core.free_apis import FreeAPIError
    s = bank.subject_of(words)
    if s in ("india", "food"):                                    # these are only in the built-in ones
        return bank.quiz(s, n, _RND)
    try:
        got = hub.get("opentdb", "https://opentdb.com/api.php", {"amount": n, "type": "multiple", "encode": "url3986", **({"category": _CATEGORY[s]} if s else {"difficulty": "easy"})}, ttl=0) or {}
        out = []
        for r in got.get("results") or []:
            right = unquote(r["correct_answer"])
            options = [right, *(unquote(x) for x in r["incorrect_answers"][:3])]
            _RND.shuffle(options)
            out.append({"q": unquote(r["question"]), "options": options, "right": options.index(right)})
        if len(out) >= min(n, 5):
            return out
    except (FreeAPIError, KeyError, TypeError, AttributeError):
        pass
    return bank.quiz(s, n, _RND)


@SKILLS.add("dionysus_game_scores", r"(?:show |what are )?my game (?:scores?|results?|record|wins)", r"how (?:often|many times|many games) (?:have i|did i) (?:beaten?|won)(?: against)?(?: you)?")
def game_scores(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """How often you have won which game.

    Say, for example: "my game scores".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The list.

    Raises:
        ValueError: When nothing was played.
    """
    rows = book("dionysus").all("score")
    if not rows:
        raise ValueError("We haven't finished a game yet. Say \"let's play hangman\"")
    return "\n".join(f"- {_TITLES.get(r['name'], r['name'])}: {r['won']} of {r['played']} won" + (f", best row {r['best']}" if r["best"] > 1 else "") for r in rows), {"scores": [{k: r[k] for k in ("name", "won", "played", "best")} for r in rows]}


# -- chance ----------------------------------------------------------------------------------------------------------------

@SKILLS.add("dionysus_roll", r"(?:roll|throw)(?: me)? (?:a |the |an? |some )?(?P<d>(?:\d{0,3}d\d{1,4}(?: ?[+-] ?\d{1,4})?)|(?:(?:\d{1,2}|one|two|three|four|five|six) )?(?:die|dice)|(?:\d{1,4})[- ]sided (?:die|dice))", r"(?:flip|toss|throw)(?: me)? (?:a |the )?(?P<coin>coin)|(?P<coin2>heads or tails)", r"(?:draw|pick|deal)(?: me)? (?:(?P<c>\d{1,2}|a|an|one|two|three|four|five|six|seven) )?(?:random )?cards?(?: from (?:the|a) (?:deck|pack))?", r"(?:pick|give me|choose) a (?:random )?number (?:from|between) (?P<lo>-?\d{1,9}) (?:to|and) (?P<hi>-?\d{1,9})", r"(?:ask the )?magic (?:8|eight)[- ]ball(?:[,:]? (?P<ball>.+))?")
def roll(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Dice, a coin, cards, a number, or the magic ball; drawn with the computer's own randomness.

    Say, for example: "roll 2d6+3".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``d`` dice such as ``2d6+3``, ``c`` how many cards, ``lo`` and ``hi``.

    Returns:
        tuple[str, dict]: What came.

    Raises:
        ValueError: With impossible dice or cards.
    """
    low = text.lower()
    words = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
    if m.get("coin") or m.get("coin2") or "coin" in low:
        side = _RND.choice(("Heads", "Tails"))
        return f"{side}.", {"result": side.lower()}
    if m.get("lo"):
        lo, hi = sorted((int(m["lo"]), int(m["hi"])))
        n = _RND.randint(lo, hi)
        return f"{n}.", {"result": n}
    if "ball" in low:
        a = _RND.choice(("Without a doubt.", "Yes, but wear better shoes.", "Ask again after a snack.", "The signs say no.", "Only if a friend comes along.", "Very likely.", "Don't count on it.", "It is written, but in bad handwriting.", "Yes.", "No.", "You already know the answer."))
        return f"{a} (That was chance, not advice.)", {"result": a}
    if "card" in low:
        n = words.get((m.get("c") or "a").lower()) or int(m.get("c") or 1)
        if not 1 <= n <= 52:
            raise ValueError("A pack has 52 cards")
        got = _RND.sample([f"{r}{s}" for s in "♠♥♦♣" for r in ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")], n)
        return " ".join(got), {"cards": got}
    d = (m.get("d") or low).replace(" ", "")
    x = re.search(r"(\d{0,3})d(\d{1,4})([+-]\d{1,4})?", d)
    if x:
        n, sides, plus = int(x[1] or 1), int(x[2]), int(x[3] or 0)
    else:
        s = re.search(r"(\d+)-?sided", d)
        w = re.match(r"(\d+|one|two|three|four|five|six)", (m.get("d") or "").lower())
        n, sides, plus = (1, int(s[1]), 0) if s else ((words.get(w[1]) or int(w[1])) if w else 1, 6, 0)
    if not 1 <= n <= 100 or sides < 2:
        raise ValueError("Up to 100 dice with at least 2 sides")
    got = [_RND.randint(1, sides) for _ in range(n)]
    total = sum(got) + plus
    parts = " + ".join(map(str, got[:30])) + (" + …" if n > 30 else "") + (f" {'+' if plus > 0 else '-'} {abs(plus)}" if plus else "")
    return f"{total}." if n == 1 and not plus else f"{parts} = {total}", {"dice": got, "total": total}


def names(words: str) -> list[str]:
    """Names or things out of a list in a sentence.

    Args:
        words (str): Such as "Riya, Arjun and Dev".

    Returns:
        list[str]: Each once.
    """
    parts = [x.strip(" .\"'") for x in re.split(r",|;|\n|\s+(?:and|or|&)\s+", words, flags=re.I)]
    return list(dict.fromkeys(p for p in (re.sub(r"^(?:and|or) ", "", p) for p in parts) if p))


@SKILLS.add("dionysus_choose", r"(?:pick|choose|decide)(?: (?:one|for me|one for me|randomly))?(?: (?:from|between|of|out of)|(?<=one)|(?<=me)|(?<=randomly)|:):? (?P<l>.+?(?:,| or | and ).+)", r"(?:pick|choose|decide):? (?P<l4>(?!up\b|a card).+? or .+)", r"(?:spin the wheel|spin a wheel)(?: (?:with|for|of|between))?:? (?P<l2>.+)", r"who (?P<w>pays|goes first|starts|washes up|does the dishes|drives|cooks|gets the last slice)(?: today| tonight)?[:?,]* (?:(?:me|between|of|from) ?:? ?)?(?P<l3>.+?(?:,| or | and ).+)")
def choose(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Let chance choose.

    Say, for example: "pick one: pizza, dosa or momos".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``l`` the things, ``w`` what for.

    Returns:
        tuple[str, dict]: One of them.

    Raises:
        ValueError: With fewer than two.
    """
    rows = names(m.get("l") or m.get("l2") or m.get("l3") or m.get("l4") or "")
    if len(rows) < 2:
        raise ValueError("Give me at least two, such as \"pick one: pizza, dosa, momos\"")
    got = _RND.choice(rows)
    return (f"{got} {m['w'].lower()}." if m.get("w") else f"{got}. If you are disappointed now, you know what you really want."), {"result": got, "from": rows}


@SKILLS.add("dionysus_teams", r"(?:split|divide|put|sort|make)(?: up)? (?P<l>.+?(?:,| and ).+?) (?:into|in|for) (?P<n>\d{1,2}|two|three|four|five) (?:(?P<fair>fair |equal |random )?teams|groups)", r"make (?P<n2>\d{1,2}|two|three|four|five) (?:random |fair )?(?:teams|groups) (?:from|of|with|out of):? (?P<l2>.+)")
def teams(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Split people into teams by chance; a number after a name is how strong they are, and then the teams are balanced.

    Say, for example: "split Riya, Arjun, Dev and Isha into 2 teams".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``l`` the people, ``n`` how many teams.

    Returns:
        tuple[str, dict]: The parts.

    Raises:
        ValueError: With too few people.
    """
    rows = names(m.get("l") or m.get("l2") or "")
    w = (m.get("n") or m.get("n2") or "2").lower()
    n = {"two": 2, "three": 3, "four": 4, "five": 5}.get(w) or int(w)
    if n < 2 or len(rows) < n:
        raise ValueError(f"{plural(len(rows), 'person', 'people')} can't make {plural(n, 'team')}")
    strong = {}
    for i, r in enumerate(rows):
        x = re.fullmatch(r"(.+?)\s+(\d{1,2})", r)
        rows[i] = x[1] if x else r
        if x:
            strong[x[1]] = int(x[2])
    _RND.shuffle(rows)
    rows.sort(key=lambda r: -strong.get(r, 0))
    out: list[list[str]] = [[] for _ in range(n)]
    most = -(-len(rows) // n)
    for r in rows:
        min((t for t in out if len(t) < most), key=lambda t: (sum(strong.get(x, 0) for x in t) if strong else len(t), len(t))).append(r)
    tell = "\n".join(f"- Team {i + 1}: {listed(t)}" + (f" ({sum(strong.get(x, 0) for x in t)})" if strong else "") for i, t in enumerate(out))
    return tell, {"teams": out}


def santa(people: list[str], apart: list[tuple[str, str]], rnd: Optional[random.Random] = None) -> dict[str, str]:
    """Who gives to whom: nobody to themselves, and not to those they are kept apart from.

    Args:
        people (list[str]): The names.
        apart (list[tuple[str, str]]): Pairs that don't draw each other.
        rnd (Optional[random.Random]): For repeatable tests. Optional.

    Returns:
        dict[str, str]: Giver -> receiver.

    Raises:
        ValueError: When it can't be done.
    """
    rnd = rnd or _RND
    no = {(a.lower(), b.lower()) for x, y in apart for a, b in ((x, y), (y, x))}
    for _ in range(3000):
        to = people[:]
        rnd.shuffle(to)
        if all(a != b and (a.lower(), b.lower()) not in no for a, b in zip(people, to)):
            return dict(zip(people, to))
    raise ValueError("With those pairs kept apart nobody can be drawn")


@SKILLS.add("dionysus_secret_santa", r"(?:do |draw |make |organi[sz]e |run |start )?(?:a |the |our )?(?:secret santa|kris kringle|chris(?:t)?ma child)(?: draw)?(?: (?:for|with|between|among):?)? (?P<l>.+?)(?:[,;.]? (?:but )?(?:not|keep|without) (?P<no>.+?)(?: (?:together|apart|to each other))?)?(?:[,;]? (?:with )?(?:a )?(?:budget|limit)(?: of)? (?:₹|rs\.? ?)?(?P<b>\d+)(?: rupees)?)?")
def secret_santa(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Draw names for presents. Each result goes into a file of its own, and I don't show them.

    Say, for example: "draw secret santa for Riya, Arjun and Dev".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``l`` the people, ``no`` pairs to keep apart ("Riya and Arjun"), ``b`` the budget.

    Returns:
        tuple[str, dict]: Where the files are; never who drew whom.

    Raises:
        ValueError: With fewer than three people.
    """
    people = names(m.get("l") or "")
    if len(people) < 3:
        raise ValueError("Secret Santa needs at least three names, such as \"draw secret santa for Riya, Arjun and Dev\"")
    pairs = [tuple(p.strip() for p in re.split(r" (?:and|with|&) ", x, maxsplit=1)) for x in re.split(r",|;| or ", m.get("no") or "") if re.search(r" (?:and|with|&) ", x)]
    drawn = santa(people, [(p[0], p[1]) for p in pairs])
    files = []
    budget = f"\nThe limit is {int(m['b'])} rupees." if m.get("b") else ""
    mark = secrets.token_hex(2)
    for giver, to in drawn.items():
        p = new("dionysus", f"secret santa {mark} for {giver}.txt")
        p.write_text(f"Dear {giver},\n\nyou are the Secret Santa of:\n{chr(10) * 12}{to}\n{budget}\n\nTell nobody!\n", encoding="utf-8")
        files.append(str(p))
    return f"Drawn. {plural(len(files), 'file')} in {p.parent}, one for each person, with the name far down so that you don't see it by accident. Send each to its owner without opening it. I keep no list.", {"files": files, "people": people}


# -- prompts for a round of people -------------------------------------------------------------------------------------------

_seen: dict[str, list] = {}


def fresh(kind: str, rows: Any) -> Any:
    """Something that hasn't come yet; when all have, they begin again.

    Args:
        kind (str): The pile.
        rows (Any): All of it.

    Returns:
        Any: One.
    """
    left = _seen.get(kind) or []
    if not left:
        left = _seen[kind] = _RND.sample(list(rows), len(rows))
    return left.pop()


@SKILLS.add("dionysus_party_prompt", r"(?:let'?s play |play |give me |tell me |start |ask me |another |one more |next )*(?:a |an |some |round of |game of )*(?:(?P<s2>bollywood|hollywood) )?(?P<k>truth or dare|truth|dare|never have i ever|(?:would you )?rather|most likely to|ice ?breakers?|tongue twisters?|(?:dumb )?charades(?: (?:film|movie|title|word)s?)?|pictionary(?: word)?|(?:something|a word) to draw|taboo word)(?: (?:question|prompt|sentence|round|one))?(?: (?:from|with|in) (?P<s>\w+)(?: (?:films|movies))?)?(?: please)?", r"teach me a (?P<m>magic trick)|(?:show me |give me )?a (?P<m2>magic trick)", r"(?:give me |tell me |suggest )?(?:a |some )?(?:harmless |funny |good |safe )*(?P<p>prank)s?(?: (?:idea|for .+))?")
def party_prompt(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """A question, a dare, a film to mime, a trick: something for the round, never the same twice until all have come.

    Say, for example: "truth or dare".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``k`` is which; ``s`` bollywood, hollywood or actions for charades.

    Returns:
        tuple[str, dict]: One.
    """
    k = (m.get("k") or m.get("m") or m.get("m2") or m.get("p") or text).lower()
    if "magic" in k:
        name, need, how = fresh("magic", bank.MAGIC)
        return f"{name}. You need: {need}.\n{how}", {"kind": "magic"}
    if "prank" in k:
        return fresh("prank", bank.PRANKS) + "\nA good prank is one that they laugh at too, and you clean up afterwards.", {"kind": "prank"}
    if "charade" in k:
        s = next((x for x in bank.CHARADES if x[:4] in f"{m.get('s') or m.get('s2') or ''} {text}".lower()), _RND.choice(("bollywood", "hollywood")))
        return f"Only for the one who acts: {fresh('charades ' + s, bank.CHARADES[s])}", {"kind": "charades", "pile": s}
    if re.search(r"draw|pictionary|taboo", k):
        return f"Only for the one who draws: {fresh('draw', bank.DRAW)}", {"kind": "draw"}
    if "rather" in k:
        a, b = fresh("rather", bank.RATHER)
        return f"Would you rather {a}, or {b}?", {"kind": "rather"}
    if "never" in k:
        return f"Never have I ever {fresh('never', bank.NEVER)}.", {"kind": "never"}
    if "likely" in k:
        return f"Who is most likely to {fresh('likely', bank.LIKELY)}?", {"kind": "likely"}
    if "ice" in k:
        return fresh("ice", bank.ICE), {"kind": "icebreaker"}
    if "twister" in k:
        return f"Three times, fast: {fresh('twister', bank.TWISTERS)}", {"kind": "twister"}
    if k == "truth or dare":
        return f"Truth: {fresh('truth', bank.TRUTHS)}\nOr dare: {fresh('dare', bank.DARES)}\nAnybody may pass, always.", {"kind": "truth or dare"}
    return (f"Dare: {fresh('dare', bank.DARES)}", {"kind": "dare"}) if "dare" in k else (fresh("truth", bank.TRUTHS), {"kind": "truth"})


@SKILLS.add("dionysus_scavenger_hunt", r"(?:make|create|give me|plan|start)?(?: me)? ?(?:a |an )?(?:photo )?(?:scavenger|treasure) hunt(?: (?:with|of|for) (?P<n>\d{1,2})(?: (?:things|items|clues|kids|people))?)?(?: .*)?")
def scavenger_hunt(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """A list of things to find or to photograph, with points.

    Say, for example: "make a scavenger hunt".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``n`` how many.

    Returns:
        tuple[str, dict]: The list.
    """
    n = max(3, min(len(bank.HUNT), int(m.get("n") or 8)))
    rows = _RND.sample(bank.HUNT, n)
    points = [_RND.choice((1, 1, 2, 2, 3)) for _ in rows]
    return f"{n} things, 30 minutes, teams of two or three. A photo counts as proof:\n" + "\n".join(f"- {r} ({plural(p, 'point')})" for r, p in zip(rows, points)) + "\nStay on ground where you are allowed, and near a road take turns looking.", {"items": rows, "points": points}


# -- what you want to do, and what you did -------------------------------------------------------------------------------------

@SKILLS.add("dionysus_bucket_list", r"(?:add|put) (?P<a>.+?) (?:to|on) my bucket ?list", r"(?:show|what is on|what's on|read)(?: me)? my bucket ?list|my bucket ?list", r"(?:tick off|cross off|mark|remove) (?P<d>.+?) (?:from|off|on) my bucket ?list(?: as done)?", r"(?:pick|suggest|choose) (?:something|one|anything) from my bucket ?list(?P<one>)?")
def bucket_list(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Things to do once in your life.

    Say, for example: "add skydiving to my bucket list".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``a`` to add, ``d`` done.

    Returns:
        tuple[str, dict]: Things to do once in your life.

    Raises:
        ValueError: When it isn't on the list.
    """
    b = book("dionysus")
    if m.get("a"):
        if b.all("bucket", m["a"]):
            return f"\"{m['a']}\" is on it already.", {}
        b.add("bucket", m["a"], done="")
        return f"\"{m['a'][0].upper() + m['a'][1:]}\" is on your bucket list ({plural(len(b.all('bucket', done='')), 'thing')}).", {"added": m["a"]}
    if m.get("d"):
        r = b.one("bucket", m["d"])
        if not r:
            raise ValueError(f"\"{m['d']}\" isn't on your bucket list")
        b.change(r["id"], done=date.today().isoformat())
        return f"Done: {r['name']}! Say \"fun diary: …\" to keep how it was.", {"done": r["name"]}
    rows = b.all("bucket")
    left = [r["name"] for r in rows if not r["done"]]
    if not rows:
        raise ValueError("Your bucket list is empty. Say \"add skydiving to my bucket list\"")
    if re.match(r"(?:pick|suggest|choose)", text.strip(), re.I) and left:
        return f"{_RND.choice(left)}. What is the first small step?", {}
    done = [f"{r['name']} ({r['done']})" for r in rows if r["done"]]
    return "\n".join([*(f"- {x}" for x in left), *([f"Done: {', '.join(done)}"] if done else [])]), {"open": left}


@SKILLS.add("dionysus_fun_diary", r"(?:add to my |write in my |my )?fun diary[:,]? (?P<t>.+)", r"(?:show|read)(?: me)? (?:my )?fun diary", r"(?:show me |how was |make )?my year (?:in|of) fun(?: (?P<y>20\d\d))?|my fun year(?: (?P<y2>20\d\d))?")
def fun_diary(di: Any, text: str, m: dict) -> tuple[str, dict]:
    """Keep good moments in a line, and look back at the year.

    Say, for example: "my year in fun".

    Args:
        di (Any): Dionysus.
        text (str): The request.
        m (dict): ``t`` the moment, ``y`` a year.

    Returns:
        tuple[str, dict]: The moments, or the year.

    Raises:
        ValueError: When there is nothing yet.
    """
    b = book("dionysus")
    if m.get("t") and not re.match(r"(?:show|read)\b", text.strip(), re.I):
        b.add("moment", "", day=date.today().isoformat(), text=m["t"][:500])
        return "Kept. \"My year in fun\" shows them all.", {}
    if not re.search(r"year", text, re.I):
        rows = b.all("moment")[-15:]
        if not rows:
            raise ValueError("The fun diary is empty. Say \"fun diary: we danced on the roof\"")
        return "\n".join(f"- {r['day']}: {r['text']}" for r in rows), {"moments": len(rows)}
    y = m.get("y") or m.get("y2") or str(date.today().year)
    moments = [r for r in b.all("moment") if r["day"].startswith(y)]
    done = [r["name"] for r in b.all("bucket") if r["done"].startswith(y)]
    parties = [r for r in b.all("party") if str(r.get("day") or "").startswith(y) and r["day"] <= date.today().isoformat()]
    out = [f"{y}:"]
    if parties:
        out.append(f"- {plural(len(parties), 'party', 'parties')}: {listed([p['name'] for p in parties])}")
    if done:
        out.append(f"- From your bucket list: {listed(done)}")
    if moments:
        out += [f"- {r['day']}: {r['text']}" for r in moments]
    if len(out) == 1:
        raise ValueError(f"I know of nothing in {y}. Say \"fun diary: …\" after a good evening")
    games = sum(r["played"] for r in b.all("score"))
    if games:
        out.append(f"- All in all {plural(games, 'game')} against me")
    return "\n".join(out), {"moments": len(moments), "done": done, "parties": len(parties)}
