"""
modules/dionysus/arcade.py

The party room: guests join with their phones, the TV or a laptop shows the game, and this file keeps the rules. It knows
nothing about the web; ``core/party_web.py`` passes on who pressed what.

A room holds names and points and nothing else about anybody. It exists only while it is open, in memory. What a player may
see is decided here (``Game.view``), so that a secret word never reaches the wrong phone.
"""
from __future__ import annotations

import hmac
import random
import re
import secrets
import threading
import time
from collections import Counter
from typing import Any, Callable, Optional

from modules.dionysus import bank

MOST = 40                                                       # players
HOURS = 8                                                       # after that the room closes by itself
_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"
GAMES: dict[str, type["Game"]] = {}


def clean(text: Any, most: int) -> str:
    """Words from a guest, made harmless and short.

    Args:
        text (Any): What was typed.
        most (int): The most letters.

    Returns:
        str: One line without control characters.
    """
    return " ".join("".join(c for c in str(text or "") if c.isprintable()).split())[:most].strip()


class Game:
    """One game. Its phases follow each other when everybody has answered or the time is over."""

    key, title, least, how = "", "", 1, ""

    def __init__(self, room: "Room", options: dict) -> None:
        """Prepare it.

        Args:
            room (Room): Where it is played.
            options (dict): What the host chose.
        """
        self.room, self.options = room, options
        self.phase, self.until, self.round = "", 0.0, 0
        self.points: Counter = Counter()

    def go(self, phase: str, seconds: float = 0) -> None:
        """Enter a phase.

        Args:
            phase (str): Its name.
            seconds (float): How long; 0 for until the host goes on. Defaults to ``0``.
        """
        self.phase, self.until = phase, self.room.clock() + seconds if seconds else 0.0
        self.room.touch()

    def give(self, pid: str, n: int) -> None:
        """Give points.

        Args:
            pid (str): The player.
            n (int): How many.
        """
        self.points[pid] += n
        self.room.total[pid] += n

    def here(self) -> list[str]:
        """Players who are in the room.

        Returns:
            list[str]: Their ids.
        """
        return list(self.room.players)

    def start(self) -> None:
        """Begin."""
        raise NotImplementedError

    def next(self) -> None:
        """The host goes on, or the time is over."""
        raise NotImplementedError

    def act(self, pid: str, b: dict) -> None:
        """A player pressed something.

        Args:
            pid (str): The player.
            b (dict): What.
        """

    def host(self, b: dict) -> None:
        """The host pressed something besides "next".

        Args:
            b (dict): What.
        """

    def view(self, pid: str) -> dict:
        """What somebody may see.

        Args:
            pid (str): The player; "" for the big screen.

        Returns:
            dict: The parts of the page.
        """
        return {}

    def left(self, pid: str) -> None:
        """A player went.

        Args:
            pid (str): The player.
        """


def game(cls: type[Game]) -> type[Game]:
    """Register a game.

    Say, for example: "let's play hangman".

    Args:
        cls (type[Game]): Its class.

    Returns:
        type[Game]: The same.
    """
    GAMES[cls.key] = cls
    return cls


class Room:
    """A party that people join by phone."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, rnd: Optional[random.Random] = None) -> None:
        """Open a room.

        Args:
            clock (Callable[[], float]): Seconds; for tests. Defaults to ``time.monotonic``.
            rnd (Optional[random.Random]): For repeatable tests. Optional.
        """
        self.clock, self.rnd = clock, rnd or random.SystemRandom()
        self.code = "".join(secrets.choice(_LETTERS) for _ in range(5))
        self.lock = threading.RLock()
        self.players: dict[str, dict] = {}
        self.total: Counter = Counter()
        self.game: Optional[Game] = None
        self.seq, self.opened, self.locked = 1, clock(), False
        self._wrong: dict[str, list[float]] = {}
        self._did: dict[str, list[float]] = {}                   # when each player last pressed something
        self.songs: list[dict] = []                              # wishes for the music, with votes

    def touch(self) -> None:
        """Something changed."""
        self.seq += 1

    @property
    def over(self) -> bool:
        """Whether the room closed by itself.

        Returns:
            bool: True after ``HOURS``.
        """
        return self.clock() - self.opened > HOURS * 3600

    def join(self, code: str, name: str, where: str = "") -> tuple[str, str]:
        """Let somebody in.

        Args:
            code (str): What they typed.
            name (str): Their name.
            where (str): Their address, to slow down guessing. Defaults to ``''``.

        Returns:
            tuple[str, str]: Their id and their key.

        Raises:
            PermissionError: When the code is wrong, or too many wrong ones came.
            ValueError: When the room is full or locked, or the name is empty.
        """
        with self.lock:
            now = self.clock()
            self._wrong = {w: ok for w, ts in self._wrong.items() if (ok := [t for t in ts if now - t < 60])}
            tried = self._wrong.get(where, [])
            if len(tried) >= 8 or sum(map(len, self._wrong.values())) >= 60:
                raise PermissionError("Too many wrong codes. Wait a minute")
            if not hmac.compare_digest(re.sub(r"[^A-Z]", "", str(code).upper()).encode(), self.code.encode()):
                self._wrong[where] = [*tried, now]
                raise PermissionError("That code is wrong. It stands on the big screen")
            if self.locked:
                raise ValueError("The host has locked the room")
            if len(self.players) >= MOST:
                raise ValueError("The room is full")
            name = clean(name, 16)
            if not name:
                raise ValueError("What is your name?")
            names = {p["name"].lower() for p in self.players.values()}
            base, n = name, 2
            while name.lower() in names:
                name, n = f"{base[:13]} {n}", n + 1
            pid, key = secrets.token_hex(4), secrets.token_urlsafe(18)
            self.players[pid] = {"name": name, "key": key, "seen": now}
            self.touch()
            return pid, key

    def who(self, key: str) -> str:
        """The player with a key.

        Args:
            key (str): The name under which it is stored.

        Returns:
            str: Their id, or "".
        """
        for pid, p in self.players.items():
            if key and hmac.compare_digest(p["key"].encode(), key.encode()):
                p["seen"] = self.clock()
                return pid
        return ""

    def leave(self, pid: str) -> None:
        """Somebody goes, or is sent out.

        Args:
            pid (str): The player.
        """
        with self.lock:
            if self.players.pop(pid, None) is not None:
                if self.game:
                    self.game.left(pid)
                self.touch()

    def name(self, pid: str) -> str:
        """A player's name.

        Args:
            pid (str): The player.

        Returns:
            str: The name; "somebody" when they have gone.
        """
        return (self.players.get(pid) or {}).get("name", "somebody")

    def play(self, key: str, options: Optional[dict] = None) -> None:
        """Start a game.

        Args:
            key (str): Of ``GAMES``.
            options (Optional[dict]): What the host chose. Optional.

        Raises:
            ValueError: When it doesn't exist or too few are there.
        """
        with self.lock:
            cls = GAMES.get(key)
            if cls is None:
                raise ValueError("I don't know that game")
            if len(self.players) < cls.least:
                raise ValueError(f"{cls.title} needs at least {cls.least} player{'s' if cls.least > 1 else ''}; {len(self.players)} {'is' if len(self.players) == 1 else 'are'} here")
            g = cls(self, dict(options or {}))
            self.game = g
            g.start()
            self.touch()

    def stop(self) -> None:
        """End the game; the points stay."""
        with self.lock:
            self.game = None
            self.touch()

    def tick(self) -> None:
        """Let the time run out where it has."""
        with self.lock:
            g = self.game
            if g and g.until and self.clock() >= g.until:
                g.until = 0.0
                g.next()
                self.touch()

    def act(self, pid: str, b: dict) -> None:
        """A player pressed something.

        Args:
            pid (str): The player.
            b (dict): What.

        Raises:
            ValueError: When it isn't possible now.
        """
        with self.lock:
            self.tick()
            if pid not in self.players:
                raise ValueError("You are no longer in the room")
            now = self.clock()
            did = self._did[pid] = [t for t in self._did.get(pid, []) if now - t < 5] + [now]
            if len(did) > 80:
                raise ValueError("Slowly")
            if b.get("do") == "song":
                self._song(pid, b)
            elif self.game:
                self.game.act(pid, b)
            self.touch()

    def _song(self, pid: str, b: dict) -> None:
        """Wish for a song, or vote for one.

        Args:
            pid (str): The player.
            b (dict): ``title``, or ``vote`` with its number.

        Raises:
            ValueError: With too many wishes.
        """
        if b.get("vote") is not None:
            s = next((s for s in self.songs if s["id"] == b["vote"]), None)
            if s:
                s["votes"] ^= {pid}
            return
        title = clean(b.get("title"), 80)
        same = next((s for s in self.songs if s["title"].lower() == title.lower()), None)
        if same:
            same["votes"].add(pid)
            return
        if not title or sum(s["by"] == pid for s in self.songs) >= 5 or len(self.songs) >= 200:
            raise ValueError("Up to five open wishes each" if title else "Which song?")
        self.songs.append({"id": max((s["id"] for s in self.songs), default=0) + 1, "title": title, "by": pid, "votes": {pid}})

    def table(self, points: Optional[Counter] = None) -> list[dict]:
        """The points, best first.

        Args:
            points (Optional[Counter]): Of one game; the whole evening when omitted. Optional.

        Returns:
            list[dict]: ``id``, ``name`` and ``points``.
        """
        p = self.total if points is None else points
        return sorted(({"id": i, "name": x["name"], "points": p[i]} for i, x in self.players.items()), key=lambda r: (-r["points"], r["name"].lower()))

    def state(self, pid: str = "", host: bool = False) -> dict:
        """What somebody may see now.

        Args:
            pid (str): The player; "" for the big screen. Defaults to ``''``.
            host (bool): Whether the host asks. Defaults to ``False``.

        Returns:
            dict: The page.
        """
        with self.lock:
            self.tick()
            g = self.game
            out: dict = {"seq": self.seq, "code": self.code, "locked": self.locked, "players": self.table(), "me": {"id": pid, "name": self.name(pid)} if pid else None,
                         "songs": [{"id": s["id"], "title": s["title"], "votes": len(s["votes"]), "mine": pid in s["votes"]} for s in sorted(self.songs, key=lambda s: (-len(s["votes"]), s["id"]))[:40]], "game": None}
            if g:
                out["game"] = {"key": g.key, "title": g.title, "phase": g.phase, "round": g.round, "left": max(0.0, round(g.until - self.clock(), 1)) if g.until else None, "scores": self.table(g.points), **g.view(pid)}
            if host:
                out["games"] = [{"key": k, "title": c.title, "least": c.least, "how": c.how} for k, c in GAMES.items()]
            return out


# -- the games -----------------------------------------------------------------------------------------------------------

@game
class Quiz(Game):
    """Everybody answers on the phone; the faster, the more points."""

    key, title, how = "quiz", "Quiz", "Questions on the big screen, answers on the phones. Fast and right wins."
    seconds = 20

    def start(self) -> None:
        """Take the questions and show the first."""
        self.rows = self.options.get("rows") or bank.quiz(bank.subject_of(str(self.options.get("subject") or "")), int(self.options.get("n") or 10), self.rnd)
        self.next()

    @property
    def rnd(self) -> random.Random:
        """The room's dice.

        Returns:
            random.Random: Them.
        """
        return self.room.rnd

    def next(self) -> None:
        """From the question to the answer, and on to the next question."""
        if self.phase == "ask":
            q = self.rows[self.round - 1]
            for pid, (choice, at) in self.answers.items():
                if choice == q["right"]:
                    self.give(pid, 500 + round(500 * max(0.0, 1 - at / self.seconds)))
            self.go("answer", 7)
        elif self.round >= len(self.rows):
            self.go("end")
        else:
            self.round += 1
            self.answers: dict[str, tuple[int, float]] = {}
            self.began = self.room.clock()
            self.go("ask", self.seconds)

    def act(self, pid: str, b: dict) -> None:
        """Take an answer; the first one counts.

        Args:
            pid (str): The player.
            b (dict): ``choice``.
        """
        c = b.get("choice")
        if self.phase == "ask" and pid not in self.answers and isinstance(c, int) and 0 <= c < len(self.rows[self.round - 1]["options"]):
            self.answers[pid] = (c, self.room.clock() - self.began)
            if len(self.answers) >= len(self.room.players):
                self.next()

    def view(self, pid: str) -> dict:
        """The question; the right answer only afterwards.

        Args:
            pid (str): The player, or "".

        Returns:
            dict: The parts.
        """
        if self.phase == "end":
            return {}
        q = self.rows[self.round - 1]
        out = {"question": q["q"], "options": q["options"], "of": len(self.rows), "answered": len(self.answers), "mine": self.answers[pid][0] if pid in self.answers else None, **({"sound": q["sound"]} if q.get("sound") and not pid else {})}
        if self.phase == "answer":
            out |= {"right": q["right"], "counts": [sum(a[0] == i for a in self.answers.values()) for i in range(len(q["options"]))], **({"note": q["note"]} if q.get("note") else {})}
        return out


@game
class Tune(Quiz):
    """Thirty seconds of a song from Deezer; who sings it, or what is it called?"""

    key, title, how = "tune", "Name that tune", "Half a minute of a song on the big screen; pick its title on the phone. Needs the internet."
    seconds = 25

    def start(self) -> None:
        """Begin with the songs that were looked up.

        Raises:
            ValueError: When there are none.
        """
        if not self.options.get("rows"):
            raise ValueError("I found no songs with a sample. Name another kind of music")
        super().start()


@game
class Vote(Game):
    """Most likely to: everybody points at somebody."""

    key, title, least, how = "likely", "Most likely to", 3, "Who would do it? Everybody votes for somebody in the room."

    def start(self) -> None:
        """Shuffle the sentences."""
        self.rows = self.room.rnd.sample(bank.LIKELY, 10)
        self.next()

    def next(self) -> None:
        """Vote, result, next."""
        if self.phase == "ask":
            top = Counter(self.votes.values()).most_common()
            for pid, _ in [t for t in top if t[1] == top[0][1]] if top else []:
                self.give(pid, 1)
            self.go("answer", 9)
        elif self.round >= len(self.rows):
            self.go("end")
        else:
            self.round += 1
            self.votes: dict[str, str] = {}
            self.go("ask", 30)

    def act(self, pid: str, b: dict) -> None:
        """Take a vote.

        Args:
            pid (str): The player.
            b (dict): ``player``.
        """
        if self.phase == "ask" and b.get("player") in self.room.players:
            self.votes[pid] = b["player"]
            if len(self.votes) >= len(self.room.players):
                self.next()

    def left(self, pid: str) -> None:
        """Forget the votes of and for somebody who went.

        Args:
            pid (str): The player.
        """
        self.votes = {a: b for a, b in self.votes.items() if pid not in (a, b)}

    def view(self, pid: str) -> dict:
        """The sentence, and the result without who voted for whom.

        Args:
            pid (str): The player, or "".

        Returns:
            dict: The parts.
        """
        if self.phase == "end":
            return {}
        out = {"question": f"Who is most likely to {self.rows[self.round - 1]}?", "of": len(self.rows), "answered": len(self.votes), "mine": self.votes.get(pid), "pick": self.phase == "ask"}
        if self.phase == "answer":
            c = Counter(self.votes.values())
            out["result"] = [{"name": self.room.name(p), "votes": n} for p, n in c.most_common(6)]
        return out


@game
class Rather(Game):
    """Would you rather; guess what most would say."""

    key, title, least, how = "rather", "Would you rather", 2, "Two choices, no way out. One point for being with the majority."

    def start(self) -> None:
        """Shuffle the choices."""
        self.rows = self.room.rnd.sample(bank.RATHER, 10)
        self.next()

    def next(self) -> None:
        """Choose, result, next."""
        if self.phase == "ask":
            c = Counter(self.answers.values())
            if c[0] != c[1]:
                for pid, a in self.answers.items():
                    if a == (0 if c[0] > c[1] else 1):
                        self.give(pid, 1)
            self.go("answer", 9)
        elif self.round >= len(self.rows):
            self.go("end")
        else:
            self.round += 1
            self.answers: dict[str, int] = {}
            self.go("ask", 30)

    def act(self, pid: str, b: dict) -> None:
        """Take a choice.

        Args:
            pid (str): The player.
            b (dict): ``choice``.
        """
        if self.phase == "ask" and b.get("choice") in (0, 1):
            self.answers[pid] = b["choice"]
            if len(self.answers) >= len(self.room.players):
                self.next()

    def view(self, pid: str) -> dict:
        """The two choices, and how the room is split.

        Args:
            pid (str): The player, or "".

        Returns:
            dict: The parts.
        """
        if self.phase == "end":
            return {}
        out = {"question": "Would you rather", "options": list(self.rows[self.round - 1]), "of": len(self.rows), "answered": len(self.answers), "mine": self.answers.get(pid)}
        return out | ({"counts": [sum(a == i for a in self.answers.values()) for i in (0, 1)]} if self.phase == "answer" else {})


@game
class Impostor(Game):
    """Everybody has the word but one."""

    key, title, least, how = "impostor", "Impostor", 3, "All phones show the same word, except one. Each says one clue aloud; then you vote who has no idea."

    def start(self) -> None:
        """Shuffle the words."""
        self.words = self.room.rnd.sample(bank.IMPOSTOR, len(bank.IMPOSTOR))
        self.next()

    def next(self) -> None:
        """Secret, talk, vote, result, next."""
        if self.phase in ("", "answer"):
            if self.round >= int(self.options.get("n") or 5):
                self.go("end")
                return
            self.round += 1
            self.votes: dict[str, str] = {}
            self.order = self.here()
            self.room.rnd.shuffle(self.order)
            self.bad = self.room.rnd.choice(self.order)
            self.go("talk")
        elif self.phase == "talk":
            self.go("vote", 40)
        elif self.phase == "vote":
            c = Counter(self.votes.values()).most_common()
            self.caught = bool(c) and c[0][0] == self.bad and (len(c) == 1 or c[0][1] > c[1][1])
            if self.caught:
                for pid, v in self.votes.items():
                    if v == self.bad and pid != self.bad:
                        self.give(pid, 2)
            else:
                self.give(self.bad, 3)
            self.go("answer")

    def act(self, pid: str, b: dict) -> None:
        """Take a vote; nobody votes for themselves.

        Args:
            pid (str): The player.
            b (dict): ``player``.
        """
        if self.phase == "vote" and pid in self.order and b.get("player") in self.order and b["player"] != pid:
            self.votes[pid] = b["player"]
            if len(self.votes) >= len([p for p in self.order if p in self.room.players]):
                self.next()

    def left(self, pid: str) -> None:
        """Without the impostor the round ends.

        Args:
            pid (str): The player.
        """
        if self.phase in ("talk", "vote"):
            self.order = [p for p in self.order if p != pid]
            self.votes = {a: b for a, b in self.votes.items() if pid not in (a, b)}
            if pid == self.bad:
                self.caught = True
                self.go("answer")

    def view(self, pid: str) -> dict:
        """The word for those who may know it.

        Args:
            pid (str): The player, or "".

        Returns:
            dict: The parts.
        """
        if self.phase == "end":
            return {}
        word, kind = self.words[(self.round - 1) % len(self.words)]
        out: dict = {"of": int(self.options.get("n") or 5), "question": {"talk": "Each says one clue aloud, in this order:", "vote": "Who is the impostor?", "answer": f"{self.room.name(self.bad)} was the impostor" + (", and was caught." if getattr(self, "caught", False) else ", and got away with it!")}[self.phase], "order": [self.room.name(p) for p in self.order], "answered": len(self.votes)}
        if self.phase == "vote":
            out |= {"pick": pid in self.order, "mine": self.votes.get(pid)}
        if self.phase == "answer":
            out["note"] = f"The word was: {word}."
        elif pid in self.order:
            out["secret"] = f"You are the impostor. It is {kind}. Bluff!" if pid == self.bad else f"The word: {word}"
        elif pid:
            out["secret"] = "You join in the next round."
        return out


@game
class Bluff(Game):
    """A rare word: invent a meaning that others believe."""

    key, title, least, how = "bluff", "Bluff", 3, "A word nobody knows. Everybody invents a meaning; two points for finding the true one, one for each person you fool."

    def start(self) -> None:
        """Shuffle the words."""
        self.words = self.room.rnd.sample(bank.BLUFF, len(bank.BLUFF))
        self.next()

    def next(self) -> None:
        """Write, choose, result, next."""
        if self.phase == "write":
            word, truth = self.words[self.round - 1]
            rows = [("", truth), *[(p, t) for p, t in self.texts.items()]]
            self.room.rnd.shuffle(rows)
            self.rows = rows
            self.choices: dict[str, int] = {}
            self.go("ask", 45)
        elif self.phase == "ask":
            for pid, i in self.choices.items():
                by = self.rows[i][0]
                self.give(by or pid, 1 if by else 2) if by != pid else None
            self.go("answer")
        elif self.round >= int(self.options.get("n") or 5):
            self.go("end")
        else:
            self.round += 1
            self.texts: dict[str, str] = {}
            self.go("write", 90)

    def act(self, pid: str, b: dict) -> None:
        """Take a meaning or a choice.

        Args:
            pid (str): The player.
            b (dict): ``text`` or ``choice``.

        Raises:
            ValueError: When it is the truth, taken, or your own.
        """
        if self.phase == "write":
            t = clean(b.get("text"), 110).rstrip(".").lower()
            truth = self.words[self.round - 1][1].lower()
            if len(t) < 3:
                raise ValueError("A few more words")
            if t == truth or set(re.findall(r"\w{4,}", truth)) <= set(re.findall(r"\w{4,}", t)):
                raise ValueError("You know it! Invent something else, so that it isn't too easy")
            if any(x == t for p, x in self.texts.items() if p != pid):
                raise ValueError("Somebody wrote the same. Another one")
            self.texts[pid] = t
            if len(self.texts) >= len(self.room.players):
                self.next()
        elif self.phase == "ask":
            c = b.get("choice")
            if isinstance(c, int) and 0 <= c < len(self.rows):
                if self.rows[c][0] == pid:
                    raise ValueError("That is your own")
                self.choices[pid] = c
                if len(self.choices) >= len(self.room.players):
                    self.next()

    def view(self, pid: str) -> dict:
        """The word, the meanings without their authors, then who wrote what.

        Args:
            pid (str): The player, or "".

        Returns:
            dict: The parts.
        """
        if self.phase == "end":
            return {}
        out: dict = {"question": f"What is \"{self.words[self.round - 1][0]}\"?", "of": int(self.options.get("n") or 5)}
        if self.phase == "write":
            return out | {"write": "Invent a meaning that sounds real", "wrote": self.texts.get(pid), "answered": len(self.texts)}
        out |= {"options": [t for _, t in self.rows], "mine": self.choices.get(pid), "answered": len(self.choices), "own": next((i for i, (p, _) in enumerate(self.rows) if p and p == pid), None)}
        if self.phase == "answer":
            out |= {"right": next(i for i, (p, _) in enumerate(self.rows) if not p), "counts": [sum(c == i for c in self.choices.values()) for i in range(len(self.rows))], "by": [self.room.name(p) if p else "the dictionary" for p, _ in self.rows]}
        return out


@game
class Draw(Game):
    """One draws on the phone, the others guess."""

    key, title, least, how = "draw", "Draw and guess", 2, "One draws on the phone, everybody sees it live and types what it is."

    def start(self) -> None:
        """Everybody draws in turn."""
        self.queue = self.here() * int(self.options.get("n") or 1)
        self.room.rnd.shuffle(self.queue)
        self.words = self.room.rnd.sample(bank.DRAW, len(bank.DRAW))
        self.turns = len(self.queue)
        self.canvas = 0
        self.next()

    def next(self) -> None:
        """Draw, result, next painter."""
        if self.phase == "draw":
            self.go("answer", 8)
            return
        while self.queue and self.queue[0] not in self.room.players:
            self.queue.pop(0)
        if not self.queue:
            self.go("end")
            return
        self.round += 1
        self.artist, self.word = self.queue.pop(0), self.words[(self.round - 1) % len(self.words)]
        self.strokes: list[list] = []
        self.canvas += 1
        self.found: list[str] = []
        self.said: list[dict] = []
        self.go("draw", 80)

    def act(self, pid: str, b: dict) -> None:
        """A line of the painter, or a guess.

        Args:
            pid (str): The player.
            b (dict): ``line`` (colour, width and points from 0 to 1000), ``wipe``, or ``text``.
        """
        if self.phase != "draw":
            return
        if pid == self.artist:
            if b.get("wipe"):
                self.strokes, self.canvas = [], self.canvas + 1
            elif isinstance(b.get("line"), list) and 5 <= len(b["line"]) <= 1202 and len(self.strokes) < 600:
                nums = b["line"]
                if all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= 1000 for x in nums):
                    self.strokes.append(nums)
            return
        t = clean(b.get("text"), 40)
        if not t or pid in self.found:
            return
        plain = lambda s: re.sub(r"[^a-z]", "", s.lower())       # noqa: E731
        if plain(t) == plain(self.word) or plain(t) == plain(self.word) + "s":
            self.found.append(pid)
            self.give(pid, max(1, 6 - len(self.found)))
            self.give(self.artist, 2)
            self.said.append({"name": self.room.name(pid), "text": "has it!", "hit": True})
            if len(self.found) >= len(self.room.players) - 1:
                self.next()
        else:
            self.said.append({"name": self.room.name(pid), "text": t})
        self.said = self.said[-30:]

    def left(self, pid: str) -> None:
        """Without the painter the round ends.

        Args:
            pid (str): The player.
        """
        if self.phase == "draw" and pid == self.artist:
            self.next()

    def view(self, pid: str) -> dict:
        """The picture for all, the word for the painter.

        Args:
            pid (str): The player, or "".

        Returns:
            dict: The parts.
        """
        if self.phase == "end":
            return {}
        out: dict = {"of": self.turns, "canvas": self.canvas, "strokes": self.strokes, "said": self.said[-8:], "artist": self.room.name(self.artist), "found": pid in self.found}
        if self.phase == "answer":
            return out | {"question": f"It was: {self.word}"}
        if pid == self.artist:
            return out | {"question": f"Draw: {self.word}", "paint": True}
        hint = "".join(c if c == " " else "_" for c in self.word)
        if self.until and self.until - self.room.clock() < 35:
            hint = self.word[0] + hint[1:]
        return out | {"question": f"{self.room.name(self.artist)} draws", "hint": " ".join(hint), "guess": bool(pid) and pid not in self.found}


@game
class Buzzer(Game):
    """Who is first? For questions you ask yourself."""

    key, title, least, how = "buzzer", "Buzzer", 2, "You ask, the phones buzz. The first is shown; you say right or wrong."

    def start(self) -> None:
        """Open the buzzers."""
        self.order: list[str] = []
        self.out: set[str] = set()
        self.round = 1
        self.go("ask")

    def next(self) -> None:
        """The next question."""
        self.order, self.out, self.round = [], set(), self.round + 1
        self.go("ask")

    def act(self, pid: str, b: dict) -> None:
        """Buzz.

        Args:
            pid (str): The player.
            b (dict): ``buzz``.
        """
        if self.phase == "ask" and b.get("buzz") and pid not in self.order and pid not in self.out:
            self.order.append(pid)

    def host(self, b: dict) -> None:
        """Right gives a point; wrong lets the next one answer.

        Args:
            b (dict): ``right``.
        """
        if self.order and "right" in b:
            first = self.order[0]
            if b["right"]:
                self.give(first, 1)
                self.next()
            else:
                self.out.add(first)
                self.order.pop(0)

    def view(self, pid: str) -> dict:
        """Who buzzed.

        Args:
            pid (str): The player, or "".

        Returns:
            dict: The parts.
        """
        return {"question": f"{self.room.name(self.order[0])}!" if self.order else "Listen to the question", "buzz": bool(pid) and pid not in self.order and pid not in self.out, "order": [self.room.name(p) for p in self.order[:5]], "judge": bool(self.order), "first": bool(self.order) and self.order[0] == pid}


def ticket(rnd: random.Random) -> list[list[int]]:
    """A ticket for tambola: three rows of nine, five numbers each, every column in its ten.

    Args:
        rnd (random.Random): The dice.

    Returns:
        list[list[int]]: Rows with 0 for an empty place.
    """
    while True:
        rows = [sorted(rnd.sample(range(9), 5)) for _ in range(3)]
        if len({c for r in rows for c in r}) == 9:
            break
    out = [[0] * 9 for _ in range(3)]
    for c in range(9):
        lo, hi = (1, 9) if c == 0 else (80, 90) if c == 8 else (c * 10, c * 10 + 9)
        use = [i for i, r in enumerate(rows) if c in r]
        for i, n in zip(use, sorted(rnd.sample(range(lo, hi + 1), len(use)))):
            out[i][c] = n
    return out


@game
class Tambola(Game):
    """Housie: tickets on the phones, the big screen calls the numbers, and claims are checked by the machine.
    """

    key, title, how = "tambola", "Tambola", "Tickets on the phones, numbers on the big screen. Claim early five, the lines and the full house; I check them."
    PRIZES = (("early", "Early five", 2), ("top", "Top line", 3), ("middle", "Middle line", 3), ("bottom", "Bottom line", 3), ("corners", "Corners", 3), ("full", "Full house", 6))
    _CALLS = {1: "all alone", 7: "lucky seven", 11: "legs eleven", 13: "unlucky for some", 22: "two little ducks", 18: "now you can vote", 21: "key of the door", 45: "halfway there", 50: "half a century", 88: "two fat ladies", 90: "top of the house", 69: "either way up", 76: "seven and six", 10: "a perfect ten", 100: ""}

    def start(self) -> None:
        """Hand out the tickets."""
        self.tickets = {p: ticket(self.room.rnd) for p in self.here()}
        self.bag = list(range(1, 91))
        self.room.rnd.shuffle(self.bag)
        self.called: list[int] = []
        self.won: dict[str, str] = {}
        self.last = ""
        self.pace = max(4, min(30, int(self.options.get("seconds") or 8)))
        self.go("ready", 12)

    def next(self) -> None:
        """Call a number."""
        if self.phase == "end":
            return
        if not self.bag or "full" in self.won:
            self.go("end")
            return
        self.round += 1
        self.called.append(self.bag.pop())
        self.go("call", self.pace)

    def host(self, b: dict) -> None:
        """Pause and go on.

        Args:
            b (dict): ``pause``.
        """
        if self.phase == "call":
            self.until = 0.0 if b.get("pause") else self.room.clock() + self.pace

    def _has(self, pid: str, what: str) -> bool:
        """Whether a claim is true.

        Args:
            pid (str): The player.
            what (str): Of ``PRIZES``.

        Returns:
            bool: True when all its numbers were called.
        """
        rows = [[n for n in r if n] for r in self.tickets[pid]]
        hit = lambda ns: set(ns) <= set(self.called)             # noqa: E731
        return {"early": sum(n in self.called for r in rows for n in r) >= 5, "top": hit(rows[0]), "middle": hit(rows[1]), "bottom": hit(rows[2]), "corners": hit([rows[0][0], rows[0][-1], rows[2][0], rows[2][-1]]), "full": hit([n for r in rows for n in r])}[what]

    def act(self, pid: str, b: dict) -> None:
        """Take a claim.

        Args:
            pid (str): The player.
            b (dict): ``claim``.

        Raises:
            ValueError: When it isn't true or is gone.
        """
        w = b.get("claim")
        prize = next((p for p in self.PRIZES if p[0] == w), None)
        if self.phase != "call" or prize is None or pid not in self.tickets:
            return
        if w in self.won:
            raise ValueError(f"{prize[1]} has gone to {self.won[w]}")
        if not self._has(pid, str(w)):
            raise ValueError("Not yet. Look again")
        self.won[str(w)] = self.room.name(pid)
        self.last = f"{self.room.name(pid)} has the {prize[1].lower()}!"
        self.give(pid, prize[2])
        if w == "full":
            self.go("end")

    def view(self, pid: str) -> dict:
        """The numbers for all, the ticket for its owner.

        Args:
            pid (str): The player, or "".

        Returns:
            dict: The parts.
        """
        n = self.called[-1] if self.called else 0
        return {"question": f"{n}" if n else "Tickets are out. Ready?", "note": self.last or self._CALLS.get(n, ""), "called": self.called, "prizes": [{"key": k, "title": t, "who": self.won.get(k)} for k, t, _ in self.PRIZES], "ticket": self.tickets.get(pid), "paused": self.phase == "call" and not self.until}

    def left(self, pid: str) -> None:
        """Take the ticket back.

        Args:
            pid (str): The player.
        """
        self.tickets.pop(pid, None)


@game
class Mafia(Game):
    """The village sleeps, the mafia chooses, the village votes."""

    key, title, least, how = "mafia", "Mafia", 5, "Secret roles on the phones; I am the narrator, so everybody can play. Night, day, vote."

    def start(self) -> None:
        """Deal the roles."""
        ids = self.here()
        self.room.rnd.shuffle(ids)
        n = max(1, len(ids) // 4)
        roles = ["mafia"] * n + ["doctor", "detective"]
        self.role = {p: roles[i] if i < len(roles) else "villager" for i, p in enumerate(ids)}
        self.alive = set(ids)
        self.news = "Look at your phone, and let nobody see it."
        self.checked: dict[str, bool] = {}
        self.go("roles", 20)

    def _night(self) -> None:
        """Everybody closes their eyes."""
        self.round += 1
        self.moves: dict[str, str] = {}
        self.news = "Night falls. Everybody taps on the phone, so that nobody can hear who has a role."
        self.go("night", 40)

    def _finished(self) -> bool:
        """End the game when one side has won.

        Returns:
            bool: True if so.
        """
        bad = sum(self.role[p] == "mafia" for p in self.alive)
        if 0 < bad < len(self.alive) - bad:
            return False
        win = "mafia" if bad else "village"
        for p, r in self.role.items():
            if (r == "mafia") == (win == "mafia"):
                self.give(p, 3)
        self.news = f"The {win} has won!"
        self.go("end")
        return True

    def next(self) -> None:
        """Roles, night, day, vote, and again."""
        if self.phase in ("roles", "result"):
            self._night()
        elif self.phase == "night":
            want = Counter(t for p, t in self.moves.items() if self.role[p] == "mafia" and p in self.alive)
            hit = want.most_common(1)[0][0] if want else ""
            saved = next((t for p, t in self.moves.items() if self.role[p] == "doctor" and p in self.alive), "")
            for p, t in self.moves.items():
                if self.role[p] == "detective" and p in self.alive:
                    self.checked[t] = self.role.get(t) == "mafia"
            if hit and hit != saved:
                self.alive.discard(hit)
                self.news = f"Morning. {self.room.name(hit)} didn't wake up ({self.role[hit]})."
            else:
                self.news = "Morning. Everybody woke up" + (": the doctor was in time." if hit else ".")
            if not self._finished():
                self.go("day", 180)
        elif self.phase == "day":
            self.moves = {}
            self.news = "Vote: who is the mafia?"
            self.go("vote", 45)
        elif self.phase == "vote":
            c = Counter(self.moves.values()).most_common()
            if c and (len(c) == 1 or c[0][1] > c[1][1]):
                out = c[0][0]
                self.alive.discard(out)
                self.news = f"The village sends {self.room.name(out)} away ({self.role[out]})."
            else:
                self.news = "No majority, so nobody goes."
            if not self._finished():
                self.go("result", 10)

    def act(self, pid: str, b: dict) -> None:
        """A secret choice at night, or a vote.

        Args:
            pid (str): The player.
            b (dict): ``player``.

        Raises:
            ValueError: When the mafia points at itself.
        """
        t = b.get("player")
        if self.phase not in ("night", "vote") or pid not in self.alive or t not in self.alive:
            return
        if self.phase == "night" and self.role[pid] == "mafia" == self.role[t]:
            raise ValueError("Not one of your own")
        self.moves[pid] = t
        if len(self.moves) >= len(self.alive & set(self.room.players)):
            self.next()

    def left(self, pid: str) -> None:
        """Somebody goes home.

        Args:
            pid (str): The player.
        """
        if self.phase != "end":
            self.alive.discard(pid)
            self.moves = {a: b for a, b in getattr(self, "moves", {}).items() if pid not in (a, b)}
            self._finished()

    def view(self, pid: str) -> dict:
        """The news for all, your role for you, all roles at the end.

        Args:
            pid (str): The player, or "".

        Returns:
            dict: The parts.
        """
        out: dict = {"question": self.news, "alive": [self.room.name(p) for p in self.role if p in self.alive], "gone": [f"{self.room.name(p)} ({r})" for p, r in self.role.items() if p not in self.alive]}
        if self.phase == "end":
            return out | {"note": "; ".join(f"{self.room.name(p)}: {r}" for p, r in self.role.items() if r != "villager")}
        mine = self.role.get(pid)
        if not mine:
            return out | ({"secret": "You join in the next game."} if pid else {})
        mates = [self.room.name(p) for p, r in self.role.items() if r == "mafia" and p != pid]
        out["secret"] = {"mafia": "You are the mafia." + (f" With you: {', '.join(mates)}." if mates else " You are alone."), "doctor": "You are the doctor. Each night you save one person.", "detective": "You are the detective. Each night you look into one person.", "villager": "You are a villager. Watch the others."}[mine] + ("" if pid in self.alive else " You are out: watch and stay silent.")
        if mine == "detective" and self.checked:
            out["note"] = "; ".join(f"{self.room.name(p)}: {'mafia' if bad else 'not mafia'}" for p, bad in self.checked.items())
        if pid in self.alive and self.phase in ("night", "vote"):
            out |= {"pick": True, "among": [p for p in self.alive if p in self.room.players], "mine": self.moves.get(pid), "ask": {"mafia": "Whom do you take?", "doctor": "Whom do you save?", "detective": "Whom do you look into?", "villager": "Tap anybody; it does nothing."}[mine] if self.phase == "night" else "Who goes?"}
        return out


@game
class Charades(Game):
    """Two teams, a clock, and a title only the actor sees."""

    key, title, least, how = "charades", "Dumb charades", 4, "Two teams. The actor's phone shows the title; mime it, no words. Each title guessed in 75 seconds is a point for the team."

    def start(self) -> None:
        """Make the teams."""
        ids = self.here()
        self.room.rnd.shuffle(ids)
        self.teams = [ids[::2], ids[1::2]]
        k = str(self.options.get("kind") or "bollywood")
        self.titles = list(bank.CHARADES.get(k, bank.CHARADES["bollywood"]))
        self.room.rnd.shuffle(self.titles)
        self.score, self.turns = [0, 0], len(ids)
        self.next()

    def next(self) -> None:
        """Get ready, act, next actor."""
        if self.phase == "ready":
            self.got: list[str] = []
            self.go("act", 75)
        elif self.phase == "act":
            self.go("answer", 8)
        elif self.round >= self.turns or not any(p in self.room.players for t in self.teams for p in t):
            self.go("end")
        else:
            self.round += 1
            self.side = (self.round - 1) % 2
            team = [p for p in self.teams[self.side] if p in self.room.players] or [p for p in self.teams[1 - self.side] if p in self.room.players]
            self.actor = team[((self.round - 1) // 2) % len(team)]
            self.go("ready", 12)

    def act(self, pid: str, b: dict) -> None:
        """The actor says guessed or skip.

        Args:
            pid (str): The player.
            b (dict): ``got`` or ``skip``.
        """
        if self.phase == "act" and pid == self.actor and ("got" in b or "skip" in b):
            t = self.titles.pop(0)
            self.titles.append(t)
            if b.get("got"):
                self.got.append(t)
                self.score[self.side] += 1
                for p in self.teams[self.side]:
                    if p in self.room.players:
                        self.give(p, 1)

    def left(self, pid: str) -> None:
        """Without the actor the turn ends.

        Args:
            pid (str): The player.
        """
        if pid == getattr(self, "actor", "") and self.phase in ("ready", "act"):
            self.go("answer", 5)

    def view(self, pid: str) -> dict:
        """The teams for all, the title for the actor.

        Args:
            pid (str): The player, or "".

        Returns:
            dict: The parts.
        """
        names = [", ".join(self.room.name(p) for p in t if p in self.room.players) for t in self.teams]
        out: dict = {"of": self.turns, "teams": [{"name": f"Team {'AB'[i]}", "who": names[i], "points": self.score[i]} for i in (0, 1)]}
        if self.phase == "end":
            return out | {"question": "A draw!" if self.score[0] == self.score[1] else f"Team {'AB'[self.score[1] > self.score[0]]} wins!"}
        actor = self.room.name(self.actor)
        if self.phase == "answer":
            return out | {"question": f"{len(getattr(self, 'got', []))} guessed", "note": ", ".join(getattr(self, "got", []))}
        if pid == self.actor:
            return out | {"question": "You act next. Stand up!" if self.phase == "ready" else self.titles[0], "acting": self.phase == "act"}
        return out | {"question": f"{actor} acts for team {'AB'[self.side]}" + (". Get ready!" if self.phase == "ready" else ""), "note": f"{len(getattr(self, 'got', []))} so far" if self.phase == "act" else ""}


@game
class Match(Game):
    """What do we watch? Everybody swipes until one film has all hearts."""

    key, title, least, how = "match", "Movie match", 2, "Everybody says yes or no to the same films. The first with a yes from all is tonight's film."

    def start(self) -> None:
        """Shuffle the films."""
        rows = [tuple(f) for f in self.options.get("films") or bank.FILMS]
        kind = str(self.options.get("kind") or "").lower()
        some = [f for f in rows if all(w in str(f[2]).lower() for w in kind.split())] if kind else rows
        self.films = self.room.rnd.sample(some if len(some) >= 5 else rows, min(25, len(some if len(some) >= 5 else rows)))
        self.votes: dict[str, dict[int, bool]] = {p: {} for p in self.here()}
        self.go("ask")

    def _best(self) -> list[tuple[int, int]]:
        """Films by the number of yes.

        Returns:
            list[tuple[int, int]]: Yes and place, best first.
        """
        return sorted(((sum(v.get(i, False) for v in self.votes.values()), i) for i in range(len(self.films))), key=lambda x: (-x[0], x[1]))

    def next(self) -> None:
        """The host ends the search."""
        self.go("end")

    def act(self, pid: str, b: dict) -> None:
        """Yes or no to a film.

        Args:
            pid (str): The player.
            b (dict): ``film`` and ``yes``.
        """
        i, mine = b.get("film"), self.votes.setdefault(pid, {})
        if self.phase == "ask" and isinstance(i, int) and 0 <= i < len(self.films):
            mine[i] = bool(b.get("yes"))
            who = [v for p, v in self.votes.items() if p in self.room.players]
            if len(who) >= len(self.room.players) and (all(v.get(i) for v in who) or all(len(v) >= len(self.films) for v in who)):
                self.go("end")

    def view(self, pid: str) -> dict:
        """Your next film; the best at the end.

        Args:
            pid (str): The player, or "".

        Returns:
            dict: The parts.
        """
        n = len(self.room.players)
        if self.phase == "end":
            best = [{"name": f"{self.films[i][0]} ({self.films[i][1]})", "votes": v} for v, i in self._best()[:5] if v]
            return {"question": f"Tonight: {best[0]['name']}" if best else "Nobody liked anything. Try another kind", "result": best}
        mine = self.votes.get(pid, {})
        i = next((i for i in range(len(self.films)) if i not in mine), None)
        out: dict = {"question": "What do we watch?", "answered": sum(len(v) for v in self.votes.values()), "note": f"{n} people are choosing"}
        if pid:
            out["film"] = {"id": i, "title": self.films[i][0], "year": self.films[i][1], "kind": self.films[i][2]} if i is not None else None
        return out
