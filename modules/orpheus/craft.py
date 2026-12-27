"""
modules/orpheus/craft.py - writing craft tools that don't need a language model

* ``analyse_form(text)``: syllables per line, rhyme scheme (ABAB...), and which form it is closest to (haiku 5-7-5,
  limerick AABBA, a 14-line sonnet in Shakespearean or Petrarchan rhyme, a quatrain, a couplet, free verse), with
  the lines that break the form. Syllables are counted by a rule-based English counter with an exceptions list: it
  is right for most words and off by one on some (proper nouns, borrowed words), which the reply says.
* ``WritingLog``: words you wrote yourself, per day and project, a daily goal and a streak. Hestia's own drafts never
  count; only what you log.

Both are deterministic, so they work offline, cost nothing and give the same answer every time.
"""
from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Optional

# ---------------------------------------------------------------------------
# Syllables
# ---------------------------------------------------------------------------

# Words the rules get wrong, and common poetry words worth getting exactly right.
_SYLLABLE_EXCEPTIONS = {
    "the": 1, "fire": 1, "hour": 1, "our": 1, "flower": 2, "power": 2, "every": 3, "evening": 2, "heaven": 2,
    "people": 2, "little": 2, "simile": 3, "poem": 2, "poet": 2, "quiet": 2, "being": 2, "create": 2,
    "idea": 3, "lion": 2, "science": 2, "business": 2, "family": 3, "different": 3, "chocolate": 3, "orange": 2,
    "beautiful": 3, "naive": 2, "area": 3, "real": 1, "really": 2, "toward": 1, "towards": 1, "whispered": 2,
    "listen": 2, "every one": 3, "maybe": 2, "something": 2, "sometimes": 2, "someone": 2, "anyone": 3,
    "everyone": 3, "everything": 4, "where": 1, "there": 1, "here": 1, "were": 1, "are": 1, "one": 1, "once": 1,
    "eye": 1, "eyes": 1, "shoe": 1, "shoes": 1, "ocean": 2, "silence": 2, "moonlight": 2, "sunrise": 2,
    "autumn": 2, "leaves": 1, "frog": 1, "pond": 1, "water": 2, "cherry": 2, "blossom": 2, "blossoms": 2,
    "tired": 2, "desire": 3, "creation": 3, "creative": 3, "poetry": 3, "poems": 2, "poets": 2, "via": 2, "hello": 2, "you're": 1, "they're": 1, "we're": 1, "i'm": 1, "i've": 1,
}
_VOWELS = "aeiouy"
_SUFFIXES = (("ment", 1), ("ness", 1), ("ful", 1), ("less", 1), ("time", 1), ("times", 1), ("like", 1),
             ("where", 1), ("thing", 1), ("things", 1), ("one", 1), ("ly", 1))


def count_syllables(word: str) -> int:
    """Syllables in one English word (rule-based; at least 1 for any word with a letter).

    Args:
        word (str): The word to work on.

    Returns:
        int: The computed syllables.
    """
    w = re.sub(r"[^a-z']", "", word.lower()).strip("'")
    if not w:
        return 0
    if w in _SYLLABLE_EXCEPTIONS:
        return _SYLLABLE_EXCEPTIONS[w]
    if w.endswith("'s"):
        w = w[:-2]
    w = w.replace("'", "")
    if len(w) <= 3:
        return 1
    # Compounds and suffixes hide a silent e in the middle ("sometime", "careful", "lonely", "statement"):
    # count the stem and the ending separately.
    for suffix, syl in _SUFFIXES:
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return count_syllables(w[: -len(suffix)]) + syl
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    # silent final -e ("make"), but not "-le" after a consonant ("table") or a word whose only vowel it is
    if w.endswith("e") and not w.endswith(("le", "ee", "ye")) and n > 1:
        n -= 1
    elif w.endswith("le") and len(w) > 2 and w[-3] not in _VOWELS and n > 1 and w.endswith(("ble", "cle", "dle", "fle", "gle", "kle", "ple", "tle", "zle")):
        pass
    elif w.endswith("le") and n > 1 and w[-3] in _VOWELS:
        n -= 1
    # -es / -ed endings that don't add a syllable ("makes", "jumped"), except after t/d ("wanted") or s/x/z/ch/sh
    if w.endswith("ed") and n > 1 and not w.endswith(("ted", "ded")):
        n -= 1
    elif w.endswith("es") and n > 1 and not w.endswith("ies") and not re.search(r"(s|x|z|ch|sh|ce|ge)es$", w):
        n -= 1
    # vowel pairs usually read as two syllables
    n += len(re.findall(r"(ia|io(?!u)|eo|ua|uo|iu)", w)) if not w.endswith(("tion", "sion", "cious", "tious")) else 0
    return max(1, n)


def line_syllables(line: str) -> int:
    """Count the syllables of a line.

    Args:
        line (str): One line of text.

    Returns:
        int: How many syllables of a line.
    """
    return sum(count_syllables(w) for w in re.findall(r"[A-Za-z']+", line))


# ---------------------------------------------------------------------------
# Rhyme
# ---------------------------------------------------------------------------

def _last_word(line: str) -> str:
    """The last real word of a line, ignoring punctuation and quote marks after it (`beard!'` -> `beard`).

    Args:
        line (str): One line of text.

    Returns:
        str: The last real word of a line, ignoring punctuation and quote marks after it (`beard!'`
            -> `beard`).
    """
    words = [w.strip("'") for w in re.findall(r"[A-Za-z']+", line.lower())]
    words = [w for w in words if re.search(r"[a-z]", w)]
    return words[-1] if words else ""


# Words whose spelling hides their sound, mapped to a spelling that shows it.
_RHYME_SPELLING = {
    "you": "u", "through": "u", "do": "u", "to": "u", "too": "u", "two": "u", "who": "u", "shoe": "u",
    "blue": "u", "true": "u", "few": "u", "new": "u", "knew": "u", "view": "u", "flew": "u", "grew": "u",
    "said": "sed", "says": "sez", "again": "agen", "been": "bin", "done": "dun", "one": "wun", "none": "nun",
    "come": "cum", "some": "sum", "love": "luv", "above": "abuv", "move": "muuv", "prove": "pruuv", "groove": "gruuv",
    "eye": "i", "eyes": "iz", "lie": "li", "die": "di", "my": "mi", "sky": "ski", "by": "bi", "why": "wi",
    "high": "hi", "night": "nit", "though": "tho", "know": "no", "show": "sho", "go": "go", "slow": "slo",
    "heart": "hart", "word": "wurd", "world": "wurld", "earth": "urth", "here": "heer", "there": "thair",
    "where": "whair", "their": "thair", "wear": "wair", "bear": "bair", "care": "cair", "air": "air",
}


def rhyme_key(word: str) -> str:
    """The sound a word ends on, approximated from spelling: the last vowel sound and what follows it, with common
    spellings of the same sound folded together ("-ight"/"-ite", "-ay"/"-ey", "-ee"/"-ea"). Past-tense "-ed" after
    a sound that isn't t/d is read as a plain "d" ("feared" rhymes with "beard").

    Args:
        word (str): The word to work on.

    Returns:
        str: The sound a word ends on, approximated from spelling: the last vowel sound and what
            follows it, with common spellings of the same sound folded together ("-ight"/"-ite",
            "-ay"/"-ey", "-ee"/"-ea").
    """
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    w = _RHYME_SPELLING.get(w, w)
    if len(w) > 4 and w.endswith("ed") and w[-3] not in "td":
        w = w[:-2] + "d"
    for a, b in (("eigh", "ay"), ("ight", "it"), ("igh", "i"), ("ite", "it"), ("ey", "ay"), ("ai", "ay"),
                 ("ee", "e"), ("ea", "e"), ("ie", "i"), ("oo", "u"), ("ew", "u"), ("ue", "u"), ("ou", "ow"),
                 ("ph", "f"), ("ck", "k")):
        w = w.replace(a, b)
    w = re.sub(r"(?<=[aeiouy])([csz])e$", lambda m: "s" if m.group(1) in "cs" else "z", w)   # "rose", "ice"
    vowels = re.findall(r"[aeiouy]", w)
    if len(w) > 2 and w.endswith("e") and len(vowels) > 1 and w[-2] not in "aeiouy":
        w = w[:-1]                                  # silent final e ("fade" -> "fad"), but not "the", "see"
    if len(w) > 1 and w.endswith("y") and w[-2] not in "aeiou":
        w = w[:-1] + "i"                            # "sky", "fly" end on the same sound as "eye"
    m = re.search(r"[aeiouy]+[^aeiouy]*$", w)
    return m.group(0) if m else w


def rhymes(a: str, b: str) -> bool:
    """Whether two words rhyme.

    Args:
        a (str): The first word.
        b (str): The second word.

    Returns:
        bool: True if two words rhyme, otherwise False.
    """
    if not a or not b:
        return False
    if a == b:
        return True                                 # an identical word counts for the scheme (an "identical rhyme")
    ka, kb = rhyme_key(a), rhyme_key(b)
    return bool(ka) and ka == kb


def rhyme_scheme(lines: list[str]) -> str:
    """Letters per line: lines whose last words rhyme share a letter (ABAB, AABBA...).

    Args:
        lines (list[str]): Lines of text.

    Returns:
        str: Letters per line: lines whose last words rhyme share a letter (ABAB, AABBA...).
    """
    letters: list[str] = []
    keys: list[str] = []
    for line in lines:
        w = _last_word(line)
        for i, prev in enumerate(keys):
            if rhymes(w, prev):
                letters.append(letters[i])
                break
        else:
            letters.append(chr(ord("A") + len(set(letters))) if len(set(letters)) < 26 else "?")
        keys.append(w)
    return "".join(letters)


# ---------------------------------------------------------------------------
# Forms
# ---------------------------------------------------------------------------

@dataclass
class FormReport:
    """Form report record."""
    lines: list[str]
    syllables: list[int]
    scheme: str
    form: str                                 # best match
    fits: bool                                # does it meet that form's rules
    problems: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """Say the form, the syllables and what is wrong.

        Returns:
            str: The finished text.
        """
        per_line = "-".join(str(s) for s in self.syllables) if len(self.syllables) <= 8 else \
            f"{min(self.syllables)} to {max(self.syllables)} per line"
        head = (f"{len(self.lines)} line{'s' if len(self.lines) != 1 else ''}, syllables {per_line}, "
                f"rhyme scheme {self.scheme}.")
        if self.form == "free verse":
            return head + " No fixed form: reads as free verse."
        verdict = f" It's a {self.form}." if self.fits else f" Closest form: {self.form}, but " + "; ".join(self.problems) + "."
        return head + verdict


def _stanzas_flat(text: str) -> list[str]:
    """The lines that aren't empty.

    Args:
        text (str): The text to work on.

    Returns:
        list[str]: The lines that aren't empty.
    """
    return [l.strip() for l in str(text or "").splitlines() if l.strip()]


def analyse_form(text: str) -> FormReport:
    """Find out which form a poem has and whether it keeps to it.

    Args:
        text (str): The text to work on.

    Returns:
        FormReport: The ``FormReport``.
    """
    lines = _stanzas_flat(text)
    syl = [line_syllables(l) for l in lines]
    scheme = rhyme_scheme(lines)
    n = len(lines)
    if n == 0:
        return FormReport([], [], "", "nothing", False, ["there's no text"])
    if n == 3:
        problems = [f"line {i + 1} has {s} syllables, not {t}" for i, (s, t) in enumerate(zip(syl, (5, 7, 5))) if s != t]
        return FormReport(lines, syl, scheme, "haiku", not problems, problems)
    if n == 5:
        problems = []
        if not (scheme[0] == scheme[1] == scheme[4] and scheme[2] == scheme[3] and scheme[0] != scheme[2]):
            problems.append(f"the rhyme scheme is {scheme}, a limerick's is AABBA")
        if not all(7 <= syl[i] <= 11 for i in (0, 1, 4)) or not all(4 <= syl[i] <= 7 for i in (2, 3)):
            problems.append("lines 1, 2 and 5 should be longer (about 8-10 syllables) than lines 3 and 4 (about 5-6)")
        if len(problems) < 2:
            return FormReport(lines, syl, scheme, "limerick", not problems, problems)
    if n == 14:
        shakes = scheme[:12] == "ABABCDCDEFEF" and scheme[12] == scheme[13]
        petrarch = scheme[:8] in ("ABBAABBA", "ABBACDDC")
        problems = []
        if not (shakes or petrarch):
            problems.append(f"the rhyme scheme is {scheme}, not ABAB CDCD EFEF GG (Shakespearean) or ABBAABBA (Petrarchan)")
        off = [i + 1 for i, s in enumerate(syl) if not 9 <= s <= 11]
        if len(off) > 2:
            problems.append(f"lines {', '.join(map(str, off[:5]))} aren't near the usual 10 syllables")
        kind = "Shakespearean sonnet" if shakes else "Petrarchan sonnet" if petrarch else "sonnet"
        return FormReport(lines, syl, scheme, kind, not problems, problems)
    if n == 2 and scheme == "AA":
        return FormReport(lines, syl, scheme, "rhyming couplet", True)
    if n == 4 and scheme in ("ABAB", "AABB", "ABCB", "ABBA", "AAAA"):
        return FormReport(lines, syl, scheme, f"quatrain ({scheme})", True)
    if n % 2 == 0 and n >= 4 and all(scheme[i] == scheme[i + 1] for i in range(0, n, 2)):
        return FormReport(lines, syl, scheme, "poem in rhyming couplets", True)
    return FormReport(lines, syl, scheme, "free verse", True)


# ---------------------------------------------------------------------------
# Writing log
# ---------------------------------------------------------------------------

_LOG_SCHEMA = """
CREATE TABLE IF NOT EXISTS writing_log (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    day      TEXT NOT NULL,
    words    INTEGER NOT NULL,
    project  TEXT NOT NULL DEFAULT '',
    logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS writing_log_day ON writing_log (day);
CREATE TABLE IF NOT EXISTS writing_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class WritingLog:
    """Words you wrote, by day and project, against an optional daily goal. Uses Orpheus's database connection.
    """

    def __init__(self, conn: sqlite3.Connection, lock: Optional[threading.Lock] = None) -> None:
        """Initialise the ``WritingLog``.

        Args:
            conn (sqlite3.Connection): Open database connection.
            lock (Optional[threading.Lock]): Keeps two writers apart. Optional.
        """
        self._conn = conn
        self._lock = lock or threading.RLock()
        with self._lock, self._conn:
            self._conn.executescript(_LOG_SCHEMA)

    def log(self, words: int, day: date, project: str = "") -> int:
        """Note how many words you wrote.

        Args:
            words (int): Words to work on.
            day (date): The day to use.
            project (str): The project it belongs to. Defaults to ``''``.

        Returns:
            int: The number.

        Raises:
            ValueError: If ``not 0 < int(words) <= 100000``.
        """
        if not 0 < int(words) <= 100_000:
            raise ValueError("Words should be between 1 and 100,000.")
        with self._lock, self._conn:
            self._conn.execute("INSERT INTO writing_log (day, words, project) VALUES (?, ?, ?)",
                               (day.isoformat(), int(words), project.strip()[:80]))
        return self.words_on(day)

    def words_on(self, day: date) -> int:
        """The words you wrote on a day.

        Args:
            day (date): The day to use.

        Returns:
            int: The words you wrote on a day.
        """
        with self._lock:
            return int(self._conn.execute("SELECT COALESCE(SUM(words), 0) FROM writing_log WHERE day=?",
                                          (day.isoformat(),)).fetchone()[0])

    def words_between(self, start: date, end: date) -> int:
        """The words you wrote in a period.

        Args:
            start (date): Start of the range.
            end (date): End of the range.

        Returns:
            int: The words you wrote in a period.
        """
        with self._lock:
            return int(self._conn.execute("SELECT COALESCE(SUM(words), 0) FROM writing_log WHERE day>=? AND day<=?",
                                          (start.isoformat(), end.isoformat())).fetchone()[0])

    def by_project(self, since: date) -> list[tuple[str, int]]:
        """The words you wrote for each project.

        Args:
            since (date): Only from this time on.

        Returns:
            list[tuple[str, int]]: The words you wrote for each project.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT project, SUM(words) FROM writing_log WHERE day>=? AND project != '' GROUP BY project "
                "ORDER BY SUM(words) DESC", (since.isoformat(),)).fetchall()
        return [(r[0], int(r[1])) for r in rows]

    def set_goal(self, words: Optional[int]) -> None:
        """Set how many words a day you want to write.

        Args:
            words (Optional[int]): Words to work on.
        """
        with self._lock, self._conn:
            if words:
                self._conn.execute("INSERT OR REPLACE INTO writing_settings (key, value) VALUES ('daily_goal', ?)",
                                   (str(int(words)),))
            else:
                self._conn.execute("DELETE FROM writing_settings WHERE key='daily_goal'")

    def goal(self) -> Optional[int]:
        """How many words a day you want to write.

        Returns:
            Optional[int]: How many words a day you want to write.
        """
        with self._lock:
            row = self._conn.execute("SELECT value FROM writing_settings WHERE key='daily_goal'").fetchone()
        return int(row[0]) if row else None

    def streak(self, today: date) -> int:
        """Consecutive days ending today (or yesterday, if today has nothing yet) that met the goal (or, with no
        goal, had any words).

        Args:
            today (date): Today's date (injectable for tests).

        Returns:
            int: Consecutive days ending today (or yesterday, if today has nothing yet) that met the
                goal (or, with no goal, had any words).
        """
        goal = self.goal() or 1
        with self._lock:
            rows = self._conn.execute("SELECT day, SUM(words) FROM writing_log GROUP BY day").fetchall()
        met = {r[0] for r in rows if int(r[1]) >= goal}
        day = today if today.isoformat() in met else today - timedelta(days=1)
        n = 0
        while day.isoformat() in met:
            n += 1
            day -= timedelta(days=1)
        return n
